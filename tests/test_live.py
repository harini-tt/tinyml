"""Test paid command routing and result provenance with no credentials or network."""

import csv
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from types import SimpleNamespace

import modal
import pytest

from scripts import live, live_inputs, prepare_l40s as prep
from sglang_engine import exp2_runner as engine, prepare
from steve.utils import read_jsonl, write_json, write_jsonl
from tools import build_standard


def test_shell_previews_help_and_typos_cannot_submit(tmp_path):
    for target in (*live.TARGETS, "figures", "--help", "mian"):
        args = [target, "--dry-run"] if target != "mian" else [target]
        if target == "demo":
            args = [target, "--dry-run", "--output", str(tmp_path / "preview")]
        result = subprocess.run(
            ["bash", prep.ROOT / "reproduce.sh", *args], cwd=tmp_path,
            env={**os.environ, "UV_PROJECT_ENVIRONMENT": sys.prefix, "HF_HUB_OFFLINE": "1"},
            text=True, capture_output=True,
        )
        assert (result.returncode == 0) == (target != "mian"), result.stderr
        if target == "demo":
            assert "--arms bf16,direct_d0,hier_d0,hier_d1" in result.stdout
        if target in ("accuracy", "all"):
            assert result.stdout.count("paid Modal CPU validation") == 1
            assert result.stdout.count("Grade this panel") == 2
    assert not list(tmp_path.iterdir())


def test_existing_destination_and_invalid_flags_stop_before_modal(monkeypatch, tmp_path):
    monkeypatch.setattr(live, "execute", lambda *a: pytest.fail("unexpected job"))
    for args in (["demo", "--output", str(tmp_path)], ["all", "--dry"], ["demo", "--unknown"]):
        with pytest.raises(SystemExit):
            live.main(args)


def test_suite_and_sweep_controls():
    tasks = live.jobs("all")
    assert {job.name for job in tasks} == {
        "standard", "untouched", "slack-low", "slack-high", "buffer-exact", "buffer-risk",
        "buffer-lossy", "batch", "batch-untouched", "precision", "profiling",
    }
    assert set(live.MAIN_ARMS) <= set(tasks[0].arms())
    assert all(j.grade for j in tasks[:2])
    for job in tasks:
        if job.sweep:
            arms = job.arms()
            assert "bf16" in arms
            for arm in arms.values():
                if arm.hier_mode != "hier":
                    continue
                assert any(a.hier_mode == "draft-w8" and a.delta == arm.delta for a in arms.values())
                if job.name.startswith("slack"):
                    assert arm.buffer_cap == 64 and not arm.early_risk
                if job.name.startswith("buffer"):
                    assert arm.early_risk == (job.name == "buffer-risk")
        if job.mode == "batch":
            assert {a.batch_size for a in job.arms().values()} == {1, 2, 4, 8}
    plans = dict(prep.commands(precision_sweep=True))
    for name in ("int4", "int8", "replica", "replica-int4", "replica-int8"):
        plan = prepare.main(["--dry-run", *shlex.split(plans[name][-1])[2:]])
        assert plan.output == live_inputs.checkpoint_dirs()[name]
        if plan.role == "replica":
            assert plan.samples == 276 and plan.algorithm == "gptq"


class MemoryVolume:
    def __init__(self):
        self.files = {}

    def hydrate(self):
        pass

    def read_file(self, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        yield self.files[path][:12]
        yield self.files[path][12:]

    def listdir(self, path):
        return [SimpleNamespace(path=k) for k in self.files if k.startswith(path + "/")]

    @contextmanager
    def batch_upload(self, force):
        assert not force
        yield self

    def put_file(self, local, remote):
        assert remote not in self.files
        self.files[remote] = local.read_bytes()


def test_demo_fresh_volume_then_reuse(tmp_path, monkeypatch, capsys):
    """Run the real driver, table comparisons, retrieval and chart with mock workers."""
    monkeypatch.chdir(tmp_path)
    volume = MemoryVolume()
    calls = []

    def open_volume(name, *, environment_name, create_if_missing):
        assert (name, environment_name, create_if_missing) == (prep.VOLUME, "main", True)
        return volume

    monkeypatch.setattr(modal.Volume, "from_name", open_volume)

    def build():
        standard = [{"prompt_id": f"{ds}/{i}", "dataset": ds}
                    for ds in build_standard.STANDARD_COUNTS for i in range(6)]
        write_jsonl(prep.STANDARD, standard)
        write_jsonl(prep.CALIBRATION, [{"prompt_id": f"c/{i}"} for i in range(276)])

    monkeypatch.setattr(build_standard, "build_and_lock", build)
    monkeypatch.setattr(prep, "check_manifests", lambda: None)
    monkeypatch.setattr(engine, "_run_divergence", lambda *a: {"summary": {}})
    monkeypatch.setattr(engine, "summarize_hier_trace", lambda *a, **kw: {"all": {"checks": 1}})

    def worker(arm, study, prompts, dest, *, manifest_sha, smoke=False, trace_path=None):
        # Smoke and traces intentionally have different times from measured records.
        latency = 999 if smoke or trace_path else (3 if arm.name == "bf16" else 1)
        rows = [dict(p, status="ok", latency_s=latency, completion_tokens=1, token_ids=[1],
                     arm=arm.name, batch_size=arm.batch_size, manifest_sha256=manifest_sha,
                     correct=None, cap_hit=False,
                     backend={"synthetic": False, "backend": "sglang"}) for p in prompts]
        if trace_path:
            write_jsonl(trace_path, [])
        write_jsonl(dest / "records.jsonl", rows)
        return rows, [dict(dataset=p["dataset"], elapsed_s=latency) for p in prompts]

    monkeypatch.setattr(engine, "_run_arm_subprocess", worker)
    steps = {cmd[-1]: name for name, cmd in prep.commands() if cmd[0] == "run"}

    def run(command):
        args = shlex.split(command[-1])
        stage = steps.get(command[-1], "demo")
        calls.append(stage)
        if stage in ("bf16", "tokens"):
            dest = "/runs/q276/bf16/records.jsonl" if stage == "bf16" else "/" + prep.TOKENS
            volume.files[dest] = b"".join(
                json.dumps(dict(r, token_ids=[1], completion_ids=[1], prompt_ids=[0], arm="bf16",
                                status="ok", manifest_sha256=hashlib.sha256(
                                    volume.files["/" + prep.CALIBRATION]).hexdigest())).encode() + b"\n"
                for r in read_jsonl(prep.CALIBRATION)
            )
        elif stage == "head":
            src, dest = args[2:4]
            for key, value in list(volume.files.items()):
                if key.startswith("/" + src + "/"):
                    volume.files[key.replace(src, dest)] = value
            volume.files[f"/{dest}/head_variant.json"] = b'{"method":"INT8 symmetric"}'
        elif stage != "demo":
            plan = prepare.main(["--dry-run", *args[2:]])
            prefix = "/" + plan.output
            proof = {"plan": plan.to_dict(), "calibration_prompt_ids": [f"c/{i}" for i in range(276)],
                     "calibration_file_sha256": hashlib.sha256(volume.files["/" + prep.TOKENS]).hexdigest()}
            volume.files[prefix + "/sglang_engine_prepare.json"] = json.dumps(proof).encode()
            volume.files[prefix + "/model.safetensors"] = b""
            volume.files[prefix + "/config.json"] = b"{}"
        else:
            assert args[:3] == ["-m", "sglang_engine.exp2_runner", "table1"]
            Path(live_inputs.DEMO).write_bytes(volume.files["/" + live_inputs.DEMO])
            engine.main(args[2:])
            for path in Path(args[args.index("--output") + 1]).rglob("*"):
                if path.is_file():
                    volume.files["/" + str(path)] = path.read_bytes()

    monkeypatch.setattr(prep, "run_modal", run)
    live.main(["demo", "--output", "one"])
    assert calls == ["bf16", "tokens", "replica", "head", "int4", "int8", "demo"]
    assert "STEVE lossy" in capsys.readouterr().out
    records = read_jsonl("one/demo/hier_d1/records.jsonl")
    assert len(records) == 12 and {r["dataset"] for r in records} == set(build_standard.STANDARD_COUNTS)
    with Path("one/demo/comparison.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["arm"] for r in rows] == list(live.DEMO_ARMS)
    assert [float(r["vs_bf16"]) for r in rows] == [1., 3., 3., 3.]
    assert Path("one/demo/comparison.png").read_bytes().startswith(b"\x89PNG")
    live.main(["demo", "--output", "two"])
    assert len(calls) == 8 and calls[-1] == "demo"
    assert json.loads(Path("one/run.json").read_text())["run"] != json.loads(Path("two/run.json").read_text())["run"]
    volume.files["/" + prep.STANDARD] = b"stale"
    with pytest.raises(ValueError, match="refusing to overwrite"):
        live.main(["demo", "--output", "three"])
    assert len(calls) == 8


def test_retrieval_rejects_foreign_measurements(tmp_path):
    volume = MemoryVolume()
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, [{"prompt_id": "p"}])
    job, = live.jobs("demo")
    summary = {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "arms": list(job.arms())}
    volume.files["/trial/summary.json"] = json.dumps(summary).encode()
    volume.files["/trial/bf16/records.jsonl"] = b'{"prompt_id":"other"}'
    with pytest.raises(ValueError, match="Unpaired"):
        live.retrieve(volume, "trial", tmp_path / "download", job, manifest)


def test_profile_requires_matching_manifest_and_real_backends(tmp_path):
    volume = MemoryVolume()
    job, = live.jobs("profiling")
    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, [{"prompt_id": "p"}])
    result = dict(model=engine.MODEL, replica_precision="nvfp4",
                  manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                  backend={role: dict(backend="sglang", synthetic=False) for role in ("target", "replica")})
    volume.files["/trial/profile.json"] = json.dumps(result).encode()
    assert live.retrieve(volume, "trial", tmp_path / "ok", job, manifest) == result
    result["backend"]["replica"]["synthetic"] = True
    volume.files["/trial/profile.json"] = json.dumps(result).encode()
    with pytest.raises(ValueError, match="profile"):
        live.retrieve(volume, "trial", tmp_path / "synthetic", job, manifest)
    result["backend"]["replica"]["synthetic"] = False
    result["manifest_sha256"] = "stale"
    volume.files["/trial/profile.json"] = json.dumps(result).encode()
    with pytest.raises(ValueError, match="profile"):
        live.retrieve(volume, "trial", tmp_path / "stale", job, manifest)


def test_batch_wall_time_counts_each_group_once(tmp_path):
    from scripts import live_report

    names = ("bf16_b2", "direct_w8_int8_d0_b2", "r3_hier_w8_int4_d0_b2")
    batch, = live.jobs("batch")
    arms = {name: batch.arms()[name] for name in names}
    job = SimpleNamespace(name="batch", mode="batch", arms=lambda: arms)
    for arm, seconds in zip(names, (4, 2, 1), strict=True):
        write_jsonl(tmp_path / arm / "records.jsonl", [
            dict(prompt_id=str(i), completion_tokens=5, latency_s=seconds) for i in range(2)
        ])
        write_json(tmp_path / arm / "groups.json", [
            dict(prompt_ids=["0", "1"], elapsed_s=seconds, dataset="gsm8k"),
        ])
    live_report.timing(tmp_path, job, {"traces": {}, "trace_vs_timed": {}})
    with (tmp_path / "comparison.csv").open() as stream:
        row = list(csv.DictReader(stream))[-1]
    assert float(row["tokens_per_s"]) == 10
    assert float(row["vs_bf16"]) == 4 and float(row["vs_direct"]) == 2


def test_grade_and_latency_exports(tmp_path):
    from scripts import live_report

    grades = {}
    for panel, tasks in (("standard", ("gsm8k", "mbpp", "humaneval")), ("untouched", ("svamp", "bigcodebench"))):
        for arm in ("bf16", "hier_d1"):
            rows = [dict(dataset=task, correct=arm == "bf16" or task != "svamp") for task in tasks]
            write_jsonl(tmp_path / panel / arm / "records_graded.jsonl", rows + [dict(dataset="chat", correct=None)])
        grades[panel] = live_report.task_scores(tmp_path / panel, ("bf16", "hier_d1"))
    live_report.accuracy(tmp_path, grades)
    with (tmp_path / "accuracy.csv").open() as stream:
        assert float(list(csv.DictReader(stream))[1]["change_vs_bf16_pp"]) == -20
    live_report.profile(tmp_path, {role: {"points": [{"width": 4, "latency_s": .003}]}
                                   for role in ("target", "replica")})
    assert (tmp_path / "latency.png").is_file()
