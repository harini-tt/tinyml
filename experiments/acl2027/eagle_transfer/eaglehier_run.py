"""Single-request EAGLE-3 integration. Locked pilot and timed panels, each in a fresh server."""

from pathlib import Path
import math, json, sys, hashlib, subprocess
from collections import defaultdict
import eagle
from eagle import runner, get, read, digest, GRID, MODEL, TARGET
from experiments.acl2027.validate import validate as validate_dflash

ROOT = Path("runs/eh")
CONFIG = {"hier": (32, 0), "relaxed": (64, 1), "early": (48, 0)}
PLUGIN = Path("sglang_plugin/tinyml_sglang")


def fingerprint():
    paths = [
        Path(__file__),
        Path(eagle.__file__),
        PLUGIN / "plugin.py",
        PLUGIN / "eagle_hier.py",
        PLUGIN / "worker.py",
        PLUGIN / "shared_prefill.py",
    ]
    return {p.name: digest(p) for p in paths}


def ident(name):
    return hashlib.sha256((name + "/17/replica_dflash").encode()).hexdigest()[:32]


def choose():
    return get(eagle.E / "selection.json")["winner"]


def panel(pilot):
    rows = read(eagle.PANEL)
    if not pilot:
        return rows
    smoke = read("acl-inputs/smoke.jsonl")
    assert [x["prompt_id"] for x in rows[:4]] == get(eagle.PILOT)
    data = smoke + rows[:4]
    # Test the next prediction after a forced replacement with independent
    # BF16 prefill on the committed prefix. No prompt reuse is enabled.
    r = smoke[8]
    seen = read("eagle-ref/dsmoke17/direct/records.jsonl")[8]
    for length in (2, 4):
        data.append(
            dict(
                r,
                prompt_id=f"fresh/{length}",
                input_ids=r["input_ids"] + seen["token_ids"][:length],
                cap=1,
            )
        )
    return data


def run(name, mode):
    ispilot = mode == "pilot"
    dest = ROOT / mode / name
    K, delta = CONFIG[name]
    setting = choose()
    steps, k, w = GRID[setting]
    args = runner.arguments(
        [
            "--out",
            str(dest),
            "--panel",
            "standard",
            "--arm",
            "replica_dflash",
            "--temp",
            "0",
            "--seed",
            "17",
        ]
    )
    stock = runner.configure

    def configure(a, check=True):
        argv, env, role, cfg = stock(a, check)

        def flag(key, value):
            argv[argv.index("--" + key) + 1] = str(value)

        flag("speculative-algorithm", "EAGLE3")
        flag("speculative-draft-model-path", eagle.DRAFT)
        flag("speculative-draft-model-quantization", "unquant")
        flag("speculative-num-draft-tokens", w)
        flag("context-length", 1536)
        argv += [
            "--speculative-num-steps",
            str(steps),
            "--speculative-eagle-topk",
            str(k),
            "--disable-overlap-schedule",
        ]
        env = {k: v for k, v in env.items() if not k.startswith(("STEVE_", "TINYML_"))}
        env.update(
            SGLANG_ENABLE_OVERLAP_PLAN_STREAM="0",
            STEVE_EAGLE="1",
            STEVE_EAGLE_EMBED="1",
            TINYML_HIER_MODE="hier",
            TINYML_HIER_TARGET=MODEL,
            TINYML_HIER_TARGET_REVISION=TARGET,
            TINYML_HIER_BUFFER=str(K),
            TINYML_HIER_DELTA=str(delta),
            TINYML_HIER_SHARED_PREFILL="1",
            TINYML_HIER_CHECK_PREFILL_KV=str(int(ispilot)),
            TINYML_HIER_PIPELINE="0",
        )
        if name == "early":
            env.update(
                TINYML_HIER_MARGIN="0.5",
                TINYML_HIER_RISK_CAP="0.5",
                TINYML_HIER_RISK_MIN_TOKENS="8",
            )
        if ispilot:
            env["STEVE_EAGLE_AUDIT"] = str((dest / "audit.jsonl").resolve())
            if delta == 0:
                env["STEVE_EAGLE_FORCE"] = json.dumps(
                    {ident("smoke/sample2"): 0, ident("smoke/sample3"): 2}
                )
        return argv, env, "steve_eagle", cfg

    runner.configure = configure
    original = runner.selection

    def select(a):
        rows, eos, lock = original(a)
        if ispilot:
            rows = panel(True)
            for r in rows:
                r["rid"] = ident(r["prompt_id"])
        return rows, eos, lock

    runner.selection = select
    args.eagle3 = dict(
        kind=name,
        mode=mode,
        setting=setting,
        params=[steps, k, w],
        revision=eagle.REV,
        weights=eagle.WEIGHTS,
        code=fingerprint(),
    )
    runner.run(args)


def validate(name, mode):
    pilot = mode == "pilot"
    root = ROOT / mode / name
    cfg = get(root / "configuration.json")
    done = get(root / "complete.json")
    rows = read(root / "records.jsonl")
    resolved = get(root / "resolved.json")
    K, delta = CONFIG[name]
    assert cfg["args"]["eagle3"]["code"] == fingerprint()
    assert cfg["args"]["eagle3"]["params"] == list(GRID[choose()])
    assert cfg["role"] == "steve_eagle" and cfg["env"]["TINYML_HIER_TARGET"] == MODEL
    assert cfg["env"]["TINYML_HIER_TARGET_REVISION"] == TARGET
    assert (
        int(cfg["env"]["TINYML_HIER_BUFFER"]) == K
        and float(cfg["env"]["TINYML_HIER_DELTA"]) == delta
    )
    assert cfg["gpu"] == done["gpu"] == get(eagle.BASE / "validated.json")["gpu"]
    assert (
        resolved["speculative_algorithm"] == "EAGLE3"
        and resolved["disable_radix_cache"]
    )
    assert resolved["disable_overlap_schedule"] and resolved["kv_cache_dtype"] == "bf16"
    assert resolved["speculative_draft_model_quantization"] is None
    assert (
        resolved["quantization"] == "compressed-tensors"
        and "replica-nvfp4-a16" in resolved["model_path"]
    )
    assert done["records_sha256"] == digest(root / "records.jsonl")
    assert done["tokens"] == sum(r["n"] for r in rows)
    assert len(rows) == done["n"] == (18 if pilot else 464)
    log = root.with_suffix(".log").read_text(errors="replace")
    assert "STEVE with EAGLE3" in log and "tinyml shared BF16 prefill active" in log
    assert f"verified copies={pilot}" in log and "FINISHED ARM" in log
    eos = set(cfg["eos"])
    for x, p in zip(rows, panel(pilot), strict=True):
        assert (
            x["prompt_id"] == p["prompt_id"]
            and x["n"] == len(x["token_ids"])
            and x["cap"] == p["cap"]
        )
        assert x["prompt_tokens"] == len(p["input_ids"]) and 0 < x["n"] <= p["cap"]
        assert (
            x["cached"] in (0, None)
            and math.isfinite(x["seconds"])
            and x["seconds"] > 0
        )
        assert x["ended"] == (x["token_ids"][-1] in eos) and not eos.intersection(
            x["token_ids"][:-1]
        )
        assert x["ended"] or x["n"] == x["cap"]
        assert x["seed"] == 17 and x["temperature"] == 0
        assert x["n"] == 1 or 0 < x["checks"] <= x["n"] - 1 <= x["checks"] * K
    audit = {}
    if pilot:
        known = read("eagle-ref/dsmoke17/direct/records.jsonl") + read(
            "eagle-ref/dpilot17/direct/records.jsonl"
        )
        assert all(
            x["prompt_id"] == p["prompt_id"] and x["token_ids"][0] == p["token_ids"][0]
            for x, p in zip(rows[:16], known, strict=True)
        )
        same = sum(x["token_ids"] == p["token_ids"] for x, p in zip(rows[:16], known))
        assert (
            rows[4]["ended"]
            and rows[4]["n"] == 2
            and rows[5]["n"] == 1
            and rows[6]["n"] == 2
        )
        trace = defaultdict(list)
        for tr in read(root / "audit.jsonl"):
            if not tr["rid"].startswith("warmup"):
                trace[tr["rid"]].append(tr)
        repaired = 0
        forced = []
        replays = []
        checked = 0
        inner = 0
        deviations = 0
        early_count = 0
        for x in rows:
            seq = x["token_ids"][:1]
            assert len(trace[x["rid"]]) == x["checks"]
            for tr in trace[x["rid"]]:
                assert (
                    tr["start"] == x["prompt_tokens"] + len(seq) - 1
                    and tr["anchor"] == seq[-1]
                )
                assert 0 < sum(tr["rounds"]) == len(tr["proposed"]) <= K
                inner += len(tr["rounds"])
                if name == "early":
                    assert len(tr["risks"]) == len(tr["rounds"])
                    risks = [
                        round(sum(max(0.0, 1.0 - gap / 0.5) for gap in gs) * 1000)
                        for gs in tr["path_gaps"]
                    ]
                    assert risks == tr["risks"]
                    hits = [
                        i
                        for i in range(1, len(risks) + 1)
                        if sum(tr["rounds"][:i]) >= 8 and sum(risks[:i]) >= 500
                    ]
                    assert tr["early"] == bool(hits) and (
                        not hits or hits == [len(risks)]
                    )
                    early_count += int(tr["early"])
                assert tr["graph_replays"] > 0
                recomputed = []
                accepted = 0
                for a, b, gap in zip(
                    tr["proposed"], tr["top"], tr["gaps"], strict=True
                ):
                    if a == b or (
                        delta and a not in eos and b not in eos and gap <= delta
                    ):
                        recomputed.append(a)
                        accepted += 1
                        deviations += int(a != b)
                    else:
                        recomputed.append(b)
                        break
                assert tr["accepted"] == accepted and tr["emitted"] == recomputed
                seq += recomputed
                checked += len(recomputed)
                if tr["forced"] is not None:
                    assert accepted == tr["forced"] and tr["repair"]
                    forced.append(accepted)
                repaired += int(tr["repair"])
                if tr["replay"] is not None:
                    replays.append(tr["replay"])
            assert seq == x["token_ids"]
        assert sorted(forced) == ([] if delta else [0, 2])
        if not delta:
            assert same >= 10 and len(replays) > 0
            for j, length in enumerate((2, 4)):
                assert (
                    rows[9 + j]["token_ids"][: length + 1]
                    == rows[8]["token_ids"][: length + 1]
                )
                assert rows[16 + j]["token_ids"][0] == rows[9 + j]["token_ids"][length]
        else:
            assert deviations > 0
        if name == "early":
            assert early_count > 0
        audit = dict(
            early_count=early_count,
            checked=checked,
            forced=forced,
            repaired=repaired,
            replays=len(replays),
            inner_rounds=inner,
            max_relative=max((x[0] for x in replays), default=None),
            matches=sum(x[1] for x in replays),
            same_vs_direct=same,
            non_greedy_accepted=deviations,
        )
    else:
        assert (
            not (root / "audit.jsonl").exists()
            and "STEVE_EAGLE_FORCE" not in cfg["env"]
        )
    tokens = done["tokens"]
    seconds = sum(x["seconds"] for x in rows)
    checks = sum(x["checks"] for x in rows)
    return dict(
        name=name,
        setting=choose(),
        K=K,
        delta=delta,
        records=len(rows),
        tokens=tokens,
        tps=tokens / seconds,
        seconds=seconds,
        checks=checks,
        tau=(tokens - len(rows)) / checks,
        sha=done["records_sha256"],
        gpu=done["gpu"],
        passed=True,
        peak_mib=done["memory"]["peak_mib"]["decode"],
        **audit,
    )


def execute(name, mode):
    parent = ROOT / mode
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / name
    if mode == "full":
        assert (
            get(ROOT / "pilot" / f"{name}.json")["sha"]
            == validate(name, "pilot")["sha"]
        )
    if not (dest / "complete.json").exists():
        assert not dest.exists()
        with dest.with_suffix(".log").open("w") as f:
            subprocess.run(
                [sys.executable, "-u", __file__, "run", name, mode],
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )
    result = validate(name, mode)
    runner.dump(parent / f"{name}.json", result)
    print("VALIDATED", result, flush=True)


def dflash():
    for mode in ("smoke", "pilot", "full"):
        parent = ROOT / mode
        parent.mkdir(parents=True, exist_ok=True)
        dest = parent / "exact"
        log = dest.with_suffix(".log")
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "experiments.acl2027.run_arm",
            "--out",
            str(dest),
            "--panel",
            "smoke" if mode == "smoke" else "standard",
            "--arm",
            "hier_d0",
            "--temp",
            "0",
            "--seed",
            "17",
        ]
        if mode == "pilot":
            cmd += ["--ids", str(eagle.PILOT)]
        if not (dest / "complete.json").exists():
            assert not dest.exists()
            with log.open("w") as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True)
        result = validate_dflash(dest, log)
        assert result["gpu"] == get(eagle.BASE / "validated.json")["gpu"]
        assert result["records"] == {"smoke": 12, "pilot": 4, "full": 464}[mode]
        runner.dump(parent / "exact.json", result)
        print("DFLASH VALIDATED", mode, result, flush=True)


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        eagle.check_weights()
        if sys.argv[1] == "dflash":
            dflash()
        else:
            assert sys.argv[1] in ("pilot", "full")
            for name in sys.argv[2:]:
                execute(name, sys.argv[1])
