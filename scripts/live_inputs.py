"""Build locked panels and reuse compatible Modal exports without overwriting files."""

import hashlib
import json
from pathlib import Path

from scripts import prepare_l40s as prep
from steve.config import load_study
from steve.utils import read_jsonl, write_jsonl

OOD = "data/manifests/untouched_v1.jsonl"
DEMO = "data/manifests/steve-demo-v1.jsonl"


def demo_rows(rows):
    """Three deterministic prompts per task, preserving the manifest's order."""
    remaining = dict.fromkeys(("gsm8k", "humaneval", "mbpp", "chat"), 3)
    chosen = []
    for row in rows:
        if remaining[row["dataset"]]:
            chosen.append(row)
            remaining[row["dataset"]] -= 1
    if any(remaining.values()) or len({r["prompt_id"] for r in chosen}) != 12:
        raise ValueError("Expected 12 distinct prompts covering all four Standard tasks")
    return chosen


def build_panels(out, panels):
    from tools import build_standard, build_untouched

    if not Path(prep.STANDARD).exists():
        build_standard.build_and_lock()
    prep.check_manifests()
    files = {name: Path(name) for name in (prep.STANDARD, prep.CALIBRATION)}
    if DEMO in panels:
        files[DEMO] = out / "demo.jsonl"
        write_jsonl(files[DEMO], demo_rows(read_jsonl(prep.STANDARD)))
    if OOD in panels:
        if not Path(OOD).exists():
            print("Building Untouched (includes paid Modal CPU validation).", flush=True)
            build_untouched.build_and_lock()
        lock = json.loads(Path(OOD).with_suffix(".lock.json").read_text())
        if lock["manifest_sha256"] != hashlib.sha256(Path(OOD).read_bytes()).hexdigest():
            raise ValueError("Untouched manifest differs from its lock")
        files[OOD] = Path(OOD)
    return files


def read_optional(volume, path):
    try:
        return b"".join(volume.read_file("/" + path))
    except FileNotFoundError:
        return None


def sync_panels(volume, files):
    missing = {}
    for remote, local in files.items():
        current = read_optional(volume, remote)
        if current is None:
            missing[remote] = local
        elif current != local.read_bytes():
            raise ValueError(f"Remote /{remote} differs; refusing to overwrite it or mix prompt sets")
    if missing:
        with volume.batch_upload(force=False) as batch:
            for remote, local in missing.items():
                batch.put_file(local, f"/{remote}")


def checkpoint_dirs():
    return {
        "replica": f"{prep.REPLICA}-rebuilt",
        "head": f"{prep.REPLICA}-lmhead-w8",
        **{p: f"checkpoints/sglang/qwen3_8b-drafter-{p}" for p in ("int4", "int8")},
        **{f"replica-{p}": f"checkpoints/sglang/qwen3_8b-replica-{p}-q276-rebuilt"
           for p in ("int4", "int8")},
    }


def verified(volume, stage, ids, spec, token_hash):
    """Only skip stages with complete, matching output. Never download model shards."""
    if stage in ("bf16", "tokens"):
        path = "runs/q276/bf16/records.jsonl" if stage == "bf16" else prep.TOKENS
        blob = read_optional(volume, path)
        if blob is None:
            return False
        rows = [json.loads(line) for line in blob.splitlines()]
        if stage == "bf16":
            digest = hashlib.sha256(Path(prep.CALIBRATION).read_bytes()).hexdigest()
            valid = all(r.get("token_ids") and r.get("manifest_sha256") == digest
                        and r.get("arm") == "bf16" and r.get("status") == "ok" for r in rows)
        else:
            valid = all(r.get("prompt_ids") and r.get("completion_ids") for r in rows)
        if [r["prompt_id"] for r in rows] != ids or not valid:
            raise ValueError(f"Incomplete or mismatched calibration records: {path}")
        return True
    directory = checkpoint_dirs()[stage]
    proof = read_optional(volume, f"{directory}/sglang_engine_prepare.json")
    if proof is None:
        return False
    info = json.loads(proof)
    plan = info["plan"]
    draft = stage in ("int4", "int8")
    precision = "nvfp4" if stage in ("replica", "head") else stage.split("-")[-1]
    matches = (
        plan["source"] == spec["head" if draft else "target"]
        and plan["revision"] == spec["head_revision" if draft else "revision"]
        and plan["precision"] == precision
        and plan["role"] == ("drafter" if draft else "replica")
    )
    if not draft:
        matches &= (info["calibration_prompt_ids"] == ids and plan["algorithm"] == "gptq"
                    and plan["max_seq_length"] == 1024 and info["calibration_file_sha256"] == token_hash)
        if precision == "nvfp4":
            matches &= plan["scheme"] == "NVFP4A16"
    if stage == "head":
        variant = json.loads(read_optional(volume, f"{directory}/head_variant.json") or b"{}")
        matches &= variant.get("method", "").startswith("INT8")
    names = {Path(entry.path).name for entry in volume.listdir(f"/{directory}")}
    if not matches or "config.json" not in names or not any(n.endswith(".safetensors") for n in names):
        raise ValueError(f"Conflicting or incomplete export on volume: /{directory}")
    return True


def ensure_checkpoints(volume, precision=False):
    ids = [r["prompt_id"] for r in read_jsonl(prep.CALIBRATION)]
    spec = load_study(prep.STUDY)["models"]["qwen3_8b"]
    token_hash = None
    for stage, command in prep.commands(precision_sweep=precision):
        if command[0] != "run":
            continue  # Volume and panels were checked before starting billable work.
        if verified(volume, stage, ids, spec, token_hash):
            print(f"Reusing {stage}", flush=True)
        else:
            prep.run_modal(command)
            if not verified(volume, stage, ids, spec, token_hash):
                raise RuntimeError(f"Modal job did not produce the expected {stage} artifact")
        if stage == "tokens":
            token_hash = hashlib.sha256(read_optional(volume, prep.TOKENS)).hexdigest()
