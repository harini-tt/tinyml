"""Prepare pinned evaluation inputs on CPU, then lock the worker package from the repo root."""
import argparse
from pathlib import Path
import json
from hashlib import sha256

CALIBRATION = "366caefc238e6969c80ac13758fefece6690ca30b8b85d5588c0b8ffdd8ecae6"
TOKENIZED = "98c4f628d204a06674a2df32af0fca0948f5887bc82f88b2025ed482bcd242b1"
REFERENCE = "3aee9d5665a4dd696913852ce6e4349b20b540aba1c5f83ea4fab61cf67bfdd4"


def calibration(args):
    from transformers import AutoTokenizer
    from experiments.acl2027.panels import read, write, digest
    from benchmarks.datasets import format_prompt

    assert digest(args.manifest) == CALIBRATION
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    rows = []
    for item in read(args.manifest):
        ids = tok.apply_chat_template(
            [{"role": "user", "content": format_prompt(item)}],
            enable_thinking=False, tokenize=True, return_dict=False, add_generation_prompt=True,
        )
        rows.append(dict(prompt_id=item['prompt_id'], dataset=item['dataset'], input_ids=ids,
                         cap=1024-len(ids), thinking=False))
    assert len(rows) == 32
    write(args.out, rows)
    assert digest(args.out) == TOKENIZED, "Calibration tokenization changed"


def reference(args):
    source = (args.checkout / "specforge/modeling/draft/dflash.py").read_text()
    # Remove only the registry import and decorator for a standalone reference module.
    source = source.replace("from .registry import register_draft", "").replace("@register_draft\n", "")
    assert sha256(source.encode()).hexdigest() == REFERENCE, "Wrong upstream DLoop revision"
    args.out.write_text(source)


def lock():
    inputs = Path("acl-inputs")
    info = json.loads((inputs / "inputs.json").read_text())
    paths = {inputs / x for x in info["hashes"]}
    paths.update(inputs / f"ref{seed}.jsonl" for seed in (17, 43, 109))
    for folder in ("steve", "benchmarks", "sglang_engine", "sglang_plugin", "experiments/acl2027", "configs"):
        paths.update(p for p in Path(folder).rglob("*") if p.suffix in {".py", ".toml", ".sh", ".json"})
    paths.update(Path(x) for x in (
        "requirements.txt", "requirements-gpu.txt", "tools/analyze.py", "tools/engaging/head_kernel.py",
        "tools/engaging_bench.py", "tools/engaging_stats.py", "experiments/studies/study.exp2.l40s.toml",
        "acl-inputs/inputs.json", "ref_model.py", "eagle-calibration.jsonl",
    ))
    hashes = {}
    for path in sorted(paths):
        assert not path.is_absolute() and ".." not in path.parts and not path.is_symlink()
        hashes[str(path)] = sha256(path.read_bytes()).hexdigest()
    assert hashes["ref_model.py"] == REFERENCE and hashes["eagle-calibration.jsonl"] == TOKENIZED
    for name, digest in info["hashes"].items():
        assert hashes[str(inputs / name)] == digest
    manifest = json.dumps(hashes, sort_keys=True, indent=2) + "\n"
    Path("package-manifest.json").write_text(manifest)
    Path("build.sha256").write_text(sha256(manifest.encode()).hexdigest() + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("calibration")
    c.add_argument("--tokenizer", type=Path, required=True)
    c.add_argument("--manifest", type=Path, default=Path("data/manifests/calibration.jsonl"))
    c.add_argument("--out", type=Path, default=Path("eagle-calibration.jsonl"))
    r = sub.add_parser("reference")
    r.add_argument("--checkout", type=Path, required=True)
    r.add_argument("--out", type=Path, default=Path("ref_model.py"))
    sub.add_parser("lock")
    args = parser.parse_args()
    if args.command == "lock":
        lock()
    elif args.command == "reference":
        reference(args)
    else:
        calibration(args)
