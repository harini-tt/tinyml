"""Reconstruct the measured source package in a fresh directory, checking every file."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

BASE = Path(__file__).resolve().parent
REPO = BASE.parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["ddtree", "scaling"])
    parser.add_argument("inputs", type=Path, help="Directory containing the locked ACL JSONL inputs")
    parser.add_argument("out", type=Path, help="New staging directory")
    args = parser.parse_args()
    root = BASE / args.study
    manifest = (root / "package-manifest.json").read_bytes()
    digest = (root / "build.sha256").read_text().strip()
    if sha256(manifest).hexdigest() != digest:
        raise ValueError("Manifest digest mismatch")
    entries = json.loads(manifest)
    sources = {}
    for key, checksum in entries.items():
        p = Path(key)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(key)
        if p.parts[0] == "acl-inputs":
            source = args.inputs / p.relative_to("acl-inputs")
        elif key in ("ref_LICENSE", "ref_NOTICE"):
            source = BASE / key.replace("ref_", "DLoop-")
        elif key == "ref_model.py":
            source = BASE / "ddtree" / "runner" / p
        else:
            source = root / "runner" / p
            if not source.is_file():
                source = REPO / p
        content = source.read_bytes()
        if key == "ref_NOTICE":
            # Restore the upstream notice's trailing space, stripped in our repository.
            content = content.replace(b"license terms.\n", b"license terms. \n", 1)
        if sha256(content).hexdigest() != checksum:
            raise ValueError(f"File differs from measured version: {source}")
        sources[p] = content
    args.out.mkdir(parents=True, exist_ok=False)
    for p, content in sources.items():
        path = args.out / p
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)
    for name in ("package-manifest.json", "build.sha256"):
        shutil.copyfile(root / name, args.out / name)
    print(f"Staged {len(entries)} files in {args.out} ({digest})")


if __name__ == "__main__":
    main()
