"""Expose the study's pinned target and drafter to offline SGLang config lookups."""
import argparse
from pathlib import Path
import tomllib


def create_hub(study, cache, destination):
    model = tomllib.loads(study.read_text())["models"]["qwen3_8b"]
    destination.mkdir()
    for name, rev_key in (("target", "revision"), ("head", "head_revision")):
        revision = model[rev_key]
        repo = "models--" + model[name].replace("/", "--")
        snapshots = cache / repo / "snapshots"
        if not (snapshots / revision / "config.json").is_file():
            raise FileNotFoundError(f"Missing pinned snapshot for {model[name]} at {revision}")
        local = destination / repo
        (local / "refs").mkdir(parents=True)
        (local / "snapshots").symlink_to(snapshots.resolve(), target_is_directory=True)
        (local / "blobs").symlink_to((cache / repo / "blobs").resolve(), target_is_directory=True)
        # SGLang's speculative algorithm resolver reads the config without passing a revision.
        (local / "refs" / "main").write_text(revision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "cache", "destination"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    create_hub(args.study, args.cache, args.destination)
