"""Grade Engaging code completions in fresh, network-isolated CPU containers."""
import argparse
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from steve.utils import read_jsonl, write_json, write_jsonl
from tools.engaging_bench import MAN, METHODS, check_records, digest
from tools.engaging_stats import summarize


def container_command(image):
    return ["apptainer", "exec", "--containall", "--cleanenv", "--net", "--network", "none",
            "--no-mount", "home,cwd,hostfs,bind-paths", "--pwd", "/tmp", str(image), "python", "-I", "-B", "-"]


def evaluate(cmd, program, cwd, env):
    # No captured model output is needed. The parent enforces a wall clock timeout.
    limits = ("import resource\n"
              "resource.setrlimit(resource.RLIMIT_CPU, (5,5))\n"
              "resource.setrlimit(resource.RLIMIT_AS, (512*1024**2,512*1024**2))\n"
              "resource.setrlimit(resource.RLIMIT_FSIZE,(1024**2,1024**2))\n"
              "resource.setrlimit(resource.RLIMIT_NPROC,(1,1))\n")
    try:
        # A separate namespace retains the normal module-level execution semantics.
        wrapped = (limits + "try:\n    exec(compile(" + repr(program) +
                   ", '<answer>', 'exec'), {'__name__':'__main__'})\n"
                   "except BaseException:\n    raise SystemExit(21)\nraise SystemExit(20)\n")
        r = subprocess.run(cmd, input=wrapped, text=True, cwd=cwd, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
    except subprocess.TimeoutExpired:
        return False
    if r.returncode in (20, 21):
        return r.returncode == 20
    if r.returncode in (-9, -24, 137, 152):
        return False  # The resource limit killed the isolated interpreter.
    raise RuntimeError(f"Grader terminated outside the test harness with status {r.returncode}")



def grade_tables(image, dest, phase, method_files, grade_dir, *, task_ids=None):
    """Grade any matched panel against the repository's isolated official tests."""
    problems = {p["prompt_id"]:p for p in read_jsonl(MAN / f"{phase}.jsonl")}
    if task_ids is not None:
        if not task_ids or len(set(task_ids)) != len(task_ids) or not set(task_ids) <= problems.keys():
            raise ValueError("Grading subset must contain unique IDs in the locked manifest")
        problems = {key: problems[key] for key in task_ids}
    # Apptainer build/run options can carry site-specific binds or environment overrides.
    env = {k:v for k,v in os.environ.items() if not k.startswith(("APPTAINER", "SINGULARITY"))}
    cmd = container_command(image)
    rows = {}
    with TemporaryDirectory() as tmp:
        # Fail before grading if container startup or isolation is unavailable.
        policy = ("import os,socket\n"
                  f"assert not os.path.exists({str(dest)!r})\n"
                  f"assert os.readlink('/proc/self/ns/net') != {os.readlink('/proc/self/ns/net')!r}\n"
                  "assert {name for _, name in socket.if_nameindex()} <= {'lo'}\n")
        if not evaluate(cmd, policy, tmp, env) or evaluate(cmd, "raise AssertionError('control')", tmp, env):
            raise RuntimeError("Container isolation or grading controls failed")
        grade_dir.mkdir()
        write_json(grade_dir / "grader.json", {"image":image.name, "sha256":digest(image),
                                               "panel":phase, "manifest_sha256":digest(MAN / f"{phase}.jsonl")})
        for name, path in method_files.items():
            chosen = read_jsonl(path)
            check_records(chosen, list(problems))
            for r in chosen:
                p = problems[r["prompt_id"]]
                if p["dataset"] in {"humaneval", "mbpp"}:
                    program = p["prompt"] + r["completion"] + "\n\n" + p["test"] + f"\ncheck({p['entry_point']})\n"
                    r["correct"] = evaluate(cmd, program, tmp, env)
            rows[name] = chosen
            write_jsonl(grade_dir / f"{name}.jsonl", chosen)
    return rows


def publish_grades(image, dest, phase, files, analyze, *, task_ids=None):
    """Publish only a complete score set, and reuse a result with matching raw inputs."""
    final = dest / "graded"
    raw_hashes = {name: digest(path) for name, path in files.items()}
    proof = {"records": raw_hashes, "image": digest(image), "panel": digest(MAN / f"{phase}.jsonl")}
    if task_ids is not None:
        proof["task_ids"] = list(task_ids)
    if (final / "inputs.json").is_file():
        if json.loads((final / "inputs.json").read_text()) != proof or not (final / "paired.json").is_file():
            raise ValueError("Existing grades do not match the current study")
        return
    with TemporaryDirectory(dir=dest, prefix=".grading-") as tmp:
        staging = Path(tmp) / "graded"
        rows = grade_tables(image, dest, phase, files, staging, task_ids=task_ids)
        write_json(staging / "paired.json", analyze(rows))
        write_json(staging / "inputs.json", proof)
        try:
            staging.rename(final)
        except OSError:
            # Another complete grader may have won the same atomic rename.
            if not (final / "inputs.json").is_file() or json.loads((final / "inputs.json").read_text()) != proof:
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--panel", choices=["evaluation", "confirmation"], required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    dest = args.run.resolve()
    files = {name:dest / name / "records.jsonl" for name in METHODS}
    publish_grades(args.image.resolve(strict=True), dest, args.panel, files, summarize)


if __name__ == "__main__":
    main()
