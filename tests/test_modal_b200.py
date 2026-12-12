"""Worker startup must not depend on files available only to the local launcher."""

import shutil
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest


def test_hardware_check_imports_without_repository_or_ml_dependencies(tmp_path):
    source = Path(__file__).resolve().parents[1] / "scripts/modal_b200.py"
    shutil.copyfile(source, tmp_path / source.name)
    # A fresh interpreter with only the launcher file recreates the check image's
    # layout. Block ML imports even when they happen to be installed locally.
    script = dedent("""\
        import importlib.abc
        import importlib.util
        import sys
        import modal

        class NoMLImports(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'sglang_engine', 'sglang', 'torch', 'transformers'}:
                    raise ModuleNotFoundError(fullname)

        sys.meta_path.insert(0, NoMLImports())
        modal.is_local = lambda: False
        spec = importlib.util.spec_from_file_location('modal_b200', 'modal_b200.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        calls = []
        module.subprocess.run = lambda *args, **kwargs: calls.append((args, kwargs))
        module.check.local()
        assert len(calls) == 1
        args, kwargs = calls[0]
        assert args[0][0] == 'nvidia-smi'
        assert kwargs['check'] is True
        print('Isolated worker startup and hardware check passed')
    """)
    result = subprocess.run(
        [sys.executable, "-I", "-c", script], cwd=tmp_path,
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "hardware check passed" in result.stdout


def load_launcher():
    import importlib.util

    source = Path(__file__).resolve().parents[1] / "scripts/modal_b200.py"
    spec = importlib.util.spec_from_file_location("modal_b200_under_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("entry", [["run.py"], ["-m", "benchmarks.evaluate"]])
def test_a_preempted_run_restarts_but_a_finished_run_is_protected(tmp_path, entry):
    module = load_launcher()
    command = [*entry, "--study", "s.toml", "run", "--plan", "p.jsonl", "--output", "runs/a"]

    assert module.set_aside_interrupted(command, tmp_path) is None  # Nothing there yet.
    unfinished = tmp_path / "runs" / "a"
    unfinished.mkdir(parents=True)
    (unfinished / "records.jsonl").write_text("{}\n")
    aside = module.set_aside_interrupted(command, tmp_path)
    # The partial rows are kept under another name and the output path is free again.
    assert aside.name == "a.interrupted-1" and (aside / "records.jsonl").exists()
    assert not unfinished.exists()

    unfinished.mkdir()
    assert module.set_aside_interrupted(command, tmp_path).name == "a.interrupted-2"

    finished = tmp_path / "runs" / "a"
    finished.mkdir()
    (finished / "summary.json").write_text("{}")
    assert module.set_aside_interrupted(command, tmp_path) is None and finished.exists()
    # Other commands are never touched.
    assert module.set_aside_interrupted(["-m", "sglang_engine.prepare", "--output", "runs/a"], tmp_path) is None


def test_console_output_is_copied_to_a_log_named_after_the_run(tmp_path):
    module = load_launcher()
    assert module.console_log(["run.py", "run", "--output", "runs/a"], tmp_path) == tmp_path / "logs" / "a.log"
    assert module.console_log(["-m", "sglang_engine.prepare"], tmp_path) is None  # No run name to log under.

    (tmp_path / "say.py").write_text("import sys\nprint('to stdout')\nprint('to stderr', file=sys.stderr)\n")
    log = tmp_path / "logs" / "a.log"
    module.run_logged(["say.py"], tmp_path, log)
    module.run_logged(["say.py"], tmp_path, log)  # A second attempt adds to the same log.
    assert log.read_text().count("to stdout") == 2 and log.read_text().count("to stderr") == 2

    (tmp_path / "fail.py").write_text("print('before the failure')\nraise SystemExit(3)\n")
    try:
        module.run_logged(["fail.py"], tmp_path, log)
    except subprocess.CalledProcessError as error:
        assert error.returncode == 3
    else:
        raise AssertionError("a failing command must raise")
    assert "before the failure" in log.read_text()
