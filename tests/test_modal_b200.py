"""Worker startup must not depend on files available only to the local launcher."""

import shutil
import subprocess
import sys
from pathlib import Path
from textwrap import dedent


def test_hardware_check_imports_without_repository_or_ml_dependencies(tmp_path):
    source = Path(__file__).resolve().parents[1] / "modal_b200.py"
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
