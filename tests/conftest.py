"""Make the SGLang plugin importable in tests without installing it.

Several test modules import `tinyml_sglang` directly; in the locked uv environment the
plugin is not installed (the Modal job installs it in the GPU image), so its source
directory goes on the path here.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sglang_plugin"))
