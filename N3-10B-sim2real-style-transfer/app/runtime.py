"""Portable source resolution and inference interpreter selection."""
import os
import shutil
import sys
from pathlib import Path, PureWindowsPath


def resolve_source(root, source):
    root = Path(root).resolve()
    original = (root / source["local_path"]).resolve()
    if original.is_relative_to(root) and original.is_file():
        return original
    # Preserve original protocol bytes/hashes, including Windows paths, on Linux.
    name = PureWindowsPath(source.get("file_name", source["local_path"])).name
    return root / "outputs/demo_assets/sources" / name


def inference_python(root):
    override = os.environ.get("SIM2REAL_PYTHON")
    if override:
        found = shutil.which(override) or (override if Path(override).is_file() else None)
        if not found:
            raise ValueError("SIM2REAL_PYTHON không trỏ đến Python hợp lệ.")
        return Path(found)
    for relative in (".venv/Scripts/python.exe", ".venv/bin/python"):
        candidate = Path(root) / relative
        if candidate.is_file():
            return candidate
    return Path(sys.executable)
