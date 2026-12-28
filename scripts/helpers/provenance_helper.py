"""Fingerprint actual notebook, public-module, helper, and environment sources."""

import platform
from importlib.metadata import version

from .io_helper import _digest
from .path_helper import LAB_ROOT


def source_paths():
    """List concrete production/notebook/environment files with relative names."""
    return [
        ".python-version",
        "pyproject.toml",
        "uv.lock",
        *[path.name for path in sorted(LAB_ROOT.glob("[0-9][0-9]_*.ipynb"))],
        *[
            path.relative_to(LAB_ROOT).as_posix()
            for path in sorted((LAB_ROOT / "scripts").rglob("*.py"))
        ],
    ]


def source_identity():
    """Preserve actual source bytes, including every relevant helper and uncommitted edit."""
    snapshot = {name: (LAB_ROOT / name).read_text() for name in source_paths()}
    return {
        "source_id": _digest(snapshot),
        "files": snapshot,
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in (
                "numpy",
                "Pillow",
                "scikit-learn",
                "ipywidgets",
                "torch",
                "mlflow",
            )
        },
    }
