"""Verify the local interpreter and real float32 MPS forward/backward arithmetic."""

import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from .io_helper import _sha256, _write_json
from .path_helper import CHECKS_DIR, LAB_ROOT
from .provenance_helper import source_paths


def check_environment(output_dir=CHECKS_DIR):
    """Check this Lab's interpreter and actual MPS arithmetic, saving evidence."""
    import numpy as np
    import torch

    report = {
        "checked_at": datetime.now(UTC).isoformat(),
        "status": "checking",
        "python": platform.python_version(),
        "executable": sys.executable,
        "prefix": sys.prefix,
        "working_directory": str(Path.cwd()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {
            name: version(name)
            for name in (
                "torch",
                "mlflow",
                "numpy",
                "Pillow",
                "nbclient",
                "nbformat",
                "ipykernel",
                "jupyter-client",
                "ruff",
                "ipywidgets",
                "scikit-learn",
                "jupyterlab",
            )
        },
        "source_files": {name: _sha256(LAB_ROOT / name) for name in source_paths()},
        "mps": {
            "built": torch.backends.mps.is_built(),
            "available": torch.backends.mps.is_available(),
            "fallback_environment": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        },
    }
    try:
        if Path(sys.prefix).resolve() != (LAB_ROOT / ".venv").resolve():
            raise RuntimeError(
                "Run from this Lab's uv environment, not another Python."
            )
        if (
            platform.python_version()
            != (LAB_ROOT / ".python-version").read_text().strip()
        ):
            raise RuntimeError("The running Python does not match .python-version.")
        report["hardware"] = {
            key: subprocess.check_output(["sysctl", "-n", key], text=True).strip()
            for key in ("machdep.cpu.brand_string", "hw.memsize")
        }
        if not report["mps"]["available"]:
            raise RuntimeError("MPS is unavailable; a CPU import is not an MPS check.")
        x = torch.from_numpy(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        x = x.to("mps").requires_grad_()
        result = x.square().sum()
        result.backward()
        torch.mps.synchronize()
        torch.testing.assert_close(result.cpu(), torch.tensor(14.0), rtol=0, atol=0)
        torch.testing.assert_close(
            x.grad.cpu(), torch.tensor([2.0, 4.0, 6.0]), rtol=0, atol=0
        )
        np.testing.assert_array_equal(x.grad.cpu().numpy(), [2.0, 4.0, 6.0])
        report["mps"].update(
            device=str(result.device),
            dtype=str(result.dtype),
            result=result.item(),
            gradient=x.grad.cpu().tolist(),
        )
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        _write_json(Path(output_dir) / "environment.json", report)
    return report
