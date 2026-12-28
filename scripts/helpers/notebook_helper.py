"""Execute a specified work-block notebook in a fresh project kernel."""

import os
from datetime import UTC, datetime
from pathlib import Path

import nbformat
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient

from .io_helper import _label, _sha256, _write_json
from .path_helper import KERNEL_NAME, LAB_ROOT
from .provenance_helper import source_paths


def execute_notebook(notebook_name, output_dir, *, parameter_tag=None, parameters=None):
    """Run ordered cells, record actual sources, and retain evidence even on errors."""
    spec = KernelSpecManager().get_kernel_spec(KERNEL_NAME)
    expected_prefix = LAB_ROOT / ".venv"
    if not Path(spec.resource_dir).is_relative_to(expected_prefix):
        raise RuntimeError(
            "The notebook kernel must be installed under this Lab's .venv."
        )
    if Path(spec.argv[0]).parent != expected_prefix / "bin":
        raise RuntimeError(
            "The notebook kernel does not launch this Lab's interpreter."
        )
    source = LAB_ROOT / notebook_name
    notebook = nbformat.read(source, as_version=4)
    if parameters is not None:
        cells = [
            cell
            for cell in notebook.cells
            if parameter_tag in cell.metadata.get("tags", [])
        ]
        if len(cells) != 1:
            raise ValueError(f"Expected one explicit {parameter_tag!r} parameter cell.")
        cells[0].source = "\n".join(
            f"{name} = {value!r}" for name, value in parameters.items()
        )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{source.stem}.executed.ipynb"
    report = {
        "status": "running",
        "started_at": datetime.now(UTC).isoformat(),
        "source_notebook": _label(source),
        "executed_notebook": _label(output),
        "source_files": {name: _sha256(LAB_ROOT / name) for name in source_paths()},
        "kernel": KERNEL_NAME,
        "working_directory": str(LAB_ROOT),
    }
    client = NotebookClient(
        notebook,
        kernel_name=KERNEL_NAME,
        timeout=600,
        allow_errors=False,
        resources={"metadata": {"path": str(LAB_ROOT)}},
        ipython_hist_file=":memory:",
    )
    try:
        client.execute(
            cwd=str(LAB_ROOT),
            env={**os.environ, "IPYTHONDIR": str(output_dir / "ipython")},
        )
        report["status"] = "passed"
        report["code_cells"] = sum(cell.cell_type == "code" for cell in notebook.cells)
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        nbformat.write(notebook, output)
        report["finished_at"] = datetime.now(UTC).isoformat()
        _write_json(output_dir / f"{source.stem}.execution.json", report)
    return report
