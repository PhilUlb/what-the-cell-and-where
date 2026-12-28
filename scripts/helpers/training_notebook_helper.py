"""Verify static canonical teaching excerpts against the sole executable sources."""

import ast
import hashlib

import nbformat

from .path_helper import LAB_ROOT

LEARNING_NOTEBOOKS = ("04_pytorch_unet.ipynb", "05_training.ipynb", "06_mlflow.ipynb")


def canonical_source(path, symbol):
    """Read one top-level definition, including its decorators, from actual bytes."""
    source = (LAB_ROOT / path).read_text()
    node = next(
        node for node in ast.parse(source).body if getattr(node, "name", None) == symbol
    )
    start = min([node.lineno, *[item.lineno for item in node.decorator_list]])
    return "\n".join(source.splitlines()[start - 1 : node.end_lineno])


def verify_learning_notebooks():
    """Fail on stale excerpts, executable implementation or executed source cells."""
    count, seen = 0, set()
    for name in LEARNING_NOTEBOOKS:
        notebook = nbformat.read(LAB_ROOT / name, as_version=4)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                if cell.execution_count is not None or cell.outputs:
                    raise ValueError(f"Source notebook is executed: {name}.")
                forbidden = (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.Lambda,
                    ast.For,
                    ast.While,
                    ast.If,
                    ast.With,
                    ast.Try,
                )
                if any(
                    isinstance(node, forbidden)
                    for node in ast.walk(ast.parse(cell.source))
                ):
                    raise ValueError(f"Executable implementation is hidden in {name}.")
            record = cell.metadata.get("canonical_source")
            if record:
                expected = canonical_source(record["path"], record["symbol"])
                fenced = cell.source.split("```python\n", 1)[1].split("\n```", 1)[0]
                if (
                    fenced != expected
                    or hashlib.sha256(expected.encode()).hexdigest() != record["sha256"]
                ):
                    raise ValueError(
                        f"Teaching excerpt differs: {name}: {record['symbol']}."
                    )
                seen.add(record["symbol"])
                count += 1
    required = {
        "DoubleConv",
        "UNet",
        "train_step",
        "validation_step",
        "save_checkpoint",
        "load_checkpoint",
        "configure_tracking",
        "start_tracked_run",
        "log_configuration",
        "log_epoch_metrics",
        "compare_runs",
        "retrieve_checkpoint",
    }
    if not required <= seen:
        raise ValueError(f"Missing essential visible source: {sorted(required - seen)}")
    return {
        "status": "passed",
        "notebooks": len(LEARNING_NOTEBOOKS),
        "excerpts": count,
        "symbols": sorted(seen),
    }
