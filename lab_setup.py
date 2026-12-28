"""Verify the local environment and manually supplied Sartorius inputs."""

import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image

LAB_ROOT = Path(__file__).resolve().parent
RAW_DIR = LAB_ROOT / "data/raw/sartorius"
PREPARED_DIR = LAB_ROOT / "data/inputs/sartorius"
SETUP_DIR = LAB_ROOT / "data/setup"
KERNEL_NAME = "what-the-cell-uv"
DATA_URL = (
    "https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation/data"
)


class MissingInputsError(FileNotFoundError):
    """The manually downloaded inputs are not available yet."""


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _label(path):
    return str(path.relative_to(LAB_ROOT) if path.is_relative_to(LAB_ROOT) else path)


def _entry(path, name):
    return {"path": name, "size_bytes": path.stat().st_size, "sha256": _sha256(path)}


def check_environment(output_dir=SETUP_DIR):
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
        "source_files": {
            name: _sha256(LAB_ROOT / name)
            for name in (
                ".python-version",
                "pyproject.toml",
                "uv.lock",
                "lab_setup.py",
                "lab_data.py",
                "lab.ipynb",
            )
        },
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


def _copy_unchanged(stream, target):
    """Create a prepared copy, refusing to overwrite different existing bytes."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        raise ValueError(f"Refusing a symbolic-link destination: {target}")
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            shutil.copyfileobj(stream, temporary)
        except BaseException:
            pending.unlink(missing_ok=True)
            raise
    try:
        if target.exists():
            if _sha256(target) != _sha256(pending):
                raise ValueError(
                    f"Existing prepared input differs from source: {target}"
                )
        else:
            pending.rename(target)
    finally:
        pending.unlink(missing_ok=True)


def _training_members(archive, flat_images=False):
    members = {}
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        logical = None
        if member.filename == "train.csv":
            logical = "train.csv"
        elif (
            len(path.parts) == 2 and path.parts[0] == "train" and path.suffix == ".png"
        ):
            logical = path.as_posix()
        elif flat_images and len(path.parts) == 1 and path.suffix == ".png":
            logical = f"train/{path.name}"
        if logical is not None and not member.is_dir():
            if logical in members:
                raise ValueError(f"Duplicate training entry in ZIP: {logical}")
            members[logical] = member
    return members


def prepare_original_inputs(raw_dir=RAW_DIR, prepared_dir=PREPARED_DIR):
    """Use unpacked inputs or selectively unpack a manually supplied Kaggle ZIP.

    Original downloads are never changed. Only train.csv and train/*.png are
    materialized; other competition collections remain inside the original ZIP.
    A separate train.zip alongside train.csv is also supported.
    """
    raw_dir, prepared_dir = Path(raw_dir).resolve(), Path(prepared_dir).resolve()
    if (raw_dir / "train.csv").is_file() and (raw_dir / "train").is_dir():
        return raw_dir, {"kind": "directory", "archives": []}
    archives = sorted(raw_dir.glob("*.zip"))
    bundles = []
    for path in archives:
        with ZipFile(path) as archive:
            if "train.csv" in archive.namelist():
                bundles.append(path)
    if len(bundles) > 1:
        raise ValueError(
            "Multiple Kaggle ZIPs contain train.csv; keep one input version."
        )
    separate_csv = not bundles and (raw_dir / "train.csv").is_file()
    if bundles:
        source = bundles[0]
    elif separate_csv and len(archives) == 1:
        source = archives[0]
    else:
        raise MissingInputsError(
            f"Place the Kaggle competition ZIP, or train.csv plus train/, in {raw_dir}. "
            f"Download manually with your own account: {DATA_URL}"
        )
    if separate_csv:
        with (raw_dir / "train.csv").open("rb") as stream:
            _copy_unchanged(stream, prepared_dir / "train.csv")
    with ZipFile(source) as archive:
        members = _training_members(archive, flat_images=bool(separate_csv))
        for name, member in sorted(members.items()):
            target = prepared_dir / name
            if not target.resolve().is_relative_to(prepared_dir):
                raise ValueError(f"Prepared input leaves its data directory: {name}")
            with archive.open(member) as stream:
                _copy_unchanged(stream, target)
    return prepared_dir, {
        "kind": "zip",
        "archives": [_entry(source, _label(source))],
    }


def _image_metadata(csv_path):
    images, rows = {}, 0
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "annotation", "width", "height", "cell_type"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"train.csv requires columns: {sorted(required)}")
        for row in reader:
            rows += 1
            image_id = row["id"]
            if not image_id or any(part in image_id for part in ("/", "\\", "..")):
                raise ValueError(f"Invalid image ID in CSV row {rows + 1}.")
            dimensions = (int(row["width"]), int(row["height"]), row["cell_type"])
            if (
                min(dimensions[:2]) <= 0
                or not row["annotation"]
                or not row["cell_type"]
            ):
                raise ValueError(f"Incomplete annotation metadata in row {rows + 1}.")
            if image_id in images and images[image_id] != dimensions:
                raise ValueError(f"Inconsistent image metadata for {image_id}.")
            images[image_id] = dimensions
    if not rows:
        raise ValueError("train.csv contains no annotations.")
    return images, rows


def verify_original_inputs(
    raw_dir=RAW_DIR,
    prepared_dir=PREPARED_DIR,
    output_dir=SETUP_DIR,
    allow_missing=False,
):
    """Validate input bytes without decoding RLE; preserve an established manifest.

    With allow_missing=True only absent inputs become a pending result. Corrupt
    inputs and integrity mismatches still fail. No fake manifest is generated.
    """
    output_dir = Path(output_dir)
    status_path = output_dir / "input_status.json"
    try:
        data_dir, source = prepare_original_inputs(raw_dir, prepared_dir)
        images, annotation_rows = _image_metadata(data_dir / "train.csv")
        missing = [
            image_id
            for image_id in images
            if not (data_dir / "train" / f"{image_id}.png").is_file()
        ]
        if missing:
            raise MissingInputsError(
                f"Missing {len(missing)} referenced training PNGs; first IDs: {missing[:10]}"
            )
        entries = [_entry(data_dir / "train.csv", "train.csv")]
        for image_id, metadata in sorted(images.items()):
            path = data_dir / "train" / f"{image_id}.png"
            with Image.open(path) as image:
                if image.format != "PNG" or image.size != metadata[:2]:
                    raise ValueError(f"PNG format/dimensions disagree with CSV: {path}")
                image.load()
            entries.append(_entry(path, f"train/{image_id}.png"))
        entries.sort(key=lambda item: item["path"])
        input_id = hashlib.sha256(
            json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        unexpected = sorted(
            path.name
            for path in (data_dir / "train").glob("*.png")
            if path.stem not in images
        )
        manifest_path = output_dir / "input_manifest.json"
        manifest = {
            "schema_version": 1,
            "created_at": datetime.now(UTC).isoformat(),
            "source_url": DATA_URL,
            "provisioning": "manual download with the reader's own Kaggle account",
            "independent_source_checksum_verified": False,
            "data_directory": _label(data_dir),
            "source": source,
            "input_id": input_id,
            "image_count": len(images),
            "annotation_rows": annotation_rows,
            "files": entries,
            "unexpected_images": unexpected,
        }
        existing = manifest_path.exists()
        if existing:
            recorded = json.loads(manifest_path.read_text())
            if recorded["files"] != entries or recorded["source"] != source:
                raise ValueError(
                    "Inputs changed relative to the established manifest; it was preserved."
                )
            if recorded["input_id"] != input_id:
                raise ValueError(
                    "The recorded input identity is inconsistent with its files."
                )
        else:
            _write_json(manifest_path, manifest)
        status = {
            "status": "ready",
            "input_id": input_id,
            "manifest": _label(manifest_path),
            "manifest_action": "verified" if existing else "created",
            "image_count": len(images),
            "annotation_rows": annotation_rows,
            "unexpected_images": unexpected,
        }
    except MissingInputsError as error:
        status = {"status": "pending", "message": str(error)}
        _write_json(status_path, status)
        if not allow_missing:
            raise
        return status
    except Exception as error:
        _write_json(status_path, {"status": "invalid", "message": str(error)})
        raise
    _write_json(status_path, status)
    return status


def execute_setup_notebook(allow_missing_inputs=False, *, include_data=False):
    """Run setup or full data validation in a fresh kernel, saving failure evidence."""
    import nbformat
    from jupyter_client.kernelspec import KernelSpecManager
    from nbclient import NotebookClient

    spec = KernelSpecManager().get_kernel_spec(KERNEL_NAME)
    expected_prefix = LAB_ROOT / ".venv"
    if not Path(spec.resource_dir).is_relative_to(expected_prefix):
        raise RuntimeError("The setup kernel must be installed under this Lab's .venv.")
    if Path(spec.argv[0]).parent != expected_prefix / "bin":
        raise RuntimeError("The kernel does not launch this Lab's interpreter.")
    notebook = nbformat.read(LAB_ROOT / "lab.ipynb", as_version=4)
    parameters = [
        cell
        for cell in notebook.cells
        if "setup-parameters" in cell.metadata.get("tags", [])
    ]
    if len(parameters) != 1:
        raise ValueError("Expected one explicit setup-parameters cell.")
    if include_data and allow_missing_inputs:
        raise ValueError("Full data validation requires the original inputs.")
    evidence_dir = LAB_ROOT / "data/ground_truth" if include_data else SETUP_DIR
    parameters[0].source = (
        f"allow_missing_inputs = {bool(allow_missing_inputs)!r}\n"
        f"environment_output_dir = {str(evidence_dir)!r}"
    )
    if not include_data:
        notebook.cells = [
            cell
            for cell in notebook.cells
            if "milestone-2" not in cell.metadata.get("tags", [])
        ]
    output = evidence_dir / (
        "environment.executed.ipynb" if allow_missing_inputs else "lab.executed.ipynb"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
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
            env={**os.environ, "IPYTHONDIR": str(SETUP_DIR / "ipython")},
        )
    finally:
        nbformat.write(notebook, output)
    return {
        "executed_notebook": _label(output),
        "inputs": json.loads((SETUP_DIR / "input_status.json").read_text()),
    }
