"""Validate manually supplied original inputs without replacing their identity."""

import csv
import hashlib
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image

from .io_helper import _entry, _label, _sha256, _write_json
from .path_helper import DATA_URL, PREPARED_DIR, RAW_DIR, SETUP_DIR


class MissingInputsError(FileNotFoundError):
    """The manually downloaded inputs are not available yet."""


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
