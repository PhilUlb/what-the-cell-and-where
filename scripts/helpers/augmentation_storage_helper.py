"""Materialize finite run-owned examples and verify their reference/provenance."""

import csv
import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from .annotation_helper import decode_rle, read_annotations
from .augmentation_helper import (
    PARAMETERS,
    _validate_sample,
    boundary_summary,
    transform_sample,
    validate_configuration,
)
from .io_helper import _digest, _sha256, _write_json
from .path_helper import DATA_ROOT, GROUND_TRUTH_DIR, INVENTORY_DIR
from .prepared_data_helper import input_directory, verify_saved_data
from .provenance_helper import source_identity
from .split_storage_helper import load_split


def load_context(split_id=None, repeat=0, fold=0):
    """Verify existing references, then load one immutable partition context."""
    verified = verify_saved_data()
    prepared = json.loads((GROUND_TRUTH_DIR / "milestone2.json").read_text())
    inventory = json.loads((INVENTORY_DIR / "summary.json").read_text())
    with (INVENTORY_DIR / "images.csv").open(newline="") as stream:
        images = list(csv.DictReader(stream))
    for row in images:
        for key in (
            "width",
            "height",
            "annotation_count",
            "original_annotation_count",
            "removed_duplicate_count",
            "foreground_pixels",
            "overlap_pixels",
            "maximum_overlap",
        ):
            row[key] = int(row[key])
    split_id = split_id or verified["split_ids"]["baseline"]
    bundle = load_split(split_id, verified["input_id"], images)
    assignments = {
        row["image_id"]: row
        for row in bundle["assignments"]
        if row["repeat"] == repeat and row["fold"] == fold
    }
    if not assignments:
        raise ValueError("The requested repeat/fold is absent from the saved split.")
    return {
        "input_id": verified["input_id"],
        "inventory": inventory,
        "split_id": split_id,
        "repeat": repeat,
        "fold": fold,
        "assignments": assignments,
        "images": {row["image_id"]: row for row in images},
        "annotations": read_annotations(input_directory()),
        "data_dir": input_directory(),
        "preparation": prepared,
    }


def original_sample(context, image_id):
    """Load one original grayscale image and its separate retained boolean masks."""
    annotation = context["annotations"][image_id]
    with Image.open(context["data_dir"] / "train" / f"{image_id}.png") as opened:
        image = np.asarray(opened.convert("L"), dtype=np.float32) / np.float32(255)
    sample = {
        "image": image,
        "masks": np.stack(
            [
                decode_rle(row["rle"], annotation["height"], annotation["width"])
                for row in annotation["annotations"]
            ]
        ),
        "instance_ids": np.array(
            [row["source_row"] for row in annotation["annotations"]], dtype=np.int64
        ),
        "validity": np.ones(image.shape, dtype=bool),
    }
    _validate_sample(sample)
    return sample


def array_identity(sample):
    """Hash typed array contents, independently of ZIP encoding or filesystem path."""
    return {
        name: hashlib.sha256(
            f"{array.dtype.str}:{array.shape}:".encode()
            + (
                np.packbits(array).tobytes()
                if array.dtype == bool
                else np.ascontiguousarray(array).tobytes()
            )
        ).hexdigest()
        for name, array in sample.items()
    }


def save_sample(path, sample):
    """Write lossless float32 pixels and separate bit-packed overlapping masks."""
    _validate_sample(sample)
    np.savez_compressed(
        path,
        image=sample["image"],
        mask_bits=np.packbits(sample["masks"], axis=2, bitorder="little"),
        instance_ids=sample["instance_ids"],
        validity_bits=np.packbits(sample["validity"], axis=1, bitorder="little"),
    )


def read_sample(path):
    """Restore the standalone training handoff without importing torch or MLflow."""
    with np.load(path, allow_pickle=False) as stored:
        image = stored["image"].copy()
        sample = {
            "image": image,
            "masks": np.unpackbits(
                stored["mask_bits"], count=image.shape[1], axis=2, bitorder="little"
            ).astype(bool),
            "instance_ids": stored["instance_ids"].copy(),
            "validity": np.unpackbits(
                stored["validity_bits"], count=image.shape[1], axis=1, bitorder="little"
            ).astype(bool),
        }
    _validate_sample(sample)
    return sample


def resolve_run(run_dir):
    """Keep writes below the ignored data root and outside preserved input records."""
    path = Path(run_dir).expanduser().resolve()
    if not path.is_relative_to(DATA_ROOT.resolve()) or path == DATA_ROOT.resolve():
        raise ValueError("The run directory must be a child of this Lab's data/ root.")
    for name in ("raw", "inputs", "inventory", "splits", "setup", "ground_truth"):
        if path.is_relative_to((DATA_ROOT / name).resolve()):
            raise ValueError(
                "Run outputs may not be written into preserved input/reference directories."
            )
    return path


def estimate_storage(context, recipes, image_ids):
    """Bound uncompressed output size before generation; reject oversized geometry."""
    total, count = 0, 0
    for recipe in recipes:
        config = recipe["configuration"]
        for image_id in image_ids:
            image = context["images"][image_id]
            height, width = image["height"], image["width"]
            instances = image["annotation_count"]
            for operation in config["operations"]:
                if not operation["enabled"] or operation["probability"] == 0:
                    continue
                if operation["name"] == "rotate90":
                    height = width = max(height, width)
                bounded_height, bounded_width = height, width
                if operation["name"] == "scale":
                    factor = operation["factor"]
                    factor = max(factor) if isinstance(factor, list) else factor
                    # Check the resize even when it returns to the original canvas.
                    bounded_height, bounded_width = (
                        max(height, round(height * factor)),
                        max(width, round(width * factor)),
                    )
                    if not operation["keep_size"]:
                        # Preserve the larger canvas if an operation can be skipped.
                        height, width = bounded_height, bounded_width
                if (
                    bounded_height * bounded_width > 4_194_304
                    or bounded_height * bounded_width * instances > 268_435_456
                ):
                    raise ValueError(
                        "Requested geometry exceeds the bounded sample-size contract."
                    )
            variants = config["variants_per_image"]
            total += variants * (
                height * width * (5 + instances / 8) + instances * 8 + 65536
            )
            count += variants
    return {"sample_count": count, "estimated_uncompressed_bytes": int(total)}


def _validate_request(context, recipes, image_ids, purpose):
    if purpose not in ("diagnostic", "training"):
        raise ValueError("purpose must be diagnostic or training.")
    if (
        not isinstance(image_ids, (list, tuple))
        or not image_ids
        or len(set(image_ids)) != len(image_ids)
    ):
        raise ValueError("Supply a nonempty list of distinct original image IDs.")
    if any(key not in context["assignments"] for key in image_ids):
        raise ValueError("Unknown image for the selected split context.")
    for key in image_ids:
        role = context["assignments"][key]["role"]
        if role == "test" or (purpose == "training" and role != "train"):
            raise ValueError(
                "Augmentation may not consume test images or train on validation members."
            )
    if not recipes or len(recipes) > 20:
        raise ValueError("Supply between 1 and 20 explicitly selected recipes.")
    names = set()
    resolved = []
    for recipe in recipes:
        name = recipe["name"]
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", name)
            or name in names
        ):
            raise ValueError(
                "Recipe names must be distinct short lowercase identifiers."
            )
        config = validate_configuration(recipe["configuration"])
        if purpose == "training" and not any(
            op["enabled"] and op["probability"] > 0 for op in config["operations"]
        ):
            raise ValueError("Training runs require an enabled augmentation recipe.")
        names.add(name)
        resolved.append({"name": name, "configuration": config})
    return resolved


def materialize(
    context, recipes, image_ids, run_dir, purpose="diagnostic", max_bytes=1_073_741_824
):
    """Generate only the requested finite examples; never reuse an existing run."""
    recipes = _validate_request(context, recipes, image_ids, purpose)
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("max_bytes must be a positive finite integer.")
    estimate = estimate_storage(context, recipes, image_ids)
    if estimate["estimated_uncompressed_bytes"] > max_bytes:
        raise ValueError(f"Requested output estimate exceeds max_bytes: {estimate}")
    run_dir = resolve_run(run_dir)
    directory = run_dir / "augmentation"
    if directory.exists():
        raise FileExistsError(f"Existing run outputs were preserved: {directory}")
    print(
        f"Augmentation preparation: {estimate['sample_count']} selected samples; conservative uncompressed estimate {estimate['estimated_uncompressed_bytes']:,} bytes; budget {max_bytes:,} bytes."
    )
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "samples").mkdir()
    source = source_identity()
    _write_json(directory / "source_snapshot.json", source)
    _write_json(directory / "configuration.json", recipes)
    manifest = {
        "schema_version": 1,
        "purpose": purpose,
        "created_at": datetime.now(UTC).isoformat(),
        "input_id": context["input_id"],
        "inventory_id": context["inventory"]["inventory_id"],
        "annotation_policy": context["inventory"]["annotation_policy"],
        "split_id": context["split_id"],
        "repeat": context["repeat"],
        "fold": context["fold"],
        "source_id": source["source_id"],
        "environment": {
            "python": source["python"],
            "packages": source["packages"],
            "backend": "NumPy/Pillow CPU",
            "rng": "PCG64",
        },
        "recipes": recipes,
        "image_ids": sorted(image_ids),
        "estimate": estimate,
        "entries": [],
    }
    try:
        for image_id in sorted(image_ids):
            original = original_sample(context, image_id)
            metadata = context["images"][image_id]
            source_metadata = {
                "image_id": image_id,
                "group_id": metadata["sample_id"],
                "cell_type": metadata["cell_type"],
                "role": context["assignments"][image_id]["role"],
                "instance_ids": original["instance_ids"].tolist(),
                "summary": boundary_summary(original),
            }
            for recipe in recipes:
                for variant in range(recipe["configuration"]["variants_per_image"]):
                    sample, trace = transform_sample(
                        original, recipe["configuration"], image_id, variant
                    )
                    sample_id = _digest([recipe["name"], image_id, variant])[:24]
                    relative = f"samples/{sample_id}.npz"
                    save_sample(directory / relative, sample)
                    manifest["entries"].append(
                        {
                            "sample_id": sample_id,
                            "recipe": recipe["name"],
                            "variant": variant,
                            "source": source_metadata,
                            "trace": trace,
                            "summary": boundary_summary(sample),
                            "array_sha256": array_identity(sample),
                            "file": relative,
                            "size_bytes": (directory / relative).stat().st_size,
                            "file_sha256": _sha256(directory / relative),
                        }
                    )
        identity = _manifest_identity(manifest)
        manifest["content_id"] = _digest(identity)
        manifest["sample_bytes"] = sum(
            entry["size_bytes"] for entry in manifest["entries"]
        )
        if manifest["sample_bytes"] > max_bytes:
            raise ValueError("Actual sample bytes exceed the explicit run budget.")
        _write_json(directory / "manifest.json", manifest)
        check = verify_materialized(run_dir)
        _write_json(directory / "checks.json", check)
    except Exception as error:
        _write_json(
            directory / "checks.json",
            {"status": "failed", "error": f"{type(error).__name__}: {error}"},
        )
        raise
    return {
        "run_dir": str(run_dir),
        "content_id": manifest["content_id"],
        "sample_count": len(manifest["entries"]),
        "sample_bytes": manifest["sample_bytes"],
        "checks": check,
    }


def _manifest_identity(manifest):
    keys = (
        "input_id",
        "inventory_id",
        "annotation_policy",
        "split_id",
        "repeat",
        "fold",
        "source_id",
        "environment",
        "recipes",
        "purpose",
        "image_ids",
    )
    return {
        **{key: manifest[key] for key in keys},
        "entries": [
            {
                key: value
                for key, value in entry.items()
                if key not in ("file_sha256", "size_bytes")
            }
            for entry in manifest["entries"]
        ],
    }


def verify_materialized(run_dir):
    """Check every persisted pair and manifest identity, without rewriting outputs."""
    directory = resolve_run(run_dir) / "augmentation"
    manifest = json.loads((directory / "manifest.json").read_text())
    source = json.loads((directory / "source_snapshot.json").read_text())
    configuration = json.loads((directory / "configuration.json").read_text())
    if (
        _digest(source["files"]) != manifest["source_id"]
        or configuration != manifest["recipes"]
        or _digest(_manifest_identity(manifest)) != manifest["content_id"]
    ):
        raise ValueError(
            "Saved configuration, source snapshot, or manifest identity differs."
        )
    if (
        source["python"] != manifest["environment"]["python"]
        or source["packages"] != manifest["environment"]["packages"]
    ):
        raise ValueError("Source snapshot and saved environment metadata disagree.")
    expected = {
        (recipe["name"], image_id, variant)
        for recipe in manifest["recipes"]
        for image_id in manifest["image_ids"]
        for variant in range(recipe["configuration"]["variants_per_image"])
    }
    actual = {
        (entry["recipe"], entry["source"]["image_id"], entry["variant"])
        for entry in manifest["entries"]
    }
    if expected != actual or len(expected) != len(manifest["entries"]):
        raise ValueError("Saved examples do not cover the configured finite request.")
    if not manifest["entries"] or len(
        {entry["sample_id"] for entry in manifest["entries"]}
    ) != len(manifest["entries"]):
        raise ValueError("Missing or duplicate materialized examples.")
    total = 0
    for entry in manifest["entries"]:
        path = (directory / entry["file"]).resolve()
        if (
            not path.is_relative_to((directory / "samples").resolve())
            or _sha256(path) != entry["file_sha256"]
        ):
            raise ValueError("Materialized sample path/checksum differs.")
        sample = read_sample(path)
        if (
            array_identity(sample) != entry["array_sha256"]
            or boundary_summary(sample) != entry["summary"]
        ):
            raise ValueError("Materialized arrays or summary differ.")
        if not set(sample["instance_ids"].tolist()).issubset(
            entry["source"]["instance_ids"]
        ):
            raise ValueError("An augmented sample invented a source instance ID.")
        total += path.stat().st_size
        if path.stat().st_size != entry["size_bytes"]:
            raise ValueError("Materialized byte count differs.")
    if total != manifest["sample_bytes"]:
        raise ValueError("Run byte count differs.")
    return {
        "status": "passed",
        "content_id": manifest["content_id"],
        "samples_checked": len(manifest["entries"]),
        "sample_bytes": total,
    }


def example_recipes(seed):
    """Select individual operations and two finite diagnostic compositions."""
    names = ["identity", *PARAMETERS]
    recipes = [
        {
            "name": name,
            "configuration": {
                "seed": seed,
                "operations": [] if name == "identity" else [{"name": name}],
            },
        }
        for name in names
    ]
    for name, operations in (
        ("crop_then_elastic", [{"name": "crop"}, {"name": "elastic"}]),
        ("elastic_then_crop", [{"name": "elastic"}, {"name": "crop"}]),
    ):
        recipes.append(
            {"name": name, "configuration": {"seed": seed, "operations": operations}}
        )
    return recipes


def representative_ids(context):
    """Choose one fixed middle-count training example per cell type, not by quality."""
    result = []
    for cell_type in sorted({row["cell_type"] for row in context["images"].values()}):
        candidates = sorted(
            [
                row
                for image_id, row in context["images"].items()
                if row["cell_type"] == cell_type
                and context["assignments"][image_id]["role"] == "train"
            ],
            key=lambda row: (row["annotation_count"], row["image_id"]),
        )
        result.append(candidates[len(candidates) // 2]["image_id"])
    return result
