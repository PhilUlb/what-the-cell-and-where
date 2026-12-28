"""Replay saved derived-reference and partition identities without training."""

import csv
import json

from .annotation_helper import ANNOTATION_POLICY, read_annotations
from .input_helper import verify_original_inputs
from .io_helper import _digest
from .path_helper import DATA_ROOT, GROUND_TRUTH_DIR, INVENTORY_DIR, LAB_ROOT, SPLIT_DIR
from .split_storage_helper import _read_test_reference, load_split


def verify_saved_data(allow_missing=False):
    """Verify original bytes, unique derived references, and saved partitions."""
    inputs = verify_original_inputs(allow_missing=allow_missing)
    if inputs["status"] == "pending":
        return inputs
    if not (GROUND_TRUTH_DIR / "milestone2.json").exists():
        raise FileNotFoundError(
            "Run 01_data_preparation.ipynb before checking prepared data."
        )
    result = json.loads((GROUND_TRUTH_DIR / "milestone2.json").read_text())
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
    manifest = json.loads((DATA_ROOT / "setup/input_manifest.json").read_text())
    annotations = read_annotations(LAB_ROOT / manifest["data_directory"])
    inventory = json.loads((INVENTORY_DIR / "summary.json").read_text())
    with (INVENTORY_DIR / "instances.csv").open(newline="") as stream:
        instances = list(csv.DictReader(stream))
    for row in instances:
        for key in row.keys() - {"image_id"}:
            row[key] = int(row[key])
    expected = {
        (image_id, item["source_row"])
        for image_id, image in annotations.items()
        for item in image["annotations"]
    }
    actual = [(row["image_id"], row["source_row"]) for row in instances]
    removed = [
        item for image in annotations.values() for item in image["duplicate_instances"]
    ]
    with (INVENTORY_DIR / "duplicate_instances.csv").open(newline="") as stream:
        recorded_removed = [
            {
                **row,
                "source_row": int(row["source_row"]),
                "duplicate_of_row": int(row["duplicate_of_row"]),
            }
            for row in csv.DictReader(stream)
        ]
    if (
        len(actual) != len(expected)
        or set(actual) != expected
        or _digest(instances) != inventory["instances_id"]
        or inventory["annotation_policy"] != ANNOTATION_POLICY
        or inventory["original_annotation_count"] != inputs["annotation_rows"]
        or inventory["annotation_count"] != len(expected)
        or inventory["removed_duplicate_count"] != len(removed)
        or inventory["duplicate_instances"] != removed
        or recorded_removed != removed
    ):
        raise ValueError(
            "Derived unique instances or duplicate-row provenance disagree with originals."
        )
    saved = {
        name: load_split(split["split_id"], inputs["input_id"], images)
        for name, split in result["splits"].items()
    }
    reference = _read_test_reference(SPLIT_DIR / "frozen_test.json")
    test_ids = {bundle["checks"]["test_membership_id"] for bundle in saved.values()}
    if test_ids != {reference["test_membership_id"]}:
        raise ValueError("Protocols disagree on fixed test membership.")
    baseline_dev = {
        row["image_id"]
        for row in saved["baseline"]["assignments"]
        if row["role"] != "test"
    }
    final_train = {
        row["image_id"]
        for row in saved["final"]["assignments"]
        if row["role"] == "train"
    }
    if final_train != baseline_dev:
        raise ValueError("Final training does not cover the complete development pool.")
    return {
        "status": "passed",
        "input_id": inputs["input_id"],
        "derived_instances": len(expected),
        "removed_duplicate_count": len(removed),
        "split_ids": {
            name: bundle["metadata"]["split_id"] for name, bundle in saved.items()
        },
        "checks": {name: bundle["checks"] for name, bundle in saved.items()},
    }


def development_image_ids(result):
    """Return the saved development membership for notebook exploration."""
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
    baseline = load_split(
        result["splits"]["baseline"]["split_id"], result["input_id"], images
    )
    return [row["image_id"] for row in baseline["assignments"] if row["role"] != "test"]


def input_directory():
    """Resolve the actual unpacked/materialized inputs from the verified manifest."""
    manifest = json.loads((DATA_ROOT / "setup/input_manifest.json").read_text())
    return LAB_ROOT / manifest["data_directory"]
