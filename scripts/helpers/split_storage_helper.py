"""Persist immutable split bundles and the protected fixed-test reservation."""

import csv
import json
from pathlib import Path

from .io_helper import _csv, _digest
from .io_helper import _write_json as _json
from .partition_helper import _group_rows, check_assignments
from .path_helper import SPLIT_DIR

ASSIGNMENT_FIELDS = ("repeat", "fold", "image_id", "group_id", "role")


def save_split(assignments, images, metadata, source, output_dir=SPLIT_DIR):
    """Save immutable membership and source/configuration identity as plain files."""
    assignments = sorted(
        assignments, key=lambda row: (row["repeat"], row["fold"], row["image_id"])
    )
    checks = check_assignments(
        assignments, images, metadata["purpose"], metadata["test_image_ids"]
    )
    reference_path = Path(output_dir) / "frozen_test.json"
    if reference_path.exists():
        reference = _read_test_reference(reference_path)
        if (
            reference["input_id"] != metadata["input_id"]
            or reference["test_membership_id"] != checks["test_membership_id"]
        ):
            raise ValueError(
                "Cannot save assignments with a different frozen test set."
            )
    identity = {
        **metadata,
        "source_id": source["source_id"],
        "environment": {"python": source["python"], "packages": source["packages"]},
        "assignments_id": _digest(assignments),
    }
    split_id = _digest(identity)
    directory = Path(output_dir) / split_id
    recorded = {**identity, "schema_version": 1, "split_id": split_id}
    if directory.exists():
        old = json.loads((directory / "metadata.json").read_text())
        if old != recorded or _read_assignments(directory) != assignments:
            raise ValueError(
                f"Existing split bundle differs; it was preserved: {split_id}"
            )
    else:
        directory.mkdir(parents=True)
        _csv(directory / "assignments.csv", assignments, ASSIGNMENT_FIELDS)
        _json(directory / "metadata.json", recorded)
        _json(directory / "source_snapshot.json", source)
    _json(directory / "checks.json", checks)
    return {"split_id": split_id, "purpose": metadata["purpose"], **checks}


def _read_assignments(directory):
    with (directory / "assignments.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    return [
        {**row, "repeat": int(row["repeat"]), "fold": int(row["fold"])} for row in rows
    ]


def _read_test_reference(path):
    reference = json.loads(path.read_text())
    identity = {key: value for key, value in reference.items() if key != "reference_id"}
    if (
        _digest(identity) != reference["reference_id"]
        or _digest(reference["test_image_ids"]) != reference["test_membership_id"]
    ):
        raise ValueError("Frozen test reservation content identity is inconsistent.")
    return reference


def _test_reference(images, input_id, fraction, seed, output_dir):
    """Reuse a persistent test reservation and reject silent test-set changes."""
    from sklearn.model_selection import train_test_split

    output_dir = Path(output_dir)
    path = output_dir / "frozen_test.json"
    grouping_id = _digest(
        [{"image_id": row["image_id"], "sample_id": row["sample_id"]} for row in images]
    )
    expected = {
        "schema_version": 1,
        "input_id": input_id,
        "grouping_id": grouping_id,
        "grouping_rule": "exact full sample_id",
        "test_fraction_groups": fraction,
        "test_seed": seed,
    }
    if path.exists():
        reference = _read_test_reference(path)
        if any(reference[key] != value for key, value in expected.items()):
            raise ValueError(
                "Frozen test reservation differs from requested inputs/grouping/"
                "fraction/seed; it was preserved. Reuse its recorded parameters."
            )
        return reference
    # Preserve a test set established before the protected reservation existed.
    existing = []
    for metadata_path in sorted(output_dir.glob("*/metadata.json")):
        bundle = load_split(metadata_path.parent.name, input_id, images, output_dir)
        metadata = bundle["metadata"]
        if (
            metadata["parameters"]["test_fraction_groups"] != fraction
            or metadata["parameters"]["test_seed"] != seed
        ):
            raise ValueError(
                "Existing test reservation parameters differ; bundles were preserved."
            )
        existing.append(metadata["test_image_ids"])
    if existing:
        if any(ids != existing[0] for ids in existing):
            raise ValueError(
                "Existing bundles disagree on test membership; select a reference explicitly."
            )
        test_ids = existing[0]
    else:
        groups, labels = _group_rows(images)
        _, test_groups = train_test_split(
            groups,
            test_size=fraction,
            stratify=[labels[group] for group in groups],
            random_state=seed,
        )
        test_ids = sorted(
            row["image_id"] for row in images if row["sample_id"] in set(test_groups)
        )
    identity = {
        **expected,
        "test_image_ids": test_ids,
        "test_membership_id": _digest(test_ids),
    }
    return {**identity, "reference_id": _digest(identity)}


def load_split(split_id, input_id, images, output_dir=SPLIT_DIR):
    """Load and validate saved membership without generating a new assignment."""
    if len(split_id) != 64 or any(c not in "0123456789abcdef" for c in split_id):
        raise ValueError("Expected a content-derived split ID.")
    directory = Path(output_dir) / split_id
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata["input_id"] != input_id or metadata["inventory_id"] != _digest(images):
        raise ValueError("Saved split does not match these original inputs/inventory.")
    rows = _read_assignments(directory)
    identity = {
        key: value
        for key, value in metadata.items()
        if key not in {"schema_version", "split_id"}
    }
    if (
        metadata["split_id"] != split_id
        or _digest(identity) != split_id
        or _digest(rows) != metadata["assignments_id"]
    ):
        raise ValueError("Saved split content identity is inconsistent.")
    source = json.loads((directory / "source_snapshot.json").read_text())
    if _digest(source["files"]) != metadata["source_id"]:
        raise ValueError("Saved generator source snapshot is inconsistent.")
    checks = check_assignments(
        rows, images, metadata["purpose"], metadata["test_image_ids"]
    )
    reference_path = Path(output_dir) / "frozen_test.json"
    if reference_path.exists():
        reference = _read_test_reference(reference_path)
        if (
            reference["input_id"] != input_id
            or checks["test_membership_id"] != reference["test_membership_id"]
        ):
            raise ValueError("Saved split differs from the frozen test reservation.")
    return {"metadata": metadata, "assignments": rows, "checks": checks}
