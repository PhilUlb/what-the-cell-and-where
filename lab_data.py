"""Validate Sartorius instances, persist grouped partitions, and display masks."""

import colorsys
import csv
import hashlib
import html
import io
import json
import platform
from collections import Counter, defaultdict
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from lab_setup import LAB_ROOT, RAW_DIR, verify_original_inputs

DATA_ROOT = LAB_ROOT / "data"
INVENTORY_DIR = DATA_ROOT / "inventory"
SPLIT_DIR = DATA_ROOT / "splits"
GROUND_TRUTH_DIR = DATA_ROOT / "ground_truth"
METADATA_FIELDS = (
    "width",
    "height",
    "cell_type",
    "sample_id",
    "sample_date",
    "plate_time",
    "elapsed_timedelta",
)
ASSIGNMENT_FIELDS = ("repeat", "fold", "image_id", "group_id", "role")
ANNOTATION_POLICY = {
    "name": "remove_exact_per_image_pixel_duplicates",
    "version": 1,
    "retention": "first original CSV row",
    "partial_overlaps": "preserved",
}


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def source_identity():
    """Preserve actual source bytes, including relevant uncommitted changes."""
    names = (
        "lab_data.py",
        "lab_setup.py",
        "pyproject.toml",
        "uv.lock",
        ".python-version",
    )
    snapshot = {name: (LAB_ROOT / name).read_text() for name in names}
    return {
        "source_id": _digest(snapshot),
        "files": snapshot,
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("numpy", "Pillow", "scikit-learn", "ipywidgets")
        },
    }


def _rle_runs(annotation, height, width):
    """Validate one-based runs and return zero-based half-open intervals."""
    if height <= 0 or width <= 0:
        raise ValueError("Mask dimensions must be positive.")
    try:
        values = np.array([int(token) for token in annotation.split()], dtype=np.int64)
    except (ValueError, OverflowError) as error:
        raise ValueError("RLE tokens must be representable integers.") from error
    if not len(values) or len(values) % 2:
        raise ValueError("RLE must contain nonempty start/length pairs.")
    starts, lengths = values[::2] - 1, values[1::2]
    if np.any(starts < 0) or np.any(lengths <= 0):
        raise ValueError("RLE starts and lengths must be positive.")
    if np.any(starts >= height * width) or np.any(lengths > height * width - starts):
        raise ValueError("RLE extends outside image bounds.")
    ends = starts + lengths
    if np.any(starts[1:] < ends[:-1]):
        raise ValueError(
            "RLE runs must be sorted and non-overlapping within an instance."
        )
    return starts, ends


def decode_rle(annotation, height, width):
    """Decode one-based, row-major Sartorius runs into a separate boolean mask.

    Pixel 1 is [0, 0], pixel width is [0, width-1], and pixel width+1
    is [1, 0]. Do not use the column-major convention of other competitions.
    """
    starts, ends = _rle_runs(annotation, height, width)
    flat = np.zeros(height * width, dtype=bool)
    for start, end in zip(starts, ends, strict=True):
        flat[start:end] = True
    return flat.reshape(height, width)


def _distinct_annotations(image_id, image):
    """Keep the first row for each exact pixel set, merging adjacent RLE runs.

    Canonical intervals identify the decoded pixel set without allocating a dense
    mask for every row. Equivalently encoded strings therefore match exactly;
    partially overlapping masks remain separate. Keys are local to one image.
    """
    unique, removed, seen = [], [], {}
    for annotation in image["annotations"]:
        source_row = annotation["source_row"]
        try:
            starts, ends = _rle_runs(annotation["rle"], image["height"], image["width"])
        except ValueError as error:
            raise ValueError(
                f"Invalid annotation at {image_id}, CSV row {source_row}: {error}"
            ) from error
        intervals = []
        for start, end in zip(starts, ends, strict=True):
            start, end = int(start), int(end)
            if intervals and intervals[-1][1] == start:
                intervals[-1] = (intervals[-1][0], end)
            else:
                intervals.append((start, end))
        key = tuple(intervals)
        if key in seen:
            removed.append(
                {
                    "image_id": image_id,
                    "source_row": source_row,
                    "duplicate_of_row": seen[key],
                }
            )
        else:
            seen[key] = source_row
            unique.append(annotation)
    return unique, removed


def read_annotations(data_dir=RAW_DIR):
    """Return derived, image-local unique masks with original CSV provenance.

    Original files are read only. The first equivalent mask row is retained;
    removed rows map directly to that retained original row. Every raw RLE is
    structurally checked, including the rows removed from the derived reference.
    """
    images = {}
    with (Path(data_dir) / "train.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        reader = csv.DictReader(stream)
        required = {"id", "annotation", *METADATA_FIELDS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing annotation columns: {sorted(required)}")
        for source_row, row in enumerate(reader, 2):
            image_id = row["id"]
            if not image_id or any(token in image_id for token in ("/", "\\", "..")):
                raise ValueError(f"Invalid image ID in CSV row {source_row}.")
            metadata = {field: row[field] for field in METADATA_FIELDS}
            metadata.update(width=int(row["width"]), height=int(row["height"]))
            if not metadata["sample_id"] or not metadata["cell_type"]:
                raise ValueError(f"Missing grouping metadata in CSV row {source_row}.")
            image = images.setdefault(image_id, {**metadata, "annotations": []})
            if any(image[field] != metadata[field] for field in METADATA_FIELDS):
                raise ValueError(f"Inconsistent repeated-image metadata: {image_id}")
            image["annotations"].append(
                {"source_row": source_row, "rle": row["annotation"]}
            )
    if not images:
        raise ValueError("No annotated images found.")
    for image_id, image in images.items():
        image["original_annotation_count"] = len(image["annotations"])
        unique, removed = _distinct_annotations(image_id, image)
        image.update(annotations=unique, duplicate_instances=removed)
    return dict(sorted(images.items()))


def build_inventory(images, input_id, output_dir=INVENTORY_DIR):
    """Summarize derived unique instances and account for every original row."""
    rows, instances, duplicates = [], [], []
    areas = defaultdict(list)
    for image_id, image in sorted(images.items()):
        height, width = image["height"], image["width"]
        coverage = np.zeros((height, width), dtype=np.uint32)
        duplicates.extend(image["duplicate_instances"])
        for annotation in image["annotations"]:
            source_row = annotation["source_row"]
            try:
                mask = decode_rle(annotation["rle"], height, width)
            except ValueError as error:
                _json(
                    Path(output_dir) / "failure.json",
                    {
                        "input_id": input_id,
                        "image_id": image_id,
                        "source_row": source_row,
                        "error": str(error),
                    },
                )
                raise ValueError(
                    f"Invalid annotation at {image_id}, CSV row {source_row}: {error}"
                ) from error
            coverage += mask
            area = int(mask.sum())
            areas[image["cell_type"]].append(area)
            y, x = np.nonzero(mask)
            instances.append(
                {
                    "image_id": image_id,
                    "source_row": source_row,
                    "area_pixels": area,
                    "x_min": int(x.min()),
                    "y_min": int(y.min()),
                    "x_max_exclusive": int(x.max()) + 1,
                    "y_max_exclusive": int(y.max()) + 1,
                }
            )
        rows.append(
            {
                "image_id": image_id,
                "path": f"train/{image_id}.png",
                **{field: image[field] for field in METADATA_FIELDS},
                "annotation_count": len(image["annotations"]),
                "original_annotation_count": image["original_annotation_count"],
                "removed_duplicate_count": len(image["duplicate_instances"]),
                "foreground_pixels": int(np.count_nonzero(coverage)),
                "overlap_pixels": int(np.count_nonzero(coverage > 1)),
                "maximum_overlap": int(coverage.max()),
            }
        )
    groups = defaultdict(list)
    for row in rows:
        groups[row["sample_id"]].append(row)
    summary = {
        "schema_version": 2,
        "input_id": input_id,
        "inventory_id": _digest(rows),
        "image_count": len(rows),
        "annotation_count": len(instances),
        "original_annotation_count": sum(
            row["original_annotation_count"] for row in rows
        ),
        "removed_duplicate_count": len(duplicates),
        "instances_id": _digest(instances),
        "annotation_policy": ANNOTATION_POLICY,
        "cell_type_images": dict(
            sorted(Counter(row["cell_type"] for row in rows).items())
        ),
        "sample_groups": len(groups),
        "repeated_sample_groups": sum(len(group) > 1 for group in groups.values()),
        "sample_groups_spanning_dates": sum(
            len({row["sample_date"] for row in group}) > 1 for group in groups.values()
        ),
        "images_with_overlap": sum(row["overlap_pixels"] > 0 for row in rows),
        "overlap_pixels": sum(row["overlap_pixels"] for row in rows),
        "duplicate_instances": duplicates,
        "area_quantiles_pixels": {
            key: dict(
                zip(
                    ("min", "p25", "median", "p75", "max"),
                    np.quantile(value, [0, 0.25, 0.5, 0.75, 1]).tolist(),
                    strict=True,
                )
            )
            for key, value in sorted(areas.items())
        },
        "rle_convention": "one-based starts, positive lengths, row-major (height, width)",
        "overlap_policy": "Distinct instance masks retain partial overlaps; exact pixel duplicates are removed only from derived data.",
        "grouping_rule": "exact full sample_id; different sample identifiers are not proven independent",
    }
    output_dir = Path(output_dir)
    _csv(output_dir / "images.csv", rows, list(rows[0]))
    _csv(output_dir / "instances.csv", instances, list(instances[0]))
    _csv(
        output_dir / "duplicate_instances.csv",
        duplicates,
        ["image_id", "source_row", "duplicate_of_row"],
    )
    _json(output_dir / "summary.json", summary)
    return rows, summary


def _group_rows(images):
    groups = {}
    for row in images:
        group_id = row["sample_id"]
        cell_type = row["cell_type"]
        if group_id in groups and groups[group_id] != cell_type:
            raise ValueError(f"A sample_id spans multiple cell types: {group_id}")
        groups[group_id] = cell_type
    return sorted(groups), groups


def _assign(images, training, validation, test, fold=0):
    rows = []
    for image in sorted(images, key=lambda row: row["image_id"]):
        group = image["sample_id"]
        roles = [
            role
            for role, pool in (
                ("train", training),
                ("validation", validation),
                ("test", test),
            )
            if group in pool
        ]
        if len(roles) != 1:
            raise ValueError(f"Expected exactly one role for group {group}.")
        rows.append(
            {
                "repeat": 0,
                "fold": fold,
                "image_id": image["image_id"],
                "group_id": group,
                "role": roles[0],
            }
        )
    return rows


def check_assignments(assignments, images, purpose, frozen_test):
    """Reject missing images, related-image leakage, changed test sets, and bad CV."""
    expected = {row["image_id"]: row for row in images}
    if len(expected) != len(images):
        raise ValueError("Inventory image IDs must be unique.")
    contexts = defaultdict(list)
    for row in assignments:
        if row["repeat"] != 0 or row["role"] not in {"train", "validation", "test"}:
            raise ValueError("Invalid assignment role or repeat.")
        contexts[row["fold"]].append(row)
    required_folds = {0, 1, 2} if purpose == "grouped_cv3" else {0}
    if (
        purpose not in {"baseline_holdout", "grouped_cv3", "final_refit"}
        or set(contexts) != required_folds
    ):
        raise ValueError("Unexpected split purpose/fold coverage.")
    test_ids = set(frozen_test)
    if not test_ids or not test_ids < set(expected):
        raise ValueError(
            "Frozen test must be a nonempty proper subset of the inventory."
        )
    validations, training_counts, counts = Counter(), Counter(), {}
    types = {row["cell_type"] for row in images}
    for fold, rows in sorted(contexts.items()):
        ids = [row["image_id"] for row in rows]
        if len(ids) != len(set(ids)) or set(ids) != set(expected):
            raise ValueError("Split must cover every image exactly once per context.")
        group_roles = defaultdict(set)
        for row in rows:
            if row["group_id"] != expected[row["image_id"]]["sample_id"]:
                raise ValueError(
                    "Assignment group does not match the original full sample_id."
                )
            group_roles[row["group_id"]].add(row["role"])
        if any(len(roles) != 1 for roles in group_roles.values()):
            raise ValueError("Related-image group leakage across roles.")
        by_role = {
            role: [row for row in rows if row["role"] == role]
            for role in ("train", "validation", "test")
        }
        if {row["image_id"] for row in by_role["test"]} != test_ids:
            raise ValueError("Fixed test membership changed.")
        required_roles = (
            ("train", "test")
            if purpose == "final_refit"
            else ("train", "validation", "test")
        )
        for role in required_roles:
            if {
                expected[row["image_id"]]["cell_type"] for row in by_role[role]
            } != types:
                raise ValueError(
                    f"Missing required cell-type coverage in fold {fold}, role {role}."
                )
        if purpose == "final_refit" and by_role["validation"]:
            raise ValueError(
                "Final refit must use all development images without validation."
            )
        counts[str(fold)] = {
            role: {
                "images": len(items),
                "groups": len({row["group_id"] for row in items}),
                "cell_type_images": dict(
                    sorted(
                        Counter(
                            expected[row["image_id"]]["cell_type"] for row in items
                        ).items()
                    )
                ),
                "cell_type_groups": dict(
                    sorted(
                        Counter(
                            cell_type
                            for group, cell_type in _group_rows(
                                [expected[row["image_id"]] for row in items]
                            )[1].items()
                        ).items()
                    )
                ),
            }
            for role, items in by_role.items()
        }
        validations.update(row["image_id"] for row in by_role["validation"])
        training_counts.update(row["image_id"] for row in by_role["train"])
    development = set(expected) - test_ids
    if purpose == "grouped_cv3" and (
        set(validations) != development
        or any(
            validations[key] != 1 or training_counts[key] != 2 for key in development
        )
    ):
        raise ValueError(
            "Each development image must validate once and train twice in CV."
        )
    return {
        "status": "passed",
        "contexts": counts,
        "test_membership_id": _digest(sorted(test_ids)),
        "development_images": len(development),
    }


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


def create_splits(
    images,
    input_id,
    test_fraction=0.15,
    validation_fraction=0.15,
    seed=20261227,
    output_dir=SPLIT_DIR,
):
    """Reserve test groups once; prepare a baseline, three CV folds, and final fit.

    Fractions target original sample-group counts. Validation_fraction is relative
    to all groups, so the baseline aims at 70/15/15 with the default values.
    Cell-type stratification for holdouts is at group level; CV is at image level
    while retaining complete groups. No seed search or model outcomes are used.
    """
    from sklearn.model_selection import StratifiedGroupKFold, train_test_split

    if not 0 < test_fraction < 1 or not 0 < validation_fraction < 1 - test_fraction:
        raise ValueError(
            "Test and validation fractions must leave nonempty training data."
        )
    images = sorted(images, key=lambda row: row["image_id"])
    groups, labels = _group_rows(images)
    reference = _test_reference(images, input_id, test_fraction, seed, output_dir)
    frozen_ids = reference["test_image_ids"]
    test = {row["sample_id"] for row in images if row["image_id"] in set(frozen_ids)}
    development = set(groups) - test
    training, validation = train_test_split(
        sorted(development),
        test_size=validation_fraction / (1 - test_fraction),
        stratify=[labels[group] for group in sorted(development)],
        random_state=seed + 1,
    )
    if min(Counter(labels[group] for group in development).values()) < 3:
        raise ValueError(
            "Three-fold CV requires at least three development groups per cell type."
        )
    base = {
        "input_id": input_id,
        "inventory_id": _digest(images),
        "grouping_rule": "exact full sample_id",
        "annotation_policy": ANNOTATION_POLICY,
        "test_image_ids": frozen_ids,
        "test_membership_id": _digest(frozen_ids),
        "test_reference_id": reference["reference_id"],
        "parameters": {
            "test_fraction_groups": test_fraction,
            "baseline_validation_fraction_all_groups": validation_fraction,
            "test_seed": seed,
            "baseline_seed": seed + 1,
            "cv_seed": seed + 2,
            "cv_folds": 3,
        },
    }
    source = source_identity()
    baseline = _assign(images, set(training), set(validation), test)
    dev_images = [row for row in images if row["sample_id"] in development]
    cv = []
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + 2)
    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(
            np.zeros(len(dev_images)),
            [row["cell_type"] for row in dev_images],
            [row["sample_id"] for row in dev_images],
        )
    ):
        train_groups = {dev_images[index]["sample_id"] for index in train_idx}
        val_groups = {dev_images[index]["sample_id"] for index in val_idx}
        cv.extend(_assign(images, train_groups, val_groups, test, fold))
    contexts = {
        "baseline": (
            "baseline_holdout",
            baseline,
            "stratified train_test_split of unique sample groups",
        ),
        "cv3": ("grouped_cv3", cv, "StratifiedGroupKFold on development images"),
        "final": (
            "final_refit",
            _assign(images, development, set(), test),
            "entire development pool",
        ),
    }
    for purpose, rows, _ in contexts.values():
        check_assignments(rows, images, purpose, frozen_ids)
    reference_path = Path(output_dir) / "frozen_test.json"
    if not reference_path.exists():
        _json(reference_path, reference)
    return {
        name: save_split(
            rows,
            images,
            {**base, "purpose": purpose, "algorithm": algorithm},
            source,
            output_dir,
        )
        for name, (purpose, rows, algorithm) in contexts.items()
    }


def _image_layers(image_id, annotations, data_dir):
    image = annotations[image_id]
    with Image.open(Path(data_dir) / "train" / f"{image_id}.png") as opened:
        original = np.array(opened.convert("RGB"))
    if original.shape[:2] != (image["height"], image["width"]):
        raise ValueError("Image dimensions changed relative to annotations.")
    colors = np.zeros_like(original, dtype=np.float32)
    counts = np.zeros(original.shape[:2], dtype=np.uint32)
    outlines = np.zeros(original.shape[:2], dtype=bool)
    for index, row in enumerate(image["annotations"]):
        mask = decode_rle(row["rle"], image["height"], image["width"])
        color = (
            np.array(colorsys.hsv_to_rgb((index * 0.618033988749895) % 1, 0.85, 1))
            * 255
        )
        colors[mask] += color
        counts += mask
        interior = np.zeros_like(mask)
        interior[1:-1, 1:-1] = (
            mask[1:-1, 1:-1]
            & mask[:-2, 1:-1]
            & mask[2:, 1:-1]
            & mask[1:-1, :-2]
            & mask[1:-1, 2:]
        )
        outlines |= mask & ~interior
    foreground = counts > 0
    colors[foreground] /= counts[foreground, None]
    colors[outlines] *= 0.35
    return original, colors, foreground


def _blend(layers, opacity):
    if not 0 <= opacity <= 1:
        raise ValueError("Opacity must be between zero and one.")
    original, colors, foreground = layers
    result = original.copy()
    result[foreground] = np.rint(
        original[foreground] * (1 - opacity) + colors[foreground] * opacity
    ).astype(np.uint8)
    return Image.fromarray(result)


def render_overlay(image_id, opacity=0.45, data_dir=RAW_DIR):
    """Render unique derived instances in original geometry, retaining partial overlaps."""
    return _blend(
        _image_layers(image_id, read_annotations(data_dir), data_dir), opacity
    )


def _png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def create_mask_viewer(image_ids=None, opacity=0.45, data_dir=RAW_DIR):
    """Return a live image selector, opacity slider, original, and colored overlay."""
    import ipywidgets as widgets

    annotations = read_annotations(data_dir)
    ids = sorted(annotations if image_ids is None else image_ids)
    if not ids or any(image_id not in annotations for image_id in ids):
        raise ValueError("Select at least one valid annotated image.")
    selector = widgets.Dropdown(
        options=[
            (
                f"{annotations[key]['cell_type']} | {key} | {len(annotations[key]['annotations'])} cells",
                key,
            )
            for key in ids
        ],
        description="Image:",
        layout=widgets.Layout(width="100%", max_width="650px"),
    )
    slider = widgets.FloatSlider(
        value=opacity,
        min=0,
        max=1,
        step=0.05,
        description="Opacity:",
        continuous_update=False,
    )
    info = widgets.HTML()
    original_widget = widgets.Image(format="png", layout=widgets.Layout(width="100%"))
    overlay_widget = widgets.Image(format="png", layout=widgets.Layout(width="100%"))
    cache = {"image_id": None}

    def update(change=None):
        image_id = selector.value
        if cache["image_id"] != image_id:
            cache.update(
                image_id=image_id, layers=_image_layers(image_id, annotations, data_dir)
            )
            original_widget.value = _png(Image.fromarray(cache["layers"][0]))
        overlay_widget.value = _png(_blend(cache["layers"], slider.value))
        image = annotations[image_id]
        info.value = f"<b>{html.escape(image_id)}</b> · {html.escape(image['cell_type'])} · {len(image['annotations'])} derived instances · opacity {slider.value:.2f}<br>sample_id: {html.escape(image['sample_id'])}<br>{len(image['duplicate_instances'])} exact duplicate rows removed from {image['original_annotation_count']} original rows. Partial overlaps are preserved and display averaged colors. Colors identify instances within this image."

    selector.observe(update, names="value")
    slider.observe(update, names="value")
    update()
    panels = widgets.HBox(
        [
            widgets.VBox(
                [widgets.HTML("<b>Original image</b>"), original_widget],
                layout=widgets.Layout(width="49%"),
            ),
            widgets.VBox(
                [widgets.HTML("<b>Derived reference instances</b>"), overlay_widget],
                layout=widgets.Layout(width="49%"),
            ),
        ]
    )
    return widgets.VBox([selector, slider, info, panels])


def export_examples(images, baseline, data_dir=RAW_DIR, output_dir=GROUND_TRUTH_DIR):
    """Export sparse/dense development examples of every type, never test examples."""
    roles = {row["image_id"]: row["role"] for row in baseline["assignments"]}
    annotations = read_annotations(data_dir)
    examples = []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for cell_type in sorted({row["cell_type"] for row in images}):
        choices = sorted(
            (
                row
                for row in images
                if row["cell_type"] == cell_type and roles[row["image_id"]] != "test"
            ),
            key=lambda row: (row["annotation_count"], row["image_id"]),
        )
        for label, row in (("sparse", choices[0]), ("dense", choices[-1])):
            layers = _image_layers(row["image_id"], annotations, data_dir)
            pair = Image.new("RGB", (row["width"] * 2, row["height"] + 32), "white")
            pair.paste(Image.fromarray(layers[0]), (0, 32))
            pair.paste(_blend(layers, 0.45), (row["width"], 32))
            ImageDraw.Draw(pair).text(
                (8, 8),
                f"{cell_type} {label}: {row['image_id']} | {row['annotation_count']} unique instances | original / derived reference (opacity 0.45)",
                fill="black",
            )
            filename = f"{cell_type}-{label}-{row['image_id']}.png"
            pair.save(output_dir / filename)
            examples.append(
                {
                    "image_id": row["image_id"],
                    "cell_type": cell_type,
                    "kind": label,
                    "instances": row["annotation_count"],
                    "role": roles[row["image_id"]],
                    "file": filename,
                }
            )
    _json(output_dir / "examples.json", examples)
    return examples


def prepare_data(test_fraction=0.15, validation_fraction=0.15, seed=20261227):
    """Execute milestone-2 validation and assignment preparation, without training."""
    inputs = verify_original_inputs()
    manifest = json.loads((DATA_ROOT / "setup/input_manifest.json").read_text())
    data_dir = LAB_ROOT / manifest["data_directory"]
    annotations = read_annotations(data_dir)
    images, inventory = build_inventory(annotations, inputs["input_id"])
    if (
        len(images) != inputs["image_count"]
        or inventory["original_annotation_count"] != inputs["annotation_rows"]
        or inventory["annotation_count"] + inventory["removed_duplicate_count"]
        != inputs["annotation_rows"]
    ):
        raise ValueError("Inventory counts disagree with the established inputs.")
    splits = create_splits(
        images, inputs["input_id"], test_fraction, validation_fraction, seed
    )
    baseline = load_split(splits["baseline"]["split_id"], inputs["input_id"], images)
    examples = export_examples(images, baseline, data_dir)
    result = {
        "status": "passed",
        "input_id": inputs["input_id"],
        "inventory": inventory,
        "splits": splits,
        "examples": examples,
        "checked_at": datetime.now(UTC).isoformat(),
        "source_id": source_identity()["source_id"],
    }
    _json(GROUND_TRUTH_DIR / "milestone2.json", result)
    return result


def verify_saved_data():
    """Verify original bytes, unique derived references, and saved partitions."""
    inputs = verify_original_inputs()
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


def related_image_example(image_ids, data_dir=RAW_DIR, output_dir=GROUND_TRUTH_DIR):
    """Display two unchanged original views as evidence of a shared sample field."""
    from IPython.display import Image as DisplayImage

    if len(image_ids) != 2:
        raise ValueError("Select two original image IDs for the related-view example.")
    annotations = read_annotations(data_dir)
    metadata = [annotations[image_id] for image_id in image_ids]
    if metadata[0]["sample_id"] != metadata[1]["sample_id"]:
        raise ValueError("The evidence pair must share its full sample_id.")
    originals = []
    for image_id in image_ids:
        with Image.open(Path(data_dir) / "train" / f"{image_id}.png") as image:
            originals.append(image.convert("RGB"))
    canvas = Image.new(
        "RGB",
        (
            sum(image.width for image in originals),
            max(image.height for image in originals) + 52,
        ),
        "white",
    )
    x = 0
    for image_id, image, meta in zip(image_ids, originals, metadata, strict=True):
        canvas.paste(image, (x, 52))
        draw = ImageDraw.Draw(canvas)
        draw.text(
            (x + 8, 8),
            f"Original {image_id} | sample_date: {meta['sample_date']}",
            fill="black",
        )
        draw.text((x + 8, 27), f"sample_id: {meta['sample_id']}", fill="black")
        x += image.width
    output = Path(output_dir) / "related-original-views.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    return DisplayImage(filename=str(output))


def execute_data_notebook():
    """Run the full Lab in a fresh kernel, saving milestone-2 notebook evidence."""
    from lab_setup import execute_setup_notebook

    return execute_setup_notebook(include_data=True)


def data_summary(result):
    """Build readable notebook inventory and partition tables from saved findings."""
    from IPython.display import HTML

    inventory = result["inventory"]
    parts = [
        f"<p><b>{inventory['image_count']} images; {inventory['annotation_count']:,} derived unique instances; {inventory['sample_groups']} sample groups.</b><br>{inventory['original_annotation_count']:,} unchanged original annotation rows; {inventory['removed_duplicate_count']} exact image-local duplicates removed from derived data.<br>{inventory['images_with_overlap']} images retain partial overlaps between distinct masks.</p>"
    ]
    parts.append(
        "<table><thead><tr><th>Protocol</th><th>Fold</th><th>Role</th><th>Images</th><th>Groups</th><th>astro</th><th>cort</th><th>shsy5y</th></tr></thead><tbody>"
    )
    for name, split in result["splits"].items():
        for fold, counts in split["contexts"].items():
            for role, count in counts.items():
                values = [
                    name,
                    fold,
                    role,
                    count["images"],
                    count["groups"],
                    *[
                        count["cell_type_images"].get(key, 0)
                        for key in ("astro", "cort", "shsy5y")
                    ],
                ]
                parts.append(
                    "<tr>"
                    + "".join(f"<td>{html.escape(str(value))}</td>" for value in values)
                    + "</tr>"
                )
    parts.append(
        "</tbody></table><p>The fixed test set is identical in every row context. CV folds are for later development validation; no model has been trained. Final refit has no validation subset.</p>"
    )
    return HTML("".join(parts))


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
