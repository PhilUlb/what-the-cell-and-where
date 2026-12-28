"""Decode and deduplicate original cell annotations with row-level provenance."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .io_helper import _csv, _digest
from .io_helper import _write_json as _json
from .path_helper import INVENTORY_DIR, RAW_DIR

METADATA_FIELDS = (
    "width",
    "height",
    "cell_type",
    "sample_id",
    "sample_date",
    "plate_time",
    "elapsed_timedelta",
)

ANNOTATION_POLICY = {
    "name": "remove_exact_per_image_pixel_duplicates",
    "version": 1,
    "retention": "first original CSV row",
    "partial_overlaps": "preserved",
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
