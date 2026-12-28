"""Generate the selected grouped holdout, three CV folds, and final-fit context."""

from collections import Counter
from pathlib import Path

import numpy as np

from .annotation_helper import ANNOTATION_POLICY
from .io_helper import _digest
from .io_helper import _write_json as _json
from .partition_helper import _assign, _group_rows, check_assignments
from .path_helper import SPLIT_DIR
from .provenance_helper import source_identity
from .split_storage_helper import _test_reference, save_split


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
