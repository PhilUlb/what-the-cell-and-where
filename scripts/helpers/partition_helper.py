"""Check image/group membership and summarize partition invariants."""

from collections import Counter, defaultdict

from .io_helper import _digest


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
