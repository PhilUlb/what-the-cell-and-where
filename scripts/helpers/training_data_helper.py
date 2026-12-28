"""Adapt preserved original/augmented instance references to per-example tensors."""

import json

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from .augmentation_storage_helper import original_sample


class SegmentationDataset(Dataset):
    """Stream one dense instance stack on CPU; expose only its union to training."""

    def __init__(self, context, image_ids, run_dir=None):
        self.context = context
        self.entries = [(image_id, None) for image_id in image_ids]
        self.run_dir = run_dir
        if run_dir is not None:
            manifest = json.loads((run_dir / "augmentation/manifest.json").read_text())
            if sorted(manifest["image_ids"]) != sorted(image_ids):
                raise ValueError(
                    "Augmentation sources differ from the selected train IDs."
                )
            self.entries.extend(
                (entry["source"]["image_id"], entry["sample_id"])
                for entry in manifest["entries"]
            )

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        from scripts.data_augmentation import load_augmented_sample

        image_id, variant = self.entries[index]
        sample = (
            original_sample(self.context, image_id)
            if variant is None
            else load_augmented_sample(self.run_dir, variant)
        )
        target = np.any(sample["masks"], axis=0).astype(np.float32)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(sample["image"]))[None],
            "target": torch.from_numpy(target)[None],
            "validity": torch.from_numpy(np.ascontiguousarray(sample["validity"]))[
                None
            ],
            "metadata": {
                "image_id": image_id,
                "sample_id": variant or image_id,
                "kind": "variant" if variant else "original",
                "group_id": self.context["assignments"][image_id]["group_id"],
                "role": self.context["assignments"][image_id]["role"],
                "cell_type": self.context["images"][image_id]["cell_type"],
                "instance_ids": sample["instance_ids"].tolist(),
                "shape": list(sample["image"].shape),
                "overlap_pixels": int((sample["masks"].sum(axis=0) > 1).sum()),
            },
        }


def collate_examples(examples):
    """Pad batch geometry with false validity; retain individual source shapes."""
    height = max(example["image"].shape[-2] for example in examples)
    width = max(example["image"].shape[-1] for example in examples)
    return {
        **{
            key: torch.stack(
                [
                    F.pad(
                        example[key],
                        (
                            0,
                            width - example[key].shape[-1],
                            0,
                            height - example[key].shape[-2],
                        ),
                    )
                    for example in examples
                ]
            )
            for key in ("image", "target", "validity")
        },
        "metadata": [example["metadata"] for example in examples],
    }


def select_subsets(context, train_per_type, validation_per_type):
    """Take middle-count representatives, then nearest count ranks; never use scores."""
    selections = {"train": [], "validation": []}
    for role, count in (("train", train_per_type), ("validation", validation_per_type)):
        for cell_type in sorted(
            {row["cell_type"] for row in context["images"].values()}
        ):
            candidates = sorted(
                (
                    row
                    for image_id, row in context["images"].items()
                    if row["cell_type"] == cell_type
                    and context["assignments"][image_id]["role"] == role
                ),
                key=lambda row: (row["annotation_count"], row["image_id"]),
            )
            if len(candidates) < count:
                raise ValueError("Insufficient saved members for this fixed subset.")
            middle = len(candidates) // 2
            indices = sorted(
                range(len(candidates)), key=lambda i: (abs(i - middle), i)
            )[:count]
            selections[role].extend(candidates[i]["image_id"] for i in indices)
    return selections


def validate_selection(context, selections):
    """Reject wrong roles, duplicate IDs and contexts without a coherent train role."""
    if not selections["train"]:
        raise ValueError("A training selection must be nonempty.")
    for role in ("train", "validation"):
        ids = selections[role]
        if len(set(ids)) != len(ids):
            raise ValueError("Selected source IDs must be unique within each role.")
        if any(
            image_id not in context["assignments"]
            or context["assignments"][image_id]["role"] != role
            for image_id in ids
        ):
            raise ValueError(
                "Selected sources do not belong to the requested saved role."
            )
    if set(selections["train"]) & set(selections["validation"]):
        raise ValueError("Train and validation selections overlap.")
    has_validation = any(
        row["role"] == "validation" for row in context["assignments"].values()
    )
    if has_validation and not selections["validation"]:
        raise ValueError("This context requires an original-only validation selection.")
    if not has_validation and selections["validation"]:
        raise ValueError("Full-development training has no validation role.")
    return "best_validation_loss" if has_validation else "fixed_schedule_last"


def datasets_for_context(context, train_ids, validation_ids, run_dir):
    """Apply the same saved-context boundary for baseline, CV and no-val final use."""
    selections = {"train": list(train_ids), "validation": list(validation_ids)}
    rule = validate_selection(context, selections)
    manifest = json.loads((run_dir / "augmentation/manifest.json").read_text())
    if (manifest["split_id"], manifest["repeat"], manifest["fold"]) != (
        context["split_id"],
        context["repeat"],
        context["fold"],
    ):
        raise ValueError("Run-owned augmentation belongs to a different saved context.")
    return {
        "train": SegmentationDataset(context, train_ids, run_dir),
        "validation": SegmentationDataset(context, validation_ids),
        "checkpoint_rule": rule,
        "split_id": context["split_id"],
        "repeat": context["repeat"],
        "fold": context["fold"],
    }
