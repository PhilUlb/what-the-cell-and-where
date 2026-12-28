"""Independent decoding examples and synthetic grouped-partition contract checks."""

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.helpers.annotation_helper import (
    METADATA_FIELDS,
    build_inventory,
    decode_rle,
    read_annotations,
)
from scripts.helpers.partition_helper import check_assignments
from scripts.helpers.path_helper import DATA_ROOT
from scripts.helpers.split_helper import create_splits
from scripts.helpers.split_storage_helper import load_split
from scripts.helpers.visualization_helper import create_mask_viewer, render_overlay


class AnnotationChecks(unittest.TestCase):
    def setUp(self):
        root = DATA_ROOT / "inventory/validation"
        root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "train").mkdir()
        rows = []
        for image_id in ("first", "second"):
            Image.new("L", (4, 3), 80 if image_id == "first" else 120).save(
                self.root / f"train/{image_id}.png"
            )
            for rle in ("1 2", "2 2", "1 1 2 1", "1 2"):
                rows.append(
                    {
                        "id": image_id,
                        "annotation": rle,
                        "width": 4,
                        "height": 3,
                        "cell_type": "synthetic",
                        "sample_id": image_id,
                        "sample_date": "2020-01-01",
                        "plate_time": "01h00m00s",
                        "elapsed_timedelta": "0 days 01:00:00",
                    }
                )
        with (self.root / "train.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=["id", "annotation", *METADATA_FIELDS]
            )
            writer.writeheader()
            writer.writerows(rows)

    def test_non_square_row_major_coordinates_and_boundary_crossing(self):
        expected = np.array([[1, 1, 0, 1], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=bool)
        np.testing.assert_array_equal(decode_rle("1 2 4 2 12 1", 3, 4), expected)
        for invalid in (
            "",
            "1",
            "0 1",
            "1 0",
            "12 2",
            "13 1",
            "3 2 2 1",
            "1 3 2 1",
            "word 2",
            "1.5 2",
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                decode_rle(invalid, 3, 4)

    def test_pixel_duplicates_are_removed_only_from_derived_image_local_masks(self):
        original_csv = (self.root / "train.csv").read_bytes()
        original_png = (self.root / "train/first.png").read_bytes()
        annotations = read_annotations(self.root)
        images, summary = build_inventory(
            annotations, "synthetic", self.root / "inventory"
        )
        self.assertEqual(summary["original_annotation_count"], 8)
        self.assertEqual(summary["annotation_count"], 4)
        self.assertEqual(summary["removed_duplicate_count"], 4)
        self.assertEqual(len(summary["duplicate_instances"]), 4)
        self.assertEqual(
            [item["source_row"] for item in annotations["first"]["annotations"]], [2, 3]
        )
        self.assertEqual(
            [
                item["duplicate_of_row"]
                for item in annotations["first"]["duplicate_instances"]
            ],
            [2, 2],
        )
        self.assertEqual(len(annotations["second"]["annotations"]), 2)
        self.assertEqual(annotations, read_annotations(self.root))
        self.assertEqual(images[0]["foreground_pixels"], 3)
        self.assertEqual(images[0]["overlap_pixels"], 1)
        self.assertEqual(images[0]["maximum_overlap"], 2)
        with (self.root / "inventory/instances.csv").open(newline="") as stream:
            kept = list(csv.DictReader(stream))
        self.assertEqual(len(kept), 4)
        self.assertEqual({int(row["source_row"]) for row in kept}, {2, 3, 6, 7})
        with (self.root / "inventory/duplicate_instances.csv").open(
            newline=""
        ) as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 4)
        self.assertEqual((self.root / "train.csv").read_bytes(), original_csv)
        self.assertEqual((self.root / "train/first.png").read_bytes(), original_png)

    def test_zero_opacity_preserves_pixels_and_live_controls_update(self):
        original = np.full((3, 4, 3), 80, dtype=np.uint8)
        np.testing.assert_array_equal(
            np.array(render_overlay("first", 0, self.root)), original
        )
        viewer = create_mask_viewer(data_dir=self.root)
        selector, slider, info, panels = viewer.children
        overlay = panels.children[1].children[1]
        previous = bytes(overlay.value)
        self.assertIn("2 derived instances", info.value)
        self.assertIn("2 exact duplicate rows removed from 4 original rows", info.value)
        slider.value = 0
        self.assertNotEqual(previous, bytes(overlay.value))
        selector.value = "second"
        self.assertIn("second", info.value)
        self.assertIn("opacity 0.00", info.value)
        viewer.close()


class SplitChecks(unittest.TestCase):
    def setUp(self):
        root = DATA_ROOT / "splits/validation"
        root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.images = [
            {
                "image_id": f"{cell_type}-{group}-{image}",
                "sample_id": f"{cell_type}-sample-{group}",
                "cell_type": cell_type,
            }
            for cell_type in ("a", "b", "c")
            for group in range(9)
            for image in range(2)
        ]
        self.results = create_splits(self.images, "synthetic", output_dir=self.root)

    def load(self, name):
        return load_split(
            self.results[name]["split_id"], "synthetic", self.images, self.root
        )

    def test_common_test_three_cv_folds_and_complete_final_training(self):
        loaded = {name: self.load(name) for name in self.results}
        test_sets = [
            {row["image_id"] for row in item["assignments"] if row["role"] == "test"}
            for item in loaded.values()
        ]
        self.assertTrue(all(test == test_sets[0] for test in test_sets))
        final_train = {
            row["image_id"]
            for row in loaded["final"]["assignments"]
            if row["role"] == "train"
        }
        self.assertEqual(
            final_train, {row["image_id"] for row in self.images} - test_sets[0]
        )
        self.assertFalse(
            any(row["role"] == "validation" for row in loaded["final"]["assignments"])
        )
        self.assertEqual(set(loaded["cv3"]["checks"]["contexts"]), {"0", "1", "2"})

    def test_input_order_does_not_change_saved_split_identity(self):
        repeated = create_splits(
            list(reversed(self.images)), "synthetic", output_dir=self.root
        )
        self.assertEqual(
            {key: value["split_id"] for key, value in repeated.items()},
            {key: value["split_id"] for key, value in self.results.items()},
        )

    def test_test_reservation_survives_reruns_and_rejects_seed_or_fraction_changes(
        self,
    ):
        path = self.root / "frozen_test.json"
        established = path.read_bytes()
        for parameters in ({"seed": 20261228}, {"test_fraction": 0.2}):
            with (
                self.subTest(parameters=parameters),
                self.assertRaisesRegex(ValueError, "Frozen test reservation differs"),
            ):
                create_splits(
                    self.images, "synthetic", output_dir=self.root, **parameters
                )
            self.assertEqual(path.read_bytes(), established)
        changed_validation = create_splits(
            self.images, "synthetic", validation_fraction=0.2, output_dir=self.root
        )
        self.assertEqual(
            changed_validation["baseline"]["test_membership_id"],
            self.results["baseline"]["test_membership_id"],
        )
        self.assertEqual(path.read_bytes(), established)

    def test_related_image_leakage_and_changed_test_are_rejected(self):
        baseline = self.load("baseline")
        metadata = baseline["metadata"]
        leaking = copy.deepcopy(baseline["assignments"])
        row = next(row for row in leaking if row["role"] == "train")
        row["role"] = "validation"
        with self.assertRaisesRegex(ValueError, "group leakage"):
            check_assignments(
                leaking, self.images, metadata["purpose"], metadata["test_image_ids"]
            )
        with self.assertRaisesRegex(ValueError, "test membership"):
            check_assignments(
                baseline["assignments"],
                self.images,
                metadata["purpose"],
                metadata["test_image_ids"][:-1],
            )

    def test_saved_tampering_and_wrong_input_identity_are_rejected(self):
        split_id = self.results["baseline"]["split_id"]
        with self.assertRaisesRegex(ValueError, "original inputs"):
            load_split(split_id, "different-input", self.images, self.root)
        path = self.root / split_id / "metadata.json"
        metadata = json.loads(path.read_text())
        metadata["parameters"]["test_seed"] += 1
        path.write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, "content identity"):
            self.load("baseline")
        changed_bytes = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "was preserved"):
            create_splits(self.images, "synthetic", output_dir=self.root)
        self.assertEqual(path.read_bytes(), changed_bytes)


if __name__ == "__main__":
    unittest.main()
