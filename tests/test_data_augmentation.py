"""Independent geometry, reference, finite-storage and live-control checks."""

import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.data_augmentation import (
    augment_instances,
    load_augmented_sample,
    validate_augmentation_configuration,
)
from scripts.helpers import augmentation_storage_helper as storage
from scripts.helpers.augmentation_helper import PARAMETERS, transform_sample
from scripts.helpers.augmentation_visualization_helper import create_viewer
from scripts.helpers.path_helper import DATA_ROOT


def fixture():
    """Use asymmetric pixels, overlap, a disappearing cell and disconnected pieces."""
    masks = np.zeros((4, 8, 10), dtype=bool)
    masks[0, 2:6, 3:8] = True
    masks[1, 4:8, 6:10] = True
    masks[2, :2, :2] = True
    masks[3, 4, 5] = masks[3, 7, 9] = True
    return {
        "image": np.arange(80, dtype=np.float32).reshape(8, 10) / np.float32(79),
        "masks": masks,
        "instance_ids": np.array([11, 21, 31, 41], dtype=np.int64),
        "validity": np.ones((8, 10), dtype=bool),
    }


def apply(sample, *operations, seed=7, source_id="synthetic", variant=0):
    return transform_sample(
        sample,
        {"seed": seed, "variants_per_image": 2, "operations": list(operations)},
        source_id,
        variant,
    )


class GeometryChecks(unittest.TestCase):
    def test_flip_and_rotation_coordinates_and_exact_inverse(self):
        original = fixture()
        horizontal, _ = apply(original, {"name": "horizontal_flip"})
        self.assertEqual(horizontal["image"][1, 2], original["image"][1, 7])
        vertical, _ = apply(original, {"name": "vertical_flip"})
        self.assertEqual(vertical["image"][1, 2], original["image"][6, 2])
        rotated, _ = apply(original, {"name": "rotate90", "turns": 1})
        self.assertEqual(rotated["image"].shape, (10, 8))
        self.assertEqual(rotated["image"][7, 1], original["image"][1, 2])
        self.assertEqual(rotated["masks"][0, 6, 2], original["masks"][0, 2, 3])
        for operation, inverse in [
            ({"name": "horizontal_flip"}, {"name": "horizontal_flip"}),
            ({"name": "vertical_flip"}, {"name": "vertical_flip"}),
            ({"name": "rotate90", "turns": 1}, {"name": "rotate90", "turns": 3}),
        ]:
            restored, _ = apply(original, operation, inverse)
            for key in original:
                np.testing.assert_array_equal(restored[key], original[key])

    def test_crop_keeps_overlap_fragments_and_original_ids(self):
        original = fixture()
        cropped, trace = apply(
            original,
            {
                "name": "crop",
                "height_fraction": 0.5,
                "width_fraction": 0.5,
                "top_fraction": 1,
                "left_fraction": 1,
            },
        )
        np.testing.assert_array_equal(cropped["image"], original["image"][4:8, 5:10])
        np.testing.assert_array_equal(cropped["instance_ids"], [11, 21, 41])
        np.testing.assert_array_equal(
            cropped["masks"], original["masks"][[0, 1, 3], 4:8, 5:10]
        )
        self.assertGreater((cropped["masks"].sum(axis=0) > 1).sum(), 0)
        self.assertEqual(cropped["masks"][2].sum(), 2)
        self.assertEqual(trace["operations"][0]["removed_instance_ids"], [31])
        self.assertIn(11, trace["operations"][0]["clipped_instance_ids"])

    def test_identity_no_mutation_and_disabled_operations(self):
        original = fixture()
        before = copy.deepcopy(original)
        for operations in (
            [],
            [{"name": "crop", "enabled": False}],
            [{"name": "horizontal_flip", "probability": 0}],
        ):
            changed, _ = transform_sample(
                original, {"operations": operations}, "synthetic"
            )
            for key in original:
                np.testing.assert_array_equal(changed[key], before[key])
                np.testing.assert_array_equal(original[key], before[key])
                self.assertFalse(np.shares_memory(changed[key], original[key]))

    def test_intensity_equations_and_masks(self):
        original = fixture()
        for operation in (
            "brightness",
            "contrast",
            "gamma",
            "gaussian_noise",
            "gaussian_blur",
        ):
            changed, _ = apply(original, {"name": operation})
            np.testing.assert_array_equal(changed["masks"], original["masks"])
            np.testing.assert_array_equal(
                changed["instance_ids"], original["instance_ids"]
            )
            self.assertTrue(np.isfinite(changed["image"]).all())
            self.assertGreaterEqual(changed["image"].min(), 0)
            self.assertLessEqual(changed["image"].max(), 1)
        gamma, _ = apply(original, {"name": "gamma", "gamma": 2})
        np.testing.assert_allclose(gamma["image"], original["image"] ** 2, atol=1e-7)
        brightness, _ = apply(original, {"name": "brightness", "delta": 0.2})
        self.assertAlmostEqual(float(brightness["image"][0, 0]), 0.2, places=6)
        self.assertEqual(float(brightness["image"][-1, -1]), 1)
        noise, _ = apply(original, {"name": "gaussian_noise", "sigma": 0})
        np.testing.assert_array_equal(noise["image"], original["image"])

    def test_blur_symmetric_impulse_and_center_attenuation(self):
        sample = {
            "image": np.zeros((17, 17), dtype=np.float32),
            "masks": np.zeros((0, 17, 17), dtype=bool),
            "instance_ids": np.array([], dtype=np.int64),
            "validity": np.ones((17, 17), dtype=bool),
        }
        sample["image"][8, 8] = 1
        blurred, _ = apply(sample, {"name": "gaussian_blur", "sigma": 1})
        self.assertGreater(blurred["image"][8, 8], 0)
        self.assertLess(blurred["image"][8, 8], 1)
        self.assertAlmostEqual(float(blurred["image"].sum()), 1, places=6)
        np.testing.assert_array_equal(blurred["image"], blurred["image"][::-1, ::-1])

    def test_scale_padding_canvas_and_loss_validity(self):
        original = fixture()
        smaller, _ = apply(original, {"name": "scale", "factor": 0.5})
        self.assertEqual(smaller["image"].shape, (8, 10))
        self.assertEqual(smaller["validity"].sum(), 20)
        self.assertFalse(smaller["masks"][:, ~smaller["validity"]].any())
        self.assertFalse(smaller["image"][~smaller["validity"]].any())
        larger, trace = apply(
            original, {"name": "scale", "factor": 1.5, "keep_size": False}
        )
        self.assertEqual(larger["image"].shape, (12, 15))
        self.assertTrue(larger["validity"].all())
        self.assertEqual(
            trace["operations"][0]["parameters"]["resized_shape"], [12, 15]
        )

    def test_elastic_joint_geometry_and_fixed_border(self):
        mask = np.indices((32, 40))[1] < 20
        sample = {
            "image": mask.astype(np.float32),
            "masks": mask[None],
            "instance_ids": np.array([17], dtype=np.int64),
            "validity": np.ones(mask.shape, dtype=bool),
        }
        warped, _ = apply(sample, {"name": "elastic", "amplitude_fraction": 0.07})
        np.testing.assert_array_equal(warped["masks"][0], warped["image"] >= 0.5)
        np.testing.assert_array_equal(
            warped["image"][[0, -1]], sample["image"][[0, -1]]
        )
        self.assertTrue(warped["validity"].all())
        identity, _ = apply(sample, {"name": "elastic", "amplitude_fraction": 0})
        for key in sample:
            np.testing.assert_array_equal(identity[key], sample[key])

    def test_seed_source_variant_and_global_rng_independence(self):
        original = fixture()
        operation = {"name": "gaussian_noise", "sigma": [0.01, 0.05]}
        first, trace = apply(original, operation, source_id="first")
        apply(original, operation, source_id="second")
        np.random.seed(123)
        np.random.random(100)
        again, repeated_trace = apply(original, operation, source_id="first")
        np.testing.assert_array_equal(first["image"], again["image"])
        self.assertEqual(trace, repeated_trace)
        for kwargs in ({"seed": 8}, {"source_id": "different"}, {"variant": 1}):
            changed, _ = apply(original, operation, **kwargs)
            self.assertFalse(np.array_equal(first["image"], changed["image"]))

    def test_order_is_material_and_empty_foreground_is_valid(self):
        original = fixture()
        crop = {"name": "crop", "height_fraction": 0.5, "top_fraction": 1}
        contrast = {"name": "contrast", "factor": 1.5}
        first, _ = apply(original, crop, contrast)
        second, _ = apply(original, contrast, crop)
        self.assertFalse(np.array_equal(first["image"], second["image"]))
        original["masks"] = original["masks"][:0]
        original["instance_ids"] = original["instance_ids"][:0]
        empty, _ = apply(original, {"name": "scale"}, {"name": "elastic"})
        self.assertEqual(len(empty["masks"]), 0)

    def test_validation_rejects_bad_types_bounds_and_unknown_keys(self):
        invalid = [
            {"seed": True},
            {"seed": -1},
            {"variants_per_image": 0},
            {"variants_per_image": float("inf")},
            {"operations": [{"name": "unknown"}]},
            {"operations": [{"name": []}]},
            {"unknown": 1},
            {"operations": [{"name": "gamma", "gamma": 0}]},
            {"operations": [{"name": "brightness", "delta": float("nan")}]},
            {"operations": [{"name": "contrast", "factor": [1.5, 1.0]}]},
            {"operations": [{"name": "scale", "keep_size": 1}]},
            {"operations": [{"name": "rotate90", "turns": 1.5}]},
            {"operations": [{"name": "crop", "width_fraction": 0}]},
        ]
        for config in invalid:
            with self.subTest(config=config), self.assertRaises(ValueError):
                validate_augmentation_configuration(config)
        sample = fixture()
        with self.assertRaises(ValueError):
            augment_instances(
                sample["image"].astype(np.float64),
                sample["masks"],
                sample["instance_ids"],
                {},
                source_id="bad",
            )


class StorageAndControlChecks(unittest.TestCase):
    def setUp(self):
        DATA_ROOT.mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(
            prefix="augmentation-synthetic-", dir=DATA_ROOT
        )
        self.root = Path(self.temporary.name)
        (self.root / "train").mkdir()
        sample = fixture()
        image = np.rint(sample["image"] * 255).astype(np.uint8)
        Image.fromarray(image).save(self.root / "train/a.png")
        Image.fromarray(image).save(self.root / "train/b.png")
        self.context = {
            "input_id": "explicit-synthetic-fixture",
            "inventory": {
                "inventory_id": "synthetic",
                "annotation_policy": {"name": "synthetic-separate-masks"},
            },
            "split_id": "synthetic",
            "repeat": 0,
            "fold": 0,
            "data_dir": self.root,
            "images": {},
            "annotations": {},
            "assignments": {},
        }
        for key, role in [("a", "train"), ("b", "validation")]:
            annotations = []
            for source_row, mask in zip(
                sample["instance_ids"], sample["masks"], strict=True
            ):
                indices = np.flatnonzero(mask)
                annotations.append(
                    {
                        "source_row": int(source_row),
                        "rle": " ".join(f"{index + 1} 1" for index in indices),
                    }
                )
            self.context["annotations"][key] = {
                "height": 8,
                "width": 10,
                "annotations": annotations,
                "cell_type": "synthetic",
            }
            self.context["images"][key] = {
                "height": 8,
                "width": 10,
                "annotation_count": 4,
                "sample_id": f"group-{key}",
                "cell_type": "synthetic",
            }
            self.context["assignments"][key] = {
                "role": role,
                "group_id": f"group-{key}",
            }
        self.recipes = [
            {
                "name": "selected",
                "configuration": {
                    "seed": 7,
                    "variants_per_image": 2,
                    "operations": [{"name": "gaussian_noise"}, {"name": "crop"}],
                },
            }
        ]

    def tearDown(self):
        self.temporary.cleanup()

    def test_lossless_readback_new_run_replay_and_conflict_preservation(self):
        first = storage.materialize(
            self.context, self.recipes, ["a"], self.root / "run-a"
        )
        second = storage.materialize(
            self.context, self.recipes, ["a"], self.root / "run-b"
        )
        self.assertEqual(first["content_id"], second["content_id"])
        manifest_path = self.root / "run-a/augmentation/manifest.json"
        before = manifest_path.read_bytes()
        manifest = json.loads(before)
        self.assertEqual(len(manifest["entries"]), 2)
        loaded = load_augmented_sample(
            self.root / "run-a", manifest["entries"][0]["sample_id"]
        )
        self.assertEqual(loaded["image"].dtype, np.float32)
        self.assertEqual(loaded["masks"].dtype, bool)
        self.assertEqual(loaded["instance_ids"].dtype, np.int64)
        with self.assertRaises(FileExistsError):
            storage.materialize(self.context, self.recipes, ["a"], self.root / "run-a")
        self.assertEqual(manifest_path.read_bytes(), before)
        entry = manifest["entries"][0]
        with (self.root / "run-a/augmentation" / entry["file"]).open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaises(ValueError):
            storage.verify_materialized(self.root / "run-a")

    def test_preflight_budget_geometry_roles_and_empty_training(self):
        for kwargs in (
            {"max_bytes": 1},
            {"purpose": "training", "image_ids": ["b"]},
            {"image_ids": ["missing"]},
        ):
            options = {"image_ids": ["a"], "run_dir": self.root / "rejected", **kwargs}
            with self.assertRaises(ValueError):
                storage.materialize(self.context, self.recipes, **options)
            self.assertFalse((self.root / "rejected").exists())
        self.context["assignments"]["b"]["role"] = "test"
        with self.assertRaises(ValueError):
            storage.materialize(self.context, self.recipes, ["b"], self.root / "test")
        with self.assertRaises(ValueError):
            storage.materialize(
                self.context,
                [{"name": "identity", "configuration": {}}],
                ["a"],
                self.root / "empty",
                purpose="training",
            )
        explosive = [
            {
                "name": "scale",
                "configuration": {
                    "operations": [{"name": "scale", "factor": 1.5, "keep_size": False}]
                    * 32
                },
            }
        ]
        with self.assertRaises(ValueError):
            storage.materialize(self.context, explosive, ["a"], self.root / "large")
        with self.assertRaises(ValueError):
            storage.resolve_run(DATA_ROOT / "raw/forbidden-run")

    def test_centered_scale_preflight_checks_intermediate_before_writing(self):
        # Match R1's real shape/count and probe the separate pixel bound too.
        for height, width, instances in ((520, 704, 349), (1600, 1600, 4)):
            invalid = copy.deepcopy(self.context)
            invalid["images"]["a"].update(
                height=height, width=width, annotation_count=instances
            )
            for factor in (1.5, [0.5, 1.5]):
                with self.subTest(shape=(height, width), factor=factor):
                    recipes = [
                        {
                            "name": "centered_scale",
                            "configuration": {
                                "operations": [
                                    {
                                        "name": "scale",
                                        "factor": factor,
                                        "keep_size": True,
                                    }
                                ]
                            },
                        }
                    ]
                    rejected = self.root / "oversized-centered-scale"
                    with self.assertRaisesRegex(ValueError, "bounded sample-size"):
                        storage.materialize(invalid, recipes, ["a"], rejected)
                    self.assertFalse(rejected.exists())

        recipes[0]["configuration"]["operations"][0]["factor"] = 1.5
        accepted = self.root / "valid-centered-scale"
        storage.materialize(self.context, recipes, ["a"], accepted)
        manifest = json.loads((accepted / "augmentation/manifest.json").read_text())
        loaded = load_augmented_sample(accepted, manifest["entries"][0]["sample_id"])
        self.assertEqual(loaded["image"].shape, (8, 10))
        self.assertEqual(loaded["masks"].dtype, bool)
        self.assertTrue(loaded["validity"].all())

    def test_all_operations_have_finite_realized_trace(self):
        for name in PARAMETERS:
            with self.subTest(name=name):
                sample, trace = apply(fixture(), {"name": name})
                json.dumps(trace, allow_nan=False)
                self.assertTrue(np.isfinite(sample["image"]).all())

    def test_every_operation_has_lossless_array_and_identity_roundtrip(self):
        for name in PARAMETERS:
            with self.subTest(name=name):
                sample, _ = apply(fixture(), {"name": name})
                path = self.root / f"roundtrip-{name}.npz"
                storage.save_sample(path, sample)
                restored = storage.read_sample(path)
                for key in sample:
                    np.testing.assert_array_equal(restored[key], sample[key])
                self.assertEqual(
                    storage.array_identity(restored), storage.array_identity(sample)
                )

    def test_resampled_coincident_masks_keep_both_source_ids(self):
        from scripts.helpers.augmentation_helper import boundary_summary

        masks = np.zeros((2, 5, 5), dtype=bool)
        masks[:, 1, 1] = True
        masks[0, 0, 0] = masks[1, 0, 1] = True
        sample = {
            "image": np.zeros((5, 5), dtype=np.float32),
            "masks": masks,
            "instance_ids": np.array([11, 21], dtype=np.int64),
            "validity": np.ones((5, 5), dtype=bool),
        }
        changed, _ = apply(sample, {"name": "scale", "factor": 0.5, "keep_size": False})
        self.assertEqual(len(changed["masks"]), 2)
        self.assertEqual(
            boundary_summary(changed)["coincident_instance_ids"], [[11, 21]]
        )

    def test_live_controls_update_pixels_parameters_seed_and_errors(self):
        viewer = create_viewer(
            self.context, {"operations": [{"name": "brightness"}]}, ["a", "b"], 7, 0.45
        )
        (
            selector,
            operation,
            parameters,
            seed_row,
            opacity,
            composition,
            error,
            panels,
            info,
        ) = viewer.children

        def image_values():
            return [
                bytes(column.children[1].value)
                for row in panels.children
                for column in row.children
            ]

        before = image_values()
        operation.value = "crop"
        controls = {control.description: control for control in parameters.children}
        controls["height_fraction"].value = 0.5
        after = image_values()
        self.assertNotEqual(before[1], after[1])
        with Image.open(io.BytesIO(after[1])) as image:
            self.assertEqual(image.height, 4)
        seed_row.children[1].click()
        self.assertEqual(seed_row.children[0].value, 8)
        opacity.value = 0
        self.assertEqual(image_values()[0], image_values()[2])
        operation.value = "configured_composition"
        composition.value = "{bad json"
        self.assertIn("Configuration error", error.value)
        composition.value = '{"operations":[]}'
        self.assertEqual(error.value, "")
        selector.value = "b"
        self.assertIn("boundary_contact_instance_ids", info.value)


if __name__ == "__main__":
    unittest.main()
