"""Critical foreground-loss, geometry, state and teaching-source checks on fixtures."""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from scripts.helpers.path_helper import DATA_ROOT, LAB_ROOT
from scripts.helpers.training_data_helper import (
    SegmentationDataset,
    collate_examples,
    datasets_for_context,
    validate_selection,
)
from scripts.training import (
    foreground_metrics,
    load_checkpoint,
    save_checkpoint,
    segmentation_loss,
    train_step,
    validation_step,
)
from scripts.unet import UNet


class ModelAndLossChecks(unittest.TestCase):
    def test_padding_restoration_and_registered_gradient_paths(self):
        torch.manual_seed(7)
        model = UNet(base_width=2)
        image = torch.randn(1, 1, 17, 29)
        logits = model(image)
        self.assertEqual(tuple(logits.shape), (1, 1, 17, 29))
        padded = F.pad(image, (0, 3, 0, 15))
        torch.testing.assert_close(logits, model(padded)[..., :17, :29])
        logits.sum().backward()
        self.assertTrue(
            all(parameter.grad is not None for parameter in model.parameters())
        )
        self.assertTrue(any("upsampling.3.weight" == key for key in model.state_dict()))
        self.assertEqual(len(model.encoder), 4)
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 3, 17, 29))

    def test_loss_uses_image_means_and_excludes_padding_gradients(self):
        # Image0 has two valid pixels, image1 one. Every valid logit is zero.
        logits = torch.zeros(2, 1, 1, 3, requires_grad=True)
        target = torch.tensor([[[[1.0, 0.0, 0.0]]], [[[0.0, 0.0, 0.0]]]])
        validity = torch.tensor([[[[True, True, False]]], [[[True, False, False]]]])
        result = segmentation_loss(logits, target, validity)
        expected_dice_loss = ((1 - 2 / 3) + (1 - 1 / 1.5)) / 2
        self.assertAlmostEqual(result["bce"].item(), math.log(2), places=6)
        self.assertAlmostEqual(
            result["soft_dice_loss"].item(), expected_dice_loss, places=6
        )
        result["loss"].backward()
        self.assertTrue(torch.equal(logits.grad[~validity], torch.zeros(3)))
        modified = logits.detach().clone()
        modified[~validity] = 100
        changed = segmentation_loss(modified, target, validity)
        torch.testing.assert_close(changed["loss"], result["loss"])
        with self.assertRaises(ValueError):
            segmentation_loss(logits, target, torch.zeros_like(validity))

    def test_semantic_empty_cases_and_invalid_predictions(self):
        logits = torch.tensor([[[[-10.0, 10.0]]]])
        target = torch.zeros_like(logits)
        validity = torch.tensor([[[[True, False]]]])
        self.assertEqual(
            foreground_metrics(logits, target, validity), {"dice": 1.0, "iou": 1.0}
        )
        self.assertEqual(
            foreground_metrics(-logits, target, validity), {"dice": 0.0, "iou": 0.0}
        )
        with self.assertRaises(ValueError):
            foreground_metrics(logits, target, torch.zeros_like(validity))

    def test_explicit_update_validation_mode_and_trusted_checkpoint(self):
        # Synthetic, not a real-data optimizer demonstration or an extra fit.
        torch.manual_seed(11)
        model = UNet(base_width=2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        batch = {
            "image": torch.rand(1, 1, 17, 19),
            "target": torch.zeros(1, 1, 17, 19),
            "validity": torch.ones(1, 1, 17, 19, dtype=torch.bool),
        }
        step = train_step(model, optimizer, batch, device="cpu")
        self.assertTrue(step["finite_gradients"])
        self.assertTrue(step["head_weight_changed"])
        state = copy.deepcopy(model.state_dict())
        model.train()
        validation_step(model, batch, device="cpu")
        self.assertTrue(model.training)
        self.assertTrue(
            all(
                torch.equal(state[key], value)
                for key, value in model.state_dict().items()
            )
        )
        broken = {**batch, "validity": torch.zeros_like(batch["validity"])}
        with self.assertRaises(ValueError):
            validation_step(model, broken, device="cpu")
        self.assertTrue(model.training)
        with tempfile.TemporaryDirectory(dir=DATA_ROOT) as temporary:
            path = Path(temporary) / "fixture.pt"
            save_checkpoint(
                path,
                model,
                optimizer,
                epoch=1,
                step=1,
                identities={"fixture": True},
                generator=torch.Generator().manual_seed(7),
            )
            restored, checkpoint = load_checkpoint(path, device="cpu")
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertEqual(checkpoint["identities"], {"fixture": True})
            self.assertTrue(
                all(
                    torch.equal(state[key], value)
                    for key, value in restored.state_dict().items()
                )
            )
            torch.testing.assert_close(
                restored(batch["image"]), model(batch["image"]), rtol=0, atol=0
            )


class DatasetBoundaryChecks(unittest.TestCase):
    def test_overlapping_instances_reduce_once_and_batch_padding_is_invalid(self):
        masks = np.zeros((2, 3, 5), dtype=bool)
        masks[0, 1, 1:4] = True
        masks[1, 1, 2:5] = True
        sample = {
            "image": np.zeros((3, 5), dtype=np.float32),
            "masks": masks,
            "instance_ids": np.array([3, 9], dtype=np.int64),
            "validity": np.ones((3, 5), dtype=bool),
        }
        before = copy.deepcopy(sample)
        context = {
            "assignments": {"fixture": {"group_id": "g", "role": "train"}},
            "images": {"fixture": {"cell_type": "synthetic"}},
        }
        with patch(
            "scripts.helpers.training_data_helper.original_sample", return_value=sample
        ):
            item = SegmentationDataset(context, ["fixture"])[0]
        self.assertEqual(item["target"].sum().item(), 4)
        self.assertEqual(item["target"].dtype, torch.float32)
        self.assertEqual(item["metadata"]["overlap_pixels"], 2)
        self.assertEqual(item["metadata"]["instance_ids"], [3, 9])
        np.testing.assert_array_equal(sample["masks"], before["masks"])
        small = {
            **item,
            **{key: item[key][..., :2, :3] for key in ("image", "target", "validity")},
        }
        batch = collate_examples([item, small])
        self.assertEqual(tuple(batch["image"].shape), (2, 1, 3, 5))
        self.assertEqual(batch["validity"][1].sum().item(), 6)
        self.assertFalse(batch["validity"][1, :, 2:, :].any())

    def test_saved_role_context_and_no_validation_rule(self):
        context = {
            "split_id": "fixture",
            "repeat": 0,
            "fold": 1,
            "assignments": {
                "a": {"role": "train"},
                "b": {"role": "validation"},
                "c": {"role": "test"},
            },
        }
        self.assertEqual(
            validate_selection(context, {"train": ["a"], "validation": ["b"]}),
            "best_validation_loss",
        )
        for selected in (
            {"train": ["b"], "validation": ["a"]},
            {"train": ["c"], "validation": ["b"]},
            {"train": ["a", "a"], "validation": ["b"]},
            {"train": ["a"], "validation": []},
        ):
            with self.assertRaises(ValueError):
                validate_selection(context, selected)
        final = {
            **context,
            "assignments": {"a": {"role": "train"}, "c": {"role": "test"}},
        }
        self.assertEqual(
            validate_selection(final, {"train": ["a"], "validation": []}),
            "fixed_schedule_last",
        )
        with tempfile.TemporaryDirectory(dir=DATA_ROOT) as temporary:
            path = Path(temporary)
            (path / "augmentation").mkdir()
            (path / "augmentation/manifest.json").write_text(
                json.dumps({"split_id": "wrong", "repeat": 0, "fold": 1})
            )
            with self.assertRaises(ValueError):
                datasets_for_context(context, ["a"], ["b"], path)

    def test_learning_notebooks_have_faithful_source_and_no_executable_definitions(
        self,
    ):
        from scripts.helpers.training_notebook_helper import verify_learning_notebooks

        result = verify_learning_notebooks()
        self.assertEqual(result["notebooks"], 3)
        self.assertGreaterEqual(result["excerpts"], 10)
        self.assertTrue((LAB_ROOT / "scripts/unet.py").is_file())


class PreparationBudgetChecks(unittest.TestCase):
    """Use isolated ledger/metadata fixtures; never spend the actual package budget."""

    def setUp(self):
        from scripts.helpers import training_budget_helper as budget

        temporary = tempfile.TemporaryDirectory(dir=DATA_ROOT)
        self.addCleanup(temporary.cleanup)
        self.ledger_path = Path(temporary.name) / "fixture-budget.json"
        patcher = patch.object(budget, "BUDGET_PATH", self.ledger_path)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_fixture(self, teaching_seconds):
        from scripts.helpers import training_budget_helper as budget

        self.ledger_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "limits": budget.LIMITS,
                    "fits": [
                        {
                            "purpose": "tiny",
                            "status": "completed",
                            "training_seconds": 0.0,
                            "preparation_seconds": 0.0,
                        }
                    ],
                    "replaced_checkpoint_bytes": 0,
                    "teaching_preparation_seconds": teaching_seconds,
                }
            )
        )

    def metadata_fixture(self):
        context = {
            "input_id": "fixture",
            "inventory": {"inventory_id": "fixture"},
            "split_id": "fixture",
        }
        sample = {"metadata": {"fixture": True}}
        batch = {
            "image": torch.zeros(1, 1, 1, 1),
            "target": torch.zeros(1, 1, 1, 1),
            "validity": torch.ones(1, 1, 1, 1, dtype=torch.bool),
        }
        return context, sample, batch

    def test_teaching_use_reduces_remaining_and_blocks_known_next_fit_phase(self):
        from scripts.helpers import training_budget_helper as budget
        from scripts.helpers import training_run_helper as runner

        self.write_fixture(2699.0)
        self.assertEqual(budget.remaining_seconds(0, "preparation"), 1.0)
        self.assertEqual(budget.remaining_seconds(0, "training"), 600.0)
        with (
            patch.object(budget, "check_storage", return_value={"fixture": True}),
            self.assertRaises(TimeoutError),
        ):
            runner._guard_time(0, "preparation", 0.0, next_allowance=60)

    def test_inspection_and_fit_preflight_reject_before_starting_near_cap(self):
        from scripts.helpers import training_budget_helper as budget
        from scripts.helpers import training_run_helper as runner
        from scripts.training import inspect_training_data

        for used in (2699.0, 2700.0, 2701.0):
            with self.subTest(teaching_seconds=used):
                self.write_fixture(used)
                original = self.ledger_path.read_bytes()
                with (
                    patch.object(runner, "load_context") as load,
                    patch.object(runner.time, "perf_counter") as clock,
                    self.assertRaises(TimeoutError),
                ):
                    inspect_training_data()
                load.assert_not_called()
                clock.assert_not_called()
                with self.assertRaises(TimeoutError):
                    budget.reserve_fit("calibration")
                self.assertEqual(self.ledger_path.read_bytes(), original)

    def test_allowed_inspection_records_elapsed_and_source_failures_stay_counted(self):
        from scripts.helpers import training_budget_helper as budget
        from scripts.helpers import training_run_helper as runner
        from scripts.training import inspect_training_data

        self.write_fixture(2630.0)  # 70 seconds remain, enough for the declared 60.
        context, sample, batch = self.metadata_fixture()
        with (
            patch.object(runner, "load_context", return_value=context),
            patch.object(
                runner,
                "select_subsets",
                return_value={"train": ["fixture"], "validation": ["fixture-val"]},
            ),
            patch.object(runner, "SegmentationDataset", return_value=[sample]),
            patch.object(runner, "collate_examples", return_value=batch),
            patch.object(runner.time, "perf_counter", side_effect=[10.0, 12.0]),
        ):
            result = inspect_training_data()
        self.assertEqual(result["seconds"], 2.0)
        self.assertEqual(result["tensor_dtypes"]["target"], "torch.float32")
        self.assertEqual(budget.remaining_seconds(0, "preparation"), 68.0)
        with (
            patch.object(
                runner, "load_context", side_effect=ValueError("invalid fixture")
            ),
            patch.object(runner.time, "perf_counter", side_effect=[20.0, 23.0]),
            self.assertRaisesRegex(ValueError, "invalid fixture"),
        ):
            inspect_training_data()
        saved = json.loads(self.ledger_path.read_text())
        self.assertEqual(saved["teaching_preparation_seconds"], 2635.0)
        self.assertEqual(len(saved["fits"]), 1)

    def test_unexpected_inspection_overrun_is_saved_then_rejected(self):
        from scripts.helpers import training_budget_helper as budget
        from scripts.helpers import training_run_helper as runner
        from scripts.training import inspect_training_data

        self.write_fixture(2639.0)  # 61 seconds remain; a 62-second operation overruns.
        context, sample, batch = self.metadata_fixture()
        with (
            patch.object(runner, "load_context", return_value=context),
            patch.object(
                runner,
                "select_subsets",
                return_value={"train": ["fixture"], "validation": ["fixture-val"]},
            ),
            patch.object(runner, "SegmentationDataset", return_value=[sample]),
            patch.object(runner, "collate_examples", return_value=batch),
            patch.object(runner.time, "perf_counter", side_effect=[0.0, 62.0]),
            self.assertRaisesRegex(RuntimeError, "boundary was breached"),
        ):
            inspect_training_data()
        self.assertEqual(budget.load_ledger()["teaching_preparation_seconds"], 2701.0)
        self.assertEqual(budget.remaining_seconds(0, "preparation"), -1.0)
