"""Bound the two real-data demonstrations and preserve their complete evidence."""

import json
import random
import shutil
import time
from pathlib import Path

import mlflow
import numpy as np
import torch
from torch.utils.data import DataLoader

from . import training_budget_helper as budget
from . import training_observation_helper as observation
from .augmentation_storage_helper import estimate_storage, load_context, resolve_run
from .io_helper import _digest, _sha256, _write_json
from .path_helper import DATA_ROOT, LAB_ROOT
from .provenance_helper import source_identity
from .training_data_helper import (
    SegmentationDataset,
    collate_examples,
    datasets_for_context,
    select_subsets,
    validate_selection,
)

AUGMENTATION = {
    "seed": 20261228,
    "variants_per_image": 1,
    "operations": [
        {"name": "horizontal_flip", "probability": 0.5},
        {"name": "vertical_flip", "probability": 0.5},
        {"name": "brightness", "probability": 0.5, "delta": [-0.05, 0.05]},
        {"name": "contrast", "probability": 0.5, "factor": [0.9, 1.1]},
    ],
}


def inspect_data():
    budget.require_preparation_allowance()
    started = time.perf_counter()
    report = None
    try:
        context = load_context()
        tiny = select_subsets(context, 1, 1)
        calibration = select_subsets(context, 4, 2)
        sample = SegmentationDataset(context, tiny["train"])[0]
        batch = collate_examples([sample])
        report = {
            "input_id": context["input_id"],
            "inventory_id": context["inventory"]["inventory_id"],
            "split_id": context["split_id"],
            "tiny": tiny,
            "calibration": calibration,
            "tensor_shapes": {
                key: list(batch[key].shape) for key in ("image", "target", "validity")
            },
            "tensor_dtypes": {
                key: str(batch[key].dtype) for key in ("image", "target", "validity")
            },
            "pixel_range": [batch["image"].min().item(), batch["image"].max().item()],
            "foreground_pixels": int(batch["target"].sum()),
            "metadata": sample["metadata"],
        }
        return report
    finally:
        elapsed = time.perf_counter() - started
        if report is not None:
            report["seconds"] = elapsed
        budget.record_teaching_preparation(elapsed)


def _evaluate(model, loader):
    from scripts.training import validation_step

    rows = []
    for batch in loader:
        rows.append(
            {
                **validation_step(model, batch),
                "cell_type": batch["metadata"][0]["cell_type"],
            }
        )
    return rows


def _guard_time(slot, phase, seconds, next_allowance=30):
    key = f"{phase}_seconds"
    budget.update_fit(slot, **{key: seconds})
    if budget.remaining_seconds(slot, phase) < next_allowance:
        raise TimeoutError(f"Stop before the {phase} cap; this run is incomplete.")


def run_fit(purpose):
    from scripts.data_augmentation import (
        materialize_augmentations,
        validate_augmentation_configuration,
        verify_augmentation_run,
    )
    from scripts.experiment_tracking import (
        log_configuration,
        log_epoch_metrics,
        log_run_artifacts,
        start_tracked_run,
    )
    from scripts.training import load_checkpoint, save_checkpoint, train_step
    from scripts.unet import UNet

    slot = budget.reserve_fit(purpose)
    preparation_start = time.perf_counter()
    training_start = None
    run_dir = None
    timings = {
        name: 0.0
        for name in (
            "preparation_seconds",
            "augmentation_seconds",
            "warmup_train_seconds",
            "steady_train_seconds",
            "loader_seconds",
            "validation_seconds",
            "learning_probe_seconds",
            "checkpoint_seconds",
            "logging_seconds",
            "prediction_and_plot_seconds",
        )
    }
    training_elapsed = 0.0
    try:
        with start_tracked_run(purpose) as run_id:
            run_dir = DATA_ROOT / "runs/milestone4" / run_id
            run_dir.mkdir(parents=True, exist_ok=False)
            budget.update_fit(slot, run_id=run_id)
            try:
                random.seed(20261228)
                np.random.seed(20261228)
                torch.manual_seed(20261228)
                torch.mps.manual_seed(20261228)
                torch.use_deterministic_algorithms(True, warn_only=False)
                environment = observation.runtime_environment()
                context = load_context()
                selections = select_subsets(
                    context,
                    1 if purpose == "tiny" else 4,
                    1 if purpose == "tiny" else 2,
                )
                selection_rule = validate_selection(context, selections)
                epochs = 6 if purpose == "tiny" else 2
                config = {
                    "purpose": purpose,
                    "base_width": 16,
                    "levels": 4,
                    "input_channels": 1,
                    "output_channels": 1,
                    "epochs": epochs,
                    "batch_size": 1,
                    "loader_workers": 0,
                    "train_originals": len(selections["train"]),
                    "validation_originals": len(selections["validation"]),
                    "steps": epochs * 2 * len(selections["train"]),
                    "validation_every_epochs": 1,
                    "optimizer": "AdamW",
                    "learning_rate": 0.001,
                    "weight_decay": 0.0001,
                    "loss": "0.5 valid-pixel BCEWithLogits + 0.5 soft Dice; image means",
                    "dice_smoothing": 1.0,
                    "diagnostic_probability_threshold": 0.5,
                    "seed": 20261228,
                    "initialization_seed": 20261228,
                    "loader_seed": 20261228,
                    "augmentation": validate_augmentation_configuration(AUGMENTATION),
                    "sampling": "every original and its single fixed run-owned variant once/epoch, equal example weight, seeded shuffled order",
                    "whole_original_resolution": True,
                    "backend": "mps",
                    "precision": "float32",
                    "checkpoint_rule": selection_rule,
                    "best_tie_rule": "strict lower validation loss; earlier checkpoint wins exact ties",
                    "replay_atol": 1e-5,
                    "replay_rtol": 1e-5,
                    "tiny_minimum_loss_decrease": 1e-6,
                    "warmup": "first optimizer step of epoch1; counted in declared steps, separately timed, no extra optimizer demonstration",
                }
                source = source_identity()
                identities = {
                    "source_id": source["source_id"],
                    "input_id": context["input_id"],
                    "inventory_id": context["inventory"]["inventory_id"],
                    "split_id": context["split_id"],
                    "context": "baseline:repeat=0:fold=0",
                    "annotation_policy": context["inventory"]["annotation_policy"],
                    "configuration_id": _digest(config),
                }
                estimate = estimate_storage(
                    context,
                    [{"name": "selected", "configuration": config["augmentation"]}],
                    selections["train"],
                )
                # Include every superseded checkpoint plus final tracking copies.
                conservative_bytes = (
                    estimate["estimated_uncompressed_bytes"]
                    + (2 * epochs + 4) * 32 * 1024**2
                    + 16 * 1024**2
                )
                storage = budget.check_storage(extra_bytes=conservative_bytes)
                subsets = {
                    **selections,
                    "selection": "within role/type, annotation_count then image_id; middle rank first, nearest ranks with lower-rank tie break",
                    "rows": {
                        image_id: {
                            "assignment": context["assignments"][image_id],
                            "inventory": context["images"][image_id],
                        }
                        for role in selections.values()
                        for image_id in role
                    },
                }
                for name, value in (
                    ("configuration", config),
                    ("subsets", subsets),
                    ("source_snapshot", source),
                    ("environment", environment),
                    ("identities", identities),
                    (
                        "preflight",
                        {
                            "limits": budget.LIMITS,
                            "remaining_before_fit": budget.load_ledger(),
                            "storage": storage,
                            "conservative_new_bytes": conservative_bytes,
                            "augmentation_estimate": estimate,
                        },
                    ),
                ):
                    _write_json(run_dir / f"{name}.json", value)
                budget.update_fit(
                    slot,
                    declared_steps=config["steps"],
                    validation_every_epochs=1,
                    train_ids=selections["train"],
                    validation_ids=selections["validation"],
                    epochs=epochs,
                    preparation_seconds=time.perf_counter() - preparation_start,
                )
                reference_directory = run_dir / "reference"
                reference_directory.mkdir()
                reference_paths = [
                    DATA_ROOT / "setup/input_manifest.json",
                    DATA_ROOT / "inventory/summary.json",
                    DATA_ROOT / "inventory/duplicate_instances.csv",
                    DATA_ROOT / "splits" / context["split_id"] / "assignments.csv",
                    DATA_ROOT / "splits" / context["split_id"] / "metadata.json",
                ]
                reference_record = []
                for index, path in enumerate(reference_paths):
                    saved = reference_directory / f"{index}-{path.name}"
                    shutil.copyfile(path, saved)
                    reference_record.append(
                        {
                            "original_path": str(path.relative_to(LAB_ROOT)),
                            "saved_path": str(saved.relative_to(run_dir)),
                            "sha256": _sha256(path),
                        }
                    )
                _write_json(reference_directory / "files.json", reference_record)
                # Exact source IDs/schedule are durable BEFORE materialization or any update.
                _guard_time(
                    slot, "preparation", time.perf_counter() - preparation_start, 60
                )
                log_start = time.perf_counter()
                log_configuration(config, identities, run_dir)
                timings["logging_seconds"] += time.perf_counter() - log_start
                augmentation_start = time.perf_counter()
                augmented = materialize_augmentations(
                    selections["train"],
                    config["augmentation"],
                    run_dir,
                    split_id=context["split_id"],
                    purpose="training",
                    max_bytes=estimate["estimated_uncompressed_bytes"] + 1024**2,
                )
                verify_augmentation_run(run_dir)
                timings["augmentation_seconds"] = (
                    time.perf_counter() - augmentation_start
                )
                datasets = datasets_for_context(
                    context, selections["train"], selections["validation"], run_dir
                )
                train_data, val_data = datasets["train"], datasets["validation"]
                generator = torch.Generator().manual_seed(config["loader_seed"])
                train_loader = DataLoader(
                    train_data,
                    batch_size=1,
                    shuffle=True,
                    num_workers=0,
                    generator=generator,
                    collate_fn=collate_examples,
                )
                fixed_loader = DataLoader(
                    train_data,
                    batch_size=1,
                    shuffle=False,
                    num_workers=0,
                    collate_fn=collate_examples,
                )
                val_loader = DataLoader(
                    val_data,
                    batch_size=1,
                    shuffle=False,
                    num_workers=0,
                    collate_fn=collate_examples,
                )
                model = UNet(base_width=config["base_width"]).to(
                    "mps", dtype=torch.float32
                )
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=config["learning_rate"],
                    weight_decay=config["weight_decay"],
                )
                initial_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                observation.synchronize()
                timings["preparation_seconds"] = time.perf_counter() - preparation_start
                _guard_time(slot, "preparation", timings["preparation_seconds"])
                training_start = time.perf_counter()
                mlflow.set_tag("phase", "training")
                before = None
                if purpose == "tiny":
                    rows, elapsed = observation.timed_call(
                        _evaluate, model, fixed_loader
                    )
                    before = float(np.mean([row["loss"] for row in rows]))
                    timings["learning_probe_seconds"] += elapsed
                memory = {"before_training": observation.memory_observation()}
                step, history, orders = 0, [], []
                best_loss, best_epoch = float("inf"), None
                val_count = 0
                all_finite, all_changed = True, True
                for epoch in range(1, epochs + 1):
                    train_rows, order = [], []
                    iterator = iter(train_loader)
                    for _ in range(len(train_loader)):
                        elapsed_now = time.perf_counter() - training_start
                        # Leave conservative room for a complete next whole-image step/validation.
                        _guard_time(slot, "training", elapsed_now, 30)
                        loader_start = time.perf_counter()
                        batch = next(iterator)
                        timings["loader_seconds"] += time.perf_counter() - loader_start
                        result, elapsed = observation.timed_call(
                            train_step, model, optimizer, batch
                        )
                        timings[
                            "warmup_train_seconds"
                            if step == 0
                            else "steady_train_seconds"
                        ] += elapsed
                        all_finite &= result["finite_gradients"]
                        all_changed &= result["head_weight_changed"]
                        train_rows.append(
                            {**result, "cell_type": batch["metadata"][0]["cell_type"]}
                        )
                        order.append(batch["metadata"][0]["sample_id"])
                        step += 1
                    # Check equal original/variant exposure using source-level stable IDs.
                    if len(order) != len(set(order)) or set(order) != {
                        variant or image_id for image_id, variant in train_data.entries
                    }:
                        raise ValueError(
                            "An epoch did not cover every original/variant exactly once."
                        )
                    orders.append({"epoch": epoch, "sample_ids": order})
                    _guard_time(
                        slot, "training", time.perf_counter() - training_start, 30
                    )
                    val_rows, elapsed = observation.timed_call(
                        _evaluate, model, val_loader
                    )
                    timings["validation_seconds"] += elapsed
                    val_count += len(val_rows)
                    metrics = {
                        **observation.aggregate(train_rows, "train"),
                        **observation.aggregate(val_rows, "validation"),
                    }
                    checkpoint_start = time.perf_counter()
                    save_checkpoint(
                        run_dir / "checkpoints/last.pt",
                        model,
                        optimizer,
                        epoch=epoch,
                        step=step,
                        identities=identities,
                        generator=generator,
                    )
                    if val_rows and metrics["validation.loss"] < best_loss:
                        best_loss, best_epoch = metrics["validation.loss"], epoch
                        save_checkpoint(
                            run_dir / "checkpoints/best.pt",
                            model,
                            optimizer,
                            epoch=epoch,
                            step=step,
                            identities=identities,
                            generator=generator,
                        )
                    observation.synchronize()
                    timings["checkpoint_seconds"] += (
                        time.perf_counter() - checkpoint_start
                    )
                    history.append(
                        {
                            "epoch": epoch,
                            "step": step,
                            "metrics": metrics,
                            "train_examples": train_rows,
                            "validation_examples": val_rows,
                        }
                    )
                    _write_json(run_dir / "history.json", history)
                    _write_json(run_dir / "sampling_orders.json", orders)
                    log_start = time.perf_counter()
                    log_epoch_metrics(metrics, step)
                    timings["logging_seconds"] += time.perf_counter() - log_start
                    memory[f"after_epoch_{epoch}"] = observation.memory_observation()
                    print(
                        f"{purpose} epoch {epoch}/{epochs}, step {step}/{config['steps']}, train loss {metrics['train.loss']:.6f}, validation loss {metrics.get('validation.loss', float('nan')):.6f}",
                        flush=True,
                    )
                after = None
                if purpose == "tiny":
                    rows, elapsed = observation.timed_call(
                        _evaluate, model, fixed_loader
                    )
                    after = float(np.mean([row["loss"] for row in rows]))
                    timings["learning_probe_seconds"] += elapsed
                observation.synchronize()
                training_elapsed = time.perf_counter() - training_start
                _guard_time(slot, "training", training_elapsed, 0)
                changed_tensors = sum(
                    not torch.equal(initial_state[key], value.detach().cpu())
                    for key, value in model.state_dict().items()
                )
                checkpoint = run_dir / (
                    "checkpoints/best.pt" if val_data else "checkpoints/last.pt"
                )
                best_model, _ = load_checkpoint(checkpoint)
                prediction_start = time.perf_counter()
                predictions = observation.predict_selected(
                    best_model, val_data, run_dir / "diagnostics"
                )
                observation.save_loss_curve(
                    history, run_dir / "diagnostics/loss-curve.svg"
                )
                observation.synchronize()
                timings["prediction_and_plot_seconds"] = (
                    time.perf_counter() - prediction_start
                )
                summary = {
                    "status": "completed",
                    "run_id": run_id,
                    "run_dir": str(run_dir),
                    "purpose": purpose,
                    "steps": step,
                    "epochs": epochs,
                    "train_originals": len(selections["train"]),
                    "validation_originals": len(selections["validation"]),
                    "augmentation_sample_bytes": augmented["sample_bytes"],
                    "augmentation_content_id": augmented["content_id"],
                    "all_gradients_finite": bool(all_finite),
                    "every_step_changed_head_weights": bool(all_changed),
                    "changed_state_tensors": changed_tensors,
                    "tiny_learning_check": {
                        "before_fixed_set_loss": before,
                        "after_fixed_set_loss": after,
                        "minimum_decrease": config["tiny_minimum_loss_decrease"],
                        "passed": after < before - config["tiny_minimum_loss_decrease"],
                    }
                    if before is not None
                    else None,
                    "selected_checkpoint": str(checkpoint),
                    "selected_checkpoint_sha256": _sha256(checkpoint),
                    "best_validation_epoch": best_epoch,
                    "best_validation_loss": best_loss,
                    "checkpoint_selection": config["checkpoint_rule"],
                    "tie_rule": config["best_tie_rule"],
                    "predictions": predictions,
                    "replay_tolerance": {
                        "atol": config["replay_atol"],
                        "rtol": config["replay_rtol"],
                    },
                    "timings": timings,
                    "training_phase_wall_seconds": training_elapsed,
                    "steady_train_steps": step - 1,
                    "validation_examples_evaluated": val_count,
                    "memory": memory,
                    "memory_limits": "MPS allocation values are point-in-time samples, not peaks; driver includes cached/shared allocations. macOS ru_maxrss is process lifetime high-water, not model-only or incremental training memory. No system-wide peak or thermal measurement is claimed.",
                    "latest_metrics": history[-1]["metrics"],
                    "identities": identities,
                    "claim_limits": "Technical short-fit/semantic learning evidence only; no instance score, fixed-test performance, independent retraining or final epoch schedule.",
                }
                if purpose == "calibration":
                    summary["runtime_extrapolation"] = observation.extrapolate(summary)
                if (
                    not all_finite
                    or changed_tensors == 0
                    or (
                        before is not None
                        and not summary["tiny_learning_check"]["passed"]
                    )
                ):
                    summary["status"] = "learning_check_failed"
                    _write_json(run_dir / "summary.json", summary)
                    raise RuntimeError(
                        "The tiny learning/finite-gradient check failed; diagnose before any reserve fit."
                    )
                _write_json(run_dir / "summary.json", summary)
                log_start = time.perf_counter()
                log_epoch_metrics(
                    {
                        "timing.preparation_seconds": timings["preparation_seconds"],
                        "timing.training_phase_wall_seconds": training_elapsed,
                        "timing.augmentation_seconds": timings["augmentation_seconds"],
                        "memory.process_lifetime_max_rss_bytes": memory[
                            f"after_epoch_{epochs}"
                        ]["process_lifetime_max_rss_bytes"],
                    },
                    step,
                )
                log_run_artifacts(run_dir)
                timings["logging_seconds"] += time.perf_counter() - log_start
                summary["end_to_end_seconds"] = time.perf_counter() - preparation_start
                summary["storage"] = budget.check_storage()
                _write_json(run_dir / "summary.json", summary)
                # Refresh this small artifact after measuring final artifact-copy overhead.
                mlflow.log_artifact(
                    str(run_dir / "summary.json"), artifact_path="observations"
                )
                mlflow.set_tag("phase", "completed")
                budget.update_fit(
                    slot,
                    status="completed",
                    training_seconds=training_elapsed,
                    preparation_seconds=timings["preparation_seconds"],
                    end_to_end_seconds=summary["end_to_end_seconds"],
                    steps=step,
                )
                return {"run_id": run_id, "run_dir": str(run_dir), "summary": summary}
            except BaseException as error:
                failure = {
                    "status": "failed",
                    "error": f"{type(error).__name__}: {error}",
                    "timings": timings,
                }
                _write_json(run_dir / "failure.json", failure)
                mlflow.set_tag("phase", "failed")
                log_run_artifacts(run_dir)
                raise
    finally:
        ledger = budget.load_ledger()
        if ledger["fits"][slot]["status"] != "completed":
            if training_start is None:
                preparation_elapsed = time.perf_counter() - preparation_start
            else:
                preparation_elapsed = timings["preparation_seconds"]
                training_elapsed = max(
                    training_elapsed, time.perf_counter() - training_start
                )
            budget.update_fit(
                slot,
                status="failed",
                training_seconds=training_elapsed,
                preparation_seconds=preparation_elapsed,
            )


def read_results():
    ledger = budget.load_ledger()
    selected = [fit for fit in ledger["fits"] if fit["status"] == "completed"]
    if {fit["purpose"] for fit in selected} != {"tiny", "calibration"}:
        raise FileNotFoundError("Both planned fits must complete before readback.")
    summaries = [
        json.loads(
            (DATA_ROOT / "runs/milestone4" / fit["run_id"] / "summary.json").read_text()
        )
        for fit in selected
    ]
    return {
        "run_ids": [fit["run_id"] for fit in selected],
        "summaries": summaries,
        "ledger": ledger,
        "storage": budget.check_storage(),
    }


def replay_checkpoint(run_id, output_dir=None):
    from scripts.training import load_checkpoint

    directory = DATA_ROOT / "runs/milestone4" / run_id
    summary = json.loads((directory / "summary.json").read_text())
    config = json.loads((directory / "configuration.json").read_text())
    destination = resolve_run(
        output_dir or DATA_ROOT / "checks/milestone4" / f"replay-{run_id}"
    )
    if destination.exists():
        raise FileExistsError("Existing replay evidence is preserved.")
    destination.mkdir(parents=True)
    report = {
        "status": "running",
        "run_id": run_id,
        "tolerance": summary["replay_tolerance"],
        "backend": "mps",
        "predictions": [],
    }
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        model, checkpoint = load_checkpoint(summary["selected_checkpoint"])
        report["state_equal"] = all(
            torch.equal(value.cpu(), checkpoint["model_state"][key])
            for key, value in model.state_dict().items()
        )
        if not report["state_equal"]:
            raise AssertionError("Strictly reconstructed weights differ.")
        context = load_context(summary["identities"]["split_id"])
        selected = [record["image_id"] for record in summary["predictions"]]
        validate_selection(
            context,
            {
                "train": json.loads((directory / "subsets.json").read_text())["train"],
                "validation": selected,
            },
        )
        dataset = SegmentationDataset(context, selected)
        for index, record in enumerate(summary["predictions"]):
            sample = collate_examples([dataset[index]])
            with torch.no_grad():
                actual = model(sample["image"].to("mps")).sigmoid().cpu().numpy()[0, 0]
            with np.load(record["probability_file"], allow_pickle=False) as stored:
                expected = stored["probability"]
            np.testing.assert_allclose(
                actual, expected, atol=config["replay_atol"], rtol=config["replay_rtol"]
            )
            report["predictions"].append(
                {
                    "image_id": record["image_id"],
                    "shape": list(actual.shape),
                    "max_absolute_error": float(np.max(np.abs(actual - expected))),
                }
            )
        report.update(
            status="passed",
            checkpoint_sha256=_sha256(Path(summary["selected_checkpoint"])),
            epoch=checkpoint["epoch"],
            step=checkpoint["step"],
        )
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        _write_json(destination / "replay.json", report)
        budget.check_storage()
    return report
