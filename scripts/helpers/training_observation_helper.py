"""Finite training diagnostics, hardware observations and qualified cost estimates."""

import platform
import resource
import subprocess
import sys
import time
from importlib.metadata import version

import numpy as np
import torch
from PIL import Image, ImageDraw


def synchronize():
    """Synchronize actual MPS work at every phase timing boundary."""
    torch.mps.synchronize()


def memory_observation():
    """Observe process lifetime RSS high-water and current MPS allocation, not peaks."""
    return {
        "process_lifetime_max_rss_bytes": resource.getrusage(
            resource.RUSAGE_SELF
        ).ru_maxrss,
        "mps_current_allocated_bytes": torch.mps.current_allocated_memory(),
        "mps_driver_allocated_bytes": torch.mps.driver_allocated_memory(),
        "mps_recommended_max_bytes": torch.mps.recommended_max_memory(),
    }


def runtime_environment():
    """Record actual locked packages/device and the explicitly requested settings."""
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; a CPU run is not authorized evidence.")
    import os

    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "0"):
        raise RuntimeError("Disable MPS CPU fallback before measured runs.")
    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {
            name: version(name)
            for name in (
                "torch",
                "mlflow",
                "numpy",
                "Pillow",
                "scikit-learn",
                "nbclient",
                "ipykernel",
            )
        },
        "hardware": {
            key: subprocess.check_output(["sysctl", "-n", key], text=True).strip()
            for key in ("machdep.cpu.brand_string", "hw.memsize")
        },
        "backend": "mps",
        "dtype": "float32",
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "mps_fallback_environment": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "limitations": "Strict deterministic algorithms executed for these operations; no independent same-seed training repetition was performed. MPS RNG state is captured, not a promise of exact continuation.",
    }


def aggregate(rows, prefix):
    """Image-average actual batch1 diagnostics overall and by recorded cell type."""
    if not rows:
        return {}
    metrics = ("loss", "bce", "soft_dice_loss", "dice", "iou")
    result = {
        f"{prefix}.{key}": float(np.mean([row[key] for row in rows])) for key in metrics
    }
    for cell_type in sorted({row["cell_type"] for row in rows}):
        selected = [row for row in rows if row["cell_type"] == cell_type]
        result.update(
            {
                f"{prefix}.{cell_type}.{key}": float(
                    np.mean([row[key] for row in selected])
                )
                for key in metrics
            }
        )
    return result


def predict_selected(model, dataset, directory):
    """Save one metadata-selected original per type at exact source geometry."""
    from .training_data_helper import collate_examples

    directory.mkdir(parents=True, exist_ok=True)
    selected, records = set(), []
    model.eval()
    for index in range(len(dataset)):
        sample = dataset[index]
        cell_type = sample["metadata"]["cell_type"]
        if cell_type in selected:
            continue
        selected.add(cell_type)
        batch = collate_examples([sample])
        with torch.no_grad():
            probability = model(batch["image"].to("mps")).sigmoid().cpu().numpy()[0, 0]
        height, width = sample["metadata"]["shape"]
        probability = probability[:height, :width]
        image_id = sample["metadata"]["image_id"]
        path = directory / f"{image_id}-probability.npz"
        np.savez_compressed(path, probability=probability)
        pixels = sample["image"].numpy()[0]
        target = sample["target"].numpy()[0]
        panels = [
            np.repeat((array * 255).clip(0, 255).astype(np.uint8)[..., None], 3, axis=2)
            for array in (pixels, target, probability)
        ]
        canvas = Image.new("RGB", (3 * width, height + 28), "white")
        draw = ImageDraw.Draw(canvas)
        for column, (label, panel) in enumerate(
            zip(("Original", "Retained-mask union", "Foreground probability"), panels)
        ):
            canvas.paste(Image.fromarray(panel), (column * width, 28))
            draw.text((column * width + 8, 8), label, fill="black")
        canvas.save(directory / f"{image_id}-preview.png")
        records.append(
            {
                "image_id": image_id,
                "cell_type": cell_type,
                "shape": [height, width],
                "probability_file": str(path),
                "role": sample["metadata"]["role"],
            }
        )
    return records


def save_loss_curve(history, path):
    """Render observed epoch-level loss without implying a controlled comparison."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 3.5), layout="constrained")
    for name in ("train.loss", "validation.loss"):
        if name in history[0]["metrics"]:
            axis.plot(
                [row["step"] for row in history],
                [row["metrics"][name] for row in history],
                marker="o",
                label=name,
            )
    axis.set(
        xlabel="Completed optimizer steps",
        ylabel="0.5 BCE + 0.5 soft Dice loss",
        title="Short-fit semantic diagnostics",
    )
    axis.legend()
    figure.savefig(path)
    plt.close(figure)


def extrapolate(summary):
    """Scale measured steady batch1 costs; keep guesses distinct from measurements."""
    timing = summary["timings"]
    train_cost = timing["steady_train_seconds"] / summary["steady_train_steps"]
    loader_cost = timing["loader_seconds"] / summary["steps"]
    validation_cost = (
        timing["validation_seconds"] / summary["validation_examples_evaluated"]
    )
    configurations = {
        "baseline": (411, 98),
        "cv_fold_0_or_2": (339, 170),
        "cv_fold_1": (340, 169),
        "full_development": (509, 0),
    }
    return {
        "observed_seconds_per_train_example": train_cost,
        "observed_loader_seconds_per_train_example": loader_cost,
        "observed_seconds_per_validation_example_including_loading": validation_cost,
        "later_epoch_estimates_seconds": {
            name: {
                "training_and_loader": 2 * train * (train_cost + loader_cost),
                "validation": validation * validation_cost,
                "sum": 2 * train * (train_cost + loader_cost)
                + validation * validation_cost,
            }
            for name, (train, validation) in configurations.items()
        },
        "assumptions_and_limits": "Extrapolation only, not a measured full-data run or selected epoch budget. Two examples per train source, batch1, original resolution, same model/backend/recipe; validation once per epoch. Tiny selected counts/densities, filesystem/thermal/cache effects and MLflow/checkpoint overhead may not scale linearly. One-time augmentation preparation is separate; add measured preparation/logging costs rather than charging them every epoch.",
        "augmentation_preparation_seconds_for_selected_sources": timing[
            "augmentation_seconds"
        ],
        "source_count_for_preparation": summary["train_originals"],
        "sample_bytes": summary["augmentation_sample_bytes"],
    }


def timed_call(function, *args, **kwargs):
    """Measure synchronized MPS completion, not asynchronous enqueue latency."""
    synchronize()
    started = time.perf_counter()
    result = function(*args, **kwargs)
    synchronize()
    return result, time.perf_counter() - started
