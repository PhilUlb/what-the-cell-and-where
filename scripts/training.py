"""Readable PyTorch optimization, validation and checkpoint workflows for notebook 05."""

import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .unet import UNet


def segmentation_loss(logits, target, validity, smoothing=1.0):
    """Return equally weighted valid-pixel BCE/logit and soft-Dice loss tensors.

    Inputs are matching float32 [B,1,H,W] logits and floating union targets,
    with boolean validity on one device. Boolean targets are unsupported: the
    dataset converts its boolean instance union to float32 before this call.
    Each image's BCE is its valid-pixel mean;
    Dice is ``(2*sum(p*y)+s)/(sum(p)+sum(y)+s)`` over valid pixels with sigmoid p.
    The returned ``loss`` is 0.5*BCE + 0.5*(1-Dice), averaged over images, so
    unequal image areas do not change example weights. Smoothing defaults to one
    pixel and must be positive. Empty targets use the same formula (empty perfect
    predictions approach zero loss); no-valid-pixel images raise ValueError.
    The result includes differentiable ``bce`` and ``soft_dice_loss`` components.
    This pure tensor calculation performs no optimization or I/O.
    """
    if logits.shape != target.shape or logits.shape != validity.shape:
        raise ValueError("Logits, target and validity shapes must match.")
    if logits.ndim != 4 or logits.shape[1] != 1 or smoothing <= 0:
        raise ValueError("Expected BCHW single-channel tensors and positive smoothing.")
    valid = validity.to(logits.dtype)
    axes = (1, 2, 3)
    count = valid.sum(dim=axes)
    if (count == 0).any().item():
        raise ValueError("Every image must have at least one valid pixel.")
    bce = (
        F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid
    ).sum(dim=axes) / count
    probability = logits.sigmoid()
    intersection = (probability * target * valid).sum(dim=axes)
    mass = ((probability + target) * valid).sum(dim=axes)
    dice_loss = 1 - (2 * intersection + smoothing) / (mass + smoothing)
    return {
        "loss": (0.5 * bce + 0.5 * dice_loss).mean(),
        "bce": bce.mean(),
        "soft_dice_loss": dice_loss.mean(),
    }


def foreground_metrics(logits, target, validity):
    """Return image-averaged semantic Dice/IoU at sigmoid probability >= 0.5.

    Matching [B,1,H,W] tensors are reduced using valid pixels only, with each
    image equally weighted. Empty prediction AND target score 1; one empty side
    scores 0. No-valid-pixel images raise ValueError. Returned floats are
    foreground diagnostics, not the competition instance score: touching objects
    may merge perfectly in a union. No gradients, files or RNG are changed.
    """
    if logits.shape != target.shape or logits.shape != validity.shape:
        raise ValueError("Metric tensor shapes must match.")
    if not validity.flatten(1).any(dim=1).all().item():
        raise ValueError("Every metric image needs valid pixels.")
    prediction = (logits.detach().sigmoid() >= 0.5) & validity
    reference = (target >= 0.5) & validity
    axes = (1, 2, 3)
    intersection = (prediction & reference).sum(dim=axes).float()
    mass = prediction.sum(dim=axes) + reference.sum(dim=axes)
    union = (prediction | reference).sum(dim=axes)
    dice = torch.where(mass > 0, 2 * intersection / mass.clamp_min(1), 1.0)
    iou = torch.where(union > 0, intersection / union.clamp_min(1), 1.0)
    return {"dice": dice.mean().item(), "iou": iou.mean().item()}


def train_step(model, optimizer, batch, device="mps"):
    """Perform one explicit gradient update and return observed finite diagnostics.

    ``model`` is the actual UNet and ``optimizer`` its AdamW instance. ``batch``
    supplies CPU BCHW image/target/boolean-validity tensors from the shared loader;
    ``device`` defaults to MPS without fallback. Returned component/semantic means
    describe the pre-update predictions. Finite loss/all gradients and a changed
    head weight are recorded; a nonfinite value raises before optimizer.step.
    This mutates model parameters/optimizer state and sets training mode. It
    creates no files; the owning fit must reserve a ledger slot before this call
    on real data. Synthetic unit fixtures are explicitly separate from fit evidence.
    """
    model.train()
    image = batch["image"].to(device)
    target = batch["target"].to(device)
    validity = batch["validity"].to(device)
    optimizer.zero_grad(set_to_none=True)
    logits = model(image)  # Module.__call__ also runs registered hooks.
    losses = segmentation_loss(logits, target, validity)
    if not torch.isfinite(losses["loss"]).item():
        raise FloatingPointError("The optimization loss is nonfinite.")
    losses["loss"].backward()
    finite_gradients = (
        torch.stack(
            [
                torch.isfinite(p.grad).all()
                for p in model.parameters()
                if p.grad is not None
            ]
        )
        .all()
        .item()
    )
    if not finite_gradients:
        raise FloatingPointError("A gradient is nonfinite; the update was rejected.")
    before = model.head.weight.detach().clone()
    optimizer.step()
    changed = not torch.equal(before, model.head.weight.detach())
    return {
        **{key: value.detach().item() for key, value in losses.items()},
        **foreground_metrics(logits, target, validity),
        "finite_gradients": bool(finite_gradients),
        "head_weight_changed": changed,
    }


def validation_step(model, batch, device="mps"):
    """Evaluate one original-only batch with no gradient recording or updates.

    ``batch`` follows train_step's tensor contract. Returns the same three loss
    components and semantic Dice/IoU means, using only valid pixels. ``device``
    defaults to MPS and must match model placement. The previous train/eval mode
    is restored even on error; optimizer/RNG state and files are untouched.
    Invalid shapes/no-valid-pixel examples propagate explicit errors. The runner
    supplies validation originals only, never training variants or test images.
    """
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            image = batch["image"].to(device)
            target = batch["target"].to(device)
            validity = batch["validity"].to(device)
            logits = model(image)
            losses = segmentation_loss(logits, target, validity)
            result = {
                **{key: value.item() for key, value in losses.items()},
                **foreground_metrics(logits, target, validity),
            }
        if not all(np.isfinite(value) for value in result.values()):
            raise FloatingPointError("Validation produced nonfinite diagnostics.")
        return result
    finally:
        model.train(was_training)


def save_checkpoint(path, model, optimizer, *, epoch, step, identities, generator):
    """Save architecture, exact weights, optimizer and applicable RNG state locally.

    ``path`` is an owning run's last.pt or best.pt. Epoch/step are completed counts;
    ``identities`` links resolved source/data/context/configuration. ``generator``
    is the CPU DataLoader shuffle generator. Returns the saved path. Existing
    same-run best/last checkpoints are intentionally updated by the caller's
    explicit selection rule. CPU weights are cloned before serialization.
    Prerequisites are initialized UNet/AdamW and a run directory. Creates parent
    directories and writes a PyTorch checkpoint; I/O failures propagate. RNG state
    supports investigation of continuation but does not promise exact resume:
    loader position/order, run variants, backend/environment and schedule matter too.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "schema_version": 1,
        "model_config": {"base_width": model.base_width},
        "model_state": {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        },
        "optimizer_state": optimizer.state_dict(),
        "epoch": epoch,
        "step": step,
        "identities": identities,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_mps": torch.mps.get_rng_state()
            if next(model.parameters()).device.type == "mps"
            else None,
            "loader": generator.get_state(),
        },
    }
    from .helpers.training_budget_helper import (
        check_storage,
        record_checkpoint_replacement,
    )

    if path.resolve().is_relative_to(
        (Path(__file__).resolve().parents[1] / "data/runs/milestone4").resolve()
    ):
        check_storage(extra_bytes=64 * 1024**2)
        record_checkpoint_replacement(path)
    torch.save(checkpoint, path)
    return str(path)


def load_checkpoint(path, device="mps"):
    """Reconstruct the actual UNet from a trusted local checkpoint and return it.

    ``path`` must be a Lab-produced checkpoint, not an untrusted pickle.
    ``device`` defaults to the recorded MPS backend for replay; it never falls
    back. Returns ``(eval_model, checkpoint)`` with CPU-deserialized metadata and
    strict-loaded state. Missing/corrupt files or incompatible model keys raise.
    Reads files, allocates a model and sets evaluation mode; it does not restore
    optimizer/RNG state or train. Exact state reconstruction is necessary but
    does not establish independent training repeatability.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = UNet(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    return model, checkpoint


def training_datasets(
    train_ids, validation_ids, run_dir, *, split_id=None, repeat=0, fold=0
):
    """Load training/validation adapters for an existing saved partition context.

    ``train_ids`` and ``validation_ids`` are explicit original-image subsets of
    the requested immutable roles. ``run_dir`` owns fresh, already materialized
    augmentation for exactly these training IDs. ``split_id=None`` selects the
    saved baseline; repeat/fold default to zero and also support existing CV and
    full-development contexts without regenerating membership. Returns train/
    validation Dataset objects and the checkpoint rule. Full development has no
    validation and returns ``fixed_schedule_last``; other contexts require a
    nonempty original-only validation subset. Unknown/wrong roles, test members,
    duplicate IDs, changed references or cross-context variants raise. Reads and
    verifies existing data only; no materialization, optimization or new fit is
    launched. The caller must separately freeze a schedule for later final use.
    """
    from .data_augmentation import verify_augmentation_run
    from .helpers.augmentation_storage_helper import load_context, resolve_run
    from .helpers.training_data_helper import datasets_for_context

    context = load_context(split_id, repeat, fold)
    directory = resolve_run(run_dir)
    verify_augmentation_run(directory)
    return datasets_for_context(context, train_ids, validation_ids, directory)


def inspect_training_data():
    """Show a real saved train example's instance-to-tensor path without fitting.

    Requires unchanged original inputs, prepared inventory and baseline split.
    Returns deterministic tiny/calibration subset IDs, one batch's tensor
    shapes/ranges, instance/overlap counts and saved role/group/source identity.
    Uses the shared original reader and per-example CPU union reduction, never
    fixed-test images. Requires at least 60 seconds of aggregate preparation
    allowance before starting; insufficient allowance raises TimeoutError before
    source access. Actual elapsed inspection time, including failed work, updates
    data/checks/milestone4/budget.json; a cap overrun is saved then raises
    RuntimeError. Original verification also refreshes data/setup/input_status.json.
    Invalid saved inputs/contexts and unexpected errors propagate after accounting;
    no partitions are regenerated. Notebook 05 needs no prior notebook.
    """
    from .helpers.training_run_helper import inspect_data

    return inspect_data()


def run_bounded_training(purpose):
    """Execute one of the two predeclared milestone-4 real-data fits.

    ``purpose`` is 'tiny' (3 train/3 validation originals, 6 epochs, 36 steps) or
    'calibration' (12/6 originals, 2 epochs, 48 steps). Each train original has one
    fresh run-owned mild variant. Requires prepared immutable inputs/splits, the
    locked project environment, available float32 MPS, and remaining shared ledger
    allowance. Returns completed run ID/artifact path/summary. One package ledger
    counts every attempt, including failures: 3 fits, 600 s training/fit, 1800 s
    total, 900 s prep/fit, 2700 s prep total and 10 GiB cumulative artifacts.
    Raises on invalid purpose, duplicate planned fit, exhausted allowance or
    unexpected failures, retaining partial evidence and MLflow failure status.
    Creates run artifacts/tracking metadata under data/ only. A reserved third
    fit cannot be launched through this default API without a diagnosed correction.
    """
    from .helpers.training_run_helper import run_fit

    return run_fit(purpose)


def training_results():
    """Read completed tiny/calibration summaries, curves and budget without fitting.

    Requires the successful 05 training execution or explicit run_bounded_training
    calls. Returns the saved run IDs, measured observations and qualified runtime
    extrapolation. Missing or incomplete runs raise rather than fabricating
    success. This read-only call performs no MPS work, optimization or writes.
    """
    from .helpers.training_run_helper import read_results

    return read_results()


def verify_checkpoint_replay(run_id, output_dir=None):
    """Replay a saved run's selected original probabilities without optimization.

    ``run_id`` identifies a completed milestone-4 run. ``output_dir`` defaults to
    its data/checks/milestone4/replay-<id> directory and must be unused under data/.
    Returns strict state equality and probability max-absolute errors checked
    against the run's predeclared float32 atol=1e-5, rtol=1e-5 on MPS. Execute in
    a separate fresh project process for independent evidence. Requires original
    inputs, the run's best checkpoint (or fixed-schedule last) and selected saved
    probabilities. Writes the replay JSON; failures propagate and preserve it.
    No training repeatability or exact continuation is inferred.
    """
    from .helpers.training_run_helper import replay_checkpoint

    return replay_checkpoint(run_id, output_dir)


def execute_training_notebook(output_dir="data/checks/milestone4/training-notebook"):
    """Run notebook 05 once in a fresh kernel; its two planned fits consume budget.

    ``output_dir`` is an unused ignored-data evidence directory. Returns the
    execution report with source fingerprints. Requires saved inputs/splits,
    locked MPS environment and the untouched two planned ledger slots. Existing
    evidence/duplicate fits are rejected. Notebook errors propagate with partial
    executed evidence. This is the producing experiment command, not a harmless
    readback: it launches tiny and calibration once, never a third fit.
    """
    from .helpers.augmentation_storage_helper import resolve_run
    from .helpers.notebook_helper import execute_notebook

    directory = resolve_run(output_dir)
    if (directory / "05_training.executed.ipynb").exists():
        raise FileExistsError("Existing notebook evidence is preserved.")
    return execute_notebook("05_training.ipynb", directory)
