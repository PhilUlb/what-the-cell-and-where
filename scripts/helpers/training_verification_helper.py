"""Read and falsify bounded-run evidence without fitting or replacing artifacts."""

import json
from pathlib import Path

from . import training_budget_helper as budget
from .io_helper import _digest, _sha256, _write_json
from .path_helper import DATA_ROOT
from .training_notebook_helper import verify_learning_notebooks


def verify_training_artifacts(allow_missing):
    ledger = budget.load_ledger()
    fits = ledger["fits"]
    if not fits:
        if not allow_missing:
            raise FileNotFoundError("Run the two planned fits in notebook 05 first.")
        return {"status": "pending", "reason": "No milestone-4 real-data fit yet."}
    if len(fits) > 3 or any(fit["status"] != "completed" for fit in fits):
        raise ValueError(
            "An incomplete/failed fit needs explicit diagnosis; no success is inferred."
        )
    reports = []
    for fit in fits:
        directory = DATA_ROOT / "runs/milestone4" / fit["run_id"]
        summary = json.loads((directory / "summary.json").read_text())
        config = json.loads((directory / "configuration.json").read_text())
        source = json.loads((directory / "source_snapshot.json").read_text())
        subsets = json.loads((directory / "subsets.json").read_text())
        orders = json.loads((directory / "sampling_orders.json").read_text())
        manifest = json.loads((directory / "augmentation/manifest.json").read_text())
        if (
            _digest(source["files"]) != summary["identities"]["source_id"]
            or _digest(config) != summary["identities"]["configuration_id"]
        ):
            raise ValueError("Run source/configuration snapshot identity differs.")
        if (
            _sha256(Path(summary["selected_checkpoint"]))
            != summary["selected_checkpoint_sha256"]
        ):
            raise ValueError("Selected checkpoint bytes differ.")
        if summary["steps"] != config["steps"] or len(orders) != config["epochs"]:
            raise ValueError("The fit did not complete its predeclared schedule.")
        if (
            not summary["all_gradients_finite"]
            or not summary["every_step_changed_head_weights"]
            or summary["changed_state_tensors"] < 1
        ):
            raise ValueError("Finite-gradient/changed-weight evidence is missing.")
        if (
            summary["purpose"] == "tiny"
            and not summary["tiny_learning_check"]["passed"]
        ):
            raise ValueError("The tiny same-set loss did not decrease as required.")
        expected = set(subsets["train"]) | {
            entry["sample_id"] for entry in manifest["entries"]
        }
        if any(
            set(order["sample_ids"]) != expected
            or len(order["sample_ids"]) != len(expected)
            for order in orders
        ):
            raise ValueError("Epochs do not sample originals/variants once each.")
        if any(
            row["assignment"]["role"] != role
            for role in ("train", "validation")
            for image_id in subsets[role]
            for row in [subsets["rows"][image_id]]
        ):
            raise ValueError("Saved subset role linkage differs.")
        if manifest["image_ids"] != sorted(subsets["train"]) or len(
            manifest["entries"]
        ) != len(subsets["train"]):
            raise ValueError("Fresh run-owned variants do not cover the train sources.")
        reports.append(
            {
                "run_id": fit["run_id"],
                "purpose": fit["purpose"],
                "steps": summary["steps"],
                "checkpoint_sha256": summary["selected_checkpoint_sha256"],
                "source_id": summary["identities"]["source_id"],
                "source_packages": source["packages"],
            }
        )
    if (
        sum(fit["training_seconds"] for fit in fits) > 1800
        or any(
            fit["training_seconds"] > 600 or fit["preparation_seconds"] > 900
            for fit in fits
        )
        or sum(fit["preparation_seconds"] for fit in fits)
        + ledger.get("teaching_preparation_seconds", 0)
        > 2700
    ):
        raise ValueError("The shared training/preparation cap was exceeded.")
    report = {
        "status": "passed",
        "fits": reports,
        "storage": budget.check_storage(),
        "teaching_excerpts": verify_learning_notebooks(),
        "fit_slots_remaining": 3 - len(fits),
        "scope": "Read-only schedule/source/sampling/checkpoint/learning evidence; no new fit or independent retraining.",
    }
    _write_json(DATA_ROOT / "checks/milestone4/training-readback.json", report)
    return report
