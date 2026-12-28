"""One durable milestone-4 ledger, shared by notebooks, attempts and corrections."""

import json
from datetime import UTC, datetime

from .io_helper import _write_json
from .path_helper import DATA_ROOT

BUDGET_PATH = DATA_ROOT / "checks/milestone4/budget.json"
LIMITS = {
    "fits": 3,
    "training_seconds_per_fit": 600,
    "training_seconds_total": 1800,
    "preparation_seconds_per_fit": 900,
    "preparation_seconds_total": 2700,
    "cumulative_artifact_bytes": 10 * 1024**3,
}


def load_ledger():
    """Initialize only once; never reset allowances by relabeling run paths."""
    if not BUDGET_PATH.exists():
        _write_json(
            BUDGET_PATH,
            {
                "schema_version": 1,
                "limits": LIMITS,
                "fits": [],
                "replaced_checkpoint_bytes": 0,
            },
        )
    ledger = json.loads(BUDGET_PATH.read_text())
    if ledger["limits"] != LIMITS:
        raise ValueError("The package's agreed budget limits differ.")
    return ledger


def artifact_bytes():
    """Count every current package output/store/copy, including failed evidence."""
    return sum(
        path.stat().st_size
        for root in (
            DATA_ROOT / "runs/milestone4",
            DATA_ROOT / "mlflow",
            DATA_ROOT / "checks/milestone4",
        )
        if root.exists()
        for path in root.rglob("*")
        if path.is_file()
    )


def check_storage(extra_bytes=0):
    """Preflight retained plus superseded checkpoint bytes and the next allocation."""
    ledger = load_ledger()
    size = artifact_bytes() + ledger["replaced_checkpoint_bytes"]
    if size + extra_bytes > LIMITS["cumulative_artifact_bytes"]:
        raise RuntimeError(
            "The cumulative milestone-4 artifact budget would be exceeded."
        )
    return {
        "current_bytes": artifact_bytes(),
        "superseded_checkpoint_bytes": ledger["replaced_checkpoint_bytes"],
        "cumulative_bytes": size,
        "remaining_bytes": LIMITS["cumulative_artifact_bytes"] - size,
    }


def _preparation_seconds_used(ledger):
    """Count fit and teaching preparation against the same aggregate allowance."""
    return sum(fit["preparation_seconds"] for fit in ledger["fits"]) + ledger.get(
        "teaching_preparation_seconds", 0
    )


def require_preparation_allowance(next_allowance=60):
    """Reject before preparation when its declared next-operation reserve cannot fit."""
    ledger = load_ledger()
    if (
        LIMITS["preparation_seconds_total"] - _preparation_seconds_used(ledger)
        < next_allowance
    ):
        raise TimeoutError(
            "Stop before preparation: insufficient aggregate allowance for the next operation."
        )


def record_teaching_preparation(seconds):
    """Persist actual inspection time, including failed work, before rejecting overruns."""
    ledger = load_ledger()
    ledger["teaching_preparation_seconds"] = (
        ledger.get("teaching_preparation_seconds", 0) + seconds
    )
    _write_json(BUDGET_PATH, ledger)
    if _preparation_seconds_used(ledger) > LIMITS["preparation_seconds_total"]:
        raise RuntimeError(
            "A preparation budget boundary was breached; actual teaching time was preserved."
        )


def reserve_fit(purpose):
    """Reserve before preparation, conservatively counting failed/partial attempts."""
    ledger = load_ledger()
    if purpose not in ("tiny", "calibration"):
        raise ValueError(
            "Only the two declared fits are enabled; reserve needs a diagnosed correction."
        )
    if any(fit["purpose"] == purpose for fit in ledger["fits"]):
        raise RuntimeError(
            "This planned fit was already attempted; preserve evidence and diagnose before using the reserve."
        )
    if any(fit["status"] not in ("completed", "failed") for fit in ledger["fits"]):
        raise RuntimeError(
            "An unfinished fit remains in the shared ledger; reconcile its evidence first."
        )
    if len(ledger["fits"]) >= LIMITS["fits"]:
        raise RuntimeError("The package fit count is exhausted.")
    if (
        sum(fit["training_seconds"] for fit in ledger["fits"])
        >= LIMITS["training_seconds_total"]
    ):
        raise RuntimeError("The aggregate training time is exhausted.")
    require_preparation_allowance()
    check_storage(extra_bytes=1024**3)
    slot = len(ledger["fits"])
    ledger["fits"].append(
        {
            "purpose": purpose,
            "status": "preparation",
            "started_at": datetime.now(UTC).isoformat(),
            "training_seconds": 0.0,
            "preparation_seconds": 0.0,
            "run_id": None,
        }
    )
    _write_json(BUDGET_PATH, ledger)
    return slot


def update_fit(slot, **values):
    """Persist actual use and reject a breached time boundary, including failure use."""
    ledger = load_ledger()
    ledger["fits"][slot].update(values)
    ledger["storage"] = check_storage()
    _write_json(BUDGET_PATH, ledger)
    fit = ledger["fits"][slot]
    if (
        fit["training_seconds"] > LIMITS["training_seconds_per_fit"]
        or sum(item["training_seconds"] for item in ledger["fits"])
        > LIMITS["training_seconds_total"]
    ):
        raise RuntimeError(
            "A training budget boundary was breached; preserve incomplete evidence."
        )
    if (
        fit["preparation_seconds"] > LIMITS["preparation_seconds_per_fit"]
        or _preparation_seconds_used(ledger) > LIMITS["preparation_seconds_total"]
    ):
        raise RuntimeError(
            "A preparation budget boundary was breached; preserve incomplete evidence."
        )


def remaining_seconds(slot, phase):
    """Return the tighter remaining per-fit/aggregate phase allowance."""
    ledger = load_ledger()
    key = f"{phase}_seconds"
    return min(
        LIMITS[f"{phase}_seconds_per_fit"] - ledger["fits"][slot][key],
        LIMITS[f"{phase}_seconds_total"]
        - (
            _preparation_seconds_used(ledger)
            if phase == "preparation"
            else sum(fit[key] for fit in ledger["fits"])
        ),
    )


def record_checkpoint_replacement(path):
    """Count superseded same-run checkpoint bytes too, rather than freeing allowance."""
    if path.exists() and path.resolve().is_relative_to(
        (DATA_ROOT / "runs/milestone4").resolve()
    ):
        ledger = load_ledger()
        ledger["replaced_checkpoint_bytes"] += path.stat().st_size
        _write_json(BUDGET_PATH, ledger)
