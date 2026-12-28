"""Explicit local MLflow tracking and practical readback for notebook 06."""

import json
from contextlib import contextmanager
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from .helpers.io_helper import _sha256, _write_json
from .helpers.path_helper import DATA_ROOT

EXPERIMENT_NAME = "milestone4-unet-learning"
TRACKING_ROOT = DATA_ROOT / "mlflow"


def configure_tracking():
    """Select this Lab's SQLite experiment and explicit local artifact directory.

    No server is required for logging. Returns experiment ID, tracking URI and
    artifact location. Creates only data/mlflow/ and its SQLite/artifact store;
    an existing experiment must retain the same artifact location or ValueError
    is raised. The locked installed MLflow version is required. This changes
    process-local MLflow selection, never a remote service or model registry.
    """
    TRACKING_ROOT.mkdir(parents=True, exist_ok=True)
    tracking_uri = "sqlite:///" + str(TRACKING_ROOT / "tracking.sqlite")
    artifact_location = (TRACKING_ROOT / "artifacts").as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            EXPERIMENT_NAME, artifact_location=artifact_location
        )
        experiment = mlflow.get_experiment(experiment_id)
    if experiment.artifact_location != artifact_location:
        raise ValueError(
            "The experiment artifact location differs from this Lab's store."
        )
    mlflow.set_experiment(experiment_id=experiment.experiment_id)
    return {
        "experiment_id": experiment.experiment_id,
        "tracking_uri": tracking_uri,
        "artifact_location": artifact_location,
    }


@contextmanager
def start_tracked_run(purpose):
    """Track preparation through completion/failure using an actual MLflow run.

    ``purpose`` labels the tiny or calibration demonstration. Yields its run ID
    after selecting local tracking. The caller must reserve budget first. Normal
    context exit marks FINISHED; exceptions mark FAILED and propagate. Initial
    purpose/phase tags distinguish searchable intent from numeric configuration.
    Writes SQLite metadata/local artifacts only; no fit or service is launched.
    """
    configure_tracking()
    with mlflow.start_run(run_name=purpose) as run:
        mlflow.set_tags({"purpose": purpose, "package": "004", "phase": "preparation"})
        yield run.info.run_id


def log_configuration(configuration, identities, run_dir):
    """Log resolved scalar settings, identifying tags and rich metadata artifacts.

    Requires an active local run, ``configuration`` dict with scalar model/fit
    values and ``identities`` with source/input/reference/split identifiers.
    ``run_dir`` is the owning data/runs/milestone4/<run_id> directory. Params are
    fixed choices; tags are searchable labels; exact lists/manifests/source bytes
    are files. Returns None. Writes params/tags and logs configuration, environment,
    source snapshot and subsets JSON files already prepared by the runner.
    API/I/O errors propagate. Dataset IDs alone do not preserve original files.
    """
    mlflow.log_params(
        {
            key: value
            for key, value in configuration.items()
            if isinstance(value, (str, int, float, bool))
        }
    )
    mlflow.set_tags({**identities, "run_directory": str(run_dir)})
    mlflow.log_artifacts(str(Path(run_dir) / "reference"), artifact_path="reference")
    for name in (
        "configuration.json",
        "subsets.json",
        "source_snapshot.json",
        "environment.json",
        "identities.json",
        "preflight.json",
    ):
        mlflow.log_artifact(str(Path(run_dir) / name), artifact_path="metadata")


def log_epoch_metrics(metrics, step):
    """Log actual numeric observations at an explicit optimizer-step coordinate.

    ``metrics`` maps names to finite numbers, e.g. train.loss/validation.dice.
    ``step`` is the completed optimizer count, not an implicit wall-clock epoch.
    Requires an active local run; returns None and appends metric histories in
    SQLite. Invalid/nonfinite observations or MLflow failures propagate. It does
    not change model parameters, invent metrics or perform autologging.
    """
    import math

    if not all(math.isfinite(float(value)) for value in metrics.values()):
        raise ValueError("Refuse to log nonfinite metric observations.")
    mlflow.log_metrics({key: float(value) for key, value in metrics.items()}, step=step)


def log_run_artifacts(run_dir):
    """Preserve checkpoints/diagnostics and augmentation linkage, without data copies.

    ``run_dir`` must belong to the active local run and contain its current
    summary/history plus checkpoints and diagnostics. Returns None. Copies those
    small artifacts into data/mlflow/artifacts/; these bytes count toward the shared
    storage cap. Logs the augmentation manifests/draws/checks, never its samples.
    A failure.json is logged when present, preserving incomplete-run evidence.
    Missing optional completion files are skipped so preparation failures can be
    recorded; actual MLflow/I/O errors propagate. No fit or registry is created.
    """
    directory = Path(run_dir)
    for name in ("summary.json", "history.json", "failure.json"):
        if (directory / name).exists():
            mlflow.log_artifact(str(directory / name), artifact_path="observations")
    for name in ("checkpoints", "diagnostics"):
        if (directory / name).is_dir():
            mlflow.log_artifacts(str(directory / name), artifact_path=name)
    for name in ("configuration.json", "manifest.json", "checks.json"):
        path = directory / "augmentation" / name
        if path.exists():
            mlflow.log_artifact(str(path), artifact_path="augmentation")


def compare_runs(run_ids):
    """Search actual runs and read metric histories without launching another fit.

    ``run_ids`` is the explicit list handed off by notebook 05. Returns a compact
    table of purpose, status, configuration, source/data IDs and final metrics,
    plus train/validation history per run. Requires the local SQLite store and
    existing runs from this experiment; missing/foreign IDs raise ValueError.
    Reads tracking metadata only. Different subset sizes/purposes make these
    educational comparisons, not a controlled quality experiment.
    """
    store = configure_tracking()
    table = mlflow.search_runs(
        experiment_ids=[store["experiment_id"]],
        filter_string="tags.package = '004'",
        output_format="list",
    )
    found = {run.info.run_id: run for run in table}
    if len(set(run_ids)) != len(run_ids) or any(
        run_id not in found for run_id in run_ids
    ):
        raise ValueError(
            "Run IDs must identify distinct runs in this local experiment."
        )
    client = MlflowClient()
    return {
        "store": store,
        "runs": [
            {
                "run_id": run_id,
                "status": found[run_id].info.status,
                "artifact_uri": found[run_id].info.artifact_uri,
                "params": found[run_id].data.params,
                "tags": found[run_id].data.tags,
                "latest_metrics": found[run_id].data.metrics,
                "histories": {
                    name: [
                        {"step": point.step, "value": point.value}
                        for point in client.get_metric_history(run_id, name)
                    ]
                    for name in ("train.loss", "validation.loss", "validation.dice")
                },
                "artifact_directories": [
                    item.path for item in client.list_artifacts(run_id)
                ],
            }
            for run_id in run_ids
        ],
        "interpretation": "Compare provenance and behavior; subset sizes/purposes differ, so no quality ranking is justified.",
    }


def retrieve_checkpoint(run_id, output_dir):
    """Retrieve a logged checkpoint, verify its bytes and reconstruct the model.

    ``run_id`` must be a completed local milestone-4 run. ``output_dir`` is a new
    destination under ignored data/. Returns local retrieval path, SHA256, exact
    loaded-state agreement and model placement. Reads the run-selected best/last
    path, downloads that artifact using the actual MLflow API and reconstructs
    UNet on MPS without optimization. Requires saved source/summary/store and a
    working MPS backend. Existing outputs, mismatched bytes or state raise, with
    no overwrite. Creates the retrieved checkpoint and retrieval.json; these
    copied bytes count toward the single package ledger's storage allowance.
    """
    from .helpers.augmentation_storage_helper import resolve_run
    from .helpers.training_budget_helper import check_storage
    from .training import load_checkpoint

    configure_tracking()
    summary_path = DATA_ROOT / "runs/milestone4" / run_id / "summary.json"
    summary = json.loads(summary_path.read_text())
    name = Path(summary["selected_checkpoint"]).name
    destination = resolve_run(output_dir)
    if destination.exists():
        raise FileExistsError("Existing retrieval evidence is preserved.")
    check_storage(
        extra_bytes=Path(summary["selected_checkpoint"]).stat().st_size + 65536
    )
    destination.mkdir(parents=True)
    retrieved = MlflowClient().download_artifacts(
        run_id, f"checkpoints/{name}", dst_path=str(destination)
    )
    if _sha256(Path(retrieved)) != _sha256(Path(summary["selected_checkpoint"])):
        raise ValueError("The retrieved checkpoint bytes differ from the owning run.")
    model, checkpoint = load_checkpoint(retrieved)
    import torch

    state_equal = all(
        torch.equal(model.state_dict()[key].cpu(), value)
        for key, value in checkpoint["model_state"].items()
    )
    if not state_equal:
        raise ValueError("Reconstructed model state differs.")
    report = {
        "run_id": run_id,
        "retrieved_path": retrieved,
        "sha256": _sha256(Path(retrieved)),
        "state_equal": state_equal,
        "device": str(next(model.parameters()).device),
        "epoch": checkpoint["epoch"],
        "step": checkpoint["step"],
    }
    _write_json(destination / "retrieval.json", report)
    check_storage()
    return report


def execute_tracking_notebook(
    run_ids, output_dir="data/checks/milestone4/tracking-notebook"
):
    """Execute notebook 06 in a fresh project kernel using explicit completed runs.

    ``run_ids`` comes from notebook 05's results; ``output_dir`` is an unused
    ignored-data path. Returns source/execution evidence. Requires local tracking,
    saved runs and native MPS for reconstruction; missing prerequisites or cell
    errors propagate and preserve partial evidence. Writes an executed copy,
    readback JSON and one checkpoint retrieval. Launches no fit or server.
    """
    from .helpers.augmentation_storage_helper import resolve_run
    from .helpers.notebook_helper import execute_notebook

    directory = resolve_run(output_dir)
    if (directory / "06_mlflow.executed.ipynb").exists():
        raise FileExistsError("Existing notebook evidence is preserved.")
    return execute_notebook(
        "06_mlflow.ipynb",
        directory,
        parameter_tag="tracking-parameters",
        parameters={"run_ids": list(run_ids), "evidence_dir": str(directory)},
    )


def save_tracking_readback(run_ids, output_dir):
    """Save compare_runs' actual metadata/history report for notebook evidence.

    ``run_ids`` explicitly identifies completed fits; ``output_dir`` lies under
    data/. Returns the compact comparison including readback path. Existing
    different readback evidence is preserved by rejecting its path. Requires the
    local store; writes one JSON file, without model updates or a UI service.
    Missing runs or storage errors propagate.
    """
    from .helpers.augmentation_storage_helper import resolve_run

    directory = resolve_run(output_dir)
    path = directory / "mlflow-readback.json"
    if path.exists():
        raise FileExistsError("Existing readback evidence is preserved.")
    result = compare_runs(run_ids)
    _write_json(path, result)
    return result
