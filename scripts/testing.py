"""Public verification entry points for ``02_tests.ipynb`` and terminal use."""

import json

from .helpers import environment_helper as _environment
from .helpers import input_helper as _inputs
from .helpers import prepared_data_helper as _prepared
from .helpers import test_helper as _implementation
from .helpers.io_helper import _write_json
from .helpers.notebook_helper import execute_notebook as _execute_notebook
from .helpers.path_helper import CHECKS_DIR as _CHECKS_DIR


def check_environment():
    """Verify this Lab's locked interpreter and actual MPS arithmetic.

    Returns
    -------
    dict
        Actual Python/package/platform/source identities, hardware details, and
        checked float32 forward/backward results from Apple's MPS backend.

    Raises
    ------
    RuntimeError
        The interpreter/pin differs, the project environment is not selected,
        or MPS is unavailable. Arithmetic assertion and unexpected errors propagate.

    Notes
    -----
    Requires this Mac's project-local uv environment and a working MPS backend;
    it does not fall back to CPU. Writes ``data/checks/environment.json``, including
    failure evidence when possible. This is a tiny capability check, not model
    training, throughput calibration, or evidence of segmentation quality.
    """
    return _environment.check_environment()


def check_original_inputs(allow_missing=False):
    """Verify original image/annotation bytes against the established manifest.

    Parameters
    ----------
    allow_missing : bool, default False
        If true, absent manual inputs return a clearly marked pending result.
        Corruption or changed established inputs always raises an error.

    Returns
    -------
    dict
        Ready or pending status, stable input identity, required image/row counts,
        and manifest action. Pending does not establish data readiness.

    Raises
    ------
    FileNotFoundError
        Required manual inputs are missing in strict mode.
    ValueError
        CSV/PNG structure, metadata, or bytes disagree with the input contract or
        protected original-input identity.

    Notes
    -----
    Canonical inputs are read in place. Manually supplied ZIPs may selectively
    materialize required training inputs under ``data/inputs/sartorius/`` without
    replacing different existing bytes. Creates a manifest only for first valid
    input preparation; later checks preserve it. Refreshes only the input status
    report under ``data/setup/``. It does not decode or deduplicate annotations.
    """
    return _inputs.verify_original_inputs(allow_missing=allow_missing)


def run_implementation_checks():
    """Run Ruff lint/format and the actual standard-library test suite.

    Returns
    -------
    dict
        Check status, exact subprocess arguments/return codes, captured output,
        source/test fingerprints, and the number of unit tests actually run.

    Raises
    ------
    RuntimeError
        Any lint, format, or unit-test subprocess fails. Its output is preserved
        before the failure propagates to the notebook or terminal.

    Notes
    -----
    Uses the current project interpreter and fresh subprocesses from the Lab root.
    Test definitions stay in ``tests/``; synthetic fixture data stays below the
    ignored data root. Writes ``data/checks/implementation_checks.json``. Successful
    implementation tests do not substitute for real-data verification or model
    evidence. The locked development dependencies must already be installed.
    """
    return _implementation.run_implementation_checks()


def verify_prepared_data(allow_missing=False):
    """Replay original-byte, derived-reference, and saved-partition checks.

    Parameters
    ----------
    allow_missing : bool, default False
        Permit absent original inputs to remain pending. Present but unprepared
        data still requires running ``01_data_preparation.ipynb`` first.

    Returns
    -------
    dict
        Verified input identity, retained/removed instance counts, current split
        IDs and invariants, or a pending result for absent allowed inputs.

    Raises
    ------
    FileNotFoundError
        Original data is absent in strict mode, or preparation artifacts are missing.
    ValueError
        Original bytes, deduplication provenance, derived-instance fingerprints,
        immutable split contents, or fixed test membership are inconsistent.

    Notes
    -----
    This loads saved assignments instead of choosing a new split. It validates
    the 73,470 retained references and 115 removal mappings for the supplied data,
    preserving partial overlaps and all original images. It writes the actual
    result to ``data/checks/prepared_data.json`` and refreshes the original-input
    status report; it does not rerun preparation or change reference membership.
    """
    result = _prepared.verify_saved_data(allow_missing=allow_missing)
    _write_json(_CHECKS_DIR / "prepared_data.json", result)
    return result


def execute_tests_notebook(allow_missing_inputs=False):
    """Execute environment, implementation, and prepared-data checks in a fresh kernel.

    Parameters
    ----------
    allow_missing_inputs : bool, default False
        Inject the notebook's explicit missing-input parameter. True allows absent
        originals to remain pending; it does not fabricate successful data checks.

    Returns
    -------
    dict
        Execution status, source fingerprints, ordered cell count, and saved path.
        Successful pending-mode execution is not completion of data preparation.

    Raises
    ------
    RuntimeError
        The registered project kernel does not select this Lab's environment.
    Exception
        Any environment, lint/unit, original-input, or prepared-data error propagates.

    Notes
    -----
    Run preparation first when original inputs are present. Uses this Lab's uv
    kernel from the repository root and saves executed/failure evidence separately
    as ``data/checks/02_tests.executed.ipynb`` plus an execution JSON. Preserves
    the source notebook and runs without an LLM or prior kernel state. Native
    PyTorch verification may need execution outside a restrictive agent sandbox.
    """
    return _execute_notebook(
        "02_tests.ipynb",
        _CHECKS_DIR,
        parameter_tag="test-parameters",
        parameters={"allow_missing_inputs": bool(allow_missing_inputs)},
    )


def verify_augmentation_data(run_dir=None, allow_missing=True):
    """Verify a saved augmentation run without requiring a model or training.

    Parameters
    ----------
    run_dir : str, pathlib.Path or None, default None
        Owning run to verify. None reads data/checks/augmentation_latest.json,
        written only by successful diagnostic example generation.
    allow_missing : bool, default True
        If no diagnostic pointer exists yet, return an explicit pending result so
        the earlier setup/preparation checks remain usable before milestone 3.

    Returns
    -------
    dict
        Actual persisted-array, provenance, reference and partition checks, or an
        explicit pending status. No missing run is represented as successful.

    Raises
    ------
    FileNotFoundError, ValueError
        Strict-mode outputs are missing or present output/reference checks fail.

    Notes
    -----
    Requires prepared originals and a completed augmentation run for success.
    Uses the augmentation work block's public verifier and writes its actual
    result to data/checks/augmentation_data.json. This readback does not replace
    independent fresh-process regeneration or live notebook-control evidence.
    """
    from .data_augmentation import verify_augmentation_run

    pointer = _CHECKS_DIR / "augmentation_latest.json"
    if run_dir is None and not pointer.exists():
        if not allow_missing:
            raise FileNotFoundError("Run 03_data_augmentation.ipynb first.")
        result = {
            "status": "pending",
            "reason": "No saved augmentation diagnostic run yet.",
        }
    else:
        run_dir = run_dir or json.loads(pointer.read_text())["run_dir"]
        result = {**verify_augmentation_run(run_dir), "run_dir": str(run_dir)}
    _write_json(_CHECKS_DIR / "augmentation_data.json", result)
    return result


def verify_training_data(allow_missing=True):
    """Verify saved bounded training evidence without running an optimizer step.

    ``allow_missing=True`` reports pending before notebook 05 has produced its
    two planned fits; strict mode raises instead. Returns actual source/checkpoint
    identities, sampling coverage, learning/finite checks and shared budget use.
    Requires saved run metadata and files; mismatches propagate as errors rather
    than resetting budget or repeating training. Writes only
    data/checks/milestone4/training-readback.json. This readback is separate from
    fresh-process checkpoint probability replay, actual UI inspection and final
    training repeatability, and does not replace them.
    """
    from .helpers.training_verification_helper import verify_training_artifacts

    return verify_training_artifacts(allow_missing)
