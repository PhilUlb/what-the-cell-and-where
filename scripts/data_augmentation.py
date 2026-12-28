"""Public augmentation workflows for ``03_data_augmentation.ipynb`` and training."""

import copy
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .helpers import augmentation_helper as _transform
from .helpers import augmentation_storage_helper as _storage
from .helpers import augmentation_visualization_helper as _visualization
from .helpers.io_helper import _sha256, _write_json
from .helpers.notebook_helper import execute_notebook as _execute_notebook
from .helpers.path_helper import CHECKS_DIR, DATA_ROOT
from .helpers.provenance_helper import source_identity as _source_identity


def validate_augmentation_configuration(configuration):
    """Validate and resolve an ordered, finite augmentation recipe.

    Parameters
    ----------
    configuration : dict
        ``operations`` is an ordered list of dictionaries with a ``name``, optional
        ``enabled``/``probability`` and operation-specific parameters. Numeric
        parameters accept a scalar or a two-element inclusive bounded interval
        (continuous draws for floats, inclusive integer draws for integers).
        ``seed`` defaults to 20261228; ``variants_per_image`` defaults to 1 and
        must be in 1..100. See :func:`augmentation_options` for supported bounds.

    Returns
    -------
    dict
        Independent resolved configuration with explicit defaults. An empty list
        is an identity reference for diagnostics, not a training recipe.

    Raises
    ------
    ValueError
        Names, keys, types, finite bounds, probabilities or counts are invalid.

    Notes
    -----
    Requires only the locked NumPy/Pillow environment. Does not read data, draw
    randomness, create files, initialize a model, or select a training recipe.
    """
    return _transform.validate_configuration(configuration)


def augment_instances(
    image, masks, instance_ids, configuration, *, source_id, variant=0, validity=None
):
    """Transform normalized pixels and separate instance references together.

    Parameters
    ----------
    image : numpy.ndarray
        Nonempty HxW float32 grayscale pixels in [0,1]. Inputs are never modified.
    masks : numpy.ndarray
        NxHxW boolean masks; overlaps are allowed and retained separately.
    instance_ids : numpy.ndarray
        N unique int64 retained original CSV row IDs, never relabeled after crops.
    configuration : dict
        Ordered recipe accepted by :func:`validate_augmentation_configuration`.
    source_id : str
        Stable original image identity used with seed/variant to key PCG64 draws.
    variant : int, default 0
        Zero-based index below the configured finite ``variants_per_image``.
    validity : numpy.ndarray or None, default None
        HxW boolean source-validity mask. None means all pixels are original.
        Synthetic padding is invalid, contains no instances, and has zero pixels.

    Returns
    -------
    tuple[dict, dict]
        Independent image/masks/instance_ids/validity arrays and realized operation
        draws, seeds, integer crop windows, clipped IDs and empty-mask removals.
        Intensity operations preserve masks. Geometry samples masks with nearest
        neighbor and images with bilinear interpolation where needed. Elastic
        fields are bicubic, border-tapered and clamped to the source canvas.

    Raises
    ------
    ValueError
        Input dtypes/shapes/ranges/identities or configuration are invalid.

    Notes
    -----
    Uses CPU NumPy/Pillow and creates no files. Image intensity results are clipped
    to [0,1]. Crop/scale fragments keep source IDs, including disconnected pieces;
    only empty masks are removed. Numerical replay is scoped to the recorded
    environment. This function does not certify biological plausibility.
    """
    sample = {
        "image": image,
        "masks": masks,
        "instance_ids": instance_ids,
        "validity": np.ones(image.shape, dtype=bool) if validity is None else validity,
    }
    return _transform.transform_sample(sample, configuration, source_id, variant)


def augmentation_options():
    """Return the supported operation names, defaults, bounds and sampling contract.

    Returns
    -------
    dict
        Independent operation-to-parameter schemas. A parameter tuple contains
        minimum, maximum, diagnostic default, and kind (number/integer/boolean).
        Flips have no numeric parameters; rotation uses counterclockwise turns.

    Notes
    -----
    Defaults serve inspection only and do not select a training recipe. Brightness
    is additive; contrast is relative to the valid-pixel mean; gamma uses normalized
    pixels; Gaussian blur uses reflected boundaries and a ceil(3*sigma) radius.
    Crop fractions refer to current height/width and available top/left offsets.
    Scale either keeps a centered original canvas or returns the resized canvas.
    This read-only call performs no I/O and requires no prepared inputs.
    """
    return copy.deepcopy(_transform.PARAMETERS)


def materialize_augmentations(
    image_ids,
    configuration,
    run_dir,
    *,
    split_id=None,
    repeat=0,
    fold=0,
    purpose="training",
    max_bytes=1_073_741_824,
):
    """Freshly generate one selected finite recipe inside its owning run.

    Parameters
    ----------
    image_ids : list[str]
        Distinct original IDs. Training purpose accepts only the selected context's
        train members; diagnostics may also inspect validation. Test is rejected.
    configuration : dict
        Ordered operations, seed and finite variants-per-image. Training requires
        at least one enabled operation with positive probability.
    run_dir : str or pathlib.Path
        Explicit directory below this Lab's ignored data root, outside preserved
        input/reference directories. Existing ``augmentation/`` is never reused.
    split_id : str or None, default None
        Immutable saved split bundle; None selects the prepared baseline holdout.
    repeat, fold : int, default 0
        Saved membership context; derivatives retain its original group/role.
    purpose : {"training", "diagnostic"}, default "training"
        Labels intended use without training a model or using MLflow.
    max_bytes : int, default 1073741824
        Explicit sample-output budget, checked against a conservative uncompressed
        estimate before writing and actual compressed bytes afterwards.

    Returns
    -------
    dict
        Run directory, content identity, actual sample count/bytes and readback
        checks. A preparation count/size estimate is also printed before writing.

    Raises
    ------
    FileNotFoundError, ValueError
        Preparation is missing/inconsistent, membership is disallowed, recipe or
        bounded geometry/budget is invalid, or saved output verification fails.
    FileExistsError
        Run-owned augmentation outputs already exist; different data is preserved.

    Notes
    -----
    Verify originals and saved references first. Create configuration, manifest,
    actual source snapshot, checks and lossless NPZ pairs under
    ``run_dir/augmentation/``. Pairs contain float32 pixels, bit-packed separate
    masks/validity and int64 IDs; load them with :func:`load_augmented_sample`.
    Each call generates anew from originals. There is no cross-run cache, epoch
    resampling, automatic deletion, exhaustive combination search or model setup.
    Unexpected failures preserve partial outputs and a failure check when possible.
    """
    config = validate_augmentation_configuration(configuration)
    context = _storage.load_context(split_id, repeat, fold)
    return _storage.materialize(
        context,
        [{"name": "selected", "configuration": config}],
        image_ids,
        run_dir,
        purpose,
        max_bytes,
    )


def load_augmented_sample(run_dir, sample_id):
    """Read and validate one saved example for a later training consumer.

    Parameters
    ----------
    run_dir : str or pathlib.Path
        Owning run directory with a complete augmentation manifest.
    sample_id : str
        Exact sample ID from that manifest's entries.

    Returns
    -------
    dict
        Float32 HxW ``image`` in [0,1], boolean NxHxW ``masks``, unique int64
        ``instance_ids``, boolean HxW ``validity`` and a ``metadata`` entry carrying
        source group/role, shape, recipe and realized draws. Overlaps are separate.

    Raises
    ------
    KeyError, FileNotFoundError, ValueError
        ID/files are absent or file/array identity or the shape/dtype contract fails.

    Notes
    -----
    Performs read-only I/O; no torch, MLflow, regeneration, relabeling, resize or
    batching is performed. Later loss calculation must exclude invalid padding.
    Use :func:`verify_augmentation_run` to check the complete run/reference linkage.
    """
    directory = _storage.resolve_run(run_dir) / "augmentation"
    manifest = json.loads((directory / "manifest.json").read_text())
    entry = next(
        (entry for entry in manifest["entries"] if entry["sample_id"] == sample_id),
        None,
    )
    if entry is None:
        raise KeyError(sample_id)
    path = (directory / entry["file"]).resolve()
    if (
        not path.is_relative_to((directory / "samples").resolve())
        or _sha256(path) != entry["file_sha256"]
    ):
        raise ValueError("Saved sample path/checksum differs.")
    sample = _storage.read_sample(path)
    if _storage.array_identity(sample) != entry["array_sha256"]:
        raise ValueError("Saved array contents differ.")
    return {**sample, "metadata": entry}


def verify_augmentation_run(run_dir, replay_dir=None):
    """Verify saved arrays/reference linkage and optionally regenerate a new run.

    Parameters
    ----------
    run_dir : str or pathlib.Path
        Complete diagnostic or training augmentation run to check read-only.
    replay_dir : str, pathlib.Path or None, default None
        If supplied, regenerate its exact finite recipes from preserved originals
        into this distinct new directory. No previous augmented files are inputs
        to generation. Invoke in a fresh process for independent replay evidence.

    Returns
    -------
    dict
        Passed file/array/count/source/reference/membership checks. Replay adds the
        independently generated run and exact array/content-identity comparison.

    Raises
    ------
    FileNotFoundError, ValueError, FileExistsError
        Bytes, source snapshot, inputs, annotation policy, instance IDs or roles
        disagree; replay source/environment differs; or replay output exists.

    Notes
    -----
    Exact float32 array and discrete mask replay is required in the recorded local
    CPU environment. This is data-pipeline replay, not training repeatability or
    accuracy evidence. Replay preserves its comparison JSON in the new run; it
    does not replace the original outputs. Original verification refreshes only
    the existing setup input-status report, preserving the manifest and raw bytes.
    """
    report = _storage.verify_materialized(run_dir)
    directory = _storage.resolve_run(run_dir) / "augmentation"
    manifest = json.loads((directory / "manifest.json").read_text())
    context = _storage.load_context(
        manifest["split_id"], manifest["repeat"], manifest["fold"]
    )
    for key, expected in (
        ("input_id", context["input_id"]),
        ("inventory_id", context["inventory"]["inventory_id"]),
        ("annotation_policy", context["inventory"]["annotation_policy"]),
    ):
        if manifest[key] != expected:
            raise ValueError(f"Augmentation reference differs: {key}.")
    image_ids = sorted({entry["source"]["image_id"] for entry in manifest["entries"]})
    _storage._validate_request(
        context, manifest["recipes"], image_ids, manifest["purpose"]
    )
    for entry in manifest["entries"]:
        original = context["annotations"][entry["source"]["image_id"]]
        assignment = context["assignments"][entry["source"]["image_id"]]
        if (
            entry["source"]["instance_ids"]
            != [row["source_row"] for row in original["annotations"]]
            or entry["source"]["group_id"] != assignment["group_id"]
            or entry["source"]["role"] != assignment["role"]
            or entry["source"]["cell_type"] != original["cell_type"]
        ):
            raise ValueError("Augmented source-instance or partition metadata differs.")
    report["reference_membership_checked"] = True
    report["source_matches_current"] = (
        _source_identity()["source_id"] == manifest["source_id"]
    )
    if replay_dir is not None:
        if not report["source_matches_current"]:
            raise ValueError(
                "Replay requires the recorded source version; earlier evidence was preserved."
            )
        replay = _storage.materialize(
            context, manifest["recipes"], image_ids, replay_dir, manifest["purpose"]
        )
        if replay["content_id"] != manifest["content_id"]:
            raise ValueError("Freshly regenerated arrays, draws or environment differ.")
        report["replay"] = {
            **replay,
            "comparison": "exact typed arrays, masks, IDs, draws and content identity",
        }
        _write_json(
            Path(replay["run_dir"]) / "augmentation/replay_comparison.json", report
        )
    return report


def _new_run():
    return (
        DATA_ROOT
        / "runs"
        / (
            "augmentation-"
            + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
            + "-"
            + uuid.uuid4().hex[:8]
        )
    )


def generate_augmentation_examples(run_dir=None, seed=20261228):
    """Generate the fixed finite diagnostic gallery, not a training recipe.

    Parameters
    ----------
    run_dir : str, pathlib.Path or None, default None
        New run destination under data/. None creates a unique data/runs/ path.
    seed : int, default 20261228
        Recorded seed for each individual operation and two order-sensitive
        crop/elastic compositions; no seed search is performed.

    Returns
    -------
    dict
        Run location/identity, samples/bytes/checks and three selected original IDs.
        Exactly one middle-count training image per type is chosen by annotation
        count then ID; identity + eleven operations + two compositions yield 42
        examples. This selection does not use prediction quality or test data.

    Raises
    ------
    FileNotFoundError, ValueError, FileExistsError
        Original/reference/split checks fail, seed/budget is invalid, or outputs
        already exist. No model or MLflow prerequisite is needed.

    Notes
    -----
    Writes the finite diagnostic run and data/checks/augmentation_latest.json,
    a pointer for the verification notebook. The full raw images/masks remain
    unchanged. Live viewer previews are separate exploratory in-memory examples;
    saved diagnostics and first-training augmentation choices remain distinct.
    """
    context = _storage.load_context()
    image_ids = _storage.representative_ids(context)
    result = _storage.materialize(
        context, _storage.example_recipes(seed), image_ids, run_dir or _new_run()
    )
    result["image_ids"] = image_ids
    result["seed"] = seed
    _write_json(CHECKS_DIR / "augmentation_latest.json", result)
    return result


def augmentation_gallery(result, opacity=0.45):
    """Export and display the finite original/augmented pixel-and-mask gallery.

    Parameters
    ----------
    result : dict
        Successful run result returned by generate_augmentation_examples.
    opacity : float, default 0.45
        Reference overlay opacity in [0,1]; zero displays original pixel values
        in valid areas. Purple display annotations identify invalid padding.

    Returns
    -------
    IPython.display.HTML
        Saved-pair comparisons with stable source-row instance colors, original
        aspect ratios and expandable realized-parameter/boundary-event details.

    Notes
    -----
    Requires prepared originals and a complete run. Saves lossless diagnostic PNGs
    and a standalone index.html under its augmentation/previews/. Existing different
    previews are preserved and raise FileExistsError; missing files or inconsistent
    samples propagate errors. This is inspection, not biological/quality validation.
    """
    _storage.verify_materialized(result["run_dir"])
    return _visualization.gallery(result["run_dir"], _storage.load_context(), opacity)


def create_augmentation_viewer(result, configuration=None, opacity=0.45):
    """Create live single-operation/composition controls for development images.

    Parameters
    ----------
    result : dict
        Successful diagnostic result supplying the initial representative images.
    configuration : dict or None, default None
        Editable ordered composition; None supplies crop then elastic for diagnosis
        only. Individual operations also expose bounded parameter controls.
    opacity : float, default 0.45
        Initial overlay opacity in [0,1]. Image, operation, parameters, composition
        JSON and visible seed can be changed; Next seed increments that seed.

    Returns
    -------
    ipywidgets.VBox
        Four image panels, controls, realized trace/counts and explicit validation
        errors. A live widget-capable frontend and project kernel are required.

    Notes
    -----
    Tests are excluded; selector entries are saved development members. No model,
    MLflow or disk cache is used. Retains only the current image pair in RAM and
    writes no files during interaction. These exploratory previews do not replace
    the separately saved gallery/replay evidence. Invalid initial configuration,
    seed or opacity raises ValueError; missing references propagate errors. Live
    preview seeds are limited to 0..2**53-1 for exact browser number representation.
    """
    context = _storage.load_context()
    config = validate_augmentation_configuration(
        configuration
        if configuration is not None
        else {
            "seed": result["seed"],
            "operations": [{"name": "crop"}, {"name": "elastic"}],
        }
    )
    if config["seed"] > 2**53 - 1:
        raise ValueError("Live preview seeds must lie in 0..2**53-1.")
    if not 0 <= opacity <= 1:
        raise ValueError("Opacity must lie in [0,1].")
    development = [
        image_id
        for image_id, row in context["assignments"].items()
        if row["role"] != "test"
    ]
    first = result["image_ids"][0]
    if first not in development:
        raise ValueError("Viewer examples must belong to the development pool.")
    image_ids = [first, *sorted(set(development) - {first})]
    return _visualization.create_viewer(
        context, config, image_ids, config["seed"], opacity
    )


def execute_augmentation_notebook(run_dir=None):
    """Execute the complete augmentation work block in a fresh project kernel.

    Parameters
    ----------
    run_dir : str, pathlib.Path or None, default None
        New data-root run directory; None selects a unique data/runs/ destination.

    Returns
    -------
    dict
        Ordered fresh-kernel execution/source report and owning run directory.

    Raises
    ------
    RuntimeError, FileNotFoundError, ValueError, FileExistsError
        The registered Lab kernel is wrong, prerequisites/configuration fail, or
        outputs exist. Unexpected notebook errors propagate with saved evidence.

    Notes
    -----
    Runs 03_data_augmentation.ipynb from the Lab root using locked dependencies.
    Saves the executed copy and source/execution JSON in the new run separately
    from the unexecuted source. Generates the 42-example diagnostic run, gallery
    and verification evidence; no training or MLflow is executed. Headless success
    does not alone establish live widget behavior. Follow with a separate fresh
    process calling verify_augmentation_run(..., replay_dir=...) for replay proof.
    """
    destination = _storage.resolve_run(run_dir or _new_run())
    report = _execute_notebook(
        "03_data_augmentation.ipynb",
        destination,
        parameter_tag="augmentation-parameters",
        parameters={"run_dir": str(destination), "augmentation_seed": 20261228},
    )
    return {**report, "run_dir": str(destination)}
