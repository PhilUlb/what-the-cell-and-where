"""Public entry points for ``01_data_preparation.ipynb`` and its reproduction."""

from datetime import UTC, datetime

from .helpers import annotation_helper as _annotations
from .helpers import input_helper as _inputs
from .helpers import prepared_data_helper as _prepared
from .helpers import split_helper as _splits
from .helpers import split_storage_helper as _storage
from .helpers import visualization_helper as _visualization
from .helpers.io_helper import _write_json
from .helpers.notebook_helper import execute_notebook as _execute_notebook
from .helpers.path_helper import GROUND_TRUTH_DIR as _GROUND_TRUTH_DIR
from .helpers.provenance_helper import source_identity as _source_identity


def prepare_data(test_fraction=0.15, validation_fraction=0.15, seed=20261227):
    """Prepare deduplicated references and all agreed grouped partitions.

    Parameters
    ----------
    test_fraction : float, default 0.15
        Fraction of original sample groups reserved for the fixed test set.
    validation_fraction : float, default 0.15
        Baseline validation fraction relative to all sample groups, rather than
        only the development pool. Unequal group sizes change realized image ratios.
    seed : int, default 20261227
        Fixed test seed; baseline and three-fold CV use ``seed + 1`` and
        ``seed + 2``. Existing test reservation parameters must match.

    Returns
    -------
    dict
        Input identity, raw/derived inventory counts and provenance, baseline/CV/
        final-fit split IDs and checks, exported examples, and source identity.

    Raises
    ------
    FileNotFoundError
        Original inputs are missing. Follow the README's manual Kaggle preparation.
    ValueError
        Original bytes changed, annotations are malformed, or partition parameters
        conflict with the protected test reservation or grouping constraints.

    Notes
    -----
    Run from this Lab's locked uv environment. Original CSV/PNG bytes and the
    established input manifest are preserved. Derived inventory/removal tables
    are regenerated under ``data/inventory/``; immutable split bundles and the
    protected reservation are checked/saved under ``data/splits/``. Representative
    development overlays and ``milestone2.json`` go under ``data/ground_truth/``.
    Every distinct mask stays separate; only exact image-local pixel duplicates
    are removed. This function performs no model training or MPS calculation.

    Examples
    --------
    >>> result = prepare_data()
    >>> result["inventory"]["annotation_count"]
    73470
    """
    inputs = _inputs.verify_original_inputs()
    data_dir = _prepared.input_directory()
    annotations = _annotations.read_annotations(data_dir)
    images, inventory = _annotations.build_inventory(annotations, inputs["input_id"])
    if (
        len(images) != inputs["image_count"]
        or inventory["original_annotation_count"] != inputs["annotation_rows"]
        or inventory["annotation_count"] + inventory["removed_duplicate_count"]
        != inputs["annotation_rows"]
    ):
        raise ValueError("Inventory counts disagree with the established inputs.")
    splits = _splits.create_splits(
        images, inputs["input_id"], test_fraction, validation_fraction, seed
    )
    baseline = _storage.load_split(
        splits["baseline"]["split_id"], inputs["input_id"], images
    )
    examples = _visualization.export_examples(images, baseline, data_dir)
    result = {
        "status": "passed",
        "input_id": inputs["input_id"],
        "inventory": inventory,
        "splits": splits,
        "examples": examples,
        "checked_at": datetime.now(UTC).isoformat(),
        "source_id": _source_identity()["source_id"],
    }
    _write_json(_GROUND_TRUTH_DIR / "milestone2.json", result)
    return result


def data_summary(result):
    """Create the notebook's readable inventory and partition tables.

    Parameters
    ----------
    result : dict
        Successful result returned by :func:`prepare_data`, including resolved
        inventory findings and all three saved partition contexts.

    Returns
    -------
    IPython.display.HTML
        Counts of raw, retained, and removed annotations and per-role image/group/
        cell-type tables. Pass it to IPython ``display`` in the notebook.

    Notes
    -----
    This formats existing findings; it neither recomputes partitions nor writes
    files. A structurally incomplete result raises ``KeyError``.
    """
    return _visualization.data_summary(result)


def create_mask_viewer(result, opacity=0.45):
    """Create live original/reference views for the saved development images.

    Parameters
    ----------
    result : dict
        Successful preparation result. Its baseline split must still match the
        current input/inventory identity and protected test reservation.
    opacity : float, default 0.45
        Initial mask opacity on the 0–1 scale; the notebook slider can change it.

    Returns
    -------
    ipywidgets.VBox
        Image selector, opacity slider, provenance text, original image, and
        colored deduplicated reference. Display it in a widget-capable frontend.

    Raises
    ------
    FileNotFoundError, ValueError
        Required inventory/input files are absent or saved split identity checks
        fail. Run :func:`prepare_data` first using the preserved originals.

    Notes
    -----
    Only development images are offered; the fixed test set remains reserved.
    Callbacks use the active project kernel and retain image-local rendering
    state. Exact duplicate annotations are removed, partial overlaps survive,
    and opacity zero preserves the original pixels. No files are created here.
    """
    return _visualization.create_mask_viewer(
        image_ids=_prepared.development_image_ids(result),
        opacity=opacity,
        data_dir=_prepared.input_directory(),
    )


def related_image_example(image_ids):
    """Show a pair of unchanged original views sharing one full sample identifier.

    Parameters
    ----------
    image_ids : sequence of two str
        Original image IDs used for the notebook's focused related-view evidence.
        Both must share the exact full ``sample_id``.

    Returns
    -------
    IPython.display.Image
        Side-by-side original pixels at native geometry, labeled with image IDs,
        sample identifiers, and the original ``sample_date`` metadata.

    Raises
    ------
    ValueError
        The sequence does not have two entries or the sample identifiers differ.
    KeyError, FileNotFoundError
        An ID is unknown or required original/manifest files are unavailable.

    Notes
    -----
    Requires prepared/verified inputs. Writes only the derived comparison image
    ``data/ground_truth/related-original-views.png``. Similarity and displacement
    are qualitative evidence; this function does not infer exact acquisition
    timing or register, merge, or modify original images.
    """
    return _visualization.related_image_example(
        image_ids, data_dir=_prepared.input_directory()
    )


def execute_preparation_notebook():
    """Reproduce the complete preparation notebook in a fresh project kernel.

    Returns
    -------
    dict
        Execution status, ordered code-cell count, source fingerprints, timestamps,
        and the saved executed-notebook path.

    Raises
    ------
    RuntimeError
        The registered ``what-the-cell-uv`` kernel does not belong to this Lab.
    Exception
        Any notebook execution failure is propagated, including missing/changed
        inputs, invalid annotations, or partition inconsistencies.

    Notes
    -----
    Uses the existing project kernel and runs cells in order from the Lab root.
    The source notebook is preserved. Executed/failure evidence is saved under
    ``data/ground_truth/01_data_preparation.executed.ipynb`` with an execution JSON.
    No LLM, training run, or hidden interactive state is required. Install/register
    the locked environment and kernel as documented in the README first.
    """
    return _execute_notebook("01_data_preparation.ipynb", _GROUND_TRUTH_DIR)
