# What the cell… and where

Identify and delineate individual cells in phase-contrast microscopy images from
the [Sartorius Cell Instance Segmentation competition](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation).
The derived reference uses the original Kaggle cell-instance annotations with
exact image-local mask duplicates removed; original files stay unchanged. The first
model will be a U-Net implemented and trained from scratch in PyTorch, followed by
a simple step that separates its predictions into individual cell masks.

This repository rebuilds a 2022 capstone as a small, reproducible investigation.
The goal is a readable implementation and an honestly evaluated baseline;
limited segmentation quality is a valid finding. The original project remains
in [`archive/`](archive/) as a reference.

## Project workflow

- [`lab.ipynb`](lab.ipynb) is the user-facing interface: explanations, parameters,
  calls, and results. Python modules contain the implementation; currently
  [`lab_setup.py`](lab_setup.py) provides the environment and original-input checks.
  [`lab_data.py`](lab_data.py) validates original instances, prepares grouped
  partitions, and supplies the interactive mask viewer.
- uv manages the project-local environment and locked dependencies.
- Original input files remain unchanged. Input fingerprints, recorded splits,
  configuration, and seeds will identify the data and processing used by each run.
- Later milestones add local MLflow tracking, the U-Net training pipeline, simple
  instance separation, held-out evaluation, and a repeated training run.

Milestone 1 is complete for the supplied data: the local MPS environment and all
606 training PNGs passed setup verification, with 73,585 annotation rows in
`train.csv`. The stable input identity and completion evidence are recorded in
the Lab brief and plan. Milestone 2 adds instance decoding, a grouped holdout,
three CV folds, and interactive ground-truth inspection. Model training and
segmentation-quality evaluation remain later work.
See [LAB.md](LAB.md) for decisions and the six milestones, and
[plan 001](plans/001-environment-and-data.md) for setup completion evidence and
[plan 002](plans/002-inventory-splits-and-ground-truth.md) for data preparation.

## Set up the environment

Use the repository root as the working directory. Install
[uv](https://docs.astral.sh/uv/getting-started/installation/) if needed. The Python
patch version is pinned in `.python-version`; dependencies are in `uv.lock`.
Before setup, check that `UV_PROJECT`, `UV_PROJECT_ENVIRONMENT`, `UV_PYTHON`,
`VIRTUAL_ENV`, and Jupyter overrides do not select a different project.

```sh
export UV_CACHE_DIR="$PWD/.uv-cache"
uv sync --locked
mkdir -p data/raw/sartorius data/setup
IPYTHONDIR="$PWD/data/setup/ipython" uv run --locked python -m ipykernel install --prefix .venv --name what-the-cell-uv --display-name "What the cell (uv)"
```

Select **What the cell (uv)** in your editor when opening [`lab.ipynb`](lab.ipynb).
The kernel is installed inside this Lab's `.venv`; reinstall it after recreating
or moving the environment. No global kernel registration is needed.

The setup check records the actual Python, package versions, platform, hardware,
and source/lockfile fingerprints. It tests a NumPy → PyTorch → MPS forward/backward
calculation with known results. A CPU-only import does not satisfy this check.

## Prepare the expected data

Use **your own Kaggle account** to download from the
[official Sartorius competition data page](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation/data).
The Lab does not download data or request API credentials.

Download and unpack the competition data so that its contents sit directly under
`data/raw/sartorius/`. Preserve the original filenames and directory structure:

```text
data/raw/sartorius/
  train.csv
  train/
    <image-id>.png
  test/
    <image-id>.png
  sample_submission.csv
  train_semi_supervised/
    <image-name>.png
  LIVECell_dataset_2021/
    annotations/
    images/
```

The required inputs for the MVP are:

| Input | Expected content |
| --- | --- |
| `train.csv` | Original per-cell annotations, including `id`, `annotation` (run-length encoding), `width`, `height`, and `cell_type`. Several rows can refer to the same image. |
| `train/<image-id>.png` | Every original image referenced by `train.csv`, with matching dimensions. |

`test/`, `sample_submission.csv`, `train_semi_supervised/`, and
`LIVECell_dataset_2021/` are included in the download and may remain in place.
They are not consumed by milestones 1 or 2. Operating-system files
such as `.DS_Store` are not inputs.

This unpacked layout is the canonical data layout. The checks read it in place:
no renaming, regrouping, moving, or replacement of original files is performed.
All inputs and generated outputs under `data/` are ignored by Git.

Existing compatibility support also accepts a competition ZIP, or `train.csv`
with a separate `train.zip`, in the same raw directory. Only in that case are
training files selectively materialized under `data/inputs/sartorius/`, preserving
the ZIP and any existing copies. This extra directory is unnecessary for the
canonical unpacked layout above.

## Verify setup

After placing the data, run this from the repository root:

```sh
uv run --locked python -c 'from lab_setup import execute_setup_notebook; execute_setup_notebook()'
```

This executes the setup cells of `lab.ipynb` in order in a fresh project kernel,
excluding the tagged milestone-2 sections. The source
notebook is preserved, and execution evidence goes to
`data/setup/lab.executed.ipynb`, including failure evidence when execution fails.
Unexpected errors and missing/invalid inputs produce a nonzero exit status.

### Run the checks without an LLM

The verification is fully implemented as ordinary Python in `lab_setup.py`.
Run the commands in a local terminal; no LLM, coding agent, model-service API,
or manual judgment is needed to execute the checks or decide whether they pass.
The complete command above verifies the environment, MPS calculation, and inputs
through the notebook. The notebook is executed by `nbclient`, not by an agent.

To check only the original data and its manifest, without starting a notebook
kernel or running the MPS check:

```sh
uv run --locked python -c 'import json; from lab_setup import verify_original_inputs; print(json.dumps(verify_original_inputs(), indent=2, sort_keys=True))'
```

Both commands exit with status **0** on success and a **nonzero** status for
missing, invalid, or changed required inputs. On the first successful data check,
the manifest is created; subsequent checks verify it without replacing the
established reference. The data-only command prints a JSON summary and both
commands save the input result in `data/setup/input_status.json`.

Validation rules are explicit in the Python implementation. Unchanged input
contents produce the same content-derived `input_id`; runtime timestamps and
machine-specific paths are recorded separately and may differ between runs.

### Before data is available

While awaiting the manual download, use the explicit partial mode:

```sh
uv run --locked python -c 'from lab_setup import execute_setup_notebook; execute_setup_notebook(allow_missing_inputs=True)'
```

This saves `data/setup/environment.executed.ipynb`. Missing inputs remain
**pending**, and no input manifest is fabricated. Corrupt inputs or changed
established inputs still raise errors. Environment success alone does not complete
milestone 1.

The same checks are available interactively in the notebook. Its
`allow_missing_inputs` parameter defaults to `False`.

## Evidence and input identity

| Path | Meaning |
| --- | --- |
| `data/setup/environment.json` | Actual interpreter, packages, source identities, and MPS calculation results |
| `data/setup/input_status.json` | Ready, pending, or invalid input status |
| `data/setup/input_manifest.json` | Created only for valid inputs: original content checksums, file sizes, source/provenance, image and annotation counts |
| `data/setup/*.executed.ipynb` | Executed copies, separate from the source notebook |

Validation checks required columns, repeated per-image annotation consistency,
all referenced PNGs, and their dimensions/readability. It does not decode RLE,
alter annotations, select a split, or inspect cell morphology. Unexpected
unreferenced PNGs are reported and preserved.

The input ID depends on sorted logical filenames, sizes, and content hashes,
independent of timestamps. Subsequent runs verify the established manifest and
preserve it on a mismatch. Locally generated hashes identify the received data;
they do not independently certify a Kaggle checksum. Preserve the originals and
the manifest; the commands above regenerate verification evidence.

## Check the implementation

```sh
uv run --locked ruff check lab_setup.py lab_data.py tests lab.ipynb
uv run --locked ruff format --check lab_setup.py lab_data.py tests lab.ipynb
uv run --locked python -m unittest discover -s tests -v
```

The standard-library tests use explicitly synthetic temporary fixtures under
`data/setup/validation/`, `data/inventory/validation/`, and
`data/splits/validation/`. They check input preservation, independently specified
RLE coordinates, overlapping/duplicate instances, grouped partitions, tamper
detection, and viewer callbacks. They do not establish real-data validity or
replace a live frontend check.

## Reproduce inventory, partitions, and ground-truth inspection

Run the complete notebook in a fresh project kernel:

```sh
uv run --locked python -c 'from lab_data import execute_data_notebook; execute_data_notebook()'
```

This verifies the unchanged original inputs, checks every raw RLE row, removes
exact image-local mask duplicates from the derived reference, prepares and
verifies the saved assignments, exports representative development overlays,
and saves `data/ground_truth/lab.executed.ipynb`. Environment/source evidence is
saved in `data/ground_truth/environment.json`, separately from milestone-1 setup
evidence. The source notebook remains unexecuted. Errors propagate as a nonzero
exit status. Execution is ordinary Python/nbclient and requires no agent or LLM.
On this Mac, native PyTorch/kernel execution may need to run outside a restrictive
agent sandbox; no CPU fallback is used.

To perform data preparation without a notebook or PyTorch/MPS operation:

```sh
uv run --locked python -c 'from lab_data import prepare_data; prepare_data()'
```

To independently verify original bytes, derived unique-instance/provenance tables,
and the saved partitions:

```sh
uv run --locked python -c 'import json; from lab_data import verify_saved_data; print(json.dumps(verify_saved_data(), indent=2, sort_keys=True))'
```

For live image selection and opacity changes, open the source notebook in a
widget-capable editor using the project kernel, or use the included JupyterLab:

```sh
uv run --locked jupyter lab lab.ipynb
```

Run cells in order. The viewer offers development images and displays original
and colored instance views side by side. Opacity zero preserves original pixels;
opacity one displays full mask colors. Colors and boundaries distinguish cells;
overlapping reference pixels display averaged colors without changing the
underlying retained masks. The viewer reports unique derived instance counts and
how many duplicate original rows were removed. A saved notebook cannot demonstrate live callbacks
without an active kernel/widget frontend.

The baseline defaults target 70/15/15 by **sample-group counts**, using a fixed
test reservation first. The exact full `sample_id` is the group key, including
all suffixes and observations across dates. Holdout stratification uses cell
types over groups; `StratifiedGroupKFold` balances image-level cell types while
keeping groups together. Test, baseline, and CV seeds are 20261227, 20261228, and
20261229 respectively. There is no seed search or model-based split selection.
Unequal group sizes produce these actual image counts:

| Context | Training | Validation | Fixed test |
| --- | ---: | ---: | ---: |
| Baseline holdout | 411 | 98 | 97 |
| CV fold 0 | 339 | 170 | 97 |
| CV fold 1 | 340 | 169 | 97 |
| CV fold 2 | 339 | 170 | 97 |
| Later final training | 509 | 0 | 97 |

The test set contains 61 groups; the development pool contains 342 groups.
Every development group validates exactly once and trains twice in CV. The
later final model starts from scratch on the full development pool after its
recipe and training duration are frozen using development evidence. No fold
checkpoint is selected as the final model. The fixed test set is reserved for
the final evaluation and independent training reproduction.

| Evidence path | Content |
| --- | --- |
| `data/inventory/images.csv` | Original/derived instance counts, removed counts, and derived geometry/overlap diagnostics |
| `data/inventory/instances.csv` | Retained unique instances with original CSV row identities, areas, and bounding boxes |
| `data/inventory/duplicate_instances.csv` | Removed original row → first retained original row, within each image |
| `data/inventory/summary.json` | Raw/derived counts, annotation policy, instance-table fingerprint, coverage, and area summaries |
| `data/splits/<split_id>/` | Explicit CSV assignments, resolved metadata, checked invariants, and actual source snapshot |
| `data/splits/frozen_test.json` | Protected input/group identity and exact fixed-test membership |
| `data/ground_truth/milestone2.json` | Current protocol IDs, inventory findings, and representative example references |
| `data/ground_truth/*.png` | Sparse/dense derived-mask examples and an original related-view pair |
| `data/ground_truth/lab.executed.ipynb` | Fresh-kernel full data-validation evidence |
| `data/ground_truth/frontend_check.json` | Observed live image-selection/opacity checks and their scope |

Each bundle uses `repeat`, `fold`, `image_id`, `group_id`, and `role` columns.
Its content-derived ID includes original-input identity, inventory, resolved
parameters, actual generator source/environment, and explicit membership.
Existing different bundle contents are preserved and rejected. The source
snapshot includes relevant uncommitted code, rather than only a Git base commit.
Future training can load exact membership through `load_split`; preprocessing
derivatives must inherit their original image's role.

The first successful preparation establishes `data/splits/frozen_test.json`.
Subsequent preparations preserve its bytes and reuse its exact membership.
Incompatible input/grouping, test-fraction, or seed changes raise an error instead
of replacing the test set. Changing the baseline validation fraction can produce
another development assignment while retaining that same test set. A deliberate
new test protocol requires an explicit new assignment and separately identified
store; do not delete the established reservation to obtain favorable results.

All 73,585 original instances decode with one-based **row-major** indexing.
Independent non-square fixtures and representative real-image alignment support
this convention; historical competition guidance was initially inconsistent.
See the [competition discussion](https://www.kaggle.com/c/sartorius-cell-instance-segmentation/discussion/279790)
and the preserved archived decoder. Overlapping training masks are explicitly
allowed by the [official data description](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation/data).
The original CSV has 115 additional pixel-identical instance entries across ten
images. The user selected exact deduplication in derived data: **73,585 original
rows produce 73,470 unique derived instances**. `read_annotations()` supplies this
derived reference to the inventory, viewer, and future consumers. For each image,
the first original CSV row for a pixel set is retained. Canonical validated RLE
intervals also identify equal masks encoded with different adjacent runs. Only
exact pixel equality is used; partial overlaps and matching shapes in different
images are retained. The removal map points directly to a retained original row.
The rule applies equally to derived training, validation, and test references.
The original CSV, PNGs, and input manifest are unchanged. The source of repeated
annotation entries is not established.

The notebook's **Observed data peculiarities and treatment** section records the
discovery and treatment of both issues. Duplicate example: original CSV rows
13170/13174 in `309be9da24d7` encode the same 294 pixels. Related-view example:
`9e8da786a80f` and `8e2b69117149` share
`cort[6-OHDA]_B1-1_Vessel-377_Ph_2`, have different `sample_date` values, and show
similar branching structures with displacement. Their original-geometry pair is
exported as `data/ground_truth/related-original-views.png`. This supports repeated
views of the same field, potentially taken at different times with image shifts;
the exact acquisition protocol/timing is unverified. All images are retained and
their full `sample_id` stays together in test reservation and every baseline/CV
context to prevent known related-view leakage. Different identifiers may still
share acquisition conditions and are not proven independent.

Overlap statistics and instance counts in the current inventory refer to the
deduplicated reference. Raw annotation count and removed-row provenance remain
explicit. The earlier, pre-dedup inventory and notebook evidence is preserved
under `data/inventory/pre-dedup/` and `data/ground_truth/pre-dedup/`; old split
bundles/source snapshots remain available. Technical decoding and visual
alignment do not certify every biological boundary or annotation completeness.

## Experiment reproduction

No training experiment exists yet. The commands above reproduce setup and data
validation/partition preparation, not model training or quality scores. Later
milestones will add the from-scratch U-Net, local MLflow tracking, instance
separation, held-out evaluation, and an independently repeated training run.
