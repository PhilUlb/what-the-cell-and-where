# What the cell… and where

Identify and delineate individual cells in phase-contrast microscopy images from
the [Sartorius Cell Instance Segmentation competition](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation).
The derived reference uses the original Kaggle annotations with exact image-local
mask duplicates removed; original files stay unchanged. Later work adds a U-Net
trained from scratch in PyTorch and a simple instance-separation step.

This repository rebuilds a 2022 capstone as a readable, reproducible investigation.
Limited segmentation quality is a valid finding. The original project remains
in [`archive/`](archive/) as a reference. Milestones 1 and 2 provide verified local
inputs, derived references, grouped assignments, and interactive inspection; no
model-training or model-quality experiment exists yet. Decisions and supporting
evidence are in [LAB.md](LAB.md), [plan 001](plans/001-environment-and-data.md), and
[plan 002](plans/002-inventory-splits-and-ground-truth.md).

## Work blocks and source organization

| Notebook | Associated public module | Purpose |
| --- | --- | --- |
| [01_data_preparation.ipynb](01_data_preparation.ipynb) | [scripts/data_preparation.py](scripts/data_preparation.py) | Original-input preparation, focused data findings, derived masks, grouped splits, and interactive inspection |
| [02_tests.ipynb](02_tests.ipynb) | [scripts/testing.py](scripts/testing.py) | Actual environment/MPS, Ruff/unit, original-byte, and prepared-data replay checks |

Each notebook imports its project entry points from its associated public module.
Those functions have parameter/return/error/prerequisite/side-effect docstrings.
Implementation functions are clustered under `scripts/helpers/`: original input
handling, environment checks, annotations, partition invariants, split storage and
generation, visualization, prepared-data replay, provenance/I/O, and notebook/test
execution. Shared helpers are imported rather than copied. Test definitions stay
in `tests/`. Notebook cells contain explanations, imports, parameters, calls, and
displays, with no function/class definitions or hidden processing.

The former monolithic `lab.ipynb`, `lab_setup.py`, and `lab_data.py` are superseded
by this layout; no root forwarding modules are retained. Historical executed
notebooks and immutable source/split snapshots remain under the ignored data root.
The permanent organization principles are recorded in [AGENTS.md](AGENTS.md).

## Set up the environment

Run commands from the repository root. Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
if necessary. The exact Python patch version is pinned in `.python-version`;
`pyproject.toml` and `uv.lock` identify locked dependencies. Before setup, check
that `UV_PROJECT`, `UV_PROJECT_ENVIRONMENT`, `UV_PYTHON`, `VIRTUAL_ENV`, and Jupyter
overrides do not select another project or environment.

```sh
export UV_CACHE_DIR="$PWD/.uv-cache"
uv sync --locked
mkdir -p data/raw/sartorius data/setup
IPYTHONDIR="$PWD/data/setup/ipython" uv run --locked python -m ipykernel install --prefix .venv --name what-the-cell-uv --display-name "What the cell (uv)"
```

Select **What the cell (uv)** when opening either notebook in an editor. The
kernel is registered under this Lab's `.venv`; reinstall it after recreating or
moving that environment. No global kernel registration is needed. Alternatively:

```sh
uv run --locked jupyter lab
```

Both source notebooks stay at the repository root, so ordinary `scripts.*`
imports work in interactive and noninteractive project kernels without path hacks.
The data notebook performs no PyTorch/MPS operation. The tests notebook records
actual interpreter, package, hardware/backend, and source identities, then checks
known float32 MPS forward/backward arithmetic and CPU/NumPy transfer. A CPU-only
import does not satisfy that check. Native PyTorch/kernel verification on this Mac
may need execution outside a restrictive agent sandbox; no CPU fallback is used.

## Prepare the expected data

Download the competition data manually using **your own Kaggle account** from the
[official data page](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation/data).
The Lab does not download inputs or request API credentials. Extract the contents
directly under `data/raw/sartorius/`, preserving names and directory structure:

```text
data/raw/sartorius/
  train.csv
  train/
    <image-id>.png
  test/
    <image-id>.png
  sample_submission.csv
  train_semi_supervised/
  LIVECell_dataset_2021/
    annotations/
    images/
```

Required inputs are the original `train.csv` and every `train/<image-id>.png`
referenced by it. The CSV has one row per cell annotation; repeated image IDs are
expected. `test/`, `sample_submission.csv`, `train_semi_supervised/`, and
`LIVECell_dataset_2021/` may remain alongside them, unused by the current work.
Operating-system debris such as `.DS_Store` is not an input.

The canonical unpacked inputs are checked in place without moving, renaming, or
rewriting them. Compatibility also accepts a manually supplied competition ZIP,
or `train.csv` plus a separate `train.zip`. Only that compatibility path selectively
materializes required training files under `data/inputs/sartorius/`, preserving the
ZIP and rejecting different existing copies. That directory is unnecessary for the
canonical layout. All inputs and outputs under `data/` are ignored by Git.

## Reproduce data preparation

Run the first work-block notebook in a fresh project kernel:

```sh
uv run --locked python -c 'from scripts.data_preparation import execute_preparation_notebook; execute_preparation_notebook()'
```

This verifies original bytes against the established manifest, structurally checks
every original RLE row, removes exact image-local duplicates from derived data,
prepares/checks saved partitions, exports examples and the related-view pair, and
displays the live-viewer state. Executed/failure evidence is saved separately as
`data/ground_truth/01_data_preparation.executed.ipynb`, with its execution/source
report in `01_data_preparation.execution.json`. The source stays unexecuted.
Unexpected errors propagate to a nonzero exit status.

For data preparation without a notebook or PyTorch/MPS operation:

```sh
uv run --locked python -c 'from scripts.data_preparation import prepare_data; prepare_data()'
```

For live image selection and opacity changes, open the first notebook in a
widget-capable frontend and run cells in order. The viewer offers saved development
images and displays original and deduplicated reference panels. Opacity zero
preserves original pixels; opacity one shows full mask colors. Partial overlaps
between retained instances display averaged colors. Counts and removed-row
provenance are explicit. Live callbacks require an active project kernel and
widget frontend; a saved output alone does not establish that controls work.

## Run the test work block

After preparing the data, execute the second notebook in a fresh project kernel:

```sh
uv run --locked python -c 'from scripts.testing import execute_tests_notebook; execute_tests_notebook()'
```

It checks the environment/MPS calculation, runs Ruff lint/format and actual
standard-library unittest subprocesses, verifies original bytes, and replays
saved reference/provenance/partition invariants. It saves
`data/checks/02_tests.executed.ipynb` and `02_tests.execution.json`, preserving the
source notebook and failure evidence. Check failures propagate. Environment,
implementation-check, and prepared-data reports are separate JSON files in
`data/checks/`. The original manifest/status remains under `data/setup/`.

The workflows are ordinary Python/nbclient and run without an LLM or coding agent.
The same public API can execute individual checks from a terminal:

```sh
uv run --locked python -c 'from scripts.testing import run_implementation_checks; print(run_implementation_checks())'
uv run --locked python -c 'from scripts.testing import check_original_inputs; print(check_original_inputs())'
uv run --locked python -c 'from scripts.testing import verify_prepared_data; print(verify_prepared_data())'
```

When manual inputs are absent, environment and synthetic checks can still run in
the explicit pending-input mode:

```sh
uv run --locked python -c 'from scripts.testing import execute_tests_notebook; execute_tests_notebook(allow_missing_inputs=True)'
```

Missing originals remain **pending**, and no manifest is fabricated. Corrupt or
changed established inputs still fail. If originals are present, missing derived
artifacts require running the preparation notebook first. Successful pending-mode
execution does not establish data readiness or complete either data investigation.

The focused checks can also be run directly:

```sh
uv run --locked ruff check scripts tests 01_data_preparation.ipynb 02_tests.ipynb
uv run --locked ruff format --check scripts tests 01_data_preparation.ipynb 02_tests.ipynb
uv run --locked python -m unittest discover -s tests -v
```

Synthetic fixtures live temporarily below `data/setup/validation/`,
`data/inventory/validation/`, and `data/splits/validation/`. They check independent
RLE coordinates, exact/equivalent-encoding duplicate handling, first-row retention,
partial overlaps, original preservation, viewer callbacks, grouped membership,
immutable-source checks, and protected test reservation. They do not prove
biological annotation accuracy or segmentation quality.

## Reference policy and grouped assignments

All 73,585 original rows are structurally checked with one-based **row-major**
indexing. Independent non-square fixtures, the archived decoder, and real-image
alignment support this convention; historical competition guidance was initially
inconsistent ([competition discussion](https://www.kaggle.com/c/sartorius-cell-instance-segmentation/discussion/279790)).
Partial overlap between distinct training masks is allowed by the
[official description](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation/data).

The user-selected derived policy removes 115 additional exact pixel masks across
ten images, retaining **73,470 unique instances**. The first original CSV row per
image/pixel set is retained; every removed row maps directly to that retained
row. Canonical validated intervals also identify equivalent RLE spellings. Partial
overlaps and equal masks in different images remain separate. The same policy
applies to derived training, validation, and test references. Original CSV/PNG
bytes and the established input manifest remain unchanged.

The preparation notebook's **Observed data peculiarities and treatment** section
records discovery and treatment of both issues. Duplicate example: original CSV
rows 13170/13174 in `309be9da24d7` encode the same 294 pixels. Related-view example:
`9e8da786a80f` and `8e2b69117149` share
`cort[6-OHDA]_B1-1_Vessel-377_Ph_2`, have different `sample_date` values, and show
similar branching structures with displacement. Their original-geometry pair is
shown and exported as `data/ground_truth/related-original-views.png`. This supports
repeated fields, potentially acquired at different times with image shifts; exact
acquisition timing/protocol and the duplicate-export cause remain unverified.
All original images stay present. Full `sample_id` grouping prevents known related
views from crossing roles, while different identifiers may still share acquisition
conditions and are not proven independent.

Holdouts target 70/15/15 by **sample-group counts**, with cell-type stratification
over groups. Three-fold `StratifiedGroupKFold` balances image-level cell types while
retaining entire groups. Test/baseline/CV seeds are 20261227/20261228/20261229, with
no seed search or model-based split selection. Unequal group sizes yield:

| Context | Training images | Validation images | Fixed test images |
| --- | ---: | ---: | ---: |
| Baseline holdout | 411 | 98 | 97 |
| CV fold 0 | 339 | 170 | 97 |
| CV fold 1 | 340 | 169 | 97 |
| CV fold 2 | 339 | 170 | 97 |
| Later final training | 509 | 0 | 97 |

The test set contains 61 groups; the 509-image development pool contains 342.
Each development group validates once and trains twice in CV. The later final
model starts from scratch on the full development pool after its recipe and
training duration are frozen using development evidence. No fold checkpoint is
selected as the final model. Test data is reserved for final evaluation and
independent training reproduction.

A successful preparation establishes `data/splits/frozen_test.json`; subsequent
runs preserve its bytes and exact membership. Incompatible input/grouping,
test-fraction, or seed changes raise an error instead of replacing that set.
Development-validation fractions can vary while retaining the same test. A
purposefully new test protocol requires an explicit separately identified
assignment/store, not deletion of the established reservation.

## Evidence and identities

| Path | Content |
| --- | --- |
| `data/setup/input_manifest.json` | Original file sizes/checksums, source/provenance, stable input identity |
| `data/setup/input_status.json` | Ready, pending, or invalid original-input status |
| `data/inventory/images.csv` | Original/derived/removed counts and derived geometry diagnostics |
| `data/inventory/instances.csv` | Retained rows, original CSV identities, mask areas/bounds |
| `data/inventory/duplicate_instances.csv` | Removed original row → first retained original row |
| `data/inventory/summary.json` | Annotation policy, raw/derived counts, fingerprints and focused findings |
| `data/splits/<split_id>/` | Explicit membership, metadata, checks, and actual source snapshots |
| `data/splits/frozen_test.json` | Protected input/group identity and exact fixed-test membership |
| `data/ground_truth/milestone2.json` | Current preparation source/split IDs and example references |
| `data/ground_truth/01_data_preparation.*` | Executed preparation notebook and source/execution report |
| `data/checks/02_tests.*` | Executed verification notebook and source/execution report |
| `data/checks/*.json` | Actual environment, lint/unit, and prepared-data replay reports |

Membership tables use `repeat`, `fold`, `image_id`, `group_id`, and `role`.
Content-derived bundle IDs identify original bytes, derived inventory/annotation
policy, resolved parameters, actual source/environment, and explicit membership.
Actual snapshots cover both current notebooks and every production module/helper,
including relevant uncommitted changes. Timestamp and absolute machine path do not
define source/split identity. Existing different bundle contents are preserved and
rejected, rather than silently replaced. Module relocation changes provenance IDs
without changing the original inputs, deduplicated reference, or image memberships.

Original content identity is independent of report timestamps; locally generated
hashes identify the received data rather than independently certifying a Kaggle
checksum. Preserve originals and the manifest. The documented commands regenerate
current evidence. Historical setup and monolithic-notebook evidence remains under
`data/setup/`, `data/ground_truth/`, and their `pre-dedup/` subdirectories; old split
bundles/source snapshots are retained. No data is committed. Technical checks do
not certify every biological boundary or annotation completeness.
