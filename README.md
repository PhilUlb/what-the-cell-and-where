# What the cell… and where

Identify and delineate individual cells in phase-contrast microscopy images from
the [Sartorius Cell Instance Segmentation competition](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation).
The derived reference uses the original Kaggle annotations with exact image-local
mask duplicates removed; original files stay unchanged. The small PyTorch U-Net now supports bounded foreground-training checks and
local MLflow tracking. A simple instance-separation step remains later work.

This repository rebuilds a 2022 capstone as a readable, reproducible investigation.
Limited segmentation quality is a valid finding. The original project remains
in [`archive/`](archive/) as a reference. Milestones 1–3 provide verified local
inputs, derived references, grouped assignments, configurable augmentation and
interactive inspection. Milestone 4 adds three learning notebooks and short
foreground-training checks; no instance score or final model is established. Decisions and supporting
evidence are in [LAB.md](LAB.md), [plan 001](plans/001-environment-and-data.md), and
[plan 002](plans/002-inventory-splits-and-ground-truth.md), and
[plan 003](plans/003-data-augmentation.md).

## Work blocks and source organization

| Notebook | Associated public module | Purpose |
| --- | --- | --- |
| [01_data_preparation.ipynb](01_data_preparation.ipynb) | [scripts/data_preparation.py](scripts/data_preparation.py) | Original-input preparation, focused data findings, derived masks, grouped splits, and interactive inspection |
| [02_tests.ipynb](02_tests.ipynb) | [scripts/testing.py](scripts/testing.py) | Actual environment/MPS, Ruff/unit, original-byte, and prepared-data replay checks |
| [03_data_augmentation.ipynb](03_data_augmentation.ipynb) | [scripts/data_augmentation.py](scripts/data_augmentation.py) | Configurable joint image/instance-mask augmentation, finite saved diagnostics, replay and live visual inspection |
| [04_pytorch_unet.ipynb](04_pytorch_unet.ipynb) | [scripts/unet.py](scripts/unet.py) | Read and exercise the complete registered model, tensor/device flow and padding/skip geometry |
| [05_training.ipynb](05_training.ipynb) | [scripts/training.py](scripts/training.py) | Read loss/update/validation/checkpoint source; produce the two bounded real-data fits |
| [06_mlflow.ipynb](06_mlflow.ipynb) | [scripts/experiment_tracking.py](scripts/experiment_tracking.py) | Read actual manual logging calls, compare existing runs and retrieve/reconstruct a checkpoint |

Each notebook imports its project entry points from its associated public module.
Those functions have parameter/return/error/prerequisite/side-effect docstrings.
Implementation functions are clustered under `scripts/helpers/`: original input
handling, environment checks, annotations, partition invariants, split storage and
generation, visualization, prepared-data replay, provenance/I/O, and notebook/test
execution, joint augmentation, run-local augmentation storage and visual controls.
Shared helpers are imported rather than copied. Test definitions stay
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

Select **What the cell (uv)** when opening a source notebook in an editor. The
kernel is registered under this Lab's `.venv`; reinstall it after recreating or
moving that environment. No global kernel registration is needed. Alternatively:

```sh
uv run --locked jupyter lab
```

All six source notebooks stay at the repository root, so ordinary `scripts.*`
imports work in interactive and noninteractive project kernels without path hacks.
The preparation/augmentation notebooks perform no PyTorch/MPS operation. The tests notebook records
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

## Reproduce augmentation and visual inspection

Run the third notebook in order in a fresh project kernel after data preparation:

```sh
uv run --locked python -c 'from scripts.data_augmentation import execute_augmentation_notebook; print(execute_augmentation_notebook())'
```

The command prints a unique `data/runs/augmentation-.../` directory. It saves the
executed notebook/source report there and generates 42 diagnostic image/mask pairs:
one middle-count training image per cell type, an identity reference, each of
eleven operations, and two explicitly selected crop/elastic composition orders.
It uses no test images, model, trainer or MLflow and does not choose a first
training recipe. The verified sample pairs occupy 25,187,163 bytes; the complete
executed gallery/notebook run occupies about 127 MB. The default 1 GiB budget
covers sample files; gallery/notebook copies are additional diagnostic artifacts.

The supported operation names are `horizontal_flip`, `vertical_flip`, `rotate90`,
`brightness`, `contrast`, `gamma`, `gaussian_noise`, `gaussian_blur`, `scale`,
`elastic`, and `crop`. `augmentation_options()` returns supported parameter
bounds/defaults; public docstrings explain exact semantics. Open
`03_data_augmentation.ipynb` in a widget-capable frontend to compare original and
augmented pixels/instances, inspect each operation's parameters, edit an ordered
composition, change seed, and adjust opacity. Live previews stay in memory and
are explicitly separate from the finite saved gallery. Invalid JSON/ranges show
errors; an active kernel is required for callbacks.

For independent replay, use the printed run directory as the first argument and
a **new** replay directory as the second. This starts a separate fresh process:

```sh
uv run --locked python -c 'import sys; from scripts.data_augmentation import verify_augmentation_run; print(verify_augmentation_run(sys.argv[1], replay_dir=sys.argv[2]))' data/runs/milestone3-verified data/runs/my-new-augmentation-replay
```

The documented milestone-3 verification used `data/runs/milestone3-verified/` and
`data/runs/milestone3-independent-replay/`; these already exist locally. Replay
regenerates from originals and compares exact float32 pixels, logical boolean
masks/validity, source IDs, draws and content identity in the recorded environment.
There is no reuse of an earlier run's augmented files for generation. Existing
outputs are preserved and rejected; use fresh paths for another execution.

Later training embeds the same standalone configuration/API. This is a usage
example, not the selected first-training recipe:

```python
from scripts.data_augmentation import materialize_augmentations

configuration = {
    "seed": 20261228,
    "variants_per_image": 2,
    "operations": [
        {"name": "horizontal_flip", "probability": 0.5},
        {"name": "brightness", "delta": [-0.1, 0.1]},
        {"name": "crop", "height_fraction": 0.75, "width_fraction": 0.75},
    ],
}
result = materialize_augmentations(
    ["c362cb822d6b"], configuration, "data/runs/my-new-run", purpose="training"
)
```

Numeric two-element lists are sampling intervals, not a Cartesian-product request.
Selection, order, enabled flags, probabilities, bounds and finite variant count
are resolved and saved. The default split is the saved baseline; `split_id`,
`repeat` and `fold` select a saved CV/final context without regenerating membership.
Training purpose requires an enabled recipe and accepts only that context's train
members. Diagnostics may inspect development validation members; fixed test members
are always rejected. Empty recipes serve identity checks/visual comparison only.
No cross-run cache, epoch resampling, automatic deletion or exhaustive settings
store exists. Before writing, output count and conservative size are reported and
checked against `max_bytes`; actual compressed sample bytes are recorded afterwards.

Each run owns `augmentation/configuration.json`, `manifest.json`,
`source_snapshot.json`, `checks.json` and `samples/*.npz`. Use
`load_augmented_sample(run_dir, sample_id)` with an ID from the manifest to read
float32 HxW pixels in [0,1], separate boolean NxHxW masks, int64 retained CSV-row
IDs, boolean HxW validity and metadata. Exact overlaps survive. A crop retains all
nonempty visible fragments, including disconnected pieces of a source instance;
only empty masks are removed. Original and newly clipped borders, removals and
resampling coincidences are recorded without relabeling/merging cells. Centered
scale padding has zero stored pixels/false validity and is shown purple only in
diagnostic views; later loss calculation must exclude it. Variable output shapes
are explicit; model/batch handling belongs to milestone 4. No augmentation is
applied to the agreed full-image validation/test evaluation references.

Technical replay/alignment do not establish biological realism, annotation
completeness or improved segmentation quality. Deformation and resampling can
change shape/area and remove tiny masks. Training selection, original/augmented
sampling and aggregate compute/storage limits remain separate future decisions.

## Run the test work block

After preparing the data, execute the second notebook in a fresh project kernel:

```sh
uv run --locked python -c 'from scripts.testing import execute_tests_notebook; execute_tests_notebook()'
```

It checks the environment/MPS calculation, runs Ruff lint/format and actual
standard-library unittest subprocesses, verifies original bytes, and replays
saved reference/provenance/partition invariants and the latest saved augmentation
run. Before augmentation examples exist, that additional check explicitly reports
pending; it never fabricates successful augmentation evidence. It saves
`data/checks/02_tests.executed.ipynb` and `02_tests.execution.json`, preserving the
source notebook and failure evidence. Check failures propagate. Environment,
implementation-check, prepared-data and augmentation reports are separate JSON files in
`data/checks/`. The original manifest/status remains under `data/setup/`.

The workflows are ordinary Python/nbclient and run without an LLM or coding agent.
The same public API can execute individual checks from a terminal:

```sh
uv run --locked python -c 'from scripts.testing import run_implementation_checks; print(run_implementation_checks())'
uv run --locked python -c 'from scripts.testing import check_original_inputs; print(check_original_inputs())'
uv run --locked python -c 'from scripts.testing import verify_prepared_data; print(verify_prepared_data())'
uv run --locked python -c 'from scripts.testing import verify_augmentation_data; print(verify_augmentation_data(allow_missing=False))'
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
uv run --locked ruff check scripts tests 01_data_preparation.ipynb 02_tests.ipynb 03_data_augmentation.ipynb 04_pytorch_unet.ipynb 05_training.ipynb 06_mlflow.ipynb
uv run --locked ruff format --check scripts tests 01_data_preparation.ipynb 02_tests.ipynb 03_data_augmentation.ipynb 04_pytorch_unet.ipynb 05_training.ipynb 06_mlflow.ipynb
uv run --locked python -m unittest discover -s tests -v
```

Synthetic fixtures live temporarily below `data/setup/validation/`,
`data/inventory/validation/`, `data/splits/validation/`, and temporary
`data/augmentation-synthetic-*/` directories. They check independent
RLE coordinates, exact/equivalent-encoding duplicate handling, first-row retention,
partial overlaps, original preservation, viewer callbacks, grouped membership,
immutable-source checks, protected test reservation, joint augmentation geometry,
crop/overlap/empty/padding behavior, RNG independence, lossless roundtrips,
run-isolation/budget/tampering rejection, and live widget callbacks. There are 43
tests, including 17 augmentation tests and 11 training/teaching-source tests. They do not prove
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
| `data/runs/<run_id>/augmentation/` | Selected finite image/mask pairs, configuration, source snapshot, manifest, draws and readback/replay checks |
| `data/runs/<run_id>/augmentation/previews/` | Optional finite PNG comparisons and standalone HTML gallery |
| `data/runs/milestone3-verified/03_data_augmentation.*` | Verified seven-cell notebook execution/source evidence |
| `data/checks/milestone3/` | Independent replay, actual UI and baseline/CV/final handoff evidence, preservation baseline and preserved earlier checks |

Membership tables use `repeat`, `fold`, `image_id`, `group_id`, and `role`.
Content-derived bundle IDs identify original bytes, derived inventory/annotation
policy, resolved parameters, actual source/environment, and explicit membership.
Actual snapshots cover all three current source notebooks and every production module/helper,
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


## Learn the model, training and MLflow work blocks

Install the locked dependencies with `uv sync --locked` and use the registered
project kernel. The Python pin remains 3.14.10; MLflow 3.19.0 and Matplotlib 3.11.2
were added for actual local tracking and diagnostic curves. MLflow's resolution
selects python-dateutil 2.9.0.post0. Actual installed compatibility, native strict
MPS fixture evidence and source identities are under `data/checks/milestone4/`.
The provenance package list now includes torch and mlflow; older recorded source/
environment snapshots retain their original bytes rather than being rewritten.

Read 04–06 in order for the educational path. Notebook 04 directly constructs the
actual `DoubleConv`/`UNet`, creates a synthetic tensor on MPS, calls the model and
inspects shapes/parameters/state. Notebook 05 needs no prior notebook memory:
its source excerpts expose the real loss, optimizer update, validation and
checkpoint operations. Notebook 06 receives explicit run IDs and reads the two
existing fits. Markdown excerpts are verified against canonical Python source;
no executable model/trainer is duplicated in notebook cells.

Run the model fixture in a fresh kernel (no real-data fit):

```sh
uv run --locked python -c 'from scripts.unet import execute_model_notebook; print(execute_model_notebook())'
```

The producing training command is:

```sh
uv run --locked python -c 'from scripts.training import execute_training_notebook; print(execute_training_notebook())'
```

This executes notebook 05 once and consumes **two planned real-data fits** in the
one durable package ledger, `data/checks/milestone4/budget.json`. It is not a
read-only check. Existing planned attempts and existing notebook evidence are
preserved/rejected; do not reset the ledger or relabel paths to repeat them.
The local evidence already contains those fits. Use the readback command below
instead of rerunning training here. The teaching inspection call
`inspect_training_data()` also consumes preparation allowance: it first requires
60 seconds aggregate remaining, then durably records actual elapsed time even on
failure. Original verification refreshes the input-status report. Insufficient
allowance rejects before source access; a cap overrun is saved then raises.
 A fresh authorized reproduction needs the
same manually provisioned/prepared inputs and an unused package allowance.

The tiny fit uses one middle-count saved train/validation original per cell type,
6 original/variant train examples per epoch, 6 epochs/36 updates. Calibration uses
four train/two validation originals per type, 24 train examples per epoch,
2 epochs/48 updates. Selection is metadata-based, never quality-based. Every train
source gets one freshly generated run-owned variant; each original/variant is
used once per epoch at equal weight. The fixed variant is reused only within its
own run. Validation is original-only. The first declared update is separately
timed warm-up, counted within the fixed schedule. The third fit remains reserved
for diagnosed failure/necessary correction, not an automatic comparison.

Both fits use original-resolution grayscale images, four U-Net levels/base width
16, one foreground logit, union targets, batch size 1, float32 MPS, AdamW
lr=0.001/weight_decay=0.0001, and equal-weight valid-pixel BCE/soft Dice with
smoothing 1. Thresholded foreground Dice/IoU use probability >=0.5 and image means;
both-empty sets score 1. Original overlapping instance masks/CSV IDs remain intact.
No fixed-test performance, split regeneration, CV/final fit or instance metric
is accessed. The mild ordered recipe is horizontal/vertical flip, brightness
and contrast, probability 0.5 each, delta [-0.05,0.05], factor [0.9,1.1], seed
20261228. Seeds/settings are recorded without claiming final training repeatability.

Read completed results and the remaining budget without fitting:

```sh
uv run --locked python -c 'from scripts.training import training_results; print(training_results())'
uv run --locked python -c 'from scripts.testing import verify_training_data; print(verify_training_data(allow_missing=False))'
```

Each MLflow run ID owns `data/runs/milestone4/<run_id>/`: exact source bytes,
configuration/subsets, copied original manifest/reference/split metadata, actual
environment/hardware, fresh augmentation with draws/checksums, epoch orders,
metric histories, best/last checkpoints, selected full-resolution probabilities,
previews, curves and phase timing/memory observations. All outputs/stores/copies
stay under ignored `data/`. The ledger counts attempts, training/preparation time,
retained bytes and superseded checkpoint bytes; deletion cannot recover allowance.
Caps are 3 fits, 600 training seconds per fit/1800 total, 900 preparation seconds
per fit/2700 total and 10 GiB cumulative artifacts. Runs stop before a cap;
interruption is incomplete evidence. No final epoch budget is selected.

Replay a selected checkpoint in a **separate fresh project process**, replacing
RUN_ID with a completed ID from `training_results()`:

```sh
uv run --locked python -c 'import sys; from scripts.training import verify_checkpoint_replay; print(verify_checkpoint_replay(sys.argv[1]))' RUN_ID
```

The selected best checkpoint uses strict lower validation loss; earlier epochs win
exact ties. Replay strict-loads every state tensor and compares the recorded
original-image probabilities on MPS using predeclared float32 atol=1e-5/rtol=1e-5.
This verifies inference reconstruction, not independent retraining or exact resume.
The default replay output already exists locally; preserve it and use a fresh
`output_dir` only for a separately needed check.

Run the tracking learning notebook in another fresh kernel using explicit IDs:

```sh
uv run --locked python -c 'import sys; from scripts.experiment_tracking import execute_tracking_notebook; print(execute_tracking_notebook(sys.argv[1:]))' TINY_RUN_ID CALIBRATION_RUN_ID
```

Notebook 06 searches actual runs, reads histories and downloads/reconstructs a
logged checkpoint. It launches no fit. Existing readback/retrieval evidence is
preserved; use a new `output_dir` if another justified inspection is required.
The two purposes/subsets differ, so their scores are not a controlled quality
comparison. Params, tags, metrics and artifacts expose choices, identities,
observations and recoverable files; Git/uv/manifests retain their own roles.
Logging a dataset ID alone does not preserve its bytes.

MLflow writes directly to `data/mlflow/tracking.sqlite`, with artifact copies
explicitly under `data/mlflow/artifacts/`; no UI server is needed to log. To inspect
the existing runs on loopback only:

```sh
uv run --locked mlflow server --host 127.0.0.1 --port 5051 --backend-store-uri "sqlite:///$PWD/data/mlflow/tracking.sqlite" --default-artifact-root "file://$PWD/data/mlflow/artifacts" --no-serve-artifacts
```

Open `http://127.0.0.1:5051`, choose **milestone4-unet-learning**, compare the two
runs' params/tags, open loss histories and inspect source/subsets/checkpoints and
prediction artifacts. Stop the local server after inspection. The worker's initial CUA connection failure is preserved separately; the parent
subsequently inspected the actual experiment/run/artifact/comparison views through
CUA's in-app browser. `ui-check.json` records that successful recovery. Screenshots
were emitted/visually inspected in the parent tool transcript; no saved local
screenshot file is claimed. Fresh-kernel executed copies, probability replay,
readback and integrity/check reports are under `data/checks/milestone4/`. The source notebooks remain unexecuted.
Plan 004 records measured results and qualified later-epoch estimates separately
from the future instance-evaluation and long-training assignments.


The single milestone-4 completion review found two bounded API/guard defects,
corrected in its one first correction pass: aggregate preparation now consistently
includes teaching inspection, and the loss documents its required floating target
(the dataset already converts the union to float32). The loss/data/model method
is unchanged. Fresh Ruff/all **43** fixture tests and canonical-source checks
are under `data/checks/milestone4/correction-r1-r2/`. The original 39-test/fresh-
kernel/real-fit/checkpoint/UI evidence retains its reviewed source identity;
notebook 05's corrected Markdown has unchanged executable cells and was not
rerun. Plan 004 distinguishes the initial, reviewed and corrected checkpoints.
