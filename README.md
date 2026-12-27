# What the cell… and where

Identify and delineate individual cells in phase-contrast microscopy images from
the [Sartorius Cell Instance Segmentation competition](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation).
The reference labels are the original Kaggle cell-instance annotations. The first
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
- uv manages the project-local environment and locked dependencies.
- Original input files remain unchanged. Input fingerprints, recorded splits,
  configuration, and seeds will identify the data and processing used by each run.
- Later milestones add local MLflow tracking, the U-Net training pipeline, simple
  instance separation, held-out evaluation, and a repeated training run.

Milestone 1 is complete for the supplied data: the local MPS environment and all
606 training PNGs passed setup verification, with 73,585 annotation rows in
`train.csv`. The stable input identity and completion evidence are recorded in
the Lab brief and plan. Mask decoding, model training, and segmentation-quality
evaluation follow in later milestones.
See [LAB.md](LAB.md) for decisions and the six milestones, and
[plan 001](plans/001-environment-and-data.md) for setup completion evidence.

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
They are not required or consumed by the first milestone. Operating-system files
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

This executes `lab.ipynb` in cell order in a fresh project kernel. The source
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
uv run --locked ruff check lab_setup.py tests lab.ipynb
uv run --locked ruff format --check lab_setup.py tests lab.ipynb
uv run --locked python -m unittest discover -s tests -v
```

The standard-library tests use explicitly synthetic temporary fixtures under
`data/setup/validation/`. They check the input contract and preservation behavior;
they are not an execution of the Kaggle experiment or evidence of real-data validity.

## Experiment reproduction

No training experiment exists yet. The commands above verify setup only. Later
milestones will add the from-scratch U-Net, local MLflow tracking, instance
separation, held-out evaluation, and an independently repeated training run.
