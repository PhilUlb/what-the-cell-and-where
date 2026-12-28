# 001 — Environment and original data

Status: complete. All milestone-1 completion criteria are met for the supplied
unpacked Kaggle training data. The user assigned final input verification and
project-specific README documentation; execution stopped before milestone 2.

## Goal and boundary

Provide a locked, project-local uv environment that can execute real PyTorch
operations on the Mac's MPS backend, plus unchanged original Sartorius training
inputs with recorded identity and a verified setup notebook.

Include setup instructions, a small Python module containing the checks, and a
notebook that calls those checks and displays their results. Do not include RLE
mask decoding, overlays, exploratory analysis, splitting, preprocessing variants,
U-Net implementation, model training, throughput benchmarking, MLflow setup, or
the later experiment's reproduction command. These belong to milestones 2–7
under the current roadmap, which now includes a dedicated augmentation milestone.

Execution revision: the user selected the complete unpacked Kaggle directory
tree under `data/raw/sartorius/` as the canonical input layout. The README and
notebook document that layout, including the additional download collections.
The current data was checked in place without moving, regrouping, or rewriting
it. Existing ZIP compatibility is retained but was not used for this dataset;
no `data/inputs/sartorius/` directory was needed.

## Starting evidence and prerequisites

- The repository is on `codex/refactor/dev`. Preserve existing changes and leave
  `archive/` untouched. This package does not authorize commits or other Git
  mutations.
- At planning time, `pyproject.toml` has no runtime dependencies; the existing
  development dependency is Ruff. `.python-version` is `3.14`, and `uv.lock`
  exists. Neither `.venv/` nor `data/` exists. These observations do not establish
  runtime compatibility or input availability outside the repository.
- The target hardware is the user's base M5 Mac with 32 GB RAM. Cloud resources
  are excluded. MPS usability was untested at planning time and is now verified.
- At planning time the data had not been downloaded. The user has since supplied
  it manually. Every reader must use their own Kaggle account and the
  [official competition data page](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation/data).
  Do not implement an automated downloader or require API credentials.
- The input requirement is `train.csv` and its original `train/` images. Extra
  competition collections are not needed for this package.

Expected executing-agent work: roughly **45–90 minutes**, assuming compatible
stable wheels and correctly placed inputs. User download/waiting time and package
transfer time are additional elapsed time, not agent work. Unexpected blockers
must be reported rather than silently extending this scope.

## Intended files and data locations

- Update the existing `.python-version`, `pyproject.toml`, and `uv.lock` together
  when dependency/interpreter selection requires it.
- `lab_setup.py`: public functions for environment checks, input validation,
  manifest creation/verification, and fresh-kernel execution of the setup notebook.
  No package hierarchy, general runner framework, or configuration system is needed.
- `lab.ipynb`: substantive English setup narrative, parameters, imports, calls,
  and result displays. All processing and I/O definitions stay in `lab_setup.py`.
  This notebook can grow with the Lab; milestones do not require separate notebooks.
- `README.md`: actual setup commands, manual download instructions, directory
  layout, verification command, expected outputs, and missing-input guidance.
- `tests/test_lab_setup.py`: standard-library checks of the input contract and
  preservation behavior, using explicitly synthetic temporary fixtures.
- Update `LAB.md` and this plan with the actual checkpoint and evidence.

Required manual input layout, relative to the Lab root:

```text
data/
  raw/sartorius/
    train.csv
    train/
      <original-image-id>.png
    test/                      # additional downloaded collection, not used here
    sample_submission.csv      # not used here
    train_semi_supervised/     # not used here
    LIVECell_dataset_2021/     # not used here
  setup/
    environment.json
    input_status.json
    input_manifest.json
    environment.executed.ipynb
    lab.executed.ipynb
```

`data/setup/` contains generated evidence, not original inputs. Create directories
only during implementation when their contents have a purpose. Preserve any
existing files encountered then. The entire `/data/` root is already ignored;
verify the effective ignore behavior during execution.

## Ordered work

- [x] **1. Reconcile the starting state.** Check actual files and existing evidence
  before changing anything. Confirm uv availability, native platform/macOS, and
  project boundaries. Inspect `UV_PROJECT`, `UV_PROJECT_ENVIRONMENT`, `UV_PYTHON`,
  `VIRTUAL_ENV`, and relevant Jupyter overrides; scope conflicting overrides to
  this command/session rather than changing another environment or global setup.
- [x] **2. Complete the minimal uv environment.** Start with Python 3.14 and select
  an exact patch version compatible with stable native macOS/Apple Silicon wheels.
  Add `torch` and `Pillow` for the actual tensor and PNG checks. Add `nbclient`,
  `nbformat`, `ipykernel`, and `jupyter-client` as development tools because a real
  notebook will be created and executed here. Retain Ruff. Use the standard library
  for CSV, JSON, checksums, and platform information. Add further dependencies only
  for an actual need in this package. If 3.14 is incompatible, use a supported
  stable interpreter within the Lab's allowed range and record the reason; keep
  pin, metadata, lockfile, and evidence consistent. Verify `uv sync --locked`.
  Execution selected Python 3.14.10. NumPy was additionally needed for the actual
  NumPy/PyTorch transfer check and to resolve the observed missing-NumPy import
  warning; this is used now, not a speculative dependency.
- [x] **3. Document and await manual data placement.** Tell readers to download
  the original training CSV and images through their own account from the official
  link and extract/place them in the layout above. Preserve original bytes and
  filenames. The user performs this step; the implementation checks the result.
  Missing data may leave an environment-ready checkpoint, not a completed milestone.
  The manual download is supplied in the canonical unpacked layout. The README
  now identifies the expected files and the purpose of the additional folders.
- [x] **4. Implement meaningful setup checks in Python.** Record actual Python,
  package, macOS, hardware, and backend details. Check both MPS build support and
  availability, then run a tiny float32 forward/backward tensor calculation on
  the MPS device, synchronize, and assert finite/correct results. Record the actual
  device; a successful import or availability flag alone is insufficient. This
  is an environment check, not model training or a speed benchmark.
- [x] **5. Validate and identify the original inputs.** Check that the CSV is
  readable/nonempty and contains the required image/annotation metadata. Compare
  its distinct image IDs with the required PNG files; repeated image IDs across
  annotation rows are expected and must not be rejected as duplicate images.
  Check all required PNGs for readability and dimensions matching their metadata.
  Report missing, corrupt, inconsistent, and unexpected files without deleting or
  replacing them. Do not decode RLE or change annotations. Create a sorted manifest
  of relative paths, byte sizes, and SHA-256 checksums, with source/provenance and
  counts. Record a stable input identity based on the file entries, independent of
  report timestamps. Verify an existing manifest before replacing any established
  baseline; unexpected changes must not silently become the new reference.
  Real-input verification passed, and the established manifest was verified
  unchanged in a separate fresh process.
- [x] **6. Provide the notebook and verify the documented workflow.** Put all
  checks behind ordinary functions in `lab_setup.py`; the notebook calls them.
  Register a kernel under `.venv`, and verify its interpreter/prefix belongs to
  this Lab. Run the notebook in cell order in a fresh kernel with the Lab root
  as working directory, unexpected errors propagated, and executed evidence saved
  under `data/setup/`. Validate the recorded manifest again in a separate fresh
  process. Check changed Python with Ruff, then record commands, versions, input
  identity, outcomes, and remaining limitations in the owning records.

The intended setup-verification command is:

```sh
uv run --locked python -c 'from lab_setup import execute_setup_notebook; execute_setup_notebook()'
```

The function is implemented. It starts a fresh project kernel, preserves the
source notebook, saves executed evidence even on failure when possible, and
returns a nonzero exit status for missing/invalid inputs or unexpected execution
errors. The README contains the verified command and its manual prerequisites,
identified as setup verification, not reproduction of a trained experiment.

The default command now passes with the real inputs in a fresh project kernel.
Before data was supplied, its expected exit status 1 and saved missing-input
error evidence were checked. The explicit partial command also passed at that
earlier pending-input checkpoint:

```sh
uv run --locked python -c 'from lab_setup import execute_setup_notebook; execute_setup_notebook(allow_missing_inputs=True)'
```

With absent inputs, this records a passed environment check and pending inputs,
saving `data/setup/environment.executed.ipynb` without creating a manifest. The
current complete real-data execution is `data/setup/lab.executed.ipynb`.

## Completion criteria

All criteria are required for milestone 1 to be complete:

| ID | Required evidence |
| --- | --- |
| C1 | `.venv` is local to this Lab; the exact Python pin, dependency metadata, and lockfile agree. `uv sync --locked` succeeds without changing the lockfile. Actual interpreter and versions are recorded. |
| C2 | A real float32 MPS calculation and backward pass succeed with checked results. The notebook kernel uses this Lab's environment. Backend evidence is saved in `data/setup/environment.json`. |
| C3 | The manual download instructions identify the official source, own-account requirement, exact required files, and destination. The required original CSV and all referenced PNGs, directly supplied or materialized from the ZIP, are present and pass basic structural/readability checks. No replacement masks or processed capstone data are substituted. |
| C4 | `data/setup/input_manifest.json` identifies all required input bytes, source/provenance, and counts. A fresh verification matches the established file entries. The stable input identity and regeneration/verification command are recorded in `LAB.md`. Locally generated hashes identify the received data; they do not prove an independently verified Kaggle checksum when none is available. |
| C5 | The documented noninteractive command succeeds in a fresh project kernel and saves `data/setup/lab.executed.ipynb`; the source notebook remains separate. Processing/I/O definitions are in Python, and unexpected failures propagate. |
| C6 | Effective Git checks confirm the whole data root is ignored, including raw inputs and setup outputs. Existing tracked files, unrelated changes, and `archive/` are preserved. No data is committed. |
| C7 | Ruff checks pass for changed Python. The English README, brief, and plan record commands, input identity, actual results, and remaining limitations without presenting setup success as evidence of segmentation quality or training repeatability. |

Focused assertions and actual setup/input checks are sufficient; no additional
test framework or coverage target is required.

## Stop conditions and handoff

- If manual inputs are missing, complete independent environment/documentation
  work where useful, record the exact missing paths, and leave the package pending
  input. Do not mark the milestone complete or substitute other data.
- If stable wheel resolution or MPS execution fails, diagnose the concrete error
  in one focused compatibility pass, capped at about 30 minutes of agent work
  within the package estimate. Stop and report an unresolved blocker; a CPU-only
  import does not satisfy C2. Source builds, nightly packages, OS changes, cloud
  execution, and changes to other Lab environments are outside this package.
- If data is incomplete, corrupt, changed relative to the established manifest,
  or requires altering annotations, report the exact issue. Do not overwrite,
  relabel, delete, or repair original data as a side effect of setup.
- Stop after verified setup/input readiness or a supported pending/blocked
  checkpoint. Do not proceed to milestone 2, MLflow, or training automatically.

## Outcomes and evidence

Planning evidence: repository metadata/lockfile/ignore rules and current records
were inspected. `.venv/`, `data/`, and `plans/` were absent before this plan was
created. The user confirmed manual download using their own account.

Execution checkpoint (2026-12-27):

- **C1 passed:** Python 3.14.10, uv 0.13.6, project `.venv`, and locked dependency
  synchronization. No conflicting project/virtual-environment/Jupyter overrides
  were present. The pin, metadata, and lockfile agree. `uv sync --locked` passed;
  current source/lockfile hashes match `data/setup/environment.json`.
- **C2 passed:** actual Apple M5, 34,359,738,368 bytes RAM, arm64, macOS 27.0.1;
  PyTorch 2.16.0, NumPy 2.5.5, Pillow 13.0.0. The fresh notebook kernel uses
  `.venv/bin/python`. Float32 execution on `mps:0` returned 14 and gradient
  `[2, 4, 6]`, with the CPU/NumPy transfer also checked. Evidence:
  `data/setup/environment.json` and `lab.executed.ipynb`.
- **C3 passed:** the README identifies the project purpose, setup, official
  own-account download, canonical unpacked layout, and required/unused inputs.
  The real CSV contains 73,585 annotation rows referencing 606 images. Every
  referenced PNG is readable and agrees with CSV dimensions; no unreferenced
  training PNGs were found. `test/`, `sample_submission.csv`,
  `train_semi_supervised/`, and `LIVECell_dataset_2021/` remain unchanged and unused.
- **C4 passed:** `data/setup/input_manifest.json` records 607 required files
  totaling 159,548,072 bytes, source/provenance, and per-file SHA-256 fingerprints.
  Stable input identity:
  `c51ee5e12fd963f7b53f4369707a2b90ff05315256379fe818896371c3600e38`.
  `uv run --locked python -c 'from lab_setup import verify_original_inputs; print(verify_original_inputs())'`
  verified that manifest in a separate fresh process. Its bytes were unchanged
  across verification. This is content identity, not independent certification
  against a published Kaggle checksum.
- **C5 passed:** the strict documented command completed in a fresh project
  kernel with exit status 0. `data/setup/lab.executed.ipynb` contains all four
  code cells executed in order, without errors; MPS checks also passed. The
  source notebook is valid, remains unexecuted, and matches its recorded source
  fingerprint. Environment/source/lockfile fingerprints were checked for
  consistency. Earlier missing-input behavior remains valid historical evidence,
  not the current dataset status.
  The README explicitly documents that verification runs as ordinary Python
  without an LLM or agent, including a direct data-only command, JSON output,
  exit-status semantics, and stable content identity separate from timestamps.
- **C6 passed:** effective Git checks confirm `/data/` ignores raw, prepared, and
  setup artifacts. No data files are tracked; `archive/` is unchanged.
- **C7 passed:** Ruff lint/format checks pass for `lab_setup.py`, `tests`, and
  `lab.ipynb`. Unchanged implementation/test code reuses the successful prior
  `uv run --locked python -m unittest discover -s tests -v` evidence for all
  seven synthetic contract tests: missing-input handling, repeated annotation
  IDs/stable identity, changed-original detection, selective ZIP extraction,
  separate CSV/image ZIP support, preservation of conflicting prepared files,
  and invalid-dimension failure even in partial mode. The README and owning
  records distinguish these checks from actual data/model evidence.

Observed execution limitation: a sandboxed PyTorch import aborted with
`bad err=11 in Xbyak::Error`. The same pinned interpreter/packages successfully
imported and executed MPS outside that sandbox, including fresh notebook
runs. No CPU fallback, source build, or nightly package was used. Run native
PyTorch/kernel verification outside the restrictive agent sandbox when needed.

Milestone 1 is complete. Input files were checked in their original unpacked
location; no data was restructured or copied into a prepared-input directory.
All data and execution artifacts remain ignored by Git. No RLE decoding,
splitting, ground-truth plotting, model training, or milestone-2 work was run.
The next possible assignment is milestone 2; it has not been started.

## Reference documentation

- [PyTorch local installation](https://docs.pytorch.org/get-started/): consult
  stable wheel/interpreter guidance and verify the actual selected combination.
- [PyTorch MPS backend](https://docs.pytorch.org/docs/2.16/notes/mps.html): device
  availability and execution checks for the installed PyTorch 2.16 release.
- [nbclient execution API](https://nbclient.readthedocs.io/en/latest/reference/nbclient.html):
  fresh kernel selection, execution working directory, and propagated errors.
