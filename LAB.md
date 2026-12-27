# Lab brief

## Question and scope

Modernize the early-2022 "What the cell... and Where" capstone into a clear,
presentable, reproducible cell-segmentation Lab that demonstrates stronger coding
practice without unnecessary architecture. Preserve the original implementation
in `archive/` as a reference.

The intended investigation is how a simple PyTorch U-Net trained from scratch,
combined with a deliberately simple instance-separation step, performs on the
Sartorius cell instance-segmentation task using the original Kaggle annotations.
The MVP must output individual cell instances, including an explicit assessment
of whether adjacent cells can be separated adequately.

### Confirmed choices and boundaries

- Jupyter notebooks remain the user-facing interface. Functions, classes,
  dataclasses, data processing, training, evaluation, plotting, and I/O belong in
  Python modules; notebooks supply parameters, call public functions, and display
  results.
- Use uv for dependency and environment management, and PyTorch instead of
  TensorFlow.
- Run the MVP locally on the user's Mac with a base M5 chip and 32 GB RAM.
  Cloud resources are excluded. Milestone-1 checks confirmed Apple M5 hardware,
  32 GiB RAM, and actual float32 MPS forward/backward execution. Model memory use
  and training throughput have not been measured.
- The first model is a simple U-Net implemented and trained from scratch.
  Additional architectures are a later extension, not an MVP implementation
  requirement.
- Instance segmentation is required in the MVP. Use the original Kaggle instance
  annotations as the reference; do not replace them with the capstone's alternative
  astrocyte masks. Keep instance separation as simple as practical. The specific
  method remains to be selected and assessed against the data.
- MVP completion requires a reproducibly evaluated baseline, even if model quality
  is limited. Exceeding a simple comparison method or reaching an absolute score
  is not a mandatory quality gate. Required instance outputs and credible
  evaluation/reproduction evidence remain necessary. The numerical training
  repeatability target may remain unmet after bounded diagnosis and fixing; report
  that limitation explicitly rather than claiming the target was achieved.
- Feature-engineering/preprocessing variants and training runs, including future
  architecture variants, must be versioned, traceable, and reproducible. The
  user selected MLflow to try for experiment tracking, conditional on local
  operation and low overhead. Preserve original inputs unchanged and regenerate
  processed variants reproducibly when needed; retaining every materialized
  variant is not required. Keep model artifacts and evaluation evidence.
- The accepted training wall-time budget is approximately 5–10 minutes for short
  technical checks, at most 1–2 hours per development run, and at most 8 hours each
  for the final baseline training run and a separate reproduction run. Overnight
  execution is acceptable. These are resource limits, not performance estimates
  or authorization to begin execution.
- SIFT, Gaussian-filtering pipelines, and the previous broad EDA are largely
  excluded from the initial scope. This does not exclude focused data validation
  or prediction diagnostics needed to assess the experiment.
- Keep the implementation proportionate to a portfolio-quality Lab; avoid
  speculative frameworks and infrastructure.
- Use the ignored `data/` root for new inputs, run artifacts, and outputs, following
  `AGENTS.md`. Preserve existing archived files.
- The present assignment is execution of milestone 1 under plan 001. Environment
  setup, input preparation, setup checks, and creating the raw-data destination
  are authorized, including preparing a pending-input checkpoint before the user
  downloads the data. Later milestones and model training are not assigned.

### Decisions, assumptions, and open points

- Bootstrap provenance is recorded in `.lab-harness.json`, using source commit
  `7ab9b3e81e7e0831807b4ee808fa2f940eb78e04` from `lab_harness`.
- The user reports that the original capstone ran on a base M1 with 16 GB RAM,
  although training was painfully slow. This is historical context, not a
  performance estimate for the new PyTorch implementation.
- **Resolved:** practical numerical repeatability on the same Mac and recorded
  environment, with an absolute score-difference target of at most 0.01 overall
  and per cell type. Only bounded diagnosis and fixing are warranted if the
  target is missed; an unresolved shortfall may be accepted as a limitation.
- **Deferred to milestone 3:** measure throughput and memory with a short real-data
  calibration before selecting an epoch budget. No training-speed calibration or
  model training is authorized by the current milestone-1 assignment.
- **Confirmed data provisioning:** readers download the original files manually
  from the official Kaggle competition page using their own accounts. The user
  supplied the complete unpacked directory tree under `data/raw/sartorius/` and
  selected that as the canonical layout. `train.csv` and `train/` are required;
  `test/`, `sample_submission.csv`, `train_semi_supervised/`, and
  `LIVECell_dataset_2021/` may remain alongside them, unused by milestone 1.
  Originals were verified in place. ZIP compatibility remains available but was
  not needed; no prepared-input copy was created. No automatic downloader or
  API credentials are required.
- **Still unset:** aggregate training resource budget; concrete split/grouping
  strategy and reference method; exact
  instance-separation method; a concrete allowance for any repeatability fixing.
  Resolve these in the relevant future bounded assignment rather than expanding
  the present milestone-1 assignment.

## Agreed milestones

The user accepted all six milestones below. The roadmap does not authorize
execution. Milestone 1 is detailed in
[plan 001](plans/001-environment-and-data.md); later milestones remain coarse
until selected for package planning or execution.

1. **Environment and original data available.** Complete the existing uv setup
   with the dependencies actually needed, verify Python/PyTorch/backend
   compatibility with a small operation, and provision unchanged Kaggle images
   and annotations under the ignored data root. Completion evidence: documented
   setup/input preparation, source identity, a checksummed input manifest, and
   successful environment/backend checks. **Complete:** environment/MPS checks,
   real Kaggle input verification, and the fresh-kernel setup notebook passed.
2. **Inventory, split, and ground-truth visualization.** Validate image/annotation
   correspondence and instance decoding, inspect cell-type and acquisition-group
   coverage, and persist a justified split before deriving crops. Provide Python
   visualization functions called from a notebook: original image plus adjustable
   transparent ground-truth overlays, with individual instances distinguishable.
   Completion evidence: input findings, saved split assignments, leakage checks,
   and representative correctly aligned overlays. This is focused validation,
   not a restart of the capstone's broad EDA.
3. **Minimal PyTorch U-Net training infrastructure.** Implement the from-scratch
   model, data loading, seeded training/validation, checkpoint save/load, and
   local MLflow logging. Completion evidence: a short real-data training run,
   valid model outputs, a reloadable checkpoint, and traceable run configuration
   and training metrics. Calibrate throughput/memory here; do not begin final
   overnight training.
4. **Instance separation and evaluation ready.** Add a simple separation method,
   checked competition-metric calculation, one inexpensive comparison method,
   and overlays of ground truth versus predicted instances. Completion evidence:
   one short end-to-end real-data run from inputs to saved instance masks, scores,
   and MLflow artifacts; focused metric/annotation checks and validation-only
   parameter selection. Complete this before spending the long-training budget.
5. **Baseline trained and evaluated.** Select and freeze a budget-compatible
   recipe using validation data, run the final baseline training within its
   8-hour ceiling, and evaluate on the held-out local test set. Completion
   evidence: overall/per-cell-type results, comparison-method results, runtime,
   checkpoints, and representative/failure-case predictions. The experiment count
   and aggregate compute allowance must be bounded before this work; no minimum
   model-quality score is required.
6. **Reproduction and readable handoff.** Repeat the frozen training recipe in a
   fresh process within the separate 8-hour ceiling, replay evaluation, and report
   the agreed repeatability differences. Bound any diagnosis/fixing allowance
   before attempting repairs; accept an unresolved numerical miss only as a
   documented limitation. Completion evidence: the reproduction comparison,
   readable English notebook narrative/results, current Lab findings, and a
   verified README reproduction command. Improve the notebook and README as work
   progresses; this milestone closes the evidence trail rather than postponing
   all documentation. No standalone report or additional architecture is implied.

## Experiment tracking and versioning direction

MLflow is the selected tracking direction within the local, low-overhead boundary.
A proportionate implementation would write run metadata directly to a local
SQLite file, keep artifacts under `data/`, and start the local comparison UI only
when needed. This is supported by the
[official local-database tutorial](https://mlflow.org/docs/latest/ml/tracking/tutorials/local-database/);
no database service is required for SQLite. No MLflow installation or operational
overhead measurement has been performed.

The agreed versioning direction is:

- Git identifies Python code, source notebooks, and experiment definitions;
  `uv.lock` and the Python pin identify the intended environment. A run must
  identify the actual executed source, including any relevant uncommitted changes,
  rather than recording only an insufficient base commit.
- MLflow records resolved preprocessing/model/training/instance-separation
  parameters, seeds, actual environment/backend, metrics over time, runtime,
  checkpoints, and evaluation artifacts.
- Preserve original images and Kaggle annotations unchanged. Record source and
  content checksums in an input manifest; save the actual split assignments with
  the run. Link each preprocessing variant to its original inputs, code, and
  resolved configuration.
- Initially regenerate derived datasets when needed, retaining model artifacts
  and run provenance rather than requiring a full stored copy of every processed
  dataset. This reduces retained data at the cost of regeneration time and depends
  on recoverable original inputs. Selectively retaining expensive-to-regenerate
  outputs may be useful later; no additional data-versioning tool is selected.

MLflow's [dataset API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.data.html)
records dataset identity/source metadata. Recording those references does not by
itself preserve this Lab's image and annotation files. Data retention or a verified
reacquisition path must support reconstruction. Storage paths, the MLflow version,
and the exact logging calls are implementation details to verify later.

## Evaluation criteria

Confirmed qualities are a readable notebook interface, implementation in Python
modules, a locked uv environment, a from-scratch PyTorch U-Net, and versioned,
reproducible experiments. The MVP must produce individual cell masks using the
original annotations as reference. Pixel-level foreground overlap alone is not
sufficient to assess this requirement.

Proposed acceptance evidence and evaluation protocol, pending agreement:

- A documented experiment can run from a fresh process/kernel without manually
  chaining notebook state, train the specified model, and produce valid individual
  cell masks. A semantic foreground mask alone remains insufficient.
- Each run identifies code, environment, input/annotation version, data split,
  preprocessing, model parameters, random seeds, metrics, and model artifacts.
- Use a frozen local train/validation/test assignment from the annotated training
  data. Split before cropping or augmentation; all derivatives of an image remain
  in its partition. Check acquisition/sample metadata for related observations
  and group them when necessary to avoid leakage. The grouping and proportions
  require inspecting actual inputs; no independence claim is established yet.
- Select model checkpoints and instance-separation settings using validation data.
  Reserve the local test partition for the final frozen configuration and its
  reproduction. A Kaggle submission is not required by the proposed protocol.
- Primary metric: follow the competition's instance-matching definition, with
  `TP / (TP + FP + FN)` at IoU thresholds 0.50 through 0.95 in steps of 0.05,
  averaged across thresholds and then across images. A match requires IoU strictly
  above its threshold. Verify matching, merged/split predictions, and empty-mask
  edge cases against the specified metric during implementation; do not assume a
  generic AP implementation has identical semantics.
- Evaluate reconstructed full images at their original geometry against original
  annotations. Report the primary metric overall and by cell type, with image
  counts and supplementary missed/extra-cell counts at a stated matching
  threshold. Use representative and poor-case overlays to expose merged and
  split cells rather than selecting only attractive examples.
- Include one inexpensive, training-free reference method on the same partitions,
  for example thresholding plus connected components, with any tuning restricted
  to validation data. The exact reference method is not selected.
- Respect the agreed wall-time limits and document actual runtime, backend, and
  relevant memory observations. Apply the reproducibility contract below.

**Confirmed success criterion:** a technically complete, reproducibly evaluated
baseline is sufficient for the MVP even if segmentation quality is limited.
Report the measured quality and limitations honestly. The comparison method
provides context; outperforming it is not an acceptance requirement. This choice
does not waive instance outputs, evaluation, or reproduction evidence.
An unresolved numerical repeatability shortfall can be accepted under the bounded
handling policy below, with that part of the evidence explicitly marked unmet.

Training wall-time limits are confirmed above. No numerical score target or
verified model result exists yet; the aggregate compute budget remains open.

## Reproducibility contract

The user accepted practical numerical repeatability with bounded handling of a
missed target. This contract defines the intended evidence; it has not yet been
verified by execution.

- **Exact experiment identity:** preserve unchanged original input bytes and
  verify their checksums. Reuse saved split assignments, the actual source
  version, Python pin/lockfile, resolved configuration, seeds, and model and
  instance-separation definitions. Record actual package versions, macOS version,
  hardware, execution backend, numerical precision, and determinism settings.
- **Independent execution:** document one noninteractive command that runs the
  notebook in order in a fresh kernel from this Lab's uv environment. It must
  reconstruct required processed inputs from the preserved originals and avoid
  hidden state or undocumented manual steps. Save executed evidence separately
  under `data/`, preserving the source notebook.
- **Controlled randomness:** seed model initialization, data ordering, stochastic
  augmentation, and all RNGs/workers actually used. Test supported deterministic
  execution settings and document any remaining nondeterminism. A seed alone is
  not sufficient evidence of reproducibility.
- **Evaluation replay:** recomputing metrics from the same saved predicted
  instance masks and reference annotations must reproduce the scores; this also
  provides evidence separate from retraining. A saved-checkpoint evaluation does
  not substitute for an independent training repetition.
- **Training repetition:** train the final frozen recipe twice from scratch in
  fresh processes on the same Mac, with the same recorded environment/backend,
  inputs, seeds, training schedule, and checkpoint-selection rule. The accepted
  budget already allows a baseline run and a reproduction run of up to 8 hours
  each. Freeze epoch/step limits before these runs so wall-time stopping does not
  silently produce different experiments. A resource-limit interruption is
  incomplete evidence and must be reported.
- **Numerical target:** the absolute difference in the primary
  instance score between the two runs is at most 0.01 on its 0–1 scale, both
  overall and for each evaluated cell type. Report all differences and inspect
  prediction discrepancies. This is an agreed target, not observed M5 performance
  or a model-quality threshold. Do not widen it after seeing the results to obtain
  a pass. Exact equality of retrained weights and masks is not required.
- **Bounded handling of a miss:** perform only focused diagnosis and limited
  fixing within an explicitly bounded allowance in the relevant work assignment.
  Existing resource ceilings continue to apply; repeated overnight runs or
  open-ended determinism work are not implicitly authorized. If the discrepancy
  remains, the MVP may conclude with an accepted, clearly stated limitation.
  Report the observed overall/per-type differences, the scope of any attempted
  correction, and whether a full verification rerun was completed. Distinguish a
  confirmed miss from an unverified correction. Accepting the limitation does not
  turn the failed numerical target into a pass or waive exact input provenance
  and reproducible evaluation.
- **Claim boundary:** this verifies one same-seed repetition in a specific local
  environment. It does not establish robustness across seeds or numerical
  equivalence on other devices, backends, OS versions, or package releases.

The [PyTorch reproducibility notes](https://docs.pytorch.org/docs/2.16/notes/randomness.html)
describe platform/release limits and randomness controls. The
[deterministic-algorithm API](https://docs.pytorch.org/docs/2.16/generated/torch.use_deterministic_algorithms.html)
documents that deterministic settings alone do not ensure application-level
reproducibility. These are scoping references, not a selected PyTorch version.

## Existing evidence and limitations

- [`archive/README.md`](archive/README.md) identifies the source as the
  [Sartorius Cell Instance Segmentation competition](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation)
  and documents the capstone's deliberate change from instance segmentation to
  semantic cell/background segmentation.
- `archive/notebooks/run_once_preprocessing/03_preprocess_img_msk.ipynb` combines
  original instance annotations into foreground masks and contains alternative
  astrocyte-mask handling. The archived training/evaluation notebooks use
  TensorFlow and foreground IoU; they are reference material, not validation of
  the new objective.
- The [official competition evaluation](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation/overview/evaluation)
  describes mean average precision across IoU thresholds for cell instances.
  Foreground IoU alone therefore does not establish success on the original task.
- The [official data description](https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation/data)
  lists cell-type, sample, and acquisition-time metadata. These motivate checking
  for related images before selecting a local holdout split; their presence does
  not establish which grouping works for the actual available inputs.
- Milestone-1 environment and real-input verification are recorded in
  `data/setup/environment.json`, `input_manifest.json`, and `lab.executed.ipynb`.
  The supplied training inputs comprise 606 readable PNGs and 73,585 annotation
  rows, with all referenced dimensions matching and no unreferenced training PNGs.
  The 607 required files total 159,548,072 bytes. Stable input identity:
  `c51ee5e12fd963f7b53f4369707a2b90ff05315256379fe818896371c3600e38`.
  A separate fresh verification preserved the established manifest unchanged.
  Locally generated checksums identify these received bytes; no independent
  published-source checksum was verified. Synthetic input-contract checks remain
  separate supporting evidence. No detailed dataset inventory, RLE decoding,
  segmentation experiment, model-quality assessment, or training repetition has
  been performed.

## Current checkpoint and next focus

Guided initialization is complete enough to select a bounded next assignment.
The Lab purpose, MVP instance outputs, module/notebook boundary, uv/PyTorch/local
MLflow direction, unchanged original annotations, local hardware, wall-time
limits, and practical reproducibility contract are recorded. Limited model quality
and an unresolved numerical repeatability miss after bounded fixing are acceptable
outcomes when reported faithfully. The detailed evaluation design above remains
a proposal to refine against the actual data.

All six milestones are accepted. **Milestone 1 is complete.** The README now
describes the cell-instance-segmentation project, initialization, and the exact
canonical unpacked input layout. It explicitly documents complete and data-only
verification commands that run without an LLM or agent. The strict setup command passed with real data
in a fresh local kernel; the established input manifest also passed verification
in a separate fresh process without modification. Originals and additional Kaggle
collections stayed in place. Ruff checks pass; unchanged implementation code
reuses the seven successful synthetic contract checks. See
[plan 001](plans/001-environment-and-data.md) for all completion criteria, commands,
evidence paths, and the native-PyTorch sandbox limitation.

No later milestone has started. The next possible focus is milestone 2:
annotation decoding, focused inventory, justified splitting, and ground-truth
overlays, when selected by the user.

## Work-package links

- [001 — Environment and original data](plans/001-environment-and-data.md):
  complete; environment and supplied original training inputs verified.

## Current setup

- Installed skills: `lab-initialize`, `lab-plan`, `lab-work`, `lab-review`, and
  `lab-lessons-learned`, under `.agents/skills/`.
- Python 3.14.10, PyTorch 2.16.0, NumPy 2.5.5, and Pillow 13.0.0, with notebook
  execution tools locked by uv. Kernel `what-the-cell-uv` is registered under
  `.venv`. See [README.md](README.md) for setup, manual input placement, and the
  verified complete setup command; actual package/hardware/source identities are saved
  in `data/setup/environment.json`.
