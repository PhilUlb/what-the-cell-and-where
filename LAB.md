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
- The present assignment revises milestone 2: remove exact mask duplicates only
  from derived data, preserve original inputs and fixed test membership, update
  implementation/tests/docs, and explain discovery/evidence/treatment of both
  duplicate masks and related shifted views in the preparation notebook. Continue
  the authorized scoped review/improvement and commit/push workflow on
  `codex/refactor/dev`; no new PR/merge or model training is assigned.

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
  model training is authorized by the current milestone-2 assignment.
- **Confirmed data provisioning:** readers download the original files manually
  from the official Kaggle competition page using their own accounts. The user
  supplied the complete unpacked directory tree under `data/raw/sartorius/` and
  selected that as the canonical layout. `train.csv` and `train/` are required;
  `test/`, `sample_submission.csv`, `train_semi_supervised/`, and
  `LIVECell_dataset_2021/` may remain alongside them, unused by milestone 1.
  Originals were verified in place. ZIP compatibility remains available but was
  not needed; no prepared-input copy was created. No automatic downloader or
  API credentials are required.
- **Confirmed for milestone 2:** target held-out samples or image fields within
  the available acquisition conditions, rather than a new-vessel/acquisition-series
  generalization claim. Group related observations using a justified rule.
  The ground-truth viewer must provide interactive image selection and an opacity
  slider in the notebook.
- **Confirmed derived-annotation revision:** remove only pixel-identical masks
  within the same image, retaining the first original CSV row and mapping removed
  rows directly to that retained row. Original files and manifest stay unchanged.
  Partial overlaps and equal masks in different images remain separate. Apply
  the same policy to derived train/validation/test references and viewer counts.
  Explain both this exact duplication and related/shifted original views in the
  notebook, distinguishing direct observations from acquisition-time inference.
- **Confirmed evaluation protocol:** reserve a fixed test set using the exact
  full `sample_id` as the grouping key. Its complement is the development pool.
  Prepare one grouped train/validation holdout for a simple development baseline
  and additionally three-fold grouped CV on that same pool. Test membership stays
  identical throughout; each development group is validation once in CV. The
  internal held-out baseline subset is validation, including when the splitting
  operation is described as a "train-test split".
- **Confirmed final-model procedure:** use development results to select and
  freeze a recipe, then train a new final model from scratch on the entire
  development pool. Do not select the best individual fold checkpoint. Freeze
  the epoch/step budget before final training; there is no separate validation
  subset or test-based early stopping in the full-development fit. Evaluate the
  frozen final model on the fixed test set and independently repeat the final
  training under the existing reproducibility contract.
- **Resolved implementation defaults:** holdouts target 70/15/15 by sample-group
  counts, with cell-type stratification over groups. Seeds are 20261227 for the
  test reservation, 20261228 for the baseline, and 20261229 for three-fold
  `StratifiedGroupKFold` over development images with intact groups. These were
  executing-agent choices within the assigned package, not additional user
  decisions. Actual baseline image counts are 411/98/97. A protected
  `data/splits/frozen_test.json` preserves the established test membership and
  rejects incompatible test-input/group/fraction/seed changes. Baseline, CV,
  and full-development final assignments are saved and reloadable. No model
  training is assigned or performed.
- **Still deferred:** aggregate training resource budget and reference method;
  exact instance-separation method; a concrete allowance for repeatability fixing.
  Resolve these in their relevant future bounded assignments.

## Agreed milestones

The user accepted all six milestones below. The roadmap does not authorize
execution. Milestone 1 is detailed in
[plan 001](plans/001-environment-and-data.md), and milestone 2 is complete under
[plan 002](plans/002-inventory-splits-and-ground-truth.md), including the requested
review and one improvement round. Milestones 3–6 remain coarse until selected for
planning or execution.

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
   transparent ground-truth overlays, with individual instances distinguishable,
   interactive image selection, and an opacity slider.
   Completion evidence: input findings, saved split assignments, leakage checks,
   and representative correctly aligned overlays. This is focused validation,
   not a restart of the capstone's broad EDA. Save the grouped development
   holdout, three CV folds, and full-development final-training assignment with
   one shared fixed test membership. This milestone does not train models.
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
5. **Baseline trained and evaluated.** Run the simple development holdout
   baseline and three-fold grouped CV within a separately bounded development
   budget. Use development results to freeze a budget-compatible recipe and
   epoch/step schedule. Train a new final baseline from scratch on the entire
   development pool within its 8-hour ceiling, then evaluate on the fixed local
   test set. Completion evidence: development comparison, final overall/per-type
   scores, comparison-method results, runtime, checkpoints, and representative/
   failure-case predictions. One baseline fit plus the three CV fits for one
   recipe means four initial development fits; additional recipe comparisons,
   final training, and reproduction need their own allowance. Bound experiment
   count and aggregate compute before this work; no minimum model-quality score
   is required.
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
- **Confirmed split design:** reserve one fixed test partition from the annotated
  training images and use its complement as the development pool. Within that
  pool, save one baseline train/validation holdout and three-fold CV. All images
  sharing the exact full `sample_id` stay together in the initial reservation
  and every baseline/CV context. Split before cropping or augmentation; all
  derivatives inherit their original image's role. The resolved implementation
  defaults are recorded above. This grouping reduces a known dependence risk; it does not prove
  complete independence between distinct sample identifiers.
- **Confirmed selection and final fit:** use holdout/CV validation results to
  select the recipe, development checkpoints, training duration, and instance
  separation. Then train a new final model from scratch on the entire development
  pool using a frozen epoch/step schedule and checkpoint rule. Do not choose the
  best-scoring fold checkpoint or use test data for early stopping. Reserve the
  fixed test partition for the final frozen configuration and its reproduction.
  A Kaggle submission is not required by this local protocol.
- Primary metric: follow the competition's instance-matching definition, with
  `TP / (TP + FP + FN)` at IoU thresholds 0.50 through 0.95 in steps of 0.05,
  averaged across thresholds and then across images. A match requires IoU strictly
  above its threshold. Verify matching, merged/split predictions, and empty-mask
  edge cases against the specified metric during implementation; do not assume a
  generic AP implementation has identical semantics.
- Evaluate reconstructed full images at their original geometry against the
  original-derived, exact-deduplicated reference. Preserve its annotation-policy
  identity and removal provenance. Report the primary metric overall and by cell type, with image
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
  entire development pool, seeds, training schedule, and checkpoint-selection
  rule. Keep the fixed test set excluded from training in both runs. The accepted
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
  separate supporting evidence. Milestone-2 inventory/decoding and partition
  evidence is recorded below. No segmentation experiment, model-quality
  assessment, or training repetition has been performed.

## Current checkpoint and next focus

All six milestones are accepted. **Milestones 1 and 2 are complete.** Original
inputs retain the established identity. The setup-only command still passes in a
fresh local kernel after the notebook extension; earlier milestone-1 notebook
and environment evidence were preserved separately under `data/setup/`.

Milestone 2 checks all 606 images and 73,585 original annotation rows. Under the
user's subsequent derived-reference policy, 115 exact image-local duplicates
across ten images are removed from derived data, leaving 73,470 unique instances.
The first original CSV row is retained; `data/inventory/duplicate_instances.csv`
maps each removed row directly to it. Original files/manifest remain unchanged.
Partial overlaps between distinct masks remain in 553 images (553,922 pixels
summed over images). The prior inventory/evidence is preserved under `pre-dedup/`.
The notebook briefly explains the duplicate example and related/shifted original
views, displays an original image pair, and describes exact deduplication and
full-`sample_id` grouping. Similarity plus shared identifiers/different dates
supports repeated-field interpretation; precise acquisition timing remains
unverified. Neither finding establishes biological annotation completeness.

Saved baseline membership is 411 training / 98 validation / 97 fixed test images.
The 509-image, 342-group development pool supplies three CV folds (training/
validation: 339/170, 340/169, 339/170) and the later full-development final fit.
Every development group validates once and trains twice in CV. The persistent
97-image, 61-group test reservation has membership identity
`660345c4e6dcabf3eb0b83e806d97cd978c5438d749d654ce4eb8f5682561d10`.
Input/source/configuration identity and exact memberships are saved under
`data/splits/`; current bundle IDs and regeneration commands are in plan 002.

The revised full notebook passed in a fresh project kernel, with executed evidence
under `data/ground_truth/`, and a separate process verified original bytes,
derived references/removal provenance, and saved partitions. Direct dense-mask
comparisons verified all 115 removed/retained pairs. Raw CSV, manifest, fixed
test reservation, and every assignment CSV are byte-identical to their prior
state. Fifteen meaningful standard-library checks and Ruff checks pass, including
equivalent RLE encodings, partial overlaps, image-local scope, first-row retention,
raw preservation, and corrected viewer counts. The earlier live JupyterLab checks
of unchanged image/opacity controls are reused. The initial local `lab-review`
assessment found a missing
persistent test guard and a selector-width issue; one improvement round fixed
both and affected evidence was reverified. The reviewed state, findings, and
limitations are recorded in [plan 002](plans/002-inventory-splits-and-ground-truth.md).
The bounded review of the dedup revision found no further required repairs.
The original inputs, `archive/`, and `main` were preserved; all data remains
ignored. No model or CV training, MLflow setup, or later milestone was executed.

The plan was merged through [PR #3](https://github.com/PhilUlb/what-the-cell-and-where/pull/3)
into `codex/refactor/integrate`; the verified implementation is delivered through
the separately requested commit/push on `codex/refactor/dev`. The next possible
assignment is milestone 3. Later work must still bound aggregate training compute
and choose the final training-duration rule using development evidence.

## Work-package links

- [001 — Environment and original data](plans/001-environment-and-data.md):
  complete; environment and supplied original training inputs verified.
- [002 — Inventory, splits, and interactive ground truth](plans/002-inventory-splits-and-ground-truth.md):
  complete; original-instance validation, protected test reservation, baseline/CV/
  final assignments, interactive viewer, and requested review/improvement verified.

## Current setup

- Installed skills: `lab-initialize`, `lab-plan`, `lab-work`, `lab-review`, and
  `lab-lessons-learned`, under `.agents/skills/`.
- Python 3.14.10, PyTorch 2.16.0, NumPy 2.5.5, Pillow 13.0.0, scikit-learn 1.10.0,
  ipywidgets 8.1.9, and JupyterLab 4.7.0, locked by uv.
  Kernel `what-the-cell-uv` is registered under
  `.venv`. See [README.md](README.md) for setup, manual input placement, and the
  verified complete setup command; actual package/hardware/source identities are saved
  in `data/setup/environment.json` and `data/ground_truth/environment.json`.
