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
- SIFT, broad filtering/feature-engineering pipelines, and the previous broad EDA
  remain excluded from the initial scope. Mild Gaussian blur is included as one
  optional augmentation in milestone 3, rather than a separate filtering
  investigation. Focused data validation and prediction diagnostics remain in scope.
- Keep the implementation proportionate to a portfolio-quality Lab; avoid
  speculative frameworks and infrastructure.
- Use the ignored `data/` root for new inputs, run artifacts, and outputs, following
  `AGENTS.md`. Preserve existing archived files.
- Milestones 3 and 4, including their single completion reviews/corrections,
  are complete. [Plan 004](plans/004-pytorch-unet-mlflow-and-training.md) records
  the learning notebooks and two bounded training fits; the third fit remains
  reserved. The user subsequently authorized committing milestone 4 and pushing
  it to `codex/refactor/dev`, with no PR or merge.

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
- **Deferred to milestone 4:** measure throughput and memory with a short real-data
  calibration using the completed augmentation capability before selecting an
  epoch budget. Milestone 3 delivers augmentation without depending on a model,
  trainer, or MLflow. Every later training run uses a configured augmentation
  recipe; an unaugmented training stage/baseline is not part of the roadmap.
  Milestone 4 now measures the short calibration below; no longer fit or final
  schedule is assigned.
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
- **Confirmed notebook/module organization:** separate current work-block
  notebooks `01_data_preparation.ipynb` and `02_tests.ipynb`; production Python
  under `scripts/`, with one thematic notebook-facing module per notebook and
  substantive public docstrings. Internal functions live in thematic
  `scripts/helpers/<topic>_helper.py` modules. Exact layout may evolve for a
  concrete need while retaining this public/internal separation. `AGENTS.md`
  owns the permanent rules. The current restructuring is behavior-preserving.
- **Confirmed follow-up traceability:** material post-implementation changes
  belong in numbered addenda of the owning plan, with their origin/authorization,
  decision, impact, implementation checkpoint, and verification links. Materiality
  includes reference/workflow decisions with small code diffs and substantial
  restructuring; routine non-material edits need no addendum. Plan 002's
  [addenda](plans/002-inventory-splits-and-ground-truth.md#addenda) record the two
  existing changes without rewriting their original implementation/review history.
- **Confirmed implementation/review workflow:** the interactive parent coordinates
  and verifies handoffs; implementation/corrections and independent review use
  `gpt-6.1-sol` subagents with `xhigh`. The
  [standing completion rule](AGENTS.md#coordinated-implementation-and-completion-review)
  includes one automatic review after initial whole-plan implementation and one
  conditional correction pass within existing scope, decisions, and budgets.
  Explicit user opt-outs and stop points retain precedence.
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
- **Confirmed roadmap ordering:** augmentation capabilities, checks, and a dedicated
  visualization notebook are milestone 3. Only after their completion does
  milestone 4 implement the U-Net, MLflow, and training. Instance evaluation,
  baseline training, and reproduction remain milestones 5/6/7. This corrects the
  first rescope's ordering without changing completed milestone-1/2 evidence.
  Milestone 3 is detailed in
  [plan 003](plans/003-data-augmentation.md); package IDs are independent of
  milestone numbers. Milestone 4 is now detailed in
  [plan 004](plans/004-pytorch-unet-mlflow-and-training.md); the subsequently
  authorized bounded implementation/evidence is recorded at the current checkpoint.
- **Confirmed augmentation scope:** provide optional horizontal/vertical flips,
  right-angle rotations, brightness, contrast, gamma, Gaussian noise, mild Gaussian
  blur, scaling, elastic deformation, and cropping. Later training configuration
  selects the operations, order, probabilities, parameter ranges, seed, and finite
  number of generated variants. The initial milestone-4 selection is now recorded
  below; milestone-3 implementation and evidence did not depend on that later choice.
- **Confirmed augmentation storage:** regenerate the selected finite augmented
  image/mask set separately for each experiment run and retain it only in that
  run's directory under `data/`, with provenance and realized parameters. Do not
  implement a shared cache, reuse another run's augmented files, or materialize
  the Cartesian product of possible settings/combinations. Reuse across runs
  remains deferred. The concrete plan materializes
  once per run; new per-epoch materialization is not an implicit requirement.
- **Confirmed annotation/split boundary:** geometry transforms image and separate
  instance masks together, preserving source-instance identity and partial
  overlaps. Cropped visible fragments remain annotated; only empty masks are
  removed. Training derivatives inherit the source image/group/fold/role. Validation
  and test evaluation retain the agreed full-image reference; visualization of
  development images does not add augmented validation examples to evaluation.
- **Confirmed milestone-4 starting choices:** use one foreground-logit output,
  supervising the union of retained masks while preserving separate instances;
  train on originals plus one fresh run-local variant per source, initially using
  horizontal/vertical flips and mild brightness/contrast; retain original-resolution
  whole images with explicit padding/removal. At most three short real-data fits,
  ten training minutes each/thirty total, and 10 GiB cumulative new artifacts.
  These limits do not authorize execution. Numeric strengths and other agent-selected
  defaults, two planned fits plus a reserve, and a bounded preparation allowance
  are specified in plan 004.
- **Confirmed learning priorities:** the user already knows U-Net conceptually
  and wants readable PyTorch architecture/training implementation and effective
  MLflow practice. Plan 004 selects three notebooks for model construction,
  training, and tracking. They show annotated canonical source directly, with
  executable examples and observed tensors/artifacts. The single model-definition
  file `scripts/unet.py` will be imported by training; notebook export is unnecessary.
  Modules remain the sole executable implementation, and source excerpts must
  match them. These are planned interfaces, not existing files or capabilities.
- **Still deferred:** longer-development aggregate compute/storage budgets,
  reference method, exact instance-separation method, final epoch/step schedule,
  and the concrete repeatability-fixing allowance. Resolve these in their relevant
  future bounded assignments. First-recipe efficacy and model performance remain
  unmeasured; the starting settings are not an optimized recipe.

## Agreed milestones

The user clarified the revised seven-milestone roadmap below: augmentation is
milestone 3, followed by training infrastructure in milestone 4. The former
instance evaluation, baseline, and reproduction milestones are 5–7. The roadmap
does not authorize execution. Milestone 1 is detailed in
[plan 001](plans/001-environment-and-data.md), and milestone 2 is complete under
[plan 002](plans/002-inventory-splits-and-ground-truth.md), including the requested
review and one improvement round. Milestone 3 has
[plan 003](plans/003-data-augmentation.md). Milestone 4 is complete under
[plan 004](plans/004-pytorch-unet-mlflow-and-training.md), including its bounded
experiments, single completion review and first correction pass. Milestones 5–7
remain coarse until selected.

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
3. **Configurable data augmentation and visual verification.** Implement the
   agreed optional augmentations, joint image/instance-mask geometry, explicit
   crop/border handling, seeded composition, and finite per-run materialization.
   Provide a standalone configuration and public Python API that later training
   can consume, without requiring training infrastructure or MLflow. Provide a
   dedicated notebook to inspect originals, each operation, and compositions with instance
   overlays and realized parameters. Completion evidence: focused contract checks,
   real-data examples across all three cell types, verified run-local outputs and
   replay, a standalone image/mask-output contract check, and a fresh-kernel
   notebook execution.
   Generate only the configured variants for the current run; no shared cache or
   enumeration of all combinations. This milestone selects no first-training
   recipe and performs no model training or quality comparison. Details are in
   [plan 003](plans/003-data-augmentation.md).
   **Complete:** all eleven optional operations, finite run-owned storage,
   42 real-data examples and exact independent replay, 32 passing tests, and
   fresh-kernel/actual live-widget evidence are recorded in that plan. The
   subsequent review's preflight finding was resolved in its single correction pass.
4. **Learn PyTorch and MLflow through minimal U-Net training.** Start
   only after milestone 3 is complete. Implement the from-scratch model, data
   loading, seeded training/validation, checkpoint save/load, and local MLflow
   logging. Integrate the completed augmentation API into training configuration;
   every training run uses an enabled augmentation recipe and fresh run-local
   outputs. An identity path serves checks and unaugmented validation/test
   evaluation, not a separate unaugmented training stage. Completion evidence:
   a short real-data training run using augmentation, valid model outputs, a
   reloadable checkpoint, and traceable configuration, augmentation provenance,
   and training metrics. Calibrate throughput/memory including augmentation
   preparation overhead; do not begin final overnight training. Three learning
   notebooks expose actual model, training, and tracking source with annotations,
   executable examples, and observed outputs. The two learning goals are completion
   criteria alongside the technical evidence. Scope and short-run limits are in
   [plan 004](plans/004-pytorch-unet-mlflow-and-training.md); its implementation/evidence
   and C1–C8 support are recorded in the current checkpoint.
5. **Instance separation and evaluation ready.** Add a simple separation method,
   checked competition-metric calculation, one inexpensive comparison method,
   and overlays of ground truth versus predicted instances. Completion evidence:
   one short end-to-end real-data run from inputs to saved instance masks, scores,
   and MLflow artifacts; focused metric/annotation checks and validation-only
   parameter selection. Complete this before spending the long-training budget.
6. **Baseline trained and evaluated.** Run the simple development holdout
   baseline and three-fold grouped CV within a separately bounded development
   budget. Use development results to freeze a budget-compatible recipe and
   epoch/step schedule. Train a new final baseline from scratch on the entire
   development pool within its 8-hour ceiling, then evaluate on the fixed local
   test set. Completion evidence: development comparison, final overall/per-type
   scores, comparison-method results, runtime, checkpoints, and representative/
   failure-case predictions. One baseline fit plus the three CV fits for one
   recipe means four initial development fits; additional recipe comparisons,
   final training, and reproduction need their own allowance. Bound experiment
   count, augmentation recipe/variant count, and aggregate compute/storage before
   this work; no minimum model-quality score is required. Account for selected
   augmentation overhead when freezing the final training schedule.
7. **Reproduction and readable handoff.** Repeat the frozen training recipe in a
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
- For augmentation specifically, generate a finite selected dataset anew inside
  each experiment run and preserve its actual image/mask files, configuration,
  input/split/source identities, source-row mappings, draws, and checksums there.
  Another run regenerates its own files even with the same recipe/seed. There is
  no shared augmentation cache or precomputed collection of every combination.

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
  not sufficient evidence of reproducibility. Record the selected ordered
  augmentation recipe and each generated example's source identity and realized
  draws; replay them in an independently generated run directory. Preserve the
  actual per-run outputs without relying on another run's augmented dataset.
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

The revised seven-milestone roadmap is accepted. **Milestones 1–3 are complete;
milestone 3's sole review finding was resolved in the authorized single
correction pass.**

**Milestone 4 is complete within its declared technical scope, including exactly
one independent completion review and its single first correction pass.**
[Plan 004](plans/004-pytorch-unet-mlflow-and-training.md#single-first-correction-pass-for-r1-and-r2--2026-12-28)
records review findings/dispositions, corrected behavior and evidence. R1 restored
aggregate preparation accounting/preflight, including teaching inspection and
failed work; R2 accurately documents the existing float32-target loss contract.
Both findings are corrected and verified. Current source identity is
`89156fcc0223e34a3bea105f27f1391e10bee31c413b9f782d22761c7043625f`;
initial/reviewed source `025ac860...`, original runs/replays/notebooks and raw
review records remain historical evidence from the implementation handoff on
HEAD `5b09a32`.
Fresh correction Ruff/all **43** fixture tests and 16 excerpt-fidelity checks
pass. Notebook 05 changed Markdown/doc excerpts only; its executable cells,
model/loss/update/checkpoint/fit-loop behavior remain unchanged. No real-data fit,
notebook/UI rerun or second review occurred; actual ledger time/counts remain
2 fits, 12.235131 s training, 31.085271 s preparation. The third fit stays reserved.
The implementation/review/correction phases made no Git mutations. The user
subsequently authorized committing and pushing milestone 4 to `codex/refactor/dev`,
with no PR or merge.

The three new learning notebooks expose the complete real PyTorch model,
optimization/validation/checkpoint and manual MLflow code in 16 verified static
excerpts, with direct model/tensor exercises and actual outputs. Fresh 04/05/06
kernels passed 5/6/4 ordered cells; updated 02 passed 8, including Ruff/all **39**
fixture tests, actual MPS arithmetic and original/reference/split replay. All
72 protected current-reference/archive hashes and the prior 19-file baseline
match; all data is ignored and source notebooks stay unexecuted.

Tiny run `750383cf6b304c6daa4004e9e9cc26ef` completed 36 updates on 3 originals +
3 variants; fixed-set loss decreased **0.742539→0.645987**. Calibration run
`677cc6573fd847f2aae9c2bb673bd8ec` completed 48 updates on 12+12 train examples.
Every update had finite gradients and changed weights. Final thresholded semantic
Dice/IoU are **0.0 overall/by type**; the three saved validation outputs per fit
are empty at threshold 0.5. This establishes a limited technical learning path,
not useful segmentation quality or instance separation. Both fresh-process MPS
checkpoint replays restored exact weights and probability maps (max error 0.0).
MLflow readback/histories and actual artifact retrieval/reconstruction passed.

The one ledger `data/checks/milestone4/budget.json` records **2/3 fits consumed**,
12.235 s training and 31.085 s preparation including the teaching preflight; the
third fit is reserved for diagnosed necessary work. Cumulative artifact use is
about 0.47 GiB including superseded checkpoint bytes; exact use is recorded in
`final-integrity.json`/the ledger. Calibration suggests roughly 88.49 s baseline,
76.74–76.90 s CV, 104.49 s full-development per epoch, using two train examples
per source, with explicit cache/thermal/loading/overhead/memory limitations.
These are extrapolations from a short subset, not measured full-data runtimes or
selected final schedules. No fixed-test performance, CV/final fit or recipe search
was accessed.

The initial worker CUA connection failed/hung and remains recorded separately.
The parent then inspected the actual rendered MLflow experiment/run/metric/tag/
artifact views and two-run comparison through the enabled in-app browser;
`data/checks/milestone4/ui-check.json` records the successful recovery. Screenshots
were emitted/visually inspected in the parent's tool transcript; no saved local
screenshot file is claimed. The temporary tab and loopback server were closed.
This was integration/UI verification, separate from the formal completion review.
The [independent review](plans/004-pytorch-unet-mlflow-and-training.md#independent-completion-review--2026-12-28)
assessed the frozen actual tree and preserved its diff, source/test hashes and
evidence under `data/checks/milestone4/review/`. Independent original/protected-file,
source/config/checkpoint, sample-order, SQLite-history, notebook/excerpt and ignore
checks passed. Existing matching Ruff/39-test, MPS, fresh-kernel, checkpoint replay
and parent-observed UI evidence was reused. No new real-data step or fit occurred.

The review found R1/P2: preparation remaining-time checks omit already-accounted
teaching time, and teaching inspection can exceed the aggregate cap without
error while its public docstring omits the ledger write. R2/P3: the loss docstring
advertises boolean targets that BCE rejects; actual datasets/fit targets are
float32. Isolated synthetic fixtures reproduce both issues. Existing costs/results
remain valid and no reserve fit was warranted. The coordinator subsequently
assigned the single focused correction pass recorded above; the review itself
performed no repair. No second review or later milestone is assigned. Earlier
planning/M3 checkpoints below remain historical.


The current
user-facing work blocks are [01_data_preparation.ipynb](01_data_preparation.ipynb)
and [02_tests.ipynb](02_tests.ipynb), plus
[03_data_augmentation.ipynb](03_data_augmentation.ipynb),
[04_pytorch_unet.ipynb](04_pytorch_unet.ipynb),
[05_training.ipynb](05_training.ipynb) and [06_mlflow.ipynb](06_mlflow.ipynb),
backed respectively by `scripts/data_preparation.py`, `scripts/testing.py`,
`scripts/data_augmentation.py`, `scripts/unet.py`, `scripts/training.py` and
`scripts/experiment_tracking.py`.
Production implementations
are grouped in thematic `scripts/helpers/*_helper.py` files; the former root
Python files and combined notebook are superseded without forwarding shims.
`AGENTS.md` records the fixed public/internal separation and public-docstring
requirements. Earlier source/execution evidence remains preserved.

Milestone 2 checks all 606 images and 73,585 original annotation rows. Under the
user's subsequent derived-reference policy, 115 exact image-local duplicates
across ten images are removed from derived data, leaving 73,470 unique instances.
The first original CSV row is retained; `data/inventory/duplicate_instances.csv`
maps each removed row directly to it. Original files/manifest remain unchanged.
Partial overlaps between distinct masks remain in 553 images (553,922 pixels
summed over images). The prior inventory/evidence is preserved under `pre-dedup/`.
The preparation notebook briefly explains the duplicate example and related/shifted original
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

At the milestone-2 checkpoint both notebooks passed in fresh project kernels: the
preparation notebook executed five code cells in order, and the tests notebook
executed six, including actual MPS arithmetic, Ruff lint/format, all 15 unittest
cases, original-byte verification, and prepared-reference/provenance/split replay.
Executed evidence is under `data/ground_truth/` and `data/checks/`. Source
fingerprints cover both notebooks and all production/helper modules; source
notebooks remain unexecuted and contain no implementation definitions. The parent
independently checked the single associated project import per notebook, public
docstrings, source/execution identities, and preservation against the baseline.
Original CSV/manifest/frozen-reference and every assignment CSV remain
byte-identical; inventory identity, 73,470 retained masks, and 115 removals also
match. That milestone-2 source identity was
`a3e9ce85192cc07d940cacfadb9e928c06dc83a73fe8ccbb30650e35ba7e67ad`.
The 115-pair dense comparisons and unchanged live UI-control evidence from the
earlier revision remain applicable. The initial review/improvement and later
revision assessments are distinguished in
[plan 002](plans/002-inventory-splits-and-ground-truth.md). The current bounded
integration assessment found no additional repair; future-milestone architecture
was discussed in chat only.
The original inputs, `archive/`, and `main` were preserved; all data remains
ignored. No model or CV training, MLflow setup, or later milestone was executed.

The two material follow-ups are now explicitly traced as addenda A1 and A2 in
plan 002, with origins, decisions, consequences, implementation commits, and
existing evidence. `AGENTS.md` requires this record for future material changes
while exempting minor non-material edits. The documentation-only traceability
revision passed local-link/heading-anchor, historical-checkpoint, and whitespace
checks; no source/data changes or new experiment executions were required.

The completed implementation was merged through
[PR #4](https://github.com/PhilUlb/what-the-cell-and-where/pull/4) into
`codex/refactor/integrate`. One user-requested subagent implemented the subsequent
structure revision; the parent owns integration and the established dev publication
workflow.

The initial rescope was published through
[PR #6](https://github.com/PhilUlb/what-the-cell-and-where/pull/6). The user then
clarified that augmentation must come first: the current documentation correction
moves augmentation to milestone 3 and U-Net/MLflow/training to milestone 4, with
milestones 5–7 unchanged. [Plan 003](plans/003-data-augmentation.md) is revised in
place for standalone augmentation; its training and MLflow integration now belongs
to milestone 4. The plan retains the full operation set and finite run-local
storage; the first-training recipe and cross-run reuse remain deferred. No source
notebook, production/test code, dependency, data, or model execution was changed
for this rescope. Plan 002's forward scope references follow the new numbering;
its completed/reviewed checkpoints and addenda remain historical evidence.
The user subsequently assigned execution of plan 003. Milestone 3 is now complete:
all eleven operations, ordered configuration, finite per-run materialization,
lossless overlapping-mask storage, crop/clip provenance, validity masks, saved
comparisons, and live controls are implemented without adding dependencies or a
trainer. The three diagnostic training images are `c362cb822d6b` (cort, 31 cells),
`ebaa75979438` (astro, 77), and `f25af915d4e8` (shsy5y, 349). Identity, individual
operations, and two explicit crop/elastic orders produce 42 saved pairs, totaling
25,187,163 sample bytes. The full executed notebook/gallery run is
`data/runs/milestone3-verified/`; an independent fresh-process regeneration under
`data/runs/milestone3-independent-replay/` matches all typed arrays, masks, IDs,
draws and content identity exactly. Content identity is
`dab725c2d57a4739d39abd8342b99149dcd31537b466dbd3b58d897f1867096e`;
actual source identity is
`56a47909cf7e2b72596f39707d37ab86135d62f084c5316bd1fa552b184f4db7`.

Both the augmentation and updated tests notebooks executed seven code cells in
fresh project kernels. Ruff and all 31 tests passed, including 16 augmentation
tests. The tests notebook also passed actual MPS arithmetic and saved-reference
replay. Live JupyterLab interaction verified crop parameters, image/operation
selection, seed changes, opacity, composition/error recovery and aligned instance
panels; evidence is under `data/checks/milestone3/`. Real public-API handoff checks
passed for baseline, CV fold 1, and final-training contexts without training a
model. Nineteen protected manifest/CSV/reference/membership files remain identical;
original image bytes also passed full manifest verification. Earlier check outputs
were preserved before refresh. The first run exposed Pillow's noncanonical true
byte representation in mask hashing; logical boolean hashing/normalization and
per-operation storage-roundtrip checks corrected it. Its failed evidence remains
under `data/runs/milestone3-verification/` and is not completion evidence.

Limits remain explicit: diagnostics do not establish biological realism or
augmentation benefit; deformation/resampling can change area, remove tiny masks
or make distinct masks coincide, which is recorded without merging IDs. No source
notebook contains processing definitions; no input/split was regenerated, no data
is tracked, and no training or MLflow setup occurred. The next possible assignment
is milestone 4, U-Net/MLflow/training using the completed augmentation API. Training
selection, aggregate compute/storage budget and epoch schedule still need their
own bounded assignment. Details, commands and evidence are in plan 003 and README.

The preceding documentation-only follow-up records the standing implementation/
review workflow in `AGENTS.md` and this brief. The initial assignment was a
local-only rule edit. The user subsequently authorized commit/push/PR/merge from
`codex/refactor/dev` into `codex/refactor/integrate`, followed only after that merge
by transferring this task's `AGENTS.md` delta to `lab_harness/template/AGENTS.md`
and pushing directly to the harness repository's `main`. Cell
[PR #9](https://github.com/PhilUlb/what-the-cell-and-where/pull/9) is merged
(source `e041ad643362e54d44a0a9108a73cfeb88d216c0`, merge
`6f0324c8488cf36149effa99db323c95fce363d0`); the exact template transfer was
pushed to `lab_harness/main` as
`182183583e05d36f2519b2e7a64d4f5c85dc2d58`. This follow-up does not reopen
plan 003 for retroactive review or repairs or assign milestone 4. No new saved
plan is needed, so this rule edit does not trigger the whole-plan completion
review. Historical implementation/review checkpoints remain unchanged. Local
link/heading-anchor, rule-consistency, and whitespace checks passed; no experiment
was rerun.

The user has now explicitly assigned one implementation/result review of
milestone 3, a conditional first correction pass, and commit/push/PR/merge through
the existing dev/integrate workflow. This new assignment is separate from the
historical workflow-rule edit above and does not assign milestone 4. The
`gpt-6.1-sol`/`xhigh` review of checkpoint
`e041ad643362e54d44a0a9108a73cfeb88d216c0` found one P2 defect: centered scaling
can pass preflight but fail its existing intermediate-mask geometry limit after
creating run files. The reviewed source and original 42-pair/replay checkpoints
remain preserved. Fresh Ruff/all 31 tests, 84-pair saved-run/reference readback,
30 parameter-bound fixtures and all 19 protected-file hashes passed; matching
fresh-kernel/MPS/live-widget evidence was reused. No additional actionable defect
was found. At review handoff, the review recommended the single bounded correction
pass with focused before-writing rejection and supported-scaling verification;
no repair was claimed at that checkpoint. Findings, reproduction, disposition
and limitations are in
[plan 003's review](plans/003-data-augmentation.md#implementation-and-result-review--2026-12-28),
with reviewer diagnostics under `data/checks/milestone3-review/`.

The authorized [single R1 correction pass](plans/003-data-augmentation.md#first-correction-pass-for-r1--2026-12-28)
is now complete: intermediate centered-scale geometry is checked before any run
files are created, preserving the existing limits, final-output estimate and
valid transform behavior. Fresh Ruff/all 32 tests passed, including 17 augmentation
tests. The real factor-1.5 case now rejects with no output path; a new supported
factor-0.85 sample matches the initial sample's typed arrays, trace, source IDs,
summary and file hash exactly in an independent process. All 19 protected hashes
and 147 preserved earlier evidence files stayed unchanged. The new actual source
identity is `14ef1212301d6623bafbd6a032bc03dafa338e7168ac8f408a7bb9b3454eb6c5`;
correction evidence is under `data/checks/milestone3-review/correction-r1/`.
Earlier notebook/full-replay/MPS/live-frontend evidence retains its reviewed source
identity and is reused for unchanged behavior, without a new full execution or
second review. Only R1 was corrected; no methods, data, dependencies, training or
milestone-4 scope changed. Publication remains the coordinator's responsibility.

## Work-package links

- [001 — Environment and original data](plans/001-environment-and-data.md):
  complete; environment and supplied original training inputs verified.
- [002 — Inventory, splits, and interactive ground truth](plans/002-inventory-splits-and-ground-truth.md):
  complete; original-instance validation, protected test reservation, baseline/CV/
  final assignments, interactive viewer, review/improvement, and separate notebook/
  public-module/helper organization verified.
- [003 — Configurable data augmentation](plans/003-data-augmentation.md):
  implementation and explicit review complete; the sole P2 intermediate-scale
  preflight finding is corrected and verified. All optional transformations,
  instance-safe geometry, run-local materialization, exact independent replay,
  32 current tests and the visual notebook/live controls are supported by the
  linked checkpoints. No model or MLflow implementation is included.

- [004 — PyTorch, MLflow and short training](plans/004-pytorch-unet-mlflow-and-training.md):
  implementation/C1–C9 complete, including actual rendered MLflow UI and the
  single review/correction. R1/P2 preparation-cap accounting and R2/P3 loss-target
  documentation findings are corrected and verified. Three code-visible learning notebooks, two
  bounded real-data fits, exact independent checkpoint inference, local tracking
  readback/retrieval, all 43 current tests and unchanged fresh-kernel evidence are supported. The third fit
  is reserved; no instance score or final training is established.

## Current setup

- Installed skills: `lab-initialize`, `lab-plan`, `lab-work`, `lab-review`, and
  `lab-lessons-learned`, under `.agents/skills/`.
- Python 3.14.10, PyTorch 2.16.0, NumPy 2.5.5, Pillow 13.0.0, scikit-learn 1.10.0,
  ipywidgets 8.1.9, JupyterLab 4.7.0, MLflow 3.19.0 and Matplotlib 3.11.2, locked
  by uv.
  Kernel `what-the-cell-uv` is registered under
  `.venv`. See [README.md](README.md) for setup, manual input placement, and the
  current preparation/test reproduction commands; actual package/hardware/source
  identities are in `data/checks/environment.json` and the work-block execution
  reports, including `data/runs/milestone3-verified/`. Earlier `data/setup/` and
  combined-notebook evidence remains
  historical support, not a current interface.
