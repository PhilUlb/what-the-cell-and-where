# 004 — Learn PyTorch and MLflow through U-Net training

Status: **complete within the declared technical scope, including C1–C9, the
single completion review and the verified first correction pass for R1/R2.
The user authorized commit/push to `codex/refactor/dev`; no PR or merge**.
This package covers milestone 4. Milestones 1–3 are complete. Instance
separation/evaluation, longer baseline/CV fits, and final training reproduction
remain milestones 5–7.

## Origin and intended outcome

The user accepted the four recommendations discussed after milestone 3:
foreground-only supervision, originals plus one mildly augmented variant per
training image, original-resolution whole-image inputs, and at most three short
fits/30 training minutes/10 GiB of new run artifacts. The user then emphasized two
learning goals: understanding architecture implementation and training in PyTorch,
and understanding effective use and value of MLflow. The user already knows U-Net
conceptually. The original assignment requested the saved plan only. The subsequent user instruction
("Dann setze jetzt Meilenstein 4 gemäß Plan 004 um, inklusive der Lernnotebooks
und kurzen Trainingsläufe. Noch keinen PR erstellen.") authorizes this entire
implementation and its bounded experiments, followed by the single completion
review and conditional correction. Publication was excluded from that assignment;
the user subsequently authorized committing the milestone-4 changes and pushing
them to `codex/refactor/dev`, with no PR or merge.

Deliver a readable learning path and a working small training pipeline. The user
must be able to read the actual model, optimization, validation, checkpoint, and
tracking code in the notebooks and connect it to observed tensors and artifacts.
An opaque workflow call plus a long explanation does not satisfy this package.

Expected executing-agent work for eventual implementation, explanatory notebook
authoring, focused verification, and the single completion review: approximately
**8–12 hours**, separate from the experiment resource limits below.

## Prerequisites and preserved decisions

- Reuse `scripts/data_augmentation.py`, existing annotation/split readers,
  notebook execution, and provenance/I/O helpers; inspect their current contracts.
- Original input identity:
  `c51ee5e12fd963f7b53f4369707a2b90ff05315256379fe818896371c3600e38`.
  The derived reference retains 73,470 instances after removing 115 exact
  image-local duplicates. Preserve original bytes, row mappings, and overlapping
  instance masks.
- Baseline membership is 411 train / 98 validation / 97 fixed test images. The
  development pool contains 509 images. Saved baseline/CV/final contexts and
  full-`sample_id` grouping remain authoritative. Fixed test membership identity:
  `660345c4e6dcabf3eb0b83e806d97cd978c5438d749d654ce4eb8f5682561d10`.
- Short experiments use only baseline train/validation roles. No test predictions
  or scores, split regeneration, CV fits, final fit, or overnight training.
- Use the Lab's locked uv environment, currently pinned to Python 3.14.10. Check
  uv/Jupyter/environment overrides before later setup. Add MLflow with uv only
  during authorized implementation and verify actual compatibility. Report a
  required interpreter/dependency-policy change rather than silently making it.
- Target the local Apple M5/32 GiB Mac, MPS, and float32. Report an unavailable
  backend or unsupported operation; a CPU-only check is not MPS training evidence.
  Cloud resources and new spending are excluded.

## Learning path and code visibility

Use three coherent work blocks. Notebook numbers continue the existing sequence
and are independent of milestone numbers.

| Notebook | Associated public module | Learning outcome |
| --- | --- | --- |
| `04_pytorch_unet.ipynb` | `scripts/unet.py` | Read and exercise tensors, `nn.Module`, layer registration, blocks, skip connections, `forward`, parameters, logits, and device placement. |
| `05_training.ipynb` | `scripts/training.py` | Follow examples through dataset/batching, targets, loss, autograd, optimizer updates, validation, checkpoints, and bounded training/calibration. |
| `06_mlflow.ipynb` | `scripts/experiment_tracking.py` | Understand experiments/runs, params/tags/metric history/artifacts, local storage, run search/comparison, and checkpoint retrieval using the actual short fits. |

The agent-selected design retains the existing notebook/module separation while
making the important implementation directly readable inside the notebooks:

- Maintain one executable implementation in `.py` modules. Include verbatim,
  syntax-highlighted Markdown excerpts with English annotations and source-symbol
  links: the complete small `UNet` definition, training and validation steps,
  checkpoint operations, and essential MLflow calls. These must be readable before
  notebook execution. They display canonical source rather than defining a second
  executable implementation; verify excerpt/source fidelity.
- Additionally display current source through ordinary inspection calls where
  useful. Follow important excerpts with executable calls and actual observations.
  Explain purpose, shapes, and failure modes rather than restating function names.
  Architecture exercises instantiate the actual blocks/model; training examples
  call the same small public functions used by the runner.
- Teach `model(...)` versus `forward(...)`, module registration, train/eval modes,
  and gradient tracking in the context of this implementation. Keep the important
  code in readable public modules; move supporting storage/plotting/check plumbing
  into thematic helpers. Public entry points need substantive English docstrings.
- `scripts/unet.py` is the requested single importable model-definition file.
  Training imports it directly, without running or exporting a notebook first.
  Explain architecture source versus learned weights/checkpoint versus inference
  export. Notebook exporters, paired-file tooling, ONNX, and `torch.export` add no
  required capability here and are outside this design.
- Notebook cells retain prose/imports/parameters/calls/displays. No duplicate
  class definitions or training-loop implementation in cells; no exception to
  `AGENTS.md` is needed. Code readability is an acceptance requirement, not merely
  a link to a script.
- Notebook 04 needs no previous training. Notebook 05 imports the model without
  executing 04. Notebook 06 receives explicit completed run identities from 05
  and reads their evidence. Each uses a fresh kernel with stated prerequisites,
  without shared notebook memory. Include minimal MLflow vocabulary in 05 before
  its tracked fits; 06 deepens it.

Synthetic tensors may illustrate shapes or focused assertions. Label them as
instructional fixtures; they never replace real-data training evidence. All
authored code, prose, annotations, and figure labels remain in English.

## Model, data, and training contract

### Architecture and supervision

Implement a small U-Net from scratch: one grayscale input channel and one
foreground-logit output channel. Initial agent-selected defaults: four down/up
levels, base width 16, convolution/ReLU blocks, pooling, learned upsampling, and
explicit skip concatenation. Document same-padding choices rather than claiming
exact reproduction of the original paper. Parameterize width without a registry.

The training target is the boolean union of retained instance masks, counting
overlaps once for this loss. Preserve separate masks and source IDs for later
instance evaluation. Explain with touching cells why foreground accuracy does
not establish instance separation. No boundary head, instance-separation
algorithm, or competition metric is added here.

Use normalized grayscale pixels in [0,1], whole images at original resolution,
and batch size 1 initially. Pad to the model's required spatial multiple and remove
padding from outputs to restore exact source geometry. Exclude augmentation and
model/batch padding from loss and diagnostic metrics using validity masks.
Do not silently resize or switch to patches after a resource failure.

### Initial augmentation and sampling

The user confirmed the operation family and sampling policy. Agent-selected
numeric defaults, recorded explicitly in resolved run configurations:

| Setting | Initial value |
| --- | --- |
| Variants | 1 fresh run-local variant per selected training source |
| Sampling | Each original and its variant once per epoch, equal example weight and seeded shuffling |
| Ordered operations | Horizontal flip, vertical flip, brightness, contrast |
| Flip probabilities | 0.5 each |
| Brightness | Probability 0.5, additive delta uniformly in [-0.05, 0.05] on [0,1] pixels |
| Contrast | Probability 0.5, factor uniformly in [0.9, 1.1], using the existing valid-pixel mean convention |
| Augmentation seed | 20261228 |

These are technical starting defaults, not validated biological invariances or
an optimized recipe. Operations may be skipped in individual variants. Materialize
once per run and reuse only inside that run across epochs. Another fit generates
its own files from originals, including when source IDs/seed match. Validation
uses original full images only. Keep realized draws, checksums, and provenance.

### Training and diagnostic outputs

- Explain the saved-sample-to-tensor path: `[B,1,H,W]` input/target/validity and
  source/group/role metadata. Load/reduce instance stacks per example instead of
  retaining all dense masks or a second full dataset on MPS. Start with zero
  data-loader workers; teach batching/shuffling without premature optimization.
- Initial defaults: AdamW, learning rate 0.001, weight decay 0.0001; equally
  weighted valid-pixel binary cross-entropy with logits and soft Dice loss, reduced
  per image. Declare smoothing and empty-target behavior; reject no-valid-pixel
  examples. Explain logits versus probabilities and sigmoid's role in Dice.
- Expose zeroing gradients, forward pass, loss, `backward`, and optimizer `step`.
  Observe finite gradients and changed parameters. Explain validation with `eval`
  and disabled gradient recording, including restoring the intended model mode.
- Log train/validation loss components and image-averaged foreground Dice/IoU at
  fixed threshold 0.5, overall and by cell type where available. Define empty
  cases. These are semantic diagnostics, not the future competition instance score.
- Seed initialization, ordering, augmentation, and all RNGs actually used. Test
  supported determinism settings and record actual precision/backend/limitations.
  A seed alone does not establish numerical repeatability.
- Save last and best validation-loss checkpoints with an explicit stable tie
  rule. Include model configuration/state, optimizer state, epoch/step, identities,
  and applicable RNG states. Explain what faithful training continuation needs.
  Required evidence is fresh-process reconstruction/inference, not bitwise exact
  interrupted-training continuation.
- Accept existing saved partition contexts at the input boundary and reject
  invalid contexts. A full-development context has no validation: use its fixed
  schedule/last-checkpoint rule. Actual full-development/CV fits and schedule
  selection remain future work.

## MLflow contract and practical learning value

Use explicit manual logging and expose the relevant calls: tracking URI and
experiment selection, `start_run`, params/tags, step-indexed metrics, artifact
logging, run search/comparison, and artifact retrieval. Show the real implementation;
autologging is optional background explanation, not a second required integration.

Use SQLite under `data/mlflow/` with an explicitly configured local artifact
location. Start the UI on loopback only when inspecting runs; training does not
depend on a running UI service. Verify installed-version behavior and keep every
store/artifact under the ignored data root. Track preparation through completion
or failure and link each MLflow run ID to `data/runs/milestone4/<run_id>/`.

Record resolved model/training/augmentation settings, exact subset IDs, seeds,
purpose, input/reference/split/context identities, and actual source snapshots
including relevant uncommitted changes. Record the pin/lockfile, actual package
versions including PyTorch and MLflow, OS/hardware, backend/precision/settings.
Extend provenance as needed: its current package list omits PyTorch and MLflow.
Preserve metric histories, phase timings, throughput/memory observations,
augmentation linkage, checkpoints, curves, selected full-resolution probabilities
and previews, failure status, and checkpoint-retrieval evidence.

Teach params versus metrics, tags versus configuration, and metadata versus
artifacts by answering: which code/data produced this model, what changed, what
happened during training, and how can the model be recovered? Explain the distinct
roles of Git, the lockfile, manifests, and MLflow. Dataset identity logging does
not preserve files or prove reproducibility. Retain augmentation in its owning run
and log manifests/linkage; avoid duplicating it in the tracking store. Count any
checkpoint copies toward storage limits. Registry, deployment, remote services,
automated search, and generic tracking infrastructure are outside scope.

Use the two planned fits for programmatic readback and actual UI comparison.
Their subset sizes/purposes differ: compare configuration and provenance without
claiming a controlled quality comparison. Notebook 06 launches no additional fit
just to populate its comparison table.

## Bounded experiments and resource accounting

Confirmed limits: at most **three real-data fits**, **10 training minutes per
fit**, **30 total training minutes**, and **10 GiB cumulative new milestone-4
artifacts**. Count optimizer-step demonstrations, failed/partial fits, notebook
executions, and reviewer/correction reruns. Keep one package ledger; relabeling
runs does not reset the allowance.

Agent-selected preparation ceiling: **15 minutes per fit, 45 minutes total** for
source verification/augmentation/data preparation, separately measured and never
silently extended. Preflight sample bytes plus checkpoints/logging/evidence and
the remaining aggregate storage before writing. Retain previous evidence instead
of deleting runs to free budget. Report preparation/logging overhead in end-to-end
timings. Brief fixture-only unit checks are not additional real-data experiments.

1. **Tiny learning/fit check:** deterministically choose one baseline-training
   original and one baseline-validation original per cell type using metadata,
   not prediction quality. Reuse milestone-3 representative train IDs if their
   roles verify. Generate one fresh variant per training image. Predeclare a small
   fixed step budget inside the ceiling. Compare before/after loss on the same tiny
   training set to demonstrate learning; make no generalization claim.
2. **Real-data calibration:** choose four training originals and two validation
   originals per cell type with the same metadata-based rule. Generate this run's
   own variants. Predeclare bounded steps/validation cadence, separate warm-up,
   and synchronize asynchronous MPS work at timing boundaries. Measure preparation,
   loader/train/validation/logging costs and available process/MPS memory, explaining
   measurement limits. Give qualified later-epoch estimates for baseline/CV/final
   sizes, accounting for two examples per training source. This is extrapolation,
   not a measured full-data run or a final epoch budget.
3. **Reserve:** retain the third fit for diagnosed failure, necessary correction,
   or justified confirmation. Do not spend it on an automatic extra comparison.

Before each fit save exact IDs, steps/cadence, and remaining limits. A resource
interruption is incomplete evidence, not a completed fixed-schedule run. The later
1–2 hour/8-hour allowances do not authorize exceeding these package limits.

## Ordered implementation work

- [x] Reconcile current sources, protected inputs/splits, previous evidence,
  environment, and limits. Verify milestone-3 handoff. Check MLflow compatibility
  and add only needed dependencies during authorized implementation.
- [x] Implement the single-file model and notebook 04: annotated source,
  block/skip/shape walkthrough, parameter/device inspection, and importability
  independent of notebook execution. Explain architecture versus weights.
- [x] Implement data/target/validity handling, explicit train/validation steps,
  checkpoints, and notebook 05's explanations. Add focused critical checks.
- [x] Integrate explicit local MLflow logging and notebook 06. Establish run
  ownership, failure tracking, and source/environment linkage before real fits.
- [x] Execute the tiny fit and calibration in fresh project processes/kernels
  within the ledger. Preserve subsets, observations, learning checks, timing,
  memory limitations, and extrapolation assumptions.
- [x] Reload a saved checkpoint and replay probabilities in a separate fresh
  process on the recorded backend. Verify exact restored weights and predictions
  within a float32 tolerance declared before the check; report differences.
  Verify MLflow readback/retrieval without another fit.
- [x] Inspect the actual UI: parent verified the rendered experiment/run/artifact/
  comparison views through allowed CUA in-app browser; initial worker connection
  failure is preserved separately.
- [x] Execute the three learning notebooks in cell order with explicit
  prerequisites, saving executed copies under `data/`. The training notebook's
  evidence execution supplies the planned fits; avoid repeating training for
  ceremony. Extend `02_tests.ipynb`/`scripts/testing.py` with relevant checks.
- [x] Run Ruff lint/format and meaningful affected tests. Verify excerpt fidelity,
  English prose, protected files/splits, data ignores, and truthful noninteractive
  README reproduction commands. Keep source notebooks unexecuted.
- [x] Record implementation findings/limitations and a concise checkpoint in `LAB.md`.
- [x] Complete the single independent review and its authorized first R1/R2 correction.

## Completion criteria

| ID | Required evidence |
| --- | --- |
| C1 | Three coherent learning notebooks expose actual relevant code, faithful readable excerpts, English annotations, observed examples, source links, and explicit prerequisites. The complete model, optimization step, validation step, checkpoint operations, and essential MLflow calls are readable inside the notebooks. |
| C2 | `scripts/unet.py` imports without prior notebook execution. Block/skip/shape checks support its one-channel logit contract and correct restoration of original-resolution outputs. |
| C3 | Saved roles and overlapping references are preserved. Union targets, original/variant sampling, fresh per-run materialization, source linkage, and padding exclusion are verified; no fixed-test performance is accessed. |
| C4 | A short real-data fit covering all three cell types and the enabled recipe has finite losses/gradients, changed parameters, a measured tiny-set before/after learning check, validation diagnostics, and preserved artifacts. An unexplained learning-check failure is not a pass. No absolute segmentation score is required. |
| C5 | A checkpoint reconstructs the model in a fresh process; restored state and probability replay pass predeclared checks. Best/last selection is explicit. No claim of final training repeatability or exact resume is inferred. |
| C6 | Local MLflow records actual configuration/source/data/environment, metric histories, timings, checkpoints, and augmentation linkage. Programmatic readback, artifact retrieval/reload, and actual UI inspection demonstrate its use and value without another quality experiment. |
| C7 | Calibration reports preparation, warm-up, MPS timing, validation/logging costs, memory observations/limits, and qualified later-runtime estimates. Every fit/time/preparation/storage cap is respected; no final epoch budget is selected. |
| C8 | Fresh-kernel learning-notebook evidence and a truthful reproduction command exist with focused tests/Ruff checks. Original inputs, references, memberships, archive, and unrelated changes remain intact; all outputs/stores are under ignored `data/`. |
| C9 | One completion review and any authorized first correction are recorded against actual source/evidence, including educational usability, dispositions, affected validation, and unresolved limitations. |

## Stop conditions, review, and authority

- The original planning-only stop point has been superseded by the explicit
  implementation instruction above. The bounded milestone and its single
  review/correction are complete. The subsequent user instruction permits
  committing/pushing these changes to `codex/refactor/dev`; create no PR or merge
  and start no later milestone.
- During eventual implementation, report input/reference/split mismatches,
  incompatible environment/backend, or required changes to supervision/whole-image
  processing. Fix implementation defects within scope; changed methods/data/criteria
  require a user decision. Stop before exceeding a resource cap and preserve
  failure evidence. No extra recipe search or fits beyond remaining limits.
- After initial whole-plan completion, the parent coordinates exactly one
  independent `lab-review`, then one first correction pass for actionable in-scope
  findings within remaining limits. Implementation/correction and review workers
  use `gpt-6.1-sol`, reasoning effort `xhigh`, `fork_turns: none`, with explicit
  root/scope/criteria/checkpoint/evidence/budget/stop-point handoffs. Report an
  unavailable required configuration rather than substituting. This planning-only
  assignment included no review or worker delegation; the subsequent implementation
  assignment activates the standing completion rule.
- Preserve the reviewed checkpoint and distinguish correction evidence. Use a
  numbered addendum for a material later change, retaining this package ID.
  A correction does not trigger a second review/correction loop.
- The user separately authorized the milestone-4 commit and push to
  `codex/refactor/dev`. PR creation and merging remain excluded. Preserve
  `codex/refactor/integrate`, `main`, and `archive/` during this publication step.

## Planning checkpoint and future evidence

The four user-confirmed recommendations and two learning goals are recorded.
The three-notebook structure, single-file model with directly displayed canonical
source, numeric defaults, subset sizes, and preparation cap are agent-selected
design decisions implementing that scope. No experimental result, measured model
performance, compatibility claim, or review is established by this plan. No
implementation or training had started at that original planning checkpoint; the
subsequent explicitly authorized implementation checkpoint is recorded below.

Future locations, created only during authorized work when needed:
`data/runs/milestone4/<run_id>/`, `data/mlflow/`, and
`data/checks/milestone4/`. Record producing commands, source snapshots, run IDs,
actual budget use, and findings here when they exist. At completion record the
reviewed source/evidence, findings/disposition, correction performed or skipped
and why, affected validation, and unresolved limitations.

## Initial implementation checkpoint — 2026-12-28

The user explicitly authorized all of milestone 4, including the learning notebooks
and short fits, while excluding a PR. The implementation worker used `lab-work`
through the local file-loading fallback. No commit, push, merge, PR, new spending,
cloud resource, split regeneration or fixed-test performance access occurred.
The original planning checkpoint `5b09a321a4d9b5c3dbec9ad82f574d0ce666013b`
remains HEAD on `codex/refactor/dev`. The independent review belongs to the
coordinating parent and has not yet been performed at this implementation handoff.

Actual production/notebook/environment source identity:
`025ac860d69bd92d8d95815f4230c9ae585bdf79b21ea44c37153ad8da29299f`.
Both run source snapshots and all three learning-notebook execution reports match
these current source bytes, including uncommitted changes. Records/README/tests
have separate evidence; the source snapshot does not claim that a Git commit alone
identifies the executed tree. No numbered follow-up addendum is needed for this
initial implementation; later material corrections must preserve this checkpoint.

### Delivered behavior and educational evidence

- **C1/C2 supported:** 04/05/06 contain 16 byte-faithful, syntax-highlighted
  canonical excerpts: the complete DoubleConv/UNet, streaming adapter, loss,
  semantic diagnostics, explicit optimization/validation, checkpoint save/load
  and essential manual MLflow calls. English annotations explain tensors,
  registration, skips, gradients, modes, logits, reduction/empty cases, state,
  tracking vocabulary and claim boundaries. Notebook 04 directly constructs the
  actual blocks/model and MPS tensor, calls the model and inspects registered
  parameters/state; its supplemental hooks observe the actual feature path.
  The 1,940,817-parameter/46-state-tensor model maps the synthetic 35×51 fixture
  through a padded 48×64 encoder and 3×4 bottleneck back to exact 35×51 logits.
  The independent single-file architecture imports without any notebook run.
- **C3 supported:** saved roles/overlapping references are preserved. The shared
  original reader and existing augmentation API materialize fresh variants into
  each fit's own directory. Every epoch covers every original and its single
  fixed variant exactly once; `sampling_orders.json` records actual order.
  Validation uses originals only. Fixtures falsify duplicate-counting, invalid
  padding gradients, wrong roles/test members, cross-context variants and
  missing validation. The public dataset boundary accepts existing baseline/CV/
  full-development contexts; final contexts return fixed-schedule/last selection.
  No CV/final fit is run, and the default runner permits only the two planned fits.
- **C4 supported within its technical learning boundary:** the tiny fixed-set
  loss decreased from **0.7425389091 to 0.6459871133**, exceeding its predeclared
  1e-6 decrease. All 84 real-data updates had finite gradients and changed head
  weights; all 46 state tensors changed in each fit. Both fits cover all three
  cell types and the enabled recipe. Final thresholded foreground Dice/IoU are
  **0.0 overall and by type** in these brief fits. All three saved validation
  probability maps per run are below 0.5 (maximum about 0.442 tiny/0.428
  calibration), yielding empty foreground. This is a limited technical learning
  finding, not useful segmentation quality or an instance-separation result.
- **C5 supported:** best validation loss uses strict improvement; exact ties keep
  the earlier checkpoint. The selected checkpoints are tiny epoch 6 / step 36 and
  calibration epoch 2 / step 48. Two separate fresh MPS processes reconstructed exact
  state tensors and replayed all three recorded 520×704 original validation
  probability maps per run with **max absolute error 0.0**, within predeclared
  float32 atol=1e-5/rtol=1e-5. This establishes inference reconstruction, not
  independent retraining or exact interrupted continuation.
- **C6 supported, including actual UI inspection:** SQLite/local artifact
  logging records preparation through completion, exact code/data/environment,
  configuration/subsets/copied reference assignments, realized augmentation draws,
  epoch histories, checkpoints, selected probabilities/previews/curves and phase
  observations. Notebook 06 queried both actual FINISHED runs, read metric
  histories and downloaded/reconstructed the tiny checkpoint. Its SHA256
  `725e9cefd18f0f5b5dcbf1ea71edeb460efee52f766eeef528c69ca813231bb4`
  and every reconstructed state tensor match. The loopback UI server started;
  the worker's CUA `getBrowser` returned “No browser is available”, its inventory
  listed zero browser surfaces, and native `getApp("com.apple.Safari")` hung until
  the coordinator interrupted after approximately 452 seconds. That initial
  failed connection remains recorded in `mlflow-ui-inspection.json`.
  The parent then accessed an enabled ChatGPT in-app browser via allowed CUA,
  observed MLflow 3.19.0, switched the experiment to Model training, and inspected
  the two actual finished runs. Tiny Overview showed 44 metrics / 31 params,
  observed losses, zero semantic scores, source/input/split/context tags and
  the resolved model/schedule/backend settings. The Artifacts tree exposed
  augmentation/checkpoints/diagnostics/metadata/observations/reference and
  best.pt/last.pt. Selecting both runs rendered “Comparing 2 Runs from 1 Experiment”,
  a parallel-coordinates plot and parameter/metric tables with the correct
  2 vs 6 epochs,48 vs 36 steps,12 vs 3 train originals and6 vs 3 validation originals.
  Parent-captured screenshots of the table/comparison were emitted and visually
  inspected in the tool transcript; **no saved local screenshot file is claimed**.
  `ui-check.json` records this parent-observed recovery. The temporary tab and
  loopback server were closed after inspection. This integration/UI check is
  separate from the formal independent completion review.
- **C7 supported:** synchronized timing, distinct first-update warm-up, loader/
  validation/checkpoint/logging/preparation observations, memory limitations and
  qualified later-epoch estimates are recorded below. Every fit/time/preparation/
  storage cap was respected. No final schedule was selected.
- **C8 supported:** 04/05/06 passed in fresh project kernels with 5/6/4 ordered
  code cells; the updated 02 test notebook passed 8. Ruff lint/format and all
  **39** standard-library tests passed, including 7 new critical training/source
  checks. Original-byte and saved-reference replay passed. All **72** protected
  current-reference/archive hashes and the prior 19-file milestone-3 baseline
  remain identical. Every source notebook stays unexecuted; no data is tracked,
  and all new outputs/stores/copies are under ignored `data/`. The source/module
  prerequisites and actual producing/readback commands are in README.
- **C9 pending:** parent-owned single independent completion review and any
  authorized first correction have not occurred at this checkpoint. C1–C8 now
  have implementation/evidence support, subject to that independent assessment.

### Actual fits, bounded costs and interpretation

| Purpose | MLflow/run ID | Train originals + variants / validation originals | Schedule | Preparation / training phase / end-to-end |
| --- | --- | --- | --- | --- |
| Tiny learning | `750383cf6b304c6daa4004e9e9cc26ef` | 3+3 / 3 | 6 epochs, 36 updates | 13.604 / 6.467 / 21.153 s |
| Calibration | `677cc6573fd847f2aae9c2bb673bd8ec` | 12+12 / 6 | 2 epochs, 48 updates | 13.524 / 5.768 / 19.785 s |

Tiny training IDs are `ebaa75979438`, `c362cb822d6b`, `f25af915d4e8`, matching
milestone-3 representatives after role verification. Its validation IDs are
`ec1d0a62b17c`, `c6981f294012`, `235f6d2095c9`. Calibration uses the same
middle-count/nearest-rank metadata rule; its exact 12/6 IDs are durably saved in
`subsets.json` and the package ledger **before** materialization/updates.

Calibration observations: augmentation+verification 9.672 s; first optimizer
step 0.0929 s (same notebook process, already warmed by the preceding tiny fit);
47 remaining updates 3.429 s, **0.07295 s/update**; loader 1.425 s/48 examples;
12 validation evaluations 0.504 s; checkpoint writing 0.138 s; manual logging
0.0299 s; prediction/plotting 0.440 s. These synchronized completion timings
include the actual implementation's checks and transfers. Augmentation/preparation
is measured separately from training and reused only within each run. Tiny's
first update cost 0.636 s. Logging times include metadata/metric/artifact copies;
the final small summary refresh and notebook/kernel startup are outside the
reported fit end-to-end boundary.

The calibration process lifetime RSS high-water was 2,377,220,096 bytes (~2.21
GiB), sampled MPS live allocation ~34.9 MB and driver allocation ~1.14 GB.
These are not a measured model-only/system peak: the two fits share one fresh
notebook process, RSS is lifetime high-water, and driver memory includes cache/
shared allocations. Exact memory tables and limitations are in each summary.

Simple later-epoch estimates (two training examples/source, batch1, same model,
full original resolution, validation once/epoch): **88.49 s baseline**, **76.74–
76.90 s per CV fold**, **104.49 s full development without validation**. These
are extrapolations from 12 training sources, not measured full-data runtimes or
selected epoch budgets. Thermal/cache/filesystem/density differences and logging/
checkpoint overhead need separate allowance; one-time preparation is not charged
as every-epoch work. No comparison across different purposes/subsets supports a
quality ranking or a recipe-effect claim.

One ledger: `data/checks/milestone4/budget.json`. Two of three fits are consumed;
**the third remains reserved**. Actual aggregate training phase is **12.235 s**;
fit preparation **27.128 s** plus teaching data preflight **3.957 s** totals
**31.085 s**. Per-fit cap remains 600 s; remaining aggregate training allowance is
1,787.765 s, but the one remaining fit is still individually capped at 600 s and
requires a diagnosed need. Preparation has 2,668.915 s aggregate remaining, with
900 s per fit. Around **0.47 GiB cumulative** artifacts (including superseded
checkpoint bytes) have been produced at the technical handoff; `final-integrity.json`
and the final ledger report the exact current bytes, which also include later
checks/retrieval/UI evidence. No evidence is deleted to recover budget.

### Evidence and reproducing commands

Run-owned artifacts: `data/runs/milestone4/<run_id>/`. Each includes
`source_snapshot.json`, `environment.json`, `configuration.json`, `identities.json`,
`subsets.json`, `preflight.json`, copied `reference/`, fresh `augmentation/`,
`sampling_orders.json`, `history.json`, `checkpoints/{best,last}.pt`, and
`diagnostics/` with curves/full-resolution probabilities/previews. MLflow metadata
is `data/mlflow/tracking.sqlite`; the explicit artifact store is
`data/mlflow/artifacts/`. Samples are not duplicated into MLflow.

Checks root: `data/checks/milestone4/`. Main evidence:

- `model-notebook/04_pytorch_unet.{executed.ipynb,execution.json}`;
  `training-notebook/05_training.{executed.ipynb,execution.json}`;
  `tracking-notebook/06_mlflow.{executed.ipynb,execution.json}`.
- `replay-<run_id>/replay.json` for each separate fresh-process probability replay;
  `tracking-notebook/mlflow-readback.json` and
  `tracking-notebook/retrieved-checkpoint/retrieval.json`.
- `compatibility.json`, `preflight-environment/environment.json`,
  `mps-synthetic-preflight.json`, `model-observations.json`,
  `probability-observations.json`, `preservation_baseline.json`,
  `training-readback.json`, `final-integrity.json`, `budget.json`.
- `mlflow-ui-inspection.json` preserves the initial worker UI connection failure;
  `ui-check.json` records the parent-observed successful rendered UI inspection;
  `mlflow-ui-server.log` records loopback startup/requests/shutdown. Earlier top-level verification
  evidence was preserved under `pre-training-checks/` before refreshing 02.
- Current `data/checks/02_tests.*`, `implementation_checks.json`, environment/
  original/prepared/augmentation checks are the fresh 8-cell verification.
  No old evidence is relabeled as a current execution.

Producing commands actually executed (from Lab root; native/kernel commands needed
scoped sandbox escalation on this host):

```sh
UV_CACHE_DIR="$PWD/.uv-cache" uv add mlflow
UV_CACHE_DIR="$PWD/.uv-cache" uv add matplotlib
uv run --locked python -c 'from scripts.unet import execute_model_notebook; print(execute_model_notebook())'
uv run --locked python -c 'from scripts.training import execute_training_notebook; print(execute_training_notebook())'
uv run --locked python -c 'from scripts.training import verify_checkpoint_replay; print(verify_checkpoint_replay("750383cf6b304c6daa4004e9e9cc26ef"))'
uv run --locked python -c 'from scripts.training import verify_checkpoint_replay; print(verify_checkpoint_replay("677cc6573fd847f2aae9c2bb673bd8ec"))'
uv run --locked python -c 'from scripts.experiment_tracking import execute_tracking_notebook; print(execute_tracking_notebook(["750383cf6b304c6daa4004e9e9cc26ef", "677cc6573fd847f2aae9c2bb673bd8ec"]))'
uv run --locked python -c 'from scripts.testing import execute_tests_notebook; print(execute_tests_notebook())'
```

The command log files under the checks root retain actual execution status.
The environment remains Python 3.14.10/PyTorch 2.16.0/MPS float32; MLflow 3.19.0
and Matplotlib 3.11.2 were added and locked. MLflow declares Python>=3.11 and
actually imports/runs on this pin. uv selected python-dateutil 2.9.0.post0 in place
of the previous 4.0.0 to satisfy tracking dependencies. No silent interpreter or
backend substitution occurred. The provenance package list now includes torch/
mlflow; historical snapshots retain their earlier package lists/identities.

Existing experiment/replay/notebook paths now contain preserved evidence. Do not
rerun fits or reset the ledger for ceremony. Read-only inspection uses the README's
`training_results()` / `verify_training_data()` commands. The next assigned step
within this package is the coordinator's single independent review and conditional
first correction. Earlier worker UI connection failure and successful parent
recovery remain distinct evidence. Later instance work or
longer training remains a separate assignment.

## Independent completion review — 2026-12-28

This is the package's exactly one independent `lab-review`, using the local
file-loading fallback and the required review worker. It assesses the actual
uncommitted implementation, learning notebooks and results, including the user's
PyTorch/MLflow learning goals. It is an assessment, with no implementation repair,
Git mutation, publication, new real-data optimizer step or UI rerun.

**Reviewed checkpoint:** unchanged HEAD
`5b09a321a4d9b5c3dbec9ad82f574d0ce666013b` on `codex/refactor/dev`, plus the
current implementation tree whose production/notebook/environment identity is
`025ac860d69bd92d8d95815f4230c9ae585bdf79b21ea44c37153ad8da29299f`.
Both run snapshots match the actual current source bytes. The review preserved
pre-record file hashes, the tracked diff, untracked source bytes and the original
ledger under `data/checks/milestone4/review/`. In particular,
`source_checkpoint.json` identifies all 76 source/record files, and the reviewed
`tests/test_training.py` SHA256 is
`49214ea513823dd6865e79350d6f18104a58f03d9dd28048cc4efc9143f48315`.
The saved source/run checkpoints above remain the initial implementation history;
this review record does not relabel later corrections as executed training source.

**Outcome: needs one bounded correction pass.** The actual fits and educational
path are supported. Two concrete contract defects below require correction;
neither invalidates the existing losses, checkpoints, replay or calibration.
The coordinator's disposition and any first correction remain pending. A reserve
real-data fit is not justified by these findings; focused fixtures and unchanged
evidence can verify the corrections.

| Finding | Evidence and consequence | Recommended correction |
| --- | --- | --- |
| **R1 — P2: incomplete preparation allowance enforcement** | `scripts/helpers/training_budget_helper.py:133` computes aggregate preparation remaining without `teaching_preparation_seconds`, although `update_fit` counts it. An isolated ledger with 2,699 s teaching use and zero fit preparation has 1 s aggregate remaining, but `remaining_seconds(0, "preparation")` returns 900 s and `_guard_time(..., next_allowance=60)` permits the next phase. `scripts/helpers/training_run_helper.py:40` also records teaching inspection time without checking the cap: a simulated 2 s inspection returns successfully with 2,701 s spent. The public docstring at `scripts/training.py:250` incorrectly says it writes no outputs, although it updates the durable ledger. Actual use remains only 31.085 s; no real cap breach was observed. | Include teaching use in aggregate remaining/preflight checks; apply the same bounded accounting to teaching inspection, preserve actual failed/incomplete use, and disclose its ledger side effect. Add focused near-exhaustion/inspection fixtures without using a real fit or resetting the ledger. |
| **R2 — P3: unsupported documented boolean loss target** | `scripts/training.py:16` advertises boolean-or-float union targets. A synthetic CPU call with boolean target and validity raises `NotImplementedError` inside BCE. The actual dataset converts targets to float32, so both existing fits use valid inputs. The misleading contract is also visible in notebook 05's faithful excerpt. | State and validate the actual floating-target contract, or explicitly convert supported boolean targets before BCE. Keep the notebook excerpt faithful and verify the chosen public contract with a synthetic tensor. No data/reference/method change or real-data fit is needed. |

`contract_probes.py` / `contract_probes.json` reproduce both findings using CPU
synthetic tensors, mocked metadata and an isolated fixture ledger. No real images
or optimizer were used and the package ledger stayed byte-identical.
`contract_docstrings.json` independently verifies the exact source-docstring
claims after normalizing whitespace; the earlier raw compiled-docstring newline
substring probe is explicitly not used as evidence. The first sandbox-native
import failed with `bad err=11 in Xbyak::Error`; the same scoped diagnostic passed
with the existing interpreter outside that native-library sandbox. This is a
review execution-environment limitation, not a training defect.

### Criteria assessment and validation

| Criterion | Independent assessment |
| --- | --- |
| C1 | Supported, subject to R2's small contract correction. All three notebooks expose canonical readable source with substantive annotations, prerequisites and actual outputs. Notebook 04 directly instantiates/calls the real blocks/model and inspects tensors/registration; 05 exposes losses, the complete optimizer/validation step and state operations; 06 exposes manual logging, search, histories and actual model retrieval. This satisfies the two learning goals beyond opaque runner calls. |
| C2 | Supported. The entire small architecture is one independent importable file; four registered encoder/decoder levels, skip concatenation, padding/cropping and observed tensor geometry agree. |
| C3 | Supported. Roles/source links, original/variant multiplicities, run-owned sample hashes and copied reference hashes agree. Union reduction and false-padding exclusion are supported by the read code and unchanged focused fixtures. No selected source is in the frozen test set. |
| C4 | Supported within the declared technical boundary. The tiny fixed-set loss decreases from 0.7425389091 to 0.6459871133; histories support all 84 finite-gradient, changed-head updates and 46 changed state tensors per fit. Final semantic Dice/IoU are zero. Independent readback confirms all six selected full-resolution probability maps are below 0.5. This demonstrates limited technical learning, without useful segmentation or instance quality. |
| C5 | Supported. Best/last selection and strict tie behavior are explicit; the selected epoch matches the minimum recorded validation loss. Exact checkpoint copies and existing separate fresh-MPS-process state/probability replays match, with maximum error 0.0 under the predeclared tolerances. No independent retraining or exact resume is inferred. |
| C6 | Supported. Independent read-only SQLite inspection confirms exactly two FINISHED runs and loss/Dice histories matching run files; tracked source/checkpoint bytes match their owners. Fresh notebook retrieval/reconstruction and the parent's successful rendered UI inspection in `ui-check.json` are reused. The initial failed worker UI attempt remains distinct history; the reviewer did not repeat the UI and claims no local screenshots. |
| C7 | Actual cost/calibration evidence is supported; R1 affects cap enforcement near exhaustion. Exactly two fits, 12.235 s training and 31.085 s total preparation including teaching were used. Timing/memory caveats and later-epoch estimates are appropriately qualified. No final schedule was selected. |
| C8 | Supported. All 607 original files, both 72/19-file protected baselines, source/execution identities and data ignores independently pass. The existing Ruff/39-test report covers 43 current file identities, including tests, and is reused. Ordered fresh 04/05/06 evidence passes 5/6/4 cells; unchanged fresh 02/MPS/reference evidence is reused. README distinguishes producing fits from readback and preserved output paths. |
| C9 | This single review is recorded. Coordinator disposition and the authorized first correction are pending; no second review or repair loop is assigned. |

New review evidence stays under `data/checks/milestone4/review/` and therefore
counts toward the existing storage budget. `artifact_audit.json` records the
independent hash/schedule/sampling/SQLite/notebook checks; `probability_readback.json`
records actual saved float32 shapes/ranges and empty thresholded predictions.
Producing commands were `python3 data/checks/milestone4/review/audit_evidence.py`
and `.venv/bin/python -m data.checks.milestone4.review.contract_probes` (the latter
required scoped native sandbox escalation). No dependency or interpreter changed.
The preserved ledger still has two fits and the third remains reserved. The
review's storage snapshot includes its own output files plus previously replaced
checkpoint bytes; no earlier evidence was overwritten or deleted.

Review limits: existing inference replays, full test/MPS/notebook executions,
augmentation replay and actual UI observations were reused after identity checks.
The reviewer did not retrain, re-execute notebooks, independently repeat numerical
training or reopen the UI. Useful segmentation quality, instance evaluation,
generalization and final training repeatability remain unestablished and outside
this package. These are explicit limitations or later work, not new acceptance
requirements. No other actionable implementation or result defect was found.

## Single first correction pass for R1 and R2 — 2026-12-28

The coordinator evaluated the actual independent review above, accepted both
findings as actionable within existing scope, and explicitly assigned the one
first correction pass to the implementation worker (`gpt-6.1-sol`, `xhigh`,
`lab-work` via the local file-loading fallback). This is the single correction
following the single completion review; no second formal review/correction loop,
real-data fit, notebook execution, UI session, dependency change or Git mutation
was performed. The third fit remains reserved. The reviewed source
`025ac860d69bd92d8d95815f4230c9ae585bdf79b21ea44c37153ad8da29299f`, raw review
findings/artifacts and original executed run/notebook checkpoints remain preserved
as history rather than relabeled as corrected-source executions.

**Disposition: R1 and R2 corrected and verified; C9 is complete.** The current
corrected production/notebook/environment identity is
`89156fcc0223e34a3bea105f27f1391e10bee31c413b9f782d22761c7043625f`.
The full current source snapshot and focused handoff evidence are under
`data/checks/milestone4/correction-r1-r2/`. HEAD remains
`5b09a321a4d9b5c3dbec9ad82f574d0ce666013b` on `codex/refactor/dev`.

### R1 — preparation allowance/accounting restoration

`training_budget_helper.py` now uses one fit-plus-teaching preparation calculation
for aggregate cap checks, remaining allowance and preflight. With 2,699 seconds
of teaching preparation and zero fit preparation, `remaining_seconds(...,
"preparation")` correctly returns **1 second**, so the existing 60-second
next-phase guard rejects. Fit preparation and teaching inspection also require
that declared 60-second reserve **before starting work**. This changes neither
the 2,700-second aggregate cap nor the timing definition/actual saved use.

`training_run_helper.inspect_data` records actual elapsed inspection time in
`finally`, including source/metadata failures. If an unexpectedly long operation
breaches the aggregate cap, its actual time is durably saved before RuntimeError
propagates; it never returns apparent success over budget. Insufficient known
allowance rejects before source access/clock start. The public
`inspect_training_data` docstring and notebook prose now disclose the durable
ledger update, input-status refresh, prerequisites, 60-second preflight reserve
and errors. Original inputs, references and partitions are still read/preserved.

Four isolated ledger/metadata tests establish the affected behavior without
using the real package ledger or loading real images:

- 2,699 seconds teaching use returns 1 second aggregate remaining and blocks
  the next 60-second fit phase; training allowance is unchanged.
- Teaching and fit preflight reject at 2,699/2,700/2,701 seconds before source
  access or clock start, preserving those isolated ledger bytes.
- With 70 seconds remaining, a mocked 2-second inspection succeeds and records
  2 seconds, leaving 68; a later 3-second source failure propagates and remains
  counted in the same fixture ledger.
- With 61 seconds remaining, an unexpected mocked 62-second inspection persists
  2,701 cumulative seconds and then rejects the overrun honestly.

### R2 — accurate floating-target contract

The loss docstring now requires matching floating union targets and explicitly
states that the dataset converts the boolean union to float32 before BCE.
The same explanation and faithful canonical function excerpt are updated in
notebook 05. The existing dataset fixture additionally asserts float32 target
dtype. **No loss calculation, reduction, smoothing, threshold, data or model
method changed**: AST comparison proves the executable loss body and all other
public training operations remain identical to the reviewed implementation.
Boolean tensors are documented as unsupported instead of being silently coerced.

### Affected verification and reused evidence

Fresh Ruff lint/format and all **43** brief fixture tests passed (the original
39 plus the four budget tests). Exact commands, return codes, captured output
and matching source/test fingerprints are in
`correction-r1-r2/implementation_checks.json`. The producing command was:

```sh
UV_CACHE_DIR="$PWD/.uv-cache" MLFLOW_DISABLE_AGENT_HINT=1 uv run --locked python -c 'from scripts.helpers.test_helper import run_implementation_checks; print(run_implementation_checks(output_dir="data/checks/milestone4/correction-r1-r2"))'
```

Native PyTorch fixture imports used the existing scoped sandbox escalation;
this ran no real-data optimizer step. Existing synthetic update/checkpoint
fixtures are part of the brief suite, not a new experiment or fit.

`verify_correction.py` / `handoff-consistency.json` verify:

- All **181** previously saved milestone-4 run/store/check/review files remain
  byte-identical; only truthful storage accounting may change in the real ledger.
  Both 72/19-file protected baselines still match.
- Exactly four production/notebook files differ from reviewed source:
  `scripts/helpers/training_budget_helper.py`,
  `scripts/helpers/training_run_helper.py`, `scripts/training.py` and the
  Markdown/metadata of `05_training.ipynb`. `tests/test_training.py` adds the
  focused fixtures/float32 assertion. README/LAB/this plan record current status.
- All six notebook-05 executable cells are byte-identical. Its 16 total learning
  excerpts across 04–06 remain faithful, all source notebooks unexecuted, and
  unchanged executable model/loss/update/validation/checkpoint/tracking/fit-loop
  behavior supports reuse of the original evidence. No notebook was rerun merely
  to refresh aggregate source hashes.
- Original model/MPS/real-fit/calibration/checkpoint/probability/UI evidence remains
  explicitly scoped to reviewed source `025ac860...`, not the corrected source.
  The corrected guard/doc paths are supported by the fresh fixtures and static
  executable/source comparisons, not a claimed corrected-source training run.
- Real ledger time/fit fields are identical: **2/3 fits**, **12.2351312907 s training**,
  **31.0852711252 s preparation including teaching**. The third fit is untouched;
  aggregate time remaining is still 1,787.7648687093 / 2,668.9147288748 seconds
  (training/preparation), subject to 600/900-second per-fit caps.

The consistency command was:

```sh
uv run --locked python -m data.checks.milestone4.correction-r1-r2.verify_correction
```

Only correction/check evidence adds storage (about 0.47 GiB cumulative including
superseded checkpoint bytes; exact final use is in the ledger/handoff report),
well within 10 GiB. No earlier evidence was removed to recover allowance.
These are routine restorations of the agreed cap and accurate API documentation,
with no material data/reference/method/interface restructuring; no numbered
material-change addendum is required. The initial implementation and reviewed
checkpoints are nevertheless preserved explicitly above.

No actionable review finding remains unresolved. Existing scientific limitations
remain: zero thresholded semantic quality, no instance score or fixed-test
performance, no final schedule, independent retraining or exact-resume claim;
runtime/memory estimates retain their stated limits. The UI screenshots remain
in the parent tool transcript, not saved local files. The single review and
conditional correction complete the implementation boundary. The user's
subsequent publication assignment authorizes only the milestone-4 commit/push to
`codex/refactor/dev`, with no PR or merge. Later scientific work remains a separate
assignment.

## Supporting primary references

- [PyTorch: Build the Neural Network](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html) — module composition, `__init__`, `forward`, registered parameters, and devices.
- [PyTorch: Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) — explicit autograd/optimizer steps and validation modes.
- [PyTorch: Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) — model/optimizer state dictionaries and checkpoint reconstruction.
- [MLflow: Python Tracking API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html) — explicit run, parameter, metric, artifact, and query operations; verify the installed version later.
- [MLflow: Tracking with a Local Database](https://mlflow.org/docs/latest/ml/tracking/tutorials/local-database/) — SQLite tracking and an on-demand UI.
