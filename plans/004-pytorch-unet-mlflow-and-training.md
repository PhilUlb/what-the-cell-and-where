# 004 — Learn PyTorch and MLflow through U-Net training

Status: **planned; implementation and training are not authorized by this
planning assignment**. This package covers milestone 4. Milestones 1–3 are
complete. Instance separation/evaluation, longer baseline/CV fits, and final
training reproduction remain milestones 5–7.

## Origin and intended outcome

The user accepted the four recommendations discussed after milestone 3:
foreground-only supervision, originals plus one mildly augmented variant per
training image, original-resolution whole-image inputs, and at most three short
fits/30 training minutes/10 GiB of new run artifacts. The user then emphasized two
learning goals: understanding architecture implementation and training in PyTorch,
and understanding effective use and value of MLflow. The user already knows U-Net
conceptually. This assignment requests the saved plan only, without implementation,
environment setup, or training.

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

## Ordered work for a later implementation assignment

- [ ] Reconcile current sources, protected inputs/splits, previous evidence,
  environment, and limits. Verify milestone-3 handoff. Check MLflow compatibility
  and add only needed dependencies during authorized implementation.
- [ ] Implement the single-file model and notebook 04: annotated source,
  block/skip/shape walkthrough, parameter/device inspection, and importability
  independent of notebook execution. Explain architecture versus weights.
- [ ] Implement data/target/validity handling, explicit train/validation steps,
  checkpoints, and notebook 05's explanations. Add focused critical checks.
- [ ] Integrate explicit local MLflow logging and notebook 06. Establish run
  ownership, failure tracking, and source/environment linkage before real fits.
- [ ] Execute the tiny fit and calibration in fresh project processes/kernels
  within the ledger. Preserve subsets, observations, learning checks, timing,
  memory limitations, and extrapolation assumptions.
- [ ] Reload a saved checkpoint and replay probabilities in a separate fresh
  process on the recorded backend. Verify exact restored weights and predictions
  within a float32 tolerance declared before the check; report differences.
  Verify MLflow readback/retrieval and inspect the actual UI without another fit.
- [ ] Execute the three learning notebooks in cell order with explicit
  prerequisites, saving executed copies under `data/`. The training notebook's
  evidence execution supplies the planned fits; avoid repeating training for
  ceremony. Extend `02_tests.ipynb`/`scripts/testing.py` with relevant checks.
- [ ] Run Ruff lint/format and meaningful affected tests. Verify excerpt fidelity,
  English prose, protected files/splits, data ignores, and truthful noninteractive
  README reproduction commands. Keep source notebooks unexecuted.
- [ ] Record findings and limitations here and a concise checkpoint in `LAB.md`.
  Complete the single independent review and conditional first correction below.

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

- This assignment stops after saving the plan/updating the brief. Create no
  modules, notebooks, dependencies, tracking stores, or experiment outputs now.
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
  assignment includes no review or worker delegation.
- Preserve the reviewed checkpoint and distinguish correction evidence. Use a
  numbered addendum for a material later change, retaining this package ID.
  A correction does not trigger a second review/correction loop.
- Git mutations/publication require separate scoped authorization. Earlier
  milestone-3 publication authorization does not extend here. If later authorized,
  use `codex/refactor/dev` toward `codex/refactor/integrate`; preserve `main` and
  `archive/`.

## Planning checkpoint and future evidence

The four user-confirmed recommendations and two learning goals are recorded.
The three-notebook structure, single-file model with directly displayed canonical
source, numeric defaults, subset sizes, and preparation cap are agent-selected
design decisions implementing that scope. No experimental result, measured model
performance, compatibility claim, or review is established by this plan. No
implementation or training has started.

Future locations, created only during authorized work when needed:
`data/runs/milestone4/<run_id>/`, `data/mlflow/`, and
`data/checks/milestone4/`. Record producing commands, source snapshots, run IDs,
actual budget use, and findings here when they exist. At completion record the
reviewed source/evidence, findings/disposition, correction performed or skipped
and why, affected validation, and unresolved limitations.

## Supporting primary references

- [PyTorch: Build the Neural Network](https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html) — module composition, `__init__`, `forward`, registered parameters, and devices.
- [PyTorch: Optimizing Model Parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) — explicit autograd/optimizer steps and validation modes.
- [PyTorch: Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) — model/optimizer state dictionaries and checkpoint reconstruction.
- [MLflow: Python Tracking API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.html) — explicit run, parameter, metric, artifact, and query operations; verify the installed version later.
- [MLflow: Tracking with a Local Database](https://mlflow.org/docs/latest/ml/tracking/tutorials/local-database/) — SQLite tracking and an on-demand UI.
