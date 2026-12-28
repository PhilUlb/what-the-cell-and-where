# 003 — Configurable data augmentation

Status: initial implementation complete; the explicitly assigned subsequent
[implementation/result review](#implementation-and-result-review--2026-12-28)
identified one bounded preflight defect, corrected and verified in the
[single first correction pass](#first-correction-pass-for-r1--2026-12-28).
This package covers **milestone 3**, immediately
after data preparation and before U-Net implementation, MLflow, and training in
milestone 4. The user's ordering correction supersedes the initial plan published
in PR #6; package ID 003 is preserved. No milestone-4 training plan exists yet.

## Origin, goal, and boundary

The user requested a dedicated augmentation milestone covering all transformations
discussed in chat, their checks, and a notebook for visual inspection. They also
requested configurable selection by later training runs, fresh generation and
storage within each run, no cache, and no exhaustive collection of combinations.
The user explicitly deferred selection of the first training augmentation recipe
and subsequently clarified that all augmentation capability must be implemented
before work on the U-Net, MLflow, or training. There is no unaugmented training
stage. This plan therefore has no dependency on a trainer or experiment tracker.
The initial assignment authorized planning/documentation and its publication only.
The user subsequently explicitly assigned this corrected package's implementation,
all augmentations/checks/notebook, and commit/push/PR/merge. Execution stops at
milestone 3; no model, MLflow, or later training work is assigned.

Provide a small, composable augmentation capability that transforms images and
their deduplicated instance references correctly and can be selected in the
future training configuration through a standalone public API. Keep originals,
fixed test membership, and full-image evaluation unchanged. Separate instance masks remain the reference
even if a model uses their foreground union as a training target; that model-target
choice is not settled by this augmentation plan.

Include operation implementations, configuration validation, seeded generation,
finite run-local image/mask materialization and replay, focused checks, an
interactive visual notebook, and a documented standalone output contract for the
later training data path. Actual trainer/MLflow integration belongs to milestone 4.
No U-Net implementation, MLflow setup, optimizer steps, training comparisons,
instance-separation algorithm, competition-metric implementation, first-training recipe selection, exhaustive
augmentation search, cross-run cache/reuse, or tiled full-image inference belongs
to this package. The latter is not required merely because training supports crops.

Expected executing-agent work for eventual implementation: approximately
**6–10 hours**, assuming the completed milestone-2 interfaces can be reused and
the locked environment supports the selected operations. This is agent
work, not training runtime. No model-training budget is requested here. Verify
only a small documented example set rather than materializing the full dataset.

## Prerequisites and existing evidence

- Milestones 1 and 2 are complete. Reuse the current annotation reader, separate
  mask decoder, saved split loader, provenance helpers, and notebook executor.
- This milestone is not implemented at planning time. U-Net, training, and MLflow
  do not exist yet and are not prerequisites. Implement ordinary functions for
  configuration, joint transformation, and run-local output; milestone 4 will
  consume them rather than duplicating augmentation inside a trainer.
- Original input identity is
  `c51ee5e12fd963f7b53f4369707a2b90ff05315256379fe818896371c3600e38`.
  The current derived reference has 73,470 instances after 115 exact image-local
  duplicates are removed. Original files and the established manifest are intact.
- Partial overlaps remain in 553 images. A single exclusive integer label map
  cannot faithfully represent these references; keep separate instance masks or
  an equivalent overlap-preserving encoding, linked to retained source CSV rows.
- The saved baseline contains 411 train / 98 validation / 97 fixed test images.
  Grouping is exact full `sample_id`; all derivatives inherit source membership
  in the selected baseline/CV/final context. Do not regenerate assignments merely
  because augmentation implementation changes the current source identity.
- Existing Python/uv and notebook rules apply. Add dependencies only during
  authorized implementation for an actual operation need, after checking the
  current pinned interpreter/lockfile and environment overrides. Prefer existing
  libraries; do not build a generic transformation/plugin framework.

## Required operation set

Every listed operation must be independently selectable, parameterized, checked,
and visualized. Several may be composed in an explicitly recorded order.

| Operation | Planned behavior and checks |
| --- | --- |
| Horizontal and vertical flips | Independently selectable; transform pixels and all masks identically. Check exact alignment and inverse restoration. |
| Right-angle rotation | Support 90/180/270 degrees without interpolation. Preserve all pixels; swap width/height where appropriate. |
| Brightness | Bounded intensity change on the image only; preserve masks exactly and handle the recorded image value range. |
| Contrast | Bounded image-only contrast variation with explicit reference convention, clipping, and unchanged masks. |
| Gamma | Positive, bounded gamma on the documented image range; unchanged masks and finite outputs. |
| Gaussian noise | Record distribution/strength and random draws or replay seed; image only, with explicit value-range handling. |
| Mild Gaussian blur | Record kernel/sigma and boundary convention; image only. Visual checks must expose loss of fine boundary detail. |
| Scaling | Apply the same spatial mapping to image/masks, record scale and output geometry, and handle any padding or clipping explicitly. |
| Elastic deformation | Use one shared deformation field for image/all masks; record enough state to replay it. Bound displacement/smoothness and inspect morphology. |
| Cropping | Apply one recorded rectangle to image/all masks. Retain every nonempty visible instance fragment with its source identity; record truncation and empty-mask removal. |

These are capabilities, not claims of improved accuracy or a selected training
recipe. Parameter bounds for safe technical examples are implementation choices
to document, not validated biological invariances or final training strengths.
Arbitrary-angle rotation and additional augmentation families are not required.

## Configuration and run-storage contract

Use a plain ordered standalone configuration that later training can embed. It
contains the selected operation names, enabled flags/probabilities, parameter
values or bounded distributions, augmentation seed, and a finite number of
variants per source image. Record the policy for retaining originals and sampling
original/augmented examples when a later training recipe is selected. Reject
unknown operations, invalid ranges, unbounded generation, and incompatible shapes
before writing outputs. An empty selection provides an identity reference for
checks and visual comparison. Later training must use an enabled augmentation
recipe; the identity option does not establish an unaugmented training baseline.
Individual operations remain independently optional, and later recipes may retain
original examples alongside augmented variants according to their sampling policy.

Operation order matters: a crop before an elastic deformation is a different
recipe from the reverse order. Derive draws reproducibly from stable source and
variant identifiers and the recorded seed, rather than notebook/widget state or
incidental iteration/worker order. Save actual applied/skipped operations and
realized parameters. For noise/deformation, preserve the replay state needed by
the selected implementation; document the environment boundary of exact replay.

As the concrete implementation convention, materialize the finite selected
training variants once at run preparation, then use them within that same run.
Do not silently regenerate and save another dataset every epoch. Each new run
generates its own outputs even when recipe and seed match a previous run. A
directory's existence is not permission to load another run's augmented data.
Later per-epoch resampling or cross-run reuse requires a separate decision.

Accept an explicit run directory without depending on MLflow or a training
runner. Diagnostic runs can use `data/runs/<run_id>/`; later training supplies
its own run directory to the same API. The intended logical layout is:

```text
data/runs/<run_id>/augmentation/
  configuration.json
  manifest.json
  checks.json
  samples/                 # only generated image/instance-mask pairs
  previews/                # selected diagnostic views, not every combination
```

Choose the concrete lossless image/mask encoding during implementation, preserving
recorded pixel precision and overlapping instances. The manifest identifies input,
annotation policy, immutable split/context, actual executed source/environment,
seed, generated sample IDs, source image/group/role/retained CSV rows, output
geometry, realized transforms, truncations/removals, paths, and content checksums.
Keep the manifest usable by later MLflow logging without implementing that
logging or duplicating full datasets here. A preview uses its own clearly marked
diagnostic run directory and never silently becomes a training dataset.

Before generating, report the requested finite output count and estimated storage;
check actual count/bytes afterwards. Later experiment assignments must bound their
variant count and storage. No shared cache, lookup of equivalent previous runs,
Cartesian-product enumeration, automatic data deletion, or global variant store
is included. Runs with the same recipe/seed may have equal content identities
while still owning independently generated files and distinct run identities.
Preserve conflicting existing outputs and fail instead of overwriting them.

## Annotation, geometry, and split rules

- Apply identical geometric draws to image and every separate instance mask.
  Use suitable image interpolation and nearest-neighbor sampling for discrete
  masks where resampling is needed; retain binary masks without interpolated IDs.
  Intensity operations must leave masks byte-identical.
- Keep each retained original source-row identity through transformation, including
  when its visible fragment becomes disconnected. Do not label its pieces as new
  biological cells, merge overlapping instances, or deduplicate transformed masks
  merely because resampling makes them coincide. Report such degeneration.
- A crop retains all visible foreground fragments, including small ones. Remove
  only masks with no remaining pixels, recording why; never turn a visible cell
  fragment into a negative/background target by dropping its annotation. The
  policy also applies to clipping caused by scaling or later composition steps.
- Record original versus newly introduced crop/clip borders and per-step affected
  instances. Padding must have an explicit image fill and target/loss-validity
  convention recorded in the standalone output contract for later training; do
  not invent biological labels for synthetic padding. Scaling/deformation need
  not conserve mask area.
- Record crop size, native shape after rotation, scaling output canvas, and any
  validity mask in the standalone output contract. Model/batch padding and loss
  handling are integrated in milestone 4; do not implement a speculative data
  loader or silently resize all images to a square here.
- Only a context's training members become augmented training inputs. Validation
  and test predictions are evaluated at the agreed original full-image geometry.
  Notebook inspection may use development images; fixed test images stay excluded
  from previews, parameter choice, and augmentation diagnostics. No derivatives
  cross an image/group/fold/role boundary.

## Implementation and interface

- `03_data_augmentation.ipynb`: English narrative, configuration/seed/source-image
  choices, calls, and displays only. Provide image selection, operation selection,
  meaningful parameter controls, seed/regeneration control, and overlay opacity.
  Show original and transformed image/masks side by side, source-instance colors,
  output dimensions, applied parameters, and truncated/removed-instance counts.
  Support one-operation inspection and a selected ordered composition, with a
  finite saved gallery available when live widgets are unavailable headlessly.
- `scripts/data_augmentation.py`: notebook-facing public entry points for example
  generation, configuration validation/materialization, visualization, and fresh
  notebook execution, with substantive docstrings. The public calls are
  `validate_augmentation_configuration`, `augment_instances`, `augmentation_options`,
  `materialize_augmentations`, `load_augmented_sample`, `verify_augmentation_run`,
  `generate_augmentation_examples`, `augmentation_gallery`,
  `create_augmentation_viewer`, and `execute_augmentation_notebook`.
- `scripts/helpers/augmentation_helper.py`: configuration and joint seeded transforms.
  Actual run storage/reference/replay contracts are grouped in
  `augmentation_storage_helper.py`; comparison rendering, gallery exports and live
  controls are in `augmentation_visualization_helper.py`. These are current
  responsibilities, not extension scaffolding. Existing general helpers are reused.
- Document the public input/output contract for later training: source membership,
  configuration, run directory, output images/instance masks, shape/dtype, validity,
  and provenance. Milestone 4 integrates this same API into the training module
  and MLflow. Do not create a training module or trainer adapter in this package.
- `tests/test_data_augmentation.py` and the existing testing public module/notebook:
  ordinary tests remain under `tests/`; expose actual results via `02_tests.ipynb`.
- Update source-provenance collection for the new notebook and implementation,
  and update README reproduction commands and this plan/`LAB.md` with evidence.
  Do not overwrite or misrepresent the earlier unchanged verification checkpoints.

## Implementation steps

- [x] **1. Reconcile prerequisites.** Inspect milestone 2's delivered interfaces,
  current records, original/reference identities, saved splits, existing outputs,
  environment overrides, and library compatibility. Define the smallest standalone
  API and bounded example-generation/storage parameters without requiring training.
- [x] **2. Implement configuration and operation semantics.** Provide all required
  operations, the empty-selection path, ordered seeded composition, valid ranges,
  image/mask alignment, crop/clip/overlap policy, and explicit output-shape rules.
- [x] **3. Implement finite run-local materialization and replay.** Generate only
  requested variants, save actual pairs and full provenance, reject conflicts,
  record counts/bytes, and independently regenerate selected examples without
  reading another run's augmented files.
- [x] **4. Verify the standalone handoff contract.** Read back materialized
  images/masks, shapes/dtypes, validity and provenance, and test the identity path.
  Document how milestone 4 will consume the API without implementing its model,
  data loader, training configuration, or MLflow integration.
- [x] **5. Provide visual inspection.** Implement the dedicated notebook and its
  controls, single-operation gallery, and selected compositions on a small saved
  development example set covering all three cell types. Include boundary cases.
- [x] **6. Verify and record.** Run focused tests and Ruff; verify replay in fresh
  processes, execute the notebook in order in a fresh Lab kernel, inspect live
  controls, save separate executed evidence under its diagnostic run, and document
  the actual noninteractive command, outcomes, and limitations.

## Completion criteria and meaningful checks

| ID | Required evidence |
| --- | --- |
| C1 | Every operation listed above is independently configurable and visualized; selected ordered combinations and the empty selection work. Unsupported/invalid/unbounded requests fail explicitly. |
| C2 | Asymmetric synthetic landmark/mask fixtures falsify misalignment, wrong rotation/crop coordinates, or image-only geometry. Flip/rotation inverses restore exact pixels; intensity-only operations preserve masks. |
| C3 | Crop/scale/deformation fixtures cover overlapping instances, an edge-crossing cell, a disappearing cell, small/disconnected visible fragments, and padding. Source-row identity and overlap representation survive; only empty masks are removed and logged. |
| C4 | A fixed small real-data set covers all three cell types and every operation, plus a few chosen compositions. Saved overlays and live controls expose alignment, truncation, and morphology; visual plausibility is not claimed as biological validation or model-quality evidence. |
| C5 | Fresh-process regeneration with the same configuration/draws reproduces the selected saved examples within a declared justified numerical contract. Exact discrete-mask/ID replay is checked; any image tolerance is explicit. Changed seeds produce variation for suitable stochastic examples. Replay uses a distinct new directory and no previous augmented files. |
| C6 | Each diagnostic run owns only its requested finite samples with actual image/mask files, manifest, resolved configuration, replay state, and checksums. Counts/bytes and preservation/conflict checks pass; no shared cache or exhaustive combination materialization exists. |
| C7 | The standalone API accepts operation selection/disablement and an explicit run directory. Saved images/masks, shapes/dtypes, validity and provenance can be read back without a model, trainer, or MLflow. Baseline/CV/final source membership is inherited; no validation/test derivative is designated as training or evaluation data. The documented handoff supports milestone 4's later integration. |
| C8 | The dedicated notebook executes in order in a fresh project kernel; a separate executed copy and source/environment identity are saved under `data/`. The source has no implementation definitions. Widget behavior is checked separately from headless execution. README gives a verified noninteractive command. |
| C9 | Relevant Ruff/tests pass, the data root remains ignored, and originals/manifest/frozen test membership remain unchanged. The brief/plan report actual evidence and limitations without claiming an augmentation benefit or choosing the first training recipe. |

Use standard-library tests and existing tools where sufficient. Do not exhaustively
test every combination or pursue coverage quotas. Deterministic fixtures and a
few order-sensitive compositions are more useful than many random previews.

## Stop conditions and handoff

- Do not start the U-Net, MLflow, or training as a dependency workaround. A missing
  trainer is expected; this milestone must be independently complete before
  milestone 4 begins.
- If original/reference/split identities differ, preserve existing evidence and
  diagnose the mismatch; do not regenerate a new reference to obtain a pass.
- If an operation cannot preserve annotation identity/alignment or bounded replay,
  report it as incomplete. Do not silently drop a required operation, turn visible
  fragments into background, or substitute a different annotation policy.
- Resolve a concrete compatibility/storage/UI blocker in a focused pass of at
  most roughly 30 minutes of agent work within the estimate, then report an
  unresolved blocker before extending scope, changing interpreter, or increasing
  the generation budget. Saved previews do not alone prove live widget behavior.
- Stop after verified augmentation capability or a supported pending/blocked
  checkpoint. Training recipe selection, quality comparisons, cross-run reuse,
  trainer/MLflow integration, tiled inference, and milestones 4–7 require their
  own assignment. No training run without augmentation is introduced by this plan.

## Planning outcome, evidence, and deferred choices

Planning inspected `LAB.md`, plans 001/002, current production helpers, dependency
metadata, ignore rules, and repository status. Existing annotation helpers retain
source rows and separate overlapping masks; immutable saved splits can be loaded
without recreating memberships. These are integration foundations, not evidence
that augmentation or training works. No dependencies, production/test code,
notebooks, or data were created or executed for this plan.

The roadmap rescope is recorded in `LAB.md`; forward milestone references in the
completed plans are aligned without rewriting their reviewed outcomes. The first
training recipe, strengths/probabilities, variant count, original/augmented
sampling, experiment-wide storage budget, and any cross-run reuse remain deferred.
No numerical quality improvement is an acceptance requirement for this package.
The initial planning revision published through
[PR #6](https://github.com/PhilUlb/what-the-cell-and-where/pull/6) passed
documentation verification for 20 local links/heading anchors, the seven
milestone numbers and their new mapping, the complete operation list, planned-only
status, preservation of earlier implementation/review checkpoints, and the
four-document change boundary. The checks used this Lab's `.venv` interpreter;
whitespace checks also passed. No augmentation execution results, model checks,
or additional review were produced; unchanged experiments were not rerun.

### Ordering correction before implementation

The user clarified after PR #6 that augmentation must be milestone 3 and complete
before the U-Net, MLflow, and any training work in milestone 4. The initial plan's
dependency on existing training infrastructure was therefore incorrect. This
revision keeps package ID 003 and the operation/storage/reference contracts,
renames the planned notebook to `03_data_augmentation.ipynb`, and replaces training
integration checks with a standalone public API and saved-output checks. Actual
training/MLflow integration moves to milestone 4, whose training runs must use an
augmentation recipe. Identity examples remain useful for checks and visualization.
The first training recipe remains deferred; no implementation has begun.
Documentation checks for this corrected state passed: 20 local links/anchors,
the new milestone ordering, standalone prerequisites, the planned notebook name,
unchanged operation set and historical checkpoints, and a three-document-only
change scope. No augmentation or training execution was required.

## Implementation outcome and evidence

Execution completed on 2026-12-28 under the user's explicit implementation and
publication assignment. All C1–C9 criteria have supporting evidence below; no
training recipe, U-Net, trainer, MLflow setup, or model-quality comparison was added.

- **C1–C3:** all eleven operations are implemented with ordered configuration,
  bounded parameters/probabilities, identity/disablement, source-keyed PCG64 draws,
  separate overlapping boolean masks, stable int64 CSV-row identities, exact
  crop/scale clipping reports, empty-only mask removal and invalid-padding masks.
  Scaling uses bilinear pixels/nearest masks and optional centered original canvas;
  elastic deformation uses one bicubic coarse field per axis, boundary taper,
  coordinate clamping and shared image/mask sampling. Intensity outputs are float32
  clipped to [0,1]. Geometry may change area/topology; coincident resampled masks
  are reported and remain separate. The 16 new tests include independent asymmetric
  coordinates, inverse rotations/flips, overlap/disconnected fragments, empty masks,
  padding, equations/impulse blur, RNG independence, bounds, and every-operation
  lossless storage roundtrips.
- **C4/C8:** `03_data_augmentation.ipynb` ran all seven code cells in order in a
  fresh `what-the-cell-uv` kernel. Actual selected baseline-training originals are
  `c362cb822d6b` (cort, 31 instances), `ebaa75979438` (astro, 77), and
  `f25af915d4e8` (shsy5y, 349). Twelve individual/identity recipes plus two selected
  crop/elastic orders produce 42 pairs. Executed notebook/source report, standalone
  HTML gallery, 42 PNG comparisons and realized traces are under
  `data/runs/milestone3-verified/`. Saved rotation/crop/elastic comparisons were
  visually inspected across all types. A live JupyterLab check on the same public
  viewer verified crop output changing from 390x528/22 cells to 260x528/16 cells,
  image/operation choice, parameter controls, visible seed increment and changed
  noise draws, opacity 0/1, invalid-JSON rejection/recovery and selected
  scale/flip/gamma composition. Astro overlays retained 77 separate cells and
  displayed 101,764 invalid-padding pixels with stable colors and alignment.
  `data/checks/milestone3/live-ui.json` and `live-widget-check.executed.ipynb`
  preserve observations and the actual UI harness. The temporary localhost server
  was stopped and its temporary root notebook moved to the evidence directory.
- **C5/C6:** `verify_augmentation_run` ran in a separate fresh Python process and
  regenerated all 42 pairs directly from originals under
  `data/runs/milestone3-independent-replay/`, with no previous augmented files as
  generation inputs. Typed float32 pixels, logical boolean masks/validity, IDs,
  draws and content identity match exactly; no tolerance was needed. Sample files
  total **25,187,163 bytes** in each run, against a printed conservative
  uncompressed estimate of 381,795,760 bytes and a 1 GiB sample budget. The main
  executed run including gallery/PNG/notebook copies totals 126,985,669 bytes.
  There is no shared cache or combination enumeration. Conflict, budget and
  tampering tests passed. Replay evidence is
  `data/checks/milestone3/fresh-replay.json` and the replay run's comparison JSON.
- **C7:** actual public materialization/readback/reference verification passed for
  the baseline context, CV fold 1, and full-development final-training context.
  Saved 468x634 examples retain source group/role, IDs, dtypes and validity. Evidence:
  `data/checks/milestone3/handoff-contexts.json` and
  `data/runs/milestone3-handoff-{baseline,cv3,final}/`. No optimizer step was taken.
- **C9:** the updated `02_tests.ipynb` ran seven cells in a separate fresh kernel,
  including actual MPS arithmetic, Ruff lint/format, all **31** tests, full
  original-byte/derived-reference/split replay, and saved augmentation checks.
  Current check/execution reports are under `data/checks/`; earlier top-level
  check evidence was copied to `data/checks/milestone3/pre-augmentation-checks/`
  before refresh. Nineteen protected manifest/CSV/reference/assignment files match
  `preservation_baseline.json`; original PNGs also pass full manifest verification.
  No dependencies or interpreter/lockfile changed; raw data, test membership and
  `archive/` are preserved and data remains ignored/untracked. The preparation
  notebook/source behavior is unchanged; its valid earlier evidence is reused.

Initial implementation source identity:
`56a47909cf7e2b72596f39707d37ab86135d62f084c5316bd1fa552b184f4db7`.
Diagnostic/replay content identity:
`dab725c2d57a4739d39abd8342b99149dcd31537b466dbd3b58d897f1867096e`.
The saved source snapshot covers all three user-facing source notebooks, all
production/helpers, the Python pin and dependency files, including uncommitted
implementation at execution time. Input and split identities remain those of the
existing prepared data; no splits were regenerated.

The first real-data attempt correctly failed its storage identity check because
Pillow's resized boolean masks can represent true with byte 255, while unpacking
uses byte 1. Logical masks were equal but the original raw-byte hash differed.
The correction normalizes resized booleans and hashes boolean logical bits, with
an every-operation save/load regression test. Failed run/evidence is preserved at
`data/runs/milestone3-verification/`; the fresh successful run and independent
replay above verify the correction. This is a fixed execution error, not a
negative augmentation-quality finding. No repeated identical failure was used as
a substitute for diagnosis.

The README documents the actual fresh-kernel/replay commands and standalone API.
Final integrity checks also passed for 33 local links/anchors, ten substantive
public docstrings, notebook-only prose/parameters/calls with one associated project
module each, unexecuted source notebooks, current execution/test fingerprints,
the 19-file preservation baseline, ignored/untracked data and unchanged environment,
archive and preparation source. Evidence: `data/checks/milestone3/final-integrity.json`.
The implementation command used for the successful notebook was:

```sh
UV_CACHE_DIR="$PWD/.uv-cache" uv run --locked python -c 'from scripts.data_augmentation import execute_augmentation_notebook; print(execute_augmentation_notebook(run_dir="data/runs/milestone3-verified"))'
```

The independent replay was:

```sh
uv run --locked python -c 'from scripts.data_augmentation import verify_augmentation_run; print(verify_augmentation_run("data/runs/milestone3-verified", replay_dir="data/runs/milestone3-independent-replay"))'
```

Those evidence directories now exist and are protected against overwrite; use
new run paths or the README's automatically unique notebook command for another
execution. Native project-kernel/MPS checks ran outside the restrictive agent
sandbox, consistent with the previously observed setup limitation. UI visual
checks do not establish biology or a benefit of any augmentation. Numerical
training repeatability remains untested. Stop here; milestone 4 is a possible
next assignment, with training augmentation selection and resource budgets open.

## Implementation and result review — 2026-12-28

This is the user's newly and explicitly assigned review of milestone 3, with a
conditional first correction pass and subsequent publication assigned to the
coordinator. It is separate from the historical documentation-only workflow-rule
edit. The reviewer used `lab-review` through the local file-loading fallback,
because native skill invocation was unavailable. Reviewer configuration:
`gpt-6.1-sol`, reasoning effort `xhigh`; no additional agents were used.

The reviewed repository checkpoint is
`e041ad643362e54d44a0a9108a73cfeb88d216c0` on `codex/refactor/dev`; the original
implementation commit is `e7cd4a7580b1d31a913711631f7279134395ec5f`
([PR #8](https://github.com/PhilUlb/what-the-cell-and-where/pull/8)). The actual
reviewed production/notebook source identity remains
`56a47909cf7e2b72596f39707d37ab86135d62f084c5316bd1fa552b184f4db7`.
The original 42-example and independent-replay checkpoints above are preserved,
including content identity
`dab725c2d57a4739d39abd8342b99149dcd31537b466dbd3b58d897f1867096e`.

Scope covered all C1–C9 criteria and their actual code, tests, notebooks and
saved artifacts: ordered/optional operations, parameter bounds and source-keyed
randomness; joint geometry and separate overlapping masks; fragment/ID/removal,
padding and boundary policies; finite run ownership, storage/preflight/conflicts;
source/reference checksums and replay; baseline/CV/final membership; standalone
readback; gallery/widgets; and English prose/module separation. No implementation
repair, dependency change, training, MLflow setup or Git mutation was performed
by the reviewer.

### Finding R1 — P2: centered scaling bypasses intermediate-geometry preflight

At `scripts/helpers/augmentation_storage_helper.py:164`, `estimate_storage`
considers a scale factor only when `keep_size` is false. The implementation always
allocates/checks the resized geometry before returning to the centered original
canvas; its existing guard is at
`scripts/helpers/augmentation_helper.py:138`. A request can therefore pass
preflight and create run-owned files before failing a predictable geometry limit.
This leaves an incomplete `augmentation/` directory, which the conflict rule
correctly preserves and rejects on retry. It violates the agreed requirement to
reject incompatible shapes before writing outputs; the default saved gallery
and replay remain valid.

Fresh public-API reproduction used existing baseline-training diagnostic image
`f25af915d4e8`, shape 520x704 and 349 retained instances, with
`{"operations": [{"name": "scale", "factor": 1.5, "keep_size": true}]}` and the
default 1 GiB sample budget. Preflight accepted one sample with an estimated
17,868,968 bytes. The intermediate 780x1056 masks require 287,464,320 elements,
exceeding the existing 268,435,456 limit. Execution raised
`ValueError: Resized geometry exceeds the bounded sample-size contract.` after
creating configuration, source snapshot and failure-check JSON files (607,172
bytes, no generated sample). Evidence and preserved failure output:
`data/checks/milestone3-review/scale-preflight.json` and
`data/checks/milestone3-review/scale-preflight/`.

Recommended bounded repair: apply the existing size limits to every reachable
intermediate scale geometry, including `keep_size=True`, during preflight before
creating the run directory. Keep the agreed parameter/geometry limits, methods,
data and run-preservation behavior. Add a focused regression showing that this
request fails before any output is created and that supported centered scaling
still succeeds. Do not remove the runtime guard or increase limits to make the
request pass. Reproduce with a new run path:

```sh
UV_CACHE_DIR="$PWD/.uv-cache" uv run --locked python -c 'from scripts.data_augmentation import materialize_augmentations; materialize_augmentations(["f25af915d4e8"], {"operations": [{"name": "scale", "factor": 1.5, "keep_size": True}]}, "data/checks/milestone3-review/new-scale-preflight", purpose="diagnostic")'
```

Disposition at review handoff: **actionable and pending**. One in-scope first
correction pass is recommended; the coordinator owns that decision and the
subsequent implementation/validation record. No correction is claimed here.

### Checks, supported outcome and limitations

- Fresh Ruff lint/format and all 31 existing tests passed. Exact commands, output
  and current source/test fingerprints are preserved in
  `data/checks/milestone3-review/implementation_checks.json`. Thirty small
  single-parameter minimum/maximum fixtures additionally passed finite output,
  retained-ID, validity and image-only-mask invariants; this was a bounded probe,
  not a Cartesian-product enumeration.
- Fresh verification of both saved 42-pair runs checked all file/typed-array
  hashes, summaries, exact finite coverage, byte counts, preserved reference,
  retained source IDs and immutable group/role linkage. Both remain at the
  original content identity and 25,187,163 sample bytes. Their snapshots match
  the current production/notebook bytes and actual Python/packages. Evidence:
  `data/checks/milestone3-review/saved-run-readback.json`. The earlier independent
  full regeneration is valid unchanged C5 evidence; another full generation was
  unnecessary.
- Existing independent baseline/CV-fold-1/final handoff evidence was inspected
  against the membership-loading code and rejection checks. Neither test nor
  validation members can be training inputs; fixed test members are also excluded
  from diagnostics/viewer choices. No partition was regenerated.
- All three source notebooks remain unexecuted and contain no implementation
  definitions; both relevant executed notebooks retain seven consecutively ordered
  code cells with no error output. Matching-source fresh-kernel/MPS and actual
  frontend evidence are reused. The reviewer inspected saved cort elastic,
  astro crop and shsy5y scale overlays; dimensions, source-row colors, visible
  crop fragments and purple invalid padding were consistent with the metadata.
  The finite gallery covers every operation and both selected compositions across
  all three cell types.
- All 19 protected manifest/CSV/reference/membership baseline hashes still match.
  The public run verification also rechecked original input bytes and the 73,470
  retained instances/115 removals. Data is ignored and has no tracked files.
  Supporting source/notebook/boundary/preservation results are in
  `data/checks/milestone3-review/review-checks.json`; no conflicting uv/Jupyter
  environment overrides were present.

Outcome: **needs the bounded R1 correction before final completion handoff**.
C2–C5 and C7–C9 are supported within their stated technical limits; C1/C6 have
the specific before-writing rejection gap above. No other actionable defect was
found. Passing existing checks does not cover that gap. The reviewed transforms,
reference policy and saved diagnostics otherwise remain supported, so unaffected
full notebook/gallery/replay/MPS/UI experiments need not be repeated solely for
the preflight correction.

This review did not execute a new frontend or MPS session, rerun the 42-example
notebook, train a model, establish biological realism or measure augmentation
benefit. Exact image replay remains scoped to the recorded local environment.
Future training-recipe selection, aggregate budgets and milestone 4 remain
outside this assignment. A later correction must preserve this reviewed source
checkpoint and record its actual affected verification separately.

## First correction pass for R1 — 2026-12-28

The coordinator assigned the user's authorized single first correction pass for
R1 to the implementation worker (`gpt-6.1-sol`, reasoning effort `xhigh`). The
worker used `lab-work` through the local file-loading fallback. The reviewed
commit, source identity, finding, pending disposition at review handoff, failed
run and original successful execution/replay evidence above remain historical
checkpoints; they are not relabeled as corrected-source executions.

**Disposition: R1 corrected and verified.** `estimate_storage` now applies the
existing 4,194,304-pixel and 268,435,456-mask-element limits to the intermediate
resize of every reachable scale operation, including `keep_size=True` and bounded
factor intervals. A centered scale still restores its previous canvas for the
output estimate and subsequent operations. Disabled/zero-probability operations,
the runtime guard, supported bounds, transformation methods, public API and
run-conflict preservation behavior are unchanged. This restores the existing
before-writing rejection contract; it introduces no new reference, method,
workflow or interface decision and requires no material-change addendum.

The new focused regression matches R1's real shape/count without allocating large
synthetic masks and separately probes the pixel limit. Fixed and interval factors
must fail before the requested run path exists; a supported factor-1.5 centered
scale on the small explicit synthetic fixture must materialize and read back.
Fresh project-process checks passed Ruff lint/format and all **32 tests**, including
**17 augmentation tests**. Their commands, output and current source/test file
hashes are preserved separately in
`data/checks/milestone3-review/correction-r1/implementation_checks.json`. The
existing check runner was invoked as:

```sh
UV_CACHE_DIR="$PWD/.uv-cache" uv run --locked python -c 'from scripts.helpers.test_helper import run_implementation_checks; run_implementation_checks(output_dir="data/checks/milestone3-review/correction-r1")'
```

Fresh public-API data-path probes used the unchanged baseline-training original
`f25af915d4e8`, shape 520x704 and 349 instances. The reported factor-1.5 centered
scale now raises the preflight `ValueError: Requested geometry exceeds the bounded
sample-size contract.` with **zero files and no run directory created**, instead
of failing after writing run records. A factor-0.85 centered scale generated one
new sample directly from originals, retaining 349 instances at 520x704 with
101,764 invalid-padding pixels. Its estimate remains 17,868,968 bytes and its
sample file occupies 922,169 bytes, within the unchanged 1 GiB sample budget.
The actual generation calls were:

```sh
UV_CACHE_DIR="$PWD/.uv-cache" uv run --locked python -c 'from scripts.data_augmentation import materialize_augmentations; materialize_augmentations(["f25af915d4e8"], {"operations": [{"name": "scale", "factor": 1.5, "keep_size": True}]}, "data/checks/milestone3-review/correction-r1/rejected-scale-1_5", purpose="diagnostic")'
UV_CACHE_DIR="$PWD/.uv-cache" uv run --locked python -c 'from scripts.data_augmentation import materialize_augmentations; materialize_augmentations(["f25af915d4e8"], {"seed": 20261228, "operations": [{"name": "scale", "factor": 0.85, "keep_size": True}]}, "data/checks/milestone3-review/correction-r1/supported-scale-0_85", purpose="diagnostic")'
```

The first call is an expected rejection; the positive output path now exists and
must be replaced with a fresh path for another generation. Probe results,
preserved-evidence hashes and the corrected source identity are in
`data/checks/milestone3-review/correction-r1/data-path-probes.json`. A separate fresh
Python process ran `verify_augmentation_run` on the new positive run, checked
current-source/reference/membership linkage, and independently compared every
typed array, trace, summary, source/IDs, byte count and sample-file SHA-256 with
the corresponding initial `milestone3-verified` scale sample: all match exactly.
Evidence: `data/checks/milestone3-review/correction-r1/independent-readback.json`.
That earlier sample was used only for comparison, never as a generation input.
The run/content identities differ because actual source provenance and recipe
names differ; no old content identity is claimed for the corrected source.

The correction's actual production/notebook source identity is
`14ef1212301d6623bafbd6a032bc03dafa338e7168ac8f408a7bb9b3454eb6c5`.
Its complete source/environment snapshot is in the new positive run's
`augmentation/source_snapshot.json`. Relative to the reviewed snapshot, only
`scripts/helpers/augmentation_storage_helper.py` changed among production,
notebook and environment sources. The added test and current-count README edit
are separately visible in the working diff/check fingerprints; no dependency or
interpreter change occurred. All 19 protected hashes still match. Checksums of
147 preserved files across the original 42-pair/replay runs, reviewer records and
failed R1 run remained unchanged. No conflicting uv/Jupyter overrides were set;
the checks used this Lab's locked uv environment and local `.uv-cache`.
Final handoff checks confirmed current source/test fingerprints, continued
evidence preservation, the absent rejected run path, 33 local document
links/anchors, truthful README counts and whitespace; data remains ignored with
no tracked files. The consistency record is
`data/checks/milestone3-review/correction-r1/handoff-consistency.json`.

The single correction pass closes the specific C1/C6 gap. Only R1 was repaired.
Unchanged transformation, notebook, gallery, independent full replay, MPS and live
frontend evidence from the reviewed source is explicitly reused; those full
experiments were not rerun or claimed for the changed aggregate source identity.
The small fresh sample and focused checks above cover the affected behavior.
No second formal review/correction loop, training, MLflow setup, new recipe choice
or milestone-4 work was performed. Earlier biological-quality and environment
replay limitations remain. Git publication remains the coordinator's authorized
next action after this handoff; the correction worker made no Git mutations.

## Supporting references

- [Torchvision joint image/instance-mask transformation example](https://docs.pytorch.org/vision/stable/auto_examples/transforms/plot_transforms_e2e.html).
- [Torchvision transform families](https://docs.pytorch.org/vision/stable/transforms.html).
- [Original U-Net paper, including microscopy augmentation](https://arxiv.org/html/1505.04597v1).
