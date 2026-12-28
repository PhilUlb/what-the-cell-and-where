# 002 — Inventory, splits, and interactive ground truth

Status: complete. The initial implementation was delivered as `29e3d45`.
Material later decisions are recorded in [Addendum A1](#addendum-a1-exact-deduplication-and-notebook-evidence)
(derived-reference deduplication) and [Addendum A2](#addendum-a2-separate-notebooks-and-thematic-python-modules)
(work-block notebooks and Python organization). Both current notebooks passed in
fresh kernels. Scope/criteria describe the current agreed state; the addenda
identify what changed after the initial implementation, why, and where it was
implemented and verified. Earlier commands/reviews remain historical evidence;
A2 owns the current interface and final source/split IDs. Original inputs and
fixed test membership are preserved.
The plan was committed as `7cdc555` and merged through PR #3 into
`codex/refactor/integrate` (merge `e882319`). The user confirmed a fixed
test set, a baseline train/validation holdout within the development pool, and
three-fold CV grouped by the full `sample_id`. Later final training starts from
scratch on the entire development pool. Exact holdout proportions and seeds
were resolved as implementation defaults below. Actual assignments, full
fresh-kernel evidence, and live frontend checks now exist under `data/`.

## Goal and boundary

Turn the unchanged, identified Kaggle training inputs into a technically checked
instance-annotation inventory, justified and reloadable data partitions, and an
interactive notebook view of individual ground-truth cells.

The confirmed evaluation target is held-out samples or image fields within the
available acquisition conditions. Generalization to entirely new vessels or
acquisition series is not the selected claim. All original images sharing the
same full `sample_id` remain together in every split context, including the
initial test reservation. This is the agreed grouping rule; it does not establish
complete independence between different sample identifiers.

The viewer must provide image selection and an opacity slider directly in the
notebook. Keep implementation, including widget callbacks and plotting, in Python
modules. The notebook contains English explanations, parameters, calls, and
displays.

This package covers focused input/annotation validation, grouping, split creation
and persistence, and ground-truth visualization. Training infrastructure and
MLflow belong to milestone 3; configurable augmentation now belongs to the new
milestone 4, and prediction separation and scoring move to milestone 5. This
forward-scope numbering follows the user's seven-milestone rescope; the completed
implementation, reviews, and addenda below retain their original history.
Crop generation, augmentation pipelines, broad EDA, alternative
labels, model training, and CV training runs are outside this package. This
milestone prepares and checks the assignments needed for the agreed baseline,
CV, and later full-development final training; it does not execute those runs.

Expected executing-agent work for the eventual implementation: approximately
**3–5 hours**, assuming usable annotations, resolvable metadata semantics, and a
working notebook widget frontend. This is agent work, not a training-runtime
estimate. Reassess a concrete blocker before extending the package.

## Confirmed decisions and open choices

- Confirmed: original instance annotations, all three cell types, original image
  geometry, unchanged raw inputs, local uv environment, and ignored `data/` root.
- Confirmed subsequent revision: retain only the first pixel-identical mask per
  image in derived data, with removed-row → retained-row provenance. Validate
  every original RLE row and retain partial overlaps between distinct masks.
  Apply the policy consistently to derived references, counts, and the viewer;
  preserve originals and all images. The notebook must show how duplicate masks
  and related/shifted views were identified, how each is treated, and which
  acquisition claims remain inference.
- Confirmed: interactive image selection and adjustable overlay opacity.
- Confirmed: evaluate held-out samples/image fields under existing acquisition
  conditions, while preventing known related observations from crossing roles.
- Confirmed: use the exact full `sample_id` as `group_id` for the fixed test
  reservation, baseline holdout, and all three CV folds. Do not add `sample_date`
  to the key or remove field/vessel suffixes. Document remaining dependence
  limitations; report evidence requiring a material change to this agreed rule.
- Confirmed: reserve one fixed test set and define its complement as the
  development pool. The test membership is identical for the baseline, all CV
  folds, final training, and reproduction. Test outcomes do not guide selection.
- Confirmed: prepare one fixed grouped train/validation holdout within the
  development pool for a simple development-training baseline. The user's
  "train-test split" here describes the internal splitting operation; its
  held-out subset serves as validation, not as another final test set.
- Confirmed: additionally prepare one three-fold grouped CV assignment over the
  same development pool. Each group is validation in one fold and training in
  the other two. Preserve groups first and aim for comparable cell-type coverage.
- Confirmed: use the development results to choose and freeze the recipe, then
  train a new final model from scratch on the entire development pool. Do not
  choose the best-scoring fold checkpoint as the final model. Freeze the final
  epoch/step budget using development evidence; full-development training has no
  validation subset for early stopping and must not use test data for stopping.
- Confirmed preparation: save the baseline, three-fold CV, and full-development
  final-training assignments in the same small explicit format. Repeated random
  splits, nested CV, and fold ensembles are not selected for this package.
- Implementation defaults: test and baseline validation each target 15% of all
  sample groups, with the remaining groups for baseline training. These are
  executing-agent choices within the assigned package, not additional user
  decisions. Test/baseline/CV seeds are 20261227/20261228/20261229. Holdouts use
  cell-type-stratified `train_test_split` on unique groups; CV uses image-level
  `StratifiedGroupKFold` with intact groups. Unequal group sizes yield baseline
  image counts 411/98/97 rather than exact 70/15/15 image proportions. Every
  required type occurs in each nonempty role. No seed search was used.
- Deferred: actual development-training budget, candidate configurations,
  final training-duration selection rule, and model/instance-separation settings.
  One baseline fit plus the three CV fits for one recipe means four development
  fits initially; any additional recipe comparisons, final training, and
  reproduction are additional. Bound their aggregate allowance before any later
  training assignment.

## Starting evidence and prerequisites

- Milestone 1 is complete under [plan 001](001-environment-and-data.md).
  Required inputs are `data/raw/sartorius/train.csv` and its `train/` PNGs;
  additional downloaded collections remain unused and unchanged.
- Established input identity:
  `c51ee5e12fd963f7b53f4369707a2b90ff05315256379fe818896371c3600e38`.
  Reuse `data/setup/input_manifest.json` and the existing verification functions;
  do not replace the established reference on a mismatch.
- Existing evidence records 606 readable images and 73,585 annotation rows.
  A preliminary read-only CSV inspection found 131 `astro`, 320 `cort`, and
  155 `shsy5y` images, all 704 by 520 pixels, and 403 distinct `sample_id` values.
  Of these sample identifiers, 155 occur in multiple images and 146 span multiple
  `sample_date` values. This inspection is planning evidence, not completed
  annotation validation or proof of biological independence.
- The preceding discussion compared original images `9e8da786a80f` and
  `8e2b69117149`, both with
  `sample_id=cort[6-OHDA]_B1-1_Vessel-377_Ph_2` and respective `sample_date`
  values 2020-11-04 and 2020-11-06. Similar spatial arrangements of branching
  structures with a displacement support the interpretation of related views.
  This is a qualitative observation on one pair, not a systematic image-matching
  study or proof that every repeated identifier contains the same cells.
- Tokens in `sample_id` associate `astro` with `Vessel-361`, `shsy5y` with
  `Vessel-714`, and `cort` with three vessel identifiers. A vessel-disjoint
  three-way split cannot retain every cell type in every partition under these
  observed identifiers. This is contextual evidence, not a reason to replace
  the agreed full-`sample_id` grouping with vessel grouping.
- Work on `codex/refactor/dev`; preserve `archive/` and unrelated changes.
  The current assignment authorizes committing/pushing this plan, opening and
  merging its PR into `codex/refactor/integrate`, then implementing milestone 2
  followed by a `lab-review` assessment, one improvement round, and
  committing/pushing the verified implementation on `codex/refactor/dev`.
  Model training and later milestones remain unassigned.

## Intended implementation and evidence locations

Create these only during an assigned implementation and when they have content:

- `lab_data.py`: ordinary functions for inventory, instance decoding, grouping,
  fixed-test reservation, baseline holdout and three-fold generation, shared
  split checks/load/save, full-development assignment, and the viewer.
  Begin with one module; split it only if actual code size warrants it.
- `lab.ipynb`: extend the existing interface with inventory findings, split
  rationale and tables, and the interactive viewer.
- `tests/test_lab_data.py`: focused standard-library checks of decoding and split
  invariants. Reuse existing test tools; no coverage target or new test framework.
- `data/inventory/`: image-level inventory, annotation findings, source identity,
  and the documented grouping interpretation. Preserve raw metadata fields.
- `data/splits/<split_id>/`: explicit assignments, resolved metadata, and check
  results for the baseline holdout, three-fold CV, and full-development final
  context, all referencing the same frozen test membership.
- `data/ground_truth/`: selected static overlay evidence and a separately saved
  fresh-kernel executed notebook. Do not retain decoded copies of all masks
  unless a measured need justifies it.
- `README.md`, `LAB.md`, and this plan: reproduction commands, findings,
  limitations, decisions, and actual checkpoint.

Use the existing NumPy/Pillow installation where sufficient. During execution,
add plotting and widget dependencies with uv for the required viewer. Add a
standard splitting library only for an agreed generator that actually uses it.
No plugin system, strategy registry, database, or custom general experiment
runner is needed.

## Minimal split persistence contract

Keep raw inventory facts, the grouping rule, and the partitioning algorithm
distinct. The inventory has one row per original image with ID, relative path,
dimensions, cell type, annotation count, and original acquisition metadata.
Each saved split records the full-`sample_id` grouping rule and the actual
image-to-group mapping. A future change to that rule requires a distinct recorded
protocol and renewed test/group checks.

A split bundle uses small ordinary files:

- `assignments.csv`: `repeat`, `fold`, `image_id`, `group_id`, and `role`
  (`train`, `validation`, or `test`). The baseline has one context, CV has exactly
  three fold contexts in one repeat, and final training has one context with
  `train` equal to the entire development pool and no `validation` rows. The
  purpose in metadata distinguishes these cases. Test membership is identical
  in every context and across all three bundles.
- `metadata.json`: schema version, strategy and purpose, input identity,
  inventory fingerprint, grouping definition/version, resolved algorithm
  parameters, split seed(s), actual generator source/library versions, expected
  contexts, intended and observed sizes, and canonical assignment fingerprint.
  Record the exact source used, including relevant uncommitted changes. A shared
  frozen-test reference identifies and fingerprints the actual test membership.
- `checks.json`: partition/group disjointness, completeness, per-cell-type image
  and group counts, size deviations, and strategy-specific coverage findings.

The content-derived `split_id` identifies the inputs, grouping, resolved recipe,
and sorted assignments; timestamps and absolute machine paths do not define its
identity. Save actual membership, not only a seed. Verify a matching existing
bundle; never silently overwrite different assignments. Ordinary training code
will later load a saved `split_id`, repeat, and fold rather than creating a split
inside a dataset or notebook cell. It must check the input identity on load.

For three-fold CV, each development image/group appears in validation exactly
once and training exactly twice, and never in both roles in one context. Require
nonempty training/validation subsets for the baseline and each CV fold. For the
final-training context, verify that training is exactly the union of baseline
training and validation and the same development pool covered by CV; an absent
validation role is intentional. Test groups must never occur in development.

Proportions must specify whether they refer to images or groups. Report both
realized counts: unequal group sizes can prevent exact ratios. Preserve groups
before optimizing cell-type balance. Select feasibility/balance rules before
looking at model performance; do not search for an easy test set.

Keep concrete field names and helper functions proportionate to these selected
contexts; the shared format does not require a general strategy framework.

## Ordered work for a later implementation assignment

- [x] **1. Reconcile prerequisites and resolve remaining split parameters.** Check actual
  files, the established input identity, and still-valid milestone-1 evidence.
  Check environment/Jupyter overrides before any dependency setup. Preserve the
  agreed protocol and resolve only the remaining proportions, seeds, and balance
  tolerances from group feasibility. Do not reopen the selected three-fold count
  or grouping rule as routine implementation choices.
- [x] **2. Decode and check all original instance annotations.** Verify the
  source encoding convention; validate run pairs, integer values, bounds, shape,
  orientation, and nonempty instances. Preserve per-cell identities and original
  row references. Remove exact image-local duplicates from derived data under
  the user's explicit revision, mapping each removed row to the first retained
  row. Report overlaps between distinct masks and preserve them. Use
  small independently specified non-square fixtures to expose indexing and
  transpose errors, then visually check alignment on real images of each type.
- [x] **3. Build the focused inventory and document grouping evidence.** Summarize image
  and instance coverage by cell type and acquisition metadata, repeated sample
  observations, and annotation anomalies. Inspect size/density only where it
  informs validation or the next modelling decision. Establish the meaning of
  sample/field/well/series identifiers using source evidence where available;
  distinguish documented semantics from naming-based inference. Document why
  the accepted exact-`sample_id` grouping is used and what dependencies it may
  leave across groups. Report material counterevidence rather than silently
  changing the rule.
- [x] **4. Generate and persist all agreed contexts.** Split original images
  before crops/augmentation. First reserve and fingerprint the fixed test set
  with full-`sample_id` grouping; freeze its complement as the development pool.
  Then generate the baseline train/validation holdout, exactly three grouped CV
  folds on that pool, and the full-development final-training assignment. Aim
  for cell-type balance while preserving groups, and report realized image/group
  counts. Save/load all contexts through the common contract and assert identical
  test membership. Do not run training or tune using test outcomes.
- [x] **5. Check split invariants and replay.** Assert unique membership and
  complete eligible-image coverage within each context, disjoint roles and
  groups, correct per-type coverage, and the selected protocol's fold/repeat
  semantics. Test rejection of deliberately leaking/invalid assignments. In a
  fresh process, reload the saved assignment and reproduce its identity from
  the recorded source/configuration and sorted inputs. Do not claim independence
  beyond the documented grouping evidence.
- [x] **6. Add the interactive notebook viewer.** Supply image selection and an
  opacity slider from 0 to 1, stable distinguishable instance colors, image/cell
  metadata, and an unmasked original view. Keep callbacks/plot construction in
  the module. Prefer development images for representative visual exploration
  after splitting; automated integrity checks may cover all inputs. Save static
  examples spanning every cell type and sparse/dense or touching-cell cases.
  Loading should remain image-local rather than caching every decoded mask.
- [x] **7. Verify and document the actual workflow.** Run the notebook in cell
  order in a fresh project kernel and save it separately under the data root.
  Verify real image-selection and opacity updates in a notebook frontend;
  headless execution alone does not establish widget usability. Reuse the
  existing execution approach with a small milestone-specific entry point if
  needed; preserve the documented environment-only setup behavior and previous
  evidence. Run Ruff and focused tests, verify effective data-root ignore rules,
  and document an ordinary noninteractive regeneration/check command that needs
  no agent. Record actual outputs and limitations in the owning documents.

- [x] **8. Review, improve once, and publish the implementation commit.** Apply
  the local `lab-review` skill to the implementation, annotation/split method,
  notebook interface, and actual reproduction evidence. Record the reviewed
  state, material findings, outcome, and limitations here. Perform one focused
  improvement round on supported findings; if no repair is warranted, record
  that outcome without manufacturing changes. Recheck affected behavior and
  evidence, reuse valid unchanged verification, then commit and push on
  `codex/refactor/dev`. Do not start an automatic repeated review loop.

## Completion criteria

The saved baseline holdout, three-fold CV, and full-development final context are
all required preparation. Actual training remains outside milestone 2.

| ID | Required evidence |
| --- | --- |
| C1 | Inventory identifies unchanged original inputs and accounts for all 606 images and 73,585 raw rows as 73,470 retained derived instances plus 115 removed exact duplicates, with explicit provenance. |
| C2 | Every original RLE undergoes technical checks. Exact image-local pixel duplicates are removed only from derived data, retaining the first original row; partial overlaps and identical masks in different images survive. Independent fixtures, real overlays, and notebook explanations support the decoding, equality rule, and related-view grouping rationale. |
| C3 | Exact full-`sample_id` grouping, its supporting evidence, generalization target, and remaining dependence limitations are documented. Baseline partitions and all three CV folds have the required cell-type coverage. |
| C4 | Baseline holdout, exactly three grouped CV folds, and the full-development final assignment are saved and reloadable with input/source/configuration identity. Role/group separation, completeness, and coverage checks pass; every development group is validation once and training twice in CV. Test membership is identical in all contexts. Final training contains the entire development pool and no validation subset. |
| C5 | A fresh process verifies saved assignments and their content identity. A seed alone is not the persistence evidence. No crops or augmentations precede splitting. |
| C6 | The notebook frontend demonstrably supports image selection and opacity changes with distinguishable individual cells. Static representative overlays and fresh-kernel notebook evidence are saved separately from source. |
| C7 | Changed Python/notebook code passes Ruff and focused meaningful checks. README commands reproduce this milestone without an agent; headless/widget and biological/technical validation limits are explicit. |
| C8 | Raw inputs, `archive/`, and unrelated changes are preserved. All new data/artifacts remain under the ignored data root. No model/CV training or MLflow setup has been run as part of this package. |

## Stop conditions and handoff

- Complete the plan commit, push, PR, and merge before implementation, as ordered
  by the user. Then execute only milestone 2, verify and record its evidence, and
  apply `lab-review` followed by one improvement round before committing/pushing
  the implementation on `codex/refactor/dev`. Do not start training or later
  milestones.
- On an input-manifest mismatch, malformed annotations requiring a policy choice,
  or uncertain grouping that materially changes the evaluation claim, report
  the concrete evidence. Do not alter originals, silently exclude observations,
  or relax grouping to manufacture a balanced split.
- If groups cannot support the chosen proportions/fold count with required
  cell-type coverage, propose revised proportions or fewer folds and explain
  the consequence before changing the agreed protocol.
- If interactive controls cannot work in the intended notebook frontend, report
  the incompatibility. Static plots alone do not satisfy the confirmed viewer.
- Stop after verified milestone-2 evidence or a supported blocked checkpoint.
  Later training, resource-budget decisions, and final-model selection remain
  separate assignments.

## Planning outcome and supporting references

The user accepted the within-acquisition generalization target and interactive
image selector/opacity slider. After discussing related images and evaluation
roles, the user selected exact full-`sample_id` grouping, a fixed test set, a
simple development holdout baseline plus three-fold grouped CV, and later new
final training on the entire development pool. The internal held-out baseline
subset is called validation consistently here. Exact holdout proportions and
seeds remain open; training-duration selection and aggregate compute budget
belong to later assignments.

Current source, dependency metadata, plan 001, and Lab records were inspected.
The preliminary CSV facts and paired-image observation above come from read-only
inspection during the preceding discussion, not a new experiment in this
revision. At the planning checkpoint, only this plan and the living brief were
updated; no implementation, dependency, source-notebook, input, or split artifact
was changed or generated. The user's subsequent instruction authorizes plan
commit/push/PR/merge followed immediately by milestone-2 implementation,
`lab-review`, one improvement round, and a separate implementation commit/push.
No additional approval is required for those scoped actions.

Relevant primary documentation for the strategy discussion:

- [Grouped cross-validation and held-out evaluation](https://scikit-learn.org/stable/modules/cross_validation.html).
- [StratifiedGroupKFold and balancing limitations](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html).
- [GroupShuffleSplit: group-size semantics and overlapping repetitions](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html).
- [Nested versus non-nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).

These are method references, not an installed-library selection or execution
evidence. The implementation/result review is requested after implementation;
it has not been performed at this planning checkpoint.


## Implementation evidence and requested review

The plan commit `7cdc555` was pushed and merged into `codex/refactor/integrate`
through [PR #3](https://github.com/PhilUlb/what-the-cell-and-where/pull/3), merge
`e882319dd8e8e0041a80848b93f84d952a71ebcb`. Implementation continued on
`codex/refactor/dev`; `main` and `archive/` were preserved.

Initial execution checked all 606 original images and 73,585 instance rows with
unchanged input identity. All RLE rows decode under the row-major convention.
Overlap occurs in 553 images (571,639 pixels summed over images). There are 115
additional pixel-identical instance entries across ten images; all are preserved
and counted, with original CSV row references in `data/inventory/summary.json`.
These are annotation findings, not claims of biological correctness or model
quality. Six sparse/dense development overlays cover every cell type. Original
Pillow/NumPy operations suffice for rendering; no plotting library was needed.

Actual baseline image counts are 411 training / 98 validation / 97 fixed test,
with group counts 281 / 61 / 61. The development pool has 509 images and 342
sample groups. CV training/validation image counts are 339/170, 340/169, and
339/170; every development group validates exactly once. The full-development
final assignment has 509 training images and no validation subset. All contexts
share test membership fingerprint
`660345c4e6dcabf3eb0b83e806d97cd978c5438d749d654ce4eb8f5682561d10`.

The full `execute_data_notebook()` command passed in a fresh project kernel,
including real MPS execution, and wrote `data/ground_truth/lab.executed.ipynb`.
A separate `verify_saved_data()` process passed. The source notebook is unexecuted
and implementation-free. Live JupyterLab checks on real development images
verified image changes and opacity 0/1 through kernel callbacks; the saved UI
check and observations are `viewer-check.ipynb` and `frontend_check.json` under
`data/ground_truth/`. Initial focused checks passed; the improvement-round suite
now contains 15 standard-library tests. All data paths are ignored by Git.

### lab-review assessment of the initial implementation

Scope: implementation, original-input identity, all-instance decoding, grouped
baseline/CV/final assignments, notebook/module boundary, and fresh-kernel/replay
and real-frontend evidence. The executing agent applied the local `lab-review`
skill; no independent agent/reviewer was used or required.

Reviewed generator source identity:
`1f72ff12a40067d45668af9028e6ac82d9c93ebb630bda9b3594e8edaa143d44`.
Reviewed `lab_data.py` SHA-256:
`4d1316ce27f14a7d9246240267f4a2172ef5e4bb83eba0729f733e4a082d3624`.
Full file fingerprints and assessment are in
`data/ground_truth/review/initial-review.json`; original source bytes remain in
the initial split bundles' snapshots. Initial outcome: **needs revision**.

| Finding | Evidence and consequence | One-round correction |
| --- | --- | --- |
| R1 — high: test membership was only fixed inside one preparation | A synthetic rerun with a changed seed generated a different test set in the same store. Evidence: `data/ground_truth/review/frozen-test-finding.json`. This violated the intended persistent test reservation. | Add a protected `frozen_test.json`, preserve existing membership, reject incompatible test-input/group/fraction/seed changes, and validate shared persistence/load paths against that reference. |
| R2 — low: fixed selector width overflowed a narrow notebook panel | Observed in the live JupyterLab UI at the browser's normal viewport. Controls worked, but the selector exceeded its container. | Use responsive width with a maximum; recheck the live frontend. |

One focused improvement round has applied both corrections. The new regression
check confirms that changed test seeds/fractions fail without modifying the
reservation while a changed development-validation fraction keeps the same test
set. Fifteen tests and Ruff checks pass. Final fresh-kernel and responsive UI
verification passed; outcomes and final source/split identities are below.
Unchanged annotation evidence is reused. Review limits: qualitative sample
alignment, no exhaustive biological annotation assessment, and no training or
segmentation-quality evidence. No repeated review loop is assigned.


### Improvement-round outcome and final handoff

Both R1 and R2 are addressed. The protected test reference preserves the original
97-image membership (fingerprint above) across regeneration, shared save/load
checks, and all contexts. Changed test seeds/fractions fail without replacing the
reference. Existing initial bundles/source snapshots remain preserved. The
responsive selector was rechecked after restarting the live UI kernel: selector
width 396 CSS pixels within a 484-pixel output container; image selection and
opacity 0/1 updated the real `shsy5y` example correctly. The live evidence was
saved. The temporary Jupyter server and its UI kernel were stopped afterward.

The post-improvement full notebook passed in a fresh project kernel, and a
separate fresh process passed `verify_saved_data()`. The setup-only notebook
command also passed after extension, excluding milestone-2-tagged cells.
Original milestone-1 evidence was preserved as
`data/setup/milestone1-lab.executed.ipynb` and
`data/setup/milestone1-environment.json` before the setup-only rerun.

Final generator source identity:
`865da71f4f68cfa30f33739d6945eefce12ea6e143b8340a06f020881f52093e`.
Final split bundles under `data/splits/`:

| Purpose | Split ID |
| --- | --- |
| Baseline holdout | `53213a8559de10631625bfe670637f819fccc152b6cba026d5f789b664c4f66f` |
| Three-fold grouped CV | `6282b4561bde6b06ca59a62e5401cdc3bec88b43438253b1b9884f9f32f8d4d5` |
| Full-development final fit | `be4623dbde42f8c6b629d49f0423c785da0d23637401d951fd2f24e5a7126207` |

Verified commands, run from the Lab root with the documented project-local uv
cache and kernel:

```sh
uv sync --locked
uv run --locked ruff check lab_setup.py lab_data.py tests lab.ipynb
uv run --locked ruff format --check lab_setup.py lab_data.py tests lab.ipynb
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -c 'from lab_data import execute_data_notebook; execute_data_notebook()'
uv run --locked python -c 'from lab_data import verify_saved_data; print(verify_saved_data())'
uv run --locked python -c 'from lab_setup import execute_setup_notebook; execute_setup_notebook()'
```

Outcomes: locked sync, Ruff lint/format, all 15 tests, full fresh-kernel execution,
independent saved-data replay, setup-only regression, and actual frontend checks
passed. Native PyTorch/kernel execution was run outside the restrictive agent
sandbox, as required by the established milestone-1 limitation. Data-only checks
worked in the sandbox. Effective Git ignore checks cover raw inputs, inventory,
splits, and executed evidence; no data is tracked. Source notebook cells contain
only narrative, imports, parameters, calls, and displays, with no function/class
definitions or stored execution output.

Review outcome after the single improvement round: **suitable for milestone-2
handoff**, with no unresolved review findings. The durable assessment and affected
verification record is `data/ground_truth/review/improvement-outcome.json`.
This was verification of the two corrections, not another review loop. All
then-applicable completion criteria C1–C8 were supported. Data-quality and dependence limitations
remain explicit. No trained-model, segmentation-quality, or training-repeatability
claim is made. The implementation is delivered through the separately authorized
commit and push on `codex/refactor/dev`; no implementation PR/merge or milestone-3 work
is implied.


## Addenda

These entries record material follow-up changes after the initial implementation,
without presenting them as original requirements. The baseline is the
[initial plan at `7cdc555`](https://github.com/PhilUlb/what-the-cell-and-where/blob/7cdc555cb750491314117b9dabbdb435be63ed86/plans/002-inventory-splits-and-ground-truth.md)
and [initial implementation `29e3d45`](https://github.com/PhilUlb/what-the-cell-and-where/commit/29e3d459c9469b4e4d94de99bdeececb1ba88e27).
Existing detailed outcomes and reviews are retained under the relevant addendum.
Dates below are implementation dates recorded by Git, not inferred dates of the
user's chat instructions. Minor non-material edits are intentionally omitted.

| ID | Origin and material change | Implementation trace |
| --- | --- | --- |
| [A1](#addendum-a1-exact-deduplication-and-notebook-evidence) | User decision after the duplicate-mask finding: change derived reference membership while preserving originals and image partitions | [a3e0a8f](https://github.com/PhilUlb/what-the-cell-and-where/commit/a3e0a8f51e94fbcd56d42ee8c394bed57f4542d4), 2026-12-28 |
| [A2](#addendum-a2-separate-notebooks-and-thematic-python-modules) | User request after identifying long root modules and one combined notebook: separate work blocks, public entry points, and internal helpers | [9f0c912](https://github.com/PhilUlb/what-the-cell-and-where/commit/9f0c91257916bbf495745a54b191e866c4e16770), 2026-12-28 |

### Addendum A1: Exact deduplication and notebook evidence

**Origin and authorization.** After the initial implementation reported 115
additional identical masks, the user asked for a concrete explanation and then
explicitly instructed removal from derived data only, with unchanged originals.
The same instruction required notebook evidence and treatment of both duplicate
masks and related/shifted views. The original annotation/export cause and exact
acquisition timing were not established.

**Decision and material impact.** Previously every raw annotation row was retained
in the derived reference. Retain the first original CSV row for each exact
image-local pixel set, map removed rows to it, and preserve partial overlaps and
all images. This changes reference membership from 73,585 rows to 73,470 unique
derived instances, so it is a material data/workflow decision irrespective of
code-diff size. Original bytes, fixed test membership, and image-role assignments
remain unchanged. The notebook explains the supporting observations and the
full-`sample_id` grouping treatment without claiming proven acquisition timing.

**Implementation and status.** Implemented and verified in
[commit `a3e0a8f`](https://github.com/PhilUlb/what-the-cell-and-where/commit/a3e0a8f51e94fbcd56d42ee8c394bed57f4542d4)
(Git date 2026-12-28). The detailed results, source/bundle identities, and review
below belong to that revision. This addendum is part of plan 002, not a new
experiment or package; the earlier reviewed state remains identifiable.

Implementation: `read_annotations()` structurally validates every raw RLE and
returns unique derived annotations with original row identities. Canonical,
validated intervals merge adjacent runs for equality comparison, so different
RLE spellings of the same pixels match without dense-mask caching. Keys are local
to one original image. Retain the first original CSV row; each removed row maps
directly to that retained row. Keep partial overlaps and identical shapes in
different images. The inventory, instance table, viewer, overlays, and future
reference consumers all use this same derived view. Raw/derived/removed counts
are distinct; the policy/version is recorded in summary and split metadata.

Observed outcome: 73,585 raw rows = 73,470 unique derived instances + 115 removed
rows across ten images. `data/inventory/duplicate_instances.csv` preserves removal
provenance; `instances.csv` contains only retained rows. Derived partial overlap
remains in 553 images, totaling 553,922 pixels over images. All 115 removed pairs
were independently decoded to dense masks and compared pixel-for-pixel; the
removed row set agrees with the earlier dense-mask-fingerprint findings.

The notebook's **Observed data peculiarities and treatment** section records the
concrete duplicate example (CSV rows 13170/13174, image `309be9da24d7`, identical
294 pixels), its exact-removal rule, and the unknown original annotation/export
cause. It also records 606 images/403 sample identifiers, repeated/different-date
identifiers, and visual inspection of `9e8da786a80f` versus `8e2b69117149` under
the same full sample ID. Their similar branching patterns and displacement
support repeated-field interpretation, potentially across time; exact timing is
not claimed. The original-geometry pair is displayed through a module function
and exported to `data/ground_truth/related-original-views.png`. All original
images remain; full-`sample_id` grouping prevents known related views from crossing
roles in test reservation, baseline splitting, and every CV context.

Original raw CSV, input-manifest, and frozen-test-reference bytes were checked
against the recorded pre-revision identities and are unchanged. Manifest
verification covers all original PNG bytes as well. Baseline, CV, and final-fit
assignment CSVs are byte-identical to the previous implementation: label
preparation changed, image membership did not. New bundle IDs identify the
changed derived inventory, annotation policy, and generator source. Earlier
inventory/notebook evidence is preserved under `data/inventory/pre-dedup/` and
`data/ground_truth/pre-dedup/`; old split bundles/source snapshots remain intact.

Revised generator source identity:
`565f37198ce8702b611f0aff3a839481f847db9dac581df8a434fe2038c09d67`.

| Purpose | Current split ID |
| --- | --- |
| Baseline holdout | `0522ecac0ae5ddb7d8e3a6508bc16989efe3b81d88db055834ef544120c585a7` |
| Three-fold grouped CV | `09b85e989d16abf5f07804c62ae77575ac0162d922cf9bb5cdb080c0a36a6d35` |
| Full-development final fit | `737336f5388ee81b0c1536e07eb0650ba35f75b3271521a4ad33276a65ba5c1f` |

Verification: Ruff lint/format and all 15 standard-library tests pass. The
extended fixture checks equivalent RLE encodings, repeated duplicates retaining
the first source row, partial-overlap preservation, image-local scope, raw-byte
preservation, and viewer counts/callbacks. The revised full notebook passed in
cell order in a fresh project kernel, followed by separate fresh-process replay
of original bytes, unique-instance table identity, exact removal mappings, and
all split invariants. `data/ground_truth/dedup-revision-checks.json` records the
additional dense-pair and before/after membership checks. The source notebook
remains unexecuted and contains no implementation definitions.

Bounded `lab-review` outcome for this revised source: **suitable for delivery**,
with no required repairs. The executing agent inspected critical equality,
provenance, data/partition identity, notebook claims, and affected evidence.
The improvement check found no warranted additional implementation change; no
artificial repair or repeated review loop was introduced. The assessment and
file fingerprints are `data/ground_truth/dedup-revision-review.json`. Earlier
live frontend evidence is reused for unchanged controls; revised counts and
callbacks are covered by the focused tests and fresh notebook. Acquisition-time
and annotation-export explanations remain explicitly limited. No model training
or new dependency was introduced. The revision is delivered on the established
`codex/refactor/dev` workflow; no new PR/merge is implied.


### Addendum A2: Separate notebooks and thematic Python modules

**Origin and authorization.** The user identified the combined notebook and two
long root-level Python files as unsuitable for the intended interface. The user
requested a notebook per current work block, one associated public script with
substantive docstrings, and separately imported thematic helpers, with a lasting
rule and implementation by one subagent. That instruction first required merging
the existing work; [PR #4](https://github.com/PhilUlb/what-the-cell-and-where/pull/4)
completed that step (merge `46c7e9c43560cc93f5ebf416c75af75bcb6a0d42`).

**Decision and material impact.** Replace `lab.ipynb`, `lab_data.py`, and
`lab_setup.py` with two work-block notebooks, associated modules under `scripts/`,
and thematic modules under `scripts/helpers/`. This is a substantial change to
code organization, notebook interfaces, and reproduction commands. Data/reference
content and all image memberships remain unchanged; code/notebook provenance and
bundle IDs change. The parent recorded the fixed principle in `AGENTS.md` while
retaining freedom to evolve the concrete layout for actual later needs.

**Implementation and status.** Implemented by the authorized subagent, integrated
and verified by the parent, and delivered in
[commit `9f0c912`](https://github.com/PhilUlb/what-the-cell-and-where/commit/9f0c91257916bbf495745a54b191e866c4e16770)
(Git date 2026-12-28). `lab-work` remains the general execution skill. No later
training or MLflow implementation was included. Earlier reviewed states and
commands remain historical; the following section owns the current structure,
reproduction, evidence, and parent assessment.

| Current surface | Responsibility |
| --- | --- |
| `01_data_preparation.ipynb` | Original-input preparation, focused findings, deduplication, grouped splits, related-view evidence, and interactive masks |
| `scripts/data_preparation.py` | The first notebook's five public entry points: `prepare_data`, `data_summary`, `create_mask_viewer`, `related_image_example`, and `execute_preparation_notebook` |
| `02_tests.ipynb` | Actual environment/MPS, Ruff/unit, original-byte, and prepared-data replay checks |
| `scripts/testing.py` | The second notebook's five public entry points: `check_environment`, `check_original_inputs`, `run_implementation_checks`, `verify_prepared_data`, and `execute_tests_notebook` |
| `scripts/helpers/` | Shared implementations for inputs, environment, annotations, partition checks, split persistence/generation, visualization, prepared-data replay, provenance/I/O, and notebook/test execution |
| `tests/` | Existing meaningful unittest definitions with imports adapted to the reorganized implementation |

Public modules define their own notebook-facing functions, with purpose,
parameters/defaults, return values, prerequisite/error behavior, and material
file/preservation side effects in English docstrings. Helpers remain behind the
public modules and import no notebook-facing module, avoiding circular layers.
Existing implementation is divided into cohesive helper modules rather than moved
into one large helper file. No dependency or generic registry/framework was added.
Production Python files now live under `scripts/`; root `lab_data.py`,
`lab_setup.py`, and monolithic `lab.ipynb` were superseded, with no root forwarding
shims. Both current notebooks stay at the root for ordinary project imports.

All original behavior remains in scope: unchanged original input identity,
73,470 retained instances plus 115 removed original-row mappings, partial-overlap
preservation, all 606 original images, the protected 97-image test set, grouped
baseline/CV/final membership, and the same interactive controls. The first
notebook retains the exact-mask example and its treatment plus the related/shifted
image pair and cautious acquisition interpretation. The tests notebook calls real
Python checks instead of defining tests or printing fabricated pass summaries.

Actual source snapshots now cover both current notebooks and every production
module/helper plus pin/lock metadata. Source/module relocation changes provenance
and bundle IDs; membership CSV bytes, original manifest, and frozen test reference
must remain unchanged. Notebook execution is shared internally but each public
runner belongs to its notebook's associated script. Fresh kernels run in order
from the Lab root and save output/failure evidence separately:

```sh
uv run --locked python -c 'from scripts.data_preparation import execute_preparation_notebook; execute_preparation_notebook()'
uv run --locked python -c 'from scripts.testing import execute_tests_notebook; execute_tests_notebook()'
```

Preparation evidence goes to
`data/ground_truth/01_data_preparation.executed.ipynb` and its execution JSON.
Verification evidence goes to `data/checks/02_tests.executed.ipynb`, its execution
JSON, and separate actual environment/implementation/prepared-data reports.
Historical executed notebooks and immutable source/split bundles are preserved.
The README documents setup, direct public APIs, strict defaults, and explicit
pending-input test mode. Pending data is not reported as successful preparation.

Structural checks verified a single associated project import per notebook,
no notebook implementation definitions/outputs, substantive public entry-point
docstrings, and no root production `.py` files. Ruff lint/format and the adapted
15-test suite pass. Both work blocks passed once in fresh kernels: preparation
executed five code cells in order; the tests notebook executed six. The latter
actually ran MPS forward/backward arithmetic, all three lint/format/unittest
subprocesses, original-byte verification, and prepared-reference/provenance/split
replay. Current source fingerprints match the actual files; source notebooks
remain unexecuted. No dependency or interpreter changed.

Preservation checks against `data/structure-refactor/parent-baseline.json` confirm
unchanged raw CSV, established input manifest, and protected test-reference bytes;
input identity remains
`c51ee5e12fd963f7b53f4369707a2b90ff05315256379fe818896371c3600e38`.
The retained instance count is 73,470 with 115 removed records, all 606 images
remain, inventory content identity is unchanged, and every baseline/CV/final
assignment CSV is byte-identical to its prior version. Thus the original
411/98/97 baseline, three CV contexts, and 509-image final training context are
preserved. Only code/notebook provenance and resulting bundle IDs changed.

Current aggregate source identity:
`a3e9ce85192cc07d940cacfadb9e928c06dc83a73fe8ccbb30650e35ba7e67ad`.

| Purpose | Current split ID |
| --- | --- |
| Baseline holdout | `3db0232a278e0105b3411933eac64e98d3255ce1995f6510d6d02b6798ce805a` |
| Three-fold grouped CV | `fb782914656be7459cf7651e2707f806df9bf62f39fc65fa4f15cd8b5f53be09` |
| Full-development final fit | `82cc7bf0dfa8cb8196b5843de3a68e8e8c63ff81d94708bd2b7b9a78cdfc5b2b` |

Evidence: `data/structure-refactor/structure-checks.json`,
`preservation-checks.json`, and `execution-checks.json`, plus each notebook's
executed copy/execution report and the actual check reports under `data/checks/`.
All are within the effectively ignored data root. No data is tracked. The live
rendering/slider callback function ASTs are unchanged from the prior verified
version, and the adapted functional tests exercise the moved callbacks and
correct deduplicated counts. Prior live-browser evidence is reused; no claim of
a new live GUI run is made. Current headless widget creation succeeded in the
fresh preparation kernel. No model or CV training, MLflow setup, or future
notebook/helper placeholder was introduced.

No Git commits, pushes, merges, original-data changes, or archive changes were
made by the implementation subagent. The parent owns the lasting rules, living
brief, final integration review, and any Git publication. A successful notebook
execution or synthetic check is not a segmentation-quality finding.


#### Parent integration assessment of the structure revision

The parent applied the bounded `lab-review` assessment to the final associated
APIs, substantive public docstrings, thematic helper responsibilities, notebook
imports/definitions, actual execution reports, and data/reference/membership
preservation. The reviewed source is
`a3e9ce85192cc07d940cacfadb9e928c06dc83a73fe8ccbb30650e35ba7e67ad`.
Direct inspection confirmed the public functions are defined in the associated
module rather than merely re-exported, while notebook implementation definitions
and root production `.py` files are absent. The parent checked every recorded
source fingerprint and both ordered/error-free executed copies (five and six code
cells), the actual 15-test result, and prepared-data replay. Independent byte
checks against the parent's original baseline confirmed all fixed membership and
input invariants. Evidence is `data/structure-refactor/parent-acceptance.json`.

Outcome: **suitable for delivery**, with no further repair warranted. The single
improvement assessment did not manufacture extra changes or repeat unchanged
full executions. The recorded assessment is
`data/structure-refactor/parent-review.json`. Live UI evidence was reused only
for unchanged rendering/callback behavior. The user-requested initial assessment
of later milestones was delivered in chat only, without future implementation
or an additional saved architecture plan. The lasting rule is in `AGENTS.md`,
and this existing package record documents the actual current restructuring.
