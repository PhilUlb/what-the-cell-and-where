# 002 — Inventory, splits, and interactive ground truth

Status: planned; implementation is authorized after this plan is committed,
pushed, and merged from `codex/refactor/dev` into `codex/refactor/integrate` through
a pull request. The user confirmed a fixed
test set, a baseline train/validation holdout within the development pool, and
three-fold CV grouped by the full `sample_id`. Later final training starts from
scratch on the entire development pool. Exact holdout proportions and seeds
remain to be resolved. No split assignments or milestone-2 execution evidence
exist yet.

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
MLflow belong to milestone 3; prediction separation and scoring belong to
milestone 4. Crop generation, augmentation pipelines, broad EDA, alternative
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
- Open: exact test and baseline-validation proportions, split seeds, and the
  concrete standard splitting algorithm. Approximately 70/15/15 over all images
  remains a baseline proposal, not an accepted ratio. Resolve proportions and
  balance tolerances against group feasibility before generating assignments;
  the selected CV fold count is three, with no repeated CV assigned.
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

- [ ] **1. Reconcile prerequisites and resolve remaining split parameters.** Check actual
  files, the established input identity, and still-valid milestone-1 evidence.
  Check environment/Jupyter overrides before any dependency setup. Preserve the
  agreed protocol and resolve only the remaining proportions, seeds, and balance
  tolerances from group feasibility. Do not reopen the selected three-fold count
  or grouping rule as routine implementation choices.
- [ ] **2. Decode and check all original instance annotations.** Verify the
  source encoding convention; validate run pairs, integer values, bounds, shape,
  orientation, and nonempty instances. Preserve per-cell identities and original
  row references. Report duplicates and overlapping instance pixels explicitly;
  do not collapse overlapping annotations or silently repair/drop cells. Use
  small independently specified non-square fixtures to expose indexing and
  transpose errors, then visually check alignment on real images of each type.
- [ ] **3. Build the focused inventory and document grouping evidence.** Summarize image
  and instance coverage by cell type and acquisition metadata, repeated sample
  observations, and annotation anomalies. Inspect size/density only where it
  informs validation or the next modelling decision. Establish the meaning of
  sample/field/well/series identifiers using source evidence where available;
  distinguish documented semantics from naming-based inference. Document why
  the accepted exact-`sample_id` grouping is used and what dependencies it may
  leave across groups. Report material counterevidence rather than silently
  changing the rule.
- [ ] **4. Generate and persist all agreed contexts.** Split original images
  before crops/augmentation. First reserve and fingerprint the fixed test set
  with full-`sample_id` grouping; freeze its complement as the development pool.
  Then generate the baseline train/validation holdout, exactly three grouped CV
  folds on that pool, and the full-development final-training assignment. Aim
  for cell-type balance while preserving groups, and report realized image/group
  counts. Save/load all contexts through the common contract and assert identical
  test membership. Do not run training or tune using test outcomes.
- [ ] **5. Check split invariants and replay.** Assert unique membership and
  complete eligible-image coverage within each context, disjoint roles and
  groups, correct per-type coverage, and the selected protocol's fold/repeat
  semantics. Test rejection of deliberately leaking/invalid assignments. In a
  fresh process, reload the saved assignment and reproduce its identity from
  the recorded source/configuration and sorted inputs. Do not claim independence
  beyond the documented grouping evidence.
- [ ] **6. Add the interactive notebook viewer.** Supply image selection and an
  opacity slider from 0 to 1, stable distinguishable instance colors, image/cell
  metadata, and an unmasked original view. Keep callbacks/plot construction in
  the module. Prefer development images for representative visual exploration
  after splitting; automated integrity checks may cover all inputs. Save static
  examples spanning every cell type and sparse/dense or touching-cell cases.
  Loading should remain image-local rather than caching every decoded mask.
- [ ] **7. Verify and document the actual workflow.** Run the notebook in cell
  order in a fresh project kernel and save it separately under the data root.
  Verify real image-selection and opacity updates in a notebook frontend;
  headless execution alone does not establish widget usability. Reuse the
  existing execution approach with a small milestone-specific entry point if
  needed; preserve the documented environment-only setup behavior and previous
  evidence. Run Ruff and focused tests, verify effective data-root ignore rules,
  and document an ordinary noninteractive regeneration/check command that needs
  no agent. Record actual outputs and limitations in the owning documents.

- [ ] **8. Review, improve once, and publish the implementation commit.** Apply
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
| C1 | Inventory and annotation findings identify the established original inputs and account for all 606 images and 73,585 annotation rows, with any discrepancy resolved or explicitly blocking. |
| C2 | All original RLE instances undergo technical checks; focused independent fixtures and real overlays support correct decoding/orientation. Overlap/anomaly handling preserves the original instances and records limitations. |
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
