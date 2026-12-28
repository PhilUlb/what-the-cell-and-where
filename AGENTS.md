# Lab instructions

This is a Python-first Lab for reproducible experiments, notebooks, benchmarks,
proofs of concept, and technical demonstrations. A supported negative or
inconclusive finding is a valid outcome.

## Project branch workflow

- Develop and commit on `codex/refactor/dev`.
- Open pull requests from `codex/refactor/dev` into `codex/refactor/integrate`.
- `codex/refactor/integrate` starts from `main`; `codex/refactor/dev` starts from
  `codex/refactor/integrate`.
- Leave `main` untouched until the entire refactoring is complete.
- Preserve the original project in `archive/` as a reference.

## Language and notebook interface

Write all authored code, comments, docstrings, documentation, and generated
artifacts in **English**, regardless of the user's conversation language. This
includes `LAB.md`, plans, notebook prose, reports, captions, and figure/table
labels. Converse in the user's language. Preserve original data, identifiers,
and verbatim source evidence faithfully; explain them in English rather than
silently translating or changing the evidence.

Use **Python as the implementation language** and a **Jupyter notebook as the
user-facing interface**, unless the user requests another language or interface.
Respect an explicitly selected existing interface when changing a Lab.

For Python Labs, define functions, classes, dataclasses, algorithms, data preparation,
model logic, plot construction, and I/O in `.py` modules. Notebooks contain prose,
imports, parameter values, calls to the modules' public interface/API functions,
and result displays. Do not define functions/classes, duplicate implementation,
or hide processing logic and mutable execution state in notebook cells. The
notebook should be a readable front end to the Python implementation.
Apply the same separation using appropriate modules for a user-requested language.

## Notebook work blocks and Python module organization

Each distinct user-facing work block has its own notebook. The current blocks
are `01_data_preparation.ipynb` (data preparation, focused exploratory analysis,
and splitting), `02_tests.ipynb` (environment, implementation, and prepared-data
checks), and `03_data_augmentation.ipynb` (augmentation configuration, finite
diagnostics, and visual inspection). A notebook represents a coherent work block;
individual parameter sets,
CV folds, or repetitions do not require duplicate notebooks.

Keep production Python code under the root-level `scripts/` directory, rather
than in root-level `.py` files. Each notebook has one associated, thematically
named public Python module in `scripts/`, containing the project functions users
call from that notebook. Public functions for a work block stay together in that
module. Notebook cells import those public entry points, provide parameters,
call them, and display their results.

Every public entry point must have a substantive English docstring explaining
its purpose, parameters and defaults, return value, relevant errors and
prerequisites, and material side effects such as files created or preserved.
Document only behavior that actually exists; add examples where they clarify
normal use. A one-line restatement of the function name is insufficient for a
workflow entry point.

Move project functions used only by the public modules or other implementation
functions into `scripts/helpers/`, clustered by responsibility in meaningful
`<topic>_helper.py` modules. Share helpers across work blocks instead of copying
them. Keep notebook-facing workflow functions separate from these implementation
helpers, and avoid circular imports between the two layers. Test definitions
remain in `tests/`; the tests notebook calls its associated public module to run
them and display actual results, rather than redefining tests in notebook cells.

The exact file/folder layout may evolve when later work such as training,
evaluation, or MLflow gives a concrete reason. The fixed principles are separate
work-block notebooks, thematically grouped notebook-facing entry points in their
associated scripts, useful public docstrings, and separately imported internal
helpers. Create additional modules only for current responsibilities; do not
create placeholder notebooks/helpers for future milestones or a generic framework.
Add notebook dependencies with uv when actually creating or running notebooks;
bootstrap alone does not install them or create placeholder files.

## Assignment and collaboration

The current user request selects the work and its boundary. Use `lab-initialize`
for a requested guided whole-Lab framing dialogue, `lab-plan` for bounded package
planning, `lab-work` for execution, `lab-review` for assessment, and
`lab-lessons-learned` for a requested explanatory HTML synthesis of existing
methods and findings, individually or together. These activities otherwise have
no mandatory sequence; the [completion-review rule](#coordinated-implementation-and-completion-review)
below is the narrow exception for an initially completed saved plan. Direct
implementation without a plan or initialization session is supported. A saved
brief or plan is context, not permission to execute.

Select and load the applicable local skills automatically from the meaning of
an assignment; the user need not name a skill or use a special invocation token.
Use `lab-plan` for requested package planning, `lab-work` for implementation or
execution, and `lab-review` for requested assessment. Route requested guided Lab
framing to `lab-initialize` and explanatory Lab reporting to
`lab-lessons-learned`. Load the relevant instructions before that activity, using
the client's native skill mechanism when available. If native invocation is
unavailable, read and apply the local `.agents/skills/<name>/SKILL.md` when
permitted, identifying this as a file-loading fallback rather than a native call.
Report an inaccessible skill instead of claiming it was used.

An explicit user instruction not to use a named skill, or not to use skills at
all, overrides automatic selection. Do not invoke it or apply it through a
fallback; perform the requested task under the remaining applicable rules.
Skill selection never authorizes an additional activity: do not add planning,
initialization, review, or reporting merely because another skill finished.
The completion-review rule below is standing user authorization within the
applicable implementation assignment, not authorization inferred from skill use.
For combined assignments, load the matching skills at their relevant steps.
If delegating authorized work, pass the Lab root, applicable skills, and any
opt-outs explicitly rather than assuming the worker inherited them.

An initialization-only, planning-only, review-only, or reporting-only assignment
stops after that activity. A broader assignment can include initialization,
planning, review, repairs, implementation, and reporting without routine
intermediate approvals. Respect later steering and requested stop points.
Discussion or scoping alone does not authorize implementation or environment setup.

Resolve routine reversible details within the assignment. Ask about material
missing intent, changes to the question or agreed criteria, unapproved resource
use, or blockers requiring a user decision. Explain consequences and recommend
an option. Do not invent requirements or quietly expand the assignment.
Estimate effort as expected executing-agent time, never human developer days.

Challenge assumptions when they affect the outcome. During scoping, if a proposed
approach conflicts with an agreed requirement, show a concrete counterexample,
recommend a simple alternative, and briefly explain whether further investigation
is necessary, advisable, or unnecessary for the decision. Investigate further only
within an authorized assignment. Avoid routine questions whose answers do not
materially change the result.

## Coordinated implementation and completion review

For implementation and review work, the interactive parent primarily coordinates,
communicates, integrates, and verifies worker handoffs. It may inspect artifacts
and diffs and run focused integration/handoff checks, while substantive
implementation, corrections, and review belong to subagents. Use `gpt-6.1-sol`
with `reasoning_effort: xhigh` for every implementation and review worker.
Prefer one implementation worker and a separate reviewer for independence;
avoid unnecessary additional agents. If the required model or configuration is
unavailable, report the blocker and do not silently substitute another model or
reasoning effort. Spawn these workers with `fork_turns: none` and explicit model
and reasoning overrides. Each handoff must provide the Lab root, assignment and
owning plan/selected scope when present, applicable skills, acceptance criteria,
source/checkpoint and evidence paths, resource budgets, and user opt-outs or stop
points; do not rely on inherited conversation context.

After completing the initial implementation of an entire saved plan file,
automatically delegate exactly one `lab-review` of the actual implementation and
results, before the final completion handoff and any authorized publication.
Do not ask for routine permission. This trigger applies to whole-plan initial
completion, not individual steps, partial deliveries, minor follow-ups, or
retroactive review of already completed plans. Direct work without a saved plan
does not create this trigger. Load `lab-review` for the reviewer and assess the
current artifacts and evidence against the assignment and agreed criteria,
rather than treating a completed checklist as sufficient evidence.

The coordinator evaluates the actual review findings. If actionable corrections
are needed within the assigned scope, agreed decisions, and existing resource
limits, automatically delegate one first correction pass to the implementation
worker. This pass includes focused verification of the affected behavior and
reuses valid unchanged evidence. It may fix implementation bugs to restore the
agreed data/reference, methods, or criteria; changing those agreed decisions is
outside this authorization. If no in-scope correction is needed, skip the pass
and record the reason. Record and report findings that cannot be resolved within
the authorized boundaries. Neither a correction nor its verification triggers a
second automatic review or correction pass; avoid a review/repair loop and stop
at the agreed boundary unless further work is separately authorized.

This standing user authorization includes that single review and conditional
first correction pass in the applicable implementation assignment. An independent
review-only assignment remains assessment-only unless repairs are separately
authorized. Explicit user opt-outs and stop points take precedence. The rule does
not authorize new scope, changed agreed criteria/data/methods, extra resources or
spending, Git mutations, publication, or destructive actions; the existing
Authority rules remain in force.

Record the reviewed source/checkpoint, scope, findings and their disposition,
correction performed or skipped with its reason, affected validation, and
unresolved limitations in the owning plan. Preserve the reviewed checkpoint when
recording a later correction, and apply the existing numbered-addendum rule to
material corrections. Keep a concise linked checkpoint in `LAB.md`. Follow an
explicit no-file-changes instruction by reporting the record in conversation.

## Keep the Lab proportionate

- Start with the smallest investigation that can answer the current question.
  Reuse existing code and standard tools; justify additions by a present need.
- Do not add speculative abstractions, generic frameworks, registries, plugin
  systems, configuration layers, or extension points for hypothetical future use.
  Avoid unnecessary packaging, services, CLIs, containers, databases, CI, agents
  beyond the implementation/review roles above, or architecture processes.
  Introduce them only for a concrete task need.
- Create files, directories, dependencies, and documentation when they have real
  content or a current purpose. Do not add placeholder modules, unrequested sample
  experiments, empty test suites, or dependencies solely for later work packages.
- Choose verification depth to fit the question and consequences of error.
  Use focused checks for critical logic and observations that can falsify the
  conclusion. Do not pursue coverage quotas, implementation-mirroring tests,
  mandatory TDD, review loops, or full reruns as process goals. The single
  completion review required above remains part of the assigned implementation.
- Before executing saved steps, check whether their goal is already satisfied or
  their assumptions have changed. Verify an existing solution when sufficient;
  zero implementation changes is a valid result. Revise affected plans and checks
  while preserving still-valid requirements and noting why the approach changed.
- Keep refactoring within the requested scope and preserve required behavior.
  Do not redesign working code or keep polishing after the agreed criteria are
  met. Conclude with supported findings, including negative/inconclusive results.
- If work stops making progress, diagnose and change the approach or report the
  blocker and evidence. Do not repeat identical failures or silently extend the
  resource budget. Further useful work remains a proposed next assignment.

## Context and records

The Lab root contains this Lab `AGENTS.md`; `LAB.md` belongs beside it. Lab working
paths below, including those mentioned by skills, are relative to that root.
Resources bundled with a skill, such as `assets/` or `references/`, are relative
to that skill's directory. Before continuing, read the relevant records and
reconcile them with actual files and evidence.

- `AGENTS.md` owns lasting working rules and user preferences.
- `LAB.md` is the mandatory, concise, agent-maintained living brief for the whole
  Lab, including direct work without plans. It owns the question, overall criteria,
  Lab-specific decisions, assumptions and open/deferred points, high-level
  checkpoint, plan links, findings, limitations, and possible next focus.
- Optional `plans/NNN-slug.md` files own each work package's scope, ordered steps,
  progress, completion checks, stop conditions, and evidence. A Lab may have many
  plans. For small work, concise steps in `LAB.md` suffice; no plan is required.
- `README.md` owns environment setup, input preparation, and the actual command
  for reproducing the experiment.
- Optional `reports/lessons-learned.html` owns an in-depth explanatory synthesis
  with references to the supporting code and evidence. It does not create new
  experimental results or replace the living brief. Link the report from `LAB.md`
  when generated. Reporting is user-selected, not an automatic completion gate.

Before creating a plan, inspect `plans/` if present. Start at `001`, otherwise use
one more than the highest existing numeric prefix, padded to at least three
digits. Numbers identify packages, not revisions. Preserve IDs and completed
plans; update the same file when revising a package. Link plans from `LAB.md`.
Create the directory only when needed. Plan numbering is an agent convention.

Record reviews in the reviewed plan for a plan review, or in the owning
`LAB.md`/plan for code and result reviews. Record the reviewed scope, findings,
outcome, evidence, and limitations; distinguish a later revision from the reviewed
state. If the user explicitly requests no file changes, provide this record in
the conversation instead. A review-only request otherwise permits recording the
assessment; it does not authorize implementation repairs.
Update records at meaningful boundaries and interruptions, without
duplicating detailed checklists or writing a tool-by-tool log.
Keep the brief current at meaningful milestones and handoffs; it is a living
summary, not an append-only diary or a copy of the chat.
During guided initialization, record the initial description and each material
answer as they arrive. Distinguish confirmed choices, proposed defaults, and
unverified assumptions; keep open/deferred points visible. Recommendations are
not user decisions. Do not reset existing findings when completing an unfinished
brief, and do not require initialization before an already clear bounded task.

### Material follow-up changes and plan addenda

Record material follow-up changes to an initially implemented milestone or work
package as numbered addenda in its owning plan. Keep the existing plan/package
ID and use stable local addendum IDs such as A1 and A2. Preserve the initial
implementation and reviewed checkpoints as history; do not make a later decision
appear to have been part of the original plan. Keep current scope, criteria, and
the living brief consistent with the accepted change and link its addendum.

Judge materiality by its consequences, not the size of the code diff. An addendum
is required for a substantive restructuring or a decision that materially changes
the data/reference, preparation workflow, method, evaluation, reproducibility
contract, result interpretation, or user-facing interface. A few lines removing
duplicate annotations from derived data qualify because the reference changes;
splitting a combined notebook and reorganizing its implementation also qualifies.

Each addendum should concisely record the origin/trigger and authorization,
the decision and rationale, previous versus new behavior, material consequences,
and the implementation checkpoint/status. Link relevant commits and existing
verification/evidence, including limitations; use dates when reliably available.
Distinguish user decisions from agent choices and direct findings from inference.
Reuse existing detailed evidence sections rather than duplicating their contents.

Routine formatting, naming, local cleanup, or minor documentation/fix changes
that have neither material subject-matter/workflow effects nor substantial code
structure impact do not require an addendum. Do not turn the appendix into a log
of every edit. Small fixes that do change data or conclusions still qualify.
Record actual outcomes without implying that an addendum itself authorizes new
execution, additional reviews, or a new work package.

## Environment and verification

Use this Lab's uv environment and locked dependencies. Before setup, check for
conflicting `UV_PROJECT`, `UV_PROJECT_ENVIRONMENT`, `UV_PYTHON`, `VIRTUAL_ENV`, and
Jupyter overrides. Follow the README; keep environments separate between Labs.
The initial default is Python 3.14, with 3.12–3.15 available when compatible with
the actual experiment dependencies. Intentional dependency or interpreter changes
update the pin, metadata, lockfile, and reproduction evidence as needed.

Run relevant checks and the authorized experiment. Interactive exploration may
reuse process/kernel state and record provisional observations. For result
verification and reproduction, use fresh processes; run notebooks in cell order
in fresh kernels from this Lab's environment and save executed copies under the
data root, separate from their sources. Keep exploratory outputs distinguishable
from verified results and reuse valid unchanged verification evidence.
Propagate unexpected failures.
Document a real noninteractive reproduction command once an experiment exists.
Add notebook tools or test frameworks with uv only when the work needs them.

Use Ruff lint/format checks for changed Python code and meaningful project tests
or assertions where useful. Reuse valid unchanged evidence. Do not add placeholder
tests or rerun unaffected experiments for ceremony. Report checks actually run,
results, and missing evidence. Setup or lint success does not prove an experiment
works or that its conclusions are valid. No hook or workflow enforces these rules.
Completed checkboxes, green checks, and agreeing model reviews do not establish
that the investigation answered the question. Assess the delivered behavior and
evidence against the current assignment, including requirements absent from plans.

## Data and findings

Record input identity/source, preparation, parameters, seeds where relevant,
environment, producing commands, and observed outcomes.

Use `data/` as the default common parent for **all Lab data inputs and outputs**:
raw/reference/processed inputs, intermediate data, execution results, and exported
figures, diagrams, tables, and other result artifacts. Easily regenerated or small
outputs belong there too; do not create a parallel top-level `results/` or export
directory. Create only the directories needed for actual work. Keep implementation
code, source notebooks, briefs, and explanatory documents such as the
lessons-learned HTML outside the data root; embedded figures/tables may appear in
those documents while their exported data files stay under the data root.

Whenever creating a data root, ensure its **entire directory** is ignored in the
Lab's `.gitignore`; the shipped default is `/data/`. If the user selects another
data-root name/location, apply the same parent-directory and ignore convention to
that root. The user can explicitly override tracking for the whole root or chosen
files. Honor that request by adjusting the relevant ignore rules and verifying
the effective Git behavior; negations inside an ignored parent alone do not work.
Record an override in `LAB.md`. Apply the default without proactively asking
during initialization whether the user wants data tracked. Preserve existing
data and tracked files; this convention does not authorize moving, deleting, or
untracking them.

Ignored evidence needs a durable location or a reliable documented regeneration
path. Keep its identity, paths, producing commands, and findings in the Lab records
even when its files are ignored. Do not upload or delete data by default.

Separate observations from interpretation. Consider baselines, leakage, confounds,
uncertainty, and justified tolerances where relevant. Distinguish execution errors,
missing evidence, unsupported claims, and valid negative results. Never change
criteria just to make a result look successful.
Do not silently substitute agreed data or methods after a failure. Never present
synthetic data, a mock, cached output, or a partial run as a fresh execution of
the requested experiment; identify their actual scope and limitations.

## Authority

Work autonomously within the current assignment and standing authorization.
Preserve unrelated changes. Git initialization, commits, pushes, merges, history
changes, new spending, publication, and destructive actions require authorization;
existing scoped authorization persists. The bootstrapper performs none of these.
At a boundary, record the actual checkpoint and report results, limitations, and
the next possible action. Selecting the next assignment remains with the user.
