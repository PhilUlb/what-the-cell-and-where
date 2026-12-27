# Lab

A standalone Python-first workspace for a reproducible investigation. Start with
[LAB.md](LAB.md) and [AGENTS.md](AGENTS.md).

## When this workspace fits

Use this Lab for an investigation whose result is insight or evidence: dataset
exploration, algorithm/library/model comparisons, benchmarks, technical
reproductions, proofs of concept, and learning demonstrations. A negative or
inconclusive finding can be a useful result. A maintained application requiring
deployment, operations, or substantial architecture needs additional practices
beyond this lightweight Lab setup.

## Getting started

The Harness files have already been bootstrapped into this repository. Open this
directory in your coding agent and give it an assignment. For a new idea, describe
what you want to learn and optionally use `$lab-initialize`. For a known small
task, ask for `$lab-work` directly. Framing and planning need no Python environment
setup. Use the environment instructions below once setup or execution is part of
the assignment.

This project is independent of the source Harness checkout. No Harness package,
daemon, or global skill installation is required. Skills are local to this Lab's
`.agents/skills/`. In ChatGPT desktop, add this root as a local project's primary
folder and start a new chat there. A secondary folder or cloud project with
uploads alone does not establish automatic local skill discovery. See
[desktop projects](https://learn.chatgpt.com/docs/projects).

Use `@` to select skills in ChatGPT; Codex CLI/IDE use `$` or `/skills`. Check the
primary folder and restart the session/client if entries are missing. Other
agents may need their own discovery configuration. Repo scope controls discovery,
not a hard execution sandbox. See [skills](https://learn.chatgpt.com/docs/build-skills).

## Choose the work through your prompt

Five skills are provided under `.agents/skills/`:

- **lab-initialize:** clarify an initial idea and create or complete the Lab brief.
- **lab-plan:** plan or revise one or multiple bounded work packages.
- **lab-work:** set up, implement, run, and verify an assigned task; no plan needed.
- **lab-review:** assess the brief, plans, code, method, reproducibility, and findings.
- **lab-lessons-learned:** explain the explored concepts, methods, and results in an
  in-depth HTML reference.

For Codex, invoke `$lab-initialize`, `$lab-plan`, `$lab-work`, `$lab-review`, or
`$lab-lessons-learned`, or state the desired activity in ordinary language. Submit
these in the agent's chat, not in the terminal. The agent automatically loads the
matching skill for an ordinary-language assignment too: planning uses `lab-plan`,
implementation/execution uses `lab-work`, and assessment uses `lab-review`.
Explicitly asking not to use a skill takes precedence; the agent must not bypass
that opt-out by applying it through another route. Remaining working rules still
apply. Skill selection does not authorize an extra activity or phase.

If native invocation is unavailable, the agent can read and apply the local
`SKILL.md` when permitted, identifying that fallback honestly. When delegating,
pass the Lab root, applicable skills, and opt-outs to the worker explicitly.

Examples:

- "$lab-initialize Guide me from this idea to an initial LAB.md."
- "$lab-plan Prepare plans for data exploration and a baseline; stop before execution."
- "$lab-review Review plan 002 and record methodological concerns in that plan."
- "$lab-work Fix this data loader directly, without writing a plan."
- "$lab-lessons-learned Create an in-depth HTML reference using this Lab's existing code and evidence."
- "Plan, review the plan, then implement and review the baseline experiment."

There is no mandatory sequence or automatically triggered review. The current
assignment selects activities and scope. A saved plan is not execution permission.

## Recommended flexible workflow

1. Describe the question and use `lab-initialize` if it needs guided clarification.
   The agent records your choices and remaining unknowns in `LAB.md`.
2. Select a bounded task. Use `lab-plan` for explicit package steps/checks when
   useful, or move directly to `lab-work` for an already clear task.
3. Authorize the intended setup, implementation, and experiment run, naming a
   stopping point. For example, "run data exploration and stop before training."
4. Request `lab-review` for a critical assessment when needed. Specify whether the
   assignment also includes fixing findings or should stop after assessment.
5. Assess the evidence against the Lab question, update the checkpoint, then
   conclude or choose the next iteration. Further work remains your decision.
6. Optionally request `lab-lessons-learned` near the end to preserve the explored
   concepts, methods, and results in a detailed explanatory HTML reference.

Use the activities that help the task, individually or combined. There are no
automatic phase transitions, and direct implementation needs neither a separate
initialization session nor a written package plan. `LAB.md` remains the living
overall record in every case; the agent maintains it at meaningful boundaries.

## Guided initialization

Describe the investigation you have in mind. `lab-initialize` reads that description
and any existing context, uses choices already made, and asks one material open
question at a time. Each question explains its significance, offers meaningful
answer options with trade-offs, and gives a reasoned recommendation when possible.
You can give your own answer, delegate a choice, or defer a question. Facts that
only you know are requested directly rather than supplied as invented options.

The agent updates `LAB.md` after the initial description and each material answer,
distinguishing confirmed choices, proposed defaults, assumptions, and open/deferred
points. It preserves existing decisions, findings, and links. Unknowns stay unset;
clear input can be captured without further questions. Initialization-only work
ends with the brief, remaining uncertainty, and a proposed next focus. It does not
set up an environment, create package plans, or execute experiments.

Initialization is optional. `lab-plan` handles package-level planning from the
brief or a sufficiently clear current request. Direct implementation remains
available; neither path requires a separate initialization session or status flag.

## Language and interface defaults

Write all authored code, comments, documentation, and artifacts in English, even
when the conversation uses another language. This includes notebook prose,
reports, captions, labels, and tables. Preserve original inputs, verbatim
quotations, and exact external identifiers when translating them would alter the
evidence.

Use Python for implementation and a Jupyter notebook for the user-facing interface
unless the user requests something else. For Python, keep functions, classes, dataclasses,
algorithms, data preparation, plotting, and I/O in `.py` modules. Notebook cells
contain prose, imports, parameter values, public API calls, and result displays.
For example, a notebook imports `Parameters` and `run_experiment` from
`experiment.py`, supplies parameters, calls the function, and displays its result.
The definitions and processing remain in `experiment.py`.

A notebook and one module can suffice. A public API does not require an additional
adapter layer, service, or distributable package. Create files for the actual
investigation rather than scaffold an application or invent an example experiment.
Add only current dependencies, keep refactoring focused, and stop when the agreed
criteria are met. If saved steps are obsolete or their goal is already satisfied,
verify the current result and update the affected records before doing more work.

## Environment and checks

Use uv with this Lab's local `.venv`. Before setup, resolve conflicting
`UV_PROJECT`, `UV_PROJECT_ENVIRONMENT`, `UV_PYTHON`, `VIRTUAL_ENV`, and Jupyter
overrides so they do not select another Lab's environment.

```sh
uv sync --locked
uv run --locked python --version
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Python 3.14 is the initial default in `.python-version`. To select another
supported minor version, for example 3.13:

```sh
uv python pin 3.13
uv sync --locked --python 3.13
uv run --locked python --version
```

The starter metadata and universal lock support 3.12–3.15; the actual experiment
dependencies and hardware must also support the selected Python. For a stable
experiment, pin an exact patch version and record actual versions with evidence.
Use `uv add` or `uv add --dev` for intentional dependency changes, keeping
`pyproject.toml` and `uv.lock` together. Narrow `requires-python` when a specific
experiment requires it, refresh the lock, and rerun affected checks. Ordinary
reproduction uses `--locked` and does not upgrade dependencies automatically.

This Lab is not installed as a package and has no build backend. Add a test
framework only for meaningful tests; script assertions can suffice. Ruff checks
code quality, not scientific correctness. Run the actual experiment and relevant
tests separately and report any checks not run. No hooks are installed.

## Plans, progress, and reviews

`LAB.md` is the mandatory, concise living brief, maintained by the agent throughout
the Lab even when no plans are used. It owns the question, overall criteria,
Lab-specific decisions, assumptions, open points, checkpoint, next focus, plan
links, findings, and limitations. Keep it current at
meaningful milestones, work boundaries, and handoffs; it is not a chat transcript
or an append-only diary.
For larger or explicitly requested packages, create `plans/001-slug.md`,
`plans/002-slug.md`, and so on. Inspect existing files and use the highest numeric
prefix plus one. Preserve IDs and finished plans, revising the same file when a
package changes. Multiple plans are supported, and small tasks need no separate
plan. The living brief remains in use in both cases.

A plan holds scope, ordered checkboxes, completion checks, stop conditions, and
outcomes/evidence. Record a requested plan review in that plan with reviewed state,
findings, conclusion, and limitations. Code/result reviews belong to the owning
`LAB.md` or plan. Update at meaningful boundaries; avoid duplicate checklists.
If the user explicitly requests no file changes, provide the review record in
the conversation instead. Review-only work otherwise permits documenting the
assessment, while implementation repairs require authorization.

## Lessons-learned HTML reference

Request `$lab-lessons-learned` when you want an in-depth, standalone explanation
of what this investigation explored and found. The default destination is
`reports/lessons-learned.html`; you can specify another path. A reader should be
able to understand the concepts, methods, and results without the chat history.
This is a subject-matter reference, distinct from a retrospective about the coding
process.

The report follows **Introduction / Background, Methods, Results, and Discussion**.
Each section opens with a short, fully written overview and provides collapsible
deep dives for the detailed explanation. Claims link to relevant code and actual
evidence. Figures and tables can be embedded when they help explain the work;
uncertainty, limitations, missing evidence, and negative or inconclusive results
remain visible.

The HTML embeds the narrative, styles, and included media for offline reading.
Links to code, data, and generated artifacts still need their referenced local
files or accessible URLs. Share those files with the HTML when readers need the
complete evidence trail. The skill and layout are available immediately, but no
placeholder report is generated during bootstrap.

Reporting is optional and user-requested; it is not a Lab closure requirement.
A report request uses the existing record and does not authorize experiments,
reruns, implementation changes, or publication. Include any needed additional
work explicitly in the assignment or rely on existing scoped authorization.

## Reproduce the experiment

**Unset:** no experiment or reproduction command exists yet. During actual work,
replace this paragraph with the real noninteractive command from the Lab root,
declared input preparation, external prerequisites, parameters/seeds, checks,
and output locations. For the default notebook interface, the command executes
the notebook in a fresh kernel from this Lab's environment and saves its output
separately. A small experiment-specific Python reproduction script can coordinate
this when needed. For a user-selected script interface, a direct fresh-process
`uv run --locked python ...` command can suffice. Verify the actual command from
the documented starting state.

Record data source and identity, checksums when useful, producing commands,
environment, observations, uncertainty, limitations, and justified tolerances.

Use `data/` as the common parent for all inputs and data outputs, including raw,
reference, processed, and intermediate data, executed evidence, exported figures,
diagrams, and tables. For example, use `data/inputs/` and `data/outputs/` when needed;
no subdirectory structure is mandatory. Small or easily regenerated exports follow
the same rule. Keep code, source notebooks, and explanatory documents such as
`reports/lessons-learned.html` outside this data root. Do not create placeholder
data directories during bootstrap or initialization.

The entire `/data/` directory is ignored by default. If another data root is
explicitly selected, the agent ignores that whole directory too. Ask to track all
or selected data files when you want an exception; the agent updates the relevant
ignore rules, verifies the Git behavior, and records the choice in `LAB.md`.
Initialization does not proactively ask you to opt out. Already tracked files
are preserved; adding an ignore rule does not remove them from Git. Ignored
evidence still needs durable storage or a documented regeneration path, with
identity, paths, commands, and findings kept in the Lab records. Do not publish
secrets.

## Notebook interface setup

When notebook work is assigned, add the tools needed for the real notebook, for
example the execution dependencies and a local kernel:

```sh
uv add --dev nbclient nbformat ipykernel jupyter-client
uv run --locked python -m ipykernel install --prefix .venv --name lab --display-name Lab
```

For a browser UI, add `jupyterlab` with `uv add --dev jupyterlab` and start it with
`uv run --locked jupyter lab`. An editor's notebook interface can use the same
project environment. Bootstrap alone installs neither tools nor placeholder
notebooks; a user-selected script-only Lab does not need notebook dependencies.

Keep the kernel local to this Lab's environment, and reinstall after changing
Python or moving/recreating `.venv`. Interactive exploration may reuse kernel
state and record provisional observations; distinguish those from verified
results. A notebook verification or reproduction command must select
that kernel, use the Lab root as working directory, start a fresh kernel per
notebook, execute cells in order, and fail on unexpected errors. Save executed
notebooks under the chosen data root, for example `data/outputs/`, including
failure evidence where useful; preserve the source notebooks. Document and verify
the actual command and kernel identity. A prior interactive session is not
reproduction evidence.

## Origin and local ownership

`.lab-harness.json` records the originating source commit and bootstrap time.
It describes initial provenance, not continued equality after local changes.
This Lab has no runtime dependency on the source checkout. Adapt its rules and
files to the investigation. Re-running the bootstrapper is not an update/merge
mechanism: edited managed files other than `.gitignore` conflict by default,
while explicit `--overwrite` replaces them in full. An existing `.gitignore` is
always merged from existing then template lines with exact-line deduplication,
even with `--overwrite`; semantic overlaps are not resolved. Preserve findings
and local setup before replacing other files.
Git initialization, commits, pushes, and other external changes are separate
authorized operations; the bootstrapper performed none of them.
