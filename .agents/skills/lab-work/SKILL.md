---
name: lab-work
description: Set up, implement, run, or continue an authorized Lab task, directly without a plan or using selected plans and steps. Validate the affected work and record progress and evidence.
---

# Work on a Lab

Locate the Lab root containing `AGENTS.md` and `LAB.md`; follow its rules and
resolve paths from that root. Read the current assignment, relevant records,
code/data, and observed tool state. A plan or prior review is not a prerequisite.

1. Identify the authorized task or plan range, criteria, and stop conditions.
   Reconcile saved progress with actual artifacts. A saved next step does not
   select work. Recheck whether the task is still needed and the approach remains
   valid; verify existing solutions and revise stale plans within scope. Resolve
   routine implementation details within the assignment.
2. Make the smallest complete change, reusing existing code and standard tools.
   Follow the root's language/interface choices. For the Python default, put
   functions, dataclasses, processing, plotting, and I/O in `.py` modules; notebook
   cells call the public API and display results. Keep that API small. Follow the
   README's uv conventions, adding dependencies only for current work. Keep all
   data inputs, intermediate data, outputs, and exported plots/tables under the
   common data root (`data/` by default), including easily regenerated artifacts.
   When creating that root, ensure the whole directory is in `.gitignore` unless
   the user explicitly overrides it. Respect an override for all or selected files
   and verify Git's effective ignore behavior; do not silently force-add data.
   Keep code and explanatory documents outside the data root. Record material
   choices and reproducible evidence paths without introducing a plan for process.
3. Run relevant checks and authorized experiments. Interactive exploration may
   reuse state and record provisional observations. Use fresh processes/kernels
   for result verification and reproduction, reusing valid unchanged evidence.
   Assess results against the criteria, preserving failures and negative findings.
   Avoid placeholder tests, unrelated refactoring, and redundant unaffected runs.
   Stop when criteria are met or a supported negative/inconclusive result is
   reached. Diagnose stalled work instead of repeating identical failures.
4. Record detailed progress, checks, and evidence in the selected plan when one
   exists; otherwise keep an appropriate checkpoint in `LAB.md`. Keep overall
   findings in `LAB.md` and changed setup/reproduction in `README.md`. Link facts
   rather than duplicating them. Do not invent a successful reproduction command.
5. Use `lab-review` when review is included in the assignment. Address findings
   within the authorized scope. At a requested boundary or interruption, report
   completed work, actual verification, limitations, and the next possible action.

Direct implementation is a normal entry point. Do not create or review a plan
automatically, and do not start an unassigned package after finishing this one.
