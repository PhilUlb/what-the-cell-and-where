---
name: lab-plan
description: Plan or revise one or multiple bounded Lab work packages and their completion checks. Use for task decomposition and next-step planning; lab-initialize handles a requested whole-Lab framing dialogue.
---

# Plan Lab work packages

Locate the Lab root containing `AGENTS.md` and `LAB.md`. Follow its rules and
resolve `plans/` and all project paths from that root, not this skill directory.
Read the current request, relevant plans, actual artifacts, and existing evidence.

1. Identify the requested package(s) or next task, using the Lab question and
   criteria already stated in the brief or current request. Check scope,
   prerequisites, assumptions, and boundaries; ask only material task-level
   questions. Compare the simplest useful approach and whether existing artifacts
   already satisfy the goal. Do not reopen whole-Lab choices for routine planning.
2. Keep the relevant `LAB.md` context, checkpoint, and links current. Small tasks
   may keep concise steps there. A sufficiently clear request can be planned even
   with an unfinished brief; capture known context and essential open points
   without requiring a separate initialization session. Use `lab-initialize` when
   the user requests guided whole-Lab framing. Make material changes to agreed
   Lab goals or criteria explicit rather than silently rescoping the investigation.
3. When requested or useful, create one or multiple bounded work-package plans
   in `plans/NNN-slug.md`. Inspect existing filenames, start at `001`, then use
   the highest existing prefix plus one. Preserve IDs and revise existing packages
   in place. Multiple plans do not imply a scheduler or automatic execution order.
4. Each plan records goal/scope, assumptions and prerequisites, ordered checkboxes,
   completion checks, specific stop conditions (or explicitly none), and a place
   for outcomes/evidence and any requested reviews. Link it from `LAB.md` and move
   expanded package checklists out of the brief. Plan detail should fit the task;
   keep distant work coarse and detail the next package when needed. Use the root's
   Python/notebook defaults and keep implementation in `.py` modules. Do not plan
   extra architecture or infrastructure without a current need.
5. Summarize the plan(s), assumptions, and possible next action. Review only when
   the assignment includes it; use `lab-review` with the plan as its target.

A planning-only request stops here. Do not set up dependencies, implement code,
or run the experiment as a side effect. A broader assignment may proceed to its
other authorized activities without another routine approval.
