---
name: lab-review
description: Critically review a Lab brief, one or multiple plans, implementation, method, reproducibility, or findings. Record supported conclusions and limitations without implying permission to implement.
---

# Review a Lab

Locate the Lab root containing `AGENTS.md` and `LAB.md`; follow its rules and
resolve paths from that root. Determine the requested review target and scope.
Read the question/criteria, relevant plans, actual artifacts, and evidence.

1. For a **brief or plan review**, assess whether the proposed work answers the question,
   assumptions and prerequisites are sound, scope is proportionate, steps are
   coherent, checks can distinguish outcomes, and stop conditions are suitable.
   For a brief, check that choices, assumptions, and open points are distinguishable;
   detailed steps are required only when reviewing an actual package plan.
   Consider simpler alternatives, missing baselines, leakage/confounds, resource
   needs, and overlap or dependencies between plans when relevant. Inspect code
   and data interfaces as needed; do not require results from an unrun experiment.
   Challenge unnecessary work, speculative abstractions, excessive infrastructure,
   and stale steps. Check that the plan follows the root's language/interface
   choices and separates the notebook interface from `.py` implementation.
2. For an **implementation or result review**, inspect critical logic, input
   identity, method, parameters/seeds, environment, and reproduction evidence.
   Check whether conclusions follow from observations and consider uncertainty,
   numerical tolerances, alternative explanations, and preserved behavior. Inspect
   the notebook/module boundary when used and flag hidden implementation or state.
   Compare the actual result with the assignment, including requirements omitted
   from plans. Completed steps, green tests, or agreeing reviewers are insufficient.
3. Verify missing or affected evidence within the assignment, reusing valid
   unchanged evidence. A review does not itself require an independent agent,
   a new process, environment setup, or a full experiment rerun. State limitations
   of a review that did not execute checks. Match review depth to the consequences
   of error; do not manufacture findings or refactorings when the result is sound.
4. Distinguish execution failure, missing evidence, unsupported interpretation,
   and a valid negative/inconclusive finding. Classify material findings and give
   actionable reasons. Never change the question or criteria to manufacture success.
5. Record the reviewed scope/state, findings, outcome, and limitations in the
   reviewed plan, or the owning `LAB.md`/plan for implementation/results. If the
   user explicitly requests no file changes, provide this record in the
   conversation instead. Otherwise, a review-only request permits recording the
   assessment. Give a reasoned conclusion, such as suitable to proceed, needs
   revision, blocked, or inconclusive. A conclusion is an assessment, not an
   execution authorization.

A review-only assignment ends with assessment and suggested repairs. Apply repairs
or continue to implementation only when those activities are already authorized.
No review is automatically triggered by creating a plan or editing code.
