---
name: lab-initialize
description: Guide an initial Lab idea into a concise LAB.md through focused questions, trade-offs, and recommendations. Use for whole-Lab framing or completing an unfinished brief, rather than routine work-package planning.
---

# Initialize a Lab brief

Locate the Lab root governed by `AGENTS.md` and resolve `LAB.md` there. Read the
user's idea, any existing brief, and relevant project artifacts. Create a missing
brief at that root; preserve existing decisions, findings, and plan/evidence links.
Apply the root's language, interface, documentation, and authority rules.

1. Extract what is already known before asking questions. Capture the investigation
   goal, scope and exclusions, useful outcomes/evaluation criteria, material
   assumptions, and relevant data/resource constraints. An exploratory Lab needs
   no artificial hypothesis. Reuse stated choices and root defaults; do not ask
   the user to select Python, Jupyter, or uv again without a material conflict.
   Apply the ignored data-root default without proactively asking whether to
   override it. Honor an explicit tracking choice already supplied by the user.
2. Resolve only gaps whose answers change the investigation. Order them by
   dependency and adapt to each answer. Ask **one material open question per turn**
   in the conversation's language, using this shape:
   - **Open question:** the concrete decision or missing information.
   - **Explanation:** why it matters and what the answer changes.
   - **Answer options and trade-offs:** meaningful alternatives with their benefits
     and costs; do not force three options. For a fact only the user can supply,
     ask for that fact instead of inventing choices or a recommended answer.
   - **Recommendation:** a reasoned choice when the available evidence supports
     one, including important assumptions or uncertainty.
3. Wait for the answer before the next question. Accept a custom answer, explicit
   delegation, or deliberate deferral. A recommendation or silence is not consent.
   Incorporate information supplied for other questions without asking it again.
4. Persist the initial description and each material answer in `LAB.md` as the
   dialogue progresses, so another session can continue. Distinguish confirmed
   choices, proposed defaults, unverified assumptions, and open/deferred points.
   Keep unknowns visibly unset. Preserve unaffected records; explain material
   revisions briefly instead of resetting the brief or copying the conversation.
5. Finish when the question, boundary, and evaluation approach are clear enough
   for the next decision or bounded task. Do not require every future detail to
   be settled. A sufficiently clear initial description needs no interview round.
   Summarize the resulting brief, remaining uncertainty, and a proposed next focus
   with its boundary; these are not execution evidence or permission to proceed.

An initialization-only assignment ends with the brief. Do not set up an
environment, install dependencies, create work-package plans, implement code,
or run an experiment as a side effect. A broader assignment may continue with its
already authorized activities once essential questions are resolved. This skill
is optional; direct work and package planning do not require a separate
initialization session or completion flag.
