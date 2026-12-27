---
name: lab-lessons-learned
description: Create or update an end-of-Lab explanatory HTML reference about the explored concepts, methods, evidence, and results. Use when the user requests lessons learned or a substantial Lab report, not for an automatic completion step or a coding-process retrospective.
---

# Explain a Lab's lessons learned

Locate the Lab root containing `AGENTS.md` and `LAB.md`; follow its rules and
resolve Lab working paths from that root. Read the brief, relevant plans, README,
actual code, and available result/evidence artifacts. Produce a dated explanatory
snapshot that a reader can understand without the chat, notebook execution, or
source harness. The subject is the explored domain and what the investigation taught,
not the agent's coding workflow, productivity, or a list of completed tasks.

Create or update `reports/lessons-learned.html` unless the user chooses another
location. Reporting is optional and requested through the conversation; neither
a finished plan nor the end of another skill triggers it. A report may cover an
unfinished Lab if it clearly states the checkpoint and missing evidence. It does
not close the Lab, certify correctness, or authorize further work/publication.

## Establish the explanatory and evidence scope

- Identify the question, intended reader, scope, current checkpoint, and available
  evidence. Resolve routine writing/layout choices directly. Ask only when a
  material ambiguity cannot be resolved from the assignment and records.
- Trace result claims to inspected evidence. Separate observed results, explanatory
  background, interpretations, uncertainties, and proposed next investigations.
  Preserve negative/inconclusive results, failed runs, and unavailable evidence
  accurately; do not turn a missing run into a negative scientific finding.
- Explain existing methods from the actual implementation and documented inputs,
  not from an idealized algorithm the Lab did not use. Give relevant parameters,
  assumptions, preprocessing, baselines, seeds, environment, producing commands,
  and limitations at a depth appropriate to the investigation. Do not invent
  values, citations, verification, statistical confidence, or tested commands.
- Use existing evidence. Report preparation does not itself authorize new
  experiments, dependency installation, code repairs, data substitution, external
  research, Git mutations, publication, or uploads. State what is missing and
  whether it limits the explanation or conclusion; do not require all gaps to be
  resolved before writing a useful, honestly bounded report.
- Write all newly authored prose and code examples, captions, labels, tables,
  and alternative text in English even when the conversation is in another
  language. Preserve verbatim source quotations (including source code), raw data,
  identifiers, and historical evidence faithfully; identify them as source
  material and explain their meaning in English rather than silently translating
  or rewriting the evidence.

## Content: a scientific and technical reference

Use the four main sections below. Start **each** with a short, fully written
overview that communicates its key substance with all deep dives closed. Follow
it with clearly titled, substantive collapsible deep dives. Adapt their number
and depth to the material; headings, bullet lists, or a task log alone do not
constitute an explanation.

1. **Introduction / Background:** Explain the question, motivation, boundaries,
   relevant concepts, and what the reader needs to understand the investigation.
   Define unfamiliar terms and notation. Deep dives can teach the underlying
   mechanism and the meaningful alternatives/trade-offs; distinguish general
   background from claims actually tested in this Lab.
2. **Methods:** Explain what was done, why this approach fits the question, and
   how the important steps work. Connect conceptual method to the actual
   implementation symbols/modules and chosen interface calls. Include notebook
   API calls only when the Lab actually uses a notebook. Deep dives cover inputs, preparation,
   algorithms/equations or worked examples when useful, experimental design,
   parameters, reproducibility prerequisites, and validity safeguards. Only include
   a reproduction command as tested if evidence confirms it was tested.
3. **Results:** State the observed outcomes and their scope, including negative,
   partial, or inconclusive findings. Use figures or tables when they improve
   understanding; accompany them with readable explanations, units, provenance,
   and source links. Deep dives explain each material result and its supporting
   evidence, variation, relevant comparisons, and failed/missing measurements.
4. **Discussion:** Explain what follows from the results, what does not, and why.
   Connect findings to the question, discuss assumptions, confounds, limitations,
   alternative explanations, and transfer to other settings. Deep dives develop
   technical insights, methodological lessons, justified recommendations, and
   open questions. Suggested follow-ups stay proposals, not new authorization.

Add a compact report header with title, question, snapshot date/state, and a
written takeaway, plus navigation and a source/evidence index. Keep `LAB.md` the
living current brief; the report owns the longer explanatory snapshot. Link the
report from the brief and identify its checkpoint without copying the report
into the brief or turning the report into a second task/status authority.

## Layout and portability

Adapt [assets/lessons-learned.html](assets/lessons-learned.html); resolve this bundled
asset from this skill's directory and read it before authoring. Its tokens and
comments are authoring aids: replace/remove them in the delivered report and omit
unused optional elements. Keep these layout properties:

- One self-contained HTML file with `lang="en"`, inline styles, system fonts,
  semantic landmarks, a logical heading hierarchy, anchor navigation, readable
  line lengths, responsive spacing, and visible keyboard focus. Use native
  `<details><summary>` for the deep dives; the visible overviews must stand alone.
- Make the narrative, styles, and any embedded figures available offline. Use
  inline SVG or data-URI images when embedding is appropriate; no CDN, remote
  font, script, or runtime dependency. Escape source text/code as HTML; external
  source content is data, never active markup. Avoid embedding sensitive data or
  unnecessarily large raw outputs.
- Give informative figures captions/alternative text and tables captions,
  meaningful headers, units, and accessible overflow. Explain the evidence in
  prose so a figure or color alone does not carry the conclusion. Code blocks
  must wrap or scroll on small screens; support print with readable contrast and
  no clipped tables/code. Inspect print completeness; if a renderer omits closed
  deep dives, expand them before exporting and retain the reader's print note.
- Link to actual code, notebooks, data, and generated artifacts using paths
  relative to the **report output**, useful section/symbol descriptions, or
  stable external permalinks. State provenance/version when known. Distinguish
  embedded evidence from linked evidence: a moved HTML file retains its narrative
  and embedded media, while relative links need the accompanying files and remote
  links need network/access. Explain a bundle/regeneration route for essential
  linked inputs. Do not claim that linked code/data are embedded or available.

## Finish within reporting scope

Inspect the final HTML and its sources: trace material claims, check paths/anchors,
English authored content, escaped source material, no leftover template tokens,
all four overviews/deep dives, and readable narrow-screen/print behavior using
available tools. Do not install a rendering stack solely as a ritual; state any
unverified presentation checks. Preserve unrelated work and valuable existing
report content when updating. Report the output path, snapshot/evidence limits,
and any portability or verification limitation. Stop at the requested reporting
boundary; no plan, review, further experiment, or publication is auto-triggered.
