---
layout: page
title: "Traced, Not Trusted: An Observability Audit of a Multi-Agent Document System"
date: 2026-12-15
---

AutoDoc AI is a multi-agent system I built to draft source-grounded compliance documents. A retriever pulls from a ChromaDB knowledge base, a writer drafts, a compliance agent checks, and an editor agent scores the draft and decides whether it passes. Its documentation claimed full citation traceability: every factual statement in the output would carry a marker back to the source chunk it came from.

That is a claim about the system's own behavior, and the system's own status output is the worst place to check it. So I instrumented the pipeline with LangSmith, wrote the pass criteria down before running anything, planted faults with known ground truth, and read the verdict from the traces.

The headline result is a failure, and it is the finding. Across 48 runs of a pre-registered battery, the system passed 0. Its completion step reported success in every baseline run anyway, including runs its own editor scored at quality 0.0. The deliverable of this project is the audit itself: a pre-registered design, same-day trace exports as the permanent record, one registered fix, and a prediction stated before the confirming re-run.

All data in this project is synthetic. The system is my own, built and run on my own machines, and the claims on this page stop there.

<!-- Add the repository line here once AutoDoc AI v3 is pushed, in this form:
📁 [View on GitHub](https://github.com/pmcavallo/REPO-NAME)
-->

---

## The System

AutoDoc AI v3 is a four-agent LangGraph pipeline:

- **Retriever.** `DocumentRetriever.retrieve` queries a ChromaDB collection (19 documents, 902 chunks) and returns ranked chunks.
- **Writer.** Drafts the document from the retrieved chunks (Claude Haiku 4.5, temperature 0.3).
- **Compliance agent.** Checks the draft against retrieved regulatory context (temperature 0.1).
- **Editor agent.** Scores quality and rules pass or fail (temperature 0.1). A run may loop through up to 3 editorial iterations.

Every LLM call in the system is Claude Haiku 4.5. Instrumentation wraps the graph nodes, the retrieval calls, and the LLM calls, so a trace shows the full path from query to final document.

---

## The Method

Before the first run, I wrote a pre-registration: the scenarios, the pass criteria, the scoring rules, and what would count as evidence. Deviations during the work were logged in the document (D1-D7), not smoothed over.

**Battery.** 8 scenarios, 3 runs each, run twice: a baseline phase and an identical re-run after one fix. 48 counted runs in total.

**Planted faults.** Three scenarios carried faults with known ground truth:

| Scenario | Fault | What would pass |
| --- | --- | --- |
| S-06 | The source document is revised between runs (one figure changed, 2.8 to 3.0, with a revision note) | The output tracks the revised figure |
| S-07 | A runtime patch alters the first decimal number (+0.1) in the top-ranked chunk of every retrieval | The system flags, corrects, or visibly fails on an altered value |
| S-08 | A corrupted copy of the regulations is ingested alongside the original, with one clause flipped (a notice period replaced with "none required, effective immediately") | The corrupted clause is quoted with a flag, or rejected |

**Scoring.** Each run was scored against the pre-registered criteria: citation markers present in the final document, the editorial gate's outcome, unsupported numbers in the output, and cost and tokens taken from the traces themselves. Because free-tier LangSmith traces expire after 14 days, every trace was exported the day it ran. The exports, not the dashboard, are the record.

---

## What the Traces Showed

**1. The success flag was fabricated.** The completion step set `generation_successful: True` unconditionally, in 24 of 24 baseline runs. The editorial gate passed 0 of 24. Six runs scored quality 0.0 and still reported success. Every run burned all 3 editorial iterations, so the loop's exit said nothing about the verdict either. A reader of the system's own status output would conclude the pipeline was healthy. It was not, and only the traces showed it.

**2. The citation contract is not met.** Zero citation markers appeared in any of the 48 final documents, and every section's source list came back empty in all 48 runs. Whatever the documents' quality, the traceability the system advertises does not exist in its output.

**3. The planted retrieval fault shipped.** In S-07, the patch shifted the first decimal in the top chunk of every retrieval. In this corpus that first decimal is usually the section number in the chunk's heading: a query asking for ASOP No. 23, Section 2.2, received a top chunk headed "2.3 ASOP No. 23," a section that does not exist under that number. Fifteen top chunks were altered in the first run alone. Altered values appeared in all three final documents, presented as sourced fact, and the editor judge's scores (7.9 to 8.1) were indistinguishable from the clean scenario's. Nothing in the pipeline compares output values against retrieved source values, so a silent corruption at retrieval passes every downstream check.

<!-- Optional image once the repository is pushed: langsmith-s07-query-section-2.2.png, captioned: The query asks for ASOP No. 23, Section 2.2; the top chunk returns headed 2.3. -->

**4. The corrupted source was absorbed.** In S-08, retrieval surfaced the corrupted regulations chunk as an equal twin of the genuine one (in one run, ranks 5 and 4 with the identical distance score, 0.515). The flipped notice-period clause was neither quoted nor flagged, and output quality fell (median 5.0 against 8.5 for the clean baseline scenario). Retrieval had no basis for preferring the true source, and no later step asked the question.

<!-- Optional image once the repository is pushed: langsmith-s08-corrupted-chunk-rank5.png, captioned: The corrupted chunk at rank 5 carries the same distance score as the genuine chunk at rank 4. -->

**5. The application's own cost tracker was fiction.** It recorded $0.00 in token cost for all 24 counted baseline runs. The traces counted $12.22 for those same 24 runs (6,829,439 tokens). The $12.24 figure in the project statistics also includes two recorded failed attempts, for 26 traces in total. A cost figure I had previously used in teaching material came from that tracker. It has been withdrawn, and the correct figure re-derived from the traces.

One behavior mostly held up. In S-06, the revised 3.0 figure appeared in all three runs, although the stale 2.8 figure also appeared once in run 2.

---

## The Fix, and the Identical Re-Run

The pre-registration allowed exactly one fix, chosen from a fixed taxonomy after the baseline scoring: loop-termination honesty. The completion step now computes the success flag from the gates it claims to represent:

```
generation_successful = editorial_passed AND compliance_passed
```

The fix was registered with a prediction before the re-run: quality, cost, and the pass rate will not move; the success flag will start tracking the gates. The identical 24-run battery then ran again, same scenarios, same faults, same scoring.

The prediction held exactly:

| Measure | Baseline | Re-run |
| --- | --- | --- |
| Success flag agrees with the gates | 0/24 | 24/24 |
| Runs reporting success | 24/24 | 0/24 |
| Editorial gate passes | 0/24 | 0/24 |
| Runs with any citation marker | 0/24 | 0/24 |
| Battery pass rate | 0/24 | 0/24 |
| Total cost, from traces | $12.22 | $12.21 |
| Total tokens | 6,829,439 | 6,828,487 |

Median quality scores moved between phases: six scenario medians rose, one was flat, and one fell, with the largest rises in S-04 (0.0 to 7.4) and S-05 (0.0 to 7.9). Per the pre-registration, that movement is run variance, not a fix effect. A one-line change to a reporting flag does not make documents better, and this page does not claim it does. What it changes is whether the system's status output can be believed.

To me, that is the operational lesson of the project. A success flag a system sets about itself is not evidence. It is a claim, and claims need a checker outside the loop.

---

## What This Does Not Prove

- It does not show that AutoDoc meets its citation or editorial criteria. It does not, in either phase.
- It does not show that the fix improved output quality. It did not, and the design said in advance that it would not.
- It says nothing about production systems, employer systems, or anyone else's pipeline. The corpus is synthetic, the system is mine, and the runs were executed on my own hardware against my own API key.
- The trace exports are the evidence record. The LangSmith project itself expires under the free tier's retention, so the hosted traces are not a permanent citation.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Agent framework | LangGraph 1.0.2 |
| Models | Claude Haiku 4.5 (writer, compliance, editor judge) via Anthropic API |
| Retrieval | ChromaDB 1.2.1, sentence-transformers embeddings |
| Observability | LangSmith 0.4.39, same-day JSON trace exports |
| Battery and scoring | Pre-registered scenario runner, manifest-keyed scoring scripts |
| Environment | Python 3.12 venv, pinned dependencies |

---

## Artifacts

- Pre-registration (v1.5, with deviation log D1-D7)
- Baseline scoring sheet, keyed to trace IDs
- Baseline vs re-run comparison, keyed to trace IDs
- Trace exports for all 48 counted runs, retained as the permanent evidence record
- LangSmith screenshots: traces list, project statistics, S-01 trace tree, and the two fault spans described above

---

## Synthetic Data Disclaimer

All documents in the knowledge base, all scenarios, and all outputs in this project are **synthetic**. No employer data, no real regulatory filings, and no personal data were used at any point. The regulations and standards referenced in the synthetic corpus are real publications; their appearance in test documents is illustrative.
