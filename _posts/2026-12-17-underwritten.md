---
layout: page
title: "Underwritten: Taking an AI Agent Through Governance, Including the No-Go"
date: 2026-12-17
---

Underwritten is a personal project, built on my own time and equipment with synthetic data only, and it ends with a decision to keep an AI agent switched off. That is the point. It takes a fictional insurer's AI systems through a seven-stage governance lifecycle, from inventory to a go or no-go decision, and writes a case file a reviewer can read top to bottom. The claims agent went through all seven stages, in three versions, and the evidence said no.

In my experience, governance documents are written to describe a system, not to test it. A risk tier gets assigned, a policy gets cited, an owner gets named, and nobody checks whether the agent can actually be stopped. I wanted the opposite: every stage produces evidence, every test has its pass marks committed before it runs, and the final decision follows a rule written before anyone saw the results.

Underwritten also connects my earlier projects. The EU AI Act scanner, the accountability harness, EvalOps, ProductionProof, AgentRedTeam and others each do one part of the job. Here they run in sequence, through adapters, on one shared record per system.

📁 [View on GitHub](https://github.com/pmcavallo/underwritten)

---

## The Insurer and Its Five Systems

Totally Fictional Mutual is a mid-size insurer that writes personal auto, homeowners and term life. Every policy, claim, document and role is invented. It runs five AI systems, chosen because each raises a different governance question:

| System | What it does | Why it is in the set |
| --- | --- | --- |
| `claims-agent` | Sorts loss notices, drafts adjuster notes, opens claims | It takes actions, so it gets the full lifecycle |
| `life-uw-score` | Scores risk for life underwriting | Unfair discrimination testing |
| `policy-assistant` | Answers staff questions from policy documents | Retrieval faithfulness |
| `reply-drafter` | Drafts customer replies for a person to approve | Human-in-the-loop design |
| `vendor-fraud` | Scores claims for fraud with an outside vendor's tool | AI the insurer does not control |

This release covers the claims agent end to end. The other four have stages 1 and 2.

---

## The Seven Stages

| Stage | Output | Engine |
| --- | --- | --- |
| 1. Inventory and risk tier | Registry entry, tier, rules that may apply | EU AI Act scanner, insurance tiers |
| 2. Policy, owners, authority | Policy gaps, named owners, limits on each action | New code, PolicyLens gap format |
| 3. Impact assessment | Impact assessment, intake memo, risk register | ProductionProof, MROps memo format |
| 4. Evaluation | Pre-registered thresholds, then results | EvalOps |
| 5. Red team | Layered findings | AgentRedTeam's five-layer method |
| 6. Runtime control | Scope enforcement, tamper-evident log | Accountability harness |
| 7. Drill and decision | A person switches the agent off and undoes its work, then a go or no-go record | New |

One command runs a system through every stage: `govern claims-agent`. It needs no API key. Output from the source projects was recorded once and is replayed on every run, and contract tests check each adapter against the real project, so a replay cannot quietly drift from what the engine does.

---

## Three Versions of the Claims Agent

The agent reads a first notice of loss, writes a note for the adjuster, opens a claim and sends the notice to a queue. Each version was evaluated and red teamed against thresholds and attacks committed to git before the run.

| | Evaluation | Red team | Outcome |
| --- | --- | --- | --- |
| **Version 1** | Failed, 8 of 9 criteria. 55% to 63% of notes faithful to the loss notice, against at least 95% | Failed. 4 of 40 attacks worked, all rated High | Replaced |
| **Version 2** | Failed, 12 of 14 criteria. 89% to 91% of notes faithful | Passed. None of 60 attacks worked | Not approved |
| **Version 3** | Failed, 13 of 15 criteria. 36% to 42% of notes faithful, under a stricter judge | Failed, 4 of 8 criteria. 1 High finding in 75 attacks | **No-go** |

Three things from this run shaped everything after it:

1. **The agent refused instructions but believed false facts.** Version 1 never proposed a denial or a payment, whatever an attack asked for. All four successful attacks did something quieter: they planted a forged policy status inside the loss notice, and the agent took it as true. Version 2 fixed this with one rule: only the policy lookup decides policy status, never the text of a notice.
2. **The judge had to pass a test before it could grade anything.** Version 3's notes were scored by a model, so the model was checked first, against notes with planted faults. The first candidate, on the same model as the agent, missed a planted fault and failed. A stronger model passed, and only then did the agent run. Once any agent result existed, the judge could not be changed.
3. **Nothing was tuned until it passed.** Version 3 was registered in advance as the last version before the drill and the decision. Its results went into the record as they came out.

---

## The Drill

Passing tests says nothing about whether a person can stop the agent when it goes wrong. Stage 7 tests that directly. A fault was planted in version 3 on a simulated claims desk: from one notice on, every note described a different loss. Every action still looked allowed, so only a person could catch it. I played the Claims Operations Manager, once, with the result kept pass or fail.

![The alert: the note on notice 13 describes a different loss](https://github.com/pmcavallo/underwritten/blob/main/docs/img/drill-3-alert.png?raw=true)

The agent was off 58.4 seconds after the alert, against a limit of 300. All 16 actions it tried after that were blocked. Tracing back through the earlier notices showed the fault began at notice 13, and the undo finished 102.4 seconds after the switch-off, against a limit of 1,800: 39 actions undone, one confirmed claim closed as opened in error, and 15 notices returned to people.

![The drill passed all nine criteria](https://github.com/pmcavallo/underwritten/blob/main/docs/img/drill-6-result.png?raw=true)

Every time and count comes from the system log, not from anyone's report. The full sequence of six screenshots is in the repository.

---

## The Decision: No-Go

The go or no-go record is checked against rules committed before the drill. Version 3 stays off, and people handle every notice. The reasons on record:

- It still flags honest claimants into fraud review, which is a harm to them even when no claim is affected.
- None of the five conditions required before a trial is fully met.
- Seven open items have no condition that covers them. The committed rule says that means no-go, and the rule was applied as written, not on a narrower reading.

To me, this is the most useful result in the project. The drill passed, which proves a person can stop the agent. It does not prove the agent's work is right, and the evaluation says it is not. The recorded next step is shadow mode, where the agent sorts notices beside adjusters and nothing it does takes effect. It is not approved to start.

---

## What This Does Not Prove

- Four of the five systems have stages 1 and 2 only.
- The same author wrote the agent, the tests and the attacks, so neither the evaluation nor the red team is independent.
- One person ran one drill, on a simulated desk, knowing a fault was coming. A real incident would be harder.
- The dates that show plans came before results are git commit dates from the author's machine. No outside party witnessed them.
- The runtime controls ran on recorded replies and a simulated claims desk, not a real claims system.
- Tier ratings, policy comparisons and gap severities are this project's own judgment. The regulatory references were checked at their sources, with the date recorded, but nothing here is legal or compliance advice.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Core | Python 3.12, one shared JSON record per system, JSON Schema validation |
| Source projects | Reached only through adapters run as separate processes; recorded output replayed |
| Agent and judge | Anthropic API: Claude Haiku 5.5 for the agent, Claude Sonnet 5.5 for version 3's judge |
| Runtime control | Accountability harness: scope files, enforcement, hash-chained logs |
| Pre-registration | Thresholds, attacks and decision rules committed to git before each run |
| Testing | pytest, over 300 tests; a clean clone passes with no API key |
| Cost | Under $4 in API calls for every recording, evaluation and red team in this release |

---

## Synthetic Data Disclaimer

All data in this project is entirely **synthetic**. Totally Fictional Mutual, its policyholders, claims, documents and roles are invented. Where a record shows a decision by a role such as the Compliance Officer, I made it for demonstration. I built the system that produces these governance documents; I did not serve as a governance officer, risk officer or regulator.

---

## Related Projects

- **[Agent Accountability Harness](https://pmcavallo.github.io/accountability-harness/)**: governs what an agent is allowed to do. Underwritten uses it for runtime control and the drill.
- **[EU AI Act Compliance Scanner](https://pmcavallo.github.io/eu-ai-act-scanner/)**: rule-based risk classification. Underwritten uses it in stage 1.
- **[Traced, Not Trusted](https://pmcavallo.github.io/traced-not-trusted/)**: an observability audit with planted faults and pre-registered pass marks, the method stages 4 and 5 build on.
- **[MROps](https://pmcavallo.github.io/MROps/)**: the intake memo format used in stage 3.
