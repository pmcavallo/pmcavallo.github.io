---
layout: page
title: "Nobody Wrote This: Can You Trust a Model Trained Only on Invented Data?"
date: 2026-12-23
---

Nobody Wrote This is a personal project, built on my own time and equipment, and every training message in it is synthetic. A team of AI agents invented 8,640 requests to a travel company that does not exist, and two models learned from those messages and nothing else. Then they faced 600 messages written by real people. The better model got 97.7% right, against 98.2% for the same model trained on real messages. The part that did not hold up was the safety setting: the rule for when the model should stop and get a person.

Teams train on data written by AI because real data is private, scarce or slow to collect. In my experience, the question that decides whether a model is ready is what it was tested on, and by whom. So the real messages stayed sealed from the agents that wrote the training data, the predictions were committed before the first model trained on invented data was scored, and fresh reviewer agents were told to prove the work wrong.

The agents worked through one night, unattended, for eight hours. I directed the project: the idea and the limits were mine, and I worked out the design with Claude and approved it. Claude Code wrote the messages, the code and the documents.

📁 [View on GitHub](https://github.com/pmcavallo/nobody-wrote-this) · 🌐 [Try the demo](https://pmcavallo.github.io/nobody-wrote-this/)

---

## The Task

A travel assistant receives a short message and has to decide which of 12 things the person wants: book a flight, find a lost bag, reserve a table, and so on. Random guessing gets 8.3% right.

Two models learned the task:

| Model | How it works | Why it is in the project |
| --- | --- | --- |
| **Small network** | Counts words and word pairs, with one hidden layer of 64 | Simple enough to explain on one slide, and it runs inside a web page |
| **Fine-tuned model** | DistilBERT, which had already read a lot of English before it saw a single travel message | Shows what prior knowledge of the language is worth |

The test messages come from CLINC150, a public dataset written by paid crowd workers. They are human-written, but they are not live customer traffic.

---

## The Agent Team

| Agent | Job | Kept away from |
| --- | --- | --- |
| Writers | Invent messages one by one, 60 at a time, from cards describing a kind of person | The real messages and every score |
| Attackers | Write messages meant to fool the small network while the right answer stays clear | The real messages, and each other's work |
| Diagnosis | Read the network's mistakes on the first attack set and name its weak spots | The second attack set, sealed until the end |
| Repair writers | Write new training messages for those weak spots | Both attack sets |
| Reviewers | Start fresh, read everything and look for what is wrong | Earlier reviews, until they had their own view |

The run had hard limits written before it started: stay inside one folder, publish nothing, and stop retrying anything that fails repeatedly. The reviews had a cap too, because a new reviewer can always find one more thing.

---

## Does Invented Data Work?

![Scores on 600 real messages](https://github.com/pmcavallo/nobody-wrote-this/blob/main/docs/figures/main_comparison.png?raw=true)

| Trained on | Small network | Fine-tuned model |
| --- | --- | --- |
| All invented messages (8,635 and 7,771) | 95.1% | **97.7%** |
| 1,200 invented messages | 90.2% | 95.3% |
| 1,200 real messages | 94.9% | **98.2%** |

For this task, mostly yes, at a price: it took more data. With 1,200 messages on each side, the fine-tuned model was 2.9 points behind when it learned from invented ones. With several times as many, the gap was small enough to be luck.

The fine-tuned model is the stronger evidence. The small network's result depends on a detail found afterward: when it ignores one-letter words such as "I" and "a", it drops to 92.0% and falls clearly behind real data. I do not know why yet, so I report it as a limit.

---

## Does It Know When to Get a Person?

This is the finding I would take into any real deployment. The model answers only when it is sure enough. Otherwise it says "let me get a person." The threshold was chosen on invented messages, with a goal of 95% right answers when half the traffic is about something else entirely.

![The demo hands an off-topic question to a person](https://github.com/pmcavallo/nobody-wrote-this/blob/main/docs/figures/demo_hands_over.png?raw=true)

- **The planned rule failed.** It moved in steps that were too coarse for models that are often more than 99.9% sure of themselves.
- **A finer rule, added after real scores were known, was not reliable.** On real messages the small network got 97.3% in one version of the project and 91.8% in the next. The fine-tuned model landed just under the goal, at 94.5%.
- **The rule had no safety margin.** It was set to give 95% on invented messages both times. A later check on invented messages it had not been set with showed it missing the goal about half the time.

To me, that is the practical lesson. Invented data can teach a model what people want. It cannot tell you, by itself, when the model should stay quiet.

---

## What Else the Experiments Showed

1. **A cheap script did about as well as careful writing.** Messages filled in from sentence patterns scored 90.7% on real requests with the small network, against 92.3% for messages written one by one, which is no clear difference. The plan had predicted a 10-point gap. If your messages are short and simple, start with a script.
2. **Agents can find and repair weak spots, up to a point.** With repair messages, the small network got 62.0% of new attacks right, against 55.2% with the same number of ordinary ones. With real people, it made no clear difference.
3. **The model can help find bad labels.** After 4% of the labels were changed on purpose, reading the most surprising 8% of messages found 91.3% of them. When the wrong label was a believable one, it found 69.6%.
4. **You may not need your own model.** A large model with no training at all got 99.5%. It may have seen this public dataset before, and it has to be called for every message, while the small network runs free in a browser.

---

## What the Reviewers Caught

Ten fresh reviewers looked at the work at different stages, and every finding is in the repository with what was done about it. The two that mattered most:

- **The most striking early result was wrong.** The first draft blamed invented data for wild swings in the handover rule. A reviewer traced them to the project's own rounding.
- **The headline hid the sizes.** An early version said invented data matched real data, without saying it had several times as many messages. The equal-size comparison is now in the main table.

---

## What This Does Not Prove

- This is one easy task: 12 clear topics, short messages, English only.
- The test messages have been public since 2019, so the AI that wrote the training data may have seen them. Near copies were removed, but influence cannot be ruled out.
- The writers and the reviewers are the same underlying model and can share blind spots. No outside person has reviewed the project.
- The agents were kept away from the real messages by instruction, not by a technical lock.
- The invented messages are not published, because I cannot control how they would be used. Anyone can check the main scores from the saved predictions, but nobody else can repeat the training.

The [roadmap](https://github.com/pmcavallo/nobody-wrote-this/blob/main/docs/ROADMAP.md) starts with the biggest of these: a private test, written by people and never put online.

---

## What You Can Open

- **[The demo](https://pmcavallo.github.io/nobody-wrote-this/)**: type a message and see whether the network answers or hands over. Try "I lost my patience at baggage claim." It gets fooled every time.
- **[The playbook](https://github.com/pmcavallo/nobody-wrote-this/blob/main/docs/PLAYBOOK.md)**: what to do before you trust a model trained on synthetic data, with each step tied to a result.
- **[The validation report](https://github.com/pmcavallo/nobody-wrote-this/blob/main/docs/VALIDATION-REPORT.md)**: what was tested, what holds, what does not, and what should make you stop using the model.
- **[The notebook](https://github.com/pmcavallo/nobody-wrote-this/blob/main/notebooks/Nobody_Wrote_This.ipynb)**: the small network step by step, written for readers with no machine learning background.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Agents | Claude Code with Claude Opus 5.6, running writers, attackers, a diagnosis agent and reviewers |
| Small network | PyTorch and scikit-learn (TF-IDF, one hidden layer of 64) |
| Fine-tuned model | DistilBERT through Hugging Face Transformers, trained on a laptop processor |
| Evaluation | 600 sealed human-written messages, 1,100 off-topic ones, 95% ranges, several training runs per result |
| Pre-registration | Plan and predictions committed to git before the first model trained on invented data was scored |
| Demo | One HTML page, with the network running in the browser |
| Testing | pytest, plus a script that checks the main table from saved predictions |

---

## Synthetic Data Disclaimer

All training data in this project is entirely **synthetic**, written by AI for a travel company that does not exist. The test messages come from the public CLINC150 dataset (Larson et al., 2019, CC BY 3.0). The project does not involve or describe any employer, client or real company.

---

## Related Projects

- **[Underwritten](https://pmcavallo.github.io/underwritten/)**: takes an AI agent through a full governance lifecycle, with pass marks committed before each test and a no-go at the end.
- **[Traced, Not Trusted](https://pmcavallo.github.io/traced-not-trusted/)**: an observability audit with planted faults, where the system's own success message turned out to be wrong.
- **[Agent Accountability Harness](https://pmcavallo.github.io/accountability-harness/)**: declares what an agent may do, records what it did, and shows how to undo it.
