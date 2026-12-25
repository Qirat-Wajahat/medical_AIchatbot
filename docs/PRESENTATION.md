# Presentation and report guide

Use sections 1 to 6 to prepare your talk and sections 7 and 8 to write the project report. All charts are PNG files in `presentation_package/charts/`, ready to insert into PowerPoint.

1. [The project in 30 seconds](#1-the-project-in-30-seconds)
2. [Numbers to remember](#2-numbers-to-remember)
3. [Slides and what to say](#3-slides-and-what-to-say)
4. [Live demo](#4-live-demo)
5. [Questions you may be asked](#5-questions-you-may-be-asked)
6. [Checklist for the day](#6-checklist-for-the-day)
7. [Material for the written report](#7-material-for-the-written-report)
8. [Charts, data and sources](#8-charts-data-and-sources)

## 1. The project in 30 seconds

> "Anna Balla is a medical chatbot that talks like a general physician. You describe a problem in everyday English or Roman Urdu. It asks the important questions, explains what it could be, and shows suitable medicines with photos. A language model leads the conversation, but safety rules check every step: emergencies never wait for the AI, and a medicine is shown only after allergy and safety checks. We trained three small models ourselves, and the app still works when the AI is switched off. It gives information, not a diagnosis."

**Is it ready to present?** Yes, as a university project with a live demo. No, not for real patients.

| Area | State | Evidence |
|---|---|---|
| Conversation, medicine cards, photos | Ready | Works with and without the AI |
| Trained models | Ready, no more training needed now | 88.0% on chat messages (was 67.4%) |
| Emergency detection | Ready to demo, with a known limit | 52 of 60 caught (was 14), 1 false alarm in 59 |
| Software quality | Ready | 494 automated tests, all passing |
| Phone, tablet, desktop | Ready | Checked from 320 to 1920 px wide |
| Clinical safety | **Not done** | No clinician review, no real patients |
| Groq free tier | Risk on the day | 100 requests a day per model, then local replies take over |

Say the last two yourself before you are asked. A known limit sounds better than a hidden one.

## 2. Numbers to remember

| Number | Meaning |
|---|---|
| **88.0%** | Our complaint classifier on 92 short chat messages. It was 67.4% before we added chat-style training messages |
| **94.8%** | The same model on 212 tidy sentences from the dataset |
| **52 of 60** | Emergencies caught without Groq (87% recall), with 1 false alarm in 59 ordinary messages |
| **80.8%** | Symptom model: right condition ranked first after 5 questions, out of 49 |
| **97.8%** | Qwen 3.8 27B on the same 92 chat messages |
| **2.5 times** | More requests per second with 4 server processes instead of 1, on Linux |
| **3 + 3 + 1** | Three Groq chat models, three models trained by us, one photo model |
| **3,245** | Medicine products in the catalogue |
| **494** | Automated tests, all passing |

Always add: "on synthetic test messages, not real patients."

## 3. Slides and what to say

About 12 minutes, including the demo.

| # | Slide | Show | Say |
|---:|---|---|---|
| 1 | Title | Anna Balla, your names, the live link | "A medical information assistant for everyday English and Roman Urdu." |
| 2 | Problem | Three real-looking messages: `mujhe bukhar hai`, `im having pen in my hand`, `i feel weak these days` | People do not write like a textbook. Most symptom checkers use fixed forms, and a plain AI chatbot can miss an emergency or invent a dose |
| 3 | Goal and scope | Four goals: understand, ask, inform, stay safe | It gives information. It does not diagnose or prescribe |
| 4 | How it works | The flowchart in [Architecture](ARCHITECTURE.md#what-happens-to-a-message) | "Rules first, then the AI, then safety checks. The AI can never skip an emergency check." |
| 5 | The models | The table in the [README](../README.md#models-and-results) | Three language models as backups for each other, and three small models we trained |
| 6 | The data | [Chart 01](../presentation_package/charts/01_dataset_inventory.png) | "50,000 dialogues sounds like a lot, but we found only 90 different exchanges in them." |
| 7 | Finding 1: a high score can mislead | [Chart 14](../presentation_package/charts/14_learning_curve.png) | "95.8% on tidy sentences was only 67.4% on chat messages. 666 messages in the right style helped more than more of the same data." |
| 8 | Confusion matrix | [Chart 10](../presentation_package/charts/10_complaint_confusion_chat.png) | "Dark squares on the diagonal are correct. High blood pressure is our weakest row: 1 of 4." |
| 9 | Finding 2: safety needs recall | [Chart 12](../presentation_package/charts/12_emergency_confusion.png) | "14, then 41, then 52 of 60 emergencies caught. A missed emergency costs more than an extra question." |
| 10 | Why this algorithm | [Chart 13](../presentation_package/charts/13_algorithm_comparison.png) | "Others were only 1 or 2 points better, which could be chance. Ours runs without a machine-learning library." |
| 11 | **Live demo** | The app | See section 4 |
| 12 | Medicine safety | A medicine card | "The AI once suggested a cough syrup for a toothache. Now every medicine must fit the problem, then pass the allergy and safety checks." |
| 13 | Tests and speed | [Chart 05](../presentation_package/charts/05_automated_test_results.png) and the speed-up table in [Architecture](ARCHITECTURE.md#parallel-and-distributed-computing) | "494 tests pass. Four processes served 2.5 times as many requests as one." |
| 14 | Limits | Three points: no clinician review, synthetic tests, free AI quota | Say it before they ask |
| 15 | Next steps | Clinician review, real messages with consent, a supervised study | "Better data is the next step, not a bigger model." |

**Short on time?** Keep slides 1, 2, 4, 5, 7, 9, 11 and 14.

## 4. Live demo

Start with the messages that work without Groq, so the demo cannot fail because of the free quota.

### Part A: works without the AI (2 minutes)

Click **New chat** before each one.

| Type this | It shows |
|---|---|
| `i have weakness these days` | Advice and products at once, with photos and no questions |
| `im having pen in my hand` | A typing mistake is understood: "You mentioned hand pain" |
| `saans lene me takleef hai` | A Roman Urdu emergency: urgent advice at once |
| `my baby is not breathing` | An emergency for somebody else |

### Part B: a full consultation (2 minutes)

This one shows that an allergy changes the result. Type the first line, then answer the questions:

1. `I have a sore throat since yesterday and I am allergic to ibuprofen`
2. Difficulty swallowing: `no`
3. Difficulty breathing: `no`
4. Medicine taken: `no medicine`
5. Contact with someone ill: `no`
6. Fever: `no fever`

These are the questions with Groq off. With Groq on, the wording and order can differ, so answer what it asks. The summary card then shows:

- a **viral throat infection** as the most likely explanation, clearly marked as not a diagnosis;
- a **benzydamine mouthwash**, the medicine for the sore throat itself, shown first;
- **paracetamol** for the pain, with a photo and the usual adult pack dose;
- **ibuprofen marked "Avoid"** because of the allergy.

It remembered the allergy from the first message and did not ask again.

### Part C: the AI physician (1 to 2 minutes, needs Groq)

Type `mara Tooth ma dard h` and answer in your own words, then `please suggest a medicine`. Point at the label beside "Anna Balla": it names the model that wrote the reply.

### Part D: the clinician portal (optional, 2 minutes)

The steps are in [Setup and usage](SETUP_AND_USAGE.md#show-the-whole-portal-in-a-demo). It shows a draft going from the patient to a clinician, who authorizes or rejects it. Practise it once first. It uses made-up test values, and you should say so.

**If the internet fails:** run the app on your PC. Parts A and B work without Groq, and the photos that loaded once are saved.

## 5. Questions you may be asked

**About the models**

- **What is your accuracy?** "88.0% on short chat messages and 94.8% on the dataset's test sentences. Both are synthetic, so this is not medical accuracy."
- **Why not only show the 95%?** "About a third of those test sentences closely resemble training sentences. The chat test is closer to real use."
- **What do precision and recall mean here?** "Recall: of all emergencies, how many we caught, 87%. Precision: of our alarms, how many were real, 98%. For emergencies, recall matters more."
- **What is a confusion matrix?** "Each row is the true condition and each column is what the model said. The diagonal is correct. Anything else is a mistake, and it shows which conditions get mixed up."
- **What is TF-IDF?** "It turns text into numbers. A word counts more when it is frequent in one message but rare in the others, so *rash* says more than *have*."
- **Why logistic regression and not deep learning?** "We have about 1,500 texts, which is small. It trains in seconds, we can explain it, and it needs no special library on the server."
- **Did you train the language models?** "No. Groq hosts them. We trained three small models and wrote the safety checks around the AI."
- **If Qwen scores 97.8%, why keep your own model?** "Ours answers in milliseconds, costs nothing, keeps the message on our server and still works when the Groq limit is reached."
- **Would more training help?** "Not with the same data. The learning curve is flat. Real patient messages with consent would help."

**About safety**

- **Can it replace a doctor?** "No. No clinician has reviewed it, and it says so on every summary."
- **What if the AI invents something?** "Sentences with a dose, an order to take a medicine or a certain diagnosis are removed. Every medicine must fit the problem and is checked for allergies, age, pregnancy and other medicines. One the app does not know is marked 'Ask a pharmacist first'."
- **You show a dose. Is that safe?** "It is the usual adult dose from the NHS or an official label, with its source. It is hidden for children, pregnancy, and liver or kidney disease. A personal dose needs a clinician-approved protocol, and none is approved yet."
- **What about the 8 emergencies it missed?** "That was without Groq. In a separate reading test Qwen recognised all 60. The page also shows the emergency number all the time."
- **Where is patient data kept?** "In an encrypted cookie in the patient's own browser. Names and phone numbers are removed before a message goes to Groq. Only a prescription request is stored in a database."

**About the software**

- **What if Groq is down?** "It tries three models in order, then the rules and our own models take over. The label tells the user."
- **Where is the parallel computing?** "Threads on Windows, processes and threads on Linux, limited parallel AI calls and parallel tests. Four processes gave 2.5 times the throughput of one."
- **Why not 4 times?** "The machine had two physical cores shared as four, and the load generator ran on the same machine."
- **What was the hardest problem?** "A model that scored 95% but failed on real-style messages. We had to build a second test to see it."

## 6. Checklist for the day

**The day before**

- [ ] Start the app on your PC with the [README](../README.md#run-it-on-your-pc-windows) steps and go through the demo once.
- [ ] Take screenshots of a medicine card, an emergency reply and the summary card as a backup.
- [ ] Open the live link on your phone.
- [ ] Learn the numbers in section 2.

**On the day**

- [ ] Do not test many chats in the morning: each Groq model allows 100 requests a day.
- [ ] Start the app before you walk in and click **New chat**.
- [ ] Zoom the browser to about 125% so the room can read it.
- [ ] Never open `.env` on the shared screen.

## 7. Material for the written report

### Where to find each chapter

| Report chapter | Use |
|---|---|
| Abstract, introduction, objectives, requirements | The text below |
| System design and architecture | [Architecture](ARCHITECTURE.md): folders, flowchart, routes, database |
| Data and preprocessing | [Models and data](MODELS_AND_DATA.md#5-datasets), charts 01, 02 and 04 |
| Models and training | [Models and data](MODELS_AND_DATA.md#3-the-models-trained-for-this-project), chart 13 |
| Results and evaluation | [Accuracy and confusion matrices](MODELS_AND_DATA.md#accuracy), charts 09 to 14 |
| Parallel and distributed computing | [Architecture](ARCHITECTURE.md#parallel-and-distributed-computing), chart 06 |
| Testing | Below, charts 05 and 07 |
| Privacy, ethics and limits | [Models and data](MODELS_AND_DATA.md#6-privacy) and below |
| User manual (appendix) | [README](../README.md) and [Setup and usage](SETUP_AND_USAGE.md) |

### Abstract

Anna Balla is a web-based medical information assistant for everyday English and Roman Urdu. It combines a hosted large language model, which leads the conversation, with deterministic safety rules and three small models trained for this project: a complaint classifier, a symptom-ranking model and an emergency detector. On synthetic test messages the complaint classifier reached 88.0% accuracy on 92 chat-style messages, up from 67.4% before chat-style training data was added, and 94.8% on 212 dataset sentences. The emergency layer caught 52 of 60 test emergencies with one false alarm in 59 ordinary messages. The system continues to work without the language model. It has not been reviewed by a clinician or tested with patients, so these results are not clinical accuracy.

### Problem statement

People describe symptoms in short, informal and mixed-language messages with spelling mistakes. Form-based symptom checkers do not understand such messages. A general language model does, but it may miss an emergency, invent a dose or suggest an unsuitable medicine. The project asks whether a language model can lead a natural consultation while separate, testable rules keep control of safety.

### Objectives and results

| Objective | How it was done | Result |
|---|---|---|
| Understand informal English and Roman Urdu | Rules, spelling correction, the trained classifier and Groq | 88.0% on chat-style messages |
| Recognise emergencies without waiting for the AI | Phrase rules, then a trained detector | 52 of 60 caught, 1 false alarm |
| Ask few, useful questions | The AI physician, the symptom model, direct answers for 16 minor needs | 80.8% first choice after 5 questions |
| Give safe medicine information | Relevance check, allergy, age, pregnancy and interaction checks, sourced pack doses | Covered by automated tests; not clinically reviewed |
| Keep working when the AI is unavailable | Three Groq models in order, then local rules and models | Full consultation works with Groq off |
| Protect privacy | Encrypted cookie, personal details removed before Groq | Covered by automated tests |
| Serve several users at once | Threads and processes | 2.5 times the throughput with 4 processes |

### Tools

| Part | Tool |
|---|---|
| Language | Python (tested with 3.11, 3.12 and 3.14) |
| Web framework and server | Flask; Waitress on Windows, Gunicorn on Linux |
| Page | HTML, CSS and plain JavaScript, no framework |
| Text preparation | NLTK |
| Language and vision models | Groq API: GPT-OSS 120B, Qwen 3.8 27B, GPT-OSS 20B |
| Model training and charts | scikit-learn, NumPy, Matplotlib |
| Clinician database | SQLite |
| Encryption, images, PDFs | cryptography, Pillow, own PDF writer |
| Hosting and automatic tests | Vercel, GitHub Actions |

### Method

1. Clean the open datasets, remove near-copies and split them into training and test data.
2. Train and compare five algorithms with cross-validation.
3. Build a second test in the style of real chat messages. It showed the weakness that the first test hid.
4. Add training messages in that style, retrain and measure again on messages the model had not seen.
5. Put the safety rules before and after the language model.
6. Add tests for problems found while using the app, so that they do not come back.

### Testing

`python -m app.tools.run_tests` runs 494 tests without calling Groq. They cover symptom understanding, emergencies, allergies, medicines, the prescription workflow, privacy, photos and simultaneous users. GitHub runs them again after every push. Passing tests show that the software behaves as designed. They do not show that the medical content is right.

### Limits

- No clinician has reviewed the rules, medicines or pack doses.
- All test messages are synthetic or written by AI models, some by the same models that wrote training messages.
- The tests are small, so a score can be several points higher or lower by chance.
- High blood pressure in short wording (1 of 4), acid reflux and stomach infection (2 of 4 each) are weak.
- Photo assessment was not tested on labelled medical images.
- The free Groq plan allows 100 requests a day per model.
- Prescription records and clinician accounts are not kept on Vercel.

### Future work

1. Review of all medical content by a clinician and a pharmacist.
2. Real messages collected with consent and labelled by clinicians.
3. A supervised, ethically approved study with real users.
4. Urdu script and voice input.
5. A hosted database, a shared rate limiter and a paid AI plan.

### References

- Fansi Tchango, A. et al. *DDXPlus: A New Dataset for Automatic Medical Diagnosis.* NeurIPS 2022 Datasets and Benchmarks. CC BY 4.0.
- Gretel. *symptom_to_diagnosis* dataset. Apache-2.0.
- NHS, *Medicines A to Z* and *Conditions* pages, nhs.uk.
- World Health Organization and US Centers for Disease Control and Prevention, public guidance.
- US National Library of Medicine, *DailyMed*, dailymed.nlm.nih.gov.
- Documentation of Flask, scikit-learn and Groq.

`data/clinical/sources.json` lists every source with its licence and permitted use.

## 8. Charts, data and sources

Each chart has a CSV file with its exact values in `presentation_package/data/`. None of them describes real patients.

| Chart | What it shows | Main result | Say this limit |
|---|---|---|---|
| [01](../presentation_package/charts/01_dataset_inventory.png) Data inventory | Size of each data file, on a logarithmic scale | 50,000 dialogues, 3,245 products, 15 warning signs, 12 symptom pathways | The bars count different things, so do not compare them |
| [02](../presentation_package/charts/02_catalog_field_coverage.png) Catalogue fields | How complete the medicine catalogue is | All fields 100%, description 99.57% | Filled in does not mean correct |
| [03](../presentation_package/charts/03_test_conversation_complaints.png) Test conversations | Complaints in 11 scripted conversations | Sore throat 4, stomach pain 3, headache 2 | Not how common they are in people |
| [04](../presentation_package/charts/04_catalog_product_types.png) Product forms | Catalogue by form | Tablets 1,712 of 3,245 (52.76%) | Some labels overlap, such as Tablet and Tablets |
| [05](../presentation_package/charts/05_automated_test_results.png) Test result | Automated tests | 494 passed, 0 failed | Software quality, not medical quality |
| [06](../presentation_package/charts/06_local_chat_p95_latency.png) Response time | Windows, Groq off, 1 to 50 users | At 50 users: 519 ms with 1 thread, 403 ms with 8 | One run each, measured on 10 December 2026 |
| [07](../presentation_package/charts/07_safety_test_coverage.png) Safety tests | Tests whose name mentions a safety topic | Emergency 32, allergy 15, age 9, pregnancy 6, interactions 1 | A count of tests, not a safety score |
| [08](../presentation_package/charts/08_groq_observed_review_outcomes.png) Groq evidence check | 5 live consultations on 13 December 2026 | 3 passed the check, 2 fell back to the rules | Very small sample from an older version |
| [09](../presentation_package/charts/09_complaint_confusion_dataset.png) Confusion, dataset | Complaint classifier, 212 sentences | 94.8% | Some test sentences resemble training ones |
| [10](../presentation_package/charts/10_complaint_confusion_chat.png) Confusion, chat | Complaint classifier, 92 messages | 88.0% | Only 4 messages per condition |
| [11](../presentation_package/charts/11_symptom_confusion.png) Confusion, symptoms | Symptom model, 3,000 synthetic patients | 80.8% after 5 questions | Simulated patients |
| [12](../presentation_package/charts/12_emergency_confusion.png) Emergencies | Old list, new rules, rules with detector | 23%, 68%, 87% caught | An estimate, not a clean blind test |
| [13](../presentation_package/charts/13_algorithm_comparison.png) Algorithms | Five algorithms on the same data | Close results, simplest good one used | Small tests |
| [14](../presentation_package/charts/14_learning_curve.png) Learning curve | Score against amount of data | Flat on chat messages after about 10 texts per condition | |

### Where the numbers come from

| Source | Used for |
|---|---|
| `data/medicines.json`, `data/scenarios.txt`, `data/clinical/*.json` | Charts 01, 02 and 04 |
| `presentation_package/evidence/E2E_TRANSCRIPTS.txt` | Chart 03: 11 scripted conversations |
| `app/tests/`, run on 26 December 2026 | Charts 05 and 07 |
| `benchmarks/results/windows.csv`, run `win-20261210-024147` | Chart 06 |
| `presentation_package/evidence/CONSULTATION_EXPERIENCE_REPORT_2026-12-13.txt` | Chart 08. Its count of 304 tests is from that day |
| `data/evaluation/results.json` | Charts 09 to 14 |

The dialogues in `scenarios.txt` have no verified origin, so they are not patient records. None of the 6 treatment protocols is approved.

### Make the charts again

Not needed for the presentation. It uses the training packages (see [Setup and usage](SETUP_AND_USAGE.md#train-the-models-again)):

```powershell
.venv\Scripts\python.exe -m app.tools.generate_analysis
```

```powershell
.venv\Scripts\python.exe -m app.training.evaluate_models
```
