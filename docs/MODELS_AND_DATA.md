# Models and data

Anna Balla answers with three things: a language model that leads the conversation, three small models trained for this project, and rules that own everything safety-critical. None of it has been validated on real patients or signed off by a clinician.

**In short**

| | Name | Made by | Runs on |
|---|---|---|---|
| Leads the chat | GPT-OSS 120B, Qwen 3.8 27B, GPT-OSS 20B | Hosted by Groq, not trained here | Groq |
| Describes photos | Qwen 3.8 27B vision | Hosted by Groq, not trained here | Groq |
| Suggests a condition | Complaint classifier | Trained for this project | The app's own server |
| Chooses questions | Symptom model | Trained for this project | The app's own server |
| Notices emergencies | Emergency detector | Trained for this project | The app's own server |

## 1. The AI physician (Groq)

`app/ai/ai_reasoning.py` holds the prompts and checks every answer; `app/ai/groq_responder.py` makes the calls.

| Step | What the model does | What the app keeps control of |
|---|---|---|
| Understanding | Reads symptoms in any wording, including Roman Urdu | It can add to what the rules found, never remove. A warning sign only the model noticed is asked about |
| Leading the consultation (`physician_turn`) | Replies, explains what it is considering, and chooses the next question (up to 2 of its own, none once the patient asks for a medicine) | Safety questions cannot be skipped. They may be reworded only if every sign is still named |
| Problems outside the rules (`open_reply`) | Handles eyes, teeth, skin, sleep, mood and so on (up to 3 questions, 16 turns) | Fever, chest pain, cough and similar go back to the rules for danger-sign checks |
| Reviewing the evidence | Rates how well each explanation fits | It may cite only the patient's recorded facts, and can make the next step only more cautious |
| Naming medicines | Suggests what a GP usually considers | Allergy, age, pregnancy, interaction and prescription-only checks decide how each is shown. Insecticides, repellents, vaccines and homeopathic products are dropped |

Before a reply is shown, sentences are removed if they give a dose or schedule, tell the patient to take a named medicine, or claim a certain diagnosis. **Emergencies never wait for the AI:** the rules answer them at once, and a small detector trained for this project asks about messages the rules do not recognise.

Models are tried in this order: `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`. On the free tier used here each allows 100 requests a day and 8,000 tokens a minute. When all are used up, or Groq is off, the rules, the trained models and the learned questions carry on.

**The label beside "Anna Balla"** (`app/ai/reply_source.py`) says who wrote each reply:

| Label | Meaning |
|---|---|
| Groq · GPT-OSS 120B | That model wrote the reply. "(backup)" means the first model was not available; "+ local rules" is a summary card |
| Local template | The app's rules answered without needing Groq, for example a greeting, an emergency or a medicine photo |
| Local template · message read by ... | The model helped to understand the message; the rules wrote the reply |
| Local template · Groq limit reached | Every model is out of quota. A notice above the message box says when Groq can be tried again |
| Local template · Groq did not answer / is off / answer not used | A connection error, no key, or text that failed the checks |

The limit is known from Groq's refusals, separately in each server process.

`GROQ_REASONING_EFFORT` (default `low`) limits the hidden reasoning of the `gpt-oss` models. With the default setting it used up the answer's token limit and the JSON arrived cut off.

## 2. Photo assessment

`app/ai/photo.py` sends the picture to a general vision model (`GROQ_VISION_MODEL`). The photo is re-encoded in memory first, which strips location and camera data, and it is never saved. The reply describes what is visible, names possibilities and says when to see a doctor. This is not a medical imaging model and was not tested against labelled medical photos; the app says so under every answer.

## 3. The models trained for this project

All three are plain Python reading JSON from `data/models/`, so the server needs no machine-learning library. Training takes about 25 seconds.

| Model | Method | Trained on | Used for |
|---|---|---|---|
| Complaint classifier | TF-IDF words + logistic regression | 1,547 texts, 23 conditions | Hints for the AI, and "also worth asking a doctor about" |
| Symptom model | Naive Bayes | 132,448 synthetic patients, 49 conditions | Ranking possibilities, choosing the most useful next question |
| Emergency detector | TF-IDF words and letter groups + logistic regression | 1,757 messages, 202 of them emergencies (practice messages and ordinary dataset sentences) | Asking "is this happening now?" when the emergency rules recognise nothing |

### Accuracy

Every number comes from data the model did not train on. `python -m app.training.evaluate_models` recreates them all, with per-condition precision, recall and F1 and the confusion matrices, in `data/evaluation/results.json` and `presentation_package/`.

| Model and test | Before | Now |
|---|---|---|
| Complaint classifier, 212 tidy dataset sentences: first choice right | 95.8% | 94.8% (95% interval 90.9 to 97.1) |
| Same: right one in the top 3 / macro F1 | 100% / 0.958 | 100% / 0.947 |
| **Complaint classifier, 92 chat-style messages: first choice right** | 67.4% | **88.0%** (79.8 to 93.2) |
| Same: right one in the top 3 / macro F1 | 81.5% / not measured | 98.9% / 0.870 |
| Same: confident enough to be used | 37% | 72%, and right 97% of the time |
| Symptom model, first complaint only (3,000 patients) | 40.4% | 40.4% (not changed) |
| Symptom model, after 5 questions: first choice / top 3 | 80.8% / 92.0% | 80.8% / 92.0% (macro F1 0.717) |
| Symptom model, every answer known (134,529 patients) | 99.4% | 99.4% |
| **Emergencies caught by the whole app without Groq, 60 in the final test** | 14 (23%) | **52 (87%**, 75.8 to 93.1) |
| Same: false alarms among 59 ordinary messages | 1 | 1 |

**How to read the scores**

| Word | Meaning here |
|---|---|
| Accuracy (first choice right) | How often the model's first answer was the true condition |
| Precision | Of the times it said a condition, how often it was right |
| Recall | Of the messages that really had the condition, how many it found |
| F1 | One number that balances precision and recall. "Macro" is the average over all conditions |
| 95% interval | The range the true score probably lies in. Small tests have wide ranges |

For emergencies the used version has a recall of 87% (52 of 60) and a precision of 98% (52 of 53 alarms).

### Confusion matrices

Each row is the true condition and each column is what the model said. The diagonal is correct; anything off it is a mistake.

- [Complaint classifier, dataset test](../presentation_package/charts/09_complaint_confusion_dataset.png) and [chat test](../presentation_package/charts/10_complaint_confusion_chat.png)
- [Symptom model after 5 questions](../presentation_package/charts/11_symptom_confusion.png)
- [Emergency detection before and after](../presentation_package/charts/12_emergency_confusion.png)

| Emergency detection, final test | Caught | Missed | False alarms | Correctly calm |
|---|---|---|---|---|
| Old phrase list | 14 | 46 | 1 | 58 |
| New phrase rules | 41 | 19 | 1 | 58 |
| Rules + trained detector (used) | 52 | 8 | 1 | 58 |

Weak spots: "bp" and other short wording for high blood pressure (1 of 4 right), acid reflux and stomach infection (2 of 4 each). The symptom model never puts bronchiolitis, myasthenia gravis, myocarditis, Guillain-Barré syndrome, laryngospasm or whooping cough first after 5 questions. Serious conditions are therefore never named from a statistical match; the app only adds advice to be examined.

### The Groq models on the same tests

| Model | 92 chat complaints: first choice right | 60 emergencies caught | False alarms in 59 |
|---|---|---|---|
| Qwen 3.8 27B | 97.8% (92.4 to 99.4) | 60 | 0 |
| GPT-OSS 20B | 81.5% (72.4 to 88.1) | 59 | 0 |
| GPT-OSS 120B (used first) | Not measured: its daily limit was used up | Not measured | Not measured |
| *Trained here, for comparison* | *88.0%* | *52, with the rules* | *1* |

The models only read each message and chose from the same list. These two models also wrote 40 of the 60 emergencies, which favours them. To add the 120B model later: `python -m app.training.evaluate_groq openai/gpt-oss-120b`.

So why keep the small models? They answer in milliseconds, cost nothing, keep the message on the server, and still work when Groq's limit is reached. The strong Qwen result also means the backup model could be tried as the first one (`GROQ_MODEL`).

### Retrain or keep them?

They were retrained on 25 December 2026. **Do not retrain again on the same data:** it would not help. Two charts show why.

- [Another algorithm](../presentation_package/charts/13_algorithm_comparison.png) does not clearly do better. Adding letter groups gains 1 to 2 points, which is 2 or 3 messages and could be chance, for a much bigger file. Naive Bayes and nearest neighbour are worse.
- [More of the same data](../presentation_package/charts/14_learning_curve.png) stopped helping with chat messages at about 10 texts per condition. Adding 666 messages in the right *style* raised the score from 67% to 88%.

Retrain when one of these is true:

1. You have new data that looks like what patients really type, best of all real messages collected with consent and labelled by a clinician.
2. The gap between the tidy test and the chat test is wide. It was 28 points and is now 7.
3. A condition you care about is below about 70% recall (see `complaint_scores_chat_test.csv`).
4. The emergency test misses more than you accept, or false alarms rise. Judge it by **recall first**: a missed emergency costs more than an unnecessary question.

Keep a new version only if the chat score or emergency recall rises, false alarms do not, and `python -m app.tools.run_tests` still passes.

### How far to trust these numbers

- They are **not diagnostic accuracy**. No test message came from a patient and no clinician checked the labels.
- The symptom data is made by a simulator, so that model is partly tested on the rules that made the data.
- About a third of the tidy test sentences closely resemble a training sentence, so 94.8% is flattering.
- The chat test (92 messages) was written by an AI assistant (Claude); the practice messages by two Groq models, plus 197 contrast messages for the emergency detector by the same assistant. 40 of the 60 final emergencies were written by the same two Groq models in separate requests. Near-copies were removed, but shared authors make the scores somewhat optimistic.
- The final emergency messages were scored while the detector was being set up, and one Roman Urdu phrase was added after seeing a miss (51 became 52). Treat 87% as an estimate, not a clean blind result.

## 4. What was learned from `scenarios.txt`

`app/training/train_models.py` extracts which question follows which complaint, and the doctor's manner. The AI physician sees matching examples; when Groq is off, `app/ai/scenario_style.py` asks up to two of the learned questions itself.

The file is smaller than it looks: 50,000 dialogues contain only 10 complaints, 15 questions, 5 conditions and 90 distinct exchanges, and only about a third of the answers fit the question asked. So it teaches manner and question choice, not medical facts.

## 5. Datasets

| Data | Size | Licence | In git |
|---|---|---|---|
| `data/medicines.json` | 3,245 Pakistani products | Catalogue data, not clinically reviewed | Yes |
| `data/scenarios.txt` | 50,000 dialogues | Origin not verified | Yes |
| `data/clinical/*.json` | 12 symptom pathways, 15 warning signs, 11 patterns, 25 ingredients, 6 protocols | Compiled from public WHO, CDC and NHS guidance with AI help | Yes |
| `data/external/symptom_to_diagnosis` | 1,065 texts (Gretel) | Apache-2.0 | No, downloaded |
| `data/training/*.json` | 1,236 practice messages | Written by AI models for this project | Yes |
| `data/evaluation/*.json` | 92 complaints, 219 emergency test messages, all results | Written by AI models for this project | Yes |
| `data/external/ddxplus` | About 267,000 synthetic patients | CC BY 4.0, Fansi Tchango et al., NeurIPS 2022 | No, downloaded |

`data/clinical/product_photos.json` links 85 medicines to a pack photo that was checked by eye. Most are catalogue rows; the rest come from the Pakistani pharmacies dvago.pk and dawaai.pk. Five that neither shop pictured use a US pack from DailyMed, and the card says so. Hyoscine on its own has no photo, so the app offers a web image search that contains only the medicine name.

A photo that loaded once is kept in `instance/product_photos/`, so the cards still show it when the pharmacy's image host is down.

`data/clinical/everyday_care.json` lists 16 minor needs that are answered at once, without a safety question: tiredness and weakness, supplements, dry lips, skin or eyes, constipation, blocked nose, mouth ulcer, heartburn, heat rash, insect bites, dehydration, acne, athlete's foot, dandruff and leg cramps. Each product says who should ask a pharmacist first. It was compiled from NHS and WHO pages with AI help and is not reviewed by a clinician. Another symptom, a danger sign or a baby in the message sends it to the normal consultation instead. For diarrhoea, oral rehydration solution is shown at once and the danger-sign question still follows.

**The medicine follows the illness.** `data/clinical/condition_medicines.json` lists the usual medicines for 41 everyday illnesses, most specific first, each with the NHS page it comes from. Before this guide, the protocols offered little more than paracetamol and ibuprofen, so Calpol and Brufen appeared for almost everything. Now ringworm brings an antifungal cream, a sprain an anti-inflammatory gel and itchy eyes allergy eye drops. Paracetamol or ibuprofen appears only where pain or fever is part of the illness, and no ibuprofen is suggested with a fever, because dengue must be ruled out first. The guide also works when Groq is off or at its limit. Where the NHS page names only a kind of medicine, a common one sold in Pakistan was chosen. No clinician or pharmacist has reviewed it.

**Medicines must fit the problem.** `app/clinical/medicine_fit.py` checks every medicine the AI names before it becomes a card. A medicine that treats one kind of problem (cough, allergy, stomach, fungus, eyes and so on) is dropped unless the patient has that problem, so a toothache never brings a cough syrup. A suggestion whose own text says it does not fit is dropped too.

**Pack doses.** `data/clinical/pack_doses.json` holds the usual adult dose of 12 non-prescription medicines, taken from the NHS medicine pages and official labels (DailyMed). The card shows it with its source and still says to ask a pharmacist. It is the same text for every adult, never a personal dose. It is hidden for children, pregnancy, liver or kidney disease, a caution on the card, or a pack of another strength or form. Every other medicine says to follow the package leaflet. No clinician has reviewed these texts.

`data/clinical/sources.json` lists every source with its licence, permitted use and limits.

## 6. Privacy

- The chat is kept in an encrypted browser cookie. There is no chat database.
- Names, emails, phone numbers and ID numbers are removed before anything goes to Groq. The symptoms themselves are sent, and removal by pattern can miss an unusual format.
- Photos go to Groq for assessment and are not stored by the app. The page says so before sending.
- Set `GROQ_LLM_ENABLED=0` to keep everything on the server.

## 7. What still needs people

1. A clinician must review the rules, medicine data and protocols. The clinician portal records protocol approvals; none are approved yet, so the app gives no personal doses.
2. Accuracy and safety with real patients are untested. That needs a supervised, ethically approved study.
3. The photo feature needs testing on labelled medical images before anyone relies on it.
