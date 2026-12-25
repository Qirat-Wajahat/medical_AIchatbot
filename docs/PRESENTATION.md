# Presentation guide

Everything needed to present the project: how to use the charts, a slide order, a worked case, the numbers behind each chart and their sources. The files are in `presentation_package/`.

## Using the package

This package contains locally generated, static PowerPoint-ready charts, the exact CSV values behind each chart, a case-study write-up, source notes, and a suggested slide order.

### Use in a presentation

- Insert PNGs from `charts/` directly into PowerPoint. They are static and do not require the chatbot, a website, an API, or internet access.
- Use `data/` CSV files for the exact plotted values.
- The slide order, worked case, numerical analysis and source register follow below.

### Regenerate charts and CSVs

From the repository root, run:

```powershell
python -m app.tools.generate_analysis
```

The generator reads only local project files and writes to `charts/` and `data/`. It does not start the chatbot or call an API. Matplotlib is required to regenerate the charts; it is not required to present the PNG files.

### Evidence boundary

The package contains no real patient records, clinical outcome data or diagnostic-accuracy evaluation. Model scores come from synthetic test messages. Test scenarios are not real patients, and software test passes are not evidence of clinical effectiveness or safety.

## Is the project ready to present?

**Yes, as a university project and live demo. No, not for real patients.**

| Area | State | Evidence |
|---|---|---|
| Conversation, medicine cards, photos | Ready | Works with and without the AI |
| Emergency detection | Ready to demo, with a stated limit | 52 of 60 caught (was 14), 1 false alarm in 59 |
| Trained models | Ready; no more training needed now | 88.0% on chat messages (was 67.4%) |
| Software quality | Ready | 474 automated tests, all passing |
| Phone, tablet, desktop | Ready | Checked from 320 to 1920 px wide |
| Clinical safety | **Not done** | No clinician review, no real patients |
| Groq free tier | Risk on the day | 100 requests a day per model, then local templates answer |

Say the last two yourself before you are asked. Examiners respect a known limit more than a hidden one.

**Before you present:** do not use up the Groq quota that morning, try the live link once, and keep screenshots as a backup.

## Suggested slide sequence

1. **Problem and scope.** People describe symptoms in everyday words and mixed languages. Anna Balla gives information, not a diagnosis.
2. **How it works.** Use the diagram in [Architecture](ARCHITECTURE.md): emergency check, AI physician, safety checks, medicine card.
3. **The models.** The model table in the [README](../README.md): three Groq chat models, one vision model, three models trained for this project.
4. **The data.** [Data inventory](../presentation_package/charts/01_dataset_inventory.png). The 50,000 dialogues contain only 90 distinct exchanges: a good data-quality story.
5. **Finding 1: a high score can mislead.** 95.8% on tidy sentences was only 67.4% on chat messages. Show the [learning curve](../presentation_package/charts/14_learning_curve.png).
6. **Confusion matrix.** [Chat test](../presentation_package/charts/10_complaint_confusion_chat.png). Point at the diagonal, then at high blood pressure, the weakest row.
7. **Finding 2: safety needs recall.** [Emergency detection before and after](../presentation_package/charts/12_emergency_confusion.png): 14, then 41, then 52 of 60 caught.
8. **Why this algorithm.** [Comparison](../presentation_package/charts/13_algorithm_comparison.png): others are no better, and this one runs without a machine-learning library.
9. **Live demo** (see below).
10. **Tests and speed.** [Test result](../presentation_package/charts/05_automated_test_results.png) and [response time](../presentation_package/charts/06_local_chat_p95_latency.png).
11. **Limits and next steps.** Clinician review, real consented messages, a supervised study.

### Demo messages that work without the AI

| Type this | It shows |
|---|---|
| `i have weakness these days` | Supplements at once, with photos and no safety quiz |
| `my baby is not breathing` | Instant emergency advice |
| `saans lene me takleef hai` | Roman Urdu emergency |
| `im having pen in my hand` | Typos are understood |

### Questions you may be asked

- **What is your accuracy?** "94.8% on the dataset's test sentences and 88.0% on short chat messages. Both are synthetic, so it is not medical accuracy."
- **Why not only show the 95%?** "About a third of those test sentences closely resemble training sentences. The chat test is closer to real use."
- **What do precision and recall mean here?** "Recall: of all emergencies, how many we caught. Precision: of our alarms, how many were real. For emergencies, recall matters more."
- **Did you train the language models?** "No. Groq hosts them. We trained three small models and wrote the safety checks around the AI."
- **How good are the Groq models?** "On the same 92 messages Qwen 3.8 27B got 97.8% and GPT-OSS 20B 81.5%. Our small model got 88.0%, without the internet."
- **Would more training help?** "Not with the same data. Real patient messages with consent would."
- **Can it replace a doctor?** "No. No clinician has reviewed it."

## Worked case: sore throat with a reported ibuprofen allergy

> **Synthetic test demonstration—not a real patient, real consultation, diagnosis, or clinical outcome.** This case is based on the documented “Known allergy” conversation in `presentation_package/evidence/E2E_TRANSCRIPTS.txt` and was replayed through the local Flask test client with Groq disabled. It demonstrates application behavior only.

### Initial report

The scripted user says they have had a sore throat since yesterday and reports an allergy to ibuprofen.

### Follow-up information

The test conversation checks whether swallowing is physically difficult (not merely painful) and whether breathing is difficult. Both are answered no. The script reports no other symptoms, describes the sore throat as unchanged and moderate, and reports no medicine taken for this illness. The ibuprofen allergy is retained as a known allergy; the chatbot does not need to ask the same allergy question again.

### How the application processes the case

1. Deterministic consultation rules record throat discomfort, onset, progression, severity, and the reported allergy.
2. The warning-sign check distinguishes pain on swallowing from inability to swallow and checks breathing difficulty.
3. The compiled symptom-pattern rules produce possible explanations, not a diagnosis.
4. Medicine options are passed through the application's safety checks. The product catalogue supplies example product metadata only.
5. Groq is disabled for this replay; the final summary is produced by the local clinical rules and application text.

### Possible explanations shown in the replay

- **Viral throat infection (viral pharyngitis or tonsillitis):** presented as the most common possibility; recent onset fits. The chatbot explicitly says this is not a diagnosis.
- **Bacterial throat infection, such as strep tonsillitis:** remains a possibility that cannot be confirmed or ruled out without examination (and sometimes a swab). No fever or swollen neck glands were reported; no cough or runny nose were reported. The appearance of the tonsils remains unknown.

These are the application's rule-generated explanations in this test run, not verified causes of illness.

### Medicine information and classifications in the output

- **Paracetamol — “Suggested option” in the application card:** general adult information only; the card shows the usual adult dose printed on the pack (500 mg tablets) with its source, and says to ask a pharmacist. It gives no personal dose.
- **Ibuprofen — “Avoid”:** explicitly excluded because the scripted user reported an ibuprofen allergy.
- The card states that medicine data has not been reviewed by a clinician. It does not prepare a prescription because no clinician-approved treatment protocol exists.

The labels above describe the software's output; they are not independent medical advice.

### Final consultation behavior

The final card summarizes the possible explanations, self-care and follow-up information, lists urgent warning signs, and records the known allergy. It says that a clinician may need to assess the patient if symptoms worsen or do not improve. There is no prescription draft, dose, or claimed clinical outcome.

### Evidence and limits

- The transcript source is the `Known allergy` example in `presentation_package/evidence/E2E_TRANSCRIPTS.txt`.
- The focused regression case is `test_known_allergy_excludes_that_medicine` in `app/tests/test_adaptive_consultation.py`; it asserts the allergy is recorded and ibuprofen is marked `Avoid`.
- A local test-client replay of the scripted flow generated the summarized card above with Groq disabled.
- The scenario is test data. It does not demonstrate how a real patient would respond, establish diagnostic accuracy, or validate the clinical rules.

## Numerical analysis and chart guide

All charts are static PNG images. CSV files contain the exact values plotted. The charts describe repository assets, documented test scenarios, automated software tests, and local synthetic-load measurements; they do not represent patients or clinical outcomes.

### 1. Project data inventory

**Chart:** [01_dataset_inventory.png](../presentation_package/charts/01_dataset_inventory.png)  
**CSV:** [dataset_inventory.csv](../presentation_package/data/dataset_inventory.csv)

- **Sources and counts:** `data/scenarios.txt` (50,000 scenario headers); `data/medicines.json` (3,245 products); `data/clinical/clinical_rules.json` (12 pathways, 15 warning-sign definitions, 11 possible-explanation patterns); `data/clinical/medicine_knowledge.json` (25 ingredient entries, 5 interaction rules); `data/clinical/treatment_protocols.json` (6 protocols); and `data/clinical/product_examples.json` (4 mapped product examples).
- **Metric:** Number of headers/entries in each specified list or mapping. Protocol authorization is counted separately in the CSV note: 0 of 6 protocols are authorized.
- **Interpretation:** The repository contains a sizeable dialogue corpus and product catalogue alongside smaller, explicitly structured consultation and safety-rule collections.
- **Limitations:** The bar units differ and are displayed on a logarithmic axis; they must not be summed or compared as equivalent observations. Scenario headers are dialogue-corpus entries, not patients or validated clinical examples. The corpus provenance is not independently verified. Clinical JSON records are compiled knowledge, not clinical outcomes.

### 2. Medicine catalogue field coverage

**Chart:** [02_catalog_field_coverage.png](../presentation_package/charts/02_catalog_field_coverage.png)  
**CSV:** [catalog_field_coverage.csv](../presentation_package/data/catalog_field_coverage.csv)

- **Source:** `data/medicines.json`; **denominator:** 3,245 catalogue records.
- **Values:** Name, form/type, disease, symptoms, usage, image field, product URL field, and offers are populated in 3,245/3,245 records each (100%). Description is populated in 3,231/3,245 (99.57%).
- **Metric:** `non-empty field records / 3,245 × 100`.
- **Interpretation:** The catalogue is structurally complete for the listed fields, with 14 records missing a description.
- **Limitations:** Field presence does not establish correctness, freshness, URL reachability, medicine suitability, or safe use. Product catalogue data is not prescribing authority.

### 3. Symptom/case mix in documented test conversations

**Chart:** [03_test_conversation_complaints.png](../presentation_package/charts/03_test_conversation_complaints.png)  
**CSV:** [test_case_distribution.csv](../presentation_package/data/test_case_distribution.csv)

- **Source:** Initial patient messages in the 11 numbered conversations in `presentation_package/evidence/E2E_TRANSCRIPTS.txt`; **denominator:** 11 scripted test conversations.
- **Values:** Sore throat 4 (36.36%); abdominal pain 3 (27.27%); headache 2 (18.18%); fever 1 (9.09%); nasal congestion/sneezing 1 (9.09%).
- **Metric:** Count each numbered conversation once, by its initial complaint; share is `category count / 11 × 100`.
- **Interpretation:** Sore-throat and abdominal-pain flows are more represented in the documented end-to-end examples than other listed complaints.
- **Limitations:** This is the mix of a small, deliberately scripted test set, not symptom prevalence, demand, or patient demographics. The category labels are grouped from the initial utterances for presentation.

### 4. Medicine catalogue products by form

**Chart:** [04_catalog_product_types.png](../presentation_package/charts/04_catalog_product_types.png)  
**CSV:** [catalog_product_types.csv](../presentation_package/data/catalog_product_types.csv)

- **Source:** `data/medicines.json`; **denominator:** 3,245 product records across 32 distinct raw `@type` labels.
- **Values:** Tablets 1,712 (52.76%); Capsules 332 (10.23%); Injection 182 (5.61%); Cream 170 (5.24%); Syrup 128 (3.94%); Drops 122 (3.76%); Suspension 117 (3.61%); Ointment 76 (2.34%); Lotion 67 (2.06%); Product 63 (1.94%); all remaining 22 labels 276 (8.51%).
- **Metric:** Count products by exact, trimmed `@type`; shares use 3,245 as the denominator. The `Other` row aggregates the 22 lower-frequency labels.
- **Interpretation:** Tablets account for just over half of product entries; catalogue coverage is concentrated in a few form labels.
- **Limitations:** The catalogue includes raw label variants such as `Tablet` and `Tablets`, which remain separate. This chart describes product metadata, not availability, quality, efficacy, or appropriateness.

### 5. Automated software test result

**Chart:** [05_automated_test_results.png](../presentation_package/charts/05_automated_test_results.png)  
**CSV:** [test_run_results.csv](../presentation_package/data/test_run_results.csv)

- **Source:** A fresh local run of the whole suite on 2026-12-25 (`python -m app.tools.run_tests`).
- **Values:** 474 passed, 0 failed, 474 total; pass share 100%, fail share 0%.
- **Metric:** Test runner result counts; `passed / total × 100`.
- **Interpretation:** The selected automated regression suites completed successfully with Groq disabled.
- **Limitations:** This proves only that the executed software assertions passed in this environment. It does not establish clinical validity, real-world reliability, safety, diagnostic accuracy, or patient benefit. No skipped-test count was reported by the runner.

### 6. Local `/chat` performance under synthetic load

**Chart:** [06_local_chat_p95_latency.png](../presentation_package/charts/06_local_chat_p95_latency.png)  
**CSV:** [benchmark_latency.csv](../presentation_package/data/benchmark_latency.csv)

- **Source:** `benchmarks/results/windows.csv`, run `win-20261210-024147`; Windows-native Flask benchmark, optimized app, local-only, Groq off. `app/benchmarks/loadgen.py` sends scripted, non-emergency synthetic symptom conversations to the actual local `/chat` endpoint.
- **Records:** 8 measurements: 1, 10, 20, and 50 concurrent synthetic users for sequential (1 thread) and pooled-8 (8 threads) modes. Each measurement has a 10-second measured window.
- **p95 latency (ms):** Sequential: 33.61, 73.52, 253.22, 518.97; pooled-8: 34.47, 83.68, 153.56, 402.94 for 1, 10, 20, and 50 users respectively.
- **Throughput (requests/s):** Sequential: 42.2, 155.4, 121.8, 118.3; pooled-8: 46.1, 157.0, 152.5, 153.2 for the same user counts.
- **Metric:** p95 is the benchmark's 95th percentile of successful HTTP request latency. Throughput is successful requests divided by the 10-second measurement window.
- **Interpretation:** In this run, p95 latency rose substantially as concurrent users increased. At 20 and 50 users, pooled-8 recorded lower p95 latency than sequential; these are single-run observations.
- **Limitations:** One Windows machine and one run per setting; no confidence intervals or repeated trials. Synthetic workload, Groq disabled, and not a production SLA or general response-time guarantee. This measures application HTTP response time for `/chat`, not clinical response quality.

### 7. Safety-related automated test coverage

**Chart:** [07_safety_test_coverage.png](../presentation_package/charts/07_safety_test_coverage.png)  
**CSV:** [safety_test_coverage.csv](../presentation_package/data/safety_test_coverage.csv)

- **Source:** Test method names in `app/tests/test_*.py`, matched by topic keywords; all belong to the same test collection whose 474 tests passed in the run above.
- **Values:** Emergency/red flags 32; allergy handling 14; pregnancy 6; age/minors 8; drug interactions 1. The CSV lists the exact matched method names.
- **Metric:** Number of method names containing topic keywords; all matched test methods passed in the full run.
- **Interpretation:** The codebase has explicit regression examples for emergency handling and allergy state, with fewer explicitly named interaction tests.
- **Limitations:** Keyword-based counts are not mutually exclusive and can include a test whose name mentions a topic without exhaustively testing it. They measure test inventory, not safety rates, clinical sensitivity, or completeness of safeguards. A method count is not comparable across topics as a quality score.

### 8. Observed live Groq evidence-review outcomes

**Chart:** [08_groq_observed_review_outcomes.png](../presentation_package/charts/08_groq_observed_review_outcomes.png)  
**CSV:** [groq_evidence_review_outcomes.csv](../presentation_package/data/groq_evidence_review_outcomes.csv)

- **Source:** `presentation_package/evidence/CONSULTATION_EXPERIENCE_REPORT_2026-12-13.txt`, dated 2026-12-13; one documented live experiment with synthetic messages.
- **Values:** Evidence review validated in 3 of 5 consultations (60%); 2 of 5 were rejected by validation and shown as rules-only fallback (40%).
- **Metric:** Count and share of the five observed consultations by reported evidence-review outcome.
- **Interpretation:** The application demonstrated fallback behavior when the optional model output did not validate.
- **Limitations:** Small sample, one configured model, and no controlled comparison. These observations are not a model benchmark or a general estimate of availability, success, or fallback frequency.

### 9 to 14. Model accuracy

**Source:** `python -m app.training.evaluate_models`, run on 2026-12-25. **All numbers:** `data/evaluation/results.json`. Explained in [Models and data](MODELS_AND_DATA.md#accuracy).

| Chart | What it shows | CSV files |
|---|---|---|
| [09](../presentation_package/charts/09_complaint_confusion_dataset.png) | Complaint classifier, 212 dataset sentences: 94.8% | `complaint_confusion_dataset_test.csv`, `complaint_scores_dataset_test.csv` |
| [10](../presentation_package/charts/10_complaint_confusion_chat.png) | Complaint classifier, 92 chat messages: 88.0% | `complaint_confusion_chat_test.csv`, `complaint_scores_chat_test.csv` |
| [11](../presentation_package/charts/11_symptom_confusion.png) | Symptom model, 3,000 synthetic patients after 5 questions: 80.8% | `symptom_confusion.csv`, `symptom_scores.csv` |
| [12](../presentation_package/charts/12_emergency_confusion.png) | Emergencies caught: 23%, 68%, 87% | `emergency_scores.csv` |
| [13](../presentation_package/charts/13_algorithm_comparison.png) | Five algorithms on the same data | in `results.json` |
| [14](../presentation_package/charts/14_learning_curve.png) | Score against the amount of training data | in `results.json` |

To read a confusion matrix: each row is the true condition, each column is what the model said. The dark diagonal is correct; anything off it is a mistake.

- **Limitations:** synthetic and AI-written test messages; small tests, so expect several points of uncertainty either way. Not accuracy in patients.

### Analyses not supported by current evidence

- No real-patient or population dataset, patient outcomes, or epidemiological symptom distribution is available.
- No clinical diagnostic-accuracy, treatment-effect, or clinical-safety study is documented.
- The Groq models were compared only on short message-reading tests ([results](MODELS_AND_DATA.md#the-groq-models-on-the-same-tests)), not on whole consultations.
- There are no production logs that support a representative real-world response-time or model-availability estimate.
- The trained models have held-out dataset results ([Models and data](MODELS_AND_DATA.md)). Present them as dataset results, never as diagnostic accuracy in patients.

## Dataset and evidence source register

Prepared for a self-contained, offline presentation package. All figures were derived locally from files already in this repository; the practice messages and the Groq scores are the only parts that used an external API.

| Source | Observed content | Evidence classification | Used for |
|---|---:|---|---|
| `data/medicines.json` | 3,245 product records; 32 raw `@type` labels | Product catalogue data, not patient data | Dataset inventory, field coverage, product-form chart |
| `data/scenarios.txt` | 50,000 scenario headers | Dialogue corpus; provenance not independently verified. Not a validated clinical dataset or a patient count. | Inventory only; not used for symptom frequencies or model evaluation |
| `data/clinical/clinical_rules.json` | 12 pathways, 15 warning-sign definitions, 10 possible-explanation patterns | AI-assisted compiled rules; repository metadata states not clinician-reviewed | Inventory and scripted case interpretation |
| `data/clinical/medicine_knowledge.json` | 25 ingredients, 5 interaction rules | Compiled medicine knowledge; metadata states not clinician-reviewed | Inventory; safety context |
| `data/clinical/treatment_protocols.json` | 6 protocol records; 0 authorized | Protocol definitions; no currently approved dosing authority | Inventory and case limitations |
| `data/clinical/product_examples.json` | 4 ingredient/product mappings | Presentation-only product examples; needs pharmacist review | Inventory only |
| `data/clinical/product_photos.json` | 85 medicines with a checked pack photo | Presentation-only; needs pharmacist review | Not charted |
| `presentation_package/evidence/E2E_TRANSCRIPTS.txt` | 11 numbered scripted conversations captured from the local Flask app | Test conversations; not real patients or clinical outcomes | Initial-complaint distribution and worked case |
| `app/tests/test_*.py` | Automated regression tests | Software test cases, mostly synthetic/mock workflows | Current 474-pass test result; safety-topic test inventory |
| `benchmarks/results/windows.csv` | 120 Windows benchmark rows | Local synthetic-load measurements against the actual app; not production data | Selected 8-row `/chat` latency chart |
| `presentation_package/evidence/CONSULTATION_EXPERIENCE_REPORT_2026-12-13.txt` | One live Groq experiment: 3/5 evidence reviews validated | Small synthetic-message experiment reported 2026-12-13 | Narrow observed-outcome chart only |
| `test_output/prescription_testing_report.html` | Historical report states 217 tests passed | Test report, not a current run; explicitly marks synthetic cases and TEST-ONLY doses | Inspected for context; not used for the current test-result chart |
| `data/evaluation/results.json`, `data/models/evaluation.json` | Held-out results of the three trained models | Dataset results on open and synthetic data, not clinical accuracy | See [Models and data](MODELS_AND_DATA.md) |

### Classification rules used in this package

- **Catalogue data** describes products and metadata; it is not a patient dataset and does not authorize treatment.
- **Compiled clinical content** is application knowledge, not ground truth or clinician-reviewed evidence.
- **Test data** means scripted conversations, test fixtures, and mock values. It cannot be described as real patients or clinical outcomes.
- **Measured system data** means timing/request outcomes measured by the local benchmark against the running application with synthetic inputs. It does not measure clinical quality.
- **Groq experiment data** is the small observation reported in the existing project document. It is not independently replicated here.

The earlier `presentation_package/evidence/CONSULTATION_EXPERIENCE_REPORT_2026-12-13.txt` records 304 tests passing at that report's time. This package uses the fresh 474-test run executed on 2026-12-25, not the older count. The historical prescription HTML report is also not treated as the current result.

### Reproducibility and offline use

`app/tools/generate_analysis.py` reads these repository-local inputs and writes the PNGs and CSVs. The charts themselves are static files: inserting them into PowerPoint does not require Python, a live chatbot, a web server, or internet access.
