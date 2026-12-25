# Consultation experience, Groq reasoning and medicine cards: report

Date: 2026-12-13. Branch `pdc/prescription-workflow`. Nothing has been committed.

## 1. Why Anna asked too many questions (root cause)

Reproduced with "I've had fever and flu since last night." Before: **9 questions** (breathing/chest pain, bleeding, course (asked twice), temperature, fluids/urine, other symptoms, medicines, allergies). After: **3 questions**.

| Cause (where) | Fix |
|---|---|
| `question_engine._q` marked almost every pathway question *required* (onset, course, severity, anything "affecting safety"), so neither the selection logic nor Groq could skip them | *Required* now covers only warning-sign checks and their clarifications, medicine-safety facts, approved-protocol requirements, and pregnancy where a pathway needs it. Duration (onset) is a safety fact because duration rules depend on it |
| Warning screens were grouped by identical urgency: bleeding ("urgent") was asked separately from breathing/chest pain ("emergency") | Screenable signs are grouped across urgency, emergency signs first, at most 4 per question |
| No value-of-information check: cough was asked although "flu" already matched the viral pattern | `_could_change_assessment`: a symptom or feature question is asked only if its answer could change which possible explanations apply |
| "Is it getting better or worse?" was asked about a fever that began last night | Skipped when the symptom started today or last night |
| Bleeding was asked for any fever with flu-like illness on day 1 | Asked once a fever with aches/headache/rash/fatigue has lasted 2 days or more (`min_onset_days: 2`, WHO dengue warning signs). Before that it is in the "get urgent care if" list. Needs clinician sign-off |
| Fluids/urine were asked without any fluid loss | Asked only with vomiting or diarrhoea |
| "Any other symptoms?" was asked after the patient had described several | Asked only when fewer than 2 symptoms are known |
| Medicines and allergies were two questions | One combined question. "No" answers both; "I don't know" leaves both unknown; "no medicine" answers only that part, and allergies are then asked on their own |
| No limit | `question_policy.optional_budget` = 3 optional questions per consultation. A question answered only in part is still finished once |

Facts already given are not asked again (temperature or medicine named in the first message). Unknown stays unknown: "I don't know" to the temperature question is recorded neither as "not measured" nor as a reading.

Bugs found and fixed along the way:
- "Yes, my gums have been bleeding" to a combined screen was taken as an emergency *breathing* problem. Now the "yes" applies to the sign the patient named, and the other signs are asked again.
- "fever" followed by "today" looped on "I'm not sure I understood". Telling Anna when it started now counts as a yes.
- "Which medicine can I take?" repeated the whole summary. It now returns the medicine section only.
- A medicine named in the first message ("…since last night. I took Panadol") was missed because the first "had/took" clause was used.

### Before and after (rules only, reproducible)

Before:
```
P: I've had fever and flu since last night.
A: … Do you have either trouble breathing or chest pain?            P: No
A: … Have you noticed any bleeding from your gums or nose, unusual bruising, or black stools?   P: No
A: … Is your fever getting better, staying the same, or getting worse?   P: No
A: Thanks. Coming back to my earlier question. Is your fever getting better …   P: Same
A: … Have you measured your temperature …?                         P: No
A: … Are you able to drink fluids and pass urine normally?          P: Yes
A: Thanks. Have you noticed any other symptoms?                      P: No
A: … Have you taken any medicine for these symptoms so far …?        P: No
A: … Do you have any allergies to medicines or anything else?        P: No
A: [summary card: medicines as a list of names, "No verified product image available" placeholders]
```
After:
```
P: I've had fever and flu since last night.
A: … Do you have either trouble breathing or chest pain?            P: No
A: … Have you measured your temperature, and if so, what was the highest reading?   P: No
A: … Have you taken any medicine for this yet, and do you have any allergies to medicines?   P: No
A: [summary card: In short → medicine cards with product photos → care plan → urgent warning signs → possible explanations → "What you told me" (folded)]
```

## 2. How Groq now influences the consultation

Before, `understand_patient_message` ran every turn but its result was only stored in a trace and never used. Every failure (no key, timeout, 401, 429, bad JSON, circuit open) returned the same `None`.

Now (`services/ai_reasoning.py`, `services/groq_responder.py`):
- **Explicit status** on every result: `provider`, `status` (validated / invalid / fallback) and `groq_outcome` (ok, disabled, timeout, connection_error, http_401_authentication, http_403_permission, http_404_model_or_endpoint, http_429_rate_limited, http_5xx_server, invalid_json, not_json_object, busy_or_circuit_open). HTTP 200 is not success: every response is checked against a schema.
- **Understanding is applied.** Validated readings add missed symptoms (marked `src: "ai"`, and the patient is told "tell me if I got that wrong"), duration, course and severity. Groq cannot remove what the patient said; conflicts keep the rules' reading and are recorded. A warning sign only Groq noticed becomes *unclear*, which makes Anna ask; Groq never declares or rules out an emergency.
- **Question choice.** Groq picks among eligible questions or skips optional ones; required ones cannot be skipped.
- **Evidence review in the card.** For each retrieved explanation, Groq rates the fit and lists supporting and contradicting facts, which must be the patient's own recorded facts; other text is dropped. Its summary may not name medicines, rank causes ("most likely"), point at "above/below", or give doses. The next step shown always comes from the rules; Groq can only make it more cautious. The footer says whether the review was Groq-validated, invalid, or rules-only.
- **Token budget.** One-word answers ("No", "Same", "38.5") are read by the rules without a Groq call.

Live investigation (real key, synthetic messages only):
- Credential: loaded from the repo `.env` (56 chars, `gsk_` prefix). `groq_diagnostic.py` got HTTP 200 for the model list and a minimal chat; the configured model is available. No key-shaped string was found in the repository, git history or earlier session transcripts, and `.env` is git-ignored, so **I found no evidence of exposure and did not rotate anything** (I cannot rotate keys; if the key was ever shared elsewhere, rotate it in the Groq console and update `.env` yourself).
- Defects found live, and what changed:
  1. Groq rejects JSON mode with HTTP 400 unless the prompt contains the lowercase word "json". The evidence review failed on every call for this reason. Fixed centrally in `generate_structured_response`.
  2. The model echoed input field names (`patterns`/`id`) or renamed keys (`explanations_evaluation`). The input now uses the output's names, and the evidence review is retried once when its output fails validation.
  3. Groq's own JSON check sometimes fails (`json_validate_failed`, HTTP 400). This is now classed as `invalid_json` and retried.
  4. Free-tier limit: 8,000 tokens per minute. A quick consultation, together with the older wording calls, can hit `http_429_rate_limited` or the circuit breaker. The card then says the summary is rules-only.
- Measured after the fixes: in the live app the message reading was validated on every turn tested, and Groq chose the temperature question. The evidence review validated in **3 of 5** live consultations, even with one retry; the other 2 were rejected by validation, and their cards said "rules-only". Groq contributes when it is available. It is **not** reliable enough to depend on, and the rules remain the authority.

## 3. Medicine cards and images

Why there were no images:
1. Nothing set `verified_image`, so every card showed the placeholder.
2. Catalogue product URLs are relative (`/p/...`), so links resolved to this app and returned 404.
3. Found in the browser: the catalogue's regional image host (`dvago-assets.s3.ap-southeast-1.amazonaws.com`) reset the browser's connection (`ERR_CONNECTION_RESET`, `naturalWidth: 0`), while the server and curl fetched the same file (HTTP 200). Whether a direct `<img>` loads therefore depends on the visitor's network.
4. The broken-image fallback never ran: the image had already failed before the error listener was attached, and the listener looked in the wrong element once the image sat inside a link.

Fix:
- `data/clinical/product_examples.json` pins one exact, single-ingredient adult catalogue product per ingredient: paracetamol → Calpol tablets, ibuprofen → Brufen tablets, cetirizine → Rigix tablets, ORS → Osmolar sachets. Loratadine has no verified product, so it gets no photo. Each mapping is re-checked at load time: the row exists, its ingredients are exactly the mapped one, and its image host is allowlisted. The image URLs and product pages returned HTTP 200 on 2026-12-13.
- `/product-image/<ingredient>`: the server fetches only mapped, allowlisted URLs, accepts only `image/*` up to 2 MB, and caches in memory (failures for 5 minutes). Unknown names return 404.
- Product links are absolute (`https://www.dvago.pk/p/...`). Clicking the photo or "View product page" opens the product page.
- Fallback fixed: an already-failed image shows "Product image unavailable".
- The mapping is presentation only. Medicines come from the matched care protocol and its safety checks, never from the catalogue's `usage`/`symptoms` fields. A medicine marked Avoid gets no product photo.

Each card shows: photo, product name and generic name, status badge, "Used for", "Dose", "Check first", two key cautions (the rest under "More safety information"), and "Example product sold in Pakistan … not a brand recommendation".

**Dosage (Part 4 asked for "medicine with dosage").** This conflicts with Part 3 and the existing safety rules. The card shows a dose only when a **clinician-approved protocol** produced a prescription draft, labelled "approved protocol, waiting for a clinician to authorize it". No real protocol is approved yet, so in practice the card reads "follow the package leaflet or ask a pharmacist". The product's pack strength appears only in the photo and on the product page, never as a dose.

## 4. Care plan layout

Order: alert (if any) → **In short** → **Medicine information** (cards) → **Care plan** (self-care, when to see a clinician, follow-up, not recommended, prescription status) → **Get urgent medical care if you notice** (always visible) → **Possible explanations** (with the AI evidence review when validated) → **What you told me** (folded: about you, symptoms, findings, warning-sign check, still unknown) → sources and reasoning status. Symptoms and denials now appear once, in the folded section, instead of in three places.

## 5. Pakistan / dengue review

- Dengue is not assumed or diagnosed. The dengue explanation appears only with fever plus aches, headache, rash or fatigue, and says it needs a blood test.
- Bleeding is no longer asked for every fever. It is asked from day 2 with dengue-compatible symptoms (WHO warning signs). Before that it is in the safety-net list.
- No regional protocol or geography-based medicine rule was added.
- Gaps found (left for a clinician, see §7): a fever with no other symptom matches no care protocol, so no medicine information is shown. Fever with "flu" but no aches does not trigger the dengue NSAID caution, so ibuprofen is offered on day 1. The existing dengue text mentions Pakistan without an approved local protocol.

## 6. Limitations

| Area | Status |
|---|---|
| Groq credential | Valid; model available; no exposure found. Rotation (if ever needed) must be done by you |
| Groq reasoning | Working and validated in many live calls, but intermittent: free-tier rate limit (8,000 tokens/min), malformed JSON from the model, renamed keys. Every outcome is labelled; nothing unvalidated is shown |
| AI assessment | Advisory only, limited to retrieved explanations and the patient's own facts. Not a diagnosis. Not clinically validated |
| Clinical evidence | Rules and medicine data are compiled from public sources (NHS, WHO, CDC) and **not reviewed by a clinician** |
| Clinical protocols | No clinician-approved protocol exists, so no doses are given. The question budget and onset thresholds are engineering choices pending clinical review |
| Product photos | 4 ingredients mapped by hand. The catalogue has no ingredient field. The mapping needs a pharmacist check |
| Testing | 304 automated tests + live browser checks. This is software testing, **not clinical validation** |

## 7. Clinical decisions requiring clinician review

1. Question budget (3 optional) and which questions are *required*.
2. Bleeding screen from day 2 of fever with aches/headache/rash/fatigue (`min_onset_days: 2`), and fluids asked only with vomiting/diarrhoea.
3. Skipping "better or worse" for symptoms that began today or last night.
4. Whether ibuprofen should be withheld for **any** acute fever in Pakistan until dengue is excluded (currently only when the dengue pattern matches).
5. A care protocol for fever with no other symptoms (currently none, so no medicine information).
6. The four example products in `product_examples.json` (pharmacist check).
7. Any dose shown on cards must come from an approved protocol.

## 8. Files changed in this task

- `services/question_engine.py`: adaptive question policy (required scope, merged screens, value-of-information, onset/duration conditions, budget, combined medicines + allergies question).
- `services/patient_profile.py`: combined medicines/allergies answer; volunteered medicine in longer messages.
- `services/consultation.py`: combined-question state; `reasoning_facts`, `next_action_level`; example product per medicine.
- `services/warning_signs.py`: "yes" applies to the named sign.
- `services/intent_classifier.py`: "today"/"since 2 days" after "are you experiencing it yourself?" counts as yes.
- `services/ai_reasoning.py`: rewritten around schema validation, status/outcome, `merge_understanding`, grounded evidence review, summary filter, `needs_understanding`.
- `services/groq_responder.py`: `last_outcome()`, the lowercase "json" fix, `json_validate_failed` handled as invalid output and retried.
- `services/product_examples.py` (new), `data/clinical/product_examples.json` (new): product photo mapping and same-origin image serving.
- `services/consultation_report.py`: new card order, "In short", medicine cards, AI review and reasoning status.
- `app_flask.py`: Groq understanding merged into the turn; evidence review grounded in patient facts; `/product-image/<slug>`; medicine-options intent fix.
- `data/clinical/clinical_rules.json`: `question_policy`, bleeding/hydration conditions, extra bleeding phrasings.
- `templates/base.html`: broken-image fallback. `static/css/app.css`: card styles.
- `docs/MODELS_AND_AI.md`: updated Groq and medicine-card description.
- Tests: `test_consultation_experience.py` (new, 42 tests). Updated `test_adaptive_consultation.py`, `test_consultation.py`, `test_symptom_conversation.py` where the question order intentionally changed.

## 9. Verification

- `GROQ_LLM_ENABLED=0 python -m unittest test_consultation_experience test_adaptive_consultation test_consultation test_prescription test_intent test_chatbot test_symptom_conversation test_emergency_safety test_concurrency test_ai_reasoning test_groq_diagnostics` → **304 tests OK**. Groq is mocked; no test uses the network.
- Live app (`anna-balla` preview, Groq on) in the browser: fever-and-flu consultation in 3 questions. Both product photos loaded (`naturalWidth` 1080 and 600, served from `/product-image/...`) and link to the exact product pages. The broken-image fallback was shown when the source was pointed at a missing product (route returned 404). Layout was checked at 417 px and 1280 px wide.
