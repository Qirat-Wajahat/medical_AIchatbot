"""Train and evaluate the project's own models, and learn the consultation style of data/scenarios.txt.

    python -m app.training.download_datasets
    python -m app.training.train_models

Writes data/models/{complaint_model,symptom_model,emergency_model,scenario_knowledge}.json, then runs
app.training.evaluate_models. The files are plain JSON (weights and probabilities), so loading them cannot
execute code, unlike the pickles they replace.

1. Complaint classifier: TF-IDF + logistic regression over patient-style text (Gretel train split, the distinct
   patient texts of scenarios.txt and synthetic chat-style messages from data/training).
2. Symptom model: Bernoulli naive Bayes over 49 conditions from DDXPlus patients. Measured on DDXPlus's
   separate test split, including with only the answers this app can collect in a short consultation.
3. Emergency detector: words and letter groups + logistic regression over synthetic messages in data/training.
4. Scenario knowledge: which questions the doctor in scenarios.txt asks for which complaint, matching
   answers, and the doctor's manner.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline, make_union

from app import ROOT_DIR
from app.ai import emergency_model
from app.ai.symptom_model import QUESTIONS, TRACKER_EVIDENCE, pain_features
from app.training import chat_data

EXTERNAL = os.path.join(ROOT_DIR, "data", "external")
SCENARIOS = os.path.join(ROOT_DIR, "data", "scenarios.txt")
MODELS = os.path.join(ROOT_DIR, "data", "models")
SEED = 7

# scenarios.txt label -> label used by the complaint classifier
SCENARIO_LABELS = {
    "Viral upper respiratory infection": "common cold", "Dengue fever": "dengue", "Migraine": "migraine",
    "Urinary tract infection": "urinary tract infection",
    "Acute gastritis / gastroenteritis": "gastroenteritis",
}


def _save(name: str, data) -> None:
    os.makedirs(MODELS, exist_ok=True)
    path = os.path.join(MODELS, name)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, ensure_ascii=False, separators=(",", ":") if "model" in name else None,
                  indent=None if "model" in name else 2)
        handle.write("\n")
    print(f"wrote {name} ({os.path.getsize(path):,} bytes)")


# ---------------------------------------------------------------- scenarios

def read_scenarios() -> list[dict]:
    with open(SCENARIOS, encoding="utf-8") as handle:
        blocks = re.split(r"\n\s*\n", handle.read().strip())
    rows = []
    for block in blocks:
        turns = [line.partition(": ") for line in block.split("\n")[1:]]
        doctor_end = turns[-1][2]
        label = re.search(r"most likely represents (.+?)\. (.+)", doctor_end)
        if len(turns) != 8 or not label:
            continue
        rows.append({"label": label[1], "explanation": label[2], "opening": turns[1][2],
                     "complaint": turns[4][2], "question": turns[5][2], "answer": turns[6][2]})
    return rows


def _stems(text: str) -> set[str]:
    stop = {"the", "you", "any", "have", "has", "had", "there", "your", "did", "are", "not", "with", "this", "but"}
    return {w[:5] for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in stop}


def _match_answers(questions: list[str], answers: list[str]) -> dict[str, str]:
    """The dialogues pair questions and answers at random (about two in three do not fit), so each question
    keeps only an answer that shares its content words."""
    scored = sorted(((len(_stems(q) & _stems(a)), q, a) for q in questions for a in answers), reverse=True)
    out = {}
    for score, question, answer in scored:
        if score and question not in out and answer not in out.values():
            out[question] = answer
    open_q, open_a = [q for q in questions if q not in out], [a for a in answers if a not in out.values()]
    if len(open_q) == len(open_a) == 1:
        out[open_q[0]] = open_a[0]             # by elimination ("fluids" / "I can drink some water")
    return out


def learn_scenarios(rows: list[dict]) -> dict:
    by_label = defaultdict(list)
    for row in rows:
        by_label[row["label"]].append(row)
    topics = []
    for label, items in sorted(by_label.items()):
        questions = Counter(r["question"] for r in items)
        matched = _match_answers(list(questions), sorted({r["answer"] for r in items}))
        topics.append({
            "condition": SCENARIO_LABELS[label], "scenario_label": label, "dialogues": len(items),
            "complaints": sorted({r["complaint"] for r in items}),
            "questions": [{"text": q, "times_asked": n, "example_answer": matched.get(q)}
                          for q, n in questions.most_common()],
            "explanation": Counter(r["explanation"] for r in items).most_common(1)[0][0],
        })
    distinct = len({(r["complaint"], r["question"], r["answer"]) for r in rows})
    fits = sum(1 for r in rows for t in topics for q in t["questions"]
               if q["text"] == r["question"] and q["example_answer"] == r["answer"])
    return {"meta": {"source": "data/scenarios.txt", "dialogues": len(rows), "distinct_exchanges": distinct,
                     "distinct_complaints": len({r["complaint"] for r in rows}),
                     "distinct_questions": len({r["question"] for r in rows}),
                     "answers_that_fit_their_question": round(fits / len(rows), 3),
                     "use": "Question choice and consultation manner. Not clinical evidence."},
            "openings": [o for o, _ in Counter(r["opening"] for r in rows).most_common()], "topics": topics}


# ---------------------------------------------------------------- complaint classifier

def _jsonl(name: str) -> tuple[list[str], list[str]]:
    with open(os.path.join(EXTERNAL, "symptom_to_diagnosis", name), encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return [r["input_text"] for r in rows], [r["output_text"] for r in rows]


def _classifier():
    return make_pipeline(TfidfVectorizer(sublinear_tf=True, strip_accents="unicode"),
                         LogisticRegression(C=10, max_iter=3000))


def complaint_training(rows: list[dict]) -> tuple[list, list, list]:
    """(dataset texts, texts of scenarios.txt, chat-style texts), without any text of the test split."""
    test_x, test_y = _jsonl("test.jsonl")
    seen = {re.sub(r"\W+", " ", t.lower()).strip() for t in test_x}
    pairs = [(t, y) for t, y in zip(*_jsonl("train.jsonl"))
             if re.sub(r"\W+", " ", t.lower()).strip() not in seen]          # no test text in training
    scenario = sorted({(f"{r['complaint']} {r['answer']}", SCENARIO_LABELS[r["label"]]) for r in rows})
    return pairs, scenario, [(r["text"], r["label"]) for r in chat_data.complaints()]


def train_complaints(rows: list[dict]) -> tuple[dict, dict]:
    test_x, test_y = _jsonl("test.jsonl")
    pairs, scenario, chat = complaint_training(rows)

    def evaluate(train_pairs):
        model = _classifier().fit([t for t, _ in train_pairs], [y for _, y in train_pairs])
        proba, classes = model.predict_proba(test_x), model.classes_
        order = np.argsort(-proba, axis=1)
        truth = np.array(test_y)
        return model, proba, {
            "top1": round(float((classes[order[:, 0]] == truth).mean()), 3),
            "top3": round(float(np.mean([t in classes[o[:3]] for t, o in zip(truth, order)])), 3)}

    _, _, without = evaluate(pairs + scenario)
    model, proba, scores = evaluate(pairs + scenario + chat)
    # A guess is shown only above a confidence chosen by cross-validation on the training data.
    texts, labels = [t for t, _ in pairs + chat], np.array([y for _, y in pairs + chat])
    cv = cross_val_predict(_classifier(), texts, labels, method="predict_proba",
                           cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    classes = np.unique(labels)
    right, top = classes[cv.argmax(1)] == labels, cv.max(1)
    top, right = top[:len(pairs)], right[:len(pairs)]     # judged on the dataset's texts: some practice messages are too vague
    threshold = next((t for t in np.arange(0.2, 0.9, 0.05) if right[top >= t].mean() >= 0.97), 0.85)
    shown = proba.max(1) >= threshold
    hits = model.classes_[proba.argmax(1)] == np.array(test_y)
    # Scenario conditions: train on one complaint wording, test on the other.
    held = []
    for keep in (0, 1):
        first = {label: sorted({r["complaint"] for r in rows if r["label"] == label}) for label in SCENARIO_LABELS}
        train = [(f"{r['complaint']} {r['answer']}", SCENARIO_LABELS[r["label"]]) for r in rows
                 if r["complaint"] == first[r["label"]][keep]]
        m = _classifier().fit([t for t, _ in pairs + chat + sorted(set(train))], [y for _, y in pairs + chat + sorted(set(train))])
        held += [m.predict([first[label][1 - keep]])[0] == SCENARIO_LABELS[label] for label in SCENARIO_LABELS]
    evaluation = {
        "train_texts": len(pairs) + len(scenario) + len(chat), "of_which_from_scenarios": len(scenario),
        "of_which_synthetic_chat": len(chat),
        "test_texts": len(test_x), "conditions": len(model.classes_), **scores,
        "before_chat_messages": without, "confidence_threshold": round(float(threshold), 2),
        "share_answered_at_threshold": round(float(shown.mean()), 3),
        "top1_when_answered": round(float(hits[shown].mean()), 3),
        "unseen_scenario_wording_correct": f"{sum(held)}/{len(held)}",
    }
    vectorizer, regression = model.steps[0][1], model.steps[1][1]
    terms = vectorizer.get_feature_names_out()
    weights = {term: [round(float(vectorizer.idf_[i]), 3)] + [round(float(w), 2) for w in regression.coef_[:, i]]
               for i, term in enumerate(terms)}
    return {"classes": list(model.classes_), "threshold": round(float(threshold), 2),
            "intercept": [round(float(v), 3) for v in regression.intercept_], "terms": weights}, evaluation


# ---------------------------------------------------------------- emergency detector

def _emergency_pipeline():
    return make_pipeline(make_union(
        TfidfVectorizer(sublinear_tf=True, analyzer=emergency_model.words),
        TfidfVectorizer(sublinear_tf=True, analyzer=emergency_model.letter_groups)), LogisticRegression(C=10, max_iter=3000))


def train_emergencies() -> tuple[dict, dict]:
    rows = chat_data.emergencies(complaint_training([])[0])
    texts, urgent = [r["text"] for r in rows], np.array([r["label"] == "emergency" for r in rows])
    cv = cross_val_predict(_emergency_pipeline(), texts, urgent, method="predict_proba",
                           cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
    # A false alarm frightens people, so the threshold lets through about 1 in 100 ordinary practice messages.
    threshold = round(float(np.quantile(cv[~urgent], 0.99)), 2)
    model = _emergency_pipeline().fit(texts, urgent)
    union, regression = model.steps[0][1], model.steps[1][1]
    tables, start = [], 0
    for _name, vectorizer in union.transformer_list:
        terms = vectorizer.get_feature_names_out()
        weights = regression.coef_[0][start:start + len(terms)]
        tables.append({t: [round(float(vectorizer.idf_[i]), 3), round(float(weights[i]), 3)] for i, t in enumerate(terms)})
        start += len(terms)
    evaluation = {"train_messages": len(rows), "of_which_emergencies": int(urgent.sum()), "threshold": threshold,
                  "cross_validation": {"emergencies_found": round(float((cv[urgent] >= threshold).mean()), 3),
                                       "false_alarms": round(float((cv[~urgent] >= threshold).mean()), 3)}}
    return {"threshold": threshold, "intercept": round(float(regression.intercept_[0]), 4),
            "words": tables[0], "letters": tables[1]}, evaluation


# ---------------------------------------------------------------- symptom model

def _patients(name: str, evidences: dict, index: dict, conditions: dict, limit=None):
    xs, ys, initial = [], [], []
    with open(os.path.join(EXTERNAL, "ddxplus", name), encoding="utf-8") as handle:
        for i, row in enumerate(csv.DictReader(handle)):
            if limit and i >= limit:
                break
            codes = re.findall(r"E_\d+(?:_@_V_\d+|_@_\d+)?", row["EVIDENCES"])
            names = {c for c in codes if c in index} | pain_features(codes, evidences)
            if any(re.fullmatch(r"E_136_@_[1-9]\d*", c) for c in codes):
                names.add("itching")
            xs.append([index[n] for n in names if n in index])
            ys.append(conditions[row["PATHOLOGY"]])
            initial.append(row["INITIAL_EVIDENCE"])
    x = np.zeros((len(xs), len(index)), dtype=np.float32)
    for i, columns in enumerate(xs):
        x[i, columns] = 1
    return x, np.array(ys), initial


def _entropy(p):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(-1)


def _short_consultation(x, y, log1, log0, prior, index, askable, start, questions=5):
    """Accuracy when the patient volunteers up to three complaints the app recognises and the model then asks
    ``questions`` questions, each the most informative one. Returns the scores and the first choice per patient."""
    p1 = np.exp(log1)
    ranks, choices = [], []
    for row, truth in zip(x, y):
        volunteered = [c for c in start if row[c]][:3]
        score, known = prior + log1[:, volunteered].sum(1), set(volunteered)
        for _ in range(questions):
            post = np.exp(score - score.max())
            post /= post.sum()
            options = [c for c in askable if c not in known]
            yes = post @ p1[:, options]
            after_yes = post[:, None] * p1[:, options] / yes
            after_no = post[:, None] * (1 - p1[:, options]) / (1 - yes)
            expected = yes * _entropy(after_yes.T) + (1 - yes) * _entropy(after_no.T)
            best = options[int(expected.argmin())]
            score = score + (log1 if row[best] else log0)[:, best]
            known.add(best)
        ranks.append(int((score > score[truth]).sum()))
        choices.append(int(score.argmax()))
    ranks = np.array(ranks)
    return {f"top{k}": round(float((ranks < k).mean()), 3) for k in (1, 3, 5)}, choices


def train_symptoms() -> tuple[dict, dict]:
    with open(os.path.join(EXTERNAL, "ddxplus", "release_evidences.json"), encoding="utf-8") as handle:
        evidences = json.load(handle)
    with open(os.path.join(EXTERNAL, "ddxplus", "release_conditions.json"), encoding="utf-8") as handle:
        spec = json.load(handle)
    conditions = {name: i for i, name in enumerate(sorted(spec))}
    names = [e for e, v in evidences.items() if v["data_type"] == "B"]
    names += sorted({v for v in TRACKER_EVIDENCE.values() if not v.startswith("E_")})
    index = {n: i for i, n in enumerate(names)}
    x, y, _ = _patients("validate.csv", evidences, index, conditions)
    counts = np.bincount(y, minlength=len(conditions)).astype(float)
    ones = np.zeros((len(conditions), len(names)))
    for c in range(len(conditions)):
        ones[c] = x[y == c].sum(0)
    p1 = (ones + 1) / (counts[:, None] + 2)
    prior = np.log(counts / counts.sum())
    log1, log0 = np.log(p1), np.log(1 - p1)

    tx, ty, _ = _patients("test.csv", evidences, index, conditions)
    scores = tx @ (log1 - log0).T + log0.sum(1) + prior
    rank = (scores > scores[np.arange(len(ty)), ty][:, None]).sum(1)
    start = [index[v] for v in dict.fromkeys(TRACKER_EVIDENCE.values())]
    askable = sorted(set(start) | {index[c] for c in QUESTIONS})
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(ty), 3000, replace=False)
    ask = lambda n: _short_consultation(tx[sample], ty[sample], log1, log0, prior, index, askable, start, n)
    none, (five, choices) = ask(0)[0], ask(5)
    matrix = np.zeros((len(conditions), len(conditions)), int)
    np.add.at(matrix, (ty[sample], choices), 1)
    with open(os.path.join(ROOT_DIR, "data", "evaluation", "symptom_confusion.json"), "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"note": "Rows: true condition, columns: first choice after 5 questions (3,000 synthetic DDXPlus test patients).",
                   "conditions": list(conditions), "matrix": matrix.tolist()}, handle)
    evaluation = {
        "train_patients": int(len(y)), "test_patients": int(len(ty)), "conditions": len(conditions),
        "all_answers": {f"top{k}": round(float((rank < k).mean()), 3) for k in (1, 3, 5)},
        "short_consultation_0_questions": none,
        "short_consultation_5_questions": five,
        "short_consultation_sample": 3000,
        "note": "DDXPlus patients are synthetic, so these figures measure agreement with that simulator, "
                "not diagnostic accuracy in real patients.",
    }
    keep = askable
    model = {"conditions": [{"name": c, "severity": spec[c]["severity"], "prior": round(float(prior[i]), 3)}
                            for c, i in conditions.items()],
             "features": {names[k]: [round(float(p), 4) for p in p1[:, k]] for k in keep}}
    return model, evaluation


def main() -> int:
    rows = read_scenarios()
    scenario = learn_scenarios(rows)
    complaints, complaint_eval = train_complaints(rows)
    symptoms, symptom_eval = train_symptoms()
    emergencies, emergency_eval = train_emergencies()
    _save("scenario_knowledge.json", scenario)
    _save("complaint_model.json", complaints)
    _save("symptom_model.json", symptoms)
    _save("emergency_model.json", emergencies)
    evaluation = {"clinical_validation": "None. These are held-out dataset results, not a clinical evaluation.",
                  "scenarios": scenario["meta"], "complaint_classifier": complaint_eval,
                  "symptom_model": symptom_eval, "emergency_model": emergency_eval}
    _save("evaluation.json", evaluation)
    from app.training import evaluate_models
    return evaluate_models.main()


if __name__ == "__main__":
    sys.exit(main())
