"""Score every trained model in this project, and draw the confusion matrices.

    python -m app.training.evaluate_models        (about a minute; needs scikit-learn and data/external)

Reads the models the app uses (data/models) and writes
  data/evaluation/results.json                all numbers
  presentation_package/data/*.csv             per-condition scores and confusion matrices
  presentation_package/charts/09..14_*.png    charts
Every test set is synthetic or written for testing. None of these figures is clinical accuracy.
"""
import csv
import json
import math
import os
import re
import subprocess
import sys

import numpy as np

from app import ROOT_DIR
from app.ai import symptom_model
from app.training import chat_data

SEED = 7
CHARTS = os.path.join(ROOT_DIR, "presentation_package", "charts")
TABLES = os.path.join(ROOT_DIR, "presentation_package", "data")
BLUES = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, MUTED, BLUE, ORANGE, GREEN = "#191919", "#666666", "#257de0", "#f47230", "#00b894"
SHORT = {"gastroesophageal reflux disease": "acid reflux (GERD)", "urinary tract infection": "urinary infection"}


def wilson(right: int, total: int) -> list[float]:
    """95% confidence interval of a share."""
    z, p = 1.96, right / total
    middle, spread = p + z * z / (2 * total), z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return [round((middle - spread) / (1 + z * z / total), 3), round((middle + spread) / (1 + z * z / total), 3)]


# ---------------------------------------------------------------- scores

def complaint_ranking(text: str) -> list[tuple[str, float]]:
    """All conditions with the app's own model, without its confidence threshold."""
    model = symptom_model._load("complaint_model.json")
    kept = model["threshold"]
    model["threshold"] = 0
    try:
        found = symptom_model.classify_complaint(text, limit=len(model["classes"]))
    finally:
        model["threshold"] = kept
    return [(m["condition"], m["score"]) for m in found]


def complaint_scores(texts: list[str], truth: list[str]) -> tuple[dict, list, np.ndarray]:
    model = symptom_model._load("complaint_model.json")
    ranked = [complaint_ranking(t) for t in texts]
    first = [r[0][0] if r else "(no answer)" for r in ranked]
    names = sorted(set(truth) | set(first))
    matrix = np.zeros((len(names), len(names)), int)
    for t, p in zip(truth, first):
        matrix[names.index(t), names.index(p)] += 1
    rows = []
    for i, name in enumerate(names):
        right, actual, said = int(matrix[i, i]), int(matrix[i].sum()), int(matrix[:, i].sum())
        if actual:
            precision, recall = right / said if said else 0.0, right / actual
            rows.append({"condition": name, "precision": round(precision, 3), "recall": round(recall, 3),
                         "f1": round(2 * precision * recall / (precision + recall), 3) if right else 0.0, "messages": actual})
    right = sum(t == p for t, p in zip(truth, first))
    sure = [(t, r[0][0]) for t, r in zip(truth, ranked) if r and r[0][1] >= model["threshold"]]
    return {"messages": len(texts), "top1": round(right / len(texts), 3), "top1_95_interval": wilson(right, len(texts)),
            "top3": round(sum(t in [c for c, _ in r[:3]] for t, r in zip(truth, ranked)) / len(texts), 3),
            "macro_precision": round(float(np.mean([r["precision"] for r in rows])), 3),
            "macro_recall": round(float(np.mean([r["recall"] for r in rows])), 3),
            "macro_f1": round(float(np.mean([r["f1"] for r in rows])), 3),
            "answered_when_sure": round(len(sure) / len(texts), 3),
            "top1_when_sure": round(sum(t == p for t, p in sure) / max(len(sure), 1), 3),
            "per_condition": rows}, names, matrix


_ALARM = re.compile(r"needs urgent attention|can be a medical emergency|call your local emergency number now|"
                    r"This could be an emergency|poison (?:control|centre|center)")


def emergency_scores(rows: list[dict]) -> dict:
    """What the whole app answers to each message, Groq off: with the phrases it had before, the new phrases, and the
    trained detector as well."""
    os.environ.update(GROQ_LLM_ENABLED="0", ANNA_RATE_LIMIT="0", DISABLE_NLTK_DOWNLOADS="1")
    os.environ.setdefault("FLASK_SECRET_KEY", "evaluation-only")
    from app.ai import emergency_model
    from app.conversation import emergency_phrases, symptom_analyzer
    from app.main import app

    def alarm(text):
        reply = app.test_client().post("/chat", json={"message": text}).get_json()["messages"][-1]["text"]
        return bool(_ALARM.search(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", reply))))

    holder = symptom_analyzer if hasattr(symptom_analyzer, "PATTERNS") else emergency_phrases
    patterns, detector, out = holder.PATTERNS, emergency_model.looks_urgent, {}
    try:
        for name, phrases, model in (("old phrase list", (), False), ("new phrase rules", patterns, False),
                                     ("rules + trained detector", patterns, True)):
            holder.PATTERNS = phrases
            emergency_model.looks_urgent = detector if model else (lambda _text: False)
            said = [alarm(r["text"]) for r in rows]
            for part in ("tuning", "final"):
                pairs = [(r["label"] == "emergency", s) for r, s in zip(rows, said) if r["split"] == part]
                tp, fn = sum(y and s for y, s in pairs), sum(y and not s for y, s in pairs)
                fp, tn = sum(s and not y for y, s in pairs), sum(not s and not y for y, s in pairs)
                out.setdefault(part, {})[name] = {
                    "caught": tp, "missed": fn, "false_alarms": fp, "correctly_calm": tn,
                    "recall": round(tp / (tp + fn), 3), "recall_95_interval": wilson(tp, tp + fn),
                    "precision": round(tp / max(tp + fp, 1), 3), "false_alarm_rate": round(fp / (fp + tn), 3)}
    finally:
        holder.PATTERNS, emergency_model.looks_urgent = patterns, detector
    return out


def emergency_scores_in_app_environment() -> dict:
    """The app's packages are in .venv, scikit-learn often is not: score with the interpreter that can run the app."""
    own = next((p for p in (os.path.join(ROOT_DIR, ".venv", "Scripts", "python.exe"), os.path.join(ROOT_DIR, ".venv", "bin", "python"))
                if os.path.exists(p)), sys.executable)
    done = subprocess.run([own, "-W", "ignore", "-m", "app.training.evaluate_models", "--emergencies"], cwd=ROOT_DIR,
                          capture_output=True, text=True, encoding="utf-8", timeout=300)
    if done.returncode:
        raise RuntimeError(done.stderr[-1500:])
    return json.loads(done.stdout.strip().splitlines()[-1])


def compare_algorithms(train, test, chat) -> tuple[list, list]:
    """The same training texts with other algorithms, and the current one with less data."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.naive_bayes import ComplementNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline, make_union
    from sklearn.svm import LinearSVC
    words = lambda **k: TfidfVectorizer(sublinear_tf=True, strip_accents="unicode", **k)
    logistic = lambda: LogisticRegression(C=10, max_iter=3000)
    choices = {
        "Nearest neighbour": lambda: make_pipeline(words(), KNeighborsClassifier(1, metric="cosine")),
        "Naive Bayes": lambda: make_pipeline(words(), ComplementNB()),
        "Linear SVM": lambda: make_pipeline(words(), LinearSVC()),
        "Logistic regression, words + letters": lambda: make_pipeline(
            make_union(words(), words(analyzer="char_wb", ngram_range=(3, 5))), logistic()),
        "Logistic regression (used)": lambda: make_pipeline(words(), logistic())}
    base, extra = train
    x, y = [t for t, _ in base + extra], [c for _, c in base + extra]
    folds, rows = StratifiedKFold(5, shuffle=True, random_state=SEED), []
    for name, build in choices.items():
        cv, model = cross_val_score(build(), x, y, cv=folds), build().fit(x, y)
        rows.append({"algorithm": name, "cross_validation": round(float(cv.mean()), 3), "cross_validation_sd": round(float(cv.std()), 3),
                     "dataset_test": round(float(model.score(*test)), 3), "chat_test": round(float(model.score(*chat)), 3)})
    curve, by = [], {}
    for text, label in base:
        by.setdefault(label, []).append((text, label))
    for size in (5, 10, 20, 30, 40):
        runs = []
        for seed in range(3):
            rng = np.random.default_rng(seed)
            part = [items[i] for items in by.values() for i in rng.permutation(len(items))[:size]]
            model = choices["Logistic regression (used)"]().fit([t for t, _ in part], [c for _, c in part])
            runs.append((model.score(*test), model.score(*chat)))
        curve.append({"texts_per_condition": size, "dataset_test": round(float(np.mean([r[0] for r in runs])), 3),
                      "chat_test": round(float(np.mean([r[1] for r in runs])), 3)})
    return rows, curve


# ---------------------------------------------------------------- charts

def _plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#cccccc",
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _titles(fig, title, note):
    fig.suptitle(title, x=0.01, y=0.995, ha="left", va="top", fontsize=17, fontweight="bold")
    fig.text(0.01, 0.005, note, ha="left", va="bottom", fontsize=9.5, color=MUTED)


def _save_chart(fig, name):
    os.makedirs(CHARTS, exist_ok=True)
    fig.savefig(os.path.join(CHARTS, name), dpi=170, facecolor="white")


def draw_matrix(names, matrix, title, note, file, size, numbers=True):
    from matplotlib.colors import LinearSegmentedColormap
    plt = _plot()
    rows = [i for i in range(len(names)) if matrix[i].sum()]
    share = matrix[rows] / matrix[rows].sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.035, 1, 0.915))
    ax.imshow(share, cmap=LinearSegmentedColormap.from_list("blues", BLUES), vmin=0, vmax=1, aspect="auto")
    labels, small = [SHORT.get(n, n) for n in names], 8.5 if numbers else 6.5
    ax.set_xticks(range(len(names)), labels, rotation=60 if numbers else 90, ha="right" if numbers else "center",
                  rotation_mode="anchor" if numbers else "default", fontsize=small)
    ax.set_yticks(range(len(rows)), [labels[i] for i in rows], fontsize=small)
    ax.set_xlabel("What the model said"), ax.set_ylabel("True condition")
    ax.set_xticks(np.arange(-.5, len(names)), minor=True), ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="#e8e8e8", linewidth=0.6)
    ax.tick_params(which="both", length=0)
    if numbers:
        for r, i in enumerate(rows):
            for c in np.nonzero(matrix[i])[0]:
                ax.text(c, r, matrix[i, c], ha="center", va="center", fontsize=9, color="white" if share[r, c] > 0.45 else INK)
    _titles(fig, title, note)
    _save_chart(fig, file)
    plt.close(fig)


def draw_emergencies(scores):
    from matplotlib.colors import LinearSegmentedColormap
    plt = _plot()
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.4), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.06, 1, 0.84), wspace=0.06)
    for ax, (name, s) in zip(axes, scores.items()):
        m = np.array([[s["caught"], s["missed"]], [s["false_alarms"], s["correctly_calm"]]])
        share = m / m.sum(1, keepdims=True)
        ax.imshow(share, cmap=LinearSegmentedColormap.from_list("b", BLUES), vmin=0, vmax=1)
        for (r, c), v in np.ndenumerate(m):
            word = (("caught", "MISSED"), ("false alarm", "correctly calm"))[r][c]
            ax.text(c, r, f"{v}\n{word}", ha="center", va="center", fontsize=14, color="white" if share[r, c] > 0.45 else INK)
        ax.set_xticks([0, 1], ["App: emergency", "App: no emergency"]), ax.tick_params(length=0)
        ax.set_yticks([0, 1], ["Really an\nemergency", "Not an\nemergency"] if ax is axes[0] else ["", ""])
        ax.set_title(f"{name[:1].upper()}{name[1:]}\nfinds {s['recall']:.0%} of emergencies", fontsize=12, color=INK)
    total = sum(next(iter(scores.values()))[k] for k in ("caught", "missed", "false_alarms", "correctly_calm"))
    _titles(fig, "Emergency detection, before and after this update",
            f"{total} 'final' test messages, Groq switched off. Written by AI for testing, not by patients. The colour is the share of each row.")
    _save_chart(fig, "12_emergency_confusion.png")
    plt.close(fig)


def draw_comparison(rows):
    plt = _plot()
    fig, ax = plt.subplots(figsize=(11.5, 5.6), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.06, 1, 0.85))
    for i, row in enumerate(rows):
        for shift, key, colour in ((0.19, "dataset_test", BLUE), (-0.19, "chat_test", ORANGE)):
            ax.barh(i + shift, row[key], 0.34, color=colour,
                    label={"dataset_test": "Dataset test (tidy sentences)", "chat_test": "Chat test (short, messy messages)"}[key] if i == 0 else None)
            ax.text(row[key] + 0.008, i + shift, f"{row[key]:.1%}", va="center", fontsize=10.5)
    ax.set_yticks(range(len(rows)), [r["algorithm"] for r in rows], color=INK), ax.set_xlim(0, 1.08)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), ax.set_xticks([0, .25, .5, .75, 1])
    ax.tick_params(length=0), ax.set_xlabel("First answer correct")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, frameon=False)
    _titles(fig, "Another algorithm would not change the result much", "Same training messages for every algorithm. Chat test: 92 messages, so differences under about 8 points can be chance.")
    _save_chart(fig, "13_algorithm_comparison.png")
    plt.close(fig)


def draw_curve(curve, now):
    plt = _plot()
    fig, ax = plt.subplots(figsize=(11, 5.6), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.06, 1, 0.87))
    sizes = [c["texts_per_condition"] for c in curve]
    for key, colour, name in (("dataset_test", BLUE, "Dataset test"), ("chat_test", ORANGE, "Chat test")):
        values = [c[key] for c in curve]
        ax.plot(sizes, values, color=colour, linewidth=2, marker="o", markersize=8)
        for s, v in zip(sizes, values):
            ax.annotate(f"{v:.0%}", (s, v), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10)
        ax.text(41, values[-1], name, va="center", color=INK)
    ax.plot([40], [now], "D", color=GREEN, markersize=10)
    ax.text(41, now, f"Chat test after adding\nchat-style messages: {now:.0%}", va="center", color=INK)
    ax.set_xlim(3, 54), ax.set_ylim(0.4, 1.03), ax.set_xticks(sizes)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}"), ax.grid(axis="y", color="#eeeeee")
    ax.set_xlabel("Training messages per condition from the public dataset"), ax.set_ylabel("First answer correct")
    _titles(fig, "For chat messages, more of the same data does not help; the right style does", "Average of three random samples per point.")
    _save_chart(fig, "14_learning_curve.png")
    plt.close(fig)


# ---------------------------------------------------------------- files

def _csv(name, header, rows):
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(TABLES, name), "w", newline="", encoding="utf-8-sig") as handle:
        csv.writer(handle).writerows([header, *rows])


def main() -> int:
    if "--emergencies" in sys.argv:
        print(json.dumps(emergency_scores(chat_data.read("evaluation", "emergencies.json")["rows"])))
        return 0
    from app.training.train_models import _jsonl, complaint_training, read_scenarios
    test, chat_rows = _jsonl("test.jsonl"), chat_data.read("evaluation", "chat_complaints.json")["rows"]
    chat = [r["text"] for r in chat_rows], [r["label"] for r in chat_rows]
    results = {"note": "Synthetic or AI-written test messages. Not clinical accuracy.", "complaint_classifier": {}}
    drawn = {"dataset_test": ("09_complaint_confusion_dataset.png", "Complaint classifier: tidy test sentences"),
             "chat_test": ("10_complaint_confusion_chat.png", "Complaint classifier: chat-style messages")}
    for key, (texts, truth) in (("dataset_test", test), ("chat_test", chat)):
        scores, names, matrix = complaint_scores(texts, truth)
        results["complaint_classifier"][key] = scores
        _csv(f"complaint_confusion_{key}.csv", ["true condition \\ model said", *names],
             [[n, *map(int, matrix[i])] for i, n in enumerate(names) if matrix[i].sum()])
        _csv(f"complaint_scores_{key}.csv", list(scores["per_condition"][0]), [list(r.values()) for r in scores["per_condition"]])
        draw_matrix(names, matrix, f"{drawn[key][1]}, {scores['top1']:.1%} right",
                    f"{len(texts)} messages. Dark diagonal = correct. Numbers are messages; colour is the share of the row.", drawn[key][0], (13, 10.5))
    for part in ("tuning", "final"):
        rows = [r for r in chat_rows if r["split"] == part]
        half = complaint_scores([r["text"] for r in rows], [r["label"] for r in rows])[0]
        results["complaint_classifier"][f"chat_test_{part}_half"] = {k: half[k] for k in ("messages", "top1", "top3")}

    symptom = chat_data.read("evaluation", "symptom_confusion.json")
    names, matrix = symptom["conditions"], np.array(symptom["matrix"])
    recall = matrix.diagonal() / matrix.sum(1).clip(1)
    precision = matrix.diagonal() / matrix.sum(0).clip(1)
    f1 = 2 * precision * recall / np.where(precision + recall > 0, precision + recall, 1)
    wrong = sorted(((int(matrix[i, j]), names[i], names[j]) for i in range(len(names)) for j in range(len(names))
                    if i != j and matrix[i, j]), reverse=True)
    right = int(matrix.diagonal().sum())
    results["symptom_model_after_5_questions"] = {
        "patients": int(matrix.sum()), "top1": round(right / int(matrix.sum()), 3), "top1_95_interval": wilson(right, int(matrix.sum())),
        "macro_precision": round(float(precision.mean()), 3), "macro_recall": round(float(recall.mean()), 3), "macro_f1": round(float(f1.mean()), 3),
        "weakest": [{"condition": names[i], "recall": round(float(recall[i]), 3)} for i in np.argsort(recall)[:8]],
        "most_confused": [{"true": t, "model_said": s, "patients": n} for n, t, s in wrong[:10]]}
    _csv("symptom_confusion.csv", ["true condition \\ model said", *names], [[n, *row] for n, row in zip(names, symptom["matrix"])])
    _csv("symptom_scores.csv", ["condition", "precision", "recall", "f1", "patients"],
         [[n, round(float(p), 3), round(float(r), 3), round(float(f), 3), int(k)] for n, p, r, f, k in zip(names, precision, recall, f1, matrix.sum(1))])
    draw_matrix(names, matrix, f"Symptom model after 5 questions, {right / matrix.sum():.1%} right",
                "3,000 synthetic DDXPlus patients, 49 conditions. The colour is the share of each row; the counts are in symptom_confusion.csv.",
                "11_symptom_confusion.png", (13, 12.5), numbers=False)

    results["emergency_detection"] = emergency_scores_in_app_environment()
    draw_emergencies(results["emergency_detection"]["final"])
    _csv("emergency_scores.csv", ["messages", "version", "caught", "missed", "false alarms", "correctly calm", "recall", "precision"],
         [[part, name, s["caught"], s["missed"], s["false_alarms"], s["correctly_calm"], s["recall"], s["precision"]]
          for part, versions in results["emergency_detection"].items() for name, s in versions.items()])

    pairs, scenario, extra = complaint_training(read_scenarios())
    rows, curve = compare_algorithms((pairs + scenario, extra), test, chat)
    results["algorithm_comparison"], results["learning_curve_without_chat_messages"] = rows, curve
    draw_comparison(rows)
    draw_curve(curve, results["complaint_classifier"]["chat_test"]["top1"])
    if os.path.exists(os.path.join(chat_data.EVALUATION, "results.json")):
        results["groq_models"] = chat_data.read("evaluation", "results.json").get("groq_models", {})    # from evaluate_groq
    with open(os.path.join(chat_data.EVALUATION, "results.json"), "w", encoding="utf-8", newline="\n") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in results.items()}, indent=1)[:200], "...\nwrote data/evaluation/results.json and charts 09-14")
    return 0


if __name__ == "__main__":
    sys.exit(main())
