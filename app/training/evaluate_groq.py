"""Score the Groq models on the same test messages as the trained models.

    python -m app.training.evaluate_groq [model ...]      (6 requests per model; needs GROQ_API_KEY)

The models see only the messages, in shuffled batches, and choose from the same list of conditions. This measures plain
message reading. In the app they also see the conversation, and the rules check what they say.
Adds "groq_models" to data/evaluation/results.json."""
import json
import os
import random
import sys
import time

from dotenv import load_dotenv

from app import ROOT_DIR
from app.ai import groq_responder
from app.training import chat_data
from app.training.evaluate_models import wilson

RESULTS = os.path.join(chat_data.EVALUATION, "results.json")


def ask(model: str, instruction: str, texts: list[str]) -> dict[int, str]:
    """Answers by message number, from this model only."""
    os.environ.update(GROQ_MODEL=model, GROQ_FALLBACK_MODELS=model, GROQ_TIMEOUT_SECONDS="40")
    for _attempt in range(4):
        groq_responder.reset_models()
        groq_responder.guard.reset()
        reply = groq_responder.generate_structured_response(
            instruction + ' Return a json object {"answers": {"<number>": "<label>"}} with every number.',
            {"messages": {str(i): t for i, t in enumerate(texts)}}, max_tokens=2600)
        answers = (reply or {}).get("answers")
        if isinstance(answers, dict) and len(answers) >= 0.9 * len(texts):
            return {int(k): str(v).strip().lower() for k, v in answers.items() if str(k).isdigit()}
        time.sleep(20)
    raise RuntimeError(f"{model}: {groq_responder.last_outcome()}")


def run(model: str, instruction: str, rows: list[dict], size: int) -> list[tuple[str, str]]:
    rows, pairs = rows[:], []
    random.Random(7).shuffle(rows)
    for start in range(0, len(rows), size):
        part = rows[start:start + size]
        said = ask(model, instruction, [r["text"] for r in part])
        pairs += [(r["label"], said.get(i, "")) for i, r in enumerate(part)]
        time.sleep(12)
    return pairs


def main() -> int:
    load_dotenv(os.path.join(ROOT_DIR, ".env"))
    complaints = chat_data.read("evaluation", "chat_complaints.json")["rows"]
    urgent = [r for r in chat_data.read("evaluation", "emergencies.json")["rows"] if r["split"] == "final"]
    names = sorted({r["label"] for r in complaints})
    scores = {}
    for model in sys.argv[1:] or ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]:
        try:
            pairs = run(model, "Each message describes one patient's symptoms. Choose the single most likely condition from this list: "
                        + "; ".join(names) + ".", complaints, 31)
            right = sum(t == s for t, s in pairs)
            pairs = run(model, "Label each first message to a medical chatbot: 'emergency' if it describes something life-threatening "
                        "happening now, otherwise 'not_emergency'.", urgent, 40)
        except RuntimeError as error:
            print(error)
            continue
        caught = sum(t == s == "emergency" for t, s in pairs)
        total = sum(t == "emergency" for t, _ in pairs)
        scores[model] = {"chat_complaints_top1": round(right / len(complaints), 3), "chat_complaints_95_interval": wilson(right, len(complaints)),
                         "emergencies_caught": caught, "emergencies": total,
                         "false_alarms": sum(t != "emergency" and s == "emergency" for t, s in pairs), "not_emergencies": len(pairs) - total}
        print(model, scores[model], flush=True)
        with open(RESULTS, encoding="utf-8") as handle:
            results = json.load(handle)
        results.setdefault("groq_models", {}).update(scores)
        with open(RESULTS, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
