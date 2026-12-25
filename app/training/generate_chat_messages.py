"""Ask the Groq models for chat-style practice messages, used only for training.

    python -m app.training.generate_chat_messages             everything
    python -m app.training.generate_chat_messages --english   more English messages for every condition

The open dataset has full, tidy sentences; people type "tight chest n wheezing at nite". This writes invented
messages in that style to data/training/chat_messages.json. They are synthetic: no patient wrote them. The test
messages in data/evaluation/ come from separate requests and are never copied here (near-copies are removed)."""
import json
import os
import sys
import time

from dotenv import load_dotenv

from app import ROOT_DIR
from app.ai import groq_responder

OUT = os.path.join(ROOT_DIR, "data", "training", "chat_messages.json")
STYLE = ("You write practice messages for a medical chatbot used in Pakistan. Return a json object. Write how people "
         "really type on a phone: short, informal, some typos and missing apostrophes, about 1 in 7 in Roman Urdu, some "
         "vague or indirect, some with background first, about self or a relative. Every message must be different.")
ENGLISH = ("You write practice messages for a medical chatbot. Return a json object. English only, typed on a phone: 5 to 18 words, "
           "informal, no greeting. Use the everyday words and short forms patients use for their symptoms, and name different "
           "symptoms of the condition in different messages. Every message must be different.")
EMERGENCY = ("heart, stroke, fainting, seizures, breathing, choking, severe allergic reactions",
             "accidents, falls, stab and gunshot wounds, burns, electric shock, heavy bleeding, broken bones, head injury",
             "poisoning, overdose, wrong medicine, chemicals, gas, snake and dog bites, heat stroke, drowning, severe dehydration",
             "very sick babies and children, pregnancy and birth emergencies, meningitis, sepsis, severe sudden belly pain, suicide and self-harm")
ORDINARY = ("colds, cough, mild fever, sore throat, allergies, tiredness, poor sleep, stress",
            "minor cuts and small burns, old injuries, muscle aches, mild back, knee, tooth, ear and period pain, rashes, acne",
            "questions ABOUT serious diseases or first aid with nobody ill, past emergencies that are over, relatives' old illnesses, "
            "and messages saying a serious symptom is absent ('no chest pain, just...')",
            "stomach upset, acidity, constipation, diet, vitamins, medicine questions, normal pregnancy questions, thanks and small talk")


def main() -> int:
    load_dotenv(os.path.join(ROOT_DIR, ".env"))
    with open(os.path.join(ROOT_DIR, "data", "models", "complaint_model.json"), encoding="utf-8") as handle:
        conditions = json.load(handle)["classes"]
    english = "--english" in sys.argv         # only the English pass, added to the messages already saved
    jobs = [] if english else [("emergency", theme, f"Write 45 messages, each a life-threatening emergency happening now. Themes: {theme}. "
             'Format: {"messages": ["..."]}') for theme in EMERGENCY]
    jobs += [] if english else [("not_emergency", theme, f"Write 45 messages that are clearly NOT emergencies. Themes: {theme}. "
              'Format: {"messages": ["..."]}') for theme in ORDINARY]
    for start in range(0, len(conditions), 4):
        group = conditions[start:start + 4]
        jobs.append(("conditions", ", ".join(group), "For each condition write 16 messages describing its symptoms as a patient "
                     "would, without naming the condition: " + ", ".join(group) + '. Format: {"<condition>": ["..."]}'))
    done = {"note": "Synthetic messages written by Groq language models for training. No patient wrote them and no "
                    "clinician checked them.", "models": [], "emergency": [], "conditions": []}
    if english:
        with open(OUT, encoding="utf-8") as handle:
            done = json.load(handle)
    for kind, theme, task in jobs:
        for _attempt in range(4):
            reply = groq_responder.generate_structured_response(ENGLISH if english else STYLE, {"task": task}, max_tokens=3600)
            if reply:
                break
            time.sleep(12)
        model = groq_responder.current_model()
        if reply and model not in done["models"]:
            done["models"].append(model)
        if kind == "conditions":
            named = {c.lower().replace("_", " "): c for c in conditions}
            rows = [{"text": t, "label": named[c.lower().replace("_", " ")]} for c, texts in (reply or {}).items()
                    if c.lower().replace("_", " ") in named and isinstance(texts, list) for t in texts if isinstance(t, str)]
            done["conditions"] += rows
        else:
            rows = [{"text": t, "label": kind, "theme": theme} for t in (reply or {}).get("messages") or [] if isinstance(t, str)]
            done["emergency"] += rows
        print(kind, len(rows), model, groq_responder.last_outcome(), flush=True)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(done, handle, ensure_ascii=False, indent=0)
        time.sleep(4 if english else 12)
    return 0


if __name__ == "__main__":
    sys.exit(main())
