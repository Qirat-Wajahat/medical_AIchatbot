# Anna Balla: AI medical chatbot

A Flask chatbot that talks like a general physician. It listens, asks what matters next, explains what it is considering, and gives a care plan with medicine information. It also looks at photos of visible problems and understands English and Roman Urdu.

> **Not a doctor.** This is a university project. No clinician has reviewed its content and it has not been tested on real patients. It does not diagnose or prescribe. In an emergency call your local emergency number (1122 in Pakistan).

Live site: https://anna-balla-medical-chatbot.vercel.app

## What it does

- **AI-led consultation.** A language model (Groq) leads the conversation with no fixed script.
- **Safety rules it cannot skip.** Emergencies are answered at once without the AI. Warning signs, allergies and current medicines are checked before medicines are named.
- **Three trained models.** They suggest possibilities, choose the next question and notice emergencies in unusual wording.
- **Learns from `data/scenarios.txt`.** Its question style and manner come from those dialogues.
- **Photo assessment.** Describes a skin, eye or similar photo. Photos are not saved.
- **Medicine cards.** Safety-checked options, with product photos where the catalogue has them. Ask "show me the tube" to see one.
- **Shows who answered.** Each reply names the Groq model that wrote it, or says that a local template did and why.
- **Works without AI.** With no Groq key, the rules and trained models take over.
- **Privacy.** Encrypted chat cookie; names, phone numbers and ID numbers are removed before messages go to Groq.
- **Friendly on any screen.** A slim message box with a small robot that watches you type. Animations switch off for people who ask their device for less motion.
- **Clinician portal.** Registered clinicians can approve treatment protocols.

## Models and how well they do

| Model | Job | Result on messages it had not seen |
|---|---|---|
| GPT-OSS 120B, then Qwen 3.8 27B, then GPT-OSS 20B (Groq) | Leads the conversation | See [Models and data](docs/MODELS_AND_DATA.md#the-groq-models-on-the-same-tests) |
| Qwen 3.8 27B vision (Groq) | Describes photos | Not measured on medical images |
| Complaint classifier (trained here) | Suggests 1 of 23 conditions | 94.8% on tidy sentences, 88.0% on chat-style messages |
| Symptom model (trained here) | Ranks 49 conditions, picks questions | 80.8% first choice after 5 questions |
| Emergency rules + detector (trained here) | Spots emergencies | 52 of 60 caught, 1 false alarm in 59 |

These are results on synthetic test messages, **not accuracy in real patients**. Confusion matrices and the retraining advice are in [Models and data](docs/MODELS_AND_DATA.md).

## Quick start

Python 3.10 or later:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m app
```

Open `http://127.0.0.1:5000`. Add a Groq key to `.env` to turn on the AI physician.

Run the tests:

```powershell
python -m app.tools.run_tests
```

## Project layout

```text
app/                    all Python code
├── main.py             routes and conversation flow
├── wsgi.py             entry point for hosting
├── conversation/       understanding messages, symptom tracking
├── clinical/           warning signs, assessment, medicine safety
├── ai/                 Groq, trained models, photos
├── prescriptions/      clinician portal
├── server/             privacy, rate limits, server settings
├── training/           dataset download and model training
├── tools/              test runner and admin commands
├── benchmarks/         load tests
└── tests/
data/                   medicine catalogue, clinical rules, trained models
docs/                   documentation
templates/, static/     web page
presentation_package/   charts and evidence
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md): how a message is handled, and performance
- [Models and data](docs/MODELS_AND_DATA.md): AI, datasets, results, privacy and limits
- [Setup and usage](docs/SETUP_AND_USAGE.md): install, settings, training, deployment
- [Presentation guide](docs/PRESENTATION.md): slides, charts and a worked case
