# Anna Balla Medical AI Chatbot

A Flask-based educational chatbot that combines deterministic symptom analysis, safety checks, a local medicine-product catalogue, and Groq-assisted structured reasoning with deterministic fallback.

The application does not diagnose diseases. Catalogue matches are not prescriptions or individualized treatment recommendations. Consult a qualified healthcare professional for medical concerns and local emergency services in an emergency.

https://anna-balla-medical-chatbot.vercel.app

## Features

- Browser chat interface with multi-turn context.
- Rule-based extraction of selected confirmed, negated, and uncertain symptoms.
- Deterministic emergency and possible-overdose checks.
- Symptom-to-product catalogue matching using `data/medicines.json`.
- Verbatim display of a selected product's stored usage text.
- Groq-assisted message understanding, adaptive questioning and condition assessment; it can be disabled with `GROQ_LLM_ENABLED=0`.

When Groq is enabled, recent eligible user messages and symptom context may be sent to the external provider. The active symptom path has no separate health-topic keyword gate. Review [Models and AI](./docs/MODELS_AND_AI.md) before enabling the integration.

## Quick start

Requires Python 3.10 or later.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:GROQ_LLM_ENABLED = '0'
python test_chatbot.py
python app_flask.py
```

Open `http://127.0.0.1:5000`. For optional Groq configuration, copy `.env.example` to `.env` and add a key; never commit `.env`.

## Project structure

```text
medical_AIchatbot/
├── app_flask.py
├── wsgi.py
├── data/
├── models/
├── services/
├── static/
├── templates/
├── utils/
├── test_chatbot.py
├── requirements.txt
├── README.md
└── docs/
    ├── PROJECT_OVERVIEW.md
    ├── SYSTEM_ARCHITECTURE.md
    ├── MODELS_AND_AI.md
    ├── DATASETS.md
    ├── PROJECT_WORKFLOW.md
    └── SETUP_AND_USAGE.md
```

## Documentation

- [Project overview](./docs/PROJECT_OVERVIEW.md)
- [System architecture](./docs/SYSTEM_ARCHITECTURE.md)
- [Models and AI](./docs/MODELS_AND_AI.md)
- [Datasets](./docs/DATASETS.md)
- [Project workflow and PDC status](./docs/PROJECT_WORKFLOW.md)
- [Setup and usage](./docs/SETUP_AND_USAGE.md)
