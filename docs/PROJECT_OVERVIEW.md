# Project Overview

## Purpose

Anna Balla is a browser-based medical information chatbot built with Flask. It combines deterministic symptom extraction, application-controlled safety checks, a local medicine-product catalogue, and optional Groq-generated conversational wording.

The project is educational. It is not a diagnostic system, does not establish a disease from symptoms, and must not replace advice from a qualified healthcare professional.

## Main capabilities

- Chat-style web interface using Flask, Jinja templates, HTML, CSS, and JavaScript.
- Multi-turn symptom context carried in Flask's signed client-side session cookie.
- Recognition of selected symptoms, negation, uncertainty, duration, and symptom order using deterministic rules.
- Emergency and possible-overdose phrase checks with application-written responses.
- Catalogue lookup against `data/medicines.json`, including image-backed product cards and recorded usage text.
- Optional Groq service for natural-language response phrasing.

## Important limitations

- The active application does not load or run a trained disease-prediction model.
- Catalogue matches are not diagnoses or personalized treatment recommendations.
- Groq is optional and synchronous. When enabled, eligible user text and structured symptom context may be sent to the external provider.
- There is no application-level thread pool, multiprocessing pipeline, asynchronous Python request handling, or distributed task system.
- Automated tests check software behavior, not clinical validity.

## Documentation map

- [System architecture](./SYSTEM_ARCHITECTURE.md)
- [Models and AI](./MODELS_AND_AI.md)
- [Datasets](./DATASETS.md)
- [Project workflow and PDC status](./PROJECT_WORKFLOW.md)
- [Setup and usage](./SETUP_AND_USAGE.md)

