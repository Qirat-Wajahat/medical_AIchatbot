# Setup and Usage

## Requirements

- Python 3.10 or later.
- pip.
- Internet access for optional NLTK downloads and, if enabled, Groq API calls.

The repository declares Flask, NLTK, Gunicorn, and python-dotenv in `requirements.txt`. Gunicorn is intended for Linux/macOS deployments. Use Flask's development server on Windows.

## Install

From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The application attempts best-effort NLTK resource downloads during initialization. If downloads are unavailable, set `DISABLE_NLTK_DOWNLOADS=1`; the preprocessor falls back to a small tokenizer, though active symptom analysis does not call that preprocessor.

## Run and test

```powershell
$env:GROQ_LLM_ENABLED = '0'
python test_chatbot.py
python app_flask.py
```

Open `http://127.0.0.1:5000`. The test command runs the built-in `unittest` suite.

## Optional Groq configuration

Copy `.env.example` to `.env`, add your API key, and set the intended model and timeout. Do not commit `.env` or expose its key in templates or JavaScript.

Groq is enabled when an API key is configured and `GROQ_LLM_ENABLED` is not set to `0`. The normal symptom path can send recent user messages and structured symptom context to an external provider; there is no separate health-topic gate. Disable Groq if this data sharing is not intended.

## Chat usage

Describe the symptoms and when they began. Continue with follow-up details in later turns. The app retains recent conversation context in a signed client-side Flask session cookie.

Catalogue cards are informational matches, not diagnoses or prescriptions. If asked about a specific identifiable catalogue item, the app can display the exact stored `usage` text. It does not personalize or calculate a dose. Consult a qualified healthcare professional for advice; contact local emergency services in an emergency.

## Data and interface customization

- Update product metadata in `data/medicines.json`, reviewing its accuracy and safety before use.
- Current follow-up questions are selected by deterministic rules. `data/scenarios.txt` is parsed by a legacy helper but not used by the active chat route.
- UI markup and JavaScript are in `templates/base.html` and `templates/index.html`.
- `wsgi.py` exposes the app as `application` for WSGI hosts. The repository does not include production worker settings.

## Troubleshooting

### Flask import error

Ensure the same Python environment is used to install and run dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app_flask.py
```

### NLTK resource download unavailable

Set `DISABLE_NLTK_DOWNLOADS=1` before startup to prevent download attempts. The active symptom analyzer does not rely on the NLTK preprocessor.

### Port 5000 already in use

Stop the process using the port or change the development port in the `app.run` call at the end of `app_flask.py`.

### Gunicorn on Windows

Gunicorn is not the Windows development server. Run `python app_flask.py` locally; perform Gunicorn deployment tests on a supported Linux/macOS environment.

