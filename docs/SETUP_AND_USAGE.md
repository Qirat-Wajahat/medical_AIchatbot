# Setup and usage

You need Python 3.10 or later. Run every command from the project folder.

## Install and start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m app
```

Open `http://127.0.0.1:5000`. Add your Groq key to `.env` for the AI physician and photos; without it the app still works on its rules and trained models. Never commit `.env`.

## Settings (`.env`)

| Name | Default | Meaning |
|---|---|---|
| `FLASK_SECRET_KEY` | A key saved in `instance/` | Encrypts the chat cookie. **Required on Vercel or with several servers**, or chats reset |
| `GROQ_API_KEY` | none | Turns on the AI physician |
| `GROQ_LLM_ENABLED` | `1` | `0` keeps everything on the server |
| `GROQ_MODEL`, `GROQ_FALLBACK_MODELS` | `openai/gpt-oss-120b`, then `qwen/qwen3.8-27b` and `openai/gpt-oss-20b` | Text models, in order |
| `GROQ_VISION_MODEL` | `qwen/qwen3.8-27b` | Photo model |
| `GROQ_REASONING_EFFORT` | `low` | `low`, `medium` or `high` for the `gpt-oss` models |
| `ANNA_AI_PHYSICIAN` | `1` | `0`: the rules choose the questions |
| `ANNA_LEARNED_QUESTIONS` | `1` | `0`: no questions learned from `scenarios.txt` |
| `ANNA_RATE_LIMIT` | `1` | `0`: no limits, for load tests only |
| `ANNA_BEHIND_PROXY` | `0` | `1` behind an HTTPS proxy: secure cookies and real visitor addresses |
| `HOST`, `PORT`, `ANNA_THREADS` | `127.0.0.1`, `5000`, `8` | Local server |

## Test

```powershell
python -m app.tools.run_tests
```

This runs every test in parallel without calling Groq. To check the Groq key and connection (uses a few requests):

```powershell
python -m app.tools.groq_diagnostic
```

## Train the models again

The trained models are already in `data/models/`. To rebuild them:

```powershell
python -m pip install -r app/training/requirements.txt
python -m app.training.download_datasets
python -m app.training.train_models
```

This trains all three models and then scores them (about a minute in total). Other commands:

| Command | What it does |
|---|---|
| `python -m app.training.evaluate_models` | Only the scores, confusion matrices and charts 09 to 14 |
| `python -m app.training.evaluate_groq` | Scores the Groq models on the same messages (6 requests per model) |
| `python -m app.training.generate_chat_messages` | Asks Groq for new practice messages (about 14 requests); add `--english` for the English set |

[Models and data](MODELS_AND_DATA.md#retrain-or-keep-them) explains when retraining is worth it.

The download is about 176 MB and goes to `data/external/`, which git ignores.

## Clinician portal

Open `/clinician/login`. There are no default accounts. Create one on the server; the password is asked for at a hidden prompt:

```powershell
python -m app.tools.manage_clinicians create --username your-username --name "Clinician Name" --council PMDC --registration YOUR-REGISTRATION
```

After checking the registration with the council yourself, record it:

```powershell
python -m app.tools.manage_clinicians verify --username your-username --by "Administrator Name"
```

After login a clinician can:

- see the queue of prescription drafts, and open one with the patient's answers and its history;
- authorize a draft (password again, and a statement of responsibility), reject it with a reason, or amend it by removing a medicine;
- approve or revoke a treatment protocol. Approving, authorizing and amending need the checked registration.

The queue stays empty for now: the dose fields in `data/clinical/treatment_protocols.json` are blank on purpose, and no draft is made until a clinician fills them in and approves that protocol. On Vercel the login page opens, but accounts are not kept there; use a computer or server with a disk.

## Deploy

**Vercel** finds the Flask app in `app/` by itself. Set `FLASK_SECRET_KEY` and `GROQ_API_KEY` in the project's environment variables first. Vercel does not keep local files, so the prescription database needs a server with a disk. `npx vercel deploy` makes a preview and `npx vercel deploy --prod` updates the live site (last done on 2026-12-25). The preview has no Groq key unless you add one for the Preview environment.

**Linux server** (this command was not run after the reorganisation):

```bash
gunicorn -c app/server/gunicorn_conf.py app.wsgi:application
```

## Problems

| Problem | Fix |
|---|---|
| Port 5000 is in use | `$env:PORT = '5050'`, then start again |
| "Local template · Groq limit reached" | All Groq models are out of quota. The notice above the message box says when to try again |
| "The AI model could not answer just now" | Groq was busy, or its answer failed the safety checks. Send the message again |
| Chats reset between messages on a server | Set the same `FLASK_SECRET_KEY` for every process |
| `ModuleNotFoundError: app` | Run the command from the project folder |
