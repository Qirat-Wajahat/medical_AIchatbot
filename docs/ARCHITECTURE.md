# Architecture

Anna Balla is a Flask app. The browser posts each message to `/chat`; the server runs the safety rules, lets the AI physician lead the reply, and returns the conversation as JSON.

## Folders

All Python is in `app/`:

| Folder | Contents |
|---|---|
| `app/main.py` | Routes, session handling and the order of each turn |
| `app/wsgi.py` | Entry point for Gunicorn and Vercel |
| `app/conversation/` | Intent, symptom extraction and tracking, patient profile, general health topics |
| `app/clinical/` | Warning signs, consultation flow, assessment card, medicine safety and catalogue search |
| `app/ai/` | Groq calls and checks, three trained models, learned questions, photos |
| `app/prescriptions/` | Clinician login, protocol approval, prescription drafts and PDFs |
| `app/server/` | Privacy (cookie encryption, redaction), rate limits, Gunicorn settings |
| `app/training/` | Dataset download, practice messages, model training and evaluation |
| `app/tools/` | Test runner, Groq check, clinician accounts, chart generator |
| `app/benchmarks/` | Load tests |
| `app/tests/` | Automated tests |

Outside it: `data/` (catalogue, clinical rules, trained models), `templates/` and `static/` (web page), `instance/` (private local files, never committed), `benchmarks/results/` (measurements), `presentation_package/` (charts and evidence).

## What happens to a message

```mermaid
flowchart TD
    A[Patient message] --> B[Rules read symptoms and warning signs]
    B --> C{Emergency or overdose?}
    C -->|Yes| D[Urgent advice at once, no AI call]
    C -->|No| N{Trained detector: resembles an emergency?}
    N -->|Yes| O[Emergency number, and: is it happening now?]
    N -->|No| E[AI adds what the rules missed]
    O --> M
    E --> F{Covered by the clinical rules?}
    F -->|Yes| G[AI physician replies and picks the next question]
    F -->|No| H[AI physician leads on its own]
    G --> I{Safety question still open?}
    I -->|Yes| J[That question is asked]
    I -->|No more questions| K[Assessment card]
    H --> L[Safety filter and medicine checks]
    J --> M[Reply]
    K --> L
    L --> M
    D --> M
```

1. **Rules first.** Emergencies are answered locally, usually in about a tenth of a second. `app/conversation/emergency_phrases.py` holds the wording in English and Roman Urdu. What it does not recognise goes to a small trained detector (`app/ai/emergency_model.py`), which can only add caution: it gives the emergency number and asks if it is happening now. "No" continues with the first message.
2. **The AI leads.** There is no fixed script. It reacts to what was said, explains its thinking and asks what matters next.
3. **Some checks cannot be skipped:** warning signs for the complaint, when it started, and allergies and current medicines before any medicine is named.
4. **The assessment card** shows possible explanations, checked medicines, self-care, the next step and when to get urgent care. If nothing in the rules fits, the next step is to see a doctor, never "self-care is enough".
5. **The medicine follows the illness.** A guide of 41 everyday illnesses (`condition_medicines.py`) names the medicine for the illness itself first, for example an antifungal cream for ringworm. The AI names medicines only for an illness the guide does not know.
6. **Medicines pass three gates.** Each one must fit the reported problem (`medicine_fit.py`), then pass the allergy, age, pregnancy and interaction checks, and only then get a card. The usual adult pack dose is added when it is safe to show (`pack_dose.py`).
7. **Small problems skip the questions.** 16 minor needs, such as weakness or dry lips, are answered directly (`everyday_care.py`).
8. **Without Groq** the same flow runs on the rules, the trained models and questions learned from `scenarios.txt`.

## Main addresses

| Address | Purpose |
|---|---|
| `GET /` | The chat page. `/?reset=1` starts a new chat |
| `POST /chat` | One message in, the conversation out, as JSON |
| `POST /image-analysis` | Photo assessment, 5 MB at most |
| `GET /product-image/<name>` | Medicine photos |
| `POST /prescriptions/draft` | Prepares a draft for a clinician, only when a protocol is approved |
| `GET /prescriptions/<id>` | The draft or prescription, for its patient or a clinician, with PDF versions |
| `GET /prescriptions/verify/<code>` | Checks the code printed on a prescription |
| `/clinician/` | Clinician portal: login, review queue, protocols |
| `GET /healthz` | Shows that the server is running |

## Database

Only the prescription workflow uses a database: SQLite, in `instance/anna_balla.db`. The chat itself is not stored in it.

| Table | Contents |
|---|---|
| `clinicians` | Accounts, salted password hashes, and who checked the registration |
| `protocol_approvals` | Which exact protocol version a clinician approved or revoked |
| `consultations` | The facts a draft was based on |
| `prescriptions` | Drafts and prescriptions with version, status and who decided |
| `audit_log` | Every action. Each entry contains the hash of the one before it, so a change is noticeable |

A draft goes from *pending review* to *authorized* or *rejected*. An amendment makes a new version, which needs authorizing again.

## The page

One template (`templates/base.html`), one style sheet (`static/css/app.css`) and one small script for the animations (`static/js/playful.js`). There is no framework.

- The message box is 46 px high, floats clear of the bottom edge, and grows with long text. It was checked from 320 px phones to 1920 px screens and on phones held sideways.
- The robot follows the pointer and the typing, a heartbeat line runs while you type, and a few sparks fly on send. For an emergency reply everything goes calm.
- If the device asks for reduced motion, the animations are off. The chat works without the script.

## Session, privacy and protection

- The conversation lives in an encrypted cookie (30 messages at most). All server processes need the same `FLASK_SECRET_KEY`.
- Limits per visitor: 60 messages and 8 photos a minute. The count is kept per process, so several processes allow proportionally more.
- Responses are marked not to be cached, and the usual security headers are set.
- Two messages sent at the same moment from one browser can overwrite each other's cookie. The page prevents this by sending them one at a time.

## Parallel and distributed computing

| Idea | Status |
|---|---|
| Several requests at once | Done: Waitress threads on Windows, Gunicorn workers and threads on Linux |
| Limited parallel Groq calls, with a pause after repeated failures | Done (`groq_responder.guard`) |
| Medicine search index in memory | Done, one copy per process |
| Parallel test runs and dataset downloads | Done |
| Threads inside one chat turn | Not used: each step needs the one before it |
| Task queue, shared cache or several machines | Not used: no measured need |

### Speed-up with more processes (Linux)

Gunicorn on a GitHub runner (AMD EPYC, 2 physical cores shared as 4), Groq off, 50 users at once, 15 seconds per setting, 9 December 2026. The load generator ran on the same machine.

| Processes | Requests/s | p95 | Speed-up | Efficiency per process |
|---:|---:|---:|---:|---:|
| 1 | 253 | 217 ms | 1.00 | 100% |
| 2 | 481 | 113 ms | 1.90 | 95% |
| 3 | 572 | 95 ms | 2.26 | 75% |
| 4 | 640 | 85 ms | 2.53 | 63% |

Two processes almost doubled the throughput. After that the two physical cores are the limit. No request failed.

### Threads (Windows)

Windows 11, 8 logical processors, Groq off, made-up conversations, one 10-second run per setting on 2026-12-10, before the code was reorganised and the AI physician added. The newer version has not been measured.

| Users at once | One thread: requests/s | One thread: p95 | 8 threads: requests/s | 8 threads: p95 |
|---:|---:|---:|---:|---:|
| 1 | 42.2 | 34 ms | 46.1 | 34 ms |
| 10 | 155.4 | 74 ms | 157.0 | 84 ms |
| 20 | 121.8 | 253 ms | 152.5 | 154 ms |
| 50 | 118.3 | 519 ms | 153.2 | 403 ms |

Eight threads helped from 20 users upwards. p95 is the time within which 95% of requests finished. Raw data, including the Linux runs, is in `benchmarks/results/`.
With Groq on, a reply took about 1 to 5 seconds in live checks on 2026-12-25, mostly waiting for Groq.

## Before real use

The code covers encrypted sessions, rate limits, a production server and tests. Running it as a public health service would still need clinician sign-off, a clinical evaluation, legal and data-protection review, monitoring, backups for the prescription database, a shared rate limiter and a paid Groq plan.
