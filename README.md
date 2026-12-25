# Anna Balla: AI medical chatbot

A chatbot that talks like a general physician. It listens, asks what matters next, explains what it is considering, and gives a care plan with medicine cards and photos. It understands everyday English and Roman Urdu, including typing mistakes.

> **Not a doctor.** This is a university project. No clinician has reviewed its content and it has not been tested on real patients. It does not diagnose or prescribe. In an emergency call your local emergency number (1122 in Pakistan).

**Live site:** https://anna-balla-medical-chatbot.vercel.app

## Run it on your PC (Windows)

You need [Python](https://www.python.org/downloads/) 3.11 or newer. Tick **Add Python to PATH** when you install it. The first installation also needs internet.

### First time only

**1. Open PowerShell in the project folder.** In File Explorer open the `medical_AIchatbot` folder (the one that contains `requirements.txt`), click the address bar, type `powershell` and press Enter.

If you do not have the folder yet, download it first:

```powershell
git clone https://github.com/Qirat-Wajahat/medical_AIchatbot.git
```

```powershell
cd medical_AIchatbot
```

**2. Create a private Python environment.**

```powershell
python -m venv .venv
```

**3. Install the packages** (under a minute on a normal connection).

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**4. Create the settings file.** This keeps an existing `.env`, so your key is never overwritten.

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

**5. Add your Groq key (optional, but it turns on the AI).** Create a free key at [console.groq.com/keys](https://console.groq.com/keys), open `.env` in Notepad and put it after `GROQ_API_KEY=`. Never share or upload this file. Without a key the chatbot still works on its own rules and trained models.

### Every time

**Start:**

```powershell
.venv\Scripts\python.exe -m app
```

When you see `Anna Balla is running at http://127.0.0.1:5000`, open **http://127.0.0.1:5000** in your browser. Keep the PowerShell window open while you use it.

**Stop:** press `Ctrl + C` in that window.

### If something goes wrong

| What you see | What to do |
|---|---|
| `python` is not recognized | Install Python again with **Add Python to PATH** ticked, then open a new PowerShell window |
| `No module named app` | You are in the wrong folder. Open PowerShell in the folder that contains `requirements.txt` |
| `No module named flask` | Do step 3 again |
| The port is already in use | Run `$env:PORT = '5050'`, start again and open http://127.0.0.1:5050 |
| "Local template · Groq is off" beside a reply | There is no key in `.env`. Add it, then stop and start the app |
| "Groq limit reached" | The free quota is used up. The app keeps working with local replies until Groq is available again |

Mac, Linux, all settings, the clinician portal and deployment are in [Setup and usage](docs/SETUP_AND_USAGE.md).

## What it does

- **AI-led consultation.** A language model (Groq) leads the conversation without a fixed script.
- **Safety checks it cannot skip.** Emergencies are answered at once without the AI. Warning signs, allergies and current medicines are checked before medicines are named.
- **Direct answers to small problems.** Weakness, dry lips, acne and 13 other minor needs get advice and products at once, with no questions.
- **Medicine cards.** Each has a photo where one is available, what it is for and who should ask first. Medicines that do not fit the problem are left out.
- **Usual pack dose.** 12 common medicines show the adult dose from the NHS or an official label. It is never a personal dose.
- **Photo assessment.** It describes a photo of a skin, eye or similar problem. Photos are not saved.
- **Shows who answered.** Each reply names the Groq model that wrote it, or says that a local template did and why.
- **Works without AI.** The rules and trained models take over when Groq is off or its limit is reached.
- **Privacy.** The chat is in an encrypted cookie. Names, emails, phone numbers and ID numbers are removed before a message goes to Groq.
- **Clinician portal.** A registered clinician can review prescription drafts and approve treatment protocols.

## Models and results

| Model | Job | Result on test messages |
|---|---|---|
| GPT-OSS 120B, then Qwen 3.8 27B, then GPT-OSS 20B (Groq) | Leads the conversation | Qwen 97.8%, GPT-OSS 20B 81.5%, 120B not measured (92 chat messages) |
| Qwen 3.8 27B vision (Groq) | Describes photos | Not measured on medical images |
| Complaint classifier (trained here) | Suggests 1 of 23 conditions | 88.0% on chat messages, 94.8% on tidy sentences |
| Symptom model (trained here) | Ranks 49 conditions, picks questions | 80.8% first choice after 5 questions |
| Emergency rules + detector (trained here) | Spots emergencies | 52 of 60 caught, 1 false alarm in 59 |

These are results on synthetic messages, **not accuracy in real patients**. [Models and data](docs/MODELS_AND_DATA.md) explains them and shows the confusion matrices.

## Tests

```powershell
.venv\Scripts\python.exe -m app.tools.run_tests
```

All 474 tests passed on 26 December 2026. They take about a minute or less and do not use the Groq quota.

## Project layout

```text
app/                    all Python code
├── main.py             pages and conversation flow
├── wsgi.py             entry point for hosting
├── conversation/       understanding messages, symptom tracking
├── clinical/           warning signs, assessment, medicine checks
├── ai/                 Groq, trained models, photos
├── prescriptions/      clinician portal
├── server/             privacy, rate limits, server settings
├── training/           dataset download and model training
├── tools/              test runner and admin commands
├── benchmarks/         load tests
└── tests/              automated tests
data/                   medicine catalogue, clinical rules, trained models
docs/                   documentation
templates/, static/     web page
presentation_package/   charts, data and evidence for slides
```

## Documentation

| Read this | When you want to |
|---|---|
| [Presentation guide](docs/PRESENTATION.md) | Prepare slides, the live demo and answers to questions, or write the project report |
| [Architecture](docs/ARCHITECTURE.md) | Explain how it works, its database and its speed |
| [Models and data](docs/MODELS_AND_DATA.md) | Explain the AI, datasets, accuracy, confusion matrices and limits |
| [Setup and usage](docs/SETUP_AND_USAGE.md) | Change settings, train models, use the clinician portal or deploy |
