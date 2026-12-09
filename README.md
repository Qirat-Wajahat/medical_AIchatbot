# Medical AI Chatbot

A Flask-based medical chatbot with a chat-style web UI. It carries symptom details across turns and can display relevant, image-backed catalogue entries from `data/medicines.json`. Catalogue matches are not diagnoses or prescriptions.

## Medical Disclaimer

**IMPORTANT: This chatbot is for educational and informational purposes only.**

- This tool does NOT replace professional medical advice, diagnosis, or treatment.
- Always consult a qualified healthcare provider for medical concerns.
- In case of emergency, call your local emergency number immediately.
- Catalogue matches are not diagnoses or treatment recommendations.
- Do not self-medicate based on this information.

## Features

- **Chat UI (Flask + Templates)**: Bootstrap-based interface with a fixed bottom input bar
- **Multi-turn context**: Carries reported symptoms and follow-up answers across turns (stored in the Flask session)
- **Catalogue lookup**: Shows image-backed product matches once per conversation; matches are not diagnoses or prescriptions
- **Recorded medicine usage**: Displays the exact usage text from the selected `medicines.json` product record. It does not calculate or personalize doses; follow the package directions and professional instructions.
- **Follow-up questions**: Selects intake questions with deterministic rules based on known symptoms and prior questions
- **Safety guardrails**: Avoids recommending antibiotics by default; includes prominent disclaimers

## Project Structure

```
medical_AIchatbot/
├── app_flask.py                    # New Flask web application (recommended)
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
├── static/                          # Flask static assets
│   ├── logo.png                     # App logo (served at /static/logo.png)
│   └── img/                         # Additional images
├── templates/                      # Flask HTML templates
│   ├── base.html
│   └── index.html
├── data/
│   ├── medicines.json              # Single product catalogue and recorded usage details
│   └── scenarios.txt               # Legacy examples; not used by active chat flow
├── services/
│   ├── groq_responder.py           # Optional Groq response generation
│   ├── medicine_context.py         # Medicine intent and context helpers
│   ├── medicine_retriever.py       # Symptom-to-catalogue matching
│   ├── response_formatter.py       # Product card HTML
│   └── symptom_analyzer.py         # Symptom status and safety signals
├── models/
│   ├── __init__.py
│   ├── disease_model.pkl           # Legacy artifact; not loaded by the active app
│   ├── vectorizer.pkl              # Legacy artifact; not loaded by the active app
│   └── disease_predictor.py        # Scenario helper; not a trained classifier
└── utils/
   ├── __init__.py
   └── preprocessing.py            # NLP utilities; not used by active symptom analysis

Other:
- wsgi.py                           # WSGI entrypoint for production hosts
```

## Installation

### Prerequisites

- Python 3.10 or higher (the source uses modern union type syntax)
- pip package manager

### Setup Instructions

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Qirat-Wajahat/medical_AIchatbot.git
   cd medical_AIchatbot
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   Notes:
   - `requirements.txt` includes `gunicorn` for production deployments on Linux/macOS.
   - On Windows, `gunicorn` may not install/run. If you hit issues, install the core deps instead:
     ```powershell
     python -m pip install flask nltk
     ```

3. **Download NLTK data** (will be done automatically on first run):
   The application will automatically (best-effort) download required NLTK datasets (punkt, stopwords, wordnet).

   If your environment cannot download NLTK data, you can skip downloads by setting:
   - `DISABLE_NLTK_DOWNLOADS=1`

## Usage

### Running the Application

Run the Flask app (templates-based UI).

1. **Install dependencies** (if you haven't already):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

2. **(Recommended) Start the Flask app**:
```powershell
python app_flask.py
```

- Access: http://localhost:5000

3. **(Optional) Run the component tests**:
```powershell
python test_chatbot.py
```

4. **Use the chatbot**:
- Enter your symptoms in the input box and submit.
- Review likely conditions and medicine suggestions.
- **Always consult a healthcare professional** for diagnosis and treatment.

### Example Inputs

- "I have a runny nose, sneezing, and sore throat"
- "fever, body aches, fatigue, and headache"
- "severe headache with sensitivity to light and nausea"
- "diarrhea, vomiting, and stomach cramps"

## How It Works

### 1. Symptom extraction
- The active chat path uses explicit symptom aliases and deterministic text patterns in `services/symptom_analyzer.py`.
- It tracks confirmed, negated, and suspected symptoms, duration, symptom order, food context, and safety signals.
- `utils/preprocessing.py` provides an NLTK-based preprocessor, but the active route does not call it.

### 2. Symptom context and safety
- Deterministic symptom extraction records confirmed, denied, and uncertain symptoms, along with timing and reported food context.
- Explicitly negated symptoms do not trigger emergency signals or catalogue matches.
- Emergency checks remain deterministic and take priority over catalogue output.

### 3. Medicine catalogue
- Product lookup is separate from symptom interpretation and matches confirmed symptoms against catalogue symptom metadata.
- Cards require an HTTP(S) product-image URL and are presented as catalogue information, not diagnosis-based treatment recommendations.
- A product card is shown only once in a session; medicine follow-up requests do not repeat or imply a recommendation.
- The catalogue's usage text is displayed verbatim from the selected product record. Groq is not used to generate or rephrase dosage information.

### 4. Dosage requests
- Usage is read directly from the exact selected product's `usage` field in `data/medicines.json`; the original catalogue's `dosage` field has been migrated without changing its text.
- Anna preserves recorded warnings such as “as directed by physician” and does not infer a personalized dose, calculate one, or ask Groq to create or alter the recorded text.
- The project owner reports that catalogue information was collected from pharmaceutical companies and doctors and reviewed by a doctor. The application treats the stored wording as the source for catalogue lookups, while reminding users that patient-specific decisions belong with a doctor or pharmacist.
- If a product has no usage entry or the product cannot be identified unambiguously, Anna says so rather than guessing. Emergency and possible-overdose checks remain deterministic.

### 5. Follow-up questions
- Selects questions using deterministic rules based on symptom clusters and known/unknown symptom statuses.
- Skips questions for symptoms already confirmed or denied and tracks questions already asked in the session.
- `data/scenarios.txt` is parsed by a legacy helper but is not used by the active chat route.

### 6. Groq conversational layer
- Groq is optional and enabled by `GROQ_LLM_ENABLED=1` plus `GROQ_API_KEY`.
- The normal symptom-response path can send recent user messages and application-verified symptom context to Groq. There is no separate health-topic keyword gate in the current route.
- When available, Groq writes the conversational reply rather than adding an acknowledgement above a fixed response template.
- Deterministic emergency instructions and catalogue cards remain application-controlled.
- User messages may contain sensitive health information; enabling Groq sends eligible request content to an external provider.

Copy `.env.example` to `.env`, set the key, and choose the model:

```powershell
Copy-Item .env.example .env
# Edit .env and set GROQ_API_KEY
```

### Data limitation
`medicines.json` contains product metadata, not a clinically validated disease-training dataset or approved disease-to-medicine mapping. The application therefore does not claim a prediction or prescribe treatment. Catalog cards are clearly labeled as unverified catalog matches requiring qualified professional review.

## What Conditions Are Supported?

Catalogue matches come from entries in `data/medicines.json`. Products are matched against their catalogue symptom metadata; this is not condition inference or a medicine recommendation.

## Technology Stack

- **Backend**: Flask
- **Frontend**: Jinja templates + Bootstrap
- **NLP**: NLTK (with a lightweight fallback tokenizer if NLTK data isn’t available)
- **Production server**: Gunicorn (Linux/macOS)

## Dependencies

Dependencies are managed in `requirements.txt`:

```
flask>=2.0
nltk>=3.8
gunicorn>=21.2
```

## Troubleshooting

### `ModuleNotFoundError: No module named 'flask'`
This usually means you’re running the app with a different Python than the one where you installed packages.

On Windows PowerShell:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app_flask.py
```

### NLTK Data Not Found

If you see an error about missing NLTK data, you can download it manually:

```powershell
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
```

If your environment cannot download NLTK data, set `DISABLE_NLTK_DOWNLOADS=1` and the app will fall back to a lightweight tokenizer.

### Gunicorn on Windows

`gunicorn` is primarily for Linux/macOS production servers. On Windows, run the app with:
- `python app_flask.py`

## Future Enhancements

- [ ] Expand disease database with more conditions
- [ ] Add multi-language support
- [ ] Implement deep learning models for better accuracy
- [ ] Add user authentication and history tracking
- [ ] Integrate with medical APIs for real-time data
- [ ] Add symptom severity assessment
- [ ] Implement chatbot conversation interface
- [ ] Add visualization of disease probability distributions

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is for educational purposes only. Please ensure proper medical consultation before making any health-related decisions.

## Author

Qirat Wajahat

## Acknowledgments

- Medicine usage information collected from pharmaceutical companies and doctors and reviewed by a doctor, as reported by the project owner
- Built with open-source tools and libraries
- Inspired by the need for accessible health information

---

This is an educational tool. Always consult qualified healthcare professionals for medical advice, diagnosis, and treatment.

## Groq LLM configuration

Groq response generation is enabled when `GROQ_API_KEY` is configured and `GROQ_LLM_ENABLED` is not set to `0`. Greetings and medicine questions are handled locally; other messages that enter the symptom-response path may be sent with recent user messages and structured context. Set `GROQ_LLM_ENABLED=0` in `.env` to disable the integration. If the key is missing or Groq is unavailable, the app uses a local response while keeping deterministic safety checks and catalogue handling.

## Project documentation

- [Architecture](W:\uni projects\Data Science Project\medical_AIchatbot\docs\ARCHITECTURE.md)
- [Execution flow](W:\uni projects\Data Science Project\medical_AIchatbot\docs\EXECUTION_FLOW.md)
- [PDC implementation status](W:\uni projects\Data Science Project\medical_AIchatbot\docs\PDC_IMPLEMENTATION.md)
- [Performance analysis](W:\uni projects\Data Science Project\medical_AIchatbot\docs\PERFORMANCE_ANALYSIS.md)
- [Benchmarking guide](W:\uni projects\Data Science Project\medical_AIchatbot\docs\BENCHMARKING.md)
- [Testing guide](W:\uni projects\Data Science Project\medical_AIchatbot\docs\TESTING.md)
- [Improvement roadmap](W:\uni projects\Data Science Project\medical_AIchatbot\docs\IMPROVEMENT_ROADMAP.md)
