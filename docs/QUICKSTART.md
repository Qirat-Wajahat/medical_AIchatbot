# Quick Start Guide - Medical AI Chatbot

## Overview
This guide will help you get started with the Medical AI Chatbot application.

## Installation

### Step 1: Prerequisites
Ensure you have the following installed:
- Python 3.10 or higher
- pip (Python package installer)

### Step 2: Clone the Repository
```bash
git clone https://github.com/Qirat-Wajahat/medical_AIchatbot.git
cd medical_AIchatbot
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

On Windows (recommended), use a virtual environment:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Notes:
- `requirements.txt` includes `gunicorn` for production deployments on Linux/macOS.
- On Windows, `gunicorn` may not install/run. If you hit issues, install the core deps instead:
   ```powershell
   python -m pip install flask nltk
   ```

The required packages include:
- `flask` - Web application framework (chat UI)
- `nltk` - Natural language processing

### Step 4: Verify Installation
Run the test script to ensure everything is working:
```bash
python test_chatbot.py
```

The test runner reports the number of tests run and whether they passed.

## Running the Application

### Start the Chatbot (Flask)
```bash
python app_flask.py
```

Then open your browser at `http://127.0.0.1:5000`.

## Groq Configuration

Optional Groq integration:

```powershell
Copy-Item .env.example .env
notepad .env
```

Set:

```text
GROQ_LLM_ENABLED=1
GROQ_API_KEY=your_key
GROQ_MODEL=openai/gpt-oss-120b
GROQ_TIMEOUT_SECONDS=15
```

Do not commit `.env`. Never place the API key in templates or JavaScript.

### Using the Chatbot

1. **Enter Symptoms**: Use the bottom chat bar to describe symptoms in natural language
   - Example: "I have fever, headache, and body aches"
   - Be specific and include multiple symptoms if applicable

2. **Continue the conversation**: Send follow-up messages (e.g., "and cough") and the app will keep chat history.

3. **Review Results**: The chatbot replies in a short patient-facing format:
   - Catalogue matches for confirmed symptoms (with image and product link when available)
   - 1–2 follow-up questions
   - A brief safety note

4. **Important**: Always consult a healthcare professional for proper diagnosis and treatment

## Example Inputs

### Common Cold
```
runny nose, sneezing, and sore throat
```

### Flu
```
high fever, body aches, fatigue, and headache
```

### Migraine
```
severe headache with sensitivity to light and nausea
```

### Allergies
```
sneezing, itchy nose, and watery eyes
```

## Understanding the Results

The UI intentionally avoids showing internal scoring details and only shows a patient-facing reply.

## Important Disclaimers

**This chatbot is for educational purposes only**

- Do NOT use this as a substitute for professional medical advice
- Always consult a qualified healthcare provider for diagnosis and treatment
- In emergencies, call your local emergency number immediately
- Do NOT self-medicate based on this information

## Troubleshooting

### `ModuleNotFoundError: No module named 'flask'`
This usually means you’re running `python app_flask.py` with a different Python than the one where you installed packages.

Fix (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app_flask.py
```

### NLTK Data Not Found
If you see an error about missing NLTK data:
```python
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
```

If your environment cannot download NLTK data, set `DISABLE_NLTK_DOWNLOADS=1` and the app will fall back to a lightweight tokenizer.

### Port Already in Use
If port 5000 is already in use, edit the port at the bottom of `app_flask.py` or run on a different port.

### Import Errors
Ensure all dependencies are installed:
```bash
pip install -r requirements.txt --upgrade
```

## Customization

### Adding / Updating Knowledge
Edit `data/medicines.json` to add or update catalog entries. Each item can include fields like:
- `name`, `@type`, `disease`, `symptoms`, `usage`, `image`, `url`

The app’s recommendations come from these entries.

### Updating Medical Reference
Medical reference TXT is not used in this project.

### Modifying the UI
Edit templates in `templates/` to customize the user interface and styling.

## File Structure
```
medical_AIchatbot/
├── app_flask.py                # Main Flask application
├── test_chatbot.py            # Test script
├── requirements.txt           # Dependencies
├── static/
│   ├── logo.png                # App logo (served at /static/logo.png)
│   └── img/                    # Additional images
├── data/
│   ├── medicines.json        # Product catalogue and recorded usage
│   └── scenarios.txt          # Legacy examples; not used by active chat flow
├── models/
│   ├── disease_model.pkl      # Legacy artifact; not loaded by active application
│   ├── vectorizer.pkl         # Legacy artifact; not loaded by active application
│   └── disease_predictor.py  # Scenario helper; not a trained classifier
└── utils/
    ├── preprocessing.py      # NLP utilities; not used by active symptom analysis
templates/
├── base.html                  # Layout + bottom chat bar
└── index.html                 # Chat board

wsgi.py                        # WSGI entrypoint for production hosts
```

## Notes

### Data
The chatbot uses `data/medicines.json` for symptom matching and medicine suggestions.

## Support

For issues or questions:
- Create an issue on GitHub
- Check the README.md for detailed documentation

## Next Steps

After successfully running the chatbot:
1. Try different symptom combinations
2. Review the recommendation output (image/recorded usage/link)
3. Review the code to understand how it works
4. Consider contributing improvements

---

This is an educational tool. Always seek professional medical advice for health concerns.

## Groq LLM configuration

Groq response generation is enabled when `GROQ_API_KEY` is configured and `GROQ_LLM_ENABLED` is not set to `0`. Greetings and medicine questions are handled locally. Other messages that reach the normal symptom-response path may be sent with recent user messages and structured context; there is no separate health-topic gate. User text may contain sensitive health information. Set `GROQ_LLM_ENABLED=0` to disable the integration.

## Further documentation

- [Architecture](./ARCHITECTURE.md)
- [Execution flow](./EXECUTION_FLOW.md)
- [PDC implementation status](./PDC_IMPLEMENTATION.md)
- [Performance analysis](./PERFORMANCE_ANALYSIS.md)
- [Benchmarking](./BENCHMARKING.md)
- [Testing](./TESTING.md)
- [Improvement roadmap](./IMPROVEMENT_ROADMAP.md)
