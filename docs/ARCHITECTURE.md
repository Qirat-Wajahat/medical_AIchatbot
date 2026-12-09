# Medical AI Chatbot - Technical Architecture

## Overview

This document provides a detailed technical overview of the Medical AI Chatbot architecture, design decisions, and implementation details.

## Architecture

### High-Level Architecture

```mermaid
flowchart TD
    Browser[Browser templates and JavaScript] -->|POST /chat| Flask[Flask routes and session orchestration]
    Flask --> Context[Conversation symptom context]
    Context --> Analyzer[Deterministic symptom analyzer]
    Analyzer --> Safety[Emergency and evidence checks]
    Safety --> Followups[Deterministic follow-up questions]
    Safety --> Retriever[MedicineRetriever]
    Retriever --> Catalogue[data/medicines.json]
    Flask --> MedicineIntent[Medicine intent handler]
    MedicineIntent --> Retriever
    Flask --> LocalReply[Local response assembly]
    LocalReply --> Groq{Groq enabled?}
    Groq -->|Yes| API[External Groq API]
    Groq -->|No or failure| Reply[Application-controlled response]
    API --> Reply
    Followups --> Reply
    Retriever --> Cards[Product card formatter]
    Cards --> Reply
    Reply --> Browser
```

`utils/preprocessing.py` and the scenario retriever are initialized but are not called by the active chat route. `models/disease_model.pkl` and `models/vectorizer.pkl` are also not loaded by the current application.

## Components

### Groq responder (`services/groq_responder.py`)
Provides optional response wording through a synchronous request to the external Groq API. Recent user messages and structured symptom context may be sent; there is no separate health-topic keyword gate in the active request path. API failures or rejected content fall back to deterministic text.

### Symptom analyzer (`services/symptom_analyzer.py`)
Extracts confirmed and negated symptoms, duration, broad symptom clusters, and emergency warning signals. It does not produce a diagnosed disease.

### Medicine retriever (`services/medicine_retriever.py`)
Loads product records from the single `data/medicines.json` catalogue, retrieves symptom-metadata matches, resolves displayed products back to their original rows, and returns the exact usage text stored on that row. It excludes antibiotic-name markers; dosage display does not depend on newly added per-record verification metadata.

### Medicine conversation context (`services/medicine_context.py`)
Classifies medicine questions, recognizes patient-context and overdose phrases, and contains no medicine data. Recorded usage display does not require patient details; individualized decisions are referred to a clinician or pharmacist.

### Response formatter (`services/response_formatter.py`)
Creates responsive product cards with the original remote image, catalog name, description, type, and original catalog link.

### 1. Flask Application (app_flask.py)

**Purpose**: Main web application and orchestration

**Key Features**:
- Chat-style UI with a fixed bottom input bar
- Multi-turn conversation using Flask session storage
- AJAX endpoint (`POST /chat`) for real-time chat without page reloads
- Patient-facing response formatting (hides internal model scores)

**Design Pattern**: MVC-ish
- View: Jinja templates + minimal client-side JS
- Controller: Flask routes (`/` and `/chat`)
- Model/services: deterministic symptom analyzer, medicine catalogue retriever, and optional Groq response adapter

**State Strategy**:
- Product data and its symptom-token index are loaded in process memory at startup.
- The scenario helper parses `scenarios.txt` at startup, but the active route does not use it.
- User chat history and symptom context are stored in Flask's signed client-side session cookie, not in a server-side database.

### 2. Scenario helper (models/disease_predictor.py)

**Purpose**: Legacy retrieval helper for examples in `data/scenarios.txt`.

The active chat route does not call `get_scenario_followups` or `_render_style_followups`. Current follow-up questions are selected by deterministic rules in `app_flask.py`. The `DiseasePredictionModel` class does not train a disease classifier.

### 3. NLP preprocessing utilities (utils/preprocessing.py)

**Purpose**: Text cleaning and normalization for consistent processing

`TextPreprocessor` is instantiated when the Flask module loads, but the active symptom-analysis flow does not call it. Symptom extraction is performed by `services/symptom_analyzer.py` using aliases and deterministic patterns.

**Pipeline**:
1. **Text Cleaning**: Lowercase, remove URLs, special characters
2. **Tokenization**: Split text into words using NLTK's punkt tokenizer
3. **Stopword Removal**: Remove common words but keep medical terms (pain, fever, etc.)
4. **Lemmatization**: Convert words to base form (e.g., "aches" → "ache")

**Medical Domain Adaptations**:
- Preserved medical stopwords: 'pain', 'fever', 'no', 'not', 'severe', 'mild', 'high', 'low'
- Reason: These words carry important medical meaning

**NLTK Dependencies**:
- punkt_tab: Tokenization
- stopwords: Common word filtering
- wordnet: Lemmatization dictionary

### 4. Medical Knowledge Base (data/medicines.json)

**Purpose**: The single source for product metadata and recorded usage information. Symptom metadata is used only to retrieve catalogue matches; it is not a diagnosis source.

**Structure (high level)**:
- A JSON list of medicine/product-like objects
- Product records use fields such as `name`, `@type`, `disease`, `symptoms`, `usage`, `image`, and `url`. The former `dosage` field was migrated to `usage` with its values unchanged.

**Important app behavior**:
- Items without an `image` are skipped (the UI always shows a product image).
- The retriever avoids displaying antibiotics by default.
- The project owner reports that catalogue usage information was collected from pharmaceutical companies and doctors and reviewed by a doctor. Usage answers repeat the selected row's text verbatim; they are not personalized instructions.
- The chatbot does not calculate, infer, or ask Groq to create or rephrase a dose. Missing usage and ambiguous product identity fail safely, while personalized decisions are referred to a doctor or pharmacist.

### 5. Data Sources

#### scenarios.txt
**Purpose**: Legacy example dialogues. The helper can retrieve question-like lines from these examples, but the active chat route does not use those retrieved lines.

**How it is used**:
- Used to source follow-up questions (e.g., duration, severity, red flags)
- Not used as medical knowledge

## Recommendation Logic (No ML Training)

This project intentionally does **not** train or persist a machine-learning classifier.

### Active flow
1. `services/symptom_analyzer.py` extracts status-aware symptoms from aliases and patterns; it does not infer a disease.
2. `app_flask.py` gives deterministic emergency checks priority and chooses follow-up questions.
3. If evidence is sufficient and no emergency signal blocks catalogue output, `services/medicine_retriever.py` matches confirmed symptoms against catalogue symptom tokens.
4. Product cards are filtered and rendered by the retriever and `services/response_formatter.py`. Matches are catalogue entries, not diagnosis-based recommendations.

Older catalog-ranking helpers remain in `app_flask.py`, but the active response path uses `MedicineRetriever`.

## Design Decisions

### Why JSON for Data?
- **Human Readable**: Easy to edit and maintain
- **Structured**: Clear schema for diseases and medicines
- **No Database**: Simplifies deployment
- **Version Control**: Easy to track changes

### Why NLTK?
- **Comprehensive**: All needed NLP tools in one package
- **Mature**: Well-tested and documented
- **Lightweight**: Compared to spaCy or transformer models
- **Educational**: Good for learning NLP concepts

## Performance Considerations

### Startup
- `MedicineRetriever` loads `medicines.json` and builds an in-memory symptom-token index.
- `scenarios.txt` is parsed by a legacy helper but its retrieved lines are not used in the active response path.
- `TextPreprocessor` and `DiseasePredictionModel` are initialized during import even though the active chat route does not use them.

### Request-time work
- The symptom analyzer uses deterministic alias and status patterns; the retriever uses token overlap over its in-memory index.
- Flask session stores recent chat history and structured symptom context in a signed client-side cookie.
- When enabled, the synchronous Groq request waits for the external service and can dominate request latency.

## Security Considerations

### Data Privacy
- No server-side database or persistent conversation store is configured.
- Session contents are held in a signed client-side cookie; signing does not encrypt the contents.
- With Groq enabled, eligible user messages and structured symptom context are sent to the external provider. The active route has no separate health-topic keyword gate.

### Input Validation
- Text input only
- No database (SQL injection N/A)
- XSS: templates escape by default; bot message uses controlled HTML formatting

### Medical Disclaimer
- Prominently displayed
- Cannot be dismissed
- Clear warnings about limitations
- This documentation does not assess regulatory classification or clinical validity.

## Scalability

### Current Limitations
- English-language heuristics and tokenization
- No user accounts or long-term storage (session-only)
- Recommendation quality depends on the completeness/consistency of `medicines.json` fields (symptoms, images, usage)
- No application-level threading, multiprocessing, asynchronous Python I/O, or distributed task execution is configured

### Future Scalability
- Database: Replace JSON with SQL/NoSQL for larger datasets
- ML Model: Add more sophisticated models (RandomForest, Neural Networks)
- Deployment: Containerize with Docker for cloud deployment
- Multi-language: Add translation layer

## Testing Strategy

### Test Coverage (test_chatbot.py)
1. Symptom extraction, negation, uncertainty, duration, and context updates
2. Emergency and possible-overdose handling
3. Catalogue matching, product identity, and recorded usage
4. Multi-turn conversation, session isolation, and frontend output
5. Mocked Groq response generation and deterministic fallback

The suite does not call live Groq and does not provide load testing or clinical validation. See [TESTING.md](./TESTING.md).

## Deployment

### Local Deployment
```bash
python app_flask.py
```

### Production Deployment Options
1. **Gunicorn (Linux/macOS)**: Run the Flask app under a WSGI server
2. **PythonAnywhere / WSGI hosts**: Use `wsgi.py` as the entrypoint
3. **AWS/GCP/Azure**: VM or container-based deployment
4. **Docker**: Containerized deployment

### Environment Requirements
- Python 3.8+
- 512MB RAM minimum
- No GPU required
- Internet (only for initial NLTK downloads)

## Monitoring and Maintenance

### Logs
- Console output: Debug information

### Maintenance Tasks
1. Review product catalogue data (medicines.json) before changing records.
2. Maintain scenario examples only if the legacy scenario helper is intentionally reconnected.
3. Update dependencies

### Known Limitations
- English language only
- No personalization or user history beyond a single browser session
- Catalogue matches depend on metadata quality (symptoms/images/usage/URLs)
- No production worker configuration or repeatable load-test harness is included

## Compliance

The application presents itself as educational and includes disclaimers. The repository does not establish clinical validity, regulatory status, or compliance with privacy laws. User-submitted text may contain health or identifying details; session cookie contents are not encrypted, and Groq may receive eligible messages when enabled.

## Conclusion

This architecture balances simplicity, functionality, and educational value. A lightweight dataset-matching approach keeps the app easy to run and modify, while the comprehensive disclaimer system encourages responsible use.

The modular design allows for easy extension and maintenance, making it suitable as both a learning project and a foundation for more advanced medical AI systems.

## Groq LLM configuration

Groq response generation is enabled when `GROQ_API_KEY` is configured and `GROQ_LLM_ENABLED` is not set to `0`. Greetings and medicine questions are handled locally. Other messages that reach the normal symptom-response path may be sent with recent user messages and structured context; there is no separate health-topic gate. Set `GROQ_LLM_ENABLED=0` to disable it. See [Execution Flow](./EXECUTION_FLOW.md) and [PDC Implementation](./PDC_IMPLEMENTATION.md).
