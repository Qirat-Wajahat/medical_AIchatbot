from flask import Flask, g, has_request_context, render_template, request, session, jsonify
from werkzeug.exceptions import HTTPException
from dotenv import load_dotenv
from markupsafe import Markup
import json
import os
import re
import threading
from models.disease_predictor import DiseasePredictionModel
import time
from services.groq_responder import (
    generate_conversational_response,
    get_stats as groq_stats,
    is_enabled as groq_is_enabled,
)
from services.symptom_analyzer import (
    analyze_conversation as analyze_structured_conversation,
    analyze_symptoms as analyze_structured_symptoms,
)
from services.medicine_retriever import MedicineRetriever
from services.response_formatter import format_product_cards
from services.medicine_context import (
    classify_medicine_intent,
    is_possible_overdose,
)

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(_BASE_DIR, '.env'))
_DATA_DIR = os.path.join(_BASE_DIR, 'data')
_MEDICINES_PATH = os.path.join(_DATA_DIR, 'medicines.json')
_SCENARIOS_PATH = os.path.join(_DATA_DIR, 'scenarios.txt')

_BOT_NAME = "Anna Balla"

# Define absolute paths for templates and static files
template_dir = os.path.join(os.path.dirname(__file__), 'templates')
static_dir = os.path.join(os.path.dirname(__file__), 'static')

# Initialize Flask app with specified template and static folders
app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)

# # Set secret key from environment variable with a safe development fallback
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'dev-secret-key-change-me')

# `data/scenarios.txt` is used ONLY for communication style (questions/tone).
# `data/medicines.json` is used as the medical knowledge base (disease/symptoms -> medicines).
#
# Startup optimisation: the scenario follow-up retriever and the NLTK text
# preprocessor are not used by any active route, so they are no longer built at
# import time. Importing NLTK alone cost several seconds and hundreds of MB per
# process, which every Gunicorn worker would pay. They are created on first use
# (thread-safe, once per process) and stay available as `app_flask.predictor`
# and `app_flask.preprocessor` for legacy callers.
_LAZY_LOCK = threading.Lock()
_LAZY_RESOURCES = {}


def _build_predictor():
    return DiseasePredictionModel(
        data_paths=[_MEDICINES_PATH],
        scenario_path=_SCENARIOS_PATH,
        use_scenarios_for_training=False,
    )


def _build_preprocessor():
    from utils.preprocessing import TextPreprocessor
    return TextPreprocessor()


_LAZY_FACTORIES = {
    "predictor": _build_predictor,
    "preprocessor": _build_preprocessor,
}


def _get_lazy_resource(name: str):
    resource = _LAZY_RESOURCES.get(name)
    if resource is None:
        with _LAZY_LOCK:
            resource = _LAZY_RESOURCES.get(name)
            if resource is None:
                resource = _LAZY_FACTORIES[name]()
                _LAZY_RESOURCES[name] = resource
    return resource


def get_predictor() -> DiseasePredictionModel:
    return _get_lazy_resource("predictor")


def get_preprocessor():
    return _get_lazy_resource("preprocessor")


def __getattr__(name):
    # PEP 562: keeps `app_flask.predictor` / `app_flask.preprocessor` working.
    if name in _LAZY_FACTORIES:
        return _get_lazy_resource(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# The medicine catalogue (with its token index) IS on the request path, so it is
# loaded eagerly once per process and treated as read-only afterwards.
medicine_retriever = MedicineRetriever(_MEDICINES_PATH)

# medicines.json product catalog cache (contains disease/symptoms/usage per item)
_MEDICINE_CATALOG = None

# Cache of symptom words (derived from known symptom phrases)
_SYMPTOM_WORDS = None
_CATALOG_BRAND_TOKENS = {
    match.group(0).lower()
    for item in medicine_retriever.catalog
    for match in [re.search(r"[a-z]+", str(item.get("name") or ""), re.IGNORECASE)]
    if match and len(match.group(0)) >= 5
    and match.group(0).lower() not in {
        "vitamin", "children", "childrens", "natural", "organic", "herbal",
        "pain", "cold", "flu", "fever", "syrup", "tablets", "tablet",
    }
}


def _html_escape(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _format_welcome() -> str:
    return (
        f"<div>Hello! I’m <strong>{_BOT_NAME}</strong>, your medical information assistant.</div>"
        "<div style=\"margin-top:0.35rem;\">Tell me what’s bothering you and when it started. "
        "If symptoms are severe, seek urgent medical care.</div>"
    )


def _extract_name(text: str) -> str | None:
    """Best-effort extraction of a person's name from a short message."""
    raw = (text or "").strip()
    if not raw:
        return None

    # Common patterns
    m = re.search(r"\b(?:my\s+name\s+is|i\s+am|i'm)\s+([A-Za-z][A-Za-z\-']{1,30}(?:\s+[A-Za-z][A-Za-z\-']{1,30})?)\b", raw, flags=re.IGNORECASE)
    if m:
        candidate = m.group(1).strip()
    else:
        candidate = raw

    candidate = re.sub(r"[^A-Za-z\-\s']", "", candidate).strip()
    candidate = re.sub(r"\s+", " ", candidate)
    if not candidate:
        return None

    # Keep it short and human-looking.
    parts = candidate.split()
    parts = parts[:2]
    candidate = " ".join(p.capitalize() for p in parts if p)
    if len(candidate) < 2:
        return None
    return candidate


def _ensure_welcome_in_history():
    """Ensure the welcome message exists and start in symptom-intake mode."""
    history = _get_chat_history()
    if not history:
        session['stage'] = 'awaiting_symptoms'
        session.pop('user_name', None)
        session['symptom_history'] = []
        session['asked_followups'] = []
        session['symptom_context'] = {}
        session.pop('patient_context', None)
        session.pop('displayed_products', None)
        session.pop('pending_medicine_intent', None)
        _append_message('bot', _format_welcome())
        return

    # If history exists but stage is missing (older sessions), default safely.
    if 'stage' not in session:
        session['stage'] = 'awaiting_symptoms'
    if 'symptom_history' not in session:
        session['symptom_history'] = []
    if 'asked_followups' not in session:
        session['asked_followups'] = []


def _load_medicine_catalog(path: str = _MEDICINES_PATH):
    """Load product catalog containing disease/symptoms/usage fields."""
    global _MEDICINE_CATALOG
    if _MEDICINE_CATALOG is not None:
        return _MEDICINE_CATALOG

    try:
        with open(path, 'r', encoding='utf-8') as f:
            items = json.load(f)
    except FileNotFoundError:
        _MEDICINE_CATALOG = []
        return _MEDICINE_CATALOG
    except json.JSONDecodeError:
        _MEDICINE_CATALOG = []
        return _MEDICINE_CATALOG

    catalog = []
    if isinstance(items, list):
        for it in items:
            if not isinstance(it, dict):
                continue
            name = (it.get('name') or '').strip()
            if not name:
                continue
            med_type = (it.get('@type') or '').strip()
            disease = (it.get('disease') or '').strip()
            symptoms = (it.get('symptoms') or '').strip()
            usage = (it.get('usage') or '').strip()
            image = (it.get('image') or '').strip()
            url = (it.get('url') or '').strip()

            symptom_tokens = DiseasePredictionModel.normalize_text(symptoms).split() if symptoms else []
            disease_tokens = DiseasePredictionModel.normalize_text(disease).split() if disease else []
            blob = DiseasePredictionModel.normalize_text(' '.join([disease, symptoms, name]))

            catalog.append({
                'type': med_type,
                'name': name,
                'disease': disease,
                'symptoms': symptoms,
                'usage': usage,
                'image': image,
                'url': url,
                'symptom_tokens': symptom_tokens,
                'disease_tokens': disease_tokens,
                'blob': blob,
            })

    _MEDICINE_CATALOG = catalog
    return _MEDICINE_CATALOG


def _split_diseases(disease_field: str) -> list[str]:
    parts = []
    for p in (disease_field or '').split(','):
        p = p.strip()
        if p:
            parts.append(p)
    return parts


# Symptom clusters: group user symptoms into broader condition categories.
# This avoids treating each symptom as a separate "disease" and prevents duplicate medicines.
_SYMPTOM_CLUSTERS = [
    {
        'key': 'gastro',
        'label': 'Gastrointestinal upset (e.g., gastroenteritis)',
        'tokens': {
            'diarrhea', 'diarrhoea', 'vomit', 'vomiting', 'nausea', 'stomach', 'abdominal', 'cramp',
            'cramps', 'gastric', 'gastro', 'gastroenteritis', 'loose', 'stool', 'dehydration'
        },
    },
    {
        'key': 'respiratory',
        'label': 'Upper respiratory symptoms (e.g., cold/flu/allergies)',
        'tokens': {
            'cough', 'coughing', 'runny', 'nose', 'stuffy', 'congestion', 'sneeze', 'sneezing',
            'throat', 'sore', 'phlegm', 'cold', 'flu'
        },
    },
    {
        'key': 'pain_fever',
        'label': 'Fever / pain / headache',
        'tokens': {
            'fever', 'temperature', 'pain', 'ache', 'aches', 'headache', 'migraine', 'body', 'chills'
        },
    },
    {
        'key': 'skin',
        'label': 'Skin irritation (rash/itching)',
        'tokens': {
            'rash', 'itch', 'itching', 'redness', 'hives', 'eczema', 'acne', 'fungal', 'ringworm'
        },
    },
    {
        'key': 'urinary',
        'label': 'Urinary symptoms (possible UTI)',
        'tokens': {
            'burning', 'urination', 'urine', 'frequency', 'urgent', 'urgency', 'painful', 'uti'
        },
    },
]


def _detect_clusters(user_text: str):
    """Return clusters present in the user text, ranked by overlap."""
    user_tokens = _normalize_tokens(user_text)
    ranked = []
    for c in _SYMPTOM_CLUSTERS:
        overlap_tokens = user_tokens & c['tokens']
        if not overlap_tokens:
            continue
        ranked.append({
            'key': c['key'],
            'label': c['label'],
            'overlap_tokens': overlap_tokens,
            'overlap': len(overlap_tokens),
        })
    ranked.sort(key=lambda x: x['overlap'], reverse=True)
    return ranked


def _infer_patient_age_group(user_text: str) -> str:
    """Best-effort: returns 'child' or 'adult'."""
    t = (user_text or '').lower()
    if re.search(r"\b(child|kid|baby|toddler|infant|son|daughter)\b", t):
        return 'child'
    m = re.search(r"\b(\d{1,2})\s*(?:yo|y/o|years?\s*old)\b", t)
    if m:
        try:
            age = int(m.group(1))
            if age <= 12:
                return 'child'
        except ValueError:
            pass
    return 'adult'


def _normalize_tokens(text: str) -> set[str]:
    return set(DiseasePredictionModel.normalize_text(text).split())


def _normalize_form(med_type: str, name: str) -> str:
    t = (med_type or '').strip().lower()
    n = (name or '').strip().lower()
    # Prefer explicit @type, but also infer from name.
    if 'tablet' in t or 'tablets' in t or 'tablet' in n or 'tablets' in n:
        return 'tablet'
    if 'capsule' in t or 'capsules' in t or 'capsule' in n or 'capsules' in n or 'cap' in t:
        return 'capsule'
    if 'syrup' in t or 'syrup' in n:
        return 'syrup'
    if 'suspension' in t or 'suspension' in n:
        return 'suspension'
    if 'drops' in t or 'drop' in n:
        return 'drops'
    if 'lotion' in t or 'lotion' in n:
        return 'lotion'
    if 'cream' in t or 'cream' in n:
        return 'cream'
    if 'ointment' in t or 'ointment' in n:
        return 'ointment'
    if 'gel' in t or 'gel' in n:
        return 'gel'
    if 'liquid' in t or 'liquid' in n:
        return 'liquid'
    return (t or 'unknown')


def _medicine_unique_key(med: dict) -> str:
    """Return a stable key for de-duplicating medicines across clusters.

    We intentionally do NOT include URL here because the dataset can contain the
    same product multiple times with different/missing URLs.
    """
    name = (med or {}).get('name') or ''
    name = name.strip().lower()
    # Keep letters and digits (so strengths like 10mg vs 5mg remain distinct),
    # but normalize punctuation/whitespace.
    name = re.sub(r"[^a-z0-9]+", " ", name)
    name = " ".join(name.split())
    return name


def _dosage_simplicity(dosage: str) -> tuple[float, str | None]:
    """Returns (bonus_score, short_label)."""
    d = (dosage or '').lower()
    if not d:
        return 0.0, None

    # Strong preference: once daily.
    if re.search(r"\b(once\s*(a\s*)?day|once\s*daily|od|1\s*(tablet|tab)\s*daily|1\s*(tablet|tab)\s*once\s*daily)\b", d):
        return 1.5, 'once daily'

    # Next best: twice daily.
    if re.search(r"\b(twice\s*(a\s*)?day|twice\s*daily|bid|2\s*times\s*(a\s*)?day)\b", d):
        return 0.6, 'twice daily'

    # Penalize frequent dosing.
    if re.search(r"\b(three\s*times|3\s*times|every\s*\d+\s*(hours?|hrs?)|q\d+h)\b", d):
        return -0.4, 'multiple times daily'

    return 0.0, None


def _category_boost(user_tokens: set[str], med: dict) -> tuple[float, list[str]]:
    """Heuristics to reduce obviously-irrelevant picks.

    Goal: if the user mainly reports cough, prefer cough/cold products over
    allergy-only antihistamines unless allergy indicators are present.
    """
    blob = ((med or {}).get('blob') or '')
    name = ((med or {}).get('name') or '')
    med_text = f"{name} {blob}".lower()

    cough_indicators = {'cough', 'coughing', 'phlegm', 'sputum'}
    allergy_indicators = {'sneeze', 'sneezing', 'runny', 'nose', 'itch', 'itching', 'hives', 'allergy', 'watery', 'eyes'}

    has_cough = bool(user_tokens & cough_indicators)
    has_allergy = bool(user_tokens & allergy_indicators)

    antihistamine_markers = {
        'cetirizine', 'levocetirizine', 'loratadine', 'desloratadine', 'fexofenadine',
        'rigix', 'zyrtec', 'claritin', 'telfast'
    }
    cough_markers = {
        'cough', 'expectorant', 'antitussive', 'guaifenesin', 'dextromethorphan',
        'ambroxol', 'bromhexine'
    }

    is_antihistamine = any(m in med_text for m in antihistamine_markers)
    is_cough_product = any(m in med_text for m in cough_markers)

    score = 0.0
    why = []

    if has_cough:
        if is_cough_product:
            score += 0.9
            why.append('Cough-focused product')
        if is_antihistamine and not has_allergy:
            score -= 0.7
            why.append('Less suitable without allergy symptoms')

    if has_allergy and is_antihistamine:
        score += 0.7
        why.append('Fits allergy indicators (runny nose/sneezing/itching)')

    # Avoid pushing antibiotics as a default OTC suggestion.
    antibiotic_markers = {
        'amoxicillin', 'amoxycillin', 'azithromycin', 'ciprofloxacin', 'cefixime',
        'ceftriaxone', 'metronidazole', 'doxycycline', 'clavulanate'
    }
    if any(m in med_text for m in antibiotic_markers):
        score -= 1.0
        why.append('Prescription antibiotic (not OTC by default)')

    return score, why


def _is_antibiotic_product(med: dict) -> bool:
    """Hard safety guard: do not recommend antibiotics as default suggestions."""
    blob = ((med or {}).get('blob') or '')
    name = ((med or {}).get('name') or '')
    med_text = f"{name} {blob}".lower()
    antibiotic_markers = {
        'amoxicillin', 'amoxycillin', 'azithromycin', 'ciprofloxacin', 'cefixime',
        'ceftriaxone', 'metronidazole', 'doxycycline', 'clavulanate',
        'antibiotic', 'cephalosporin',
    }
    return any(m in med_text for m in antibiotic_markers)


def _recommend_one_medicine_per_cluster(user_text: str, max_clusters: int = 3):
    """Detect symptom clusters, then recommend ONE medicine per cluster.

    Also enforces uniqueness so the same medicine is not recommended multiple times.

    Returns:
        list[dict]: [{cluster_label, medicine, why(list[str])}]
    """
    catalog = _load_medicine_catalog()
    if not catalog:
        return []

    user_tokens = _normalize_tokens(user_text)
    if not user_tokens:
        return []

    age_group = _infer_patient_age_group(user_text)
    clusters = _detect_clusters(user_text)
    if not clusters:
        return []

    # Build candidate lists per cluster.
    skin_tokens = next((c['tokens'] for c in _SYMPTOM_CLUSTERS if c['key'] == 'skin'), set())

    candidates_by_cluster = {}
    for c in clusters:
        c_tokens = next((cc['tokens'] for cc in _SYMPTOM_CLUSTERS if cc['key'] == c['key']), set())
        cand = []
        best_by_key = {}
        for it in catalog:
            # Requirement: ALWAYS include medicine images.
            if not (it.get('image') or '').strip():
                continue

            # Safety: do not recommend antibiotics by default.
            if _is_antibiotic_product(it):
                continue

            symptom_tokens = set(it.get('symptom_tokens') or [])
            disease_tokens = set(it.get('disease_tokens') or [])
            blob_tokens = set((it.get('blob') or '').split())

            # Must match BOTH: user symptoms and cluster relevance.
            symptom_match = user_tokens & symptom_tokens
            if not symptom_match:
                continue
            cluster_match = symptom_match & c_tokens
            if not cluster_match:
                continue

            disease_match = user_tokens & disease_tokens
            blob_overlap = len(user_tokens & blob_tokens)

            base_score = (4.0 * len(cluster_match)) + (1.0 * len(symptom_match)) + (0.5 * len(disease_match)) + (0.25 * blob_overlap)

            form = _normalize_form(it.get('type') or '', it.get('name') or '')
            form_bonus = 0.0
            if age_group == 'adult':
                if form in {'tablet', 'capsule'}:
                    form_bonus += 1.2
                if form in {'syrup', 'suspension', 'drops', 'liquid'}:
                    form_bonus -= 0.2
            else:
                if form in {'syrup', 'suspension', 'drops', 'liquid'}:
                    form_bonus += 1.2
                if form in {'tablet', 'capsule'}:
                    form_bonus -= 1.0

            # Skin products should only be chosen for skin cluster.
            if form in {'cream', 'ointment', 'lotion', 'gel'}:
                if c['key'] != 'skin':
                    form_bonus -= 1.5
                elif not (user_tokens & skin_tokens):
                    form_bonus -= 0.5

            dosage_bonus, dosage_label = _dosage_simplicity(it.get('usage') or '')

            category_bonus, category_why = _category_boost(user_tokens, it)

            total_score = base_score + form_bonus + dosage_bonus + category_bonus
            if total_score <= 0:
                continue

            matched_preview = sorted(list(cluster_match))[:4]
            why = []
            if matched_preview:
                why.append("Matches your symptoms: " + ', '.join(matched_preview))
            if age_group == 'child' and form in {'syrup', 'suspension', 'drops', 'liquid'}:
                why.append(f"Preferred form for a child: {form}")
            elif age_group == 'adult' and form in {'tablet', 'capsule'}:
                why.append(f"Preferred adult form: {form}")
            elif form != 'unknown':
                why.append(f"Form suitability: {form}")
            if dosage_label:
                why.append(f"Simple dosing: {dosage_label}")
            if category_why:
                why.extend(category_why[:2])

            entry = {'score': total_score, 'medicine': it, 'why': why}
            med_key = _medicine_unique_key(it)
            if not med_key:
                continue
            prev = best_by_key.get(med_key)
            if (prev is None) or (entry['score'] > prev['score']):
                best_by_key[med_key] = entry

        cand = list(best_by_key.values())

        cand.sort(key=lambda x: x['score'], reverse=True)
        candidates_by_cluster[c['key']] = cand

    # Greedy assignment: pick best unique medicine per cluster.
    used_meds = set()
    picks = []
    for c in clusters:
        if len(picks) >= max(1, max_clusters):
            break
        for cand in candidates_by_cluster.get(c['key'], []):
            med = cand['medicine']
            med_id = _medicine_unique_key(med)
            if not med_id:
                continue
            if med_id in used_meds:
                continue
            used_meds.add(med_id)
            picks.append({
                'cluster_label': c['label'],
                'medicine': med,
                'why': cand.get('why') or [],
                'score': cand.get('score', 0),
            })
            break

    return picks


def _sanitize_style_line(line: str) -> str | None:
    """Keep only communication-style questions; drop diagnosis/treatment statements."""
    t = (line or '').strip()
    if not t:
        return None

    lower = t.lower()

    # Never allow scenario hardcoded names to leak into the chat.
    if re.search(r"\b(okay|ok)[,\s]+[A-Z][a-z]+\s+[A-Z][a-z]+\b", t, flags=re.IGNORECASE):
        return None
    if 'imran ali' in lower:
        return None

    # Avoid re-asking for the name (we manage name collection explicitly).
    if re.search(r"\b(my\s+name\s+is|may\s+i\s+know\s+your\s+name|what\s+is\s+your\s+name)\b", lower):
        return None
    # Drop explicit diagnosis/conclusion lines
    banned_phrases = [
        'most likely represents',
        'this most likely represents',
        'given your symptoms',
        'this looks like',
        'these features are consistent',
        'we need blood tests',
        'confirm',
        'diagnosis',
        'treatment',
        'antibiotic',
        'prescribe',
    ]
    if any(p in lower for p in banned_phrases):
        return None

    # Keep mostly questions / intake prompts.
    if '?' in t:
        return t

    # Allow a few generic intake sentences
    allowed_starts = (
        'please', 'may i', 'okay', 'how can i', 'what brings you', 'do you have',
        'have you', 'any', 'is there', 'are you',
    )
    if lower.startswith(allowed_starts):
        return t

    return None


def _render_style_followups(user_text: str, limit: int = 3) -> str:
    """Use scenarios.txt only for question style (sanitized)."""
    lines = get_predictor().get_scenario_followups(user_text, top_k=max(6, limit * 2))
    cleaned = []
    for ln in lines:
        s = _sanitize_style_line(ln)
        if s and s not in cleaned:
            cleaned.append(s)
        if len(cleaned) >= limit:
            break

    if not cleaned:
        return ''

    items = ''.join(f"<li>{ln}</li>" for ln in cleaned)
    return (
        "<div style=\"margin-top: 0.5rem;\">"
        "<strong>Quick questions (style from scenarios):</strong>"
        "<ul style=\"margin: 0.35rem 0 0.5rem 1.25rem;\">"
        f"{items}"
        "</ul>"
        "</div>"
    )


def _get_symptom_words():
    global _SYMPTOM_WORDS
    if _SYMPTOM_WORDS is not None:
        return _SYMPTOM_WORDS

    words = set()

    # Also learn symptom words from medicines.json catalog.
    for item in _load_medicine_catalog():
        for w in (item.get('symptom_tokens') or []):
            words.add(w)

    # Small fallback set to keep the bot responsive even with sparse datasets.
    words.update({
        'fever', 'temperature', 'headache', 'pain', 'ache', 'aches', 'nausea', 'vomit', 'vomiting',
        'diarrhea', 'diarrhoea', 'cough', 'sore', 'throat', 'runny', 'nose', 'congestion',
        'burning', 'urination', 'rash', 'itching', 'redness', 'fatigue', 'flu'
    })
    _SYMPTOM_WORDS = words
    return _SYMPTOM_WORDS


def _is_flu_with_fatigue(text: str) -> bool:
    """Recognize a flu-like illness reported with fatigue or unusual weakness."""
    tokens = _normalize_tokens(text)
    flu_terms = {'flu', 'influenza'}
    fatigue_terms = {
        'fatigue', 'tired', 'tiredness', 'weak', 'weakness', 'laziness',
        'lethargy', 'exhaustion',
    }
    return bool(tokens & flu_terms) and bool(tokens & fatigue_terms)


def _is_greeting(text: str) -> bool:
    t = (text or '').strip().lower()
    if not t:
        return True
    return bool(re.fullmatch(r"(hi|hey|hello|hy|hii+|good\s*(morning|afternoon|evening))\b[!. ]*", t))


def _get_chat_history():
    return session.get('chat_history', [])


def _set_chat_history(history):
    session['chat_history'] = history[-30:]


def _append_message(role: str, text: str):
    history = _get_chat_history()
    history.append({'role': role, 'text': text})
    _set_chat_history(history)
    return history


def _store_symptom_context(structured):
    session['symptom_context'] = {
        "confirmed_symptoms": structured.confirmed,
        "negated_symptoms": structured.negated,
        "suspected_symptoms": structured.suspected,
        "symptom_status": structured.symptom_status,
        "symptom_sequence": structured.symptom_sequence,
        "reported_food_context": structured.reported_food_context,
        "duration": structured.duration,
        "emergency_signals": structured.emergency_signals,
        "suspected_emergency_signals": structured.suspected_emergency_signals,
    }


def _requires_local_emergency_response(structured) -> bool:
    """Deterministic emergency gate: True when Groq must not be consulted."""
    return bool(
        getattr(structured, "emergency_signals", None)
        or getattr(structured, "suspected_emergency_signals", None)
    )


def _add_groq_response(analysis: dict, conversation: list[dict]) -> dict:
    """Use Groq for the conversational reply while retaining app safety output.

    Emergency turns never reach Groq: a confirmed or suspected emergency signal
    is answered with the locally generated instruction immediately, so a slow or
    unavailable external API can never delay it.
    """
    structured = analysis.get("analysis")
    if structured is None:
        return analysis
    if _requires_local_emergency_response(structured):
        return analysis
    if not groq_is_enabled():
        return analysis
    context = {
        "confirmed_symptoms": structured.confirmed,
        "negated_symptoms": structured.negated,
        "suspected_symptoms": structured.suspected,
        "symptom_status": structured.symptom_status,
        "symptom_sequence": structured.symptom_sequence,
        "reported_food_context": structured.reported_food_context,
        "duration": structured.duration,
        "emergency_signals": structured.emergency_signals,
        "suspected_emergency_signals": structured.suspected_emergency_signals,
        "follow_up_questions": analysis.get("follow_up_questions", []),
    }
    groq_started = time.perf_counter()
    response = generate_conversational_response(conversation, context)
    if has_request_context():
        g.groq_seconds = time.perf_counter() - groq_started
    if response and not _is_safe_groq_response(response, structured):
        response = ""
    if response:
        analysis = dict(analysis)
        safety_instruction = analysis.get("safety_instruction") or ""
        response_html = f"<div>{_html_escape(response)}</div>"
        if safety_instruction:
            response_html += f"<div style=\"margin-top:.5rem;\">{_html_escape(safety_instruction)}</div>"
        analysis["bot_message"] = response_html + (analysis.get("catalog_html") or "")
    return analysis


def _is_safe_groq_response(response: str, structured) -> bool:
    lowered = response.lower()
    prohibited_content = re.compile(
        r"\b(?:diagnos(?:is|e|ed)|treat(?:ment|ing)?|prescri(?:be|bed|ption)|"
        r"dosage|medicine|medication|drug)\b"
        r"|\b\d+(?:\.\d+)?\s*(?:mg|mcg|μg|g|ml|millilit(?:er|re)s?)\b"
        r"|\b(?:you (?:may|might|could|likely|probably) have|"
        r"this (?:may|might|could|probably) be|most likely|sounds like)\b"
        r"|\b(?:food poisoning|gastroenteritis|stomach bug)\b"
        r"|\b(?:take|use|start|stop|try|increase|reduce)\s+[\w-]+\b",
        re.IGNORECASE,
    )
    if prohibited_content.search(lowered):
        return False
    if structured.reported_food_context and re.search(
        r"\b(?:cause|caused|causes|trigger|triggered|responsible|"
        r"food poisoning|gastroenteritis)\b",
        lowered,
    ):
        return False

    if set(re.findall(r"[a-z]+", lowered)) & _CATALOG_BRAND_TOKENS:
        return False

    if structured.emergency_signals or structured.suspected_emergency_signals:
        if re.search(
            r"\b(?:not|no|doesn't|does not|isn't|is not)\b.{0,35}"
            r"\b(?:urgent|emergency|serious|dangerous)\b"
            r"|\b(?:don't worry|can wait|no need to (?:call|seek|go)|wait and see)\b",
            lowered,
        ):
            return False
    return True


def _follow_up_questions(structured, asked_topics=None):
    asked = set(asked_topics or [])
    known = structured.symptom_status
    candidates = []

    if structured.emergency_signals:
        return []
    if structured.suspected_emergency_signals:
        signal = structured.suspected_emergency_signals[0]
        candidates.append((
            f"clarify_{signal}",
            f"Are you experiencing {signal} right now?",
            None,
        ))
    elif not structured.confirmed:
        if structured.suspected:
            symptom = structured.suspected[0]
            candidates.append((
                f"clarify_{symptom}",
                f"Are you experiencing {symptom} now, or is it only a possibility?",
                None,
            ))
        elif structured.negated:
            candidates.append((
                "other_symptom",
                "Is there another symptom bothering you?",
                None,
            ))
        else:
            candidates.append((
                "identify_symptom",
                "What symptom is bothering you most?",
                None,
            ))
    elif "gastrointestinal" in structured.clusters:
        candidates.extend([
            ("vomiting", "Have you also been vomiting?", "vomiting"),
            ("abdominal_pain", "Are you having significant abdominal pain?", "abdominal pain"),
            ("blood_in_stool", "Have you noticed blood in your stool?", "blood in stool"),
            ("fever", "Have you had a fever?", "fever"),
        ])
    elif "respiratory" in structured.clusters and set(structured.confirmed) & {
        "cough", "sore throat", "runny nose"
    }:
        candidates.extend([
            ("breathing", "Are you having any trouble breathing?", "trouble breathing"),
            ("fever", "Have you had a fever?", "fever"),
        ])
    elif "skin" in structured.clusters:
        candidates.extend([
            ("swelling", "Is there any swelling or difficulty breathing?", None),
            ("duration", "When did the rash or itching begin?", None),
        ])
    elif "urinary" in structured.clusters:
        candidates.extend([
            ("fever", "Have you had a fever?", "fever"),
            ("back_pain", "Do you have pain in your back or side?", None),
        ])

    if structured.confirmed and not structured.duration:
        candidates.append(("duration", "When did this start?", None))
    elif structured.confirmed:
        candidates.append(("course", "Is it getting better or worse?", None))

    selected = []
    selected_topics = set()
    for topic, question, symptom in candidates:
        if topic in asked or topic in selected_topics:
            continue
        if symptom and symptom in known:
            continue
        selected.append({"topic": topic, "question": question})
        selected_topics.add(topic)
        if len(selected) == 2:
            break
    return selected


def _natural_list(items):
    if len(items) < 2:
        return ", ".join(items)
    if len(items) == 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _fallback_conversation(structured, follow_ups, user_name=None):
    if structured.emergency_signals:
        signals = _natural_list(structured.emergency_signals)
        response = f"You mentioned {signals}, and this needs urgent attention."
    elif structured.suspected_emergency_signals:
        response = (
            f"You mentioned possible {structured.suspected_emergency_signals[0]}. "
            "I want to make sure I understood you correctly."
        )
    elif not structured.confirmed:
        if structured.suspected:
            response = f"You mentioned possible {_natural_list(structured.suspected)}."
        elif structured.negated:
            response = (
                f"Thanks for clarifying that you don’t have "
                f"{_natural_list(structured.negated)}."
            )
        else:
            response = "I’m not sure what symptom is bothering you yet."
    elif structured.reported_food_context:
        first = structured.symptom_sequence[0] if structured.symptom_sequence else structured.confirmed[0]
        relation = structured.reported_food_context[0]
        if len(structured.symptom_sequence) >= 2:
            second = structured.symptom_sequence[1]
            response = (
                f"You noticed {first} {relation}, followed by {second}. "
                "That timing is useful context, but it does not establish the cause."
            )
        else:
            response = (
                f"You noticed {first} {relation}. "
                "That timing is useful context, but it does not establish the cause."
            )
    else:
        symptoms = _natural_list(structured.confirmed)
        if structured.duration:
            timing = structured.duration
            if timing.startswith("since "):
                response = f"You’ve been experiencing {symptoms} {timing}."
            elif timing.startswith("from "):
                response = f"You’ve been experiencing {symptoms} since {timing[5:]}."
            else:
                response = f"Your {symptoms} started {timing}."
        else:
            response = f"I hear that you’re experiencing {symptoms}."

    questions = [item["question"] for item in follow_ups]
    if questions:
        response += " " + " ".join(questions)
    if user_name:
        response = f"{user_name}, {response[0].lower()}{response[1:]}"
    return response


def analyze_symptoms(
    text,
    user_name: str | None = None,
    conversation_messages: list[str] | None = None,
    asked_topics=None,
    prior_symptom_context=None,
    previously_displayed_products=None,
):
    structured = (
        analyze_structured_conversation(
            conversation_messages,
            prior_context=prior_symptom_context,
        )
        if conversation_messages is not None
        else analyze_structured_symptoms(text)
    )

    if structured.emergency_signals:
        safety_instruction = (
            "Please call your local emergency number or seek emergency care now."
        )
    elif structured.suspected_emergency_signals:
        safety_instruction = (
            "If you are experiencing this now, seek emergency care immediately."
        )
    else:
        safety_instruction = ""

    products = []
    if (
        not structured.emergency_signals
        and not structured.suspected_emergency_signals
        and not structured.insufficient_evidence
    ):
        products = medicine_retriever.retrieve(structured.confirmed, limit=3)
    seen_products = {
        (
            _normalize_product_reference(item.get("name") or ""),
            str(item.get("type") or ""),
        )
        for item in (previously_displayed_products or [])
        if isinstance(item, dict)
    }
    products = [
        product for product in products
        if (
            _normalize_product_reference(product.get("name") or ""),
            str(product.get("type") or ""),
        ) not in seen_products
    ]
    cards = format_product_cards(products)
    follow_ups = _follow_up_questions(structured, asked_topics)
    fallback = _fallback_conversation(structured, follow_ups, user_name)
    safe_html = f"<div>{_html_escape(fallback)}</div>"
    if safety_instruction:
        safe_html += f"<div style=\"margin-top:.5rem;\">{_html_escape(safety_instruction)}</div>"
    if cards:
        safe_html += (
            "<div style=\"margin-top:.65rem;\">These are catalogue items only, "
            "not a diagnosis or a treatment recommendation. For a minor, a parent or "
            "guardian should confirm suitability and dosage with a qualified healthcare "
            "professional.</div>"
            + cards
        )
    return {
        "bot_message": safe_html,
        "has_catalog_matches": bool(products),
        "analysis": structured,
        "follow_up_questions": follow_ups,
        "safety_instruction": safety_instruction,
        "catalog_html": cards,
        "products": products,
    }


def _normalize_product_reference(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _product_identity(product: dict) -> dict:
    return {
        "name": str(product.get("name") or ""),
        "type": str(product.get("type") or product.get("@type") or ""),
        "url": str(product.get("url") or ""),
        "image": str(product.get("image") or ""),
    }


def _resolve_medicine_product(message: str, allow_single_displayed=False) -> dict | None:
    original_text = message or ""
    text = _normalize_product_reference(original_text)
    identities = {}
    for product in medicine_retriever.catalog:
        name = str(product.get("name") or "").strip()
        normalized_name = _normalize_product_reference(name)
        if len(normalized_name) >= 5 and normalized_name in text:
            identity = _product_identity(product)
            key = (
                _normalize_product_reference(identity["name"]),
                _normalize_product_reference(identity["type"]),
                identity["url"],
                identity["image"],
            )
            identities[key] = identity

    if not identities:
        generic_brand_tokens = {
            "natural", "children", "childrens", "baby", "cold", "flu", "fever",
            "syrup", "tablet", "tablets", "capsule", "capsules", "medicine",
            "pain", "vitamin", "herbal",
        }
        for product in medicine_retriever.catalog:
            name = str(product.get("name") or "").strip()
            brand = re.search(r"[a-z0-9]+", name, re.IGNORECASE)
            if not brand:
                continue
            brand_token = brand.group(0).lower()
            if len(brand_token) < 4 or brand_token in generic_brand_tokens:
                continue
            if not re.search(rf"\b{re.escape(brand_token)}\b", original_text, re.I):
                continue
            identity = _product_identity(product)
            key = (
                _normalize_product_reference(identity["name"]),
                _normalize_product_reference(identity["type"]),
                identity["url"],
                identity["image"],
            )
            identities[key] = identity

    if identities:
        longest_name = max(len(key[0]) for key in identities)
        identities = {key: value for key, value in identities.items() if len(key[0]) == longest_name}
        return next(iter(identities.values())) if len(identities) == 1 else None

    displayed = session.get("displayed_products") or []
    singular_reference = re.search(
        r"\b(?:this|that|it|the)\s+(?:medicine|product|one)\b|\bthis one\b",
        message or "",
        re.IGNORECASE,
    )
    plural_reference = re.search(
        r"\b(?:these|those|them|all of them|the medicines|the products)\b",
        message or "",
        re.IGNORECASE,
    )
    ordinal = re.search(
        r"\b(?:the\s+)?(?P<position>first|second|third|1st|2nd|3rd)\b",
        message or "",
        re.IGNORECASE,
    )
    if ordinal:
        positions = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2}
        index = positions[ordinal.group("position").lower()]
        if index < len(displayed):
            return _product_identity(displayed[index])
    generic_followup_words = {
        "can", "could", "you", "tell", "me", "how", "much", "quantity", "of",
        "the", "medicine", "medicines", "should", "i", "take", "use", "it",
        "for", "this", "that", "one", "what", "is", "are", "a", "an",
        "often", "frequently", "recommended", "dosage", "dose", "my", "your",
        "these", "those", "them", "all", "please", "and", "do", "does",
    }
    mentions_unmatched_name = bool(
        set(re.findall(r"[a-z0-9]+", original_text.casefold())) - generic_followup_words
    )
    if len(displayed) == 1 and (
        singular_reference
        or allow_single_displayed and not plural_reference and not mentions_unmatched_name
    ):
        return _product_identity(displayed[0])
    return None


def _medicine_unavailable_message(status: str, product_name: str) -> str:
    if status == "missing_usage":
        return (
            f"I can see {product_name} in the catalogue, but its record has no usage "
            "instructions, so I can’t provide recorded usage for it."
        )
    return (
        f"I can’t provide recorded usage for {product_name}. Please check the package "
        "leaflet or ask a pharmacist."
    )


def _answer_medicine_question(intent: str, product_identity: dict) -> str:
    record = medicine_retriever.find_product_record(product_identity)
    if record is None:
        return (
            "I can’t identify one exact catalogue entry from that product reference. "
            "Could you share its full name, strength, and form from the package?"
        )

    if intent == "dosage":
        result = medicine_retriever.get_product_usage(product_identity)
        if result["status"] == "missing_usage":
            return _medicine_unavailable_message(
                "missing_usage",
                str(record.get("name") or "this product"),
            )
        return (
            f"The catalogue lists this recorded usage for "
            f"{str(record.get('name') or 'this product')}: "
            f"{result['usage']}. This is not a personalized dosing "
            "recommendation. Follow the package leaflet and any instructions from "
            "your doctor or pharmacist; if the catalogue says to consult a physician, "
            "follow that advice. For a minor, a parent or guardian should confirm this "
            "with a doctor or pharmacist."
        )

    if intent in {"indication", "side_effects"}:
        detail_field = "indications" if intent == "indication" else "side_effects"
        detail = record.get(detail_field)
        if isinstance(detail, str):
            detail = [detail]
        if not isinstance(detail, list) or not detail:
            return (
                f"The catalogue does not list {intent.replace('_', ' ')} information for "
                "this product. Please check its package leaflet or ask a pharmacist."
            )
        return "The catalogue lists: " + "; ".join(
            str(item).strip() for item in detail if str(item).strip()
        )

    return (
        "I can’t determine whether this medicine is suitable for this patient. "
        "Please ask a doctor or pharmacist, especially if you need an individualized dose."
    )


def _medicine_followup_matches(message: str) -> bool:
    if session.get("awaiting_medicine_age"):
        return bool(
            re.search(r"\b(?:months?|mos?|years?|yrs?|yo|y/o|someone else|for me|"
                      r"for my|for the|patient)\b", message, re.IGNORECASE)
            or re.fullmatch(r"\s*\d{1,3}\s*", message or "")
        )
    if session.get("awaiting_medicine_product"):
        return _resolve_medicine_product(message) is not None or bool(
            re.search(
                r"\b(?:this|that|it|the)\s+(?:medicine|product|one)\b|"
                r"\b(?:first|second|third|1st|2nd|3rd)\b",
                message,
                re.I,
            )
        )
    return False


def _handle_medicine_question(message: str) -> str | None:
    if is_possible_overdose(message):
        session.pop("pending_medicine_intent", None)
        session.pop("pending_medicine_product", None)
        session.pop("awaiting_medicine_age", None)
        session.pop("awaiting_medicine_product", None)
        session.pop("awaiting_patient_field", None)
        return (
            "If you may have taken more than directed, contact your local poison center "
            "or emergency service now for advice. If you feel very unwell, call your "
            "local emergency number. Don’t wait for symptoms to get worse."
        )

    intent = classify_medicine_intent(message)
    pending_intent = session.get("pending_medicine_intent")
    is_followup = _medicine_followup_matches(message)
    if not intent and not (pending_intent and is_followup):
        return None

    prior_context = session.get("symptom_context") or {}
    safety_messages = list(session.get("symptom_history") or []) + [message]
    emergency = analyze_structured_conversation(
        safety_messages,
        prior_context=prior_context,
    )
    _store_symptom_context(emergency)
    if emergency.emergency_signals:
        session.pop("pending_medicine_intent", None)
        session.pop("pending_medicine_product", None)
        session.pop("awaiting_medicine_age", None)
        session.pop("awaiting_medicine_product", None)
        session.pop("awaiting_patient_field", None)
        return (
            "You mentioned a warning sign that needs urgent attention. Please call your "
            "local emergency number or seek emergency care now."
        )
    if emergency.suspected_emergency_signals:
        signal = emergency.suspected_emergency_signals[0]
        session.pop("pending_medicine_intent", None)
        session.pop("pending_medicine_product", None)
        session.pop("awaiting_medicine_age", None)
        session.pop("awaiting_medicine_product", None)
        session.pop("awaiting_patient_field", None)
        return (
            f"You mentioned possible {signal}. Are you experiencing it right now? "
            "If so, seek emergency care immediately."
        )

    if intent:
        if intent == "recommendation":
            session.pop("pending_medicine_intent", None)
            session.pop("pending_medicine_product", None)
            products = medicine_retriever.retrieve(emergency.confirmed, limit=3)
            if products:
                displayed = session.get("displayed_products") or []
                displayed_by_key = {
                    (
                        _normalize_product_reference(item.get("name") or ""),
                        str(item.get("type") or ""),
                    ): item
                    for item in displayed
                }
                for product in products:
                    identity = _product_identity(product)
                    key = (
                        _normalize_product_reference(identity["name"]),
                        identity["type"],
                    )
                    displayed_by_key[key] = identity
                session["displayed_products"] = list(displayed_by_key.values())[-30:]
                return (
                    Markup("<div>These are informational catalogue matches for reported symptoms, "
                    "not personalized recommendations or prescriptions. A pharmacist or "
                    "clinician can confirm suitability. For a minor, a parent or guardian "
                    "should make that check with a qualified healthcare professional.</div>")
                    + Markup(format_product_cards(products))
                )
            return (
                "I couldn’t find a relevant medicine entry in the catalogue for the symptoms "
                "you’ve shared. I can’t choose a medicine based on symptoms alone; a pharmacist "
                "or clinician can check what may be suitable."
            )
        session["pending_medicine_intent"] = intent
        session.pop("awaiting_medicine_age", None)
        session.pop("awaiting_patient_field", None)
    intent = intent or pending_intent
    product = _resolve_medicine_product(
        message,
        allow_single_displayed=intent in {"dosage", "suitability", "side_effects", "indication"},
    )
    if product:
        session["pending_medicine_product"] = product
    else:
        product = session.get("pending_medicine_product")

    if product is None:
        session["awaiting_medicine_product"] = True
        return (
            "Which one of the displayed products do you mean? Please share its exact "
            "name, strength, and form from the package."
        )

    session.pop("awaiting_medicine_product", None)
    session.pop("awaiting_patient_field", None)
    session.pop("awaiting_medicine_age", None)
    reply = _answer_medicine_question(intent, product)
    if not session.get("awaiting_medicine_product"):
        session.pop("pending_medicine_intent", None)
        session.pop("pending_medicine_product", None)
    return reply


def _process_user_turn(message: str):
    _append_message("user", message)
    if _is_greeting(message):
        bot_message = "Hello. How can I help? Please describe your symptoms and when they started."
        session["stage"] = "awaiting_symptoms"
        _append_message("bot", bot_message)
        return

    medicine_response = _handle_medicine_question(message)
    if medicine_response is not None:
        if isinstance(medicine_response, Markup):
            _append_message("bot", str(medicine_response))
        else:
            _append_message("bot", f"<div>{_html_escape(medicine_response)}</div>")
        return

    session["stage"] = "awaiting_symptoms"
    symptom_history = session.get("symptom_history") or []
    symptom_history.append(message)
    session["symptom_history"] = symptom_history[-12:]
    asked_topics = session.get("asked_followups") or []
    analysis = analyze_symptoms(
        " ".join(symptom_history),
        user_name=session.get("user_name"),
        conversation_messages=symptom_history,
        asked_topics=asked_topics,
        prior_symptom_context=session.get("symptom_context"),
        previously_displayed_products=session.get("displayed_products"),
    )
    _store_symptom_context(analysis["analysis"])
    asked_topics.extend(
        item["topic"] for item in analysis.get("follow_up_questions", [])
        if item["topic"] not in asked_topics
    )
    session["asked_followups"] = asked_topics[-20:]
    if analysis.get("products"):
        displayed_products = session.get("displayed_products") or []
        displayed_products.extend([
            {
                "name": product["name"],
                "type": product.get("type", ""),
                "url": product.get("url", ""),
                "image": product.get("image", ""),
            }
            for product in analysis["products"]
        ])
        unique_products = {}
        for product in displayed_products:
            unique_products[
                (_normalize_product_reference(product["name"]), product.get("type", ""))
            ] = product
        session["displayed_products"] = list(unique_products.values())[-30:]
    analysis = _add_groq_response(analysis, _get_chat_history())
    _append_message("bot", analysis.get("bot_message", ""))


@app.route('/', methods=['GET'])
def index():
    # Optional reset clears the multi-turn context
    if request.args.get('reset'):
        session.pop('chat_history', None)
        session.pop('user_name', None)
        session.pop('stage', None)
        session.pop('symptom_history', None)
        session.pop('asked_followups', None)
        session.pop('symptom_context', None)
        session.pop('patient_context', None)
        session.pop('displayed_products', None)
        session.pop('pending_medicine_intent', None)
        session.pop('pending_medicine_product', None)
        session.pop('awaiting_medicine_age', None)
        session.pop('awaiting_medicine_product', None)
        session.pop('awaiting_patient_field', None)

    _ensure_welcome_in_history()

    # Used by the UI as a fallback in case chat history is empty for any reason.
    welcome_message = _format_welcome()

    # Keep GET flow working (fallback if JS is disabled)
    query = (request.args.get('query', '') or '').strip()
    if query:
        _process_user_turn(query)

    return render_template('index.html', chat_history=_get_chat_history(), welcome_message=welcome_message)


@app.route('/chat', methods=['POST'])
def chat():
    payload = request.get_json(silent=True) or {}
    message = (payload.get('message') or '').strip()
    if not message:
        return jsonify({'ok': False, 'error': 'empty_message'}), 400

    _ensure_welcome_in_history()
    _process_user_turn(message)
    return jsonify({'ok': True, 'messages': _get_chat_history()})


def _benchmark_instrumentation_enabled() -> bool:
    return os.getenv('ANNA_BENCHMARK_INSTRUMENTATION', '0').strip().lower() in {'1', 'true', 'yes'}


@app.route('/healthz', methods=['GET'])
def healthz():
    """Liveness probe. Reports which worker process answered (for load-balancing checks)."""
    body = {'ok': True, 'worker_pid': os.getpid()}
    if _benchmark_instrumentation_enabled():
        body['groq'] = groq_stats()
    return jsonify(body)


@app.before_request
def _start_request_timer():
    g.request_started = time.perf_counter()


@app.after_request
def _add_server_timing(response):
    # Minimal, opt-in instrumentation used by the benchmark suite to separate
    # application time from (real or simulated) Groq waiting time.
    if _benchmark_instrumentation_enabled() and 'request_started' in g:
        total_ms = (time.perf_counter() - g.request_started) * 1000
        groq_ms = g.get('groq_seconds', 0.0) * 1000
        response.headers['Server-Timing'] = (
            f"app;dur={total_ms - groq_ms:.2f}, groq;dur={groq_ms:.2f}, total;dur={total_ms:.2f}"
        )
        response.headers['X-Worker-Pid'] = str(os.getpid())
    return response


@app.errorhandler(Exception)
def _handle_unexpected_error(error):
    if isinstance(error, HTTPException):
        return error
    app.logger.exception("Unhandled error while processing %s", request.path)
    # Do not persist a half-applied turn: leaving the session unmodified means
    # no Set-Cookie is sent and the browser keeps its last consistent state.
    session.modified = False
    if request.path == '/chat':
        return jsonify({'ok': False, 'error': 'internal_error'}), 500
    return "Internal Server Error", 500


if __name__ == '__main__':
    # Run without the debug reloader to avoid repeated heavy imports during development
    app.run(debug=False, use_reloader=False, host='0.0.0.0', port=5000)
