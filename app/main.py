from flask import Flask, g, has_request_context, render_template, request, session, jsonify
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix
from dotenv import load_dotenv
from markupsafe import Markup
import copy
import hashlib
import html as _html_lib
import json
import os
import re
import threading
from app import ROOT_DIR
import time
from app.ai.groq_responder import (
    generate_conversational_response,
    get_stats as groq_stats,
    is_enabled as groq_is_enabled,
)
from app.conversation.symptom_analyzer import (
    analyze_conversation as analyze_structured_conversation,
    analyze_symptoms as analyze_structured_symptoms,
)
from app.clinical.medicine_retriever import MedicineRetriever
from app.clinical.medicine_context import (
    classify_medicine_intent,
    is_possible_overdose,
)
from app.conversation import health_info
from app.conversation import symptom_tracker
from app.clinical import clinical_knowledge
from app.clinical import condition_medicines
from app.clinical import consultation
from app.clinical import consultation_report
from app.clinical import everyday_care
from app.clinical import product_examples
from app.conversation import patient_profile
from app.clinical import warning_signs
from app.prescriptions import clinician_auth
from app.ai.groq_responder import generate_educational_answer
from app.ai import ai_reasoning, emergency_model, photo, reply_source, scenario_style, symptom_model
from app.server import privacy
from app.server.rate_limit import RateLimiter
from app.conversation.intent_classifier import (
    fix_pain_typos,
    EMERGENCY, FOLLOW_UP, GENERAL_INFO, GREETING, INTRODUCTION, MEDICINE_INFO, PAST_SYMPTOM,
    SMALL_TALK, SYMPTOM_REPORT, THIRD_PARTY, UNCLEAR,
    classify as classify_intent,
    starts_with_salam,
    topic_for_symptom,
    urdu_duration,
    urdu_short_answer,
)

_BASE_DIR = ROOT_DIR
load_dotenv(os.path.join(_BASE_DIR, '.env'))
_DATA_DIR = os.path.join(_BASE_DIR, 'data')
_MEDICINES_PATH = os.path.join(_DATA_DIR, 'medicines.json')

_BOT_NAME = "Anna Balla"

MEDICINE_SELECTION_MESSAGE = (
    "Tell me what symptoms you're experiencing and when they started. I'll check the matching care "
    "guidance and ask the safety questions needed before showing non-prescription medicine options. A "
    "pharmacist or doctor can confirm what's suitable; if you're under 18, involve a parent or guardian."
)
MEDICINE_PLAN_PENDING_MESSAGE = (
    "I'll do the quick safety checks first, then show you non-prescription medicine options with photos. A "
    "pharmacist or doctor can confirm what's suitable for you."
)
UNDER_18_NOTE = " If you're under 18, involve a parent or guardian."
NO_PROTOCOL_DOSE_NOTE = (
    "No qualified clinician has authorized a dosing protocol in this system, so I won't state a dose, "
    "frequency or duration for you."
)
PERSONAL_DOSE_MESSAGE = (
    "I can’t give a personal dose. If you’re asking about a specific product, please share its "
    "exact name, strength, and form from the package and I can show what its catalogue record "
    "lists. A doctor or pharmacist can advise on the right dose for you; for a minor, a parent "
    "or guardian should check with them."
)

# Define absolute paths for templates and static files
template_dir = os.path.join(_BASE_DIR, 'templates')
static_dir = os.path.join(_BASE_DIR, 'static')

# Initialize Flask app with specified template and static folders
app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
_IMAGE_UPLOAD_LIMIT = 5 * 1024 * 1024
app.config["MAX_CONTENT_LENGTH"] = _IMAGE_UPLOAD_LIMIT

# The conversation lives in an encrypted cookie, so no health data is stored on the server.
app.secret_key = privacy.session_secret()
app.session_interface = privacy.EncryptedSessionInterface()
_DEPLOYED = bool(os.environ.get("VERCEL")) or os.environ.get("ANNA_BEHIND_PROXY", "") == "1"
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_SECURE=_DEPLOYED)
if _DEPLOYED:
    # One trusted proxy in front (Vercel, nginx): use the client address and scheme it reports.
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)

# The NLTK text preprocessor is not used by any active route. Importing NLTK costs seconds and memory in
# every worker, so it is created on first use only (thread-safe, once per process).
_LAZY_LOCK = threading.Lock()
_LAZY_RESOURCES = {}


def _build_preprocessor():
    from app.conversation.preprocessing import TextPreprocessor
    return TextPreprocessor()


_LAZY_FACTORIES = {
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


def get_preprocessor():
    return _get_lazy_resource("preprocessor")


def __getattr__(name):
    # PEP 562: keeps `app.main.preprocessor` working.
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
# Brand names usable for medicine-intent detection: drop anything that is also a
# health topic, symptom or common word so "relief" or "cough" never look like a brand.
_COMMON_WORDS = {
    "relief", "strong", "extra", "advanced", "forte", "nasal", "baby", "kids", "junior",
    "adult", "adults", "daily", "night", "plus", "max", "ultra", "super", "fast", "rapid",
    "original", "classic", "family", "health", "healthy", "care", "first", "aid", "allergy",
    "sleep", "cough", "throat", "stomach", "digestive", "multi", "immune", "omega", "calcium",
    "iron", "zinc", "magnesium", "protein", "skin", "hair", "oral", "eye", "ear", "drops",
    "cream", "lotion", "spray", "capsules", "capsule", "sachet", "sachets", "powder", "liquid",
    "suspension", "solution", "infant", "infants", "toddler", "sugar", "honey", "lemon",
    "orange", "cherry", "mint", "fresh", "clear", "gentle", "sensitive", "control", "balance",
}
_CATALOG_BRAND_TOKENS_FOR_INTENT = frozenset(
    token for token in _CATALOG_BRAND_TOKENS
    if token not in _COMMON_WORDS and not health_info.find_mentions(token)
)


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


_CONVERSATION_KEYS = (
    "everyday_shown", "info_topic", "pending_clarification", "conversation_mode", "symptom_topic", "last_intent",
    "symptom_record", "consultation", "open_consult", "ai_reasoning_trace",
)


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
        for key in _CONVERSATION_KEYS:
            session.pop(key, None)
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


def _append_message(role: str, text: str, card: str | None = None, photo_reply: bool = False):
    history = _get_chat_history()
    entry = {'role': role, 'text': text}
    if role == 'bot':
        entry['src'] = reply_source.code(photo_reply)      # which model, or why the local templates
    if card:
        # Consultation cards are rendered from the structured state when the
        # history is sent (see _rendered_history), which keeps the signed
        # session cookie small.
        entry['card'] = card
    history.append(entry)
    _set_chat_history(history)
    return history


_CARD_SLOT = "<!--consultation-card-->"
_AI_CACHE_KEEP = ("validated", "invalid")


def _cached_ai(name: str, inputs, compute):
    """The card is re-rendered whenever the chat is shown, so each Groq result is kept per input and
    reused: one call per change in the patient's facts, not one per page load. Only validated and
    invalid results are kept; an unavailable Groq is tried again next time."""
    key = hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    cache = (g.get("ai_cache") or {}) if has_request_context() else {}
    if key in cache:
        return cache[key]
    stored = _AI_RESULTS.get(key)
    if stored is not None:
        return stored
    result = compute()
    if result.get("status") in _AI_CACHE_KEEP:
        _AI_RESULTS[key] = result
        while len(_AI_RESULTS) > 500:
            _AI_RESULTS.pop(next(iter(_AI_RESULTS)))
    if has_request_context():
        g.ai_cache = {**cache, key: result}
    return result


# Per-process cache (a serverless instance keeps it while warm). Not in the session cookie, which
# browsers cap at 4 KB.
_AI_RESULTS: dict = {}


def _render_consultation_card(kind: str) -> str:
    cons = _consultation()
    record = _symptom_record()
    if not record["symptoms"]:
        return ""
    assessment = consultation.assess(cons, record, preliminary=(kind == "preliminary"))
    context = session.get("symptom_context") or {}
    signals = list(context.get("emergency_signals") or []) + list(context.get("suspected_emergency_signals") or [])
    plan = consultation.plan(cons, assessment, record, signals)
    deterministic_action = consultation.next_action_level(assessment, plan)
    if assessment.get("emergency"):
        ai_review = ai_reasoning.fallback_result("possible_condition_assessment",
                                                 "Emergency: urgent advice only", "not_called")
    else:
        facts = consultation.reasoning_facts(cons, record)
        evidence = {
            "approved_patterns": assessment.get("patterns") or [],
            "medicines": [med["name"] for med in plan.get("medicines") or []],
            "deterministic_next_action": deterministic_action,
        }
        ai_review = _cached_ai("assessment", (facts, evidence), lambda: ai_reasoning.assess_possible_conditions(
            patient_context={"facts": facts, **consultation.snapshot(cons, record)}, clinical_evidence=evidence))
        uncovered = [record["symptoms"][k]["label"] for k in symptom_tracker.active_symptoms(record)]
        if not assessment.get("patterns") and uncovered:
            assessment["ai_uncovered"] = _cached_ai(
                "uncovered", (uncovered, facts), lambda: ai_reasoning.explain_uncovered_symptoms(
                    uncovered, facts, banned_words=_CATALOG_BRAND_TOKENS_FOR_INTENT))
    assessment["ai_assessment"] = reply_source.credit(ai_review)
    reply_source.credit(assessment.get("ai_uncovered"))
    if not assessment.get("emergency"):
        assessment["model_matches"] = symptom_model.possibilities(
            _patient_words(), symptom_model.answers_from(record, cons.get("learned")))
    assessment["deterministic_next_action"] = deterministic_action
    _add_physician_medicines(cons, record, assessment, plan)
    trace = session.get("ai_reasoning_trace") or {}
    trace["assessment"] = ai_review.get("status")
    trace["assessment_outcome"] = ai_review.get("groq_outcome")
    trace["assessment_reason"] = ai_review.get("fallback_reason")
    session["ai_reasoning_trace"] = trace
    rx_form = None
    if kind == "final" and (plan.get("rx") or {}).get("eligible"):
        rx_form = {"action": "/prescriptions/draft", "csrf": clinician_auth.csrf_token(session)}
    return consultation_report.render(cons, assessment, plan, session.get("user_name"), rx_form=rx_form)


def _add_physician_medicines(cons, record, assessment, plan) -> None:
    """Every possible condition gets medicine information with product photos: the reviewed protocol's
    medicines where one exists, otherwise the medicines the AI model names for the possible conditions,
    each passed through the safety checks (consultation.add_ai_medicines)."""
    consultation.fill_product_examples(plan)
    if plan.get("emergency") or assessment.get("emergency"):
        return
    pattern_ids = [p["id"] for p in assessment["patterns"]]
    told = f"{' '.join(session.get('symptom_history') or [])}. " + ", ".join(
        record["symptoms"][k]["label"] for k in symptom_tracker.active_symptoms(record))
    # The medicine for the illness itself. Without it almost every card showed paracetamol and ibuprofen.
    consultation.add_guide_medicines(plan, condition_medicines.find(told), cons["profile"], pattern_ids, told)
    if plan.get("medicines"):
        return
    facts = consultation.reasoning_facts(cons, record)
    conditions = [p["label"] for p in assessment.get("patterns") or []]
    if not conditions:
        uncovered = [record["symptoms"][k]["label"] for k in symptom_tracker.active_symptoms(record)]
        if not uncovered:
            return
        explained = assessment.get("ai_uncovered") or _cached_ai(
            "uncovered", (uncovered, facts), lambda: ai_reasoning.explain_uncovered_symptoms(
                uncovered, facts, banned_words=_CATALOG_BRAND_TOKENS_FOR_INTENT))
        conditions = [c["name"] for c in explained.get("possible_causes") or []][:3] or uncovered
    suggestions = _cached_ai("medicines", (conditions, facts),
                             lambda: ai_reasoning.suggest_medicines(
                                 conditions, facts, with_photos=product_examples.medicines_with_photos()))
    consultation.add_ai_medicines(plan, suggestions, cons["profile"], pattern_ids, told=told)
    if not plan.get("medicines"):          # the AI model is off or at its limit: go by the names of the possible conditions
        consultation.add_guide_medicines(plan, condition_medicines.find("; ".join(conditions)), cons["profile"], pattern_ids, told)
    if plan.get("medicines"):
        reply_source.credit(suggestions)
    trace = session.get("ai_reasoning_trace") or {}
    trace["medicine_suggestions"] = suggestions.get("status")
    trace["medicine_suggestions_outcome"] = suggestions.get("groq_outcome")
    session["ai_reasoning_trace"] = trace


def _render_consultation_medicine_information() -> str:
    cons = _consultation()
    record = _symptom_record()
    assessment = consultation.assess(cons, record)
    context = session.get("symptom_context") or {}
    signals = list(context.get("emergency_signals") or []) + list(context.get("suspected_emergency_signals") or [])
    plan = consultation.plan(cons, assessment, record, signals)
    _add_physician_medicines(cons, record, assessment, plan)
    return consultation_report.render_medicine_information(cons["profile"], plan)


def _rendered_history() -> list[dict]:
    """Chat history with the latest consultation card expanded."""
    history = _get_chat_history()
    last_card = max((i for i, m in enumerate(history) if m.get('card')), default=None)
    rendered = []
    for index, message in enumerate(history):
        source = message.get('src')
        if not message.get('card'):
            rendered.append({'role': message['role'], 'text': message['text'],
                             'source': reply_source.describe(source)})
            continue
        if index == last_card:
            reply_source.take_writers()
            card_html = _render_consultation_card(message['card'])
            source = reply_source.with_card(source, reply_source.take_writers())
        else:
            card_html = ('<p class="info-note">An updated consultation summary appears later in '
                         'this conversation.</p>')
        rendered.append({'role': message['role'], 'text': message['text'].replace(_CARD_SLOT, card_html),
                         'source': reply_source.describe(source)})
    return rendered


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
        reply_source.credit_current()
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

    # Symptom reports never retrieve catalogue products: matching products to
    # symptoms would present them as treatments. The catalogue is only used when
    # the user names a specific product and asks about its recorded information.
    products = []
    cards = ""
    follow_ups = _follow_up_questions(structured, asked_topics)
    fallback = _fallback_conversation(structured, follow_ups, user_name)
    safe_html = f"<div>{_html_escape(fallback)}</div>"
    if safety_instruction:
        safe_html += f"<div style=\"margin-top:.5rem;\">{_html_escape(safety_instruction)}</div>"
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

    full_name_match = bool(identities)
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

    if identities and full_name_match:
        longest_name = max(len(key[0]) for key in identities)
        identities = {key: value for key, value in identities.items() if len(key[0]) == longest_name}
        return next(iter(identities.values())) if len(identities) == 1 else None
    if identities:
        # A bare brand ("Panadol") names several products (tablets, drops, night
        # formulations with other ingredients): never pick one silently.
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
        if _usage_conflicts_with_formulation(record, result["usage"]):
            return (
                f"I won't show the catalogue's usage text for {str(record.get('name') or 'this product')}. "
                "It is a generic adult entry that does not match this children's or infant formulation, "
                "so it could lead to a wrong dose. Please follow the package leaflet, and ask a doctor or "
                "pharmacist about the right amount for the child's age and weight. A parent or guardian "
                "should always check this with them."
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


_PAEDIATRIC_PRODUCT = re.compile(r"\b(?:child(?:ren)?'?s?|infants?|baby|babies|kids?|paediatric|pediatric|"
                                 r"drops?|junior|6 ?plus)\b", re.IGNORECASE)
_ADULT_MG_USAGE = re.compile(r"\b\d+(?:-\d+)?\s*mg\b", re.IGNORECASE)


def _usage_conflicts_with_formulation(record: dict, usage: str) -> bool:
    """Catalogue usage is templated (50 distinct strings for 3,245 products): an
    adult milligram dose attached to a children's or infant product is withheld."""
    name = f"{record.get('name') or ''} {record.get('@type') or ''}"
    return bool(_PAEDIATRIC_PRODUCT.search(name) and _ADULT_MG_USAGE.search(usage or ""))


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
            # Medicine selection is never automated: no catalogue search, no cards.
            session.pop("pending_medicine_intent", None)
            session.pop("pending_medicine_product", None)
            return MEDICINE_SELECTION_MESSAGE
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
        if session.get("displayed_products"):
            return (
                "Which one of the displayed products do you mean? Please share its exact "
                "name, strength, and form from the package."
            )
        return PERSONAL_DOSE_MESSAGE

    session.pop("awaiting_medicine_product", None)
    session.pop("awaiting_patient_field", None)
    session.pop("awaiting_medicine_age", None)
    reply = _answer_medicine_question(intent, product)
    if not session.get("awaiting_medicine_product"):
        session.pop("pending_medicine_intent", None)
        session.pop("pending_medicine_product", None)
    return reply


def _personal_medicine_warnings(message: str) -> list[str]:
    """Patient-specific warnings for medicines named in ``message``.

    Uses only the consultation's structured profile and data/clinical: medicines
    already taken (duplicate active ingredients), reported allergies, conditions,
    regular medicines and pattern cautions (e.g. NSAIDs while dengue is possible).
    """
    if not session.get("consultation"):
        return []
    cons = _consultation()
    record = _symptom_record()
    profile = cons["profile"]
    pattern_ids = [p["id"] for p in consultation.assess(cons, record)["patterns"]] if record["symptoms"] else []
    warnings = []
    for med in clinical_knowledge.find_medicines(message):
        for ingredient in med["ingredients"]:
            review = clinical_knowledge.check_ingredient(ingredient, profile, pattern_ids)
            if review["status"] == "option":
                continue
            for note in review["notes"]:
                if note.startswith("Your allergy status is not confirmed"):
                    continue
                if review["status"] == "already_taken" and note.startswith("You have already taken") \
                        and med["name"] not in review["taken_as"]:
                    note = (f"{med['name']} contains {clinical_knowledge.short_name(ingredient).lower()}, and "
                            f"you have already taken {', '.join(review['taken_as'])}, which contains it too. "
                            "Taking both can add up to a double dose; check with a pharmacist first.")
                warnings.append(note)
    return list(dict.fromkeys(warnings))


def _with_personal_warnings(message: str, html: str) -> str:
    warnings = _personal_medicine_warnings(message)
    if not warnings:
        return html
    notes = "".join(f"<p class=\"consult-note\">{_html_escape(w)}</p>" for w in warnings)
    return notes + html


def _append_medicine_reply(medicine_response, message: str | None = None):
    if isinstance(medicine_response, Markup):
        html = str(medicine_response)
    else:
        html = f"<div>{_html_escape(medicine_response)}</div>"
    if message:
        html = _with_personal_warnings(message, html)
    _append_message("bot", html)


def _medicine_followup_pending(message: str) -> bool:
    return bool(
        (session.get("awaiting_medicine_age") or session.get("awaiting_medicine_product"))
        and session.get("pending_medicine_intent")
        and _medicine_followup_matches(message)
    )


def _symptom_record() -> dict:
    return symptom_tracker.ensure_record(session.get("symptom_record"))


def _intent_context() -> dict:
    return {
        "last_topic": session.get("info_topic"),
        "symptom_active": symptom_tracker.is_active(_symptom_record()),
        "symptom_topic": session.get("symptom_topic"),
        "pending": session.get("pending_clarification"),
        "known_name": session.get("user_name"),
        "products_displayed": bool(session.get("displayed_products")),
    }


_URGENT_YES = re.compile(r"(?:yes|yeah|yep|haan?|ji)\b", re.IGNORECASE)
_URGENT_NO = re.compile(r"(?:no|nope|nah|not (?:now|really|urgent)|no,? (?:it is|it's|its) not|no, none of those|"
                        r"no,? not (?:now|really|urgent))", re.IGNORECASE)
_CALL_NOW = ("<p><strong>Please call your local emergency number now</strong> (1122 in Punjab and KP, 115 Edhi "
             "anywhere in Pakistan), or go to the nearest emergency department.</p>"
             "<p>Do not wait for more advice here. Stay with the person, and do not give food, drink or medicine "
             "unless the emergency service tells you to.</p>")


def _ask_if_urgent(message: str, result) -> bool:
    """The trained emergency detector, behind the phrase rules: when a message they did not recognise resembles an
    emergency, say so and ask. It never blocks the chat: "no" continues with what the patient first wrote."""
    if result.intent in (EMERGENCY, GREETING, SMALL_TALK) or not emergency_model.looks_urgent(message):
        return False
    session["urgent_check"] = g.get("original_message", message)[:500]
    _bot_html("<p><strong>This could be an emergency.</strong> If it is happening now, call your local emergency "
              "number (1122 or 115 in Pakistan) or go to the nearest emergency department. Do not wait for my answer.</p>"
              "<p>Is it happening now? If not, reply <strong>no</strong> and I will help you with it.</p>")
    return True


def _process_user_turn(message: str):
    """Route one user turn by intent (see app/conversation/intent_classifier.py).

    Order matters for safety:
      1. Overdose and in-progress medicine questions -> existing medicine handler.
      2. Emergency signals -> local emergency reply (never Groq).
      3. Messages the rules do not know but the trained detector finds urgent -> ask whether it is an emergency.
      4. Everything else by intent; only personal symptom reports enter the
         symptom-analysis pipeline, so questions and other people's symptoms
         no longer become "your" symptoms.
    """
    _append_message("user", message)
    message = fix_pain_typos(message)      # the chat still shows what the patient typed
    g.original_message = message           # the AI replies in the language the patient really used
    message = urdu_duration(urdu_short_answer(message))
    pending = session.pop("pending_clarification", None)
    checked = session.pop("urgent_check", None)
    if checked and _URGENT_YES.match(message.strip()):
        _bot_html(_CALL_NOW)
        return
    if checked and _URGENT_NO.fullmatch(message.strip(" .!")):
        message = g.original_message = checked      # not urgent: answer what they first wrote, without asking again

    if not is_possible_overdose(message) and not _requires_local_emergency_response(
            analyze_structured_symptoms(message)) and _reply_with_pictures(message):
        return

    about_shown = _asks_about_shown_products(message)
    if is_possible_overdose(message) or (not about_shown and _medicine_followup_pending(message)):
        _append_medicine_reply(_handle_medicine_question(message),
                               None if is_possible_overdose(message) else message)
        return

    context = _intent_context()
    context["pending"] = pending
    result = classify_intent(message, context, extra_medicine_names=_CATALOG_BRAND_TOKENS_FOR_INTENT)
    if result.name and result.intent in (INTRODUCTION, SYMPTOM_REPORT, GREETING):
        session["user_name"] = result.name

    if not checked and _ask_if_urgent(message, result):
        return
    if about_shown and result.intent != EMERGENCY:
        if not (session.get("open_consult") and _groq_open_reply(message, result)):
            _reply_about_shown_products(message)
        return
    if _reply_everyday_care(message, result):
        return

    intent = _route_with_symptom_context(message, result)
    open_consult = session.get("open_consult") and not symptom_tracker.is_active(_symptom_record())
    if open_consult and intent == SYMPTOM_REPORT and set(result.symptoms or []) & _RULES_TAKE_OVER:
        session.pop("open_consult", None)      # a symptom the rules screen for danger: the rules take over
    elif open_consult and intent in (UNCLEAR, FOLLOW_UP, SMALL_TALK, PAST_SYMPTOM, GENERAL_INFO, SYMPTOM_REPORT):
        # Answers in a conversation Groq is leading ("2 days", "no", "what causes it?") stay with Groq,
        # which has the context; the rules could only answer them out of context.
        session["last_intent"] = "open_reply"
        if not _groq_open_reply(message, result):
            reason = ("the Groq models have reached their limit" if reply_source.limit_reached()
                      else "the AI model could not answer just now (it may be busy)")
            state = session["open_consult"]
            waiting = not state.get("medicines_shown") and (state.get("wants_medicine") or condition_medicines.find(
                " ".join(h["text"] for h in _recent_exchange() if h["from"] == "patient")))
            cards = _open_consult_medicines(message) if waiting or _asks_for_medicine(message) else ""
            if cards:
                session["open_consult"] = {**session["open_consult"], "medicines_shown": True}
                if not _asks_for_medicine(message):
                    session.pop("open_consult", None)
                    cards = (f"<p>Sorry, {reason}. Meanwhile, this is what is usually considered for what you described. "
                             f"If it gets worse or you feel very unwell, please see a doctor.</p>{cards}")
                _bot_html(cards)
                return
            if _everyday_follow_up(message):
                return
            # Groq failed mid-conversation: say so, rather than let the rules answer out of context.
            session.pop("open_consult", None)
            _bot_html(f"<p>Sorry, {reason}. Please send that "
                      "again in a minute. For a problem like this, a pharmacist or doctor can also advise you, "
                      "and if it gets worse or you feel very unwell, please seek medical care.</p>")
        return
    session["last_intent"] = intent
    handler = _INTENT_HANDLERS.get(intent, _reply_unclear)
    handler(message, result, pending)


# Intents that keep their own handler even during a symptom conversation, unless
# the message also carries new information about the user's own symptoms.
_CONTEXT_SENSITIVE_INTENTS = {FOLLOW_UP, PAST_SYMPTOM, UNCLEAR, SMALL_TALK, MEDICINE_INFO}


_MOSQUITOES = re.compile(r"\b(?:mosquito(?:e?s)?|machh?ar)\b", re.IGNORECASE)
_NO_MOSQUITOES = re.compile(r"\b(?:no|not any|without|nahi|never)\b[^.]{0,20}(?:mosquito|machh?ar)", re.IGNORECASE)


def _route_with_symptom_context(message: str, result) -> str:
    """Decide whether this turn belongs to the ongoing symptom conversation.

    The classifier sees one message; the symptom record knows the conversation.
    While symptoms are being discussed, a message that updates the record
    ("getting worse", "also my throat", "not anymore", "no") is a symptom turn
    even when its wording looks like a question or a past-tense statement.
    Emergencies, educational questions, other people's symptoms, greetings and
    introductions keep their own routes.
    """
    if result.intent in (EMERGENCY, SYMPTOM_REPORT):
        return result.intent
    record = _symptom_record()
    cons = _consultation()
    text = result.normalized or (message or "").lower()
    if result.subject != "third_party":
        # Answers to the consultation's own questions ("25", "no", "Panadol",
        # "penicillin"), volunteered facts ("I took Panadol", "I'm allergic to
        # sulfa") and requests for the assessment stay in the consultation.
        if consultation.answers_pending(cons, record, text, message):
            return SYMPTOM_REPORT
        if consultation.carries_profile_facts(cons, text, message) and not (
                result.intent == MEDICINE_INFO and patient_profile.is_question(text)):
            return SYMPTOM_REPORT
        if symptom_tracker.active_symptoms(record) and (
                consultation.wants_assessment(text)
                or (consultation.wants_plan(text) and not result.medicine
                    and "medicine named" not in result.reasons)):
            return SYMPTOM_REPORT
    if result.intent == MEDICINE_INFO and not result.medicine and "medicine named" not in result.reasons:
        # "I'm suffering from flu since last night. What medicine should I take?"
        # reports symptoms AND asks about medicine: record the symptoms, then answer
        # the medicine part with the standard safe guidance.
        reported = symptom_tracker.parse(result.normalized, record).mentions
        if any(mention.status in ("present", "possible") for mention in reported):
            return SYMPTOM_REPORT
    if not symptom_tracker.is_active(record) or result.intent not in _CONTEXT_SENSITIVE_INTENTS:
        return result.intent
    if result.intent == MEDICINE_INFO and (result.medicine or "medicine named" in result.reasons):
        return result.intent            # "tell me about paracetamol" stays an information request
    asks_info = result.intent == FOLLOW_UP and result.follow_up_kind == "info"
    updates = symptom_tracker.parse(result.normalized, record, question=asks_info)
    if asks_info and not (updates.mentions or updates.progression or updates.onset or updates.severity
                          or updates.still or updates.resolved):
        return result.intent            # "what causes it?" -> educational follow-up
    if result.intent == SMALL_TALK and not (record.get("pending") and (updates.yes or updates.no)):
        return result.intent            # "thanks", "bye"
    if updates.meaningful:
        return SYMPTOM_REPORT
    if result.intent == UNCLEAR and result.subject != "third_party" and (
            _MOSQUITOES.search(result.normalized or "") or ai_reasoning.physician_mode()):
        return SYMPTOM_REPORT          # something about their situation: the AI physician has the context
    return result.intent


def _bot_html(html: str):
    _append_message("bot", f"<div class=\"answer\">{html}</div>")


def _first_name() -> str | None:
    name = session.get("user_name")
    return name.split()[0] if name else None


def _reply_greeting(message, result, pending):
    session["stage"] = "awaiting_symptoms"
    name = _first_name()
    if starts_with_salam(message):
        _append_message("bot", _html_escape(
            "Wa Alaikum Assalam" + (f", {name}" if name else "") + ". Welcome. Please tell me what health "
            "problems you're experiencing. You can explain everything together; I'll listen first and "
            "then ask a few questions."))
        return
    if name:
        _append_message("bot", f"Hello again, {_html_escape(name)}! How can I help you today?")
    else:
        _append_message("bot", "Hello, welcome. Please tell me what health problems you're experiencing. "
                               "You can explain everything together; I'll listen first and then ask a few "
                               "questions.")


def _reply_introduction(message, result, pending):
    if result.name:
        name = _html_escape(result.name.split()[0])
        _append_message("bot", f"Nice to meet you, {name}! How can I help you today?")
    elif re.search(r"\bnew\b|first time", result.normalized):
        _bot_html(
            "<p>Welcome! I'm Anna Balla, a medical information assistant.</p>"
            "<p>I can explain health topics, help you describe how you're feeling, or share general "
            "medicine information. What would you like to do?</p>"
        )
    else:
        _append_message("bot", "Nice to meet you too! How can I help you today?")


_SMALL_TALK_REPLIES = {
    "thanks": "You're welcome! Is there anything else I can help you with?",
    "bye": "Take care! If anything changes or you have more questions, I'm here.",
    "how_are_you": "I'm doing well, thank you for asking! How are you feeling today?",
    "who_are_you": ("I'm Anna Balla, a medical information assistant. I can explain health topics, "
                    "help you describe symptoms, and share general medicine information. "
                    "I'm not a doctor and can't diagnose."),
    "capabilities": ("I can explain health conditions and symptoms, help you describe how you're "
                     "feeling and point out warning signs, and share general medicine information "
                     "from my catalogue. What would you like to start with?"),
    "ack": "Okay! Let me know if there's anything else you'd like to ask.",
}


def _reply_small_talk(message, result, pending):
    _append_message("bot", _html_escape(_SMALL_TALK_REPLIES.get(result.small_talk_kind,
                                                                 _SMALL_TALK_REPLIES["ack"])))


def _reply_emergency(message, result, pending):
    if result.subject == "third_party":
        # Someone else's emergency: urgent local guidance, not stored as the user's symptoms.
        who = f"your {result.relation}" if result.relation else "them"
        signals = _natural_list(result.symptoms) or "these symptoms"
        _bot_html(
            f"<p>What you describe for {_html_escape(who)} — {_html_escape(signals)} — can be a "
            "medical emergency.</p>"
            "<p><strong>Please call your local emergency number or get them to emergency care "
            "now.</strong> Stay with them while you wait for help.</p>"
        )
        return
    _run_symptom_turn(message, result, pending)


def _reply_symptom_report(message, result, pending):
    _run_symptom_turn(message, result, pending)


def _reply_general_info(message, result, pending):
    if result.topic:
        session["info_topic"] = result.topic
        if result.aspect == "relation" and result.second_topic:
            html = health_info.answer_relation(result.topic, result.second_topic)
        else:
            html = health_info.answer_topic(result.topic, result.aspect)
        if result.emergency_note or health_info.emergency_topic(result.topic):
            html += health_info.EMERGENCY_NOTE
        _bot_html(html)
        return
    _answer_unknown_health_question(message, result)


def _answer_unknown_health_question(message, result):
    answer = generate_educational_answer(message, _get_chat_history()[:-1])
    if answer and _is_safe_educational_answer(answer):
        reply_source.credit_current()
        html = f"<p>{_html_escape(answer)}</p>" + health_info._note()
        if result.emergency_note:
            html += health_info.EMERGENCY_NOTE
        _bot_html(html)
        return
    _bot_html(
        "<p>I don't have reliable general information on that yet.</p>"
        "<p>I can explain common topics such as fever, headaches, colds and flu, allergies, "
        "diabetes, blood pressure, dehydration or healthy habits — or help you describe how "
        "you're feeling. A doctor or pharmacist can answer more specific questions.</p>"
    )


def _is_safe_educational_answer(answer: str) -> bool:
    lowered = answer.lower()
    return not re.search(
        r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|μg|g|ml|millilit(?:er|re)s?|tablets?|capsules?|puffs?)\b"
        r"|\byou (?:have|probably have|likely have|may have|might have)\b"
        r"|\b(?:take|stop taking|start taking)\s+(?:\w+\s+){0,2}(?:mg|tablets?|capsules?|dose)\b",
        lowered,
    ) and not (set(re.findall(r"[a-z]+", lowered)) & _CATALOG_BRAND_TOKENS)


def _reply_follow_up(message, result, pending):
    if result.follow_up_kind == "clarification":
        if pending and pending.get("type") == "past":
            _append_message("bot", "I'm glad it has gone away. If it comes back or anything new "
                                   "starts, let me know. Is there anything else I can help with?")
            return
        if result.topic:
            session["info_topic"] = result.topic
            _bot_html(health_info.answer_topic(result.topic, "overview"))
            return
        _append_message("bot", "Okay! What would you like to know?")
        return
    if result.topic:
        session["info_topic"] = result.topic
        html = health_info.answer_topic(result.topic, result.aspect, follow_up=True)
        if result.emergency_note:
            html += health_info.EMERGENCY_NOTE
        _bot_html(html)
        return
    _reply_unclear(message, result, pending)


def _reply_third_party(message, result, pending):
    who = f"your {result.relation}" if result.relation else "they"
    lead = (f"I'm sorry {who} {'is' if result.relation else 'are'} not feeling well. "
            "I can't assess someone else from here, but I can share general information.")
    html = f"<p>{_html_escape(lead)}</p>"
    if result.topic:
        session["info_topic"] = result.topic
        html += health_info.answer_topic(result.topic, "summary")
    html += ("<p>If you're worried about how they're doing, a doctor or pharmacist can assess them. "
             "Would you like to know more, for example what causes it or what usually helps?</p>")
    _bot_html(html)


def _reply_past_symptom(message, result, pending):
    symptoms = result.symptoms or ([result.topic] if result.topic else [])
    described = _natural_list(symptoms) or "that"
    session["pending_clarification"] = {"type": "past", "symptoms": symptoms, "topic": result.topic}
    if result.topic:
        session["info_topic"] = result.topic
    _append_message("bot", _html_escape(
        f"Thanks for letting me know about the {described} you had. "
        "Are you still experiencing it now, or has it gone away?"
    ))


def _reply_medicine(message, result, pending):
    med_intent = classify_medicine_intent(message)
    prior_emergency = (session.get("symptom_context") or {}).get("emergency_signals")
    if result.medicine and med_intent in (None, "indication", "side_effects") \
            and _resolve_medicine_product(message) is None:
        if prior_emergency:
            _append_medicine_reply(
                "You mentioned a warning sign that needs urgent attention. Please call your "
                "local emergency number or seek emergency care now."
            )
            return
        aspect = "side_effects" if (result.aspect == "side_effects" or med_intent == "side_effects") \
            else "summary"
        # General information only: no catalogue search and no product cards.
        _bot_html(_with_personal_warnings(message, health_info.answer_medicine(result.medicine, aspect)))
        return

    reply = _handle_medicine_question(message)
    if reply is not None:
        if reply == PERSONAL_DOSE_MESSAGE:
            reply = f"{PERSONAL_DOSE_MESSAGE} {NO_PROTOCOL_DOSE_NOTE}"
        _append_medicine_reply(reply, message)
        return
    if result.medicine or "medicine named" in result.reasons:
        _bot_html(
            "<p>I don't have general information about that medicine. If you share its exact "
            "name, strength and form from the package, I can show what its catalogue record "
            "lists about its use or side effects. A pharmacist can tell you more.</p>"
        )
        return
    _reply_unclear(message, result, pending)


def _groq_symptom_rescue(message, result, pending) -> bool:
    """Ask Groq to read a message the rules could not classify.

    Only a validated reading that names symptoms from the allowed list (or possible warning signs) is
    used, and then the message goes through the normal symptom pipeline, where the rules still decide
    the questions, warnings and care plan. Returns True when the message was handled.
    """
    if result.subject == "third_party" or len((message or "").split()) < 3:
        return False
    known = [m.key for m in symptom_tracker.find_mentions(result.normalized or message.lower())
             if m.status == "present" and m.key in _RULES_TAKE_OVER | {"limb or joint pain"}]
    if known and result.subject == "self":
        # The symptom list knows "pain in my right hand", so the route must not depend on Groq's reading.
        result.intent, result.symptoms = SYMPTOM_REPORT, known
        result.reasons.append("the symptom list recognised the complaint")
        session["last_intent"] = SYMPTOM_REPORT
        _run_symptom_turn(message, result, pending)
        return True
    if not ai_reasoning.reasoning_available():
        return False
    understanding = ai_reasoning.understand_patient_message(
        message,
        deterministic_context={
            "parser_found_symptoms": [], "parser_intent": "unclear",
            "instruction": "The rules could not read this message. List a symptom only when the patient's main "
                           "complaint IS that allowed symptom. A problem of the eye, ear, tooth, mouth, skin, hair, "
                           "sleep, mood, periods or another body part not named in allowed_symptoms must return "
                           "empty lists (another assistant handles it), even if a word such as 'itchy' or 'pain' "
                           "appears."},
        conversation_history=session.get("symptom_history") or [],
    )
    symptoms = list(understanding.get("understood_symptoms") or [])
    if understanding.get("status") != "validated" or not (symptoms or understanding.get("warning_signals")):
        session["ai_reasoning_trace"] = {
            "patient_message_understanding": understanding.get("status"),
            "provider": understanding.get("provider"),
            "groq_outcome": understanding.get("groq_outcome"),
            "unclear_rescue": "no_symptoms_found",
        }
        return False
    g.prefetched_understanding = understanding
    result.intent = SYMPTOM_REPORT
    result.subject = "self"
    result.symptoms = symptoms
    result.reasons.append("Groq read symptoms the rules missed")
    session["last_intent"] = SYMPTOM_REPORT
    _run_symptom_turn(message, result, pending)
    trace = session.get("ai_reasoning_trace") or {}
    trace["unclear_rescue"] = "symptom_report"
    session["ai_reasoning_trace"] = trace
    return True


_OPEN_CONSULT_MAX_TURNS = 16
# In a conversation Groq is leading (e.g. about a red eye), details such as "itchy" stay with Groq,
# which has the context. These symptoms instead hand over to the rules, which screen them for danger
# signs (dengue, sepsis, dehydration, heart and lung problems). Emergencies always go to the rules first.
_RULES_TAKE_OVER = {"fever", "flu-like illness", "cough", "sore throat", "vomiting", "diarrhea",
                    "abdominal pain", "chest pain", "trouble breathing", "headache", "urinary burning",
                    "blood in stool", "dizziness"}
_URGENT_NOTE = ("Some of what you describe may need medical attention today. Please see a doctor today, and call "
                "your local emergency number (1122 in Pakistan) if it gets suddenly worse or you feel very unwell.")


def _plain_text(html_text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", html_text or "")
    return re.sub(r"\s+", " ", _html_lib.unescape(text)).strip()


_ASKS_FOR_MEDICINE = re.compile(
    r"\b(?:what|which|any|suggest|recommend|need|want|give|tell|kya|kaun\s?si|konsi)\b[^.!]{0,40}"
    r"\b(?:medicines?|medications?|tablets?|creams?|drops|syrup|treatments?|remed(?:y|ies)|dawa(?:i|ai)?)\b"
    r"|\bwhat (?:can|should|do|could) i (?:take|use|apply|put)\b", re.IGNORECASE)


_PICTURE = r"(?:images?|pictures?|photos?|pics?|tasveer|tasvir)"
_ASKS_FOR_PICTURE = re.compile(
    rf"\b(?:show|send|provide|give|share|display|want|need|can i see|let me see|dikha\w*|bhej\w*)\b[^.!]{{0,40}}\b{_PICTURE}\b"
    rf"|\b{_PICTURE}\b[^.!]{{0,30}}\b(?:dikha\w*|bhej\w*|please|plz|tubes?|medicines?|tablets?|creams?|gels?|drops|syrup|box|"
    r"pack|products?|dawa(?:i|ai)?)\b"
    rf"|\b(?:tube|medicine|tablet|cream|gel|drops|syrup|product|dawai|its|their) (?:ka |ki )?{_PICTURE}\b"
    rf"|\b{_PICTURE} of\b", re.IGNORECASE)
_OWN_PICTURE = re.compile(rf"\b(?:my|this|attached|uploaded|sent|took|taken)\b[^.!?]{{0,25}}\b{_PICTURE}\b"
                          rf"|\b{_PICTURE} (?:of|i) (?:my|me|sent|took|uploaded|attached)\b", re.IGNORECASE)


_SINCE = re.compile(r"\b(?:since|for|from|past|last)\b[^.!?]{0,20}\b(?:hours?|days?|weeks?|months?|years?|yesterday|night|morning)\b"
                    r"|^\W*(?:\d+|a|one|two|three|few|many) (?:hours?|days?|weeks?|months?|years?)\b", re.IGNORECASE)


def _everyday_follow_up(message: str) -> bool:
    """The next message after a direct answer, when the AI model cannot take it: the complaint again, "i want
    medicine" or "since 1 week". It gets the same products or the doctor's advice, not "I did not understand"."""
    shown = session.get("everyday_shown") or []
    entry = next((e for e in everyday_care.conditions() if shown and e["id"] == shown[-1]), None)
    if not entry:
        return False
    again = entry in everyday_care.find(message)
    if not (again or _wants_medicine(message) or (_SINCE.search(message) and len(message.split()) <= 8)):
        return False
    if _wants_medicine(message):
        cards, left_out = everyday_care.products_for(entry["products"], message, _consultation()["profile"])
        _bot_html("<p>These are the ones I would start with. A pharmacist can hand them to you without a prescription.</p>"
                  + consultation_report.render_everyday_products(cards) if cards else
                  f"<p>{_html_escape(' '.join(left_out) or entry['say'])}</p>")
        return True
    text = entry["long"] if entry.get("long") and everyday_care.lasts_long(message) else \
        "Thanks. Give the advice above a few days to work."
    _bot_html(f"<p>{_html_escape(text)} Please see a doctor if {_html_escape(entry['see_doctor'][0])}.</p>")
    return True


_USING_IT = re.compile(r"\b(?:it|them|these|this|those|that|one|both|isko|isay|inko|ye|yeh)\b", re.IGNORECASE)
_HOW_TO_USE = re.compile(r"\b(?:can|should|may|do|is|are|how|when|kab|kaise|kitn\w*|kya)\b[^.!?]*\b(?:take|taking|use|using|apply|"
                         r"drink|safe|le|loon|lena|lagana|khana)\b", re.IGNORECASE)


def _shown_entry() -> dict | None:
    """The minor complaint whose products were shown last, while the conversation is still about it."""
    shown = session.get("everyday_shown") or []
    if not shown or not (session.get("last_intent") == "everyday_care"
                         or (session.get("open_consult") or {}).get("medicines_shown") == "everyday"):
        return None
    return next((e for e in everyday_care.conditions() if e["id"] == shown[-1] and e["products"]), None)


def _asks_about_shown_products(message: str) -> bool:
    """"Can I take it at night?" right after a direct answer is about the products on the screen."""
    return bool(_shown_entry() and len(message.split()) <= 14 and _HOW_TO_USE.search(message)
                and (_USING_IT.search(message) or len(message.split()) <= 6)
                and not _requires_local_emergency_response(analyze_structured_symptoms(message)))


def _reply_about_shown_products(message: str) -> None:
    cards, left_out = everyday_care.products_for(_shown_entry()["products"], message, _consultation()["profile"])
    lines = []
    for card in cards:
        ask = " or ".join(x for x in (card["ask_first"], "you are pregnant" if card["pregnancy"] else None) if x)
        check = " ".join(card["notes"]) or (f"Ask a pharmacist first if {ask}." if ask else "")
        lines.append(f"<li><strong>{_html_escape(card['name'])}:</strong> {_html_escape(card['use'])} {_html_escape(check)}</li>")
    lines += [f"<li>{_html_escape(text)}</li>" for text in left_out]
    _bot_html("<p>For most adults these are fine to use as the package leaflet says. It tells you how much, how often and "
              "whether to take it with food. If you take other medicines every day, show a pharmacist both packs.</p>"
              f"<ul>{''.join(lines)}</ul>")


_ABOUT_ME = re.compile(r"\b(?:i|i'm|im|ive|i've|my|me|mujhe|mujhay|mera|meri|mere|hum|hamein)\b", re.IGNORECASE)
_ASKS_TO_LEARN = re.compile(r"^\W*(?:what|why|how|is|are|does|do|can|could|which|when|tell me|explain|define)\b|\bcaus(?:e|es)\b"
                            r"|\bwhy\b|\bside effects?\b", re.IGNORECASE)


def _reply_everyday_care(message: str, result) -> bool:
    """A minor complaint ("i have weakness these days") gets its low-risk remedy at once, with no safety question.
    Everything else, and anything already being discussed, stays with the consultation."""
    if result.intent in (EMERGENCY, GREETING, INTRODUCTION) or result.subject == "third_party" or result.medicine \
            or "medicine named" in result.reasons and not re.search(r"vitamin|supplement", message, re.IGNORECASE):
        return False
    wants = _wants_medicine(message) or bool(_WANTS_SUPPLEMENT.search(message))
    if _ASKS_TO_LEARN.search(message) and not wants:
        return False
    if len(message.split()) > 4 and not (wants or _ABOUT_ME.search(message)):
        return False
    record, cons = _symptom_record(), _consultation()
    if record.get("pending") or set(symptom_tracker.active_symptoms(record)) & _RULES_TAKE_OVER:
        return False
    shown = session.get("everyday_shown") or []
    found = everyday_care.find(f"{message}. {result.normalized or ''}")
    entries = [e for e in found if e["id"] not in shown[-1:]]
    if not found:
        return False
    if not entries:            # the same complaint again: the AI model has the conversation, else a short follow-up
        return not session.get("open_consult") and _everyday_follow_up(message)
    if entries[0]["id"] == "supplements" and not wants:
        return False
    cards, left_out = everyday_care.products_for([p for e in entries for p in e["products"]], message, cons["profile"])
    _bot_html(consultation_report.render_everyday_care(entries, cards, left_out, everyday_care.lasts_long(message)))
    now = [e["id"] for e in entries]
    session["everyday_shown"] = ([i for i in shown if i not in now] + now)[-8:]
    session["last_intent"] = "everyday_care"
    if ai_reasoning.reasoning_available():
        # Follow-up questions go to the AI model, which has the conversation; it has nothing left to ask.
        session["open_consult"] = {"questions": 0, "turns": 0, "medicines_shown": "everyday", "wants_medicine": True}
    return True


def _medicines_in(text: str) -> list[str]:
    """Generic names of the medicines mentioned in a text, whether or not there is a photo of them."""
    known = [clinical_knowledge.short_name(key).lower() for found in clinical_knowledge.find_medicines(text, fuzzy=False)
             for key in found["ingredients"]]
    return list(dict.fromkeys(product_examples.named_medicines(text) + known))


_FORM_WORD = re.compile(r"\b(tube|cream|gel|ointment|lotion|tablets?|capsules?|syrup|suspension|sachets?|drops|spray)\b",
                        re.IGNORECASE)


def _form_of(name: str, text: str) -> str | None:
    """The form named right after a medicine ("ciprofloxacin eye drops"), so the photo is of that form."""
    after = re.search(re.escape(name) + r"([^.;,\n]{0,25})", product_examples.plain_name(text).replace("-", " "))
    form = _FORM_WORD.search(after[1]) if after else None
    return ("cream" if form[1].lower() == "tube" else form[1].lower()) if form else None


def _reply_with_pictures(message: str) -> bool:
    """Answer "show me a picture of it" from the catalogue. The language model cannot know which photos exist.
    The medicines are those named in the message, else those in the latest reply that named any."""
    if not _ASKS_FOR_PICTURE.search(message) or _OWN_PICTURE.search(message):
        return False
    names, said = _medicines_in(message), message
    for entry in [] if names else reversed(_get_chat_history()[:-1]):
        if entry.get("card"):
            break                              # the consultation card is rebuilt from the patient's answers below
        said = _plain_text(entry.get("text"))
        names = _medicines_in(said)
        if names:
            break
    profile = _consultation()["profile"]
    if names:
        plan = {"medicines": [], "emergency": False}
        consultation.add_ai_medicines(plan, {"status": "validated", "options": [
            {"condition": "Shown because you asked", "ingredient": name, "brands": [], "form": _form_of(name, said),
             "purpose": "", "prescription_only": False, "requested": True} for name in names[:4]]}, profile, [])
        html_out = consultation_report.render_medicine_photos(plan["medicines"])
        if html_out:
            _bot_html(html_out)
            return True
    if symptom_tracker.is_active(_symptom_record()):
        _bot_html("<p>Here is the medicine information for your symptoms, with a photo wherever I have a verified "
                  "one.</p>" + _render_consultation_medicine_information())
        return True
    if session.get("open_consult"):
        cards = _open_consult_medicines(message)
        session["open_consult"] = {**session["open_consult"], "medicines_shown": bool(cards)}
        _bot_html(cards or "<p>Which medicine would you like to see? Tell me its name.</p>")
        return True
    if re.search(r"tube|medicine|tablet|cream|gel|drops|syrup|dawa", message, re.IGNORECASE):
        _bot_html("<p>Which medicine would you like to see? Tell me its name.</p>")
        return True
    return False


def _asks_for_medicine(message: str) -> bool:
    return bool(_ASKS_FOR_MEDICINE.search(message or "")) or classify_medicine_intent(message) == "recommendation"


_MEDICINE_WORD = (r"(?:medicines?|meds|medications?|tablets?|pills?|painkillers?|pain ?killers?|creams?|drops|syrup|"
                  r"dawa(?:i|ai|iyan)?)")
_WANTS_MEDICINE = re.compile(
    rf"\b(?:want|need|give|suggest|recom+[ae]nd|prescribe|tell|show|what|which|kya|kaun\s?si|konsi)\b[^.!?]{{0,40}}\b{_MEDICINE_WORD}\b"
    rf"|\b(?:give|suggest|recom+[ae]nd|need|want)\b[^.!?]{{0,12}}\bsomething (?:for|to)\b"
    rf"|\b{_MEDICINE_WORD} (?:please|plz|pls|bata\w*|do|dein|de|dijiye|chahiye|likh\w*)\b"
    rf"|^\W*(?:just |only |some )*{_MEDICINE_WORD}\W*$"
    r"|\bwhat (?:can|should|do|could) i (?:take|use|apply)\b", re.IGNORECASE)
_WANTS_SUPPLEMENT = re.compile(r"\b(?:want|need|give|suggest|recom+[ae]nd|tell|which|what|best|good|take)\b[^.!?]{0,40}"
                               r"\b(?:supplements?|(?:multi-?\s?)?vitamins?|immunity)\b", re.IGNORECASE)
_NO_MEDICINE_WANTED = re.compile(
    rf"\b(?:don'?t|do not|didn'?t|did not|no need|never|without|haven'?t|have not|won'?t|not)\b[^.!?,]{{0,25}}\b{_MEDICINE_WORD}\b",
    re.IGNORECASE)


def _wants_medicine(message: str) -> bool:
    """The patient is waiting for a medicine ("i want medicine", "just recommend something for the pain")."""
    text = re.sub(r"\u2019", "'", message or "")
    return bool(_WANTS_MEDICINE.search(text)) and not _NO_MEDICINE_WANTED.search(text) \
        and classify_medicine_intent(text) not in ("dosage", "side_effects", "indication")


_NOT_ADVISED = re.compile(r"\b(?:avoid|stop|not|never|instead of|allerg\w+|don'?t|without|you(?:'ve| have)? (?:already )?"
                          r"(?:took|taken|take|been taking)|you(?:'re| are) (?:already )?taking)\b", re.IGNORECASE)


def _photos_of_named_medicines(reply: str) -> str:
    """Pack photos for the medicines an AI reply suggests, after the allergy, age and pregnancy checks. Medicines
    it warns against and photos already shown in this chat are left out."""
    names = [name for sentence in re.split(r"(?<=[.!?\u061f])\s+|\n", reply or "") if not _NOT_ADVISED.search(sentence)
             for name in _medicines_in(sentence)]
    if not names:
        return ""
    plan = {"medicines": [], "emergency": False}
    consultation.add_ai_medicines(plan, {"status": "validated", "options": [
        {"condition": "Named in the reply", "ingredient": name, "brands": [], "form": _form_of(name, reply),
         "purpose": "", "prescription_only": False, "requested": True} for name in dict.fromkeys(names)]},
        _consultation()["profile"], [])
    before = " ".join(str(m.get("text")) for m in _get_chat_history())
    new = [m for m in plan["medicines"] if m["status"] != "avoid" and (m.get("example") or {}).get("image_path")
           and f'"{m["example"]["image_path"]}"' not in before]
    return consultation_report.render_medicine_photos(new[:3])


def _usual_medicines(words: str, profile: dict) -> list[str]:
    """What the medicine guide lists for the illness in ``words``, so that the AI's text and the cards agree."""
    return [o["ingredient"] for o in condition_medicines.options_for(condition_medicines.find(words), words, profile)]


def _without_other_medicines(reply: str, usual: list[str]) -> str:
    """The AI's reply without sentences that suggest a medicine for another illness (an allergy tablet for ringworm).
    Warnings and what the patient already took stay. Nothing changes when the guide does not know the illness."""
    allowed = {name for medicine in usual for name in _medicines_in(medicine)}
    if "diclofenac" in allowed:          # the gel on the card; ibuprofen treats the same pain
        allowed.add("ibuprofen")
    if not allowed:
        return reply
    return " ".join(s for s in re.split(r"(?<=[.!?\u061f])[ \t]+", reply)
                    if _NOT_ADVISED.search(s) or set(_medicines_in(s)) <= allowed)


def _open_consult_medicines(message: str, entries: list | None = None) -> str:
    patient_said = [_plain_text(m.get("text"))[:200] for m in _get_chat_history() if m.get("role") == "user"][-4:]
    description = told = "; ".join(dict.fromkeys(patient_said + [message[:200]]))[:500]
    if not description:
        return ""
    # After a photo the complaint may only be named in the reply ("this looks like acne").
    said = [h["text"] for h in _recent_exchange() if h["from"] == "doctor"][-1:]
    description = (description[:300] + (f". Doctor's impression: {said[0][:190]}" if said else ""))[:500]
    cons = _consultation()
    # The AI led this conversation, so allergies, conditions, age or pregnancy were only said in the chat.
    profile = copy.deepcopy(cons["profile"])
    for text in dict.fromkeys(patient_said + [message[:200]]):
        patient_profile.parse(text.lower(), profile, raw=text)
    plan = {"medicines": [], "emergency": False, "pharmacy_information": [], "protocol": None,
            "adult_information": False, "allergy_status": profile["allergies"]["status"]}
    entries = entries or condition_medicines.find(told)
    if entries:                    # a known illness: its own medicines, without another call to the AI model
        consultation.add_guide_medicines(plan, entries, profile, [], told)
        if plan["medicines"]:
            g.open_medicines_shown = True
            return consultation_report.render_medicine_information(profile, plan)
    facts = ["Patient's own description: " + description] + consultation.reasoning_facts(cons, _symptom_record())
    suggestions = _cached_ai("open_medicines", (description, facts), lambda: ai_reasoning.suggest_medicines(
        [], facts, description=description, with_photos=product_examples.medicines_with_photos()))
    consultation.add_ai_medicines(plan, suggestions, profile, [], told=told)
    trace = session.get("ai_reasoning_trace") or {}
    trace["medicine_suggestions"] = suggestions.get("status")
    session["ai_reasoning_trace"] = trace
    if not plan["medicines"]:
        return ""
    reply_source.credit(suggestions)
    g.open_medicines_shown = True
    return consultation_report.render_medicine_information(profile, plan)


def _groq_open_reply(message, result) -> bool:
    """Let Groq answer a message the rules could not handle: a symptom they do not know, unusual wording,
    a follow-up in such a conversation, or a message that is not about health. The safety rules have
    already run (emergencies never get here); Groq's text is safety-filtered and labelled. Returns True
    when Groq answered."""
    state = session.get("open_consult") or {"questions": 0, "turns": 0}
    if result.subject == "third_party" or not ai_reasoning.reasoning_available():
        return False
    history = _recent_exchange()
    words = " ".join([h["text"] for h in history if h["from"] == "patient"][-4:] + [message])
    wants_medicine = bool(state.get("wants_medicine")) or _wants_medicine(message)
    answer = ai_reasoning.open_reply(g.get("original_message", message), history, questions_asked=state["questions"],
                                     wants_medicine=wants_medicine,
                                     banned_words=_CATALOG_BRAND_TOKENS_FOR_INTENT,
                                     hints=[m["name"] for m in symptom_model.classify_complaint(words)],
                                     examples=scenario_style.examples_for((), words),
                                     usual_medicines=(usual := _usual_medicines(words, _consultation()["profile"])))
    trace = {"open_reply": answer.get("status"), "provider": answer.get("provider"),
             "groq_outcome": answer.get("groq_outcome"), "open_reply_kind": answer.get("kind")}
    if answer.get("fallback_reason"):
        trace["open_reply_reason"] = answer["fallback_reason"]
    if answer.get("sentences_removed"):
        trace["open_reply_sentences_removed"] = answer["sentences_removed"]
    session["ai_reasoning_trace"] = trace
    if answer.get("status") != "validated":
        return False
    reply_source.credit(answer)
    if answer["kind"] == "symptom":
        answer["reply"] = _without_other_medicines(answer["reply"], usual) or answer["reply"]
    paragraphs = [p for p in re.split(r"\n\s*\n|\n", answer["reply"]) if p.strip()]
    html_out = "".join(f"<p>{_html_escape(p.strip())}</p>" for p in paragraphs)
    if answer["urgency"] == "urgent":
        html_out += f"<p><strong>{_html_escape(_URGENT_NOTE)}</strong></p>"
    elif answer["kind"] != "not_health" \
            and (not answer["asked_question"] or _asks_for_medicine(message) or wants_medicine) \
            and (session.get("open_consult") or answer["kind"] == "symptom" or (wants_medicine and usual)) \
            and ((session.get("open_consult") or {}).get("medicines_shown") in (None, False)
                 # After a direct answer (everyday_care) only a new request brings the AI's own suggestions.
                 or ((session.get("open_consult") or {}).get("medicines_shown") == "everyday"
                     and (_wants_medicine(message) or _asks_for_medicine(message)))):
        # Groq has moved from questions to advice, or the patient asked for a medicine: like a general physician, add the medicines usually
        # considered, with product photos, after the same safety checks as the consultation card.
        html_out += _open_consult_medicines(message)
    if answer["urgency"] != "urgent" and not g.get("open_medicines_shown"):
        html_out += _photos_of_named_medicines(answer["reply"])
    if answer["kind"] != "not_health":
        html_out += ('<p class="info-note">Written by the AI model (Groq), because my clinical rules do not cover '
                     'this. General information only, not a diagnosis; a doctor or pharmacist can advise you '
                     'properly.</p>')
    # Groq keeps the conversation while it is asking the questions (or was already leading it).
    if answer["kind"] != "not_health" and (answer["asked_question"] or session.get("open_consult")):
        state = {**state, "wants_medicine": wants_medicine, "questions": state["questions"] + (1 if answer["asked_question"] else 0),
                 "turns": state["turns"] + 1, "medicines_shown": bool(g.get("open_medicines_shown")) or state.get("medicines_shown") or False}
        if state["turns"] < _OPEN_CONSULT_MAX_TURNS:
            session["open_consult"] = state
        else:
            session.pop("open_consult", None)
    _bot_html(html_out)
    return True


def _reply_from_guide(message: str, result) -> bool:
    """A known illness that my questions do not cover ("my tooth hurts"), while the AI model cannot answer: the medicines
    usually considered for it and when to see a doctor, not "I did not understand"."""
    text = f"{message}. {result.normalized or ''}"
    if result.subject == "third_party" or result.intent in (EMERGENCY, GREETING, INTRODUCTION) \
            or (_ASKS_TO_LEARN.search(message) and not _wants_medicine(message)):
        return False
    entries = condition_medicines.find(text)
    if not entries:
        return False
    cards = _open_consult_medicines(message, entries)
    if not cards:
        return False
    names = " and ".join(e["label"] if i == 0 else e["label"].lower() for i, e in enumerate(entries[:2]))
    advice = "".join(f"<li><strong>{_html_escape(e['label'])}:</strong> see a doctor if {_html_escape(e['doctor'])}.</li>"
                     for e in entries[:2])
    _bot_html(f"<p>{_html_escape(names)}: here is what usually helps.</p>{cards}<ul>{advice}</ul>")
    return True


def _reply_unclear(message, result, pending):
    if _groq_symptom_rescue(message, result, pending):
        return
    if (not result.topic or result.subject == "self") and _groq_open_reply(message, result):
        # "I can't sleep at night" names a topic but is about the patient: Groq can answer it in
        # context instead of asking whether they want general information.
        return
    if result.subject != "third_party" and _everyday_follow_up(message):
        return
    if (not result.topic or result.subject == "self") and _reply_from_guide(message, result):
        return
    if result.topic:
        title = health_info.topic_title(result.topic).lower()
        session["pending_clarification"] = {
            "type": "self_or_info", "symptoms": result.symptoms, "topic": result.topic,
        }
        _append_message("bot", _html_escape(
            f"Just to make sure I understand: are you experiencing {title} yourself, "
            "or would you like general information about it?"
        ))
        return
    _append_message("bot", _html_escape(
        "I'm not sure I understood. Are you asking about a health topic, or would you like "
        "to tell me how you're feeling?"
    ))


def _save_symptom_record(record: dict):
    session["symptom_record"] = record
    session["conversation_mode"] = "symptoms" if symptom_tracker.is_active(record) else None
    focus = symptom_tracker.focus_symptom(record)
    topic = topic_for_symptom(focus) if focus else None
    if topic:
        # "What causes it?" during a symptom conversation refers to the symptom
        # being discussed, not to an older educational topic.
        session["symptom_topic"] = topic
        session["info_topic"] = topic


def _consultation() -> dict:
    cons = consultation.ensure(session.get("consultation"))
    if session.get("user_name") and not cons["profile"].get("name"):
        cons["profile"]["name"] = session["user_name"]
    return cons


def _save_consultation(cons: dict):
    session["consultation"] = cons


_CHIEF_COMPLAINT = {"id": "chief_complaint", "kind": "other_symptoms", "symptoms": [],
                    "text": "What symptoms or health problems are you having?"}


def _patient_words() -> str:
    """What the patient wrote in this conversation, for the trained complaint classifier."""
    return " ".join((session.get("symptom_history") or [])[-6:])


def _model_hints(cons: dict, record: dict, text: str) -> list[str]:
    """Conditions the trained models suggest, as hints for the language model."""
    ranked = symptom_model.classify_complaint(text) + symptom_model.rank_conditions(
        symptom_model.answers_from(record, cons.get("learned")))
    return list(dict.fromkeys(item["name"] for item in ranked))[:5]


def _recent_exchange(limit: int = 8) -> list[dict]:
    return [{"from": "patient" if m.get("role") == "user" else "doctor",
             "text": (fix_pain_typos if m.get("role") == "user" else str)(_plain_text(m.get("text")))[:400]}
            for m in _get_chat_history()[:-1][-limit:] if not m.get("card")]


def _physician_turn(message: str, cons: dict, record: dict, check: dict | None, may_ask: bool = True) -> dict:
    """Let the language model lead this turn: its own reply and next question (see
    ai_reasoning.physician_turn). Outstanding safety checks stay open until they have been asked.
    ``may_ask`` is False after the assessment unless a new symptom came up."""
    present = symptom_tracker.active_symptoms(record)
    words = _patient_words()
    own = sum(1 for qid in record.get("asked") or [] if qid.startswith("ai_followup:"))
    result = ai_reasoning.physician_turn(
        g.get("original_message", message), _recent_exchange(), consultation.reasoning_facts(cons, record), check=check,
        check_signs=[warning_signs.short(c) for c in (check or {}).get("concepts") or []],
        own_questions_left=(ai_reasoning.PHYSICIAN_OWN_QUESTIONS - own) if may_ask and not cons["wants_medicine"] else 0,
        asked=cons.get("question_history") or [], wants_medicine=cons["wants_medicine"],
        hints=_model_hints(cons, record, words), examples=scenario_style.examples_for(present, words),
        banned_words=_CATALOG_BRAND_TOKENS_FOR_INTENT, usual_medicines=(usual := _usual_medicines(words, cons["profile"])))
    if result.get("reply"):
        result["reply"] = _without_other_medicines(result["reply"], usual)
    trace = session.get("ai_reasoning_trace") or {}
    trace.update({"physician": result.get("status"), "physician_outcome": result.get("groq_outcome"),
                  "physician_decision": result.get("decision", "rules")})
    session["ai_reasoning_trace"] = trace
    return result


_FILLER = set("i im am a an the my me is are it was have had has got no not any and or but so to of on in for with yes ok okay "
              "please thanks thank you do dont can hello hi years year old male female".split())


def _other_words(text: str) -> bool:
    """The message says something besides profile facts (age, allergies, medicines taken)."""
    return len([w for w in re.findall(r"[a-z]{2,}", (text or "").lower()) if w not in _FILLER]) >= 2


def _run_symptom_turn(message: str, result=None, pending=None):
    """One turn of the consultation.

    Order (safety first):
      1. Extract symptom updates from this message (profile-only clauses such as
         "I've had diabetes for 5 years" are kept out of the symptom record).
      2. Refresh the deterministic analyzer state that drives emergency gating.
      3. Emergency -> local instruction immediately (no Groq).
      4. Apply updates; a "yes" to a red-flag question escalates locally.
      5. Update the consultation: profile facts, focused answers, contradictions.
      6. Choose ONE next question: listening invitation, red flags and symptom
         details (symptom_tracker), then focused and profile questions
         (consultation). With nothing left to ask, give the assessment card.
      7. Reply = acknowledgement + notes + advice + card + that question.
         Groq may phrase plain question turns; the app validates it.
    """
    session["stage"] = "awaiting_symptoms"
    record = _symptom_record()
    cons = _consultation()
    was_empty = not record["symptoms"]
    normalized = (result.normalized if result is not None and result.normalized else message.lower())
    tracker_text = patient_profile.strip_profile_clauses(
        normalized, lambda clause: bool(symptom_tracker.find_mentions(clause.lower())))
    updates = symptom_tracker.parse(tracker_text, record)

    analyzer_text = message
    if result is not None and result.follow_up_kind == "clarification" and pending:
        # "yes" after "are you still experiencing it?" / "is it you or general info?"
        names = list(pending.get("symptoms") or [])
        if names:
            analyzer_text = "I currently have " + _natural_list(names)
            known = {mention.key for mention in updates.mentions}
            updates.mentions += [
                mention for mention in symptom_tracker.find_mentions(analyzer_text.lower(), True)
                if mention.key not in known
            ]
            updates.yes = updates.no = False
    elif result is not None and result.normalized and result.normalized != message.lower():
        # Typo-corrected text ("i hav a bad cof") is used only when it reveals symptoms.
        raw_found = analyze_structured_symptoms(message).symptom_status
        fixed_found = analyze_structured_symptoms(result.normalized).symptom_status
        if set(fixed_found) - set(raw_found):
            analyzer_text = result.normalized

    # Deterministic analyzer state (negations, emergency signals) across turns.
    previous_context = session.get("symptom_context") or {}
    symptom_history = (session.get("symptom_history") or []) + [analyzer_text]
    session["symptom_history"] = symptom_history[-12:]
    asked_topics = session.get("asked_followups") or []
    analysis = analyze_symptoms(
        analyzer_text,
        user_name=session.get("user_name"),
        conversation_messages=session["symptom_history"],
        asked_topics=asked_topics,
        prior_symptom_context=previous_context,
    )
    structured = analysis["analysis"]
    _store_symptom_context(structured)

    statuses_before = {key: entry["status"] for key, entry in record["symptoms"].items()}
    onsets_before = {key: entry.get("onset") for key, entry in record["symptoms"].items()}
    pending_question = dict(record.get("pending") or {})
    if pending_question.get("kind") in ("focus", "profile", "features", "finding", "learned") and not updates.mentions:
        # "yes, a little" to "Do you have a cough?" says nothing about other symptoms.
        updates.severity = updates.progression = None
        updates.still = updates.resolved = False
        if pending_question.get("text", "").startswith("How long"):      # "a few hours" is not an onset
            updates.onset = None
            updates.onset_by_symptom = {}
    elif pending_question.get("kind") in ("warning", "warning_followup") and not updates.mentions:
        # "Yes, a little" to a warning-sign question grades the sign, not the complaint; but
        # "It's getting worse" or "Not anymore" are still about the complaint and are kept.
        updates.severity = None
        if pending_question.get("kind") == "profile":
            updates.onset = None
            updates.onset_by_symptom = {}
    changes = symptom_tracker.apply(record, updates)
    if any(change["type"] == "no_other_symptoms" for change in changes):
        consultation.mark_unreported_features_denied(record)

    if _requires_local_emergency_response(structured):
        asked_topics.extend(item["topic"] for item in analysis.get("follow_up_questions", [])
                            if item["topic"] not in asked_topics)
        session["asked_followups"] = asked_topics[-20:]
        # Record the volunteered sign too, so later corrections update the same state.
        warning_signs.apply(cons, normalized, None, record.get("turn", 0),
                            present=set(symptom_tracker.active_symptoms(record)))
        symptom_tracker.mark_asked(record, None)
        _save_symptom_record(record)
        _save_consultation(cons)
        _append_message("bot", analysis["bot_message"])
        return

    # Groq interpretation is advisory: deterministic parsing and record updates run
    # independently, and only validated symptom hints are allowed to be used here.
    ai_context = {
        "confirmed_symptoms": structured.confirmed,
        "negated_symptoms": structured.negated,
        "suspected_symptoms": structured.suspected,
        "symptom_status": structured.symptom_status,
        "duration": structured.duration,
        "progression": getattr(structured, "progression", None),
        "symptom_sequence": structured.symptom_sequence,
    }
    prefetched = g.pop("prefetched_understanding", None)
    if prefetched is not None:
        # Already read by Groq when the rules could not classify the message (see _groq_symptom_rescue).
        ai_understanding = prefetched
    elif pending_question.get("kind") == "ai_followup" or ai_reasoning.needs_understanding(message):
        understanding_context = dict(ai_context)
        if pending_question.get("kind") == "ai_followup":
            understanding_context["question_to_answer"] = pending_question.get("text", "")
        ai_understanding = ai_reasoning.understand_patient_message(
            message,
            deterministic_context=understanding_context,
            conversation_history=session.get("symptom_history") or [],
        )
    else:
        # "No", "Same", "38.5": the rules read these with certainty, so no Groq call is spent
        # (the free tier allows about 8,000 tokens a minute).
        ai_understanding = ai_reasoning.fallback_result("patient_message_understanding",
                                                        "Short answer read by the rules", "not_called")
    session["ai_reasoning_trace"] = {
        "turn": record.get("turn", 0),
        "patient_message_understanding": ai_understanding.get("status"),
        "provider": ai_understanding.get("provider"),
        "groq_outcome": ai_understanding.get("groq_outcome"),
    }

    mentioned = [mention.key for mention in updates.mentions]
    cons_out = consultation.update(cons, record, normalized, message, pending_question,
                                   updates.yes, updates.no, statuses_before, mentioned)
    if cons_out["urgent"]:
        # Keep the warning question open as a follow-up, so "No, I meant it only hurts"
        # can correct it; a vague reply never withdraws the advice.
        followup = {"id": "warning_followup", "kind": "warning_followup", "symptoms": [],
                    "concepts": cons_out["urgent_concepts"], "text": ""}
        record["pending"] = followup
        _save_symptom_record(record)
        _save_consultation(cons)
        _bot_html(_urgent_warning_reply(cons_out))
        return

    # ---- Groq's validated reading of the message: adds what the parser missed (symptoms said in
    # other words, duration, course, severity). A warning sign only Groq noticed is marked unclear,
    # so the engine asks the patient about it; Groq never decides an emergency or rules one out.
    reply_source.credit_reader(ai_understanding)
    merged = ai_reasoning.merge_understanding(ai_understanding, record, cons,
                                              focus=symptom_tracker.focus_symptom(record), message=normalized)
    trace = session["ai_reasoning_trace"]
    trace["understanding_applied"] = merged["applied"][:8]
    trace["understanding_conflicts"] = merged["conflicts"][:4]
    trace["understanding_influenced"] = bool(merged["applied"])
    ai_acks = []
    added_by_ai = [c["symptom"] for c in merged["changes"] if c.get("type") in ("added", "now_present")]
    if added_by_ai:
        others = [k for k in symptom_tracker.active_symptoms(record) if k not in added_by_ai]
        ai_acks.append(f"I understood that you {'also ' if others else ''}have {_names_of(record, added_by_ai)}; "
                       "tell me if I got that wrong.")
    other_ai = [c for c in merged["changes"] if c.get("type") not in ("added", "now_present")]
    changes = changes + other_ai

    if _MOSQUITOES.search(message) and not _NO_MOSQUITOES.search(message):
        cons["findings"]["exposure"] = {"answer": "mosquitoes"}

    # ---- choose the next question
    consultation.reopen_interrupted(cons, record, pending_question, changes)
    present = [k for k, e in record["symptoms"].items() if e["status"] == "present"]
    if _wants_medicine(message) or _wants_medicine(normalized):
        cons["wants_medicine"] = True
        if pending_question.get("id") in ("profile:medicines_allergies", "profile:allergies", "profile:illness_medicines"):
            # Asked for a medicine again instead of answering: do not repeat the question. Each medicine card then
            # says that the allergies are not confirmed. Warning signs are still asked.
            cons["medicine_checks_done"] = True
    physician_reply = ""
    if cons_out["follow_up"]:
        question = cons_out["follow_up"]
    else:
        signals = list(structured.emergency_signals or []) + list(structured.suspected_emergency_signals or [])
        candidates = consultation.question_candidates(cons, record, signals)
        question = candidates[0] if candidates else None
        physician = None
        if (present and not consultation.emergency_active(cons) and ai_reasoning.physician_mode()
                and not consultation.wants_assessment(normalized)):
            new_symptom = any(c.get("type") in ("added", "now_present") for c in changes)
            physician = _physician_turn(message, cons, record, question,
                                        may_ask=not cons.get("assessed") or new_symptom)
        if physician and physician.get("status") == "validated":
            question = physician["selected_question"]
            physician_reply = physician["reply"]
            (reply_source.credit if physician_reply else reply_source.credit_reader)(physician)
        elif candidates and (len(candidates) > 1 or not candidates[0].get("required")):
            question_context = {
                "symptoms": [
                    {key: entry.get(key) for key in ("label", "status", "onset", "progression", "severity")}
                    for entry in record["symptoms"].values()
                ],
                "warning_signs": {key: entry.get("s") for key, entry in (cons.get("warnings") or {}).items()},
                "findings": {
                    "temperature_c": (cons.get("findings", {}).get("temperature") or {}).get("c"),
                    "hydration": (cons.get("findings", {}).get("hydration") or {}).get("answer"),
                },
                "medicine_safety_status": {
                    field: cons["profile"][field]["status"]
                    for field in ("allergies", "illness_medicines", "regular_medicines", "conditions")
                },
            }
            ai_question = ai_reasoning.propose_next_question(
                patient_context=question_context,
                deterministic_candidates=candidates,
            )
            selected = ai_question.get("selected_question") if isinstance(ai_question, dict) else None
            if ai_question.get("status") == "validated":
                if ai_question.get("decision") == "skip_optional":
                    question = None
                elif isinstance(selected, dict) and selected.get("id") in {
                        candidate.get("id") for candidate in candidates}:
                    question = selected
            reply_source.credit_reader(ai_question)
            session["ai_reasoning_trace"]["adaptive_question"] = ai_question.get("status")
            session["ai_reasoning_trace"]["adaptive_question_provider"] = ai_question.get("provider")
            session["ai_reasoning_trace"]["adaptive_question_decision"] = ai_question.get(
                "decision", "deterministic_fallback"
            )
            session["ai_reasoning_trace"]["adaptive_question_id"] = (
                question.get("id") if question else None
            )
        elif candidates:
            session["ai_reasoning_trace"]["adaptive_question"] = "required_deterministic"
            session["ai_reasoning_trace"]["adaptive_question_provider"] = "deterministic"
            session["ai_reasoning_trace"]["adaptive_question_decision"] = "ask_required"
            session["ai_reasoning_trace"]["adaptive_question_id"] = question.get("id")
        elif (present and not consultation.emergency_active(cons)
              and consultation.assess(cons, record).get("patterns")
              and not cons["wants_medicine"]
              and not consultation.wants_assessment(normalized)
              and not consultation.wants_plan(normalized)):
            question_context = {
                "symptoms": [
                    {key: entry.get(key) for key in ("label", "status", "onset", "progression", "severity")}
                    for entry in record["symptoms"].values()
                ],
                "warning_signs": {key: entry.get("s") for key, entry in (cons.get("warnings") or {}).items()},
                "findings": {
                    "temperature_c": (cons.get("findings", {}).get("temperature") or {}).get("c"),
                    "hydration": (cons.get("findings", {}).get("hydration") or {}).get("answer"),
                },
                "medicine_safety_status": {
                    field: cons["profile"][field]["status"]
                    for field in ("allergies", "illness_medicines", "regular_medicines", "conditions")
                },
                "previous_questions": (cons.get("question_history") or [])[-8:],
                "emergency_recorded": False,
            }
            recent_patient_messages = [
                str(item.get("text") or "")[:500]
                for item in session.get("chat_history") or []
                if item.get("role") == "user"
            ][-6:]
            ai_question = _cached_ai(
                "adaptive_question",
                (question_context, recent_patient_messages),
                lambda: ai_reasoning.propose_next_question(
                    patient_context=question_context,
                    deterministic_candidates=[],
                    recent_conversation=recent_patient_messages,
                ),
            )
            selected = ai_question.get("selected_question") if isinstance(ai_question, dict) else None
            if (ai_question.get("status") == "validated" and ai_question.get("decision") == "ask"
                    and isinstance(selected, dict) and selected.get("kind") == "ai_followup"
                    and selected.get("id") not in set(record.get("asked") or [])
                    and selected.get("text") not in (cons.get("question_history") or [])):
                question = selected
                reply_source.credit(ai_question)
            session["ai_reasoning_trace"]["adaptive_question"] = ai_question.get("status")
            session["ai_reasoning_trace"]["adaptive_question_provider"] = ai_question.get("provider")
            session["ai_reasoning_trace"]["adaptive_question_decision"] = ai_question.get(
                "decision", "deterministic_fallback"
            )
            session["ai_reasoning_trace"]["adaptive_question_id"] = question.get("id") if question else None
        if (question is None and present and physician_reply == "" and not consultation.emergency_active(cons)
                and cons.get("assessed") is None and not ai_reasoning.physician_mode()
                and not cons["wants_medicine"]
                and not consultation.wants_assessment(normalized) and not consultation.wants_plan(normalized)):
            # Without the language model, the questions learned from scenarios.txt and the trained models.
            question = scenario_style.next_question(record, cons["learned"], _patient_words())
    if question is None and not record["symptoms"] and result is not None and _other_words(tracker_text):
        # "I have pimples, no allergies": the allergy is noted, but the rules do not know the complaint.
        _save_symptom_record(record)
        _save_consultation(cons)
        if _groq_open_reply(message, result) or _reply_from_guide(message, result):
            return
    if question is None and not record["symptoms"] and "chief_complaint" not in record["asked"]:
        question = dict(_CHIEF_COMPLAINT)

    # A warning sign denied this turn is acknowledged once, by the consultation, not again as a symptom.
    warned = set()
    for cid in cons_out.get("warning_concepts") or []:
        warned |= set(cid[4:].split("+")) if cid.startswith("any:") else {cid}
    ack_changes = [c for c in changes if not (
        c["type"] == "denied" and warned
        and set(warning_signs.detect(symptom_tracker.label(record, c["symptom"]).lower())) & warned)]
    acknowledgement = _symptom_acknowledgement(record, ack_changes, was_empty, structured, previous_context,
                                               onsets_before)
    if physician_reply:
        # The AI physician answers in its own words. Corrections it cannot know about are still shown.
        acknowledgement = [physician_reply]
        session["ai_reasoning_trace"]["physician_led"] = True
    else:
        acknowledgement += cons_out["acks"]
    acknowledgement += ai_acks
    if starts_with_salam(message) and was_empty:
        acknowledgement.insert(0, "Wa Alaikum Assalam.")
    advice = _symptom_advice(record, changes)
    medicine_intent = classify_medicine_intent(message)
    if medicine_intent == "suitability" and not clinical_knowledge.find_medicines(normalized, fuzzy=False):
        medicine_intent = "recommendation"     # "Which medicine can I take?" names no medicine
    asks_plan = bool(updates.medicine_question or medicine_intent == "recommendation"
                     or consultation.wants_plan(normalized) or _wants_medicine(message))
    asks_assessment = consultation.wants_assessment(normalized)
    summary = any(change["type"] == "summary" for change in changes)

    card = None
    previous_signature = cons.get("assessed")
    changes_made = True
    emergency = consultation.emergency_active(cons)
    if emergency and question is None and not (asks_assessment or summary):
        # An active emergency sign: no routine questions and no care plan, only the urgent advice.
        names = _natural_list([warning_signs.short(c) for c in emergency])
        reminder = (f"Because you told me about {names}, please get urgent medical care now: call your local "
                    "emergency number or go to an emergency department. If I misunderstood, tell me clearly "
                    "and I'll update my notes.")
        parts = [f"<p>{_html_escape(' '.join(acknowledgement))}</p>"] if acknowledgement else []
        for note in cons_out["notes"]:
            parts.append(f"<p class=\"consult-note\">{_html_escape(note)}</p>")
        parts.append(f"<p>{_html_escape(reminder)}</p>")
        record["pending"] = {"id": "warning_followup", "kind": "warning_followup", "symptoms": [],
                             "concepts": list(emergency), "text": ""}
        _save_symptom_record(record)
        _save_consultation(cons)
        _append_message("bot", f"<div class=\"answer\">{''.join(parts)}</div>")
        return
    if present:
        signature = consultation.signature(cons, record)
        changes_made = signature != previous_signature
        if question is None and cons.get("assessed") != signature:
            card = "final"
        elif asks_assessment or asks_plan or summary:
            card = "final" if question is None else ("preliminary" if (asks_assessment or summary) else None)
        if card == "final":
            cons["assessed"] = signature
            cons["stage"] = "assessed"
            cons["wants_medicine"] = False
        elif question is not None and question.get("kind") == "profile" and cons["stage"] != "assessed":
            cons["stage"] = "profile"
        elif cons["stage"] == "listening" and question is not None and question["kind"] != "other_symptoms":
            cons["stage"] = "questions"

    medicine_only = (card == "final" and asks_plan and medicine_intent == "recommendation"
                     and not changes_made and question is None)
    if medicine_only:
        card = None

    medicine_note = ""
    if medicine_intent == "dosage":
        medicine_note = PERSONAL_DOSE_MESSAGE + " " + NO_PROTOCOL_DOSE_NOTE
    elif asks_plan and card is None and not medicine_only:
        medicine_note = MEDICINE_PLAN_PENDING_MESSAGE if question else MEDICINE_SELECTION_MESSAGE
        if question and (cons["profile"].get("age") or 0) < 18:       # an adult need not read this
            medicine_note += UNDER_18_NOTE
    personal_warnings = _personal_medicine_warnings(message) if (medicine_intent or asks_plan) else []
    if advice and medicine_note:
        # The medicine message already reminds minors to involve a parent or guardian.
        advice = advice.replace(" If you're under 18, tell a parent or guardian too.", "")

    closing = ""
    if question is None and card is None and not advice and present and not medicine_only:
        closing = ("If anything changes, or you notice any of the warning signs in your summary, please "
                   "seek medical care promptly. You can also ask me about a medicine, or for your summary "
                   "again.")
    if not acknowledgement and not advice and not medicine_note and not card and not closing \
            and not cons_out["notes"] and not medicine_only:
        acknowledgement = ["Thanks."] if question else [
            "Thanks. Let me know if anything changes, or ask me anything else."]
    lead = consultation.lead_in(question, record, cons) if card is None and not physician_reply else ""
    if medicine_note and lead != consultation.REOPEN_LEAD:
        lead = ""                              # the medicine message already says why the question is asked

    reply_text = None
    # A lead-in that explains why medicine-safety or protocol questions start is kept verbatim;
    # "Coming back to my earlier question" may be reworded by the optional Groq phrasing.
    explains = bool(lead) and lead != consultation.REOPEN_LEAD
    if not (advice or medicine_note or summary or closing or card or medicine_only or cons_out["notes"] or explains
            or personal_warnings or cons_out["follow_up"] or physician_reply):
        reply_text = _groq_symptom_reply(record, structured, acknowledgement, question)
        if reply_text is not None:
            reply_source.credit_current()
    if reply_text is None:
        parts = [f"<p>{_html_escape(' '.join(acknowledgement))}</p>"] if acknowledgement else []
        screening = bool(question) and (question.get("reason") or {}).get("tier") == "safety"
        if physician_reply and card is None and not medicine_only and not screening:     # warning signs come first
            parts.append(_photos_of_named_medicines(physician_reply))
        now = everyday_care.start_now(present) if card is None else None
        if now and "start_now" not in (session.get("everyday_shown") or []):
            parts.append(f"<p>{_html_escape(now['say'])}</p>" + consultation_report.render_everyday_products(
                everyday_care.products_for(now["products"], message, cons["profile"])[0]))
            session["everyday_shown"] = ((session.get("everyday_shown") or []) + ["start_now"])[-8:]
        for note in cons_out["notes"] + personal_warnings:
            parts.append(f"<p class=\"consult-note\">{_html_escape(note)}</p>")
        for paragraph in (advice, medicine_note):
            if paragraph:
                parts.append(f"<p>{_html_escape(paragraph)}</p>")
        if medicine_only:
            parts.append("<p>For your current assessment, here is the medicine information again.</p>")
            parts.append(_render_consultation_medicine_information())
        elif card:
            if card == "preliminary":
                intro = "Here is a summary of our consultation so far."
            elif question is None and (asks_assessment or asks_plan or summary) and not changes_made:
                intro = "Here is your consultation summary, assessment and care plan again."
            else:
                intro = "Thank you, I have everything I need. Here is my assessment and care plan."
            parts.append(f"<p>{intro}</p>{_CARD_SLOT}")
        if closing:
            parts.append(f"<p>{_html_escape(closing)}</p>")
        if question:
            text = f"{lead} {question['text']}".strip()
            parts.append(f"<p>{_html_escape(text)}</p>")
        reply_html = "".join(parts)
    else:
        reply_html = f"<p>{_html_escape(reply_text)}</p>"

    consultation.note_asked(cons, question)
    symptom_tracker.mark_asked(record, question)
    _save_symptom_record(record)
    _save_consultation(cons)
    _append_message("bot", f"<div class=\"answer\">{reply_html}</div>", card=card)


def _urgent_warning_reply(cons_out: dict) -> str:
    """Urgent advice for a warning sign the patient has just confirmed."""
    parts = []
    if cons_out.get("acks"):
        parts.append(f"<p>{_html_escape(' '.join(cons_out['acks']))}</p>")
    lead = "Thank you for telling me."
    parts.append(f"<p>{_html_escape(lead)} <strong>{_html_escape(cons_out['urgent'])}</strong></p>")
    if cons_out.get("urgent_level") == warning_signs.EMERGENCY:
        parts.append("<p>Please don't wait to finish this consultation. If I misunderstood your answer, tell me "
                     "and I'll update my notes.</p>")
    parts.append("<p>If you're under 18, tell a parent or guardian right away.</p>")
    return "".join(parts)


def _names_of(record: dict, keys) -> str:
    return _natural_list([symptom_tracker.label(record, key) for key in keys])


def _is_are(record: dict, keys) -> str:
    keys = list(keys)
    plural = len(keys) > 1 or symptom_tracker.label(record, keys[0]).endswith(("symptoms", "aches", "chills"))
    return "are" if plural else "is"


def _symptom_acknowledgement(record, changes, was_empty, structured, previous_context,
                             onsets_before=None) -> list[str]:
    """Sentences describing only what changed this turn (never a stale recap)."""
    symptoms = record["symptoms"]
    added = [c["symptom"] for c in changes if c["type"] in ("added", "now_present")]
    onset_change = next((c for c in changes if c["type"] == "onset"), None)
    sentences = []

    if added:
        onset_changes = [c for c in changes if c["type"] == "onset"]
        names = []
        timing = ""
        shared = (len(onset_changes) == 1 and set(onset_changes[0]["symptoms"]) >= set(added))
        for key in added:
            entry = symptoms[key]
            name = symptom_tracker.label(record, key)
            if entry.get("description"):
                name += f" (“{entry['description']}”)"
            own = next((c for c in onset_changes if key in c["symptoms"]), None)
            if own and not shared:
                name += _short_onset(own["onset"])
            names.append(name)
        if shared:
            timing = _onset_clause(onset_changes[0]["onset"])
        if onset_change and set(onset_change["symptoms"]) <= set(added):
            onset_change = None
        if was_empty:
            sentences.append(f"I understand. You mentioned {_natural_list(names)}{timing}.")
        else:
            sentences.append(f"I've added {_natural_list(names)}{timing} to what you've told me.")
        described = [key for key in added if symptoms[key].get("self_described")]
        if described:
            sentences.append(
                f"I'll note “{symptoms[described[0]]['terms'][0]}” as {symptoms[described[0]]['label']} "
                "you're experiencing, not as a confirmed diagnosis."
            )

    for change in changes:
        kind = change["type"]
        if kind == "possible":
            entry = symptoms[change["symptom"]]
            sentences.append(
                f"You mentioned you think you might have {entry['terms'][0]}. I'll note that as a "
                "possibility, not a diagnosis."
            )
        elif kind == "past":
            sentences.append(f"Thanks for letting me know about the {_names_of(record, [change['symptom']])} "
                             "you had.")
        elif kind == "denied":
            sentences.append(f"Thanks — I've noted that you don't have {_names_of(record, [change['symptom']])}.")
        elif kind == "already_noted" and not added and not (
                change["symptom"] in {k for c in changes if c["type"] == "onset" for k in c["symptoms"]}):
            if symptoms[change["symptom"]]["status"] == "denied":
                sentences.append(f"Yes, I've already noted that you don't have "
                                 f"{_names_of(record, [change['symptom']])}.")
            else:
                sentences.append(f"Thanks, I already have your {_names_of(record, [change['symptom']])} noted.")
        elif kind == "still":
            keys = [k for k in (change.get("symptoms") or [change["symptom"]]) if k not in added]
            if not keys:
                continue
            sentences.append(f"Thanks for confirming that your {_names_of(record, keys)} "
                             f"{_is_are(record, keys)} still there.")
        elif kind == "resolved":
            gone = "have" if _is_are(record, change["symptoms"]) == "are" else "has"
            sentences.append(f"I'm glad to hear your {_names_of(record, change['symptoms'])} {gone} gone away. "
                             "I've noted that.")
        elif kind == "progression":
            verb = _is_are(record, change["symptoms"])
            phrase = {"worse": f"{verb} getting worse", "better": f"{verb} getting better",
                      "same": f"{verb} about the same"}[change["value"]]
            sentences.append(f"I've noted that your {_names_of(record, change['symptoms'])} {phrase}.")
        elif kind == "severity":
            sentences.append(f"I've noted that your {_names_of(record, change['symptoms'])} "
                             f"{_is_are(record, change['symptoms'])} {change['value']}.")
        elif kind == "corrected":
            sentences.append(f"Thanks for clarifying. I've updated that to {change['description']}.")
        elif kind == "warning_no":
            sentences.append("Thank you for clarifying.")
        elif kind == "no_other_symptoms":
            sentences.append("Okay, thank you.")
        elif kind == "onset_unknown":
            sentences.append("That's okay.")

    if onset_change:
        previous = {(onsets_before or {}).get(key) for key in onset_change["symptoms"]} - {None, "not sure"}
        if previous and onset_change["onset"] not in previous:
            sentences.append(f"Thanks for the correction. I've updated it: your "
                             f"{_names_of(record, onset_change['symptoms'])} "
                             f"started{_onset_clause(onset_change['onset'], lead='')}.")
        else:
            sentences.append(f"I've noted that your {_names_of(record, onset_change['symptoms'])} "
                             f"started{_onset_clause(onset_change['onset'], lead='')}.")

    new_food = [item for item in structured.reported_food_context
                if item not in (previous_context.get("reported_food_context") or [])]
    if new_food:
        sentences.append("That timing is useful context, but it does not establish the cause.")
    return sentences


def _short_onset(onset: str) -> str:
    if onset.endswith("ago"):
        return f" starting {onset}"
    if re.match(r"(?:\d+|a|one|two|three|four|five|a few|a couple of|several|the past|the last)\b", onset):
        return f" for {onset}"
    return f" since {onset}"


def _onset_clause(onset: str, lead: str = " that began") -> str:
    if onset.endswith("ago") or onset.startswith(("last ", "this ", "yesterday", "today", "on ")):
        return f"{lead} {onset}"
    if re.match(r"(?:\d+|a|one|two|three|four|five|a few|a couple of|several|the past|the last)\b", onset):
        return f"{lead} {onset} ago" if lead else f" about {onset} ago"
    return f"{lead} {onset}"


def _symptom_advice(record: dict, changes: list[dict]) -> str:
    """Professional-care advice, each trigger given once per symptom."""
    given = record["advice"]
    for change in changes:
        if change["type"] == "progression" and change["value"] == "worse":
            keys = [k for k in change["symptoms"] if f"worse:{k}" not in given]
            if keys:
                given.extend(f"worse:{k}" for k in keys)
                return (f"Since your {_names_of(record, keys)} {_is_are(record, keys)} getting worse, "
                        "please get advice from a "
                        "qualified healthcare professional, such as a doctor or pharmacist. If you're under "
                        "18, tell a parent or guardian too.")
        if change["type"] == "severity" and change["value"] in ("severe", "8/10", "9/10", "10/10"):
            keys = [k for k in change["symptoms"] if f"severe:{k}" not in given]
            if keys:
                given.extend(f"severe:{k}" for k in keys)
                return ("Because it feels severe, please contact a doctor or other healthcare professional "
                        "soon. If you're under 18, tell a parent or guardian.")
    return ""


_QUESTION_KIND_CHECKS = {
    "onset": re.compile(r"\bwhen\b|\bhow long\b"),
    "other_symptoms": re.compile(r"\bother symptoms?\b|\banything else\b|\bwhat symptoms\b"),
    "progression": re.compile(r"\bbetter\b|\bworse\b"),
    "severity": re.compile(r"\bmild\b|\bsevere\b|\brate\b|\bhow bad\b"),
    "past_check": re.compile(r"\bstill\b|\bgone\b"),
    "offer_summary": re.compile(r"\bsummary\b"),
}


def _groq_symptom_reply(record, structured, acknowledgement, question) -> str | None:
    """Optional Groq wording for an ordinary symptom turn, validated by the app.

    Groq receives the structured record and the single question the app chose.
    Its reply is rejected when it is unsafe or asks a different question; a reply
    without a question gets the app's question appended. Returns None to use
    the local wording.
    """
    if not groq_is_enabled():
        return None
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
        "symptom_record": symptom_tracker.compact(record),
        "acknowledge_this_turn": " ".join(acknowledgement),
        "next_question": question["text"] if question else None,
        "follow_up_questions": [{"topic": question["id"], "question": question["text"]}] if question else [],
    }
    started = time.perf_counter()
    response = generate_conversational_response(_get_chat_history(), context)
    if has_request_context():
        g.groq_seconds = time.perf_counter() - started
    if not response or not _is_safe_groq_response(response, structured):
        return None
    questions = response.count("?")
    if questions == 0:
        return f"{response} {question['text']}" if question else response
    if not question or questions > 1:
        return None
    if question["text"] in response:
        return response
    check = _QUESTION_KIND_CHECKS.get(question["kind"])
    if question["kind"] == "warning":
        keywords = set(re.findall(r"[a-z]{5,}", question["text"].lower())) - {"having", "noticed", "any"}
        return response if keywords & set(re.findall(r"[a-z]{5,}", response.lower())) else None
    return response if check and check.search(response.lower()) else None


_INTENT_HANDLERS = {
    GREETING: _reply_greeting,
    INTRODUCTION: _reply_introduction,
    SMALL_TALK: _reply_small_talk,
    EMERGENCY: _reply_emergency,
    SYMPTOM_REPORT: _reply_symptom_report,
    GENERAL_INFO: _reply_general_info,
    FOLLOW_UP: _reply_follow_up,
    THIRD_PARTY: _reply_third_party,
    PAST_SYMPTOM: _reply_past_symptom,
    MEDICINE_INFO: _reply_medicine,
    UNCLEAR: _reply_unclear,
}


from app.prescriptions.routes import bp as _prescriptions_bp  # noqa: E402  (routes need `app` defined)
app.register_blueprint(_prescriptions_bp)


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
        for key in _CONVERSATION_KEYS:
            session.pop(key, None)

    _ensure_welcome_in_history()

    # Used by the UI as a fallback in case chat history is empty for any reason.
    welcome_message = _format_welcome()

    # Keep GET flow working (fallback if JS is disabled)
    query = (request.args.get('query', '') or '').strip()
    if query:
        _process_user_turn(query)

    history = _rendered_history()
    return render_template('index.html', chat_history=history, welcome_message=welcome_message,
                           ai_status=reply_source.status())


@app.route('/chat', methods=['POST'])
def chat():
    payload = request.get_json(silent=True) or {}
    message = (payload.get('message') or '').strip()
    if not message:
        return jsonify({'ok': False, 'error': 'empty_message'}), 400

    _ensure_welcome_in_history()
    _process_user_turn(message)
    messages = _rendered_history()          # may call Groq, so the status is read after it
    return jsonify({'ok': True, 'messages': messages, 'ai_status': reply_source.status()})


@app.route('/image-analysis', methods=['POST'])
def image_analysis():
    """Assess one health photo with the vision model. The photo is cleaned in memory and never stored."""
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify({"ok": False, "error": "missing_image", "message": "Choose an image to continue."}), 400

    allowed = {
        "image/jpeg": lambda data: data.startswith(b"\xff\xd8\xff"),
        "image/png": lambda data: data.startswith(b"\x89PNG\r\n\x1a\n"),
        "image/webp": lambda data: len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP",
    }
    content_type = (upload.mimetype or "").lower()
    signature_check = allowed.get(content_type)
    if signature_check is None:
        return jsonify({"ok": False, "error": "unsupported_image",
                        "message": "Use a JPEG, PNG, or WebP image."}), 415

    image_data = upload.stream.read(_IMAGE_UPLOAD_LIMIT + 1)
    if len(image_data) > _IMAGE_UPLOAD_LIMIT:
        return jsonify({"ok": False, "error": "image_too_large",
                        "message": "Choose an image smaller than 5 MB."}), 413
    if not signature_check(image_data):
        return jsonify({"ok": False, "error": "invalid_image",
                        "message": "The selected file does not match its image type."}), 415

    message = (request.form.get("message") or "").strip()[:2000]
    _ensure_welcome_in_history()
    if message and _requires_local_emergency_response(analyze_structured_symptoms(message)):
        # Words that describe an emergency are answered at once; the photo can wait.
        _process_user_turn(message)
        return jsonify({"ok": True, "messages": _rendered_history(), "ai_status": reply_source.status()})
    try:
        clean = photo.prepare(image_data, content_type)
    except photo.InvalidImage:
        return jsonify({"ok": False, "error": "invalid_image",
                        "message": "That file could not be read as an image. Please try another photo."}), 415
    if not photo.available():
        return jsonify({"ok": False, "error": "vision_model_unavailable",
                        "message": "Photo assessment needs the AI model, which is not set up here. No image was "
                                   "stored or analyzed; please describe the concern in words."}), 503
    facts = consultation.reasoning_facts(_consultation(), _symptom_record())
    result = photo.assess(clean, message, facts, _CATALOG_BRAND_TOKENS_FOR_INTENT)
    if result["status"] != "validated":
        reason = (f"The photo model ({reply_source.model_label(photo.vision_model())}) has reached its Groq limit."
                  if reply_source.limit_reached() else "The AI model could not look at the photo just now.")
        return jsonify({"ok": False, "error": "vision_model_failed", "ai_status": reply_source.status(),
                        "message": reason + " No image was stored. Please "
                                   "try again in a minute, or describe the concern in words."}), 503
    _append_message("user", message or "(sent a photo)")
    paragraphs = [p.strip() for p in re.split(r"\n+", result["reply"]) if p.strip()]
    html_out = "".join(f"<p>{_html_escape(p)}</p>" for p in paragraphs)
    if result["urgency"] == "urgent":
        html_out += f"<p><strong>{_html_escape(_URGENT_NOTE)}</strong></p>"
    if result["usable"]:
        if result["question"]:
            html_out += f"<p>{_html_escape(result['question'])}</p>"
        html_out += ('<p class="info-note">Written by an AI vision model that has not been clinically tested. A photo '
                     "can mislead, so please show anything worrying to a doctor. The photo was not saved.</p>")
        if not symptom_tracker.is_active(_symptom_record()):
            session["open_consult"] = {"questions": int(bool(result["question"])), "turns": 1}
    reply_source.credit(result)
    _append_message("bot", f"<div class=\"answer\">{html_out}</div>", photo_reply=True)
    return jsonify({"ok": True, "messages": _rendered_history(), "ai_status": reply_source.status()})


def _benchmark_instrumentation_enabled() -> bool:
    return os.getenv('ANNA_BENCHMARK_INSTRUMENTATION', '0').strip().lower() in {'1', 'true', 'yes'}


@app.route('/product-image/<slug>', methods=['GET'])
def product_image(slug):
    """The mapped example product's photo, served from this origin (see app/clinical/product_examples)."""
    from app.clinical import product_examples
    found = product_examples.fetch_image(slug)
    if not found:
        return ("", 404)
    data, content_type = found
    response = app.response_class(data, mimetype=content_type)
    response.headers["Cache-Control"] = "public, max-age=86400"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.route('/healthz', methods=['GET'])
def healthz():
    """Liveness probe. Reports which worker process answered (for load-balancing checks)."""
    body = {'ok': True, 'worker_pid': os.getpid()}
    if _benchmark_instrumentation_enabled():
        body['groq'] = groq_stats()
    return jsonify(body)


_LIMITS = {"/chat": RateLimiter(60), "/image-analysis": RateLimiter(8)}      # requests a minute per client


@app.before_request
def _start_request_timer():
    g.request_started = time.perf_counter()


@app.before_request
def _limit_requests():
    limiter = _LIMITS.get(request.path)
    if limiter is None or app.config.get("TESTING") or os.environ.get("ANNA_RATE_LIMIT", "1") == "0":
        return None
    if limiter.allow(request.remote_addr or "unknown"):
        return None
    response = jsonify({"ok": False, "error": "too_many_requests",
                        "message": "Too many messages in a short time. Please wait a minute and try again."})
    response.headers["Retry-After"] = "60"
    return response, 429


@app.after_request
def _security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault("Content-Security-Policy",
                                "frame-ancestors 'none'; object-src 'none'; base-uri 'self'")
    if request.endpoint not in ("static", "product_image"):
        response.headers.setdefault("Cache-Control", "no-store")      # pages contain health information
    return response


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


_COOKIE_BUDGET = 3800   # browsers ignore cookies over 4,096 bytes, which would silently end the chat


@app.after_request
def _fit_session_cookie(response):
    """Drop the oldest chat messages until the signed session cookie fits the browser limit. The
    consultation state itself is small; the chat transcript is what grows."""
    try:
        if not session.modified or not session.get("chat_history"):
            return response
        serializer = app.session_interface.get_signing_serializer(app)
        if serializer is None:
            return response
        history = list(session["chat_history"])
        while len(serializer.dumps(dict(session))) > _COOKIE_BUDGET and len(history) > 2:
            history.pop(0)
            session["chat_history"] = history
        if len(history) > 2:
            return response
        # Still too large: drop the remaining transcript rather than lose the whole session.
        session["chat_history"] = history[-1:]
    except Exception:          # never fail a request over this
        app.logger.exception("Could not fit the session cookie")
    return response


@app.errorhandler(Exception)
def _handle_unexpected_error(error):
    if isinstance(error, HTTPException):
        if request.path == "/image-analysis" and error.code == 413:
            return jsonify({"ok": False, "error": "image_too_large",
                            "message": "Choose an image smaller than 5 MB."}), 413
        return error
    app.logger.exception("Unhandled error while processing %s", request.path)
    # Do not persist a half-applied turn: leaving the session unmodified means
    # no Set-Cookie is sent and the browser keeps its last consistent state.
    session.modified = False
    if request.path == '/chat':
        return jsonify({'ok': False, 'error': 'internal_error'}), 500
    return "Internal Server Error", 500


def run():
    """Serve with Waitress (a production WSGI server that also runs on Windows); ANNA_DEV_SERVER=1 uses
    Flask's development server. Listens on this computer only unless HOST says otherwise."""
    host, port = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", "5000"))
    if os.environ.get("ANNA_DEV_SERVER", "").strip().lower() not in ("1", "true", "yes"):
        try:
            from waitress import serve
        except ImportError:
            app.logger.warning("waitress is not installed; using the development server")
        else:
            print(f"Anna Balla is running at http://{host}:{port}", flush=True)
            serve(app, host=host, port=port, threads=int(os.environ.get("ANNA_THREADS", "8")))
            return
    app.run(debug=False, use_reloader=False, host=host, port=port)


if __name__ == '__main__':
    run()
