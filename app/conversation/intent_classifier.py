"""Context-aware intent recognition for Anna Balla.

Why a deterministic classifier (and not an LLM or a trained model):
  * Safety: routing decides whether a turn reaches the emergency path, so it
    must be predictable, testable and never depend on an external API.
  * No labelled training data exists for this domain.
  * It runs in microseconds inside each worker, keeping the PDC latency profile.

How it decides (in this order):
  1. Normalise informal spelling and typos (``im`` -> ``i'm``, ``fevr`` -> ``fever``).
  2. Extract features: who the subject is (self / third party / none), tense
     (current / past / hypothetical), speech act (question / statement), health
     topics and medicines mentioned, and emergency signals (re-using the existing
     deterministic symptom analyser, on both the raw and the normalised text).
  3. Apply ordered rules. Emergency signals in any first-person, third-party or
     subjectless *statement* always win; a pure educational question about an
     emergency topic is answered AND flagged so the reply carries emergency
     guidance. Intent classification therefore never suppresses an emergency.
  4. Use conversation context (last educational topic, whether a symptom
     conversation is active, a pending clarification) to resolve pronouns
     ("what causes it?") and short replies ("yes", "since yesterday").
"""

import difflib
import re
from dataclasses import dataclass, field

from app.conversation import health_info
from app.clinical.medicine_context import classify_medicine_intent
from app.conversation.symptom_analyzer import SYMPTOM_ALIASES, analyze_symptoms

GREETING = "greeting"
INTRODUCTION = "introduction"
GENERAL_INFO = "general_info"
SYMPTOM_REPORT = "symptom_report"
THIRD_PARTY = "third_party"
PAST_SYMPTOM = "past_symptom"
FOLLOW_UP = "follow_up"
MEDICINE_INFO = "medicine_info"
EMERGENCY = "emergency"
UNCLEAR = "unclear"
SMALL_TALK = "small_talk"

INTENTS = (GREETING, INTRODUCTION, GENERAL_INFO, SYMPTOM_REPORT, THIRD_PARTY, PAST_SYMPTOM,
           FOLLOW_UP, MEDICINE_INFO, EMERGENCY, UNCLEAR, SMALL_TALK)


@dataclass
class IntentResult:
    intent: str
    confidence: float = 0.8
    topic: str | None = None          # health_info topic key
    second_topic: str | None = None   # for "can X cause Y?"
    medicine: str | None = None       # health_info medicine key
    aspect: str = "summary"
    subject: str = "none"             # self | third_party | none
    relation: str | None = None       # "mother", "friend", ...
    temporal: str = "current"         # current | past | hypothetical
    name: str | None = None
    symptoms: list[str] = field(default_factory=list)
    emergency: bool = False           # emergency signal present
    emergency_note: bool = False      # educational answer must carry emergency guidance
    follow_up_kind: str | None = None  # "info" | "symptoms" | "clarification"
    small_talk_kind: str | None = None
    normalized: str = ""
    reasons: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- normalisation

_INFORMAL = {
    "im": "i'm", "iam": "i am", "ive": "i've", "id": "i'd", "ill": "i'll",
    "u": "you", "ur": "your", "r": "are", "pls": "please", "plz": "please",
    "wat": "what", "wht": "what", "wats": "what's", "whats": "what's", "watz": "what's",
    "hw": "how", "y": "why", "abt": "about", "bcoz": "because", "coz": "because",
    "dont": "don't", "cant": "can't", "doesnt": "doesn't", "isnt": "isn't", "didnt": "didn't",
    "hav": "have", "hve": "have", "hs": "has", "gt": "got", "thx": "thanks", "ty": "thanks",
    "tnx": "thanks", "hy": "hey", "hii": "hi", "hiii": "hi", "helo": "hello", "hellow": "hello",
    "hai": "hi", "nyc": "nice", "mom": "mother", "mum": "mother", "bro": "brother",
    "sis": "sister", "dad": "father", "feverish": "fever", "fevers": "fever",
    "headaches": "headache", "coughs": "cough", "breath": "breathe",
    "hed": "head", "haed": "head", "cof": "cough", "coff": "cough", "cogh": "cough",
    "caugh": "cough", "stomache": "stomach ache", "tummy": "stomach", "temp": "temperature",
    "recommand": "recommend", "recomend": "recommend", "reccomend": "recommend", "reccommend": "recommend",
    "meds": "medicines", "med": "medicine", "dr": "doctor", "abt": "about",
}

# Words the fuzzy matcher may correct towards (medical vocabulary only).
_VOCAB = sorted({
    "fever", "headache", "migraine", "cough", "coughing", "throat", "sneezing", "runny",
    "nausea", "vomiting", "diarrhea", "diarrhoea", "stomach", "abdominal", "dizzy", "dizziness",
    "fatigue", "tired", "tiredness", "rash", "itching", "itchy", "allergy", "allergies",
    "diabetes", "pressure", "asthma", "breathing", "breathe", "chest", "pain", "influenza",
    "paracetamol", "ibuprofen", "aspirin", "antibiotic", "antibiotics", "cetirizine",
    "symptoms", "symptom", "causes", "cause", "dehydration", "temperature", "medicine",
    "medicines", "infection", "stroke", "insomnia", "anxiety", "explain",
})
_PROTECTED = {"what", "with", "this", "that", "they", "them", "then", "have", "here", "there",
              "where", "when", "which", "would", "could", "should", "about", "after", "before",
              "please", "thanks", "hello", "hurts", "hurting", "since", "still", "every", "today",
              "night", "brother", "sister", "mother", "father", "friend", "people", "cures",
              "cured", "tired", "tried", "chess", "cheat", "these", "those", "their", "other",
              "feeling", "feel", "fine", "pains", "paint", "breath", "breathe", "cold", "colds",
              "case", "cases", "plain", "injection", "injections", "forever", "inspection", "infarction", "migration",
              "allergic", "pregnant", "diabetic", "asthmatic", "panadol", "brufen", "calpol"}


_BODY = (r"(?:head|neck|back|chest|stomach|tummy|belly|abdomen|side|hands?|wrists?|fingers?|thumbs?|arms?|elbows?|"
         r"shoulders?|legs?|thighs?|knees?|ankles?|foot|feet|heels?|toes?|hips?|joints?|muscles?|body)")
_PEN = r"(?:pen|pan|pane)"           # real words, so they need a body part next to them
_PAIN_TYPOS = (
    (re.compile(r"\b(?:pian|payn|pein|paim|paine)\b", re.IGNORECASE), "pain"),
    (re.compile(rf"\b{_PEN}(?= (?:in|on|at|around|near) (?:(?:my|the|both|this) )?(?:(?:right|left|upper|lower) )?"
                rf"{_BODY}\b)", re.IGNORECASE), "pain"),
    (re.compile(rf"(?<=\s)(?<!the )(?<!my ){_PEN}(?= since\b)", re.IGNORECASE), "pain"),
    (re.compile(rf"\b({_BODY}) {_PEN}\b", re.IGNORECASE), r"\1 pain"),
)
_REAL_PEN = re.compile(r"\b(?:hold\w*|held|us(?:e|ed|ing)|grip\w*|writ\w+|wrote|put|stuck|poked|stabbed|pricked|insulin|"
                       r"epi|injector|frying|cooking|hot)\b[^.!?]{0,30}\b(?:pen|pan|pane)\b", re.IGNORECASE)


def fix_pain_typos(text: str) -> str:
    """"There is a pen in my hand" -> "There is a pain in my hand", unless the message is about a real pen or pan."""
    text = text or ""
    fixed = _PAIN_TYPOS[0][0].sub("pain", text)
    if not _REAL_PEN.search(text):
        for pattern, word in _PAIN_TYPOS[1:]:
            fixed = pattern.sub(word, fixed)
    return fixed


def normalize(text: str) -> str:
    t = (text or "").lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"\s+", " ", t).strip()
    tokens = re.findall(r"[a-z']+|[0-9]+|[^\sa-z0-9']", t)
    out = []
    for tok in tokens:
        if tok in _INFORMAL:
            out.append(_INFORMAL[tok])
            continue
        if (re.fullmatch(r"[a-z]{4,}", tok) and tok not in _VOCAB and tok not in _PROTECTED):
            # Short words need a closer match to avoid turning ordinary words into symptoms.
            cutoff = 0.82 if len(tok) >= 5 else 0.88
            # A misspelling keeps its first letter. Without this rule "redness" became "tiredness", "ever" became
            # "fever" and "thing" became "itching": symptoms the patient never reported.
            close = difflib.get_close_matches(tok, [w for w in _VOCAB if w[0] == tok[0]], n=1, cutoff=cutoff)
            if close:
                out.append(close[0])
                continue
        out.append(tok)
    joined = " ".join(out)
    joined = re.sub(r"\s+([?.!,;:])", r"\1", joined)
    joined = re.sub(r"\b(i|you|it|that|what|he|she|they|we) ' (s|m|re|ve|ll|d)\b", r"\1'\2", joined)
    return joined


_NAHI = r"(?:nahi|nahin|nahe|nai|nhi|\u0646\u06c1\u06cc\u06ba)"
_URDU_NOT_SURE = re.compile(rf"(?:mujhe )?(?:pata|maloom|\u067e\u062a\u0627|\u067e\u062a\u06c1) {_NAHI}(?: hai)?")
_URDU_NO = re.compile(
    rf"(?:(?:ji|jee|\u062c\u06cc) )?{_NAHI}(?: (?:ji|jee|hai))?"
    rf"(?: (?:aisa |in (?:me|mein) se )?(?:kuch|koi)(?: bhi)? {_NAHI}(?: hai)?)?"
    rf"|(?:aisa |in (?:me|mein) se )?(?:kuch|koi)(?: bhi)? {_NAHI}(?: hai)?")
_URDU_YES = re.compile(r"(?:(?:ji|jee|\u062c\u06cc) )?(?:haan|han|haa|hanji|\u06c1\u0627\u06ba)(?: (?:ji|jee|hai|bilkul))?|ji|jee|bilkul")


_URDU_NUMBERS = {"ek": "one", "aik": "one", "do": "two", "teen": "three", "char": "four", "chaar": "four",
                 "panch": "five", "paanch": "five", "che": "six", "chay": "six", "saat": "seven", "das": "ten"}
_URDU_UNITS = {"din": "days", "dino": "days", "dinon": "days", "hafte": "weeks", "hafta": "weeks", "haftay": "weeks",
               "hafton": "weeks", "mahine": "months", "mahina": "months", "mahinay": "months", "ghante": "hours",
               "ghantay": "hours", "ghanton": "hours"}
_URDU_DURATION = re.compile(rf"\b(\d{{1,3}}|{'|'.join(_URDU_NUMBERS)}) ({'|'.join(_URDU_UNITS)}) se\b", re.IGNORECASE)
_URDU_SINCE = ((re.compile(r"\bkal raat se\b", re.IGNORECASE), "since last night"),
               (re.compile(r"\b(?:aaj )?subah se\b", re.IGNORECASE), "since this morning"),
               (re.compile(r"\bkal se\b", re.IGNORECASE), "since yesterday"),
               (re.compile(r"\baaj se\b", re.IGNORECASE), "since today"))


def urdu_duration(text: str) -> str:
    """"do din se" -> "since two days", so that the rules know when a symptom started."""
    def english(match):
        number, unit = match[1].lower(), _URDU_UNITS[match[2].lower()]
        number = _URDU_NUMBERS.get(number, number)
        return f"since {number} {unit[:-1] if number in ('one', '1') else unit}"
    text = _URDU_DURATION.sub(english, text or "")
    for pattern, phrase in _URDU_SINCE:
        text = pattern.sub(phrase, text)
    return text


def urdu_short_answer(text: str) -> str:
    """A short Urdu or Roman Urdu yes/no/don't know in English; any other text is returned unchanged."""
    plain = re.sub(r"\s+", " ", re.sub(r"[^\w\s]|\u06d4|\u060c", " ", (text or "").lower())).strip()
    if _URDU_NOT_SURE.fullmatch(plain):
        return "not sure"
    if _URDU_NO.fullmatch(plain):
        return "no, none of those"
    return "yes" if _URDU_YES.fullmatch(plain) else text


# ---------------------------------------------------------------- feature patterns

SALAM = (r"(?:as+-?\s*sala+m+(?:\s*[-']?\s*(?:u|o|o-|ul|ulaikum)?\s*[-']?\s*"
         r"(?:a?lai?kum|alaykum|alykum|alekum|alaikom|alaikoum))?|salaa?m|aoa|slm)")
_GREETING_ONLY = re.compile(
    rf"^(?:(?:hi|hey|hello|hiya|yo|{SALAM}|greetings|good\s+"
    r"(?:morning|afternoon|evening|day))(?:\s*,?\s*(?:there|anna(?:\s+balla)?|again|doctor|doc|sir|"
    r"madam|ma'am))?[\s!.,]*)+$")
_GREETING_PREFIX = re.compile(
    rf"^(?:hi|hey|hello|hiya|{SALAM}|good\s+(?:morning|afternoon|evening))(?:\s*,?\s*(?:there|anna"
    r"(?:\s+balla)?|doctor|doc|sir|madam))?[\s,!.]+")
_SALAM_START = re.compile(rf"^\s*{SALAM}\b", re.IGNORECASE)


def starts_with_salam(text: str) -> bool:
    return bool(_SALAM_START.search((text or "").lower()))

_NAME_PATTERNS = [
    re.compile(r"\bmy name(?:'s| is)\s+(?P<name>[a-z][a-z'\-]+(?:\s+[a-z][a-z'\-]+)?)"),
    re.compile(r"\b(?:you can |u can )?call me\s+(?P<name>[a-z][a-z'\-]+(?:\s+[a-z][a-z'\-]+)?)"),
    re.compile(r"\b(?:i'm|i am|this is|it's)\s+(?P<name>[a-z][a-z'\-]+(?:\s+[a-z][a-z'\-]+)?)"
               r"\s*(?:here)?\s*[.!]*$"),
    re.compile(r"^(?:i'm|i am)\s+(?P<name>[a-z][a-z'\-]+)\s*[,.!]\s*"),
]
_NOT_NAMES = {
    "a", "an", "the", "not", "so", "very", "really", "just", "also", "still", "too", "fine", "ok",
    "okay", "good", "great", "well", "sick", "ill", "unwell", "tired", "sad", "happy", "worried",
    "scared", "afraid", "anxious", "stressed", "new", "here", "back", "sorry", "feeling", "having",
    "suffering", "experiencing", "getting", "going", "trying", "looking", "worried", "confused",
    "bored", "hungry", "thirsty", "cold", "hot", "pregnant", "diabetic", "asthmatic", "allergic",
    "in", "at", "from", "on", "with", "fever", "dizzy", "nauseous", "nauseated", "coughing",
    "sneezing", "vomiting", "bleeding", "hurt", "hurting", "done", "alright", "better", "worse",
    "weak", "exhausted", "awake", "alone", "concerned", "curious", "interested", "wondering",
    "male", "female", "student", "doctor", "nurse", "patient", "him", "her", "them", "it", "that",
    "this", "there", "your", "you", "my", "about", "glad", "nice", "pleased", "allergy",
    "thankful", "grateful", "dying", "fat", "overweight", "years", "year", "old", "age",
}
_INTRO_NO_NAME = re.compile(
    r"^(?:i'm|i am) new(?: here| to this)?\b|^(?:it's |it is )?(?:nice|glad|good|pleased) "
    r"(?:to )?(?:meet|meeting) (?:you|u)\b|^nice meeting you\b|^first time here\b")

_SMALL_TALK = [
    ("thanks", re.compile(r"^(?:ok(?:ay)?\s*,?\s*)?(?:thanks?(?: you)?(?: so much| a lot)?|thank u|"
                          r"thankyou|cheers|much appreciated|great,? thanks?)[\s!.]*$")),
    ("bye", re.compile(r"^(?:ok(?:ay)?\s*,?\s*)?(?:bye|goodbye|see you|see ya|good night|take care)"
                       r"\b.*$")),
    ("how_are_you", re.compile(r"^(?:and )?how are you(?: doing)?(?: today)?\??[\s!.]*$|"
                               r"^how's it going\??$|^what's up\??$")),
    ("who_are_you", re.compile(r"^(?:who|what) are you\??$|^are you (?:a )?(?:bot|robot|human|"
                               r"real|ai|doctor)\??$|^what is your name\??$|^what's your name\??$")),
    ("capabilities", re.compile(r"^(?:what|how) (?:can|do) you (?:do|help(?: me)?(?: with)?)\??$|"
                                r"^help\??$|^what do you do\??$")),
    ("ack", re.compile(r"^(?:ok(?:ay)?|cool|great|nice|alright|got it|i see|hmm+|sure|fine)"
                       r"[\s!.]*$")),
]

_RELATIONS = (r"mother|father|son|daughter|brother|sister|friend|wife|husband|child|kid|baby|"
              r"grandmother|grandfather|grandma|grandpa|aunt|uncle|cousin|partner|colleague|"
              r"boss|neighbou?r|roommate|boyfriend|girlfriend|parents?|children|kids|nephew|niece")
_THIRD_PARTY = re.compile(
    rf"\b(?:my|our|his|her)\s+(?:little\s+|older\s+|younger\s+|best\s+)?(?P<relation>{_RELATIONS})\b"
    rf"|\b(?P<pronoun>he|she|they)\s+(?:has|have|is|are|was|feels?|keeps?|can't|cannot|had)\b")
_SELF = re.compile(
    r"\b(?:i|i'm|i've|i'd|i'll|me|my|myself|mine)\b")
_SELF_ASSERTION = re.compile(
    r"\b(?:i(?:'ve| have)?\s+(?:have|got|get|had|feel|felt|am|keep|started|start|been|"
    r"suffer|suffering|experience|experiencing|caught|developed|woke up|can't|cannot|also)|"
    r"i'm\s+(?:having|feeling|suffering|experiencing|getting|coughing|sneezing|vomiting|"
    r"so|very|really|still|now|also|a bit|sick|ill|unwell|dizzy|nauseous|tired|bleeding)|"
    r"my\s+(?:(?:left|right)\s+)?(?:head|stomach|tummy|belly|throat|chest|back|ear|ears|tooth|teeth|eye|eyes|nose|"
    r"skin|body|leg|legs|arm|arms|joints?|muscles?|neck|temperature|hands?|wrists?|fingers?|thumbs?|"
    r"elbows?|shoulders?|knees?|ankles?|foot|feet|toes?|hips?)\b|"
    r"(?:hurts|aching|is sore|is pounding) me|"
    # "I'm shivering", "I'm shaking"; and "it burns / hurts / stings when I pee"
    r"i'm\s+\w+ing\b|it\s+(?:burns|hurts|stings|aches)\s+when\s+i\b)")
_BODY_PAIN = re.compile(
    r"\bmy\s+(?P<part>head|stomach|tummy|belly|throat|chest|back|ear|ears|tooth|teeth|eye|eyes|"
    r"neck|legs?|arms?|joints?|muscles?|body)\s+(?:is\s+|are\s+|keeps\s+|has\s+been\s+)?"
    r"(?:hurts?|hurting|aches?|aching|sore|pounding|killing me|burning|in pain|painful)")
_BODY_PART_SYMPTOM = {
    "head": "headache", "stomach": "abdominal pain", "tummy": "abdominal pain",
    "belly": "abdominal pain", "throat": "sore throat", "chest": "chest pain",
    "body": "body aches", "muscles": "body aches", "muscle": "body aches",
}

_QUESTION_START = re.compile(
    r"^(?:what|what's|whats|why|how|when|where|which|who|is|are|can|could|does|do|did|should|"
    r"would|will|may|explain|describe|define|tell me|teach me|help me understand|i want to know|"
    r"i'd like to know|i would like to know|could you explain|can you explain|can you tell me|"
    r"any idea|is it true)\b")
_INFO_REQUEST = re.compile(
    r"\b(?:what (?:is|are|was|causes?|happens|does|do)|what's|why (?:do|does|is|are|would|can)|"
    r"how (?:do|does|is|are|can|to|long|common|serious)|explain|describe|define|tell me about|"
    r"information (?:about|on)|info (?:about|on)|learn about|know about|meaning of|definition of|"
    r"symptoms of|signs of|causes of|cause of|types of|is .{1,40} contagious|"
    r"can .{1,40} cause|does .{1,40} cause|difference between)\b")
_HYPOTHETICAL = re.compile(r"\b(?:if|when|whenever|in case)\s+(?:i|you|someone|somebody|a person|"
                           r"people|my|a child|kids|children)\b|\bshould i\b.*\bif\b")
_PAST = re.compile(
    r"\b(?:used to|ago|last (?:week|month|year)|previously|in the past|a while back|"
    r"disappeared|went away|has gone|is gone|are gone|got better|resolved|recovered|"
    r"no longer|not anymore|stopped)\b")
_PAST_HAD = re.compile(r"\b(?:i|we)\s+had\b")
_PRESENT_MARKERS = re.compile(
    r"\b(?:now|still|currently|right now|at the moment|today|since|for the (?:past|last)|"
    r"have had|has had|i've had|i have|i'm|keeps|ongoing|again)\b")
_DURATION_OR_COURSE = re.compile(
    r"\b(?:since|for \d+|for (?:a|two|three|few|several) (?:days?|hours?|weeks?)|started|began|"
    r"yesterday|last night|this morning|today|ago|days?|hours?|getting (?:better|worse)|"
    r"worse|better|spreading|the same|on and off|comes and goes)\b")
_PRONOUN_REF = re.compile(r"\b(?:it|this|that|they|them|these|those|its|it's|the condition|"
                          r"this condition|that condition)\b")
_ELLIPTICAL = re.compile(
    r"^(?:and|what about|how about|and what about|also)?\s*(?:the\s+)?(?:causes?|symptoms?|"
    r"signs?|treatment|prevention|risks?|why|how come|is it serious|is it contagious|"
    r"when should i (?:worry|see a doctor)|how (?:is it|do you) (?:treated|prevent it|treat it))"
    r"\s*\??$")
_AFFIRM = re.compile(r"^(?:yes|yeah|yep|yup|ya|y|sure|correct|right|i do|i am|i have|still|"
                     r"it's me|me|myself|for me|i'm the one|yes i (?:do|am|have)|"
                     r"yes,? (?:still|it's me|me|myself)|still have it|i still have it)\b")
_ONSET_ONLY = re.compile(r"^(?:it |i've had it |i have had it )?(?:started |began |since |from |for )?(?:about |around )?"
                         r"(?:today|yesterday|last night|this (?:morning|afternoon|evening)|tonight|"
                         r"(?:\d+|a|an|one|two|three|four|five|six|seven|a few|a couple of) "
                         r"(?:hours?|days?|weeks?)(?: ago)?)\W*$")
_NEGATE = re.compile(r"^(?:no|nope|nah|not really|no it's gone|it's gone|gone|not anymore|"
                     r"no longer|it went away|just curious|general|information|info|"
                     r"just (?:info|information|asking|wondering)|i'm just asking)\b")

_ASPECT_PATTERNS = [
    ("relation", re.compile(r"\b(?:can|could|does|do|will|is)\s+.{1,40}\s+(?:cause|causes|lead to|"
                            r"give you|trigger|result in)\b|\blinked to\b|\brelated to\b")),
    ("causes", re.compile(r"\b(?:causes?|caused|why do|why does|why would|why am|why is|reasons?|"
                          r"what leads to|triggers?|risk factors?|how do (?:people|you) get|"
                          r"how does .{1,20} happen|how come)\b")),
    ("symptoms", re.compile(r"\b(?:symptoms?|signs?|how do (?:i|you) know|what does .{1,25} feel|"
                            r"feel like|look like)\b")),
    ("seek_care", re.compile(r"\b(?:when (?:should|do|to) .{0,20}(?:doctor|worry|hospital|help)|"
                             r"serious|dangerous|emergency|worried about|see a doctor|"
                             r"is it bad|should i worry)\b")),
    ("prevention", re.compile(r"\b(?:prevent|prevention|avoid getting|reduce (?:the )?risk|"
                              r"stop getting|protect)\b")),
    ("care", re.compile(r"\b(?:treat|treatment|treated|manage|management|cure|get rid|helps?|"
                        r"relieve|relief|remed(?:y|ies)|what to do|what should (?:i|you) do|"
                        r"home care|recover|recovery|how to deal)\b")),
    ("overview", re.compile(r"\b(?:explain|tell me about|describe|information|info|learn|"
                            r"know about|overview)\b")),
]
_PRODUCT_REFERENCE = re.compile(
    r"\b(?:this|that|it|these|those|them|the (?:medicine|product|tablets?|syrup)|"
    r"first|second|third|1st|2nd|3rd)\b")
_MEDICINE_INFO_CUE = re.compile(
    r"\b(?:tell me about|what is|what's|what are|info(?:rmation)? (?:about|on)|about|"
    r"side effects?|used for|dosage|dose|usage|is .{1,30} safe|how does .{1,30} work)\b")
_MEDICINE_ASPECTS = [
    ("side_effects", re.compile(r"\b(?:side effects?|adverse|reactions?|safe|risks?|dangerous)\b")),
]


def _detect_aspect(text: str) -> str:
    for name, pattern in _ASPECT_PATTERNS:
        if pattern.search(text):
            return name
    return "summary"


_STATE_VERBS = frozenset((
    "drooling", "vomiting", "bleeding", "coughing", "sneezing", "shaking", "shivering", "sweating",
    "wheezing", "fainting", "itching", "burning", "aching", "choking", "struggling", "suffering",
    "feeling", "having", "getting", "hurting", "dying", "gasping", "panting", "fine", "okay", "sick",
))


def _extract_name(text: str) -> str | None:
    for pattern in _NAME_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        words = match.group("name").split()
        clean = []
        for word in words:
            if word in _NOT_NAMES or word in _INFORMAL.values() or len(word) < 2:
                break
            if pattern is not _NAME_PATTERNS[0] and word in _STATE_VERBS:
                break         # "I'm drooling", "I'm vomiting" describe the patient, not a name
            if any(word in alias.split() for aliases in SYMPTOM_ALIASES.values() for alias in aliases):
                break
            clean.append(word)
        if clean:
            return " ".join(w[0].upper() + w[1:] for w in clean[:2])
    return None


# "My throat is very sore" / "my throat hurts": a symptom report the fixed aliases miss.
_THROAT_REPORT = re.compile(r"\bthroat (?:is |feels |has been )?(?:very |really |so |quite |a bit |a little |"
                            r"extremely )?(?:sore|painful|scratchy|raw|hurting|hurts|aching|irritated)\b")


def _symptoms_in(text: str):
    analysis = analyze_symptoms(text)
    symptoms = list(dict.fromkeys(analysis.confirmed + analysis.suspected + analysis.negated))
    if _THROAT_REPORT.search(text) and "sore throat" not in symptoms:
        symptoms.append("sore throat")
    for match in _BODY_PAIN.finditer(text):
        mapped = _BODY_PART_SYMPTOM.get(match.group("part"), f"{match.group('part')} pain")
        if mapped not in symptoms:
            symptoms.append(mapped)
    return analysis, symptoms


def classify(message: str, context: dict | None = None, extra_medicine_names=()) -> IntentResult:
    """Classify one user message given conversation context.

    context keys (all optional):
      last_topic        health_info topic key of the last educational answer
      symptom_active    True while a personal symptom conversation is ongoing
      pending           {"type": "past"|"self_or_info", "symptoms": [...], "topic": key}
      known_name        name already stored for this session
    """
    context = context or {}
    raw = (message or "").strip()
    text = normalize(raw)
    result = IntentResult(intent=UNCLEAR, normalized=text)
    if not text:
        result.reasons.append("empty")
        return result

    core = _GREETING_PREFIX.sub("", text).strip() or text
    is_question = raw.rstrip().endswith("?") or bool(_QUESTION_START.search(core))
    info_request = bool(_INFO_REQUEST.search(core))
    hypothetical = bool(_HYPOTHETICAL.search(core))

    # --- emergency signals: union of raw and normalised analysis (never weaker than before)
    raw_analysis = analyze_symptoms(raw)
    analysis, symptoms = _symptoms_in(core)
    emergency_confirmed = set(raw_analysis.emergency_signals) | set(analysis.emergency_signals)
    emergency_suspected = (set(raw_analysis.suspected_emergency_signals)
                           | set(analysis.suspected_emergency_signals))
    if _BODY_PAIN.search(core) and "chest pain" in symptoms:
        emergency_confirmed.add("chest pain")
    result.symptoms = symptoms
    result.emergency = bool(emergency_confirmed or emergency_suspected)

    mentions = health_info.find_mentions(core)
    topics = [key for _, kind, key in mentions if kind == "topic"]
    medicines = [key for _, kind, key in mentions if kind == "medicine"]
    extra_hit = None
    if _MEDICINE_INFO_CUE.search(core):
        # Catalogue brand names include ordinary words ("cheer", "blink"); only treat
        # one as a medicine when the message actually asks about it.
        words = set(re.findall(r"[a-z]+", core))
        extra_hit = next((n for n in extra_medicine_names if n in words), None)
    result.topic = topics[0] if topics else None
    result.second_topic = topics[1] if len(topics) > 1 else None
    result.medicine = medicines[0] if medicines else None
    if not result.topic and symptoms:
        result.topic = _topic_for_symptom(symptoms[0])

    third = _THIRD_PARTY.search(core)
    self_assert = bool(_SELF_ASSERTION.search(core)) or bool(_BODY_PAIN.search(core))
    if third and (third.group("relation") or third.group("pronoun")):
        result.relation = third.group("relation") or None
    if third and not re.search(r"\b(?:i|i'm|i've)\s+(?:have|feel|am|got|also|too)\b", core):
        result.subject = "third_party"
    elif self_assert:
        result.subject = "self"
    past = bool(_PAST.search(core)) or (
        bool(_PAST_HAD.search(core)) and not _PRESENT_MARKERS.search(core.replace("i had", "")))
    result.temporal = "hypothetical" if hypothetical else ("past" if past else "current")
    result.aspect = _detect_aspect(core)
    pure_info_question = (is_question or info_request) and (
        result.subject == "none" or hypothetical) and not (
        self_assert and not hypothetical)

    pending = context.get("pending") or {}

    # 1) Emergency: any statement (self / third party / subjectless) with an emergency signal.
    #    A pure educational question ("what is chest pain?") is answered instead,
    #    but always carries emergency guidance (emergency_note).
    if result.emergency and not pure_info_question:
        result.intent = EMERGENCY
        result.confidence = 0.95
        result.reasons.append("emergency signal in a statement")
        return result
    if result.emergency:
        result.emergency_note = True

    # 2) Pending clarification answers
    if pending.get("type") in ("past", "self_or_info") and len(core.split()) <= 8:
        # "fever" -> "are you experiencing it yourself?" -> "today" / "since 2 days": telling us
        # when it started is a yes.
        if _AFFIRM.search(core) or (pending.get("type") == "self_or_info" and _ONSET_ONLY.match(core)):
            result.intent = SYMPTOM_REPORT
            result.subject = "self"
            result.temporal = "current"
            result.symptoms = list(pending.get("symptoms") or symptoms)
            result.follow_up_kind = "clarification"
            result.reasons.append("affirmed pending clarification")
            return result
        if _NEGATE.search(core):
            result.intent = FOLLOW_UP
            result.follow_up_kind = "clarification"
            result.topic = pending.get("topic") or result.topic
            result.reasons.append("declined pending clarification")
            return result

    # 3) Greetings and introductions
    if _GREETING_ONLY.match(text):
        result.intent = GREETING
        result.confidence = 0.95
        return result
    name = _extract_name(core)
    if name:
        result.name = name
    has_health_content = bool(symptoms or topics or medicines or result.emergency)
    if (name and not has_health_content) or (_INTRO_NO_NAME.search(core) and not has_health_content):
        result.intent = INTRODUCTION
        result.confidence = 0.9 if name else 0.8
        return result

    # 4) Small talk
    for kind, pattern in _SMALL_TALK:
        if pattern.match(core) and not has_health_content:
            result.intent = SMALL_TALK
            result.small_talk_kind = kind
            return result

    # 5) Medicines
    med_intent = classify_medicine_intent(raw)
    if (result.medicine or extra_hit) and not (self_assert and symptoms and not is_question):
        result.intent = MEDICINE_INFO
        for name_, pattern in _MEDICINE_ASPECTS:
            if pattern.search(core):
                result.aspect = name_
        result.reasons.append("medicine named")
        return result
    product_reference = bool(context.get("products_displayed")) and bool(_PRODUCT_REFERENCE.search(core))
    if med_intent in ("side_effects", "indication") and not product_reference:
        med_intent = None   # e.g. "does stress cause headaches?" is not about a medicine
    if med_intent:
        result.intent = MEDICINE_INFO
        result.aspect = med_intent
        result.reasons.append(f"medicine intent: {med_intent}")
        return result

    # 6) Educational questions (including hypotheticals: "what should I do if I have a fever?")
    if pure_info_question and (topics or symptoms):
        result.intent = GENERAL_INFO
        if not result.topic and symptoms:
            result.topic = _topic_for_symptom(symptoms[0])
        if result.aspect == "relation" and not result.second_topic:
            result.aspect = "causes"
        result.reasons.append("question about a health topic")
        return result

    # 7) Contextual follow-up questions ("what causes it?", "and the symptoms?")
    aspect_only = is_question and result.aspect in ("causes", "symptoms", "care", "prevention",
                                                     "seek_care") and not self_assert
    if (is_question or _ELLIPTICAL.match(core)) and not topics and not symptoms and (
            _PRONOUN_REF.search(core) or _ELLIPTICAL.match(core) or aspect_only):
        last = context.get("last_topic")
        if last:
            result.intent = FOLLOW_UP
            result.follow_up_kind = "info"
            result.topic = last
            if result.aspect == "summary":
                result.aspect = "overview"
            result.emergency_note = health_info.emergency_topic(last)
            result.reasons.append("pronoun resolved to last topic")
            return result
        if context.get("symptom_active"):
            result.intent = FOLLOW_UP
            result.follow_up_kind = "info"
            result.topic = context.get("symptom_topic")
            result.reasons.append("pronoun resolved to reported symptom")
            return result

    # 8) Third-party and past symptoms
    if symptoms and result.subject == "third_party":
        result.intent = THIRD_PARTY
        result.reasons.append(f"symptom belongs to {result.relation or 'someone else'}")
        return result
    if symptoms and result.temporal == "past" and result.subject != "third_party":
        result.intent = PAST_SYMPTOM
        result.reasons.append("past-tense symptom")
        return result

    # 9) Personal symptom reports
    if symptoms and (self_assert or analysis.duration or len(symptoms) > 1
                     or context.get("symptom_active")):
        result.intent = SYMPTOM_REPORT
        result.subject = "self"
        result.reasons.append("first-person or contextual symptom report")
        return result
    if context.get("symptom_active") and (
            _DURATION_OR_COURSE.search(core) or _AFFIRM.search(core) or _NEGATE.search(core)
            or re.match(r"^(?:i|it|also|and|now|but)\b", core)):
        result.intent = SYMPTOM_REPORT
        result.follow_up_kind = "symptoms"
        result.reasons.append("continues the active symptom conversation")
        return result

    # 10) General questions without a known topic but clearly health related
    if (is_question or info_request) and (topics or re.search(
            r"\b(?:disease|condition|illness|infection|virus|health|healthy|body|blood|heart|"
            r"lungs?|kidneys?|liver|brain|vitamin|cancer|covid|pain|doctor|immune|calories|"
            r"cholesterol|pregnan\w*|vaccin\w*|bmi|weight|medical)\b", core)):
        result.intent = GENERAL_INFO
        result.reasons.append("health question without a curated topic")
        return result

    # 11) Ambiguous: a bare symptom or topic word with no subject or question
    if symptoms or topics:
        result.intent = UNCLEAR
        result.topic = result.topic or (_topic_for_symptom(symptoms[0]) if symptoms else None)
        result.reasons.append("symptom mentioned without saying who has it")
        return result

    if self_assert and re.search(r"\b(?:sick|ill|unwell|not (?:feeling )?well|bad|terrible|awful|"
                                 r"off|weak)\b", core):
        result.intent = SYMPTOM_REPORT
        result.subject = "self"
        result.reasons.append("feels unwell without a named symptom")
        return result

    if is_question:
        result.intent = UNCLEAR
        result.reasons.append("question outside the health scope or unclear")
        return result
    result.intent = UNCLEAR
    result.reasons.append("no recognised intent")
    return result


_SYMPTOM_TO_TOPIC = {
    "flu-like illness": "flu", "fever": "fever", "headache": "headache", "cough": "cough",
    "sore throat": "sore throat", "sneezing": "allergies", "nasal congestion": "common cold",
    "runny nose": "common cold", "nausea": "nausea", "vomiting": "nausea",
    "diarrhea": "diarrhea", "abdominal pain": "abdominal pain", "chest pain": "chest pain",
    "trouble breathing": "asthma", "rash": "rash", "itching": "rash",
    "urinary burning": "uti", "fatigue": "fatigue", "dizziness": "dizziness",
    "body aches": "flu",
    # symptom_tracker keys
    "throat discomfort": "sore throat", "cold symptoms": "common cold", "chills": "fever",
    "loss of appetite": "nausea",
}


def _topic_for_symptom(symptom: str) -> str | None:
    return _SYMPTOM_TO_TOPIC.get(symptom)


def topic_for_symptom(symptom: str) -> str | None:
    return _topic_for_symptom(symptom)
