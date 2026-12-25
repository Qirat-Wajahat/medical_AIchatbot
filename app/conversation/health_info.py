"""Curated, general health-education content for Anna Balla.

Educational answers are composed locally from this knowledge base so they are
fast, deterministic and reviewable. Content is deliberately general: it never
diagnoses, never gives personal doses, and always points to professional care
when warning signs apply.
"""

import re
from html import escape

ASPECTS = ("summary", "causes", "symptoms", "care", "seek_care", "prevention")

# Each topic: aliases (matched as whole words, plural-tolerant), and text per aspect.
TOPICS = {
    "fever": {
        "title": "Fever",
        "aliases": ("fever", "high temperature", "temperature", "pyrexia", "bukhar"),
        "summary": "A fever is a temporary rise in body temperature, usually above about 38 °C "
                   "(100.4 °F). It is most often the body's natural response to an infection.",
        "causes": ["Viral infections such as colds and flu",
                   "Bacterial infections, for example of the throat, ears or urinary tract",
                   "Inflammatory conditions, heat exhaustion, or a reaction to some vaccines or medicines"],
        "symptoms": ["Feeling hot, or alternating chills and sweating", "Headache and muscle aches",
                     "Tiredness, weakness and reduced appetite"],
        "care": ["Rest and drink plenty of fluids", "Wear light clothing and keep the room comfortable",
                 "Fever-reducing medicines exist, but follow the package leaflet or a pharmacist's advice"],
        "seek_care": ["A temperature of 39.4 °C (103 °F) or higher, or a fever lasting more than 3 days",
                      "Any fever in a baby under 3 months",
                      "Stiff neck, confusion, a rash that does not fade when pressed, or difficulty breathing"],
        "prevention": ["Wash hands regularly", "Keep vaccinations up to date",
                       "Avoid close contact with people who are unwell"],
    },
    "headache": {
        "title": "Headache",
        "aliases": ("headache", "head ache", "head pain", "tension headache"),
        "summary": "A headache is pain or pressure anywhere in the head. Most headaches are not "
                   "serious and are linked to tension, dehydration, lack of sleep or common illnesses.",
        "causes": ["Stress and muscle tension", "Dehydration or skipped meals",
                   "Poor or too little sleep, and long screen time",
                   "Colds, flu, fever or sinus congestion", "Migraine, or caffeine withdrawal"],
        "symptoms": ["Dull, pressing or throbbing pain", "Sensitivity to light or noise with some types",
                     "Neck or shoulder tension"],
        "care": ["Rest in a quiet, dim room", "Drink water and eat regular meals",
                 "Gentle neck and shoulder stretches; take screen breaks"],
        "seek_care": ["A sudden, severe 'worst ever' headache",
                      "Headache with fever and stiff neck, confusion, weakness, or trouble speaking",
                      "Headache after a head injury, or headaches that keep getting worse"],
        "prevention": ["Stay hydrated and keep regular sleep", "Manage stress and take regular breaks",
                       "Limit alcohol and keep caffeine intake steady"],
    },
    "migraine": {
        "title": "Migraine",
        "aliases": ("migraine",),
        "summary": "A migraine is a type of recurring headache, often one-sided and throbbing, that "
                   "can come with nausea and sensitivity to light or sound.",
        "causes": ["Genetic tendency", "Triggers such as stress, poor sleep, skipped meals, "
                   "hormonal changes, bright light or certain foods"],
        "symptoms": ["Moderate to severe throbbing pain", "Nausea or vomiting",
                     "Sensitivity to light and sound", "Sometimes visual 'aura' before the pain"],
        "care": ["Rest in a dark, quiet room", "Keep a diary to identify triggers",
                 "A doctor can discuss suitable treatment if attacks are frequent"],
        "seek_care": ["A new pattern of headaches, or the worst headache of your life",
                      "Weakness, numbness, confusion or trouble speaking"],
    },
    "common cold": {
        "title": "Common cold",
        "aliases": ("common cold", "cold", "colds"),
        "summary": "The common cold is a mild viral infection of the nose and throat. It usually "
                   "gets better on its own within 7 to 10 days.",
        "causes": ["Viruses, most often rhinoviruses, spread by droplets and touching surfaces"],
        "symptoms": ["Runny or blocked nose and sneezing", "Sore throat and cough",
                     "Mild tiredness, sometimes a low fever"],
        "care": ["Rest, fluids and warm drinks", "Saline sprays or steam can ease congestion"],
        "seek_care": ["Symptoms lasting more than 10 days or getting worse",
                      "High fever, difficulty breathing or chest pain"],
        "prevention": ["Wash hands often", "Avoid touching your face", "Cover coughs and sneezes"],
    },
    "flu": {
        "title": "Influenza (flu)",
        "aliases": ("flu", "influenza"),
        "summary": "Influenza (flu) is a contagious viral infection of the nose, throat and lungs. "
                   "It usually starts suddenly and feels more severe than a cold.",
        "causes": ["Influenza viruses spread through droplets when people cough, sneeze or talk"],
        "symptoms": ["Sudden fever and chills", "Muscle aches and headache",
                     "Tiredness, dry cough and sore throat"],
        "care": ["Rest at home and drink plenty of fluids",
                 "People at higher risk should contact a doctor early, as treatment may help"],
        "seek_care": ["Difficulty breathing or chest pain", "Confusion, or severe weakness",
                      "Symptoms that improve and then return worse"],
        "prevention": ["A yearly flu vaccine", "Hand washing and staying home when unwell"],
    },
    "cough": {
        "title": "Cough",
        "aliases": ("cough", "coughing", "coughs"),
        "summary": "A cough is a reflex that clears the airways of mucus and irritants. Most coughs "
                   "come from colds or flu and settle within about three weeks.",
        "causes": ["Colds, flu and other respiratory infections", "Allergies or asthma",
                   "Smoke, dust or other irritants", "Acid reflux"],
        "symptoms": ["Dry or chesty (mucus-producing) cough", "Sore throat or chest discomfort from coughing"],
        "care": ["Warm drinks, honey (not for babies under 1 year) and rest",
                 "Avoid smoke and other irritants"],
        "seek_care": ["Coughing up blood, or difficulty breathing",
                      "A cough lasting more than 3 weeks", "Chest pain, or high fever"],
    },
    "sore throat": {
        "title": "Sore throat",
        "aliases": ("sore throat", "throat pain", "pharyngitis"),
        "summary": "A sore throat is pain or irritation of the throat, most often caused by a viral "
                   "infection such as a cold. It usually improves within a week.",
        "causes": ["Viral infections", "Sometimes bacterial infection (for example strep throat)",
                   "Dry air, smoke or shouting"],
        "symptoms": ["Pain when swallowing", "Scratchy or dry throat", "Swollen glands in the neck"],
        "care": ["Warm drinks, rest and staying hydrated", "Gargling with warm salt water (adults)"],
        "seek_care": ["Difficulty swallowing or breathing", "Drooling, or a muffled voice",
                      "Symptoms lasting more than a week, or a high fever"],
    },
    "allergies": {
        "title": "Allergies",
        "aliases": ("allergy", "allergies", "allergic", "hay fever"),
        "summary": "An allergy is when the immune system overreacts to something usually harmless, "
                   "such as pollen, dust, pet dander or certain foods.",
        "causes": ["The immune system wrongly treats a harmless substance (an allergen) as a threat",
                   "Family history makes allergies more likely",
                   "Common allergens include pollen, dust mites, mould, pets, foods and insect stings"],
        "symptoms": ["Sneezing, runny or blocked nose", "Itchy, watery eyes",
                     "Skin rash or hives", "Wheezing in some people"],
        "care": ["Avoid known triggers where possible",
                 "Antihistamines are commonly used; a pharmacist can advise what suits you"],
        "seek_care": ["Swelling of the lips, tongue or throat, or difficulty breathing — this can be "
                      "anaphylaxis and is an emergency"],
    },
    "asthma": {
        "title": "Asthma",
        "aliases": ("asthma",),
        "summary": "Asthma is a long-term condition in which the airways become inflamed and narrow, "
                   "making breathing harder at times.",
        "causes": ["Airway sensitivity, often with a family history of asthma or allergies",
                   "Triggers include colds, allergens, smoke, cold air and exercise"],
        "symptoms": ["Wheezing", "Shortness of breath", "Chest tightness", "Cough, often at night"],
        "care": ["Follow a personal asthma plan agreed with a doctor", "Avoid known triggers"],
        "seek_care": ["Severe breathlessness, difficulty speaking, or blue lips — call emergency services",
                      "Reliever inhaler not helping"],
    },
    "diabetes": {
        "title": "Diabetes",
        "aliases": ("diabetes", "diabetic", "high blood sugar", "blood sugar"),
        "summary": "Diabetes is a long-term condition in which blood sugar (glucose) stays too high, "
                   "because the body does not make enough insulin or cannot use it properly.",
        "causes": ["Type 1: the immune system destroys insulin-producing cells",
                   "Type 2: the body becomes resistant to insulin; linked to genetics, weight, "
                   "inactivity and age", "Gestational diabetes can develop during pregnancy"],
        "symptoms": ["Increased thirst and frequent urination", "Tiredness",
                     "Blurred vision", "Slow-healing wounds", "Unexplained weight loss (more in type 1)"],
        "care": ["Diagnosis needs a blood test", "Management is planned with a doctor and may include "
                 "diet, activity, monitoring and medicines"],
        "seek_care": ["Very high thirst with vomiting, abdominal pain, fast breathing or confusion",
                      "Symptoms above that have not been checked by a doctor"],
        "prevention": ["Regular physical activity and a balanced diet",
                       "Maintaining a healthy weight lowers the risk of type 2 diabetes"],
    },
    "blood pressure": {
        "title": "Blood pressure",
        "aliases": ("blood pressure", "hypertension", "high blood pressure", "low blood pressure",
                    "hypotension", "bp"),
        "summary": "Blood pressure is the force of blood pushing against the walls of your arteries. "
                   "It is written as two numbers, for example 120/80 mmHg: the pressure when the heart "
                   "beats over the pressure when it rests.",
        "causes": ["High blood pressure is linked to age, genetics, salt intake, excess weight, "
                   "inactivity, alcohol, smoking and stress",
                   "Low blood pressure can come from dehydration, some medicines or standing up quickly"],
        "symptoms": ["High blood pressure usually causes no symptoms, which is why regular checks matter",
                     "Low blood pressure can cause dizziness or fainting"],
        "care": ["Regular checks", "Less salt, regular activity and a healthy weight help",
                 "A doctor decides whether medicine is needed"],
        "seek_care": ["Very high readings with chest pain, severe headache, confusion or vision "
                      "changes — this is an emergency"],
    },
    "dehydration": {
        "title": "Dehydration",
        "aliases": ("dehydration", "dehydrated"),
        "summary": "Dehydration happens when the body loses more fluid than it takes in.",
        "causes": ["Not drinking enough", "Diarrhoea or vomiting", "Fever, heat or heavy sweating"],
        "symptoms": ["Thirst and dark urine", "Dry mouth", "Dizziness, headache and tiredness"],
        "care": ["Drink water regularly; oral rehydration solution helps after diarrhoea or vomiting"],
        "seek_care": ["Confusion, fainting, very little urine, or being unable to keep fluids down"],
        "prevention": ["Drink regularly, more in hot weather or during exercise"],
    },
    "diarrhea": {
        "title": "Diarrhoea",
        "aliases": ("diarrhea", "diarrhoea", "loose stools", "loose motions"),
        "summary": "Diarrhoea means passing loose or watery stools more often than usual. It usually "
                   "settles within a few days.",
        "causes": ["Viral or bacterial gut infections", "Contaminated food or water",
                   "Some medicines, food intolerances or bowel conditions"],
        "symptoms": ["Loose, watery stools", "Stomach cramps", "Sometimes nausea or fever"],
        "care": ["Drink plenty of fluids; oral rehydration solution replaces lost salts",
                 "Eat light foods when you feel able", "Wash hands carefully to avoid spreading it"],
        "seek_care": ["Blood in the stool, high fever or severe pain",
                      "Signs of dehydration, or diarrhoea lasting more than a few days"],
    },
    "nausea": {
        "title": "Nausea and vomiting",
        "aliases": ("nausea", "vomiting", "vomit", "nauseous", "nauseated"),
        "summary": "Nausea is the feeling of needing to vomit. Nausea and vomiting are common and "
                   "often caused by a stomach infection or something you ate.",
        "causes": ["Stomach bugs or food poisoning", "Motion sickness", "Pregnancy",
                   "Migraine, some medicines, or strong pain"],
        "symptoms": ["Queasy stomach", "Vomiting", "Loss of appetite"],
        "care": ["Small sips of water or oral rehydration solution", "Rest and eat bland foods gradually"],
        "seek_care": ["Vomiting blood, severe abdominal pain or a stiff neck",
                      "Being unable to keep fluids down, or signs of dehydration"],
    },
    "abdominal pain": {
        "title": "Abdominal (stomach) pain",
        "aliases": ("abdominal pain", "stomach pain", "stomach ache", "stomachache", "tummy ache",
                    "belly pain"),
        "summary": "Abdominal pain is pain anywhere between the chest and the groin. It is often "
                   "mild and caused by indigestion, gas or a stomach bug.",
        "causes": ["Indigestion, gas or constipation", "Stomach infections",
                   "Menstrual cramps", "Less commonly appendicitis, gallstones or other conditions"],
        "symptoms": ["Cramping, dull or sharp pain", "Bloating", "Sometimes nausea"],
        "care": ["Rest, fluids and light meals"],
        "seek_care": ["Severe or worsening pain, especially in the lower right side",
                      "Pain with fever, vomiting blood, or a hard, tender abdomen"],
    },
    "fatigue": {
        "title": "Fatigue",
        "aliases": ("fatigue", "tiredness", "exhaustion"),
        "summary": "Fatigue is ongoing tiredness or lack of energy that does not fully improve with rest.",
        "causes": ["Poor sleep, stress or overwork", "Infections such as colds or flu",
                   "Anaemia, thyroid problems, diabetes or depression"],
        "symptoms": ["Low energy", "Difficulty concentrating", "Feeling weak"],
        "care": ["Regular sleep, balanced meals, hydration and gentle activity"],
        "seek_care": ["Fatigue lasting more than a few weeks, or with weight loss, fever or breathlessness"],
    },
    "dizziness": {
        "title": "Dizziness",
        "aliases": ("dizziness", "dizzy", "lightheaded", "vertigo"),
        "summary": "Dizziness is feeling lightheaded, unsteady, or as if the room is spinning.",
        "causes": ["Standing up quickly or dehydration", "Inner-ear problems",
                   "Low blood sugar, some medicines, or anxiety"],
        "symptoms": ["Lightheadedness", "Spinning sensation", "Unsteadiness"],
        "care": ["Sit or lie down until it passes", "Drink water and stand up slowly"],
        "seek_care": ["Dizziness with chest pain, fainting, slurred speech, face drooping or weakness "
                      "— call emergency services"],
    },
    "rash": {
        "title": "Skin rash",
        "aliases": ("rash", "rashes", "hives", "itching", "itchy skin", "eczema"),
        "summary": "A rash is a change in the skin's colour or texture. Most rashes are harmless and "
                   "caused by irritation, allergy or a mild infection.",
        "causes": ["Allergic reactions or irritants", "Eczema", "Viral infections", "Heat"],
        "symptoms": ["Red, raised or bumpy skin", "Itching", "Dryness or scaling"],
        "care": ["Avoid scratching and possible irritants", "Use gentle, fragrance-free products"],
        "seek_care": ["A rash that does not fade when a glass is pressed on it",
                      "Rash with fever, swelling of the face or difficulty breathing"],
    },
    "uti": {
        "title": "Urinary tract infection (UTI)",
        "aliases": ("uti", "urinary tract infection", "bladder infection", "urine infection"),
        "summary": "A urinary tract infection is an infection of the bladder, urethra or kidneys, "
                   "usually caused by bacteria.",
        "causes": ["Bacteria entering the urinary tract", "More common in women, and with dehydration"],
        "symptoms": ["Burning or pain when urinating", "Needing to urinate often or urgently",
                     "Cloudy or strong-smelling urine"],
        "care": ["Drink fluids; a doctor or pharmacist should assess whether treatment is needed"],
        "seek_care": ["Fever, back or side pain, or vomiting — the kidneys may be involved",
                      "Any UTI symptoms in pregnancy, children or men"],
    },
    "chest pain": {
        "title": "Chest pain",
        "aliases": ("chest pain", "chest tightness", "chest pressure"),
        "summary": "Chest pain can have many causes, from muscle strain or heartburn to serious heart "
                   "or lung problems. Because some causes are life-threatening, sudden chest pain "
                   "should always be checked urgently.",
        "causes": ["Heart problems such as angina or a heart attack", "Lung problems such as a clot "
                   "or infection", "Heartburn, muscle strain or anxiety"],
        "symptoms": ["Pressure, tightness or squeezing", "Pain spreading to the arm, jaw or back",
                     "Shortness of breath, sweating or nausea"],
        "seek_care": ["Call emergency services for sudden, severe or crushing chest pain, or chest "
                      "pain with breathlessness, sweating or fainting"],
    },
    "heart attack": {
        "title": "Heart attack",
        "aliases": ("heart attack", "myocardial infarction"),
        "summary": "A heart attack happens when blood flow to part of the heart muscle is blocked. "
                   "It is a medical emergency.",
        "causes": ["Usually a blocked coronary artery from fatty build-up and a blood clot",
                   "Risk factors: smoking, high blood pressure, high cholesterol, diabetes, age"],
        "symptoms": ["Chest pain or pressure", "Pain spreading to the arm, jaw, neck or back",
                     "Shortness of breath, sweating, nausea or lightheadedness"],
        "seek_care": ["Call your local emergency number immediately if these signs appear"],
        "prevention": ["Not smoking, regular activity, a healthy diet",
                       "Managing blood pressure, cholesterol and diabetes"],
    },
    "stroke": {
        "title": "Stroke",
        "aliases": ("stroke",),
        "summary": "A stroke happens when blood supply to part of the brain is cut off. It is a "
                   "medical emergency where every minute matters.",
        "causes": ["A blocked blood vessel (most strokes) or bleeding in the brain",
                   "Risk factors: high blood pressure, smoking, diabetes, atrial fibrillation"],
        "symptoms": ["Face drooping", "Arm or leg weakness on one side", "Slurred or confused speech",
                     "Sudden vision loss or severe headache"],
        "seek_care": ["Remember FAST: Face, Arms, Speech — Time to call emergency services"],
        "prevention": ["Controlling blood pressure, not smoking, staying active"],
    },
    "stress": {
        "title": "Stress and anxiety",
        "aliases": ("stress", "stressed", "anxiety", "anxious", "panic attack"),
        "summary": "Stress is the body's response to pressure. Anxiety is a feeling of worry or fear "
                   "that can become persistent and affect daily life.",
        "causes": ["Work, study, money or relationship pressures", "Major life changes",
                   "Health problems, or a family history of anxiety"],
        "symptoms": ["Worry or restlessness", "Fast heartbeat, tension or headaches",
                     "Trouble sleeping or concentrating"],
        "care": ["Regular exercise, sleep and breathing exercises", "Talking to someone you trust",
                 "A doctor or counsellor can help if it affects daily life"],
        "seek_care": ["Thoughts of self-harm — contact emergency services or a crisis line now"],
    },
    "sleep": {
        "title": "Healthy sleep",
        "aliases": ("sleep", "insomnia", "sleeping"),
        "summary": "Most adults need about 7–9 hours of sleep a night. Good sleep supports mood, "
                   "memory, immunity and heart health.",
        "causes": ["Poor sleep can come from stress, screens before bed, caffeine, irregular hours, "
                   "pain or conditions such as sleep apnoea"],
        "care": ["Keep a regular sleep and wake time", "Limit screens and caffeine in the evening",
                 "Keep the bedroom dark, quiet and cool"],
        "seek_care": ["Loud snoring with pauses in breathing, or insomnia lasting several weeks"],
    },
    "healthy habits": {
        "title": "Healthy habits",
        "aliases": ("healthy habits", "healthy lifestyle", "stay healthy", "staying healthy",
                    "healthy living", "wellness", "hydration", "exercise", "diet", "nutrition",
                    "healthy eating"),
        "summary": "A few everyday habits make a big difference to long-term health.",
        "care": ["Eat a balanced diet with vegetables, fruit, whole grains and lean protein",
                 "Aim for about 150 minutes of moderate activity a week",
                 "Drink water regularly and limit sugary drinks",
                 "Sleep 7–9 hours, avoid smoking and limit alcohol",
                 "Keep up with vaccinations and routine check-ups"],
    },
}

# General medicine information (no doses; dosing always comes from the leaflet,
# the catalogue record or a pharmacist).
MEDICINES = {
    "paracetamol": {
        "title": "Paracetamol (acetaminophen)",
        "aliases": ("paracetamol", "acetaminophen", "panadol", "tylenol", "calpol"),
        "summary": "Paracetamol is a widely used medicine for mild to moderate pain and for reducing fever.",
        "uses": ["Headache, toothache and muscle aches", "Reducing a high temperature"],
        "cautions": ["Taking more than the label directs can cause serious liver damage",
                     "Many cold and flu products also contain paracetamol — avoid doubling up",
                     "Check with a pharmacist if you have liver disease or drink alcohol regularly"],
        "side_effects": ["Side effects are uncommon at recommended doses; allergic reactions are rare"],
    },
    "ibuprofen": {
        "title": "Ibuprofen",
        "aliases": ("ibuprofen", "brufen", "advil", "nurofen", "motrin"),
        "summary": "Ibuprofen is a non-steroidal anti-inflammatory drug (NSAID) used for pain, "
                   "inflammation and fever.",
        "uses": ["Pain such as headache, period pain or muscle and joint pain", "Fever and inflammation"],
        "cautions": ["Not suitable for everyone: stomach ulcers, kidney disease, some heart conditions, "
                     "asthma and pregnancy need professional advice",
                     "Usually taken with food to protect the stomach"],
        "side_effects": ["Stomach upset or indigestion", "Rarely stomach bleeding or kidney problems"],
    },
    "aspirin": {
        "title": "Aspirin",
        "aliases": ("aspirin", "disprin"),
        "summary": "Aspirin is an NSAID used for pain and fever, and in low doses — only on a "
                   "doctor's advice — to reduce the risk of blood clots.",
        "uses": ["Pain and fever in adults", "Heart and stroke prevention when prescribed"],
        "cautions": ["Must not be given to children under 16 because of the risk of Reye's syndrome",
                     "Increases bleeding risk; check with a pharmacist if you take other medicines"],
        "side_effects": ["Indigestion", "Bleeding or bruising more easily"],
    },
    "antihistamines": {
        "title": "Antihistamines (cetirizine, loratadine, fexofenadine)",
        "aliases": ("antihistamine", "antihistamines", "cetirizine", "levocetirizine", "loratadine",
                    "desloratadine", "fexofenadine", "zyrtec", "claritin", "telfast"),
        "summary": "Antihistamines block histamine, a chemical released during allergic reactions.",
        "uses": ["Hay fever and other allergies", "Itchy skin and hives"],
        "cautions": ["Some types cause drowsiness — take care with driving",
                     "Ask a pharmacist before use in pregnancy or for young children"],
        "side_effects": ["Drowsiness (more with older types)", "Dry mouth", "Headache"],
    },
    "antibiotics": {
        "title": "Antibiotics",
        "aliases": ("antibiotic", "antibiotics", "amoxicillin", "amoxycillin", "azithromycin",
                    "augmentin", "ciprofloxacin", "doxycycline"),
        "summary": "Antibiotics treat bacterial infections. They do not work against viruses such "
                   "as colds and flu.",
        "uses": ["Bacterial infections, only when prescribed by a doctor"],
        "cautions": ["Prescription only — Anna Balla does not recommend antibiotics",
                     "Finish the course exactly as prescribed; misuse drives antibiotic resistance",
                     "Tell the prescriber about any allergies, especially to penicillin"],
        "side_effects": ["Diarrhoea or stomach upset", "Allergic reactions in some people"],
    },
    "omeprazole": {
        "title": "Omeprazole",
        "aliases": ("omeprazole", "proton pump inhibitor", "ppi", "risek"),
        "summary": "Omeprazole is a proton pump inhibitor that reduces the amount of acid made in the stomach.",
        "uses": ["Heartburn and acid reflux", "Stomach ulcers, when advised by a doctor"],
        "cautions": ["See a doctor if heartburn is persistent, or comes with weight loss or "
                     "difficulty swallowing"],
        "side_effects": ["Headache", "Stomach pain, diarrhoea or nausea"],
    },
    "ors": {
        "title": "Oral rehydration solution (ORS)",
        "aliases": ("ors", "oral rehydration solution", "oral rehydration salts", "rehydration salts"),
        "summary": "ORS is a mix of water, salts and sugar that replaces fluids and minerals lost "
                   "through diarrhoea or vomiting.",
        "uses": ["Preventing and treating dehydration"],
        "cautions": ["Prepare exactly as the packet describes"],
        "side_effects": ["Generally well tolerated"],
    },
}

# Known pairings for "Can X cause Y?" questions.
RELATIONS = {
    frozenset({"fever", "headache"}): "Yes. A fever often comes with a headache, because the same "
        "illness and the rise in temperature can both trigger head pain. Rest and fluids usually help.",
    frozenset({"dehydration", "headache"}): "Yes. Dehydration is a common cause of headaches.",
    frozenset({"stress", "headache"}): "Yes. Stress and muscle tension are among the most common "
        "causes of headaches.",
    frozenset({"flu", "fever"}): "Yes. Fever is one of the typical symptoms of flu.",
    frozenset({"common cold", "cough"}): "Yes. A cough is a common symptom of a cold.",
    frozenset({"allergies", "cough"}): "Yes. Allergies can cause a cough, often with sneezing "
        "and a runny nose.",
    frozenset({"diarrhea", "dehydration"}): "Yes. Diarrhoea can lead to dehydration because the "
        "body loses fluid and salts.",
    frozenset({"stress", "fatigue"}): "Yes. Ongoing stress can leave you feeling exhausted.",
    frozenset({"dehydration", "dizziness"}): "Yes. Dehydration can make you feel dizzy or lightheaded.",
    frozenset({"blood pressure", "dizziness"}): "Low blood pressure can cause dizziness, especially "
        "when standing up quickly. High blood pressure usually causes no symptoms.",
    frozenset({"diabetes", "fatigue"}): "Yes. Tiredness can be a symptom of diabetes.",
    frozenset({"stress", "sleep"}): "Yes. Stress is a common cause of poor sleep.",
}

_ALIAS_INDEX = None


def _alias_pattern(alias: str) -> re.Pattern:
    return re.compile(rf"(?<![a-z]){re.escape(alias)}(?:e?s)?(?![a-z])")


def _build_index():
    global _ALIAS_INDEX
    if _ALIAS_INDEX is None:
        index = []
        for kind, table in (("topic", TOPICS), ("medicine", MEDICINES)):
            for key, entry in table.items():
                for alias in entry["aliases"]:
                    index.append((len(alias), kind, key, _alias_pattern(alias)))
        index.sort(key=lambda item: -item[0])  # longest alias first
        _ALIAS_INDEX = index
    return _ALIAS_INDEX


def find_mentions(text: str) -> list[tuple[int, str, str]]:
    """Return (position, kind, key) for every topic/medicine mentioned, in text order."""
    lowered = (text or "").lower()
    taken = []
    found = {}
    for _, kind, key, pattern in _build_index():
        for match in pattern.finditer(lowered):
            span = (match.start(), match.end())
            if any(s < span[1] and span[0] < e for s, e in taken):
                continue
            taken.append(span)
            if (kind, key) not in found or span[0] < found[(kind, key)]:
                found[(kind, key)] = span[0]
    return sorted((pos, kind, key) for (kind, key), pos in found.items())


def topic_title(key: str) -> str:
    entry = TOPICS.get(key) or MEDICINES.get(key)
    return entry["title"] if entry else key


def emergency_topic(key: str) -> bool:
    return key in {"chest pain", "heart attack", "stroke"}


def _list(items) -> str:
    return "<ul>" + "".join(f"<li>{escape(item)}</li>" for item in items) + "</ul>"


def _para(text: str) -> str:
    return f"<p>{escape(text)}</p>"


_ASPECT_HEADINGS = {
    "causes": "Common causes",
    "symptoms": "Typical signs",
    "care": "What usually helps",
    "seek_care": "When to get medical help",
    "prevention": "Prevention",
}


def answer_topic(key: str, aspect: str = "summary", follow_up: bool = False) -> str:
    """HTML answer about a health topic.

    aspect: "summary" (definition), "overview" (definition + signs), or one of
    causes / symptoms / care / seek_care / prevention.
    """
    entry = TOPICS[key]
    title = entry["title"]
    lower = title if title.isupper() else title[0].lower() + title[1:]
    parts = []
    if aspect in ("summary", "overview"):
        parts.append(_para(entry["summary"]))
        if aspect == "overview" and "symptoms" in entry:
            parts.append(f"<h5>{_ASPECT_HEADINGS['symptoms']}</h5>" + _list(entry["symptoms"]))
        elif "symptoms" not in entry and "care" in entry:
            # Lifestyle topics (e.g. healthy habits) have no symptoms: the tips are the answer.
            parts.append(_list(entry["care"]))
    elif aspect in entry:
        lead = {
            "causes": (f"It can have several causes, including:" if follow_up
                       else f"Common causes of {lower} include:"),
            "symptoms": f"Typical signs of {lower} include:",
            "care": f"For {lower}, these general measures usually help:",
            "seek_care": f"With {lower}, get medical help if you notice:",
            "prevention": f"To lower the risk of {lower}:",
        }[aspect]
        parts.append(_para(lead) + _list(entry[aspect]))
    else:
        parts.append(_para(entry["summary"]))
        parts.append(_para("I don't have more specific general information on that part of the "
                           "question. A doctor or pharmacist can help."))
    if aspect != "seek_care" and "seek_care" in entry:
        parts.append(f"<h5>{_ASPECT_HEADINGS['seek_care']}</h5>" + _list(entry["seek_care"][:2]))
    parts.append(_note())
    return "".join(parts)


def answer_relation(first: str, second: str) -> str:
    text = RELATIONS.get(frozenset({first, second}))
    if not text:
        text = (f"{topic_title(first)} and {topic_title(second).lower()} can sometimes occur "
                f"together, but general information alone can't show that one causes the other.")
    return _para(text) + _note()


def answer_medicine(key: str, aspect: str = "summary") -> str:
    entry = MEDICINES[key]
    parts = [_para(entry["summary"])]
    if aspect == "side_effects":
        parts.append("<h5>Possible side effects</h5>" + _list(entry["side_effects"]))
    else:
        parts.append("<h5>Commonly used for</h5>" + _list(entry["uses"]))
    parts.append("<h5>Important cautions</h5>" + _list(entry["cautions"]))
    parts.append(_para("I can't give personal doses. Follow the package leaflet, or ask a doctor "
                       "or pharmacist — especially for children, pregnancy, or if you take other medicines."))
    return "".join(parts)


def _note() -> str:
    return ("<p class=\"info-note\">General information only, not a diagnosis. "
            "If you're worried about your own symptoms, I can help you describe them.</p>")


EMERGENCY_NOTE = ("<p class=\"emergency-note\"><strong>If you or someone with you has these "
                  "symptoms right now, call your local emergency number.</strong></p>")
