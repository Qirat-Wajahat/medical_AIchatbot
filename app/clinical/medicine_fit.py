"""Does a medicine the AI named fit the patient's problem at all?

The safety checks ask whether a medicine is safe for this patient. This one asks whether it belongs in the answer: a
language model sometimes fills its list with something unrelated, such as a cough medicine for a toothache. Medicines
that treat one kind of problem are dropped unless that problem was named. General ones, such as paracetamol, pass."""
import re

# The model's own purpose text sometimes admits that the medicine does not fit.
_ADMITS_MISFIT = re.compile(
    r"\bnot (?:usually |normally |typically |directly |really )?(?:indicated|recommended|relevant|applicable|needed|suitable|appropriate|"
    r"used|useful|a treatment|effective)\b(?! (?:in|if|with|during|under|when|while|before|after|long)\b| for (?:children|infants|babies|pregnan|people|patients|anyone|those|long|more))"
    r"|\bunrelated\b|\bno (?:role|benefit|indication)\b|\bschema\b|\bplaceholder\b|"
    r"\bcontraindicated\b|\bactual standard\b|\bn/?a\b", re.IGNORECASE)

_COLD = r"\bcold\b|\bflu\b|influenza|sinus|respiratory|zukam|nazla"
_ALLERGY = r"allerg|hay fever|rhinit|hives|urticaria|itch|kharish|khujli|rash|sneez|insect|bite|sting|eczema|dermatit|conjunctiv|chicken ?pox"
_STOMACH = r"stomach|abdom|tummy|belly|\bpait\b|\bpet\b|gastr|\bibs\b|bowel|colic|cramp|gas\b|bloat|indigest|dyspep"

# (medicines, what the problem must mention)
_ONLY_FOR = tuple((re.compile(medicines, re.IGNORECASE), re.compile(problem, re.IGNORECASE)) for medicines, problem in (
    (r"dextromethorphan|pholcodine|levodropropizine|butamirate|guaifenesin|ambroxol|bromhexine|acetylcysteine|carbocisteine|ivy leaf|"
     r"\bcough\b|expectorant|antitussive|mucolytic",
     r"cough|khans|khaans|phlegm|mucus|mucous|sputum|balgham|bronchi|pneumonia|chest infection|whooping|croup"),
    (r"pseudoephedrine|phenylephrine|xylometazoline|oxymetazoline|nasal (?:spray|drops)",
     rf"{_COLD}|nose|nasal|naak|congest|blocked|stuffy|rhinit|allerg|hay fever"),
    (r"cetirizine|loratadine|fexofenadine|chlorphen\w+|pheniramine|ebastine|bilastine|diphenhydramine|antihistamine",
     rf"{_ALLERGY}|{_COLD}|runny|watery|nose|swelling|sleep|motion"),
    (r"omeprazole|\w+prazole\b(?<!conazole)|famotidine|ranitidine|antacid|alginate|sucralfate|simethicone|magaldrate|aluminium hydroxide",
     rf"{_STOMACH}|reflux|heartburn|acid|tezabiat|ulcer|gerd|burning|jalan|nausea|vomit"),
    (r"loperamide|racecadotril|diosmectite|oral rehydration|\bors\b|zinc sul\w+|saccharomyces|probiotic",
     rf"diarr|loose|motion|\bdast\b|stool|poo|vomit|ulti|dehydrat|heat|{_STOMACH}|food poison|thirst|typhoid|cholera"),
    (r"lactulose|bisacodyl|ispaghula|psyllium|senna|macrogol|docusate|glycerin supposit",
     r"constipat|qabz|hard stool|pile|haemorrhoid|hemorrhoid|bawaseer|fissure|straining|irritable|\bibs\b|cholesterol"),
    (r"hyoscine|drotaverine|mebeverine|dicyclo\w+|dicycloverine|antispasmodic", rf"{_STOMACH}|period|menstru|dysmenorr|spasm|kidney stone|renal|bladder|bile|gall"),
    (r"domperidone|dimenhydrinate|meclizine|metoclopramide|ondansetron|prochlorperazine|betahistine",
     rf"nausea|vomit|ulti|matli|motion|sickness|dizz|vertigo|chakk?ar|migraine|labyrinth|meniere|morning sickness|{_STOMACH}"),
    (r"clotrimazole|miconazole|ketoconazole|terbinafine|nystatin|fluconazole|tolnaftate|antifungal",
     r"fung|tinea|ringworm|\bdaad\b|athlete|jock|thrush|candid|yeast|dandruff|seborr|itch|kharish|khujli|rash|nail|scalp|diaper|nappy|versicolor|vagin|intertrigo"),
    (r"benzoyl peroxide|adapalene|azelaic|tretinoin", r"acne|pimple|spots?\b|blackhead|whitehead|comedon|muhas|daan[ey]|rosacea|melasma|pigment|folliculit|skin"),
    (r"\beye drops?\b|artificial tears|carboxymethylcellulose|hypromellose|olopatadine|ophthalmic", r"\beyes?\b|aankh|ankh|conjunctiv|vision|lens|\bstye\b|blephar"),
    (r"\bear drops?\b|carbamide peroxide|ceruminolytic", r"\bears?\b|\bkaan\b|otitis|wax"),
    (r"minoxidil|finasteride", r"hair|baal|alopecia|bald"),
    (r"chlorhexidine|benzydamine|benzocaine|choline salicylate|mouthwash|gargle",
     r"mouth|gum|tooth|teeth|daant|\bdant\b|dental|throat|gala|tonsil|pharyng|ulcer|oral|tongue|breath|gingiv|stomatit|wound|skin"),
))
_DENIED = re.compile(r"\b(?:no|not|without|never|don'?t have)\b(?:(?!\b(?:but|only|just|and i|lekin|magar)\b)[^.,;!?])*",
                     re.IGNORECASE)


# A painkiller is no filler either: it needs a pain, a fever or an illness that brings them.
_PAINKILLER = re.compile(r"paracetamol|acetaminophen|ibuprofen|naproxen|diclofenac|mefenamic|aspirin", re.IGNORECASE)
_PAINFUL = re.compile(
    r"pain|ache|aching|hurt|sore|dard|dukh|takleef|cramp|sprain|strain|injur|\bfall\b|\bfell\b|swell|swollen|soojan|stiff|\bburn|jalan|fissure|fever|bukh\w*|"
    r"temperature|chills|\bflu\b|influenza|\bcold\b|viral|infection|dengue|malaria|typhoid|chikungunya|migraine|arthrit|sciatica|"
    r"gout|period|menstr|tonsil|pharyng|sinus|otitis|throat|tooth|dental|pox|shingles|zoster|\bpiles\b|stone|tender", re.IGNORECASE)


def without_denied(text: str) -> str:
    """The patient's words without what they say they do not have ("no fever, but a dry cough")."""
    return _DENIED.sub(" ", text or "")


def fits(option: dict, told: str = "") -> bool:
    """``option``: one AI suggestion. ``told``: the patient's own words or recorded symptoms, if known."""
    if _ADMITS_MISFIT.search(option.get("purpose") or ""):
        return False
    named = " ".join([option["ingredient"], *(option.get("brands") or [])])
    reported = without_denied(told)
    problem = f"{option.get('condition') or ''} {reported}"
    for number, (medicines, needs) in enumerate(_ONLY_FOR):
        if medicines.search(named):
            # A cough medicine needs a cough the patient reported, not one the model assumed.
            return bool(needs.search(reported if number == 0 and reported.strip() else problem))
    if reported.strip() and _PAINKILLER.search(named):
        return bool(_PAINFUL.search(problem))
    return True
