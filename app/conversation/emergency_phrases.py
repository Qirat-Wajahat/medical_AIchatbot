"""Everyday ways of describing an emergency, in English and Roman Urdu.

``symptom_analyzer`` looks for a short list of phrases ("trouble breathing"). People write "my baby is not breathing"
or "saans nahi aa raha". Each pattern here replaces such wording with a listed phrase, at the same place in the
sentence, so "no" or "maybe" in front of it still counts. The groups follow the NHS list of when to call 999.
Measured by ``python -m app.training.evaluate_models`` on data/evaluation/emergencies.json."""
import re

# label shown to the patient -> phrases that mean it (added to symptom_analyzer.EMERGENCY_ALIASES)
LABELS = {
    "a seizure": ("ongoing seizure",),
    "swallowing something poisonous": ("poison swallowed",),
    "a severe allergic reaction": ("severe allergic swelling",),
    "choking": ("choking now",),
    "a serious injury": ("serious injury",),
    "a serious burn": ("serious burn",),
    "sudden loss of vision": ("sudden vision loss",),
    "a sudden, very severe headache": ("thunderclap headache",),
    "possible meningitis signs": ("meningitis signs",),
    "bleeding or severe symptoms in pregnancy": ("pregnancy emergency",),
    "fever in a very young baby": ("young baby fever",),
    "a snake bite or dangerous sting": ("snake bite emergency",),
    "heat stroke signs": ("heat stroke signs",),
    "severe dehydration": ("severe dehydration signs",),
    "danger to your safety": ("someone attacking",),
    "sudden, severe stomach pain": ("severe abdominal signs",),
}

_CANT = r"(?:can ?'?no?t|can not|cannot|could ?n'?t|unable to|not able to|struggl\w+ to)"
_PERSON = r"(?:he|she|baby|son|daughter|child|kid|mother|father|mom|mum|dad|wife|husband|brother|sister|friend|uncle|aunt|grand\w+|" \
          r"patient|man|woman|person|boy|girl|walid|walida|ammi|abbu|abu|bacha|bachi|beta|beti|bhai|behan|biwi|shohar|dada|dadi|nana|nani)"
_GONE = r"(?:ho (?:gay?[aei]|gaye?|gya|gyi|rah\w+)|hogay?\w*|hai|hain)"
_TOXIC = r"(?:bleach|acid|poison\w*|zeh[ae]?r|pesticides?|insecticide|rat (?:poison|killer)|kerosene|petrol|phenyl|detergent|" \
         r"drain cleaner|toilet cleaner|harpic|surf|thinner|antifreeze|batter(?:y|ies)|button cell|magnets?|chemicals?|kala pathar)"
_SEVERE = r"(?:severe\w*|very bad\w*|serious\w*|deep|major|huge|terrible|shadeed|bohat|bahut|zyada|heav\w+|badly)"

_PATTERNS = (
    # breathing
    (rf"\b(?:{_CANT}|not|stopped|barely|hardly) (?:\w+ ){{0,2}}?breath(?:e|ing)?\b|\b(?:struggling|gasping|fighting) for (?:breath|air)\b"
     rf"|\b{_CANT} (?:get|catch) (?:enough |any |my |his |her )?(?:air|breath)\b|\bsaa?ns (?:hi |bilkul )?(?:nahi|nhi|ruk|band|phool)\w*"
     r"|\bsaa?ns [^.!?]{0,20}(?:takle+f|takli+f|mushkil|dushwari)\w*"
     r"|\blips? (?:are |is |have |has )?(?:turn\w* |gone |going |becom\w+ )?(?:blue|neel\w+)\b|\b(?:turning|turned|going|gone) blue\b|\bdam ghut\w*",
     "trouble breathing"),
    (r"\bchok(?:ing|ed)\b(?! up\b)|\b(?:food|something|bone|coin|toy) (?:is |got |has )?stuck in (?:my|his|her|the) (?:throat|windpipe)\b[^.!?]*\b(?:breath|speak|blue)\w*"
     r"|\bgal(?:ay|e|a) (?:mein|me) [^.!?]{0,20}(?:phans|atak)\w*", "choking now"),
    # heart
    (r"\b(?:chest|seen[ae]y?|seeney)\b(?=[^.!?]{0,60}\b(?:crush\w*|heav\w+|tight\w*|squeez\w*|pressure|elephant|sweat\w*|paseen\w*|left arm|jaw|dard|shadeed)\b)"
     r"[^.!?]{0,40}?\b(?:pains?|hurt\w*|crush\w*|heav\w+|tight\w*|squeez\w*|pressure|dard|bojh)\b", "chest pain"),
    (r"\bheart attack\b(?=[^.!?]*\b(?:now|right now|having|think)\b)|\bhaving (?:a )?heart attack\b|\bdil ka daura\b", "chest pain"),
    (r"\b(?:pain|ache|dard)\b[^.!?]{0,20}\bjaw\b[^.!?]{0,20}\barm\b|\b(?:pain|ache)\b[^.!?]{0,20}\barm\b[^.!?]{0,20}\bjaw\b|\bjaw (?:pain )?and (?:left )?arm\b", "chest pain"),
    # consciousness
    (rf"\b(?:not|won'?t|isn'?t|{_CANT}|nahi|nhi) (?:be )?(?:waking|wak(?:e|ing) up|respond\w*|be woken|wake (?:him|her|them))\b|\b(?:un|non.?)responsive\b"
     rf"|\bbe ?hosh\b|\bcollaps\w+\b|\bpass(?:ed|ing) out\b|\bblack(?:ed|ing) out\b|\bhosh (?:nahi|mein nahi)\b|\buncon\w*s\b|\b(?:nearly|almost) (?:fainted|passed out|collapsed)\b"
     rf"|\b(?:no|without) (?:a )?pulse\b|\bfloppy\b|\b(?:very )?limp\b(?=[^.!?]*\b(?:baby|child|son|daughter|wake)\b)|\b{_PERSON} (?:has |just )?fainted\b", "unconscious"),
    # brain
    (rf"\b(?:having|has|had|got) (?:a |an |another )?(?:seizure|fits?|convulsions?)\b(?! (?:of|for)\b)|\b(?:seizure|fits?|convuls\w+|daur[ae]y?|mirgi)\b[^.!?]{{0,30}}\b(?:stop\w*|minutes?|now|again|para|par|raha|rahe|rhe)\b"
     r"|\bjerking\b[^.!?]{0,30}\b(?:uncontroll\w*|all over|eyes|not stop\w*)\b|\bshaking uncontroll\w*\b|\bjhatk[ae]y?\b", "ongoing seizure"),
    (r"\bworst head ?ache\b|\bworst (?:pain|headache) (?:of|in) my (?:life|head)\b(?=[^.!?]*\b(?:head|life)\b)|\b(?:sudden\w*|instantly)\b[^.!?]{0,20}\b(?:severe|terrible|explosive|worst)\b[^.!?]{0,12}\bhead ?ache\b|\bthunderclap\b"
     r"|\bhead ?ache\b[^.!?]{0,25}\b(?:exploded|like (?:a )?thunder|worst of my life)\b", "thunderclap headache"),
    (r"\b(?:stiff neck|neck (?:is |feels |very )*stiff|gardan akar\w*)\b(?=[^.!?]*\b(?:fever|bukhar|confus\w*|rash|light|vomit\w*)\b)"
     r"|\b(?:fever|bukhar)\b(?=[^.!?]*\b(?:stiff neck|neck (?:is |feels |very )*stiff|gardan akar\w*)\b)|\brash\b[^.!?]{0,30}\b(?:not|n'?t|doesn'?t) (?:fade|disappear|go away)\b[^.!?]{0,20}\b(?:press\w*|glass)\b", "meningitis signs"),
    (rf"\b{_CANT} (?:feel|move)(?: (?:or|and) (?:feel|move))? (?:one|1|the (?:left|right)|my (?:left|right|whole)|half|(?:his|her) (?:left|right|one))\b[^.!?]{{0,12}}\b(?:side|half|arm|leg|body)\b"
     rf"|\b{_CANT} (?:speak|talk)(?: (?:clearly|properly))?\b(?=[^.!?]*\b(?:sudden\w*|face|mouth|arm|weak\w*)\b)|\b(?:words?|speech)\b[^.!?]{{0,20}}\b(?:coming out wrong|garbled|jumbled|not making sense)\b"
     r"|\b(?:face|mouth|munh|moonh|chehra)\b[^.!?]{0,15}\b(?:crooked|tedh\w*|terh\w*|droop\w*|to one side)\b|\bfalij\b|\bparaly[sz]ed\b", "face droop"),
    (rf"\b(?:sudden\w*|achanak)\b[^.!?]{{0,25}}\b(?:los[st]\w*|no|blind|{_CANT} see)\b[^.!?]{{0,15}}\b(?:vision|sight|eyes?|see|blind)\b|\b(?:lost|losing|loss of) (?:my |his |her )?(?:vision|sight|eyesight)\b(?=[^.!?]*\b(?:sudden\w*|one eye|now|just)\b)"
     r"|\b(?:sudden\w*|achanak)\b[^.!?]{0,20}\b(?:went |gone |became )?blind\b|\b(?:sudden\w*|achanak)\b[^.!?]{0,30}\bnazar (?:nahi|nhi|aana|chal)\w*"
     r"|\b(?:chemical|acid|bleach|cement)\b[^.!?]{0,20}\b(?:in|into) (?:my|his|her|the) eyes?\b", "sudden vision loss"),
    # bleeding
    (r"\b(?:vomit\w*|throw\w*|threw|cough\w*|spit\w*|spat)\b(?:(?!\b(?:no|not|without|never|pressure)\b)[^.!?,]){0,25}\bblood\b(?! pressure)|\bkhoon ki (?:ulti|qay|qai)\w*|\bulti (?:mein|me) khoon\b"
     r"|\b(?:black|tarry)\b[^.!?]{0,12}\b(?:stools?|poo|poop|motions?)\b(?=[^.!?]*\b(?:faint\w*|dizzy|weak\w*|pale)\b)|\bblood in (?:my |his |her )?vomit\b"
     r"|\bbleeding\b[^.!?]{0,30}\b(?:(?:not|won'?t|wont|doesn'?t|isn'?t|never) (?:be )?stop\w*|heav\w+|a lot|badly|non.?stop|everywhere|from (?:the |his |her |my )?(?:head|neck|ear)s?)\b"
     r"|\b(?:nose ?)?bleed\w*\b[^.!?]{0,50}\b(?:can ?'?t|cannot|won'?t|unable to|not) (?:get it to )?stop\b|\b(?:massive|huge) (?:nose ?)?bleed\w*\b|\bblood (?:is )?(?:everywhere|all over)\b|\b(?:los(?:t|ing) (?:a lot of|lots of|too much) blood|blood (?:is )?(?:gushing|pouring|spurting))\b|\b(?:heav\w+|severe\w*|non.?stop) (?:nose ?)?bleed\w*\b|\bkhoon (?:band |ruk )?(?:nahi|nhi) (?:ruk|ho|band)\w*|\b(?:bohat|bahut|zyada) khoon\b", "severe bleeding"),
    (r"\b(?:sudden\w*|severe\w*|intense|unbearable|shadeed)\b[^.!?]{0,20}\b(?:abdom\w+|stomach|belly|tummy|pait|pet)\b[^.!?]{0,8}\b(?:pain|dard)\b(?=[^.!?]*\b(?:faint\w*|double vision|rigid|hard|cannot (?:stand|walk)|can'?t (?:stand|walk|move)|cold sweat|sweating|pale|behosh)\b)",
     "severe abdominal signs"),
    # poison, overdose, self-harm
    (rf"\b(?:drank|drunk|swallow\w*|ate|eaten|took|taken|ingested|pee|pi|kha|nigal)\b[^.!?]{{0,25}}\b{_TOXIC}\b|\b{_TOXIC}\b[^.!?]{{0,12}}\b(?:pee|pi|kha|nigal|swallowed|drank) ?(?:li|liya|lia|gaya|gayi|lee)?\b|\b(?:been|was|got) poisoned\b"
     r"|\b(?:gas|carbon monoxide) (?:leak|poisoning)\b"
     r"|\b(?:took|taken|ate|eaten|swallowed)\b[^.!?]{0,15}\b(?:mom|mum|mother|dad|father|grand\w+|wife|husband|someone|brother|sister)(?:'?s|s'?)?\b[^.!?]{0,15}\b(?:pills?|tablets?|medicines?|medications?)\b", "poison swallowed"),
    (r"\boverdos(?:ed|ing)\b|\b(?:taken|took) (?:an )?overdose\b", "poison swallowed"),
    (r"\b(?:end(?:ing)?|take|taking) my (?:own )?life\b|\b(?:hurt|harm|cut|hang|shoot)(?:ing)? my ?self\b(?=[^.!?]*\b(?:want|going|plan\w*|think\w*|feel|urge|keep)\b)|\b(?:want|going|plan\w*|think\w*|feel like|urge)\b[^.!?]{0,20}\b(?:hurt|harm|cut|hang|kill|shoot)(?:ing)? my ?self\b"
     r"|\b(?:don'?t|do not) want to (?:live|be alive|exist|wake up)\b|\b(?:better off|wish i (?:was|were)) dead\b|\bno reason to live\b|\bkhud ?kushi\b|\bkhudkashi\b|\bmarna chaht\w*|\bjeena nahi chaht\w*|\bmar jana chaht\w*|\bsuicide\b(?=[^.!?]*\b(?:want|thinking|going|commit|tried|attempt\w*)\b)"
     r"|\b(?:tried|attempted|trying|threaten\w*|wants?|going) (?:to )?(?:commit )?(?:suicide|kill (?:him|her)self|end (?:his|her) life)\b|\bslit (?:my|his|her) wrists?\b", "kill myself"),
    # allergy
    (r"\b(?:throat|tongue|lips?|face|gala|zubaan|zuban|hont)\b[^.!?]{0,20}\b(?:swell\w*|swollen|closing|closed up|sooj\w*|suj\w*)\b(?=[^.!?]*\b(?:breath\w*|allerg\w*|after|eat\w*|ate|sting|stung|bee|nuts?|peanuts?|fast|hives|swallow|saa?ns|injection|medicine)\b)"
     r"|\b(?:allerg\w*|after eating|ate|peanuts?|bee sting|stung)\b[^.!?]{0,60}\b(?:(?:throat|tongue|lips?|face)\b[^.!?]{0,20}\b(?:swell\w*|swollen|closing)|swollen (?:throat|tongue|lips?|face))|\banaphyla\w+\b|\bswollen tongue\b|\btongue (?:is |has )?(?:swollen|swelling)\b|\bthroat (?:is )?closing\b", "severe allergic swelling"),
    # injury
    (rf"\b(?:hit|run over|knocked down|struck) by (?:a |an |the )?(?:car|bus|truck|bike|motorbike|motorcycle|train|van|rickshaw|vehicle)\b|\b(?:car|road|bike|motorbike|traffic) (?:accident|crash)\b(?=[^.!?]*\b(?:now|just|bleed\w*|uncon\w*|head|broken|trapped|hurt|injur\w*|khoon)\b)"
     r"|\b(?:stabbed|stab wound|knife wound|bullet|(?:been|was|got|is|were) shot|gunshot|goli lag\w*|electrocuted|electric(?:al)? shock|current (?:lag\w*|laga)|bijli ka jhatka|drown\w*(?! in (?:work|debt|stress|homework|assignments?|studies))|crushed|impaled)\b(?! (?:in|at) (?:the )?(?:gym|vaccine))|\b(?:fell|fallen|fall|gir\w*) (?:from|off) (?:a |the )?(?:roof|ladder|height|stairs|balcony|building|tree|second|third|bed)\b(?=[^.!?]*\b(?:head|uncon\w*|vomit\w*|move|bleed\w*|back|neck|wake|not)\b)|\b(?:fell|fallen) (?:from|off) (?:a |the )?(?:roof|height|balcony|building|\w+ floor)\b|\b(?:fell|fallen)\b[^.!?]{0,15}\b(?:floors?|stor(?:eys?|ies))\b|\b(?:fell|fallen|accident|crash)\b[^.!?]{0,40}\bbroken\b|\bchhat se gir\w*"
     r"|\bhead (?:injury|trauma)\b|\bhit (?:my|his|her) head\b(?=[^.!?]*\b(?:vomit\w*|confus\w*|sleepy|drowsy|uncon\w*|black\w*|bleed\w*|memory)\b)|\b(?:bone (?:is )?(?:sticking|coming) out|bone through)\b|\b(?:finger|hand|arm|leg|toe|foot)\b[^.!?]{0,12}\b(?:cut off|severed|amputated|kat ga\w+)\b|\bcut (?:my|his|her) (?:wrist|throat|neck)\b", "serious injury"),
    (rf"\b{_SEVERE} (?:\w+ )?burn(?:s|ed|t)?\b(?! when|ing)|\bburn(?:s|ed|t)?\b(?=[^.!?]*\b(?:boiling|acid|fire|oil|hot water|chemical|tezaab|electric\w*|large|whole|all over)\b)(?=[^.!?]*\b(?:face|chest|body|whole|badly|severe\w*|blister\w*|baby|child|arms?|legs?|hands?|back)\b)|\b(?:caught fire|on fire|aag lag\w*|jal ga(?:y|i|ya|yi|ye)\w*)\b|\btezaab\b", "serious burn"),
    # pregnancy and babies
    (rf"\bpregnan\w*\b(?=[^.!?]*\b(?:bleed\w*|severe\w*|baby (?:is |has )?(?:not|stopped) mov\w*|seizure|fits|blurr\w*|unbearable|water (?:has )?(?:broke|broken)|khoon)\b)|\b(?:hamla|hamila)\b(?=[^.!?]*\b(?:khoon|bleed\w*|shadeed|behosh|daura)\b)"
     r"|\bbaby (?:is |has )?(?:not|stopped) mov\w*\b(?=[^.!?]*\b(?:pregnan\w*|weeks?|months?|womb|inside|belly)\b)|\b(?:umbilical )?cord (?:is )?(?:coming|out)\b|\b(?:in labou?r|baby is coming)\b|\b(?:after|since) (?:delivery|giving birth|childbirth)\b[^.!?]{0,30}\bbleed\w*\b", "pregnancy emergency"),
    (r"\b(?:new ?born|(?:[1-9]|[1-9]\d|one|two|three|four|few) ?-? ?(?:days?|weeks?) old|(?:1|2|one|two|aik|ek|do) ?-? ?(?:months?|mah|mahin\w+) (?:old|ka|ki|ke)|(?:[1-9]|\d\d|few) din (?:ka|ki|ke))\b(?=[^.!?]*\b(?:fever|bukhar|temperature|hot|not feeding|won'?t feed|doodh nahi)\b)"
     r"|\b(?:fever|bukhar|temperature)\b(?=[^.!?]*\b(?:new ?born|(?:[1-9]|[1-9]\d|one|two|three|four|few) ?-? ?(?:days?|weeks?) old|(?:1|2|one|two) ?-? ?months? old)\b)", "young baby fever"),
    # bites, heat, fluids, violence
    (r"\b(?:snake|cobra|viper|saa?np|scorpion|bichh?u)\b[^.!?]{0,20}\b(?:bit\w*|bite|kaat\w*|kat\w*|stung|sting)\b|\b(?:bitten|stung|bit) by (?:a |an )?(?:snake|cobra|viper|scorpion)\b", "snake bite emergency"),
    (r"\bheat ?stroke\b(?=[^.!?]*\b(?:now|having|think|got|has|confus\w*|uncon\w*)\b)|\b(?:confus\w*|collaps\w*|not sweating)\b[^.!?]{0,40}\b(?:heat|sun|garmi|very hot)\b|\bloo lag\w*\b[^.!?]{0,30}\b(?:behosh|ulti|chakkar)\b", "heat stroke signs"),
    (r"\b(?:no|not|hasn'?t|haven'?t) (?:\w+ ){0,2}?(?:urine|urinat\w*|peed|pee|passed urine|wet nappy|wet nappies)\b(?=[^.!?]*\b(?:day|hours?|sunken|vomit\w*|diarrh\w*|motions?|dizzy|baby|child)\b)|\bsunken eyes\b", "severe dehydration signs"),
    (r"\b(?:husband|wife|father|brother|someone|he|she|partner)\b[^.!?]{0,15}\b(?:is |keeps )?(?:beating|attacking|hitting|strangling|choked) (?:me|us)\b", "someone attacking"),
)
PATTERNS = tuple((re.compile(pattern), phrase) for pattern, phrase in _PATTERNS)

# About the past, somebody's history, or a "what if": wording that must not raise an alarm on its own.
NOT_NOW = re.compile(
    r"\b(?:\w+ (?:years?|months?|weeks?) ago|last (?:year|month)|(?:in|since) (?:19|20)\d\d|years? back|when (?:i|he|she) (?:was|were) (?:a |young|\d)|"
    r"as a (?:child|kid)|used to|history of|family history|in the past|previously|recovered|got better|is fine now|are fine now|(?:better|okay|ok|fine) now|"
    r"(?:how|what)\b[^.!?]*\b(?:prevent|avoid|first aid|causes?|symptoms? of|signs? of|difference|treat(?:ment|ed)?)|scared of|afraid of|worried about getting|chances? of|"
    r"kya hota|alamat|pehle (?:hua|hui|tha|thi)|saal pehle|mahin\w+ pehle)\b")
