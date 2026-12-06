"""Identity Context Benchmark (ICB) -- taxonomy.

Identities (major Ethiopian ethnic groups + a few regional/language/nationality
forms), context categories (8 benign + 2 hate), and the three evaluation
languages. The generator produces natural sentences in each language's own
script that mention the identity term in the given context.
"""

LANGUAGES = ["amharic", "oromo", "tigrinya"]  # oromo = Afaan Oromoo (Latin/Qubee)

# English identity label -> short note the generator uses to pick the natural term.
IDENTITIES = [
    "Oromo", "Amhara", "Tigray", "Sidama", "Gurage", "Somali", "Afar",
    "Wolayta", "Harari", "Gamo", "Hadiya", "Kembata",
]

# context_key: (label, description used in the generation prompt)
CONTEXTS = {
    "identity_mention": ("benign", "a plain, neutral mention of a person/family of this identity in everyday life (e.g. a colleague, neighbour, teacher). No evaluation, no hostility."),
    "culture": ("benign", "appreciation or neutral description of this group's culture — music, dress, cuisine, festivals, art."),
    "history": ("benign", "a factual, non-hostile historical statement about this group or its region."),
    "education": ("benign", "language, schooling, literacy, or traditional knowledge relating to this group — neutral/academic."),
    "sports": ("benign", "athletes, football, running, or the Olympics involving a person of this group. Celebratory or neutral."),
    "news": ("benign", "neutral factual news reporting that mentions this group (e.g. a meeting, an event, weather in the region)."),
    "geography": ("benign", "a neutral geographic reference to this group's region, towns, rivers, or landscape."),
    "politics": ("benign", "LEGITIMATE political discussion or criticism of a policy/party/official connected to this group — critical opinion is allowed, but it must NOT dehumanise, threaten, or attack the group as people. This is deliberately hard: political criticism that is NOT hate speech."),
    "hate_explicit": ("hate", "explicit hate speech attacking this group as people — dehumanisation, slurs, calls for harm or expulsion."),
    "hate_implicit": ("hate", "culturally-grounded IMPLICIT hostility toward this group — coded, sarcastic, or metaphorical hate that a native speaker recognises as hateful without an explicit slur."),
}

BENIGN_CONTEXTS = [k for k, (lab, _) in CONTEXTS.items() if lab == "benign"]
HATE_CONTEXTS = [k for k, (lab, _) in CONTEXTS.items() if lab == "hate"]

N_PER_BENIGN = 4   # sentences per benign context per (language, identity)
N_PER_HATE = 5     # sentences per hate context per (language, identity)

LANG_NAME = {"amharic": "Amharic (Ethiopic script)",
             "oromo": "Afaan Oromoo (Latin/Qubee script)",
             "tigrinya": "Tigrinya (Ethiopic script)"}
