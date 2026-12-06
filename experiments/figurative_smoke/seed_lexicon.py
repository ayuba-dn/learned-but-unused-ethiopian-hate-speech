# -*- coding: utf-8 -*-
"""Seed lexicon of known Ethiopian coded / dog-whistle terms (SMOKE-TEST scratch).

This is the deliberately-small starter net for the smoke test, NOT the production
lexicon. Each term is *potentially* coded/derogatory but is often used neutrally
or as self-identification — which is exactly why a model (and ultimately a human)
must judge it in context. The lexicon's only job is recall: surface candidates.

Terms are matched case-insensitively as substrings; Amharic/Tigrinya share Ge'ez
script forms, Oromo uses Qubee (Latin), English diaspora discourse mixes both.
"""

SEED_LEXICON = {
    'amharic': [
        'ባንዳ',        # banda — traitor/collaborator
        'ነፍጠኛ',       # neftegna — derogatory for Amhara (gun-carrier/settler framing)
        'ወያነ',        # weyane — TPLF, often derogatory
        'ጁንታ',        # junta — TPLF
        'አጋመ',        # agame — slur for Tigrayans
        'ጋላ',         # galla — archaic slur for Oromo
        'ሸኔ',         # Shene — gov term for OLA, derogatory
        'ዘረኛ',        # zerenya — racist/ethnicist
        'ቅጥረኛ',       # mercenary
        'ሰፋሪ',        # settler
    ],
    'tigrinya': [
        'ወያነ',        # weyane (reclaimed or derogatory by context)
        'አጋመ',        # agame
        'ሻዕብያ',       # shabia (Eritrea/EPLF)
        'ነፍጠኛ',       # neftegna
        'ጁንታ',        # junta
        'ባንዳ',        # banda
    ],
    'oromo': [
        'neftenya', 'neftegna', 'nafxanyaa',   # neftegna variants
        'galtuu',                               # settler/non-Oromo, derogatory
        'gala', 'galla',                        # slur
        'shanee', 'shene',                      # OLA, gov framing
        'wayyaanee', 'wayane',                  # weyane
        'bandaa', 'banda',                      # traitor
    ],
    'english': [
        'banda', 'neftegna', 'neftenya', 'weyane', 'woyane', 'junta',
        'agame', 'galla', 'shene', 'galtu', 'settler', 'genocider',
    ],
}
