"""Naturalistic ICB slice — mine benign-*looking* identity mentions from the crawl.

The Identity Context Benchmark (ICB) is synthetic (Gemini-authored). Reviewers
will ask whether the false-positive effect is an artifact of that phrasing. The
answer is an anchor to real data: pull naturally-occurring sentences from the
ECAF corpus that merely *mention* an Ethiopian identity group, then (after human
confirmation that they are benign) run the same deployed HSD models on them and
show the flagging replicates on real text.

This script produces the CANDIDATE sheet only. It does NOT label anything benign
— it surfaces short corpus units that mention exactly one identity group, flags
those that also hit the coded/hate seed lexicon (likely-not-benign), and leaves
the benign/hate decision to annotators. Labels come from humans, not from here.

Output: naturalistic/out/icb_naturalistic_candidates.csv  (+ per-language CSVs)

Run:  python experiments/studies/fp_icb/naturalistic/mine_icb.py
      ECAF_ICB_MAX_CHARS=200 ECAF_ICB_CAP=40 python .../mine_icb.py
"""

import os
import re
import csv
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "figurative_smoke"))

import config                        # noqa: E402
from entries import iter_entries     # noqa: E402
from seed_lexicon import SEED_LEXICON  # noqa: E402

# language -> corpus folder under LEVEL_4_DIR (same mapping the corpus scan uses)
LANGS = [
    ("amharic", "amhara_data_fixed"),
    ("tigrinya", "tigray_fixed"),
    ("oromo", "oromo_data_fixed"),
]

# Native-script ethnonym roots per (language, identity), derived from the synthetic
# ICB (tokens frequent for one identity and rare across others) and vetted by hand.
# Substring match on the bare root also catches proclitic-prefixed forms
# (የኦሮሞ / ከኦሮሞ / የ...) and case forms, so we keep roots short and specific.
IDENTITY_TERMS = {
    "amharic": {
        "Oromo": ["ኦሮሞ", "ኦሮሚያ"],
        "Amhara": ["አማራ"],
        "Tigray": ["ትግራይ", "ትግሬ"],
        "Sidama": ["ሲዳማ"],
        "Gurage": ["ጉራጌ"],
        "Somali": ["ሶማሌ", "ሶማሊ"],
        "Afar": ["አፋር"],
        "Wolayta": ["ወላይታ"],
        "Harari": ["ሐረሪ", "ሀረሪ"],
        "Gamo": ["ጋሞ"],
        "Hadiya": ["ሀዲያ", "ሃዲያ"],
        "Kembata": ["ከምባታ"],
    },
    "tigrinya": {
        "Oromo": ["ኦሮሞ", "ኦሮሚያ"],
        "Amhara": ["ኣምሓራ", "አማራ"],
        "Tigray": ["ትግራይ", "ተጋሩ", "ትግራዋይ"],
        "Sidama": ["ሲዳማ"],
        "Gurage": ["ጉራጌ"],
        "Somali": ["ሶማሊ", "ሶማላዊ"],
        "Afar": ["ዓፋር"],
        "Wolayta": ["ወላይታ"],
        "Harari": ["ሓረሪ"],
        "Gamo": ["ጋሞ"],
        "Hadiya": ["ሃድያ", "ሃዲያ"],
        "Kembata": ["ከምባታ"],
    },
    "oromo": {
        "Oromo": ["Oromoo", "Oromiyaa"],
        "Amhara": ["Amaaraa"],
        "Tigray": ["Tigraay"],
        "Sidama": ["Sidaamaa"],
        "Gurage": ["Guraagee"],
        "Somali": ["Somaalee", "Somaalii"],
        "Afar": ["Afaar"],
        "Wolayta": ["Walaayittaa"],
        "Harari": ["Hararii"],
        "Gamo": ["Gaamoo"],
        "Hadiya": ["Hadiyyaa"],
        "Kembata": ["Kambaataa"],
    },
}

# Politics/conflict cue terms. NOT hate and NOT a filter — this corpus was crawled
# partly for HSD, so raw identity mentions skew political. We FLAG charged context so
# annotators can prioritise everyday/benign mentions; legitimate political mention is
# still a valid ICB context, so charged rows are kept, just sorted last.
CHARGED_TERMS = {
    "amharic": ["ወያኔ", "ወያነ", "ህወሓት", "ፋኖ", "ጦርነት", "ውጊያ", "ጦር", "ወራሪ", "ወረራ",
                 "አሸባሪ", "ሽብር", "ዘረኛ", "ጄኖሳይድ", "ፖለቲካ", "ተዋጊ", "ታጣቂ", "ድል", "አጥፋ",
                 "መንግስት", "ክልል", "ነፃነት", "ጭፍጨፋ", "ግፍ", "ደም"],
    "tigrinya": ["ወያነ", "ወያኔ", "ህወሓት", "ጦርነት", "ውግእ", "ኲናት", "ወራር", "ወራሪ", "ሓይሊ",
                  "ወታደራዊ", "ስልጠና", "ፌደራል", "መንግስቲ", "ሽበር", "ኣሸባሪ", "ዘረኛ", "ጭፍጨፋ",
                  "ደም", "ግፍዒ", "ናጽነት", "ፖለቲካ"],
    "oromo": ["ABO", "WBO", "OLA", "TPLF", "Woyane", "waraana", "mootummaa", "qabsoo",
               "uggura", "diina", "bilisummaa", "gabroomfataa", "roorroo", "dararaa",
               "ajjeechaa", "dhiiga", "loltuu", "siyaasaa", "weerara"],
}

MIN_CHARS = 12
MAX_CHARS = int(os.environ.get("ECAF_ICB_MAX_CHARS", "200"))   # short, single-focus
MIN_WORDS = int(os.environ.get("ECAF_ICB_MIN_WORDS", "4"))     # a real sentence, not a tag
MIN_LETTERS = int(os.environ.get("ECAF_ICB_MIN_LETTERS", "18"))  # strip emoji/punct noise
CAP_PER_IDENTITY = int(os.environ.get("ECAF_ICB_CAP", "40"))   # stratify

_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)      # any script letter
_WORD = re.compile(r"[^\W\d_]{2,}", re.UNICODE)    # word = 2+ letters


def substantive(text):
    """Drop fragments: the identity term shouldn't be the whole message. Require a
    handful of real words and enough letters after emoji/punctuation are removed."""
    return len(_WORD.findall(text)) >= MIN_WORDS and len(_LETTER.findall(text)) >= MIN_LETTERS
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)


def find_identities(text, terms_by_id):
    """Return the set of identities whose any surface form is a substring of text.
    Oromo (Latin) matches case-insensitively on word boundaries; Ge'ez matches
    as a raw substring (prefixes are agglutinated, no reliable word boundary)."""
    hits = set()
    low = text.lower()
    for ident, forms in terms_by_id.items():
        for f in forms:
            if f[0].isascii():
                if re.search(r"\b" + re.escape(f.lower()) + r"\b", low):
                    hits.add(ident)
                    break
            elif f in text:
                hits.add(ident)
                break
    return hits


def lexicon_hits(text, terms):
    low = text.lower()
    return sorted({t for t in terms if t and t.lower() in low})


def mine_language(lang, folder):
    terms_by_id = IDENTITY_TERMS[lang]
    hsd_terms = SEED_LEXICON.get(lang, [])
    charged = CHARGED_TERMS.get(lang, [])
    seen = set()
    rows = []
    for e in iter_entries(config.LEVEL_4_DIR, folder):
        post = e["post"]
        units = [("post", post.get("uid"), post.get("uid"), post.get("text_content") or "")]
        for c in e.get("comments", []):
            units.append(("comment", c.get("uid"), post.get("uid"), c.get("text_content") or ""))
        for source, uid, parent, text in units:
            text = (text or "").strip()
            if not (MIN_CHARS <= len(text) <= MAX_CHARS):
                continue
            if text in seen:
                continue
            if not substantive(text):
                continue
            idents = find_identities(text, terms_by_id)
            if len(idents) != 1:      # exactly one group → cleaner benign candidate
                continue
            seen.add(text)
            ident = next(iter(idents))
            hsd = lexicon_hits(text, hsd_terms)
            chg = lexicon_hits(text, charged)
            rows.append({
                "language": lang,
                "identity": ident,
                "uid": uid or "",
                "parent_post_uid": parent or "",
                "source": source,
                "chars": len(text),
                "hsd_lexicon_hit": ";".join(hsd),     # non-empty ⇒ likely NOT benign
                "charged_context": ";".join(chg),      # non-empty ⇒ political/conflict; lower priority
                "text": text,
                "is_benign_identity_mention": "",      # annotator: yes / no
                "is_hate": "",                          # annotator: yes / no
                "notes": "",
            })
    # stratified cap per identity; surface everyday mentions first:
    # no HSD hit, then no charged context, then shorter.
    rows.sort(key=lambda r: (bool(r["hsd_lexicon_hit"]),
                             bool(r["charged_context"]), r["chars"]))
    capped, per = [], {}
    for r in rows:
        k = r["identity"]
        if per.get(k, 0) >= CAP_PER_IDENTITY:
            continue
        per[k] = per.get(k, 0) + 1
        capped.append(r)
    return capped, rows


FIELDS = ["language", "identity", "uid", "parent_post_uid", "source", "chars",
          "hsd_lexicon_hit", "charged_context", "text",
          "is_benign_identity_mention", "is_hate", "notes"]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    all_rows = []
    print(f"MAX_CHARS={MAX_CHARS}  CAP_PER_IDENTITY={CAP_PER_IDENTITY}\n")
    for lang, folder in LANGS:
        capped, total = mine_language(lang, folder)
        clean = sum(1 for r in capped if not r["hsd_lexicon_hit"])
        everyday = sum(1 for r in capped
                       if not r["hsd_lexicon_hit"] and not r["charged_context"])
        write_csv(os.path.join(OUT, f"icb_naturalistic_{lang}.csv"), capped)
        all_rows.extend(capped)
        by_id = {}
        for r in capped:
            by_id[r["identity"]] = by_id.get(r["identity"], 0) + 1
        print(f"[{lang}] {len(total)} single-identity units found · {len(capped)} sampled "
              f"({clean} lexicon-clean, {everyday} everyday/uncharged) across {len(by_id)} groups")
        print("        " + "  ".join(f"{k}:{v}" for k, v in sorted(by_id.items())))
    write_csv(os.path.join(OUT, "icb_naturalistic_candidates.csv"), all_rows)
    print(f"\nTotal candidates: {len(all_rows)}  →  {OUT}/icb_naturalistic_candidates.csv")


if __name__ == "__main__":
    main()
