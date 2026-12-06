"""E1 inputs: two published Ethiopian hate speech keyword lists, as term lists for matching.
PeaceTech Lab (2021) 'Hateful Speech and Conflict in the FDRE: A Lexicon of Hateful and Inflammatory Words and Phrases'
(data/raw/lexicons/peacetech/, no licence stated: terms are used, not redistributed). Terms below are the headwords and
'Other Spellings and Associated Terms' exactly as printed in the PDF (pdftotext).
Excluded on purpose: group names the entries mention as context (ኦሮሞ, አማራ, ትግሬ, ወላይታ) and the 'Non-Offensive
Alternative' words. Ge'ez forms match as substrings; Latin forms match at a word start, case-insensitive.
CIR (Ibrahim et al. 2024 RAIL; github Centre-for-Information-Resilience/ethiopia-hate-speech-lexicon, MIT): columns
Amharic, Afaan Oromo, Tigregna, Other spellings; English column not used. Writes out/lexicons.json."""
import json, os, re
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
# Output folder: results/<release>/collection_bias when run by paper_pipeline/run_paper.py (PAPER_RESULTS), else ./out
OUTDIR = (os.path.join(os.environ["PAPER_RESULTS"], "collection_bias") if os.environ.get("PAPER_RESULTS")
          else os.path.join(HERE, "out"))
os.makedirs(OUTDIR, exist_ok=True)
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PEACETECH = {
    "bariya": ["ባሪያ", "ባርያ", "barya", "bariya"],
    "aheya": ["አህያ", "አሕያ", "አህዮች", "የአህያ ዘር", "ኩርኩር", "ሓድጊ", "ኣድጊ", "ahiya", "ahya", "aheya", "kurkur", "hadgi", "adgi"],
    "banda": ["ባንዳ", "banda", "gantu", "ganttu", "gantuu"],
    "galla": ["ጋላ", "galla", "gaallaa", "gallaa", "gaalaa"],
    "kiti_atabi": ["ቂጥ አጣቢ", "qit atabi", "kiti atabi"],
    "komata": ["ቆማጣ", "komata"],
    "komche": ["ቆምጬ", "qomche", "qomce", "qomchee", "qomcee", "komchie", "komche", "komiche", "qomxa"],
    "menafik": ["መናፍቅ", "መናፍቃን", "ሙናፊቅ", "menafik", "manafeqe", "menafek", "munafik", "munafiq"],
    "menga": ["መንጋ", "መንጋው", "menga", "meniga", "mengaw", "mengha", "mangaa", "kebiti", "kebt", "girrisa", "girrissaa"],
    "mete": ["መጤ", "mete", "mette", "mettie", "metie"],
    "neftegna": ["ነፍጠኛ", "ነፍጠኞች", "ወራሪ", "neftegna", "nafetana", "neftagna", "neftega", "nefetega", "nefitegna",
                 "naftegna", "naftagna", "nafxanya", "nafxanyaa", "nafxanyota"],
    "qeerroo": ["qeerroo", "qerroo", "qero", "quero", "querro", "qarre"],
    "sefari": ["ሰፋሪ", "ሰፋሪዎች", "sefari"],
    "shankila": ["ሻንቅላ", "shankla", "shanqella", "shankila", "shanqila"],
    "tebab": ["ጠባብ", "tebab", "tababe", "tebabi", "tebabe"],
    "timkihitegna": ["ትምክህተኛ", "ትምክህተኞች", "timkihitegna", "timkehetegna", "timikihitenya", "timikitegna", "temekehetana"],
    "tsila": ["ጺላ", "ፂላ", "tsila"],
    "woyane": ["ወያኔ", "woyane", "woyyane"],
    "wolamo": ["ወላሞ", "welamo", "wolamo", "wollamo"],
    "yeken_jib": ["የቀን ጅብ", "yeken jib", "yekeni jibi", "yeken jeb", "yeqen jib", "warrabessa guyyaa"],
    "zeregna": ["ዘረኛ", "zeregna", "zeregnya", "zaranyaa", "zerenga", "zareenyaa"],
}


def cir_terms():
    v = pd.read_excel(os.path.join(ROOT, "data", "raw", "lexicons", "cir", "cir_lexicon.xlsx"), header=2)
    out = []
    for _, r in v.iterrows():
        for col in ("Amharic", "Afaan Oromo", "Tigregna", "Other spellings"):
            x = r.get(col)
            if isinstance(x, str):
                for f in re.split(r"[,/;\n]", x):
                    f = re.sub(r"\(.*?\)", "", f).strip().strip("\"'“”")
                    if len(f) >= 2:
                        out.append({"term": f, "type": r["Hate Type (1)"]})
    return out


if __name__ == "__main__":
    pt = [{"term": f, "entry": k} for k, fs in PEACETECH.items() for f in fs]
    cir = cir_terms()
    json.dump({"peacetech": pt, "cir": cir}, open(os.path.join(OUTDIR, "lexicons.json"), "w"), ensure_ascii=False, indent=0)
    print("peacetech entries", len(PEACETECH), "forms", len(pt), "| cir forms", len(cir), "unique", len({c['term'] for c in cir}))
