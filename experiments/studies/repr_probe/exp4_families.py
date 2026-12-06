"""Experiment 4 -- semantic-family taxonomy for the coded-hate words.

We assign each coded word to a family based on the LITERAL MEANING (the cleanest
signal: the metaphor's source domain). Families are chosen to (a) reflect the
source domains actually present and (b) be large enough for leave-family-out.
Also identifies cross-language concepts (same source meaning in >=2 languages)
for the cross-lingual leave-concept-out test.
Paths (env, optional): RP_DATA_DIR (coded_terms_raw.json, probe_dataset.json; default data/).
"""
import json
import os
import re
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
from config import DATA_DIR

# ordered (priority) family rules keyed on the literal MEANING text
FAMILY_RULES = [
    ("animal", [
        r"donkey", r"\bdog\b", r"snake", r"sheep", r"hyena", r"monkey", r"\bpig\b",
        r"mule", r"elephant", r"crow", r"chicken", r"rooster", r"goat", r"\box\b",
        r"beast", r"wolf", r"chameleon", r"beetle", r"tick", r"weevil", r"locust",
        r"lice", r"horse", r"cattle", r"livestock", r"\bhen\b", r"\bass\b", r"animal", r"offal"]),
    ("plant_food", [
        r"flaxseed", r"butter", r"porridge", r"grain", r"chaff", r"gourd", r"dregs",
        r"weed", r"thorn", r"leaf", r"\bwood\b", r"straw", r"unseason", r"sediment",
        r"dough", r"food", r"crop", r"dung", r"cow dung", r"sheepskin", r"dregs", r"log"]),
    ("body_appearance", [
        r"tongue", r"\bhead\b", r"\bhand\b", r"belly", r"\btail\b", r"horned", r"\bskin\b",
        r"black", r"white", r"darkness", r"\bold\b", r"placenta", r"corpse", r"uncircum",
        r"excrement", r"\bawl\b", r"needle"]),
    ("object_material", [
        r"stone", r"\brock\b", r"iron", r"\bice\b", r"mattock", r"sieve", r"soap",
        r"bridle", r"stool", r"hive", r"mountain", r"\bfire\b", r"loose", r"light",
        r"empty", r"flat", r"twisted", r"nomad"]),
    ("person_social", [
        r"government", r"terror", r"enemy", r"seller", r"debt", r"messenger", r"robber",
        r"illiterate", r"deaf", r"ordinary", r"concubine", r"village", r"rural", r"farmer",
        r"woman", r"girl", r"child", r"baby", r"villager", r"organizer", r"preparer",
        r"foolish", r"greedy", r"wind-dispersed", r"wait for the day", r"arius", r"embers"]),
]


def assign_family(meaning, gloss=""):
    m = (meaning or "").lower()
    for fam, pats in FAMILY_RULES:
        if any(re.search(p, m) for p in pats):
            return fam
    return "other"


def build():
    raw = json.load(open(os.path.join(DATA_DIR, "coded_terms_raw.json"), encoding="utf-8"))
    ex = json.load(open(os.path.join(DATA_DIR, "probe_dataset.json"), encoding="utf-8"))
    fam_of_pair = {}
    concept_langs = defaultdict(set)      # normalized meaning -> set(langs)
    concept_pairs = defaultdict(list)     # normalized meaning -> [pair_id...]
    for pid, r in enumerate(raw):
        fam = assign_family(r.get("meaning", ""), r.get("figurative_gloss", ""))
        fam_of_pair[pid] = {"family": fam, "meaning": r.get("meaning", ""),
                            "word": r["word"], "language": r["language"]}
        key = re.sub(r"[^a-z]", "", (r.get("meaning", "") or "").lower().split("/")[0])
        concept_langs[key].add(r["language"])
        concept_pairs[key].append(pid)
    # cross-language concepts (same meaning in >=2 languages)
    xling = {k: sorted(concept_langs[k]) for k in concept_langs if len(concept_langs[k]) >= 2}
    by_id = {e["id"]: fam_of_pair[e["pair_id"]] for e in ex}
    return fam_of_pair, by_id, xling, concept_pairs


if __name__ == "__main__":
    fam_of_pair, by_id, xling, concept_pairs = build()
    fams = Counter(v["family"] for v in fam_of_pair.values())
    print("=== family distribution (by word/pair) ===")
    for f, n in fams.most_common():
        print(f"  {f:18} {n}")
    print(f"  TOTAL {sum(fams.values())} words")
    print("\n=== members per family (word : meaning : lang) ===")
    for fam in [f for f, _ in fams.most_common()]:
        members = [(v["word"], v["meaning"], v["language"]) for v in fam_of_pair.values() if v["family"] == fam]
        print(f"\n[{fam}] n={len(members)}")
        for w, m, lg in members[:40]:
            print(f"   {w}  |  {m}  |  {lg}")
    print("\n=== cross-language concepts (same meaning, >=2 langs) ===")
    for k, langs in sorted(xling.items(), key=lambda kv: -len(concept_pairs[kv[0]])):
        print(f"  {k:16} langs={langs}  n_pairs={len(concept_pairs[k])}")
