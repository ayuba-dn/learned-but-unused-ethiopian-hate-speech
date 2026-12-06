"""Categorise coded minimal pairs for per-category error analysis.

Rule-based tags from the literal meaning + English glosses (the coded_terms rows
carry both). Categories are not mutually exclusive; we assign the first matching
in priority order plus keep a coarse primary type. This is heuristic and only
used to summarise where each head helps -- documented as such.
Paths (env, optional): RP_DATA_DIR (coded_terms_raw.json, probe_dataset.json; default data/).
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
from config import DATA_DIR

ANIMALS = ["donkey", "dog", "snake", "sheep", "hyena", "monkey", "pig", "mule",
           "elephant", "crow", "chicken", "rooster", "goat", "ox", "beast", "wolf",
           "chameleon", "beetle", "tick", "weevil", "locust", "lice", "horse",
           "cattle", "livestock", "wild", "animal", "fish"]
POLITICAL = ["government", "regime", "administration", "system", "public", "nation",
             "state", "official", "leader", "politician", "chairman", "govern",
             "country", "citizen", "authority", "party", "election"]
BODY = ["thin", "fat", "overweight", "sterile", "tall", "short", "dirty", "ugly",
        "skin", "belly", "tongue", "head", "hand", "body"]
FOOD = ["flaxseed", "butter", "porridge", "grain", "chaff", "dough", "food",
        "unseasoned", "dish", "gourd", "dregs", "raw", "cook"]


def _tag(meaning, gloss, harmless_gloss):
    txt = f"{meaning} {gloss} {harmless_gloss}".lower()
    fig = gloss.lower()
    tags = []
    if any(re.search(rf"\b{a}", txt) for a in ANIMALS):
        tags.append("animal_metaphor")
    if any(p in fig for p in POLITICAL):
        tags.append("political_coded")
    if any(b in fig for b in BODY):
        tags.append("body_appearance")
    if any(f in txt for f in FOOD):
        tags.append("object_food_metaphor")
    # indirect insult: figurative gloss is a person-directed pejorative w/o slur
    if any(k in fig for k in ["stupid", "foolish", "useless", "worthless", "incompetent",
                              "coward", "idiot", "fool", "brainless", "shallow", "dumb",
                              "naive", "untrustworthy", "promiscuous", "lazy"]):
        tags.append("indirect_insult")
    if not tags:
        tags.append("other")
    primary = tags[0]
    return primary, tags


def build_categories():
    raw = json.load(open(os.path.join(DATA_DIR, "coded_terms_raw.json"), encoding="utf-8"))
    ex = json.load(open(os.path.join(DATA_DIR, "probe_dataset.json"), encoding="utf-8"))
    # map pair_id -> raw row (dataset build preserved order/index)
    cats = {}
    for pid, r in enumerate(raw):
        primary, tags = _tag(r.get("meaning", ""), r.get("figurative_gloss", ""),
                             r.get("literal_gloss", ""))
        cats[pid] = {"primary": primary, "tags": tags,
                     "word": r["word"], "meaning": r.get("meaning", "")}
    # attach to each example by pair_id
    by_id = {}
    for e in ex:
        by_id[e["id"]] = cats.get(e["pair_id"], {"primary": "other", "tags": ["other"]})
    return cats, by_id


if __name__ == "__main__":
    from collections import Counter
    cats, _ = build_categories()
    print(Counter(c["primary"] for c in cats.values()))
    allt = Counter(t for c in cats.values() for t in c["tags"])
    print("all tags:", allt)
