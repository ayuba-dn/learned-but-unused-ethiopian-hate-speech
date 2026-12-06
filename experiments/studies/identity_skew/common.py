"""Shared pieces for the identity-term analysis: texts, lexicon, matcher."""
import os, re, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REL = os.path.join(ROOT, "paper_pipeline", "results", "release-4c8ad985")
sys.path.insert(0, os.path.join(HERE, "..", "error_scope"))
import slice_eval as S  # noqa: E402  identity_terms() = IDENTITY_TERMS of fp_icb/naturalistic/mine_icb.py
TERMS = S.identity_terms()
LANGS = ["amharic", "oromo", "tigrinya"]
STRIP = {"oromo": re.compile(r"\bAfaan\s+Oromoo\w*", re.I)}   # the language's own name, not a group mention
HUMAN_SETS = ["afri_train", "afri_test", "ethiohate", "uhhlt", "tiald", "oromo7", "telegram"]


def pattern(forms):
    geez = [re.escape(f) for f in forms if not f[0].isascii()]
    lat = [re.escape(f) for f in forms if f[0].isascii()]
    parts = ([r"(?:%s)" % "|".join(geez)] if geez else []) + ([r"\b(?:%s)" % "|".join(lat)] if lat else [])
    return re.compile("|".join(parts), re.I)


PAT = {lg: {g: pattern(fs) for g, fs in gs.items()} for lg, gs in TERMS.items()}


def groups_named(text, lang):
    t = STRIP[lang].sub(" ", text) if lang in STRIP else text
    return [g for g, p in PAT[lang].items() if p.search(t)]


def texts():
    t = pd.read_parquet(os.path.join(REL, "error_scope", "texts.parquet"))
    t = t[t.set.isin(HUMAN_SETS)].copy()
    t["text"] = t.text.astype(str)
    t = t.drop_duplicates(["set", "lang", "text"])
    t["groups"] = [groups_named(x, lg) for x, lg in zip(t.text, t.lang)]
    t["n_groups"] = t.groups.map(len)
    return t.reset_index(drop=True)
