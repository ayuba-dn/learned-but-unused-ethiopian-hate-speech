"""Shared, environment-configurable locations for the error-scope scripts.

All optional; unset = the historical locations (everything inside error_scope/, CMCS from
repr_probe/data/).
  ES_OUT_DIR   generated error-scope files: texts.parquet, texts_pre.parquet, texts_icb.parquet,
               pre_pool_sizes.json, enc/<slug>/..., results_free.json   (default: error_scope/)
  RP_DATA_DIR  CMCS input folder holding probe_dataset.json             (default: repr_probe/data/)
Static annotation inputs stay in error_scope/ regardless (sample.csv, adj/*.jsonl), as do the
encoder_pilot triage CSVs: they are keyed to the public/election rows, not to CMCS.
Env values are made absolute at import, because build_texts.py chdirs to the repo root.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ES_OUT = os.path.abspath(os.environ["ES_OUT_DIR"]) if os.environ.get("ES_OUT_DIR") else HERE
_RP_DATA = (os.path.abspath(os.environ["RP_DATA_DIR"]) if os.environ.get("RP_DATA_DIR")
            else os.path.join(HERE, "..", "repr_probe", "data"))
CMCS = os.path.join(_RP_DATA, "probe_dataset.json")


SEEN_GROUP = {"textdetox-xlmr-large": "textdetox"}  # encoder slug -> rows.json seen_by group


def eval_ok(t, slug):
    """Boolean array over texts.parquet rows: False for public duplicates and for posts in this encoder's
    own training data (columns from build_texts with PUBLIC_ROWS; all True if they are absent)."""
    import numpy as np
    ok = np.ones(len(t), dtype=bool)
    if "dup" in t:
        ok &= ~t["dup"].fillna(False).astype(bool).values
        g = SEEN_GROUP.get(slug)
        if g:
            ok &= ~t["seen_by"].fillna("").str.split(";").map(lambda s: g in s).values
    return ok


def out(*p):
    """Path under ES_OUT (generated files)."""
    return os.path.join(ES_OUT, *p)


def check_cmcs_alignment(cmcs_rows, ex):
    """Guard: the cmcs rows of texts.parquet must be the probe_dataset.json items, in order
    (target_word alignment depends on it). Raises if texts.parquet was built from another CMCS."""
    uids = list(cmcs_rows["uid"])
    ids = [e["id"] for e in ex]
    if uids != ids:
        raise RuntimeError(f"texts.parquet cmcs rows ({len(uids)}) do not match {CMCS} ({len(ids)}): "
                           "rebuild texts.parquet with the same RP_DATA_DIR / ES_OUT_DIR")
