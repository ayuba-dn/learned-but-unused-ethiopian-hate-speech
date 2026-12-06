"""Robustness check: the existing native check of apparent errors, split by
whether the post names a group. Reads the frozen llm_checks snapshot of the release (no app DB, no new labels).
Human label rule as in error_scope/human_check/score_llm_checks.py (adjudication, else agreeing annotators).
Quantity: share of flagged benign-labelled posts (FP) and missed toxic-labelled posts (FN) whose published label the
native speakers judged wrong, stratum-weighted as in the paper, per language x named/none, with counts.
Writes out/check_native_split.json."""
import ast, collections, csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DATA = os.path.join(ROOT, "paper_pipeline", "data")
REL = json.load(open(os.path.join(DATA, "RELEASE.json")))
SNAP = os.path.join(DATA, "llm_checks", REL["datasets"]["llm_checks"])
KEY = os.path.join(ROOT, "experiments", "studies", "error_scope", "human_check", "out", "key_llm_audit.csv")
sys.path.insert(0, os.path.join(ROOT, "experiments", "studies", "identity_skew"))
from common import groups_named  # noqa: E402
OUT = os.environ.get("CHECKS_OUT") or os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)

J = lambda f: json.load(open(os.path.join(SNAP, f)))


def parse(p):
    if isinstance(p, dict):
        return p
    try:
        return json.loads(p)
    except Exception:
        return ast.literal_eval(p)


def human_labels():
    ds = {d["id"] for d in J("datasets.json") if d["name"].endswith("_llm_audit_check_hsd.csv")}
    items = {i["id"]: (i["external_id"], parse(i["payload"])) for i in J("items.json") if i["dataset_id"] in ds}
    adj = {a["item_id"]: a for a in J("adjudications.json")}
    lab = collections.defaultdict(list)
    for a in J("annotations.json"):
        d = a["data"] if isinstance(a["data"], dict) else parse(a["data"] or "{}")
        if a["item_id"] in items and not d.get("skipped") and d.get("hsd_class"):
            lab[a["item_id"]].append(d["hsd_class"])
    final, text = {}, {}
    for iid, (eid, pl) in items.items():
        text[eid] = pl.get("post", "")
        v, a = lab.get(iid, []), adj.get(iid)
        if a and a.get("hsd_class"):
            final[eid] = a["hsd_class"]
        elif v and len(set(v)) == 1:
            final[eid] = v[0]
    return final, text


def main():
    final, text = human_labels()
    key = [r for r in csv.DictReader(open(KEY, encoding="utf-8")) if r["entry_id"] in final]
    rows = []
    for r in key:
        r = dict(r, human=final[r["entry_id"]], named=bool(groups_named(text.get(r["entry_id"], ""), r["lang"])))
        rows.append(r)
    res = {"snapshot": REL["datasets"]["llm_checks"], "labelled": len(rows)}
    for lang in ("amharic", "oromo", "tigrinya"):
        rr = [r for r in rows if r["lang"] == lang]
        cnt = collections.Counter(r["stratum"] for r in rr)
        for r in rr:
            r["w"] = int(r["stratum_size"]) / cnt[r["stratum"]]
        out = {}
        for err, wrong in (("FP", "hate"), ("FN", "not_hate")):
            for grp, sel in (("named", True), ("none", False), ("all", None)):
                sub = [r for r in rr if r["error"] == err and (sel is None or r["named"] == sel)]
                hb = lambda r: "hate" if r["human"] == "hate" else "not_hate"
                k = sum(hb(r) == wrong for r in sub)
                out[f"{err}_{grp}"] = {"n": len(sub), "n_label_wrong": k,
                                       "weighted_share": (round(sum(r["w"] for r in sub if hb(r) == wrong) /
                                                                sum(r["w"] for r in sub), 3) if sub else None)}
        res[lang] = out
        print(lang, {k: (v["n"], v["n_label_wrong"], v["weighted_share"]) for k, v in out.items()})
    json.dump(res, open(os.path.join(OUT, "check_native_split.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
