"""Build one text table for the error-scope study.

Rows: every post in the four public label files, the election-window net-new
units (posts + comments, 12 May - 23 Jun 2026), AfriHate train/test, CMCS, and our native-speaker
labelled Telegram posts (set "telegram": paper_pipeline snapshots telegram_human + election_human,
gold = final toxic label).
`build_texts.py pre` writes texts_pre.parquet: 300 random pre-election units per language.
Output: texts.parquet with columns set, row, lang, gold, text
(gold = -1 where there is none; AfriHate gold is binary toxic = hate|abuse).
Paths (env, optional; see es_paths.py): ES_OUT_DIR (texts.parquet, texts_pre.parquet, pre_pool_sizes.json;
default error_scope/), RP_DATA_DIR (CMCS probe_dataset.json; default repr_probe/data/).
NB election()/pre_election() re-read the Telegram corpus (data_fresh/, data/) relative to the repo root:
a rebuild reproduces the old public/election rows only if that corpus and netnew are unchanged.
"""
import json, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import es_paths
SANDBOX = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.dirname(SANDBOX)
EP = os.path.join(SANDBOX, "studies", "encoder_pilot")

PUBLIC = {"ethiohate": "ethiohate", "uhhlt": "uhhlt", "tiald": "tiald", "oromo7": "oromo"}
AFRI = {"amharic": "amh", "oromo": "orm", "tigrinya": "tir"}


def public():
    """All rows of the public label files. With PUBLIC_ROWS (rows.json of the pipeline's public snapshot)
    each row also gets `dup` (post already in another dataset or earlier in the file; not evaluated) and
    `seen_by` (';'-joined classifier groups trained on the post; see paper_pipeline/pull.py public())."""
    rows = json.load(open(os.environ["PUBLIC_ROWS"])) if os.environ.get("PUBLIC_ROWS") else None
    if rows is None:
        print("build_texts: PUBLIC_ROWS not set -> no duplicate / training-overlap columns", flush=True)
    for name, f in PUBLIC.items():
        d = pd.read_csv(os.path.join(EP, f"{f}_full_labels.csv"), usecols=["lang", "gold", "text"])
        d["set"], d["row"] = name, range(len(d))
        if rows is not None:
            r = rows[f]
            if len(r) != len(d) or any(int(x["gold"]) != int(g) for x, g in zip(r, d.gold)):
                raise RuntimeError(f"PUBLIC_ROWS does not match {f}_full_labels.csv: re-run pull.py public")
            d["dup"] = [x["dup"] for x in r]
            d["seen_by"] = [";".join(x["seen_by"]) for x in r]
        yield d


def election():
    sys.path.insert(0, os.path.join(SANDBOX, "corpus_scan"))
    os.chdir(ROOT)  # netnew resolves data dirs relative to the repo root
    from netnew import netnew_uids, _iter
    want = netnew_uids()
    rows, seen = [], set()
    for lang, _folder, e in _iter("data_fresh"):
        if lang not in AFRI:
            continue
        for u in [e["post"]] + e.get("comments", []):
            uid = u.get("uid")
            if uid in want.get(lang, ()) and uid not in seen:
                seen.add(uid)
                rows.append((lang, uid, u["text_content"]))
    d = pd.DataFrame(rows, columns=["lang", "uid", "text"])
    d["set"], d["row"], d["gold"] = "election", range(len(d)), -1
    return d


def pre_election(n=300, start="2025-11-01", end="2026-05-12"):
    """Random n units per language from our own Telegram baseline corpus, from the
    six months before the election window (same channels, same platform)."""
    sys.path.insert(0, os.path.join(SANDBOX, "corpus_scan"))
    os.chdir(ROOT)
    from netnew import _iter
    rows, seen = [], set()
    for lang, _folder, e in _iter("data"):
        if lang not in AFRI:
            continue
        for u in [e["post"]] + e.get("comments", []):
            uid, dt = u.get("uid"), str(u.get("date") or "")[:10]
            if uid and uid not in seen and start <= dt < end:
                seen.add(uid)
                rows.append((lang, uid, u["text_content"]))
    d = pd.DataFrame(rows, columns=["lang", "uid", "text"])
    sizes = d.groupby("lang").size().to_dict()  # pool sizes, for sample weights
    os.makedirs(es_paths.ES_OUT, exist_ok=True)
    json.dump(sizes, open(es_paths.out("pre_pool_sizes.json"), "w"))
    d = pd.concat([g.sample(min(n, len(g)), random_state=15) for _, g in d.groupby("lang")])
    d["set"], d["row"], d["gold"] = "pre_election", range(len(d)), -1
    return d


def _snapshot(ds):
    """CURRENT snapshot dir of a paper_pipeline dataset (env <DS>_SNAP overrides)."""
    env = os.environ.get(ds.upper() + "_SNAP")
    if env:
        return env
    base = os.path.join(ROOT, "paper_pipeline", "data", ds)
    return os.path.join(base, open(os.path.join(base, "CURRENT")).read().strip())


def _post_text(item):
    p = (item.get("payload") or {}).get("post")
    return (p.get("text_content") if isinstance(p, dict) else p) or ""


def telegram():
    """Native-speaker labelled Telegram posts (paper Section 3, "Telegram posts").
    telegram_human: final = adjudicated label, else the label all annotators agree on (else dropped).
    election_human: final three-way label; hate and abusive -> toxic (1), harmless -> 0, disagree dropped."""
    rows = []
    d = _snapshot("telegram_human")
    ds = {x["id"]: x["language"] for x in json.load(open(os.path.join(d, "datasets.json")))}
    items = {i["id"]: i for i in json.load(open(os.path.join(d, "items.json")))}
    adj = {a["item_id"]: int(a["is_toxic"]) for a in json.load(open(os.path.join(d, "adjudications.json")))
           if a.get("is_toxic") is not None}
    lab = {}
    for a in json.load(open(os.path.join(d, "annotations.json"))):
        x = a.get("data") or {}
        if x.get("skipped") is True or x.get("is_toxic") is None:
            continue
        lab.setdefault(a["item_id"], []).append(int(x["is_toxic"]))
    for iid, v in lab.items():
        final = adj.get(iid, v[0] if len(set(v)) == 1 else None)
        if final is not None and iid in items:
            it = items[iid]
            agreed = len(v) >= 2 and len(set(v)) == 1 and iid not in adj   # two labels, same, no adjudication
            rows.append((ds[it["dataset_id"]], it["external_id"], _post_text(it), final, agreed))
    d = _snapshot("election_human")
    items = {i["id"]: i for i in json.load(open(os.path.join(d, "items.json")))}
    tox = {"hate": 1, "abusive": 1, "harmless": 0}
    for r in json.load(open(os.path.join(d, "labels.json"))):
        if r["final"] in tox:
            it = items[r["item_id"]]
            rows.append((r["language"], it["external_id"], _post_text(it), tox[r["final"]], False))  # one label each
    out = pd.DataFrame(rows, columns=["lang", "uid", "text", "gold", "agreed"])
    out["set"], out["row"] = "telegram", range(len(out))
    return out


def afrihate():
    for split in ("train", "test"):
        parts = []
        for lang, code in AFRI.items():
            j = json.load(open(os.path.join(EP, "afrihate_cache", f"{code}_{split}.json")))
            parts.append(pd.DataFrame({"lang": lang, "text": j["text"],
                                       "gold": [1 if v in (1, 2) else 0 for v in j["label"]]}))
        d = pd.concat(parts, ignore_index=True)
        d["set"], d["row"] = f"afri_{split}", range(len(d))
        yield d


def cmcs():
    ex = json.load(open(es_paths.CMCS))
    d = pd.DataFrame({"lang": [e["language"] for e in ex], "text": [e["sentence"] for e in ex],
                      "gold": [e["label"] for e in ex], "uid": [e["id"] for e in ex]})
    d["set"], d["row"] = "cmcs", range(len(d))
    return d


if __name__ == "__main__":
    if sys.argv[1:] == ["pre"]:  # appended later
        pre = pre_election()
        pre.to_parquet(es_paths.out("texts_pre.parquet"), index=False)
        print(pre.groupby("lang").size().to_string())
        sys.exit()
    out = pd.concat([*public(), election(), *afrihate(), cmcs(), telegram()], ignore_index=True)
    out["text"] = out["text"].fillna("").astype(str)
    out["uid"] = out.get("uid")
    if "dup" in out:
        out["dup"] = out["dup"].fillna(False).astype(bool)
        out["seen_by"] = out["seen_by"].fillna("").astype(str)
        print("public duplicates (not evaluated):", int(out.dup.sum()))
    out["agreed"] = out["agreed"].fillna(False).astype(bool) if "agreed" in out else False
    os.makedirs(es_paths.ES_OUT, exist_ok=True)
    out.to_parquet(es_paths.out("texts.parquet"), index=False)
    print(out.groupby(["set", "lang"]).size().to_string())
    print("total", len(out))
