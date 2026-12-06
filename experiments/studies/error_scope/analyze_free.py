"""Analyses of the real-post sample that need no new labels.

1. Scope: apparent errors of the deployed heads (D) under published labels, all public posts.
2. Repair vs published labels: heads B, Bp, Rs, R at matched 10% FPR on all public posts,
   plus the figurative subset (gpt-5.4-mini tags on the public sample, Amharic + Oromo).
3. Label noise: share of apparent errors judged gold-wrong by the earlier single-LLM triage
   (gpt-5.4-mini, slur-free model-vs-gold disagreements; hate / not_hate / borderline).
4. Election window: the posts both panel LLMs labelled (Amharic 600, Oromo 246).
Weights on sample subsets are recomputed as stratum size / labelled items in that stratum.
Writes results_free.json. Usage: python analyze_free.py [noise gold auc form election]
Paths (env, optional; see es_paths.py): ES_OUT_DIR (texts.parquet, enc/<e>/scores.parquet in;
results_free.json out, merged per part; default error_scope/). sample.csv and adj/ stay in error_scope/.
"""
import json, os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import es_paths
EP = os.path.join(HERE, "..", "encoder_pilot")
ENCODERS = ["AfroXLMR-Social", "afro-xlmr-base", "textdetox-xlmr-large", "mbert"]
HEADS = ["D", "B", "Bp", "Rs", "R"]
PUBLIC = ["ethiohate", "uhhlt", "tiald", "oromo7"]
REPS = 500
rng = np.random.default_rng(15)


def ci(vals, est):
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return [round(float(est), 3), round(float(lo), 3), round(float(hi), 3)]


def paired_gold(y, a, b):
    """Recall and FPR difference a-b against gold y, bootstrap over items."""
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    def stat(p, n):
        return a[p].mean() - b[p].mean(), a[n].mean() - b[n].mean()
    r, f = stat(pos, neg)
    bs = [stat(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(REPS)]
    return ci([x[0] for x in bs], r), ci([x[1] for x in bs], f)


def load_scores(e):
    sc = pd.read_parquet(es_paths.out("enc", e, "scores.parquet"))
    return sc[sc.set.isin(PUBLIC)].reset_index(drop=True)


def overlap_mask(sc, e):
    """Drop the public posts whose text also appears in AfriHate train, public duplicates, and posts in
    encoder e's own training data (es_paths.eval_ok)."""
    t = pd.read_parquet(es_paths.out("texts.parquet"))
    afri = set(t.loc[t.set == "afri_train", "text"].str.strip())
    ok = es_paths.eval_ok(t, e)
    pub = t[t.set.isin(PUBLIC)]
    keep = (~pub.text.str.strip().isin(afri).values) & ok[pub.index.values]
    if not (pub.set.values == sc.set.values).all() or not (pub.row.values == sc.row.values).all():
        raise RuntimeError("scores.parquet and texts.parquet public rows are not aligned")
    return keep


def part1_2(res):
    res["scope"], res["repair_gold"] = [], []
    for e in ENCODERS:
        sc = load_scores(e)
        sc = sc[overlap_mask(sc, e)]
        groups = list(sc.groupby(["set", "lang"])) + [(("ALL", lg), g) for lg, g in sc.groupby("lang")]
        for (st, lg), g in groups:
            y = g.gold.values
            pos, neg = y == 1, y == 0
            row = dict(encoder=e, set=st, lang=lg, n=len(g), n_gold_toxic=int(pos.sum()))
            for h in HEADS:
                p, p05 = g[f"{h}_pred"].values, g[f"{h}_pred05"].values
                row[f"{h}_miss"] = round(float((p[pos] == 0).mean()), 3)
                row[f"{h}_flag"] = round(float((p[neg] == 1).mean()), 3)
                if h == "D":
                    row["D_fn"], row["D_fp"] = int((p[pos] == 0).sum()), int((p[neg] == 1).sum())
                    row["D_miss05"] = round(float((p05[pos] == 0).mean()), 3)
                    row["D_flag05"] = round(float((p05[neg] == 1).mean()), 3)
            if st != "ALL":
                res["scope"].append({k: row[k] for k in ("encoder", "set", "lang", "n", "n_gold_toxic",
                                                          "D_fn", "D_fp", "D_miss", "D_flag", "D_miss05", "D_flag05")})
            for c in ("B", "Bp", "Rs"):
                r, f = paired_gold(y, g.R_pred.values, g[f"{c}_pred"].values)
                row[f"R-{c}_recall"], row[f"R-{c}_flag"] = r, f
            ok_r, ok_b = g.R_pred.values == y, g.B_pred.values == y
            row["fixed"], row["introduced"] = int((ok_r & ~ok_b).sum()), int((~ok_r & ok_b).sum())
            res["repair_gold"].append(row)
            print(f"{e:22s} {st:9s} {lg:8s} n={len(g):6d}  D miss {row['D_miss']:.2f} flag {row['D_flag']:.2f} | "
                  f"recall B {1-row['B_miss']:.3f} R {1-row['R_miss']:.3f} R-B {row['R-B_recall']} R-Rs {row['R-Rs_recall']} "
                  f"flagΔ {row['R-B_flag']}  fixed {row['fixed']} introduced {row['introduced']}", flush=True)


def sample_with(keys_needed):
    s = pd.read_csv(os.path.join(HERE, "sample.csv"))
    lab = {}
    for name, field in keys_needed.items():
        p = os.path.join(HERE, "adj", name)
        lab[name] = {j["key"]: j[field] for j in map(json.loads, open(p))}
        s[name] = s.key.map(lab[name])
    return s


def reweight(g, pool_counts):
    """stratum size / labelled items in stratum (union of random + enriched draws)."""
    n_lab = g.stratum.value_counts()
    return g.stratum.map(pool_counts) / g.stratum.map(n_lab)


def stratum_sizes(pool, lang):
    """Full-pool stratum sizes recovered from the original w_all weights."""
    s = pd.read_csv(os.path.join(HERE, "sample.csv"))
    g = s[(s.pool == pool) & (s.lang == lang)]
    return (g.groupby("stratum").w_all.sum()).round().to_dict()


def wboot(g, fn, strata="stratum"):
    groups = [x.index.values for _, x in g.groupby(strata)]
    est = fn(g)
    vals = []
    for _ in range(REPS):
        b = g.loc[np.concatenate([rng.choice(ix, len(ix)) for ix in groups])]
        vals.append(fn(b))
    return ci(vals, est)


def wmean(x, w, m):
    return float((x[m] * w[m]).sum() / w[m].sum()) if w[m].sum() > 0 else float("nan")


def attach_preds(s):
    for i, e in enumerate(ENCODERS):
        sc = pd.read_parquet(es_paths.out("enc", e, "scores.parquet"))
        cols = [f"{h}_pred" for h in HEADS]
        sc = sc[["set", "row"] + (["gold"] if i == 0 else []) + cols].rename(columns={c: f"{e}:{c}" for c in cols})
        s = s.merge(sc, on=["set", "row"], how="left")
    return s


def part2b(res):
    """Figurative subset of the public sample, against published labels."""
    s = attach_preds(sample_with({"fig_gpt_5_4_mini.jsonl": "form"}))
    s = s[(s.pool == "public") & s["fig_gpt_5_4_mini.jsonl"].notna()]
    res["repair_gold_by_form"] = {}
    for lg, g in s.groupby("lang"):
        g = g.reset_index(drop=True)
        g["w"] = reweight(g, stratum_sizes("public", lg))
        for form in ("figurative", "literal", "none"):
            m = (g["fig_gpt_5_4_mini.jsonl"] == form).values
            for e in ENCODERS:
                def d_rec(b, e=e, form=form):
                    mm = (b["fig_gpt_5_4_mini.jsonl"] == form).values & (b.gold == 1).values
                    return wmean(b[f"{e}:R_pred"].values, b.w.values, mm) - wmean(b[f"{e}:B_pred"].values, b.w.values, mm)
                res["repair_gold_by_form"][f"{lg}/{form}/{e}"] = {
                    "n": int(m.sum()), "n_gold_toxic": int((m & (g.gold == 1).values).sum()),
                    "R-B_recall": wboot(g, d_rec)}
    for k, v in res["repair_gold_by_form"].items():
        print("form", k, v, flush=True)


def part2a_auc(res):
    """Threshold-free: AUC of each head's score against published labels, per dataset."""
    res["auc_gold"] = []
    for e in ENCODERS:
        sc = load_scores(e)
        sc = sc[overlap_mask(sc, e)].reset_index(drop=True)
        for st, g in list(sc.groupby("set")) + [("ALL", sc)]:
            y = g.gold.values
            row = dict(encoder=e, set=st, n=len(g))
            for h in HEADS:
                row[h] = round(float(roc_auc_score(y, g[h].values)), 3)
            idx = np.arange(len(g))
            bs = []
            for _ in range(200):
                b = rng.choice(idx, len(idx))
                bs.append(roc_auc_score(y[b], g.R.values[b]) - roc_auc_score(y[b], g.B.values[b]))
            row["R-B"] = ci(bs, row["R"] - row["B"])
            res["auc_gold"].append(row)
            print("auc", row, flush=True)


def part3(res):
    files = {"EthioHate": "all_triaged_full.csv", "uhhlt": "uhhlt_all_triaged.csv",
             "TiALD": "tiald_all_triaged.csv", "Oromo#7": "oromo_all_triaged.csv"}
    out = []
    for name, f in files.items():
        d = pd.read_csv(os.path.join(EP, f))
        for (lg, err), g in d.groupby(["lang", "error"]):
            c = g.gpt.value_counts()
            n = int(c.sum())
            # FN = gold toxic, models say no: gold wrong if the triage says not_hate.
            # FP = gold benign, models flag: gold wrong if the triage says hate.
            wrong = c.get("not_hate", 0) if err == "FN" else c.get("hate", 0)
            real = c.get("hate", 0) if err == "FN" else c.get("not_hate", 0)
            out.append(dict(dataset=name, lang=lg, error=err, n=n, gold_wrong=int(wrong),
                            gold_wrong_share=round(wrong / n, 3), real_model_error=int(real),
                            real_share=round(real / n, 3), borderline_share=round(c.get("borderline", 0) / n, 3)))
    res["label_noise_triage"] = out
    print(pd.DataFrame(out).to_string(), flush=True)


def part4(res):
    s = attach_preds(sample_with({"label_gpt_5_4.jsonl": "label", "label_gemini_3_1_pro.jsonl": "label",
                                  "fig_gpt_5_4_mini.jsonl": "form"}))
    s = s[(s.pool == "election") & s["label_gpt_5_4.jsonl"].notna() & s["label_gemini_3_1_pro.jsonl"].notna()]
    s["panel"] = np.where(s["label_gpt_5_4.jsonl"] == s["label_gemini_3_1_pro.jsonl"], s["label_gpt_5_4.jsonl"], "contested")
    res["election_panel"] = {}
    for lg, g in s.groupby("lang"):
        if len(g) < 100:
            continue
        g = g.reset_index(drop=True)
        g["w"] = reweight(g, stratum_sizes("election", lg))
        ok = (g.panel != "contested").values
        hate = (g.panel == "hate").values
        nonhate = ok & ~hate
        r = {"n": len(g), "labelled_by_stratum": g.stratum.value_counts().to_dict(),
             "contested_rate": round(float(1 - ok.mean()), 3),
             "panel_counts": g.panel.value_counts().to_dict(),
             "agreement_raw": round(float(ok.mean()), 3)}
        rnd = g[g.random].reset_index(drop=True)
        if len(rnd):
            r["hate_prevalence_random"] = wboot(rnd, lambda b: float((b.panel == "hate")[b.panel != "contested"].mean()), strata="lang")
            r["hostile_prevalence_random"] = wboot(rnd, lambda b: float(b.panel.isin(["hate", "abusive"])[b.panel != "contested"].mean()), strata="lang")
        for e in ENCODERS:
            def rec(b, h, e=e):
                return wmean(b[f"{e}:{h}_pred"].values, b.w.values, (b.panel == "hate").values)
            def flg(b, h, e=e):
                return wmean(b[f"{e}:{h}_pred"].values, b.w.values, ((b.panel != "contested") & (b.panel != "hate")).values)
            r[e] = {"D_miss": wboot(g, lambda b: 1 - rec(b, "D")), "D_flag": wboot(g, lambda b: flg(b, "D")),
                    "B_recall": wboot(g, lambda b: rec(b, "B")), "R_recall": wboot(g, lambda b: rec(b, "R")),
                    "R-B_recall": wboot(g, lambda b: rec(b, "R") - rec(b, "B")),
                    "R-Rs_recall": wboot(g, lambda b: rec(b, "R") - rec(b, "Rs")),
                    "R-B_flag": wboot(g, lambda b: flg(b, "R") - flg(b, "B"))}
        res["election_panel"][lg] = r
        print("election", lg, json.dumps(r), flush=True)


if __name__ == "__main__":
    path = es_paths.out("results_free.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    parts = {"noise": part3, "gold": part1_2, "auc": part2a_auc, "form": part2b, "election": part4}
    for name in sys.argv[1:] or parts:  # results are merged, so parts can be re-run alone
        parts[name](res)
        json.dump(res, open(path, "w"), indent=1, default=str)
    print("wrote results_free.json")
