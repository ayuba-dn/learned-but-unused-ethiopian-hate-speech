"""RQ1 on our native-speaker labelled Telegram posts (paper Section 3, "Telegram posts"; 822 posts).

For each classifier with real-post features (es_paths transfer encoders), the DEPLOYED head's toxic
probability (enc/<slug>/ptox.npy, written by encode.py) is thresholded per language at the AfriHate
test split's 5%, 10% (main) and 20% false-positive rate. The AfriHate test split is used only for this
calibration; nothing thresholded is reported on it.

Per classifier x language x subset (all posts; posts where two annotators agreed without adjudication):
  miss rate on toxic posts and flag rate on non-toxic posts, Wilson 95% CIs; AUC with a bootstrap 95% CI
  (resampling within each class). The set is scan-selected, so rates are conditional on this sample and
  are not prevalence estimates.
Also writes telegram_examples.csv: up to 6 missed toxic and 6 flagged non-toxic agreed posts per language
for AfroXLMR-Social at the main threshold (offensive content).

Paths: ES_OUT_DIR (texts.parquet, enc/). Output: ES_OUT_DIR/telegram_rq1.json, telegram_examples.csv.
"""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import es_paths  # noqa: E402
import build_texts  # noqa: E402

ENCODERS = ["AfroXLMR-Social", "afro-xlmr-base", "mbert", "textdetox-xlmr-large"]
FPRS = {"fpr05": 0.05, "fpr10": 0.10, "fpr20": 0.20}
REPS = 2000


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(p, 3), round(max(0, c - h), 3), round(min(1, c + h), 3)]


def auc_ci(y, p, rng):
    if not (0 < y.sum() < len(y)):
        return [None, None, None]
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(REPS):
        ix = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(roc_auc_score(y[ix], p[ix]))
    return [round(float(roc_auc_score(y, p)), 3)] + [round(float(np.percentile(vals, q)), 3) for q in (2.5, 97.5)]


def main():
    t = pd.read_parquet(es_paths.out("texts.parquet"))
    tg_idx = np.where(t.set.values == "telegram")[0]
    ref = build_texts.telegram().reset_index(drop=True)          # same snapshots, same order
    tg = t.iloc[tg_idx].reset_index(drop=True)
    if len(ref) != len(tg) or not (ref.text.fillna("").str.strip().values == tg.text.str.strip().values).all():
        raise RuntimeError("telegram rows in texts.parquet do not match the snapshots: rerun build_texts")
    agreed = ref.agreed.values.astype(bool)
    y_all = tg.gold.values.astype(int)
    te = (t.set == "afri_test").values
    rng = np.random.default_rng(29)
    res = {"note": "deployed heads; thresholds = AfriHate-test FPR quantiles per language; scan-selected sample",
           "n": int(len(tg)), "n_agreed": int(agreed.sum()), "encoders": {}}
    ex_rows = []
    for e in ENCODERS:
        f = es_paths.out("enc", e, "ptox.npy")
        if not os.path.exists(f):
            print(f"[{e}] no ptox.npy, skipped", flush=True)
            continue
        p_all = np.load(f).astype(float)
        if len(p_all) != len(t):
            raise RuntimeError(f"[{e}] ptox.npy length {len(p_all)} != texts {len(t)}")
        p = p_all[tg_idx]
        thr = {k: {lg: float(np.quantile(p_all[te & (t.lang == lg).values & (t.gold == 0).values], 1 - v))
                   for lg in tg.lang.unique()} for k, v in FPRS.items()}
        out = {"thresholds": {k: {lg: round(x, 4) for lg, x in d.items()} for k, d in thr.items()}}
        for lg in sorted(tg.lang.unique()):
            for sub, m in (("all", np.ones(len(tg), bool)), ("agreed", agreed)):
                mk = m & (tg.lang.values == lg)
                y, pp = y_all[mk], p[mk]
                r = {"n": int(mk.sum()), "n_toxic": int(y.sum()), "auc": auc_ci(y, pp, rng)}
                for k in FPRS:
                    pred = pp >= thr[k][lg]
                    r[k] = {"miss_toxic": wilson(int((~pred[y == 1]).sum()), int((y == 1).sum())),
                            "flag_nontoxic": wilson(int(pred[y == 0].sum()), int((y == 0).sum()))}
                out.setdefault(lg, {})[sub] = r
            if e == "AfroXLMR-Social":
                mk = agreed & (tg.lang.values == lg)
                pred = p >= thr["fpr10"][lg]
                for kind, sel in (("missed_toxic", mk & (y_all == 1) & ~pred), ("flagged_nontoxic", mk & (y_all == 0) & pred)):
                    for i in np.where(sel)[0][:6]:
                        ex_rows.append(dict(lang=lg, kind=kind, uid=tg.uid.iloc[i], p_toxic=round(float(p[i]), 3),
                                            text=tg.text.iloc[i]))
        res["encoders"][e] = out
        print(f"[{e}] done", flush=True)
    json.dump(res, open(es_paths.out("telegram_rq1.json"), "w"), indent=1, ensure_ascii=False)
    pd.DataFrame(ex_rows).to_csv(es_paths.out("telegram_examples.csv"), index=False)
    print("wrote", es_paths.out("telegram_rq1.json"))


if __name__ == "__main__":
    main()
