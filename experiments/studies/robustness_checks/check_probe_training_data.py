"""Robustness check: is the probe's CMCS advantage due to its CMCS training data?

Part A, all 11 classifiers, the SAME frozen features (sentence mean-pool of the fine-tuned / deployed encoder,
every layer):
  afrihate_probe   logistic regression trained on AfriHate train (the head's own training data and label
                   mapping, abuse/hate -> 1) for the classifier's languages, scored on CMCS. Layer chosen on a
                   held-out 20% of AfriHate (no CMCS used), and also reported at the last layer.
  cmcs_probe       the paper's probe procedure (probe_controls.nested: word-grouped 5-fold CV, nested layer
                   choice, 3 fold seeds) on the same mean-pool features.
  head             the deployed head's CMCS AUC (paper macro whCmcsHead*).
If the AfriHate probe scores like the head and the CMCS probe on the same features scores high, the probe-head
gap follows the training data on all 11 classifiers (not just the two pretrained encoders of app:heads).

Part B, learning curve on the paper's probe features (emb_<slug>_target_mean.npz, release out/): word-grouped
5-fold CV x 3 seeds; in each training fold keep n randomly drawn pairs (both sentences), 5 draws; fixed layer =
the modal layer the paper's nested procedure picks on the full data (stated as a limitation).

Writes out/check_probe_training_data.json. Feature cache: robustness_checks/cache/."""
import json, os, re, sys, time
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RELJ = json.load(open(os.path.join(ROOT, "paper_pipeline", "data", "RELEASE.json")))
RES = os.path.join(ROOT, "paper_pipeline", "results", RELJ["release"])
CACHE = os.path.join(HERE, "cache"); os.makedirs(CACHE, exist_ok=True)
os.environ["RP_DATA_DIR"] = os.path.join(ROOT, "paper_pipeline", "data", "cmcs", RELJ["datasets"]["cmcs"])
os.environ["RP_OUT_DIR"] = CACHE
RP = os.path.join(ROOT, "experiments", "studies", "repr_probe")
sys.path.insert(0, RP); sys.path.insert(0, os.path.join(ROOT, "experiments", "studies", "fp_icb"))
import dataset as D  # noqa: E402
import extract as X  # noqa: E402
import features as F  # noqa: E402
import probe_controls as PC  # noqa: E402
from probe1 import word_groups  # noqa: E402
from icb_eval import EXT_LANGS  # noqa: E402
from config import downstream_path  # noqa: E402

OUT = os.environ.get("CHECKS_OUT") or os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
MAC = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}",
                      open(os.path.join(os.environ.get("PAPER_DIR", "paper"), "numbers.tex")).read()))
ALL3 = ["amharic", "oromo", "tigrinya"]
AFRI = os.path.join(ROOT, "experiments", "studies", "encoder_pilot", "afrihate_cache")
CFG = {"amharic": "amh", "tigrinya": "tir", "oromo": "orm"}
# macro key, release emb slug, model path, with_head, languages
MODELS = [("Mbert", "bert-base-multilingual-cased", None, True, ALL3),
          ("Xlmr", "xlm-roberta-base", None, True, ALL3),
          ("Glot", "glot500-base", None, True, ALL3),
          ("Afriberta", "afriberta_large", None, True, ALL3),
          ("Afrobase", "afro-xlmr-base", None, True, ALL3),
          ("Social", "AfroXLMR-Social", None, True, ALL3)] + [
    (k, f"ext_{s}", h, False, EXT_LANGS[h]) for k, s, h in (
        ("Uhhlt", "uhhlt-Amharic-HSD", "uhhlt/amharic-hate-speech"),
        ("Tiroberta", "TiRoBERTa-abuse", "fgaim/tiroberta-abusiveness-detection"),
        ("DetoxGlot", "textdetox-glot500", "textdetox/glot500-toxicity-classifier"),
        ("DetoxXlmr", "textdetox-xlmr-large", "textdetox/xlmr-large-toxicity-classifier-v2"),
        ("Mmbert", "mmBERT-multiling", "GhadeerALbadani/mmbert-Multilingual_detection_of_hate_speech"))]
DEV = "mps"
CENSUS = {"Mbert": "mBERT", "Xlmr": "XLM-R base", "Glot": "Glot500", "Afriberta": "AfriBERTa",
          "Afrobase": "AfroXLMR base", "Social": "AfroXLMR-Social", "Uhhlt": "uhhlt (ext)",
          "Tiroberta": "TiRoBERTa (ext)", "DetoxGlot": "textdetox Glot500 (ext)",
          "DetoxXlmr": "textdetox XLM-R-L (ext)", "Mmbert": "mmBERT (ext)"}
HS = json.load(open(os.path.join(RES, "census", "census_cmcs_scores.json")))
NB = 2000


def head_scores(key, ids):
    d = HS[CENSUS[key]]; m = dict(zip(map(str, d["ids"]), d["p"]))
    p = np.array([m.get(str(i)) for i in ids], dtype=object)
    assert all(v is not None for v in p), key
    return p.astype(float)


def boot(y, pid, a, b=None, seed=0):
    """AUC(a) [and AUC(a)-AUC(b)] with a 95% bootstrap interval over pairs."""
    rng = np.random.default_rng(seed); pid = np.asarray(pid).astype(str)
    u = np.unique(pid); idx = {p: np.where(pid == p)[0] for p in u}
    va, vd = [], []
    for _ in range(NB):
        ii = np.concatenate([idx[p] for p in rng.choice(u, len(u))])
        if len(np.unique(y[ii])) < 2:
            continue
        va.append(auc(y[ii], a[ii]))
        if b is not None:
            vd.append(va[-1] - auc(y[ii], b[ii]))
    r = {"auc": auc(y, a), "ci": [float(np.percentile(va, 2.5)), float(np.percentile(va, 97.5))]}
    if b is not None:
        r.update(diff=auc(y, a) - auc(y, b), diff_ci=[float(np.percentile(vd, 2.5)), float(np.percentile(vd, 97.5))])
    return r


def boot_runs(y, pid, runs, b, seed=0):
    """Mean over runs of AUC(run) - AUC(b), with a 95% bootstrap interval over pairs. Unlike boot() on
    averaged scores, this measures a single run's gap (averaging runs that saw different pairs is stronger)."""
    rng = np.random.default_rng(seed); pid = np.asarray(pid).astype(str)
    u = np.unique(pid); idx = {p: np.where(pid == p)[0] for p in u}
    R = np.asarray(runs)
    d0 = float(np.mean([auc(y, r) for r in R]) - auc(y, b))
    vd = []
    for _ in range(NB):
        ii = np.concatenate([idx[p] for p in rng.choice(u, len(u))])
        if len(np.unique(y[ii])) < 2:
            continue
        vd.append(np.mean([auc(y[ii], r[ii]) for r in R]) - auc(y[ii], b[ii]))
    return {"diff": d0, "diff_ci": [float(np.percentile(vd, 2.5)), float(np.percentile(vd, 97.5))]}


def afrihate(langs):
    ex = []
    for lg in langs:
        d = json.load(open(os.path.join(AFRI, f"{CFG[lg]}_train.json")))
        ex += [{"id": f"afri_{CFG[lg]}_{i}", "sentence": t, "language": lg, "label": int(v in (1, 2)),
                "pair_id": f"afri_{CFG[lg]}_{i}"} for i, (t, v) in enumerate(zip(d["text"], d["label"]))]
    return ex


def feats(slug, tag, examples, path, with_head):
    mp = path or downstream_path(slug)
    key = (mp, with_head)
    if key not in X._CACHE:
        X._CACHE[key] = X.Extractor(mp, maxlen=128, device=DEV, with_head=with_head)
    t = time.time()
    d = F.compute_embeddings(f"{slug}__{tag}", examples, strategy="mean_pool", model_path=mp, with_head=with_head)
    print(f"  {slug} {tag}: {d['X'].shape} ({time.time() - t:.0f}s)", flush=True)
    return d


def auc(y, p):
    return float(roc_auc_score(y, p))


def part_a(cm_all):
    res = {}
    for key, slug, path, wh, langs in MODELS:
        print(f"== {key} ({slug}) langs={langs}", flush=True)
        cm = [e for e in cm_all if e["language"] in langs]
        dc = feats(slug, "cmcs", cm, path, wh)
        da = feats(slug, "afri", afrihate(langs), path, wh)
        Xc, yc, Xa, ya = dc["X"], dc["labels"].astype(int), da["X"], da["labels"].astype(int)
        # AfriHate probe: layer chosen on held-out AfriHate
        itr, idv = train_test_split(np.arange(len(ya)), test_size=0.2, stratify=ya, random_state=0)
        dev = [auc(ya[idv], PC.lr().fit(Xa[itr, L], ya[itr]).predict_proba(Xa[idv, L])[:, 1])
               for L in range(Xa.shape[1])]
        Lb, Ll = int(np.argmax(dev)), Xa.shape[1] - 1
        pa = PC.lr().fit(Xa[:, Lb], ya).predict_proba(Xc[:, Lb])[:, 1]
        a_best = auc(yc, pa)
        a_last = auc(yc, PC.lr().fit(Xa[:, Ll], ya).predict_proba(Xc[:, Ll])[:, 1])
        G = word_groups(list(dc["pair_ids"]))
        P, ch = zip(*[PC.nested(Xc, yc, G, s) for s in PC.SEEDS])
        ph = head_scores(key, dc["ids"]); pc = np.mean(P, 0); pid = dc["pair_ids"]
        res_ci = {"afrihate_probe_vs_head": boot(yc, pid, pa, ph), "head": boot(yc, pid, ph),
                  "cmcs_probe_vs_afrihate_probe": boot(yc, pid, pc, pa)}
        res[key] = {"ci": res_ci, "slug": slug, "langs": langs, "n_cmcs": int(len(yc)), "n_afrihate": int(len(ya)),
                    "afrihate_probe_auc": a_best, "afrihate_probe_layer": Lb,
                    "afrihate_probe_dev_auc": float(dev[Lb]), "afrihate_probe_last_layer_auc": a_last,
                    "cmcs_probe_meanpool_auc": auc(yc, np.mean(P, 0)),
                    "cmcs_probe_meanpool_layers": [int(c) for c in sum(ch, [])],
                    "head_auc_paper": float(MAC[f"whCmcsHead{key}"]),
                    "cmcs_probe_paper": float(MAC[f"whCmcsProbe{key}"])}
        print("  ", {k: round(v, 3) for k, v in res[key].items() if isinstance(v, float)}, flush=True)
        json.dump(res, open(os.path.join(OUT, "check_probe_training_data_partA.json"), "w"), indent=1)
    return res


SIZES = [10, 25, 50, 100, 200]


def part_b():
    res = {}
    for key, slug, _, _, langs in MODELS:
        d = np.load(os.path.join(RES, "out", f"emb_{slug}_target_mean.npz"), allow_pickle=True)
        keep = np.isin(d["langs"], langs)
        Xf, y, pid = d["X"][keep], d["labels"][keep].astype(int), np.asarray(d["pair_ids"])[keep]
        G = word_groups(list(pid))
        _, ch = zip(*[PC.nested(Xf, y, G, s) for s in PC.SEEDS])
        L = Counter(sum(ch, [])).most_common(1)[0][0]
        Xl = Xf[:, L]
        curve = {}; ph = head_scores(key, np.asarray(d["ids"])[keep])
        for n in SIZES + ["all"]:
            aucs, Pn = [], []
            for s in PC.SEEDS:
                draws = 1 if n == "all" else 5
                for dr in range(draws):
                    rng = np.random.default_rng(1000 * s + dr)
                    p = np.zeros(len(y))
                    for tr, te in PC.folds(y, G, s):
                        if n != "all":
                            pairs = np.unique(pid[tr])
                            pick = set(rng.choice(pairs, size=min(n, len(pairs)), replace=False))
                            tr = np.array([i for i in tr if pid[i] in pick])
                        p[te] = PC.lr().fit(Xl[tr], y[tr]).predict_proba(Xl[te])[:, 1]
                    aucs.append(auc(y, p)); Pn.append(p)
            curve[str(n)] = {"mean": float(np.mean(aucs)), "min": float(np.min(aucs)), "max": float(np.max(aucs)),
                             "runs": len(aucs), "vs_head": boot_runs(y, pid, Pn, ph),
                             "vs_head_ensemble": boot(y, pid, np.mean(Pn, 0), ph),
                             "runs_above_head": int(sum(a > auc(y, ph) for a in aucs))}
        res[key] = {"layer": int(L), "n_pairs_total": int(len(np.unique(pid))), "curve": curve,
                    "head_auc_paper": float(MAC[f"whCmcsHead{key}"])}
        print(key, "L", L, {n: round(v["mean"], 3) for n, v in curve.items()}, "head", res[key]["head_auc_paper"],
              flush=True)
        json.dump(res, open(os.path.join(OUT, "check_probe_training_data_partB.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ab"
    out = {"release": RELJ["release"]}
    if "b" in which:
        out["learning_curve"] = part_b()
    if "a" in which:
        cm = D.build(); cm = cm[0] if isinstance(cm, tuple) else cm; assert len(cm) == 792, len(cm)
        out["afrihate_vs_cmcs_probe"] = part_a(cm)
    name = "check_probe_training_data" + ("" if which == "ab" else f"_{which}")
    json.dump(out, open(os.path.join(OUT, name + ".json"), "w"), indent=1)
