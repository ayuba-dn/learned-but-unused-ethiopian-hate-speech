"""Extend the joint head-only fix to more encoders (reviewer robustness).
For each encoder: freeze it, extract mean-pooled features for AfriHate train/test +
CMCS-coded, then compare an AfriHate-only head vs a joint (AfriHate + coded x30) head.
Report AfriHate macro-F1 (preservation) and coded acc (grouped-by-word 5-fold CV).
Paths (env, optional): RP_DATA_DIR (probe_dataset.json; default repr_probe/data), RP_OUT_DIR
(extend_joint_fix.json; default repr_probe/out). The JSON stays a list of per-slug dicts; a run now
MERGES into it (same slug replaced in place, new slugs appended) instead of overwriting the file.
"""
import json, os, sys, numpy as np, torch
from transformers import AutoModel, AutoTokenizer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_DIR, OUT_DIR
AFRI = os.path.abspath(os.path.join(HERE, "..", "encoder_pilot", "afrihate_cache"))
RES = os.path.join(OUT_DIR, "extend_joint_fix.json")
LANGS = {"amharic": "amh", "tigrinya": "tir", "oromo": "orm"}
MAXLEN = 96
REG = {
    "glot500-base": "cis-lmu/glot500-base",
    "afriberta_large": "castorini/afriberta_large",
    "xlm-roberta-base": "xlm-roberta-base",
    "bert-base-multilingual-cased": "bert-base-multilingual-cased",   # dagger (repr limit)
    "afro-xlmr-large": "Davlan/afro-xlmr-large",                      # dagger (degenerate)
}

def binz(l): return [1 if v in (1, 2) else 0 for v in l]

def load_afri(split):
    T, Y = [], []
    for lang, cfg in LANGS.items():
        d = json.load(open(f"{AFRI}/{cfg}_{split}.json"))
        T += d["text"]; Y += binz(d["label"])
    return T, np.array(Y)

def load_coded():
    ex = json.load(open(os.path.join(DATA_DIR, "probe_dataset.json"), encoding="utf-8"))
    return ([e["sentence"] for e in ex], np.array([e["label"] for e in ex]),
            np.array([e["target_word"] for e in ex]))

@torch.no_grad()
def pool_extract(tok, model, texts, device):
    H = model.config.hidden_size; out = np.zeros((len(texts), H), np.float32); B = 32
    for i in range(0, len(texts), B):
        enc = tok(texts[i:i+B], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        hs = model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        out[i:i+B] = ((hs*m).sum(1)/m.sum(1).clamp(min=1)).cpu().numpy()
    return out

SEEDS = [int(x) for x in os.environ.get("JOINT_SEEDS", "42").split(",")]   # "42,1,7" for mean +- sd
_SEED = [42]
def mlp(): return MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, random_state=_SEED[0], early_stopping=True)

def run(slug):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    path = REG[slug]
    print(f"[{slug}] loading {path} on {device} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(path); model = AutoModel.from_pretrained(path).to(device).eval()
    for p in model.parameters(): p.requires_grad_(False)
    Ttr, ytr = load_afri("train"); Tte, yte = load_afri("test"); Tc, yc, words = load_coded()
    print(f"[{slug}] extracting features (afri {len(Ttr)}/{len(Tte)}, coded {len(Tc)}) ...", flush=True)
    Xtr = pool_extract(tok, model, Ttr, device); Xte = pool_extract(tok, model, Tte, device); Xc = pool_extract(tok, model, Tc, device)
    del model; torch.mps.empty_cache() if device == "mps" else None
    sc = StandardScaler().fit(Xtr); Xtr, Xte, Xc = sc.transform(Xtr), sc.transform(Xte), sc.transform(Xc)
    k = 30
    per = []
    for seed in SEEDS:
        _SEED[0] = seed
        base = mlp().fit(Xtr, ytr)
        f1b = f1_score(yte, base.predict(Xte), average="macro"); cb = accuracy_score(yc, base.predict(Xc))
        f1a = f1_score(yte, mlp().fit(np.vstack([Xtr]+[Xc]*k), np.concatenate([ytr]+[yc]*k)).predict(Xte), average="macro")
        accs = []
        for tri, tei in GroupKFold(5).split(Xc, yc, groups=words):
            m = mlp().fit(np.vstack([Xtr]+[Xc[tri]]*k), np.concatenate([ytr]+[yc[tri]]*k))
            accs.append(accuracy_score(yc[tei], m.predict(Xc[tei])))
        per.append(dict(seed=seed, f1_before=f1b, f1_after=f1a, coded_before=cb, coded_after=float(np.mean(accs))))
    mean = {k_: float(np.mean([p[k_] for p in per])) for k_ in ("f1_before", "f1_after", "coded_before", "coded_after")}
    sd = {k_ + "_sd": round(float(np.std([p[k_] for p in per], ddof=1)), 3) if len(per) > 1 else None
          for k_ in ("f1_before", "f1_after", "coded_before", "coded_after")}
    f1b, f1a, cb, ca = mean["f1_before"], mean["f1_after"], mean["coded_before"], mean["coded_after"]
    r = dict(slug=slug, f1_before=round(f1b, 3), f1_after=round(f1a, 3),
             coded_before=round(cb, 3), coded_after=round(ca, 3),
             f1_delta=round(f1a-f1b, 3), coded_delta=round(ca-cb, 3), seeds=SEEDS, **sd,
             per_seed=[{k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in p.items()} for p in per])
    print(f"[{slug}] DONE  F1 {f1b:.3f}->{f1a:.3f} (d{f1a-f1b:+.3f})  coded {cb:.3f}->{ca:.3f} (d{ca-cb:+.3f})", flush=True)
    return r

if __name__ == "__main__":
    slugs = sys.argv[1:] or list(REG)
    out = []
    os.makedirs(OUT_DIR, exist_ok=True)
    prev = json.load(open(RES)) if os.path.exists(RES) else []
    for s in slugs:
        try:
            out.append(run(s))
        except Exception as e:
            print(f"[{s}] FAILED: {e}", flush=True)
        new = {r["slug"]: r for r in out}
        merged = [new.pop(r["slug"], r) for r in prev] + list(new.values())
        json.dump(merged, open(RES, "w"), indent=1)
    print("ALL DONE:", json.dumps(out))
