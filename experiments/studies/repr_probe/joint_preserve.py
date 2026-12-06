"""Joint fix with the higher-capacity head (MLP-256 on mean-pooled frozen features,
matching the exp2 recovery ceiling). Trains jointly on AfriHate + CMCS-coded with
coded oversampled x k, and reports:
  AfriHate macro-F1 (preservation, on clean afri test)
  coded accuracy (grouped-by-word 5-fold CV, no leakage)
before (afri-only head) vs after (joint head).
Paths (env, optional): RP_EXP_DIR (features from <root>/exp2/feat; default repr_probe/), RP_OUT_DIR
(results merged per slug into <out>/joint_preserve.json; default repr_probe/out). Prints RESULT: as before.
"""
import json, os, sys, numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score
from sklearn.model_selection import GroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import EXP_DIR, OUT_DIR
FEAT=os.path.join(EXP_DIR, "exp2", "feat")
RES=os.path.join(OUT_DIR, "joint_preserve.json")


def save(r):
    """merge one result dict into RES, keyed by slug (a rerun of the same slug replaces it)."""
    os.makedirs(OUT_DIR, exist_ok=True)
    res=json.load(open(RES)) if os.path.exists(RES) else {}
    res[r["slug"]]=r
    json.dump(res, open(RES,"w"), indent=1)

def pool(slug,name):
    d=f"{FEAT}/{slug}"; tok=np.load(f"{d}/{name}_tokens.npy",mmap_mode="r"); msk=np.load(f"{d}/{name}_mask.npy")
    N,L,H=tok.shape; out=np.zeros((N,H),np.float32)
    for i in range(0,N,1000):
        t=np.asarray(tok[i:i+1000],np.float32); m=msk[i:i+1000].astype(np.float32)[:,:,None]
        out[i:i+1000]=(t*m).sum(1)/np.clip(m.sum(1),1,None)
    return out
def mlp(): return MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, random_state=42, early_stopping=True)

def run(slug, k):
    Xtr=pool(slug,"afri_train"); ytr=np.load(f"{FEAT}/{slug}/afri_train_labels.npy")
    Xte=pool(slug,"afri_test");  yte=np.load(f"{FEAT}/{slug}/afri_test_labels.npy")
    Xc=pool(slug,"coded"); yc=np.load(f"{FEAT}/{slug}/coded_labels.npy")
    words=np.array(json.load(open(f"{FEAT}/{slug}/coded_meta.json"))["target_words"])
    sc=StandardScaler().fit(Xtr); Xtr,Xte,Xc=sc.transform(Xtr),sc.transform(Xte),sc.transform(Xc)
    print(f"[{slug}] k={k}  afri {len(ytr)}/{len(yte)}  coded {len(yc)}", flush=True)

    # baseline: afri-only head
    base=mlp().fit(Xtr,ytr)
    f1b=f1_score(yte,base.predict(Xte),average="macro")
    codedb=accuracy_score(yc,base.predict(Xc))
    print(f"  baseline: AfriHate-F1={f1b:.3f}  coded-acc={codedb:.3f}", flush=True)

    # joint AfriHate F1: afri + all coded (xk), eval clean afri test
    Xj=np.vstack([Xtr]+[Xc]*k); yj=np.concatenate([ytr]+[yc]*k)
    f1a=f1_score(yte, mlp().fit(Xj,yj).predict(Xte), average="macro")

    # joint coded acc: grouped-by-word CV, coded-train-fold xk
    accs=[]
    for tri,tei in GroupKFold(5).split(Xc,yc,groups=words):
        Xj2=np.vstack([Xtr]+[Xc[tri]]*k); yj2=np.concatenate([ytr]+[yc[tri]]*k)
        accs.append(accuracy_score(yc[tei], mlp().fit(Xj2,yj2).predict(Xc[tei])))
        print(f"    fold coded-acc={accs[-1]:.3f}", flush=True)
    codeda=float(np.mean(accs))
    print(f"  JOINT:    AfriHate-F1={f1a:.3f} (delta {f1a-f1b:+.3f})  coded-acc={codeda:.3f} (delta {codeda-codedb:+.3f})", flush=True)
    return dict(slug=slug,k=k,f1_before=round(f1b,3),f1_after=round(f1a,3),
                coded_before=round(codedb,3),coded_after=round(codeda,3))

if __name__=="__main__":
    slug=sys.argv[1] if len(sys.argv)>1 else "AfroXLMR-Social"
    k=int(sys.argv[2]) if len(sys.argv)>2 else 30
    r=run(slug,k)
    print("RESULT:", json.dumps(r))
    save(r)
