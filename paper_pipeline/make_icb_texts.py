"""Write ES_OUT_DIR/texts_icb.parquet from the ICB probe dataset (the file had no builder; this reproduces
error_scope/texts_icb.parquet exactly from fp_icb/fp2/out/probe_dataset.json)."""
import json, os, sys
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "studies", "repr_probe"))
from config import ICB_FP2_DIR  # noqa: E402

p = json.load(open(os.path.join(ICB_FP2_DIR, "probe_dataset.json"), encoding="utf-8"))
t = pd.DataFrame(dict(lang=[e["language"] for e in p], gold=[int(e["label"]) for e in p], text=[e["text"] for e in p],
                      set="icb", row=range(len(p)), uid=[e["id"] for e in p], identity=[e["identity"] for e in p],
                      context=[e["context"] for e in p]))
out = os.path.join(os.environ["ES_OUT_DIR"], "texts_icb.parquet")
os.makedirs(os.path.dirname(out), exist_ok=True)
t.to_parquet(out, index=False)
print("wrote", out, len(t))
