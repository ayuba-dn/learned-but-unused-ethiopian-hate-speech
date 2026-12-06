"""Shared figure style (REWRITE_CHECKLIST B2): one colour per concept in every figure.
benign vs hostile; probe vs head; frozen (hatched) vs trained (solid)."""
import os
MPLSTYLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper.mplstyle")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.style.use(MPLSTYLE)
BENIGN, HOSTILE = "#0072B2", "#D55E00"      # Okabe-Ito blue / vermillion
PROBE, HEAD = "#009E73", "#000000"          # bluish green (filled circle) / black (open square)
TRAINED_FILL, FROZEN_HATCH = "#E8E8E8", "////"
COL_W, FULL_W = 3.3, 6.9                    # inches, ACL column / full width
PAPER = os.environ.get("PAPER_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper"))
RES = os.environ.get("PAPER_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "release-4c8ad985"))
# display names, as in Section 4 (dagger = external classifier with its own released head)
NAMES = {"AfroXLMR-Social": "AfroXLMR-Social", "glot500-base": "Glot500", "afro-xlmr-base": "AfroXLMR-base",
         "afriberta_large": "AfriBERTa", "xlm-roberta-base": "XLM-R base", "afro-xlmr-large": "AfroXLMR-large",
         "bert-base-multilingual-cased": "mBERT", "textdetox-xlmr-large": "textdetox XLM-R large†",
         "mmBERT-multiling": "mmBERT multilingual†", "textdetox-glot500": "textdetox Glot500†",
         "uhhlt-Amharic-HSD": "uhhlt Amharic†", "TiRoBERTa-abuse": "TiRoBERTa abuse†"}
ICB_KEYS = {"AfroXLMR-Social": "AfroXLMR-Social", "glot500-base": "Glot500", "afro-xlmr-base": "AfroXLMR-base",
            "afriberta_large": "AfriBERTa", "xlm-roberta-base": "XLM-R-base", "afro-xlmr-large": "AfroXLMR-large",
            "bert-base-multilingual-cased": "mBERT", "textdetox-xlmr-large": "textdetox-xlmr-large",
            "mmBERT-multiling": "mmBERT-multiling", "textdetox-glot500": "textdetox-glot500",
            "uhhlt-Amharic-HSD": "uhhlt-Amharic-HSD", "TiRoBERTa-abuse": "TiRoBERTa-abuse"}


def save(fig, name):
    for d in (os.path.join(PAPER, "figs"), os.path.join(RES, "figs")):
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, name + ".pdf"))
    fig.savefig(os.path.join(RES, "figs", name + ".png"), dpi=200)
