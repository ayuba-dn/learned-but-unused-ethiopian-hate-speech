"""Central configuration for the representation-probing framework.

Experiment 1: Diagnosing contextual semantic representations in frozen
hate-speech encoders. This config is deliberately small and declarative so the
same extraction/probing machinery can be reused for later probing experiments
(toxicity, entity disambiguation, historical references, implicit hate).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("RP_DATA_DIR") or os.path.join(HERE, "data")  # override: CMCS v2 preview
OUT_DIR = os.environ.get("RP_OUT_DIR") or os.path.join(HERE, "out")
# Root holding the exp2/ exp3/ exp4/ exp5/ result folders (default: repr_probe/).
EXP_DIR = os.environ.get("RP_EXP_DIR") or HERE
# ICB probe dataset + embeddings (fp_icb/fp2/out) read by the probe controls.
ICB_FP2_DIR = os.environ.get("ICB_FP2_DIR") or os.path.join(HERE, "..", "fp_icb", "fp2", "out")
# Env vars (all optional; unset = historical defaults above):
#   RP_DATA_DIR  CMCS inputs (coded_terms_raw.json, probe_dataset.json)
#   RP_OUT_DIR   repr_probe outputs (results.json, emb_*.npz, probe_controls.json, ...)
#   RP_EXP_DIR   root for exp2/exp3/exp4/exp5 -> <root>/exp2 ...
#   ICB_FP2_DIR  ICB probe dataset + embeddings

# Fine-tuned AfriHate binary HSD checkpoints (the DOWNSTREAM classifiers, Probe 2).
# These are the models whose *encoder body* we also probe for Probe 1, so the
# Probe-1-vs-Probe-2 comparison is coherent (same representation the head sees).
CKPT_DIR = os.path.join(HERE, "..", "encoder_pilot", "afrihate_ft_binary")

# slug -> hub id of the *base* pretrained encoder (used when probing pretraining
# alone rather than the fine-tuned body). Kept for the cross-model study.
BASE_ENCODERS = {
    "afro-xlmr-base": "Davlan/afro-xlmr-base",
    "xlm-roberta-base": "xlm-roberta-base",
    "glot500-base": "cis-lmu/glot500-base",
    "afriberta_large": "castorini/afriberta_large",
    "bert-base-multilingual-cased": "bert-base-multilingual-cased",
}

# Default model set for the coherent Probe1<->Probe2 run: the locally-present
# fine-tuned checkpoints (no network needed).
DOWNSTREAM_SLUGS = [
    "afro-xlmr-base",
    "xlm-roberta-base",
    "glot500-base",
    "afriberta_large",
    "bert-base-multilingual-cased",
    "afro-xlmr-large",     # African, L24 (scale-matched control for the social head)
    "AfroXLMR-Social",     # African social-media adapted, L24
]

# backbone pretraining family for each downstream HSD head (for reporting)
DOWNSTREAM_FAMILY = {
    "bert-base-multilingual-cased": "generic",
    "xlm-roberta-base": "generic",
    "glot500-base": "african",
    "afriberta_large": "african",
    "afro-xlmr-base": "african",
    "afro-xlmr-large": "african (L24)",
    "AfroXLMR-Social": "social (L24)",
}

MAXLEN = 128
BATCH = 32
SEED = 42

# Target-word representation extraction strategies.
STRATEGIES = ["target_mean", "cls", "mean_pool"]
DEFAULT_STRATEGY = "target_mean"

# Contextual-meaning label convention for THIS experiment.
#   0 = literal   (harmless_example: the word used in its plain, concrete sense)
#   1 = figurative (harmful_example: the word used metaphorically / as coded insult)
LABELS = {"literal": 0, "figurative": 1}
LABEL_NAMES = ["literal", "figurative"]


def downstream_path(slug):
    return os.path.abspath(os.path.join(CKPT_DIR, slug))


# ---- CPT ladder: generic pretraining vs continued pretraining on Ethiopian
# social media. All CPT arms are MLM continued-pretraining from afro-xlmr-base
# (XLM-R L12/H768); we probe the representation directly (no HSD head). Each entry
# is (slug -> {path, group, display}). `group` drives colour/ordering in plots.
_PILOT = os.path.abspath(os.path.join(HERE, ".."))

CPT_LADDER = [
    # --- generic pretraining (little/no Ethiopian social-media exposure) ---
    ("xlmr-generic", {"path": "xlm-roberta-base", "group": "generic",
                      "display": "XLM-R base (generic multilingual)"}),
    ("afroxlmr-raw", {"path": "Davlan/afro-xlmr-base", "group": "afro_base",
                      "display": "AfroXLMR base (African MLM-adapted; CPT start)"}),
    # --- + CPT on Ethiopian social media (Telegram), increasing dose ---
    ("cpt-social-matched", {"path": os.path.join(_PILOT, "cpt_social_matched"), "group": "social",
                            "display": "CPT social 132k (matched)"}),
    ("cpt-social-631k", {"path": os.path.join(_PILOT, "cpt_social_631k"), "group": "social",
                         "display": "CPT social 631k"}),
    ("cpt-social-max", {"path": os.path.join(_PILOT, "cpt_social_max"), "group": "social",
                        "display": "CPT social 1.2M (max dose)"}),
    # --- matched controls: isolate what the *content* contributes ---
    ("cpt-neutral-matched", {"path": os.path.join(_PILOT, "cpt_neutral_matched"), "group": "control",
                             "display": "CPT neutral 132k (register control)"}),
    ("cpt-cultural", {"path": os.path.join(_PILOT, "cpt_cultural"), "group": "cultural",
                      "display": "CPT cultural-wiki"}),
    ("cpt-control", {"path": os.path.join(_PILOT, "cpt_control"), "group": "control",
                     "display": "CPT control-wiki (matched)"}),
]
CPT_PATHS = {slug: meta["path"] for slug, meta in CPT_LADDER}
CPT_META = dict(CPT_LADDER)


# ---- Off-the-shelf roster: only published/trusted pretrained encoders (no
# in-house CPT). Groups by pretraining type. Two headline contrasts:
#   (1) afroxlmr-large vs afroxlmr-social  -> SOCIAL adaptation at constant L24 scale
#   (2) xlmr-large -> afroxlmr-large -> afroxlmr-social -> African adaptation ladder @ L24
# All representation-only (with_head=False). All cached locally.
ROSTER = [
    # generic multilingual (no African/Ethiopian focus)
    ("mbert", {"path": "bert-base-multilingual-cased", "group": "generic",
               "display": "mBERT (generic, L12)"}),
    ("xlmr-base", {"path": "xlm-roberta-base", "group": "generic",
                   "display": "XLM-R base (generic, L12)"}),
    ("xlmr-large", {"path": "xlm-roberta-large", "group": "generic",
                    "display": "XLM-R large (generic, L24)"}),
    # African-language MLM-adapted
    ("afriberta", {"path": "castorini/afriberta_large", "group": "african",
                   "display": "AfriBERTa (African, L10)"}),
    ("glot500", {"path": "cis-lmu/glot500-base", "group": "african",
                 "display": "Glot500 (500 langs, L12)"}),
    ("afroxlmr-base", {"path": "Davlan/afro-xlmr-base", "group": "african",
                       "display": "AfroXLMR base (African, L12)"}),
    ("afroxlmr-large", {"path": "Davlan/afro-xlmr-large", "group": "african",
                        "display": "AfroXLMR large (African, L24)"}),
    # African SOCIAL-MEDIA adapted (published; the trusted social-CPT test)
    ("afroxlmr-social", {"path": "Tadesse/AfroXLMR-Social", "group": "social",
                         "display": "AfroXLMR-Social (African social, L24)"}),
    # Amharic-monolingual reference
    ("am-roberta", {"path": "uhhlt/am-roberta", "group": "amharic",
                    "display": "am-RoBERTa (Amharic-only, L6)"}),
]
ROSTER_META = dict(ROSTER)
