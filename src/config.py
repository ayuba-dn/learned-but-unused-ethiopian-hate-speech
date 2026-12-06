# -*- coding: utf-8 -*-
"""Central configuration for the ECAF pipeline.

Single source of truth for filesystem paths and secrets, so the crawl/clean/
sample scripts never hardcode locations. Importing this module also loads a
local .env file (via python-dotenv) if present.

Paths are exposed as plain strings (the scripts use os.path / os.walk).

Environment overrides:
    ECAF_DATA_DIR    - data root (default: <project>/data)
    ECAF_OUTPUT_DIR  - where cleaning writes its outputs (default: ECAF_DATA_DIR);
                       point this at a scratch dir for a side-effect-free run
                       that reads the real raw data but writes nowhere important.
    GOOGLE_API_KEY, TELETHON_API_ID, TELETHON_API_HASH - secrets (from .env)
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Project root is the parent of this src/ directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# --- Data roots ---
DATA_DIR = Path(os.environ.get("ECAF_DATA_DIR", PROJECT_ROOT / "data"))
# Cleaning outputs go here; defaults to DATA_DIR but can be redirected.
OUTPUT_DATA_DIR = Path(os.environ.get("ECAF_OUTPUT_DIR", DATA_DIR))

# --- Inputs ---
# Raw crawl output: data/raw/<language>/<channel>.csv
RAW_DIR = str(DATA_DIR / "raw")

# --- Cleaning stage directories ---
INTERIM_DIR = OUTPUT_DATA_DIR / "interim"      # intermediate levels 1-3
PROCESSED_DIR = OUTPUT_DATA_DIR / "processed"  # final level 4

LEVEL_1_DIR = str(INTERIM_DIR / "level_1_cleaned_dataset")
LEVEL_2_DIR = str(INTERIM_DIR / "level_2_cleaned_dataset")
LEVEL_3_DIR = str(INTERIM_DIR / "level_3_cleaned_dataset")
LEVEL_4_DIR = str(PROCESSED_DIR / "level_4_cleaned_dataset")

# Anonymization registries (channel/user -> opaque id)
MAPPINGS_DIR = str(OUTPUT_DATA_DIR / "mappings")

# --- Curation (model selection phase) ---
CURATION_DIR = str(DATA_DIR / "curation")
POOLS_DIR = str(DATA_DIR / "curation" / "pools")          # frozen 500-entry pools
SELECTIONS_DIR = str(DATA_DIR / "curation" / "selections")  # per-model selections
EVAL_DIR = str(DATA_DIR / "curation" / "eval")            # model-selection annotation + scoring

# --- Secrets ---
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
TELETHON_API_ID = os.environ.get("TELETHON_API_ID")
TELETHON_API_HASH = os.environ.get("TELETHON_API_HASH")
