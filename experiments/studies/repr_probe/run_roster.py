"""Experiment 1c -- off-the-shelf pretrained encoders only (no in-house CPT).

Compares what GENERIC vs AFRICAN-adapted vs AFRICAN-SOCIAL-adapted pretraining
encodes about the literal/figurative contextual distinction, using only published
checkpoints. Two headline contrasts (both at constant L24 scale):
  - afroxlmr-large  vs  afroxlmr-social   -> does published social-media adaptation help?
  - xlmr-large -> afroxlmr-large -> afroxlmr-social  -> the adaptation ladder.
Probe 1 only (representation, no HSD head).
"""
from config import ROSTER
from run_cpt import run_ladder

if __name__ == "__main__":
    run_ladder(ROSTER, out_name="roster_results.json",
               base_slug="afroxlmr-large", gen_slug="xlmr-large")
