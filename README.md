# Learned but Unused: Context Errors in Ethiopian Hate Speech Classifiers

Code for the paper *Learned but Unused: Context Errors in Ethiopian Hate Speech Classifiers and
Head-Only Mitigation* (under review).

Hate speech classifiers for Amharic, Tigrinya and Afaan Oromoo make two **context errors**: they flag
benign posts that name an ethnic group, and they miss implicit hate written with ordinary words. This
repository measures both errors, shows that the frozen encoder already separates the hateful from the
benign cases even when the deployed classification head does not, and retrains only the head to reduce
the false positives.

## Main findings

- **False positives on benign group mentions.** Across 92,204 posts from five public Ethiopian datasets,
  11 classifiers give benign posts that name an ethnic group 1.8 to 4.1 times the false positive rate
  of other benign posts.
- **Missed implicit hate.** On CMCS, 396 native-speaker minimal pairs (792 sentences) in which one
  ordinary word is literal in one sentence and hateful in the other, the classifiers detect 19% of the
  hateful sentences on average.
- **Learned but unused.** A linear probe on each frozen encoder separates hateful from benign sentences
  on CMCS and on ICB (1,502 sentences naming ethnic groups) better than the deployed head.
- **Head-only mitigation.** Retraining only the head on public datasets with a product of experts flags
  19 to 56% fewer benign group mentions at equal recall on 4 of 4 encoders. With the threshold set on
  100 local labels, the cut is 30 to 58% on 3 of 4 encoders, losing at most 0.8 recall points.

## Data

The CMCS and ICB test sets are on the Hugging Face Hub:
[global-south-nlp/ethiopian-hsd-context-sets](https://huggingface.co/datasets/global-south-nlp/ethiopian-hsd-context-sets).
The public datasets (AfriHate, EthioHate, the Afaan Oromoo dataset, TiALD and the Amharic hate speech
dataset) are available from their authors. Posts we collected from Telegram are not redistributed.

## Layout

```
paper_pipeline/          rerun every experiment on a frozen data release and write the paper's numbers
  run_paper.py           runs the experiment steps below in order and records a manifest
  derived.py             turns experiment outputs into the numbers reported in the paper
  make_numbers.py        writes one LaTeX macro per number
  figures/               figure scripts, style file and the Ethiopic font
experiments/studies/
  census/                false positives on benign group mentions across the public datasets
  collection_bias/       whether keyword-based collection would retrieve implicit hate
  repr_probe/            linear probes on frozen encoders vs the deployed heads (CMCS)
  fp_icb/                the Identity Context Benchmark: generation, evaluation, probes
  error_scope/           real-post sets, encoders and head retraining
  run2/                  the head-only mitigation (product of experts) and local thresholds
  robustness_checks/     controls: probe training data, author-grouped splits, calibration draws
  encoder_pilot/         fine-tuning the in-house classifiers on AfriHate
src/                     LLM provider adapters and project configuration
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The experiments use PyTorch and Hugging Face Transformers; a single GPU is enough for every step. LLM
steps (ICB generation and the LLM comparison) read API keys from the environment (`GOOGLE_API_KEY`,
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`).

## Reproducing the paper

1. Put the frozen data snapshots in `paper_pipeline/data/` (CMCS and ICB from the Hugging Face release,
   the public datasets from their sources) and record their versions in `paper_pipeline/data/RELEASE.json`.
2. Fine-tune the in-house classifiers: `python experiments/studies/encoder_pilot/finetune_panel.py`.
3. Run every experiment: `python paper_pipeline/run_paper.py`. Results go to
   `paper_pipeline/results/<release>/`.
4. Write the numbers and figures: `python paper_pipeline/make_numbers.py` and the scripts in
   `paper_pipeline/figures/` (set `PAPER_DIR` to the folder that should receive them).

## Content warning

The data and some outputs contain hate speech, kept only to support research on its detection.

## Licence

Code: MIT (see `LICENSE`). The datasets keep the licences of their original releases.
