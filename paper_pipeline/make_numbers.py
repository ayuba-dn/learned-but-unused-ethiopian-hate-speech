r"""Write ecaf_paper_v2/numbers.tex: one LaTeX macro per number the paper uses.

Every number comes from a frozen dataset manifest or a results file under
paper_pipeline/results/<release>/, never from typing. The paper writes \cmcsPairs{} etc.

Sources are declared in SPEC below. Each entry: macro name -> (source, path, formatter).
  source "<dataset>" -> data/<dataset>/<CURRENT>/<file> (file None = manifest.json)
  source "results"  -> results/<release>/<file>.json  (release from data/RELEASE.json; run_paper.py)
A missing source writes \missing{<macro>} (renders red, and check_paper_inputs.py fails), so a gap is
visible instead of silently stale.

Usage: .venv/bin/python paper_pipeline/make_numbers.py
"""
import datetime as dt, hashlib, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HERE, PAPER, current, release  # noqa: E402
import derived  # noqa: E402

OUT = os.path.join(PAPER, "numbers.tex")


def comma(n):
    return f"{n:,}".replace(",", "{,}")


def dig(obj, path):
    for k in path.split("."):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj


# macro -> (source, file within source or None, json path, formatter)
SPEC = {
    # ---- CMCS dataset (manifest) ----
    "cmcsPairs":      ("cmcs", None, "pairs", comma),
    "cmcsSentences":  ("cmcs", None, "sentences", comma),
    "cmcsPairsAm":    ("cmcs", None, "pairs_by_language.amharic", comma),
    "cmcsPairsOr":    ("cmcs", None, "pairs_by_language.oromo", comma),
    "cmcsPairsTi":    ("cmcs", None, "pairs_by_language.tigrinya", comma),
    "cmcsVersion":    ("cmcs", None, "version", str),
    # ---- ICB and Telegram (manifests) ----
    "icbItems":       ("icb", None, "items", comma),
    "tgLabelled":     ("telegram_human", None, "labelled", comma),
    "tgFinal":        ("telegram_human", None, "final", comma),
    "tgDouble":       ("telegram_human", None, "double_labelled", comma),
    "tgSingle":       ("telegram_human", None, "single_labelled", comma),
    "cmcsAuthors":     ("cmcs", None, "authors", str),
    "cmcsReviewed":    ("cmcs", None, "pairs_reviewed", comma),
    "cmcsReviewMatch": ("cmcs", None, "review_label_match", lambda x: f"{round(100 * x)}\\%"),
    # ---- ICB composition (data/icb) ----
    "icbBenign":       ("icb", None, "benign", comma),
    "icbHate":         ("icb", None, "hate", comma),
    "icbHateExplicit": ("icb", None, "hate_explicit", comma),
    "icbHateImplicit": ("icb", None, "hate_implicit", comma),
    "icbGroups":       ("icb", None, "groups", str),
    "icbBenignContexts": ("icb", None, "benign_contexts", str),
    # ---- election window, native-speaker labels only (data/election_human) ----
    "elecHuman":      ("election_human", None, "labelled", comma),
    "elecHumanAm":    ("election_human", None, "labelled_amharic", comma),
    "elecHumanOr":    ("election_human", None, "labelled_oromo", comma),
    "elecHumanTi":    ("election_human", None, "labelled_tigrinya", comma),
    "elecHumanHate":  ("election_human", None, "labelled_by_class.hate", comma),
    "tgAm":           ("telegram_human", None, "labelled_by_language.amharic", comma),
    "tgOr":           ("telegram_human", None, "labelled_by_language.oromo", comma),
    "tgTi":           ("telegram_human", None, "labelled_by_language.tigrinya", comma),
    # ---- public datasets (data/public/<CURRENT>/counts.json) ----
    "pubItemsTotal":  ("public", "manifest.json", "public_items_total", comma),   # unique posts
    "pubItemsDistributed": ("public", "manifest.json", "public_items_as_distributed", comma),
    "pubEthioHateDup": ("public", "counts.json", "ethiohate.duplicates", comma),
    "pubTextdetoxAm": ("public", "counts.json", "textdetox_am.items", comma),
    "pubTextdetoxInUhhlt": ("public", "counts.json", "uhhlt.seen_by.textdetox", comma),
    "pubEthioHate":   ("public", "counts.json", "ethiohate.items", comma),
    "pubEthioHateAm": ("public", "counts.json", "ethiohate.by_language.amharic", comma),
    "pubEthioHateOr": ("public", "counts.json", "ethiohate.by_language.oromo", comma),
    "pubUhhlt":       ("public", "counts.json", "uhhlt.items", comma),
    "pubTiald":       ("public", "counts.json", "tiald.items", comma),
    "pubOromoHS":     ("public", "counts.json", "oromo.items", comma),
    "pubAfriTrain":   ("public", "counts.json", "afrihate.train", comma),
    "pubAfriTest":    ("public", "counts.json", "afrihate.test", comma),
    # ---- results (results/<version>/summary.json, written by run_paper.py -> summarize.py) ----
    "resModels":         ("results", "summary.json", "probe_head.n_models", str),
    "resProbeAboveHead": ("results", "summary.json", "probe_head.n_probe_above_head", str),
    "resGapMax":         ("results", "summary.json", "probe_head.gap_max", lambda x: f"{x:.2f}"),
    "resProbeMin":       ("results", "summary.json", "probe_head.probe_min", lambda x: f"{x:.2f}"),
    "resProbeMax":       ("results", "summary.json", "probe_head.probe_max", lambda x: f"{x:.2f}"),
    "resHeadMin":        ("results", "summary.json", "probe_head.head_min", lambda x: f"{x:.2f}"),
    "resHeadMax":        ("results", "summary.json", "probe_head.head_max", lambda x: f"{x:.2f}"),
    # ICB: implicit vs explicit hate misses at 10% benign flag rate (experiments/studies/fp_icb/icb_implicit.py)
    "resIcbImplicitModels":     ("results", "out/icb_implicit.json", "n_models", str),
    "resIcbImplicitMissedMore": ("results", "out/icb_implicit.json", "n_implicit_missed_more", str),
    "resIcbImplicitLowerAuc":   ("results", "out/icb_implicit.json", "n_auc_lower_implicit", str),
}


def main():
    rid = release()["release"]
    inputs, lines, missing = {}, [], []
    for macro, (src, fname, path, fmt) in SPEC.items():
        try:
            if src == "results":
                f = os.path.join("results", rid, fname)
            else:  # a dataset snapshot: data/<src>/<CURRENT>/<file> (default manifest.json)
                f = os.path.join("data", src, current(src), fname or "manifest.json")
            val = dig(json.load(open(os.path.join(HERE, f))), path)
            inputs[f] = hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
            lines.append(f"\\newcommand{{\\{macro}}}{{{fmt(val)}}}  % {f}:{path}")
        except (OSError, KeyError, IndexError, ValueError) as e:
            missing.append(macro)
            lines.append(f"\\newcommand{{\\{macro}}}{{\\missing{{{macro}}}}}  % MISSING: {type(e).__name__} {e}")
    for fn in derived.ALL:  # numbers computed from several snapshot files (paper_pipeline/derived.py)
        try:
            vals, files = fn()
            for f in files:
                inputs[f] = hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest()
            for macro, v in vals.items():
                lines.append(f"\\newcommand{{\\{macro}}}{{{v}}}  % derived.{fn.__name__}")
        except (OSError, KeyError, IndexError, ValueError, ZeroDivisionError) as e:
            missing.append(fn.__name__)
            lines.append(f"% MISSING derived.{fn.__name__}: {type(e).__name__} {e}")
    head = [
        "% GENERATED by ECAF/paper_pipeline/make_numbers.py -- do not edit by hand.",
        f"% generated: {dt.datetime.now().isoformat(timespec='seconds')}",
        f"% release: {rid}",
        "% inputs: " + json.dumps(inputs, sort_keys=True),
        "\\providecommand{\\missing}[1]{\\textcolor{red}{[#1?]}}",
    ]
    open(OUT, "w").write("\n".join(head + lines) + "\n")
    print(f"wrote {OUT}: {len(lines) - len(missing)} numbers, {len(missing)} missing {missing or ''}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
