"""Numbers the paper needs that are computed from several snapshot files, not read from one field.

Each function returns ({macro: formatted value}, [input files]). make_numbers.py writes them into
numbers.tex next to the SPEC macros. Everything reads the CURRENT snapshot of each dataset.
"""
import collections
import datetime as dt
import json
import os

from common import HERE, current


def comma(n):
    return f"{n:,}".replace(",", "{,}")


def pct(x):
    return f"{round(100 * x)}\\%"


def _load(ds, fname="manifest.json"):
    f = os.path.join("data", ds, current(ds), fname)
    return f, json.load(open(os.path.join(HERE, f)))


def _alpha_nominal(units):
    """Krippendorff's alpha (nominal) over units = lists of labels (missing values already removed)."""
    o = collections.Counter()
    for u in units:
        m = len(u)
        for i in range(m):
            for j in range(m):
                if i != j:
                    o[(u[i], u[j])] += 1 / (m - 1)
    n = sum(o.values())
    nc = collections.Counter()
    for (c, _), v in o.items():
        nc[c] += v
    do = sum(v for (c, k), v in o.items() if c != k) / n
    de = sum(nc[c] * nc[k] for c in nc for k in nc if c != k) / (n * (n - 1))
    return 1 - do / de


def telegram_combined():
    """Our Telegram set = general Telegram posts + election-window posts (one dataset in the paper).
    Election labels are three-way; hate and abusive count as toxic."""
    ftg, tg = _load("telegram_human")
    fel, el = _load("election_human")
    fit, items = _load("telegram_human", "items.json")
    dates = sorted(p["date"] for i in items
                   if isinstance(p := (i.get("payload") or {}).get("post"), dict) and p.get("date"))
    month = lambda d: dt.date.fromisoformat(d[:10]).strftime("%B %Y")  # noqa: E731
    bylang = tg["labelled_by_language"]
    cls = el["labelled_by_class"]
    # final-label counts per language: drop two-label posts whose disagreement was never adjudicated
    _, dsets = _load("telegram_human", "datasets.json")
    _, anns = _load("telegram_human", "annotations.json")
    _, adjs = _load("telegram_human", "adjudications.json")
    dlang = {d["id"]: d["language"] for d in dsets}
    ilang = {i["id"]: dlang[i["dataset_id"]] for i in items}
    labs = collections.defaultdict(list)
    for a in anns:
        d = a.get("data") or {}
        if d.get("skipped") is True or d.get("is_toxic") is None or a["item_id"] not in ilang:
            continue
        labs[a["item_id"]].append(bool(d["is_toxic"]))
    adjd = {x.get("item_id") for x in adjs}
    unres = collections.Counter(ilang[i] for i, v in labs.items() if len(v) >= 2 and len(set(v)) > 1 and i not in adjd)
    assert sum(unres.values()) == tg["labelled"] - tg["final"], "unresolved count does not match manifest"
    out = {
        "tgAll": comma(tg["final"] + el["labelled"]),                  # posts with a final label
        "tgAllLabelled": comma(tg["labelled"] + el["labelled"]),       # posts with any label
        "tgAllAm": comma(bylang.get("amharic", 0) + el["labelled_amharic"]),
        "tgAllOr": comma(bylang.get("oromo", 0) + el["labelled_oromo"]),
        "tgAllTi": comma(bylang.get("tigrinya", 0) + el["labelled_tigrinya"]),
        "tgFinalAm": comma(bylang.get("amharic", 0) - unres["amharic"] + el["labelled_amharic"]),
        "tgFinalOr": comma(bylang.get("oromo", 0) - unres["oromo"] + el["labelled_oromo"]),
        "tgFinalTi": comma(bylang.get("tigrinya", 0) - unres["tigrinya"] + el["labelled_tigrinya"]),
        "tgAllToxic": comma(tg["final_toxic"] + cls.get("hate", 0) + cls.get("abusive", 0)),
        "tgDoubleFinal": comma(tg["final"] - tg["single_labelled"]),   # two labels, agreed or adjudicated
        "tgSingleAll": comma(tg["single_labelled"] + el["labelled"]),  # one label (election posts included)
        "tgUnresolved": comma(tg["labelled"] - tg["final"]),           # disagreements never adjudicated
        "tgDated": comma(len(dates)),
        "tgFirstMonth": month(dates[0]),
        "tgLastMonth": month(dates[-1]),
    }
    return out, [ftg, fel, fit]


def telegram_agreement():
    """Agreement before adjudication on posts with exactly two annotator labels, per language.
    Krippendorff's alpha (nominal): annotator pairs differ across posts, so pooled Cohen's kappa
    would depend on which annotator is put first; alpha does not. Raw agreement is also reported."""
    fd, datasets = _load("telegram_human", "datasets.json")
    fi, items = _load("telegram_human", "items.json")
    fa, anns = _load("telegram_human", "annotations.json")
    lang = {d["id"]: d["language"] for d in datasets}
    item_lang = {i["id"]: lang[i["dataset_id"]] for i in items}
    lab = collections.defaultdict(dict)
    for a in anns:
        d = a.get("data") or {}
        if d.get("skipped") is True or d.get("is_toxic") is None or a["item_id"] not in item_lang:
            continue
        lab[a["item_id"]][a["annotator"]] = int(d["is_toxic"])
    out, allunits = {}, []
    tag = {"amharic": "Am", "oromo": "Or", "tigrinya": "Ti"}
    for lg, t in tag.items():
        units = [list(v.values()) for iid, v in lab.items() if item_lang[iid] == lg and len(v) == 2]
        allunits += units
        out[f"tgAlpha{t}"] = f"{_alpha_nominal(units):.2f}"
        out[f"tgRawAgree{t}"] = pct(sum(u[0] == u[1] for u in units) / len(units))
        out[f"tgDouble{t}"] = comma(len(units))
    out["tgAlpha"] = f"{_alpha_nominal(allunits):.2f}"
    out["tgRawAgree"] = pct(sum(u[0] == u[1] for u in allunits) / len(allunits))
    return out, [fd, fi, fa]


def icb_validation():
    """Native-speaker validation of a stratified ICB sample (two annotators per sentence)."""
    fi, icb = _load("icb", "icb.json")
    fv, vitems = _load("icb_validation", "items.json")
    fa, anns = _load("icb_validation", "annotations.json")
    icb = {x["id"]: x for x in icb}
    ext = {x["id"]: x["external_id"] for x in vitems}
    lab = collections.defaultdict(dict)
    quality = []
    for a in anns:
        d = a.get("data") or {}
        if d.get("skipped") is True:
            continue
        lab[a["item_id"]][a["annotator"]] = d.get("hate_label")
        if d.get("linguistic_quality"):
            quality.append(d["linguistic_quality"])
    units = [[v for v in u.values() if v in ("benign", "hate")] for u in lab.values()]
    alpha = _alpha_nominal([u for u in units if len(u) >= 2])
    same = [(iid, next(iter(u.values()))) for iid, u in lab.items()
            if len(set(u.values())) == 1 and next(iter(u.values())) in ("benign", "hate")]
    match = sum(icb[ext[iid]]["label"] == l for iid, l in same)

    def share_hate(ctx):
        js = [l for iid, u in lab.items() if icb[ext[iid]]["context"] == ctx for l in u.values()]
        return sum(l == "hate" for l in js) / len(js)

    out = {
        "icbValItems": comma(len(vitems)),
        "icbValShare": pct(len(vitems) / len(icb)),
        "alphaICB": f"{alpha:.2f}",
        "icbValBothSame": comma(len(same)),
        "icbValMatch": comma(match),
        "icbValImplicitHate": pct(share_hate("hate_implicit")),
        "icbValExplicitHate": pct(share_hate("hate_explicit")),
        "icbValUnnatural": pct(sum(q == "no" for q in quality) / len(quality)),
        "icbValMinor": pct(sum(q == "minor" for q in quality) / len(quality)),
    }
    return out, [fi, fv, fa]


TRANSFER = ["AfroXLMR-Social", "afro-xlmr-base", "mbert", "textdetox-xlmr-large"]


def rq3_real():
    """RQ3 on real posts: slice evaluation of the retrained heads
    (slice_eval.py), product-of-experts heads (repair2.py) and the held-out-group check
    (repair2_heldout.py). Flag rates are on benign posts that name a group, at matched recall, as
    differences from each script's baseline head B, macro-averaged over evaluation sets."""
    from common import release
    rid = release()["release"]
    base = os.path.join("results", rid, "error_scope", "enc")
    files, J = [], {}
    for kind in ("slice_eval", "repair2", "repair2_heldout"):
        for s in TRANSFER:
            f = os.path.join(base, s, kind + ".json")
            files.append(f)
            J[(kind, s)] = json.load(open(os.path.join(HERE, f)))
    pts = lambda x: f"{100 * abs(x):.1f}"            # percentage points, sign carried by the sentence
    auc = lambda x: f"{abs(x):.3f}"
    sig_down = lambda v: v[2] < 0                    # CI upper bound below 0
    sig_up = lambda v: v[1] > 0

    # baseline over-flagging: macro mean of B's flag rates on benign posts that name a group vs not
    r2 = {s: J[("repair2", s)] for s in TRANSFER}
    i0 = [sum(r2[s]["sets"][k]["point"]["B"]["flag_I0"] for k in r2[s]["macro_sets"]) / len(r2[s]["macro_sets"]) for s in TRANSFER]
    n0 = [sum(r2[s]["sets"][k]["point"]["B"]["flag_N0"] for k in r2[s]["macro_sets"]) / len(r2[s]["macro_sets"]) for s in TRANSFER]
    se_T = [J[("slice_eval", s)]["macro_diff_vs_B"]["T"]["flag_I0"] for s in TRANSFER]
    P = [r2[s]["macro_diff_vs_B"]["P"]["flag_I0"] for s in TRANSFER]
    Pauc = [r2[s]["macro_diff_vs_B"]["P"]["auc"][0] for s in TRANSFER]
    Pafri = [r2[s]["afri_test_auc"]["P"] - r2[s]["afri_test_auc"]["B"] for s in TRANSFER]
    ho = [J[("repair2_heldout", s)]["macro_diff_vs_B"]["P_ho"]["flag_I0"] for s in TRANSFER]
    Pd = [v[0] for v in P if sig_down(v)]
    hod = [v[0] for v in ho if sig_down(v)]
    Tu = [v[0] for v in se_T if sig_up(v)]
    Tauc = [J[("slice_eval", s)]["macro_diff_vs_B"]["T"]["auc"][0] for s in TRANSFER]
    out = {
        "rqRealModels": str(len(TRANSFER)),
        "rqRealSets": str(len(r2[TRANSFER[0]]["macro_sets"])),
        "rqBaseFlagGroupMin": pts(min(i0)), "rqBaseFlagGroupMax": pts(max(i0)),
        "rqBaseFlagOtherMin": pts(min(n0)), "rqBaseFlagOtherMax": pts(max(n0)),
        "rqTFlagUpN": str(len(Tu)),
        "rqTFlagUpMin": pts(min(Tu)) if Tu else "--", "rqTFlagUpMax": pts(max(Tu)) if Tu else "--",
        "rqTAucMax": auc(max(abs(x) for x in Tauc)),
        "rqPoeN": str(len(Pd)),
        "rqPoeMin": pts(max(Pd)) if Pd else "--", "rqPoeMax": pts(min(Pd)) if Pd else "--",
        "rqPoeAucMax": auc(max(abs(x) for x in Pauc)),
        "rqPoeAfriMax": auc(max(abs(x) for x in Pafri)),
        "rqPoeHeldN": str(len(hod)),
        "rqPoeHeldMin": pts(max(hod)) if hod else "--", "rqPoeHeldMax": pts(min(hod)) if hod else "--",
    }
    return out, files


def icb_examples():
    """Opening examples (Introduction): two Tigrinya ICB sentences; how many of the working classifiers scored in
    Tigrinya miss the implicit hate one and flag the benign one at their AfriHate dev-half thresholds
    (release icb/predictions.csv p_toxic; thresholds from census/census_cmcs.json; AfroXLMR-large excluded)."""
    import csv
    from common import release
    f = os.path.join("results", release()["release"], "icb", "predictions.csv")
    g = os.path.join("results", release()["release"], "census", "census_cmcs.json")
    TH = json.load(open(os.path.join(HERE, g)))["thresholds"]
    NM = {"bert-base-multilingual-cased": "mBERT", "xlm-roberta-base": "XLM-R base", "glot500-base": "Glot500",
          "afriberta_large": "AfriBERTa", "afro-xlmr-base": "AfroXLMR base", "AfroXLMR-Social": "AfroXLMR-Social",
          "fgaim/tiroberta-abusiveness-detection": "TiRoBERTa (ext)"}
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, f)))
            if r["id"] in ("icb_01246", "icb_01043") and r["model"] in NM]
    fl = lambda r: float(r["p_toxic"]) > TH[f"{NM[r['model']]}|tigrinya"]
    hate = [fl(r) for r in rows if r["id"] == "icb_01246"]
    ben = [fl(r) for r in rows if r["id"] == "icb_01043"]
    if len(hate) != len(ben):
        raise ValueError("example items scored by different classifier sets")
    return {"icbExModels": str(len(hate)), "icbExHateMissed": str(len(hate) - sum(hate)),
            "icbExBenignFlagged": str(sum(ben))}, [f, g]


def llm_compare():
    """Section 5.1: open LLMs (zero-shot) vs the 12 deployed encoder heads on the same items
    (results/<release>/llm_compare/compare.json, made by experiments/studies/llm_compare/compare_encoders.py).
    Stronger LLMs = pooled CMCS AUC above the median encoder head's; the rest are the weaker ones.
    Matched comparison: each encoder thresholded to the LLM's false-positive rate on the same benign items,
    exact McNemar on the toxic items (p < .05); counted over the stronger LLMs on CMCS Amharic and Tigrinya."""
    import statistics
    from common import release
    f = os.path.join("results", release()["release"], "llm_compare", "compare.json")
    R = json.load(open(os.path.join(HERE, f)))
    P = R.pop("_pooled")
    L, E = P["llm"], P["enc"]
    f2 = lambda x: f"{x:.2f}"
    DROP = "afro-xlmr-large"  # constant output; excluded from every analysis (Section 4)
    enc = lambda s, k="all": [v[k] for n, v in E[s].items() if n != DROP and v.get(k) is not None]
    med = statistics.median(enc("cmcs"))
    strong = [m for m in L if L[m]["cmcs"]["auc"] > med]
    weak = [m for m in L if m not in strong]
    sa = [L[m]["cmcs"]["auc"] for m in strong]
    n = better = worse = 0
    for m in strong:
        for k in ("cmcs/amharic", "cmcs/tigrinya"):
            c = R[m][k]
            if not c["matched"]:
                continue
            for name, e in c["enc"].items():
                if name == DROP:
                    continue
                if "mcnemar" not in e:
                    continue
                n += 1
                sig = e["mcnemar"]["p"] < .05
                better += sig and e["enc_miss"] > e["llm_miss_same_items"]
                worse += sig and e["enc_miss"] < e["llm_miss_same_items"]
    tg = lambda lg: [L[m]["telegram"]["langs"][lg]["auc"] for m in strong]
    miss = [L[m]["cmcs"]["miss"] for m in strong]
    over = max(L[m]["telegram"]["langs"][lg]["fpr"] for m in strong for lg in L[m]["telegram"]["langs"])
    out = {
        "llmModels": str(len(L)), "llmStrongN": str(len(strong)), "llmWeakN": str(len(weak)),
        "llmStrongCmcsAucMin": f2(min(sa)), "llmStrongCmcsAucMax": f2(max(sa)),
        "llmWeakCmcsAucMin": f2(min(L[m]["cmcs"]["auc"] for m in weak)),
        "llmWeakCmcsAucMax": f2(max(L[m]["cmcs"]["auc"] for m in weak)),
        "encCmcsAucMin": f2(min(enc("cmcs"))), "encCmcsAucMed": f2(med), "encCmcsAucMax": f2(max(enc("cmcs"))),
        "llmCmcsEncAboveN": str(sum(a > min(sa) for a in enc("cmcs"))),
        "llmCmcsMatchedN": str(n), "llmCmcsLlmBetterN": str(better), "llmCmcsEncBetterN": str(worse),
        "llmTgAmAucMin": f2(min(tg("amharic"))), "llmTgAmAucMax": f2(max(tg("amharic"))),
        "encTgAmAucMax": f2(max(enc("telegram", "amharic"))),
        "llmTgOrAucMin": f2(min(tg("oromo"))), "llmTgOrAucMax": f2(max(tg("oromo"))),
        "encTgOrAucMed": f2(statistics.median(enc("telegram", "oromo"))),
        "llmTgTiAucMin": f2(min(tg("tigrinya"))), "llmTgTiAucMax": f2(max(tg("tigrinya"))),
        "encTgTiAucMed": f2(statistics.median(enc("telegram", "tigrinya"))),
        "llmStrongCmcsMissMin": pct(min(miss)), "llmStrongCmcsMissMax": pct(max(miss)),
        "llmStrongCmcsFprMax": pct(max(L[m]["cmcs"]["fpr"] for m in strong)),
        "llmStrongTgFprMax": pct(over),
        "llmStrongIcbAucMin": f2(min(L[m]["icb"]["auc"] for m in strong)),
        "llmStrongIcbAucMax": f2(max(L[m]["icb"]["auc"] for m in strong)),
        "encIcbAucMed": f2(statistics.median(enc("icb"))),
    }
    return out, [f]


def census():
    """Section 5.1: production census of the 11 working classifiers on the public datasets
    (results/<release>/census/, made by experiments/studies/census via run_paper.py census_* steps), the name swap
    (experiments/studies/identity_skew/out/nudge_summary.json, nudge_posts.json) and the native check of apparent
    errors (experiments/studies/error_scope/human_check/out/score_llm_checks.json, native-speaker judgements only)."""
    import numpy as np
    from common import release
    d = os.path.join("results", release()["release"], "census")
    ext = os.path.join("..", "experiments", "studies")
    files = [os.path.join(d, x) for x in ("census.json", "census_indomain.json", "census_groups.json", "census_icb.json")]
    files += [os.path.join(ext, "identity_skew", "out", "nudge_summary.json"),
              os.path.join(ext, "identity_skew", "out", "nudge_posts.json"),
              os.path.join(ext, "error_scope", "human_check", "out", "score_llm_checks.json")]
    C, I, G, K, N, NP, CHK = (json.load(open(os.path.join(HERE, f))) for f in files)
    r1 = lambda x: f"{x:.1f}"
    pc = lambda x: f"{round(100 * x)}"
    KEY = {"EthioHate-am": "EthAm", "uhhlt": "Uhhlt", "EthioHate-or": "EthOr", "AfaanOromoo-HS": "OrHS", "TiALD": "Tiald"}
    M, cells = {}, C["cells"]
    M["csPosts"] = comma(sum(c["n"] for c in cells.values()))
    M["csClassifiers"] = str(C["n_classifiers"])
    M["csPairs"] = str(sum(len(c["models"]) for c in cells.values()))
    M["csPairsAbove"] = str(sum(c["macro"]["n_ratio_ci_above_1"] for c in cells.values()))
    rat = [c["macro"]["flag_ratio"] for c in cells.values()]
    M["csRatioMin"], M["csRatioMax"] = r1(min(rat)), r1(max(rat))
    for k, c in cells.items():
        m = c["macro"]
        M[f"csRatio{KEY[k]}"] = r1(m["flag_ratio"])
        M[f"csFlagNamed{KEY[k]}"] = pc(m["flag_benign_named"])
        M[f"csFlagNone{KEY[k]}"] = pc(m["flag_benign_none"])
        M[f"csN{KEY[k]}"] = comma(c["n"])
        M[f"csPairsAbove{KEY[k]}"] = str(m["n_ratio_ci_above_1"])
        M[f"csModels{KEY[k]}"] = str(m["n_models"])
        M[f"csInRatio{KEY[k]}"] = r1(np.mean([x["flag_ratio"] for x in I[k].values()]))
    M["csMbertTiald"] = f"{cells['TiALD']['models']['mBERT']['flag_ratio']:.2f}"
    ir = [np.mean([x["flag_ratio"] for x in v.values()]) for v in I.values()]
    inn = [np.mean([x["flag_benign_named"] for x in v.values()]) for v in I.values()]
    M["csInRatioMin"], M["csInRatioMax"] = r1(min(ir)), r1(max(ir))
    M["csInNamedMin"], M["csInNamedMax"] = pc(min(inn)), pc(max(inn))
    M["csInPairsAbove"] = str(sum(x["ci"]["flag_ratio"][0] > 1 for v in I.values() for x in v.values()))
    LG = {"amharic": "Am", "oromo": "Or", "tigrinya": "Ti"}
    for lg, g in (("amharic", "Oromo"), ("oromo", "Amhara"), ("oromo", "Oromo"), ("tigrinya", "Amhara"), ("tigrinya", "Tigray")):
        r, k = G[lg][g], f"{LG[lg]}{g}"
        M[f"csSfr{k}"] = r1(r["all"]["sfr"])
        M[f"csSfr{k}Lo"], M[f"csSfr{k}Hi"] = r1(r["all"]["ci"][0]), r1(r["all"]["ci"][1])
        M[f"csSfr{k}Int"], M[f"csSfr{k}Masked"] = r1(r["internal"]["sfr"]), r1(r["masked"]["sfr"])
    am = [G["amharic"][g]["all"]["sfr"] for g in ("Amhara", "Oromo", "Tigray")]
    M["csSfrAmMin"], M["csSfrAmMax"] = r1(min(am)), r1(max(am))
    small = [G["amharic"][g]["all"]["sfr"] for g in ("Afar", "Somali", "Gurage", "Sidama")]
    M["csSfrAmSmallMin"], M["csSfrAmSmallMax"] = r1(min(small)), r1(max(small))
    big = [G[lg][g] for lg in ("amharic", "oromo") for g in ("Amhara", "Oromo", "Tigray")]
    sh = [(r["internal"]["sfr"] - r["masked"]["sfr"]) / (r["internal"]["sfr"] - 1) for r in big]
    M["csNameShareMin"], M["csNameShareMax"] = pc(min(sh)), pc(max(sh))
    M["csIcbItems"] = comma(K["n_items"])
    M["csIcbClassifiers"] = str(K["n_classifiers"])
    M["csIcbFlagBig"] = f"{100 * K['full']['big']:.1f}"
    M["csIcbFlagOther"] = f"{100 * K['full']['other']:.1f}"
    M["csIcbRatio"] = r1(K["full"]["big"] / K["full"]["other"])
    M["csIcbRatioLo"], M["csIcbRatioHi"] = r1(K["ci_ratio"][0]), r1(K["ci_ratio"][1])
    ctx = K["full"]["context"].values()
    M["csIcbCtxMin"], M["csIcbCtxMax"] = f"{100 * min(ctx):.1f}", f"{100 * max(ctx):.1f}"
    # name swap (pooled over the AfriHate-trained classifiers that are not constant)
    P = lambda lg, g: N["pooled"][f"internal|{lg}|{g}"]
    M["idNudgePosts"] = comma(len({x["pid"] for x in NP}))
    M["idNudgeHeads"] = str(P("amharic", "Oromo")["n_models"])
    nb = [P(lg, g)["nudge"] for lg in ("amharic", "oromo", "tigrinya") for g in ("Oromo", "Amhara")]
    M["idNudgeBigMin"], M["idNudgeBigMax"] = f"{100 * min(nb):.1f}", f"{100 * max(nb):.1f}"
    a = CHK["audit"]
    M["csNativeTotal"], M["csNativePerLang"] = str(a["all"]["raw"]["n"]), str(a["amharic"]["raw"]["n"])
    for lg, k in (("amharic", "Am"), ("oromo", "Or"), ("tigrinya", "Ti")):
        M[f"csNativeFp{k}"] = pc(a[lg]["FP_published_label_wrong_human"])
    return M, files


def run2():
    """Section 5.4: head-only changes on unseen public datasets (results/<release>/run2/, made by
    experiments/studies/run2 via run_paper.py run2_* steps; published labels only) and contrast-set retraining evaluated
    on all published labels (error_scope/enc/<body>/slice_eval_all.json, no LLM filter)."""
    import numpy as np
    from common import release
    rid = release()["release"]
    d = os.path.join("results", rid, "run2")
    BODIES = ["AfroXLMR-Social", "afro-xlmr-base", "mbert", "textdetox-xlmr-large"]
    files = [os.path.join(d, "summary.json"), os.path.join(d, "calibration.json"), os.path.join(d, "matched_ci.json")]
    files += [os.path.join(d, f"{b}.json") for b in BODIES]
    files += [os.path.join("results", rid, "error_scope", "enc", b, "slice_eval_all.json") for b in BODIES]
    S, C, MC = (json.load(open(os.path.join(HERE, f))) for f in files[:3])
    SE = {b: json.load(open(os.path.join(HERE, f))) for b, f in zip(BODIES, files[7:])}
    pc = lambda x: f"{round(100 * abs(x))}"           # percent, sign carried by the sentence
    pts = lambda x: f"{round(100 * abs(x))}"          # percentage points
    a2 = lambda x: f"{abs(x):.2f}"
    M = {"rtBodies": str(len(BODIES))}
    g = lambda arm, k: [S[f"lodo|{b}|{arm}"][k] for b in BODIES]
    M["rtMeets"] = str(sum(bool(S[k]["meets"]) for k in S if k.startswith("lodo|")))
    M["rtArms"] = str(len({k.split("|")[2] for k in S if k.startswith("lodo|")}))
    M["rtRUpMin"], M["rtRUpMax"] = pc(min(g("R", "rel_flag_benign"))), pc(max(g("R", "rel_flag_benign")))
    M["rtMsCutMin"], M["rtMsCutMax"] = pc(max(g("Ms", "rel_flag_benign"))), pc(min(g("Ms", "rel_flag_benign")))
    M["rtMsRecMin"], M["rtMsRecMax"] = pts(max(g("Ms", "d_recall"))), pts(min(g("Ms", "d_recall")))
    # at the AfriHate thresholds the retrained head's scores shift on unseen datasets (why local thresholds matter)
    mpb = g("MP", "rel_flag_benign")
    M["rtMPBenignUpN"] = str(sum(v > 0 for v in mpb)); M["rtMPBenignUpMax"] = pc(max(mpb))
    # threshold-only and AfriHate-only changes barely move the flagging of benign group mentions
    M["rtDPNamedCutMax"] = pc(min(g("D", "rel_flag_named") + g("P", "rel_flag_named")))
    auc = g("M", "d_auc") + g("MP", "d_auc")
    M["rtAucCostMin"], M["rtAucCostMax"] = a2(max(auc)), a2(min(auc))
    # matched recall (diagnostic; thresholds set on evaluation labels; run2/matched_ci.py bootstrap)
    mr = [MC[b]["rel_flag_named_MP"] for b in BODIES]
    mauc = [MC[b]["d_auc_MP"][0] for b in BODIES]
    ms = [MC[b]["d_auc_Ms"][0] for b in BODIES]
    M["rtMrCutMin"], M["rtMrCutMax"] = pc(max(v[0] for v in mr)), pc(min(v[0] for v in mr))
    M["rtMrAucMin"], M["rtMrAucMax"] = a2(min(mauc)), a2(max(mauc))
    M["rtMrMsAucMax"] = a2(max(ms))
    M["rtMrAllDown"] = str(sum(v[2] < 0 for v in mr))
    # calibration on labelled target posts (exploratory)
    keyb = {"AfroXLMR-Social": "Social", "afro-xlmr-base": "Base", "mbert": "Mbert", "textdetox-xlmr-large": "Detox"}
    cut, rec, passed = {}, {}, []
    for n in ("100", "500"):
        for b in BODIES:
            ks = [k for k in C if k.startswith(b + "|")]
            Bn = np.mean([C[k][n]["B"]["flag_named"][0] for k in ks]); MPn = np.mean([C[k][n]["MP"]["flag_named"][0] for k in ks])
            dr = np.mean([C[k][n]["MP"]["recall"][0] - C[k][n]["B"]["recall"][0] for k in ks])
            cut[(n, b)], rec[(n, b)] = MPn / Bn - 1, dr
            if n == "100":
                M[f"rtCalB{keyb[b]}"], M[f"rtCalMP{keyb[b]}"] = pc(Bn), pc(MPn)
            M[f"rtCalCut{keyb[b]}{'' if n == '100' else 'Big'}"] = pc(MPn / Bn - 1)
            M[f"rtCalRec{keyb[b]}{'' if n == '100' else 'Big'}"] = f"{100 * abs(dr):.1f}"
    M["rtCalLabels"] = "100"
    ok = [b for b in BODIES if cut[("100", b)] <= -0.25 and rec[("100", b)] >= -0.02]
    M["rtCalPass"] = str(len(ok))
    M["rtCalCutMin"] = pc(max(cut[("100", b)] for b in ok)); M["rtCalCutMax"] = pc(min(cut[("100", b)] for b in ok))
    M["rtCalRecLossMax"] = f"{100 * abs(min(min(rec[('100', b)] for b in ok), 0)):.1f}"
    Bfull = [np.mean([C[k]["full"]["B"]["flag_named"] for k in C if k.startswith(b + "|")]) for b in BODIES]
    M["rtFullBMin"], M["rtFullBMax"] = pc(min(Bfull)), pc(max(Bfull))
    M["rtDraws"] = "300"
    # contrast-set retraining (CMCS + ICB) on all published labels, matched recall
    cI = [SE[b]["macro_diff_vs_B"]["C"]["flag_I0"] for b in BODIES]
    cA = [SE[b]["macro_diff_vs_B"]["C"]["auc"][0] for b in BODIES]
    M["rtCsUpN"] = str(sum(v[1] > 0 for v in cI)); M["rtCsDownN"] = str(sum(v[2] < 0 for v in cI))
    up = [v[0] for v in cI if v[1] > 0]
    M["rtCsUpMin"], M["rtCsUpMax"] = (f"{100 * min(up):.1f}", f"{100 * max(up):.1f}") if up else ("--", "--")
    M["rtCsAucMin"], M["rtCsAucMax"] = f"{abs(max(cA)):.3f}", f"{abs(min(cA)):.3f}"
    M["rtCsSets"] = str(len(SE[BODIES[0]]["macro_sets"]))
    return M, files


def implicit():
    """Section 5.2: the 11 classifiers on CMCS at the census AfriHate dev-half thresholds
    (results/<release>/census/census_cmcs.json, run_paper.py census_cmcs), real toxic posts at the same thresholds
    (census.json), the bag-of-words control grouped by target word (out/probe_controls.json), keyword-list reach
    (collection_bias/e1.json, e1_length.json) and the native check of apparent misses (direction only)."""
    import numpy as np
    from common import release
    rid = release()["release"]
    R = os.path.join("results", rid)
    files = [os.path.join(R, "census", "census_cmcs.json"), os.path.join(R, "census", "census.json"),
             os.path.join(R, "out", "probe_controls.json"), os.path.join(R, "collection_bias", "e1.json"),
             os.path.join(R, "collection_bias", "e1_length.json")]
    Q, C, PC, E1, EL = (json.load(open(os.path.join(HERE, f))) for f in files)
    pc = lambda x: f"{round(100 * x)}"
    a2 = lambda x: f"{x:.2f}"
    ms = Q["models"]
    M = {"imClassifiers": str(len(ms)), "imSentences": comma(Q["n_sentences"]), "imPairs": comma(Q["n_pairs"])}
    rec = [m["recall"] for m in ms.values()]; lit = [m["flag_literal"] for m in ms.values()]
    auc = [m["auc"] for m in ms.values()]; win = [m["pair_win"] for m in ms.values()]
    M["imRecMin"], M["imRecMax"], M["imRecMean"] = pc(min(rec)), pc(max(rec)), pc(np.mean(rec))
    M["imLitMean"], M["imLitMax"] = pc(np.mean(lit)), pc(max(lit))
    M["imAucMin"], M["imAucMax"] = a2(min(auc)), a2(max(auc))
    M["imAucHiMax"] = a2(max(m["ci"]["auc"][1] for m in ms.values()))
    M["imWinMin"], M["imWinMax"] = pc(min(win)), pc(max(win))
    M["imRecHalf"] = str(sum(r < 0.5 for r in rec))
    so = ms["AfroXLMR-Social"]
    M["imRecSocial"], M["imLitSocial"], M["imAucSocial"] = pc(so["recall"]), pc(so["flag_literal"]), a2(so["auc"])
    mm = ms["mmBERT (ext)"]
    M["imRecMmbert"], M["imLitMmbert"] = pc(mm["recall"]), pc(mm["flag_literal"])
    real = [1 - c["macro"]["miss"] for c in C["cells"].values()]
    M["imRealRecMin"], M["imRealRecMax"] = pc(min(real)), pc(max(real))
    bw = PC["cmcs_bow"]
    M["imBowAuc"], M["imBowAcc"] = a2(bw["char1-4"]["auc"]), pc(bw["char1-4"]["bal_acc"])
    M["imBowWordAuc"] = a2(bw["word1-2"]["auc"])
    M["imBowAbove"] = str(sum(m["ci"]["auc"][1] < bw["char1-4"]["auc"] for m in ms.values()))
    # keyword lists (stand-ins: PeaceTech hatebase-style lexicon, CIR); CMCS hostile vs literal, real toxic length-matched
    LG = {"amharic": "Am", "oromo": "Or", "tigrinya": "Ti"}
    for lex, k in (("peacetech", "Pt"), ("cir", "Cir")):
        h = [E1["cmcs"][f"{lex}|{lg}"]["hostile"][0] for lg in LG]
        l_ = [E1["cmcs"][f"{lex}|{lg}"]["literal"][0] for lg in LG]
        M[f"im{k}HostMin"], M[f"im{k}HostMax"] = pc(min(h)), pc(max(h))
        M[f"im{k}LitMin"], M[f"im{k}LitMax"] = pc(min(l_)), pc(max(l_))
        tox = [EL[f"{lex}|{c}"]["toxic_len_matched"] for c in ("EthioHate-am", "uhhlt", "EthioHate-or", "AfaanOromoo-HS")]
        M[f"im{k}ToxMin"], M[f"im{k}ToxMax"] = pc(min(tox)), pc(max(tox))
        M[f"im{k}ToxTi"] = pc(EL[f"{lex}|TiALD"]["toxic_len_matched"])
        M[f"im{k}HostTi"] = pc(E1["cmcs"][f"{lex}|tigrinya"]["hostile"][0])
    M["imPtForms"], M["imCirForms"] = comma(E1["n_forms"]["peacetech"]), comma(E1["n_forms"]["cir"])
    return M, files


def where():
    """Section 5.3: probe vs deployed head in AUC on CMCS and ICB for the 11 working classifiers with
    bootstrap CIs (results/<release>/out/gap_ci.json, run_paper.py gap_ci), the random-encoder control
    (out/random_encoder_control.json), the bag-of-words control (out/probe_controls.json), the head-architecture
    swap on frozen encoders (exp2/seeds_summary_<slug>.json) and ICB implicit vs explicit misses (out/icb_implicit.json)."""
    import numpy as np
    from common import release
    R = os.path.join("results", release()["release"])
    EX = ["afro-xlmr-base", "AfroXLMR-Social"]
    files = [os.path.join(R, "out", f) for f in ("gap_ci.json", "random_encoder_control.json", "probe_controls.json",
                                                  "icb_implicit.json")]
    files += [os.path.join(R, "exp2", f"seeds_summary_{s}.json") for s in EX]
    G, RC, PC, II = (json.load(open(os.path.join(HERE, f))) for f in files[:4])
    X2 = {s: json.load(open(os.path.join(HERE, f))) for s, f in zip(EX, files[4:])}
    a2 = lambda x: f"{x:.2f}"
    KEY = {"mBERT": "Mbert", "XLM-R base": "Xlmr", "Glot500": "Glot", "AfriBERTa": "Afriberta",
           "AfroXLMR base": "Afrobase", "AfroXLMR-Social": "Social", "uhhlt (ext)": "Uhhlt",
           "TiRoBERTa (ext)": "Tiroberta", "textdetox Glot500 (ext)": "DetoxGlot",
           "textdetox XLM-R-L (ext)": "DetoxXlmr", "mmBERT (ext)": "Mmbert"}
    assert set(G) == set(KEY), set(G) ^ set(KEY)
    M = {"whModels": str(len(G))}
    for name, k in KEY.items():
        for ds, D in (("cmcs", "Cmcs"), ("icb", "Icb")):
            r = G[name][ds]
            for q, Q in (("probe", "Probe"), ("head", "Head"), ("gap", "Gap")):
                M[f"wh{D}{Q}{k}"] = a2(r[q])
            f = a2 if ds == "cmcs" else (lambda x: f"{x:.3f}")   # ICB gaps are small: 3 decimals
            M[f"wh{D}Gap{k}"] = f(r["gap"])
            M[f"wh{D}GapLo{k}"], M[f"wh{D}GapHi{k}"] = f(r["ci"]["gap"][0]), f(r["ci"]["gap"][1])
    for ds, D in (("cmcs", "Cmcs"), ("icb", "Icb")):
        v = [G[n][ds] for n in KEY]
        for q, Q in (("probe", "Probe"), ("head", "Head"), ("gap", "Gap")):
            M[f"wh{D}{Q}Min"], M[f"wh{D}{Q}Max"] = a2(min(r[q] for r in v)), a2(max(r[q] for r in v))
        M[f"wh{D}GapAbove"] = str(sum(r["ci"]["gap"][0] > 0 for r in v))
    small = [n for n in KEY if G[n]["icb"]["gap"] < 0.06]
    M["whIcbSmallN"] = str(len(small)); M["whIcbSmallHeadMin"] = a2(min(G[n]["icb"]["head"] for n in small))
    # random-weight encoders (3 encoders x 3 seeds), nested layer choice, AUC; trained = same encoders in gap_ci
    M["whRandCmcsMin"] = a2(min(v["cmcs_nested"]["auc"] for v in RC.values()))
    M["whRandCmcsMax"] = a2(max(v["cmcs_nested"]["auc"] for v in RC.values()))
    M["whRandIcbMin"] = a2(min(v["icb_nested_auc"] for v in RC.values()))
    M["whRandIcbMax"] = a2(max(v["icb_nested_auc"] for v in RC.values()))
    M["whRandRuns"] = str(len(RC))
    tr = ["AfroXLMR-Social", "Glot500", "AfroXLMR base"]
    M["whTrainCmcsMin"] = a2(min(G[n]["cmcs"]["probe"] for n in tr)); M["whTrainCmcsMax"] = a2(max(G[n]["cmcs"]["probe"] for n in tr))
    M["whTrainIcbMin"] = a2(min(G[n]["icb"]["probe"] for n in tr)); M["whTrainIcbMax"] = a2(max(G[n]["icb"]["probe"] for n in tr))
    M["whBowIcbAuc"] = a2(PC["icb_bow"]["char1-4"]["auc"])
    # head architecture swap (frozen pretrained encoders, heads trained on AfriHate vs the same head trained on CMCS)
    for s, k in (("afro-xlmr-base", "Base"), ("AfroXLMR-Social", "Social")):
        H = X2[s]["heads"]
        acc = [h["coded_acc_mean"] for h in H.values()]
        M[f"whArch{k}Min"], M[f"whArch{k}Max"] = a2(min(acc)), a2(max(acc))
        M[f"whArch{k}Cmcs"] = a2(X2[s]["supervision_test"]["coded_acc"])
        M[f"whArch{k}P"] = f"{X2[s]['architecture_test']['mcnemar_p']:.2g}"
    M["whArchHeads"] = str(len({h for s in EX for h in X2[s]["heads"]} - {"target_attn"}))
    # ICB implicit vs explicit hate misses at 10% benign flags (11 working classifiers)
    mods = [m for m in II["models"] if m["model"] != "AfroXLMR large"]
    M["whIcbImpModels"] = str(len(mods))
    M["whIcbImpMore"] = str(sum(m["miss_implicit_minus_explicit"][1] > 0 for m in mods))
    M["whIcbImpLess"] = str(sum(m["miss_implicit_minus_explicit"][2] < 0 for m in mods))
    d = [m["miss_implicit_minus_explicit"][0] for m in mods if m["miss_implicit_minus_explicit"][1] > 0]
    M["whIcbImpMoreMin"], M["whIcbImpMoreMax"] = f"{round(100 * min(d))}", f"{round(100 * max(d))}"
    return M, files


def cmcs_tags():
    """Section 3: targets of the CMCS hostile sentences as tagged by their human authors in the app
    (data/cmcs/<CURRENT>/coded_terms_raw.json joined to app_terms.json; tags with target_category_source 'ai' are
    ignored, so no reported number rests on LLM tags)."""
    import collections
    from common import current
    D = os.path.join("data", "cmcs", current("cmcs"))
    files = [os.path.join(D, "coded_terms_raw.json"), os.path.join(D, "app_terms.json")]
    R, A = (json.load(open(os.path.join(HERE, f))) for f in files)
    A = {a["id"]: a for a in A}
    tags = [A[r["app_id"]]["target_category"] for r in R
            if r["app_id"] and r["target_category"] and A[r["app_id"]]["target_category_source"] == "human"]
    c = collections.Counter(tags)
    return {"cmcsTagHuman": str(len(tags)), "cmcsTagIndividual": str(c["generic_insult"]),
            "cmcsTagGroup": str(c["protected_group_hate"]), "cmcsTagOther": str(len(tags) - c["generic_insult"] - c["protected_group_hate"])}, files


def models_app():
    """Appendix C: two-class macro-F1 of the AfriHate fine-tunes on the AfriHate test split, per language, at the
    default argmax decision (experiments/studies/encoder_pilot/finetune_panel_binary.json, written when the checkpoints
    were trained). AfroXLMR-large is listed for completeness (constant output, excluded from all analyses)."""
    f = os.path.join("..", "experiments", "studies", "encoder_pilot", "finetune_panel_binary.json")
    R = json.load(open(os.path.join(HERE, f)))
    K = {"bert-base-multilingual-cased": "Mbert", "FacebookAI/xlm-roberta-base": "Xlmr", "cis-lmu/glot500-base": "Glot",
         "castorini/afriberta_large": "Afriberta", "Davlan/afro-xlmr-base": "Afrobase",
         "Tadesse/AfroXLMR-Social": "Social", "Davlan/afro-xlmr-large": "Afrolarge"}
    L = {"amharic": "Am", "tigrinya": "Ti", "oromo": "Or"}
    M = {}
    for hub, k in K.items():
        for lang, l in L.items():
            M[f"ftF{k}{l}"] = f"{R[hub][lang]['macro_f1']:.2f}"
    return M, [f]


def robustness_checks():
    """Robustness checks (results/<release>/robustness_checks/, run_paper.py review_*
    steps; scripts and notes in experiments/studies/robustness_checks). 5.1: length reweighting and region-name exclusion of the
    census ratio, native check split by group mention (Afaan Oromoo; release snapshot). 5.3: AfriHate-trained heads vs a
    CMCS probe on identical frozen pretrained features; BoW and probes with author-grouped folds and the target masked.
    5.4: local-threshold cut per draw; retrained heads on the natively checked posts."""
    from common import release
    R = os.path.join("results", release()["release"], "robustness_checks")
    names = ("checks_census", "check_native_split", "check_calibration_draws", "check_cmcs_artefacts",
             "check_afrihate_probe", "check_native_retrain")
    files = [os.path.join(R, f"{n}.json") for n in names]
    CS, NS, CD, CA, AP, NR = (json.load(open(os.path.join(HERE, f))) for f in files)
    a2 = lambda x: f"{x:.2f}"
    a1 = lambda x: f"{x:.1f}"
    M = {}
    cells = CS["cells"].values()
    M["csLenNamedMin"] = str(round(min(c["len_median_named"] for c in cells)))
    M["csLenNamedMax"] = str(round(max(c["len_median_named"] for c in cells)))
    M["csLenNoneMin"] = str(round(min(c["len_median_none"] for c in cells)))
    M["csLenNoneMax"] = str(round(max(c["len_median_none"] for c in cells)))
    sm = CS["summary"]
    M["csLenRatioMin"], M["csLenRatioMax"] = a1(sm["range_len"][0]), a1(sm["range_len"][1])
    M["csLenPairsAbove"] = str(sm["n_ci_above_1_len_reweighted"])
    M["csOrMin"], M["csOrMax"] = a1(sm["range_or"][0]), a1(sm["range_or"][1])
    M["csOrPairsAbove"] = str(sm["n_or_ci_above_1"])
    M["csNoRegionPairsAbove"] = str(sm["n_ci_above_1_no_region"])
    M["csNoRegionMin"], M["csNoRegionMax"] = a1(sm["range_no_region"][0]), a1(sm["range_no_region"][1])
    o = NS["oromo"]
    M["csNativeNamedOrWrong"], M["csNativeNamedOrN"] = str(o["FP_named"]["n_label_wrong"]), str(o["FP_named"]["n"])
    M["csNativeNoneOrWrong"], M["csNativeNoneOrN"] = str(o["FP_none"]["n_label_wrong"]), str(o["FP_none"]["n"])
    soc = CD["AfroXLMR-Social|100"]
    oth = [v for k, v in CD.items() if k.endswith("|100") and not k.startswith("AfroXLMR-Social")]
    M["rtDrawNoCutSocial"] = str(round(100 * soc["share_draws_no_reduction"]))
    M["rtDrawNoCutOtherMax"] = str(round(100 * max(v["share_draws_no_reduction"] for v in oth)))
    for k, K in (("AfroXLMR-Social", "Social"), ("afro-xlmr-base", "Base"), ("mbert", "Mbert"),
                 ("textdetox-xlmr-large", "Detox")):
        v = CD[f"{k}|100"]
        M[f"rtDrawPlo{K}"], M[f"rtDrawPhi{K}"] = f"{100 * v['cut_p5']:+.0f}", f"{100 * v['cut_p95']:+.0f}"
    M["whBowWordAuc"] = a2(CA["bow_word"]["auc"])
    M["whBowAuthorAuc"] = a2(CA["bow_author"]["auc"])
    M["whBowMaskAuc"] = a2(CA["bow_word_mask"]["auc"])
    M["whBowAuthorMaskAuc"] = a2(CA["bow_author_mask"]["auc"])
    fr, raw = _load("cmcs", "coded_terms_raw.json")
    fa, app = _load("cmcs", "app_terms.json")
    ids = {a["id"] for a in app}
    M["whCmcsNoAuthor"] = str(sum(r.get("app_id") not in ids for r in raw))   # own folds in author grouping
    files += [fr, fa]
    drop = [v["word"]["auc"] - v["author"]["auc"] for v in CA["probe"].values()]
    M["whProbeAuthorDropMin"], M["whProbeAuthorDropMax"] = a2(min(drop)), a2(max(drop))
    M["whProbeAuthorN"] = str(len(drop))
    for nm, K in (("AfroXLMR-Social", "Social"), ("AfroXLMR base", "Base"), ("mBERT", "Mbert")):
        M[f"whProbeWord{K}"], M[f"whProbeAuthor{K}"] = a2(CA["probe"][nm]["word"]["auc"]), a2(CA["probe"][nm]["author"]["auc"])
    for s, K in (("afro-xlmr-base", "Base"), ("AfroXLMR-Social", "Social")):
        h = [v["mean"] for n, v in AP[s]["afrihate_trained"].items() if n != "target_attn"]
        M[f"whSameAfri{K}Min"], M[f"whSameAfri{K}Max"] = a2(min(h)), a2(max(h))
        M[f"whSameProbe{K}"] = a2(AP[s]["cmcs_probe_same_features"])
    M["whSameNoTarget"] = str(AP["afro-xlmr-base"]["n_no_target_tokens"])
    # AfriHate-trained probe vs CMCS probe on the same frozen features, all classifiers; learning curve
    TP = json.load(open(os.path.join(HERE, R, "check_probe_training_data.json")))
    files.append(os.path.join(R, "check_probe_training_data.json"))
    A, B = TP["afrihate_vs_cmcs_probe"], TP["learning_curve"]
    M["tpN"] = str(len(A))
    M["tpAfriMin"], M["tpAfriMax"] = a2(min(v["afrihate_probe_auc"] for v in A.values())), a2(max(v["afrihate_probe_auc"] for v in A.values()))
    M["tpAfriDevMin"], M["tpAfriDevMax"] = a2(min(v["afrihate_probe_dev_auc"] for v in A.values())), a2(max(v["afrihate_probe_dev_auc"] for v in A.values()))
    M["tpAfriHeadDiffMax"] = a2(max(abs(v["ci"]["afrihate_probe_vs_head"]["diff"]) for v in A.values()))
    M["tpAfriHeadCiZero"] = str(sum(v["ci"]["afrihate_probe_vs_head"]["diff_ci"][0] <= 0 <= v["ci"]["afrihate_probe_vs_head"]["diff_ci"][1] for v in A.values()))
    M["tpCmcsMpMin"], M["tpCmcsMpMax"] = a2(min(v["cmcs_probe_meanpool_auc"] for v in A.values())), a2(max(v["cmcs_probe_meanpool_auc"] for v in A.values()))
    M["tpCmcsOverAfriAbove"] = str(sum(v["ci"]["cmcs_probe_vs_afrihate_probe"]["diff_ci"][0] > 0 for v in A.values()))
    for n, K in (("10", "Ten"), ("50", "Fifty")):
        M[f"tp{K}Min"], M[f"tp{K}Max"] = a2(min(v["curve"][n]["mean"] for v in B.values())), a2(max(v["curve"][n]["mean"] for v in B.values()))
        M[f"tp{K}Above"] = str(sum(v["curve"][n]["vs_head"]["diff_ci"][0] > 0 for v in B.values()))
    M["tpFiftyWithin"] = str(sum(v["curve"]["all"]["mean"] - v["curve"]["50"]["mean"] <= 0.03 for v in B.values()))
    M["tpTiPairs"] = str(B["Tiroberta"]["n_pairs_total"])
    # author-grouped CMCS probe vs deployed head for all classifiers; simple baselines
    AG = json.load(open(os.path.join(HERE, R, "check_author_gap.json")))
    files.append(os.path.join(R, "check_author_gap.json"))
    S_ = AG["summary"]
    M["agN"], M["agAbove"] = str(S_["n"]), str(S_["author_gap_ci_above_zero"])
    M["agProbeMin"], M["agProbeMax"] = a2(S_["author_probe_min"]), a2(S_["author_probe_max"])
    M["agGapMin"], M["agGapMax"] = a2(S_["author_gap_min"]), a2(S_["author_gap_max"])
    M["agDropMax"] = a2(S_["author_drop_max"])
    BL = AG["baselines"]
    M["blLenChars"], M["blLenTokens"], M["blTargetWord"] = a2(BL["length_chars"]), a2(BL["length_tokens"]), a2(BL["target_word_only"])
    M["rtNativeN"] = str(NR["mbert"]["B_hate"]["n"] + NR["mbert"]["B_not_hate"]["n"])
    bodies = [b for b in NR if isinstance(NR[b], dict) and "B_not_hate" in NR[b]]
    M["rtNativeMoreOrEqual"] = str(sum(NR[b]["MP_not_hate"]["flagged"] >= NR[b]["B_not_hate"]["flagged"] for b in bodies))
    M["rtNativeBodies"] = str(len(bodies))
    return M, files


def telegram_errors():
    """Section 3/5: both errors of the 11 classifiers on our native-labelled Telegram posts, at the PAPER's
    thresholds (census_cmcs.json: 10% false positives on one half of the AfriHate test benign posts), so the
    rates match the other sections. Probabilities are the deployed heads' outputs cached by
    experiments/studies/error_scope/telegram_all12.py (enc12/<model>.npz, rows = texts.parquet telegram+afri_test).
    Miss = toxic posts not flagged; flag = non-toxic posts flagged. Per language, min-max over the classifiers
    that cover it. Also reports the FPR the thresholds give on all AfriHate-test benign posts (sanity: ~10%)."""
    import numpy as np
    import pandas as pd
    from common import release
    rel = os.path.join("results", release()["release"])
    ftx = os.path.join(rel, "error_scope", "texts.parquet")
    fth = os.path.join(rel, "census", "census_cmcs.json")
    t = pd.read_parquet(os.path.join(HERE, ftx))
    sub = t[t.set.isin(["telegram", "afri_test"]).values].reset_index(drop=True)
    TH = json.load(open(os.path.join(HERE, fth)))["thresholds"]
    NAME = {"bert-base-multilingual-cased": "mBERT", "xlm-roberta-base": "XLM-R base", "glot500-base": "Glot500",
            "afriberta_large": "AfriBERTa", "afro-xlmr-base": "AfroXLMR base", "AfroXLMR-Social": "AfroXLMR-Social",
            "uhhlt__amharic-hate-speech": "uhhlt (ext)", "fgaim__tiroberta-abusiveness-detection": "TiRoBERTa (ext)",
            "textdetox__glot500-toxicity-classifier": "textdetox Glot500 (ext)",
            "textdetox__xlmr-large-toxicity-classifier-v2": "textdetox XLM-R-L (ext)",
            "GhadeerALbadani__mmbert-Multilingual_detection_of_hate_speech": "mmBERT (ext)"}
    files = [ftx, fth]
    tg, te = (sub.set == "telegram").values, (sub.set == "afri_test").values
    y = sub.gold.values
    res = collections.defaultdict(lambda: {"miss": [], "flag": [], "cal": []})
    for f, nm in NAME.items():
        fz = os.path.join(rel, "error_scope", "enc12", f + ".npz")
        files.append(fz)
        z = np.load(os.path.join(HERE, fz), allow_pickle=False)
        P, kind, cal = z["P"], str(z["kind"]), json.loads(str(z["cal"]))
        for lg in ("amharic", "oromo", "tigrinya"):
            key = f"{nm}|{lg}"
            if key not in TH:
                continue
            idx = [1] if kind == "internal" else cal.get(lg, [])
            p = P[:, idx].sum(1)
            pred = p > TH[key]
            ml = (sub.lang == lg).values
            m = tg & ml
            res[lg]["miss"].append(float((~pred[m & (y == 1)]).mean()))
            res[lg]["flag"].append(float(pred[m & (y == 0)].mean()))
            res[lg]["cal"].append(float(pred[te & ml & (y == 0)].mean()))
    out = {}
    tag = {"amharic": "Am", "oromo": "Or", "tigrinya": "Ti"}
    for lg, t_ in tag.items():
        r = res[lg]
        out[f"tgErrN{t_}"] = str(len(r["miss"]))
        out[f"tgMiss{t_}Min"], out[f"tgMiss{t_}Max"] = (str(round(100 * x)) for x in (min(r["miss"]), max(r["miss"])))
        out[f"tgFlag{t_}Min"], out[f"tgFlag{t_}Max"] = (str(round(100 * x)) for x in (min(r["flag"]), max(r["flag"])))
        out[f"tgMiss{t_}Med"] = str(round(100 * float(np.median(r["miss"]))))
        out[f"tgFlag{t_}Med"] = str(round(100 * float(np.median(r["flag"]))))
        out[f"tgCal{t_}Max"] = str(round(100 * max(r["cal"])))
    out["tgErrClassifiers"] = str(len({k.split("|")[0] for k in TH if k.split("|")[0] in NAME.values()}))
    return out, files


ALL = [telegram_combined, telegram_agreement, icb_validation, rq3_real, icb_examples, llm_compare, census, run2, implicit, where, cmcs_tags, models_app, robustness_checks, telegram_errors]
