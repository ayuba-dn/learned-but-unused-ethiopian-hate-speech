"""Rerun the paper's experiments on the current data release (data/RELEASE.json, written by pull.py).

Every step reads the CURRENT dataset snapshots and writes only under results/<release>/:
  out/            repr_probe outputs (RP_OUT_DIR): results.json, embeddings, controls, head retraining
  exp2..exp5/     frozen-feature experiments (RP_EXP_DIR = results/<release>)
  error_scope/    real-post transfer (ES_OUT_DIR)
  figs/           figures (PAPER_FIGS)
All four locations are always set, so no step can fall back to the old folders and overwrite old results,
and every cache starts empty for a new release.

results/<release>/RUN_MANIFEST.json records each step's status, command, outputs and time. A step that
already finished ok for this release is skipped (resume after a crash); --force reruns it.

Usage: .venv/bin/python paper_pipeline/run_paper.py [--force] [--with-exp3] [step ...]
       .venv/bin/python paper_pipeline/run_paper.py --list
"""
import datetime as dt, json, os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HERE, PY, RESULTS, ROOT, DATA as DATA_ROOT, current, release  # noqa: E402

RP = os.path.join(ROOT, "experiments", "studies", "repr_probe")
ES = os.path.join(ROOT, "experiments", "studies", "error_scope")
ICB = os.path.join(ROOT, "experiments", "studies", "fp_icb")
CEN = os.path.join(ROOT, "experiments", "studies", "census")
CB = os.path.join(ROOT, "experiments", "studies", "collection_bias")
R2 = os.path.join(ROOT, "experiments", "studies", "run2")
RC = os.path.join(ROOT, "experiments", "studies", "robustness_checks")
RID = release()["release"]
RES = os.path.join(RESULTS, RID)
FROZEN = ["afro-xlmr-base", "AfroXLMR-Social"]                       # frozen-feature experiments (exp2-5)
TRANSFER = ["AfroXLMR-Social", "afro-xlmr-base", "mbert", "textdetox-xlmr-large"]   # real-post transfer

# (name, cwd, argv, extra env, expected outputs relative to RES)
STEPS = [
    # --- RQ2: probe vs head ---
    ("probe_head", RP, ["run.py"], {}, ["out/results.json"]),
    ("roster", RP, ["run_roster.py"], {}, []),
    ("external", RP, ["cmcs_external.py"], {}, ["out/cmcs_external.json"]),
    ("controls", RP, ["probe_controls.py"], {}, ["out/probe_controls.json"]),
    ("selectivity", RP, ["selectivity_tests.py"], {}, ["out/selectivity_tests.json"]),
    ("random_encoder", RP, ["random_encoder_control.py"], {}, ["out/random_encoder_control.json"]),
    # --- RQ3: head retraining on frozen features ---
    ("exp2_features", RP, ["exp2_features.py"] + FROZEN, {}, []),
    ("exp2_run", RP, ["exp2_run.py"] + FROZEN, {}, [f"exp2/results_{s}.json" for s in FROZEN]),
    ("exp2_analyze", RP, ["exp2_analyze.py"] + FROZEN, {}, [f"exp2/analysis_{s}.json" for s in FROZEN]),
] + [
    (f"joint_preserve_{s}", RP, ["joint_preserve.py", s, "30"], {}, ["out/joint_preserve.json"]) for s in FROZEN
] + [
    ("extend_joint_fix", RP, ["extend_joint_fix.py"], {}, ["out/extend_joint_fix.json"]),
    ("exp3", RP, ["exp3_run.py", "afro-xlmr-base"], {}, []),                 # opt-in: --with-exp3
    ("exp3_analyze", RP, ["exp3_analyze.py"], {}, []),
    # --- unseen words / families ---
    ("exp4_run", RP, ["exp4_run.py"] + FROZEN, {}, [f"exp4/results_{s}.json" for s in FROZEN]),
    ("exp4_analyze", RP, ["exp4_analyze.py"] + FROZEN, {}, [f"exp4/analysis_{s}.json" for s in FROZEN]),
    ("exp4_floors", RP, ["exp4_floors.py"] + FROZEN, {"N_PERM": "2000"}, []),
    # --- boundary rotation, CKA ---
    ("exp5_decision", RP, ["exp5_decision.py"] + FROZEN, {}, [f"exp5/decision_{s}.json" for s in FROZEN]),
    ("exp5_reference", RP, ["exp5_reference.py"] + FROZEN, {}, [f"exp5/reference_{s}.json" for s in FROZEN]),
    ("exp5_repr", RP, ["exp5_repr.py"] + FROZEN, {}, [f"exp5/repr_{s}.json" for s in FROZEN]),
    # --- transfer to real posts ---
    ("icb_eval", ICB, ["icb_eval.py"], {}, ["icb/predictions.csv"]),
    ("icb_implicit", ICB, ["icb_implicit.py"], {}, ["out/icb_implicit.json"]),
    ("icb_texts", HERE, ["make_icb_texts.py"], {}, ["error_scope/texts_icb.parquet"]),
    ("build_texts", ES, ["build_texts.py"], {}, ["error_scope/texts.parquet"]),
    ("build_texts_pre", ES, ["build_texts.py", "pre"], {}, ["error_scope/texts_pre.parquet"]),
    ("encode", ES, ["encode.py"] + TRANSFER, {}, [f"error_scope/enc/{s}/feats.npy" for s in TRANSFER]),
    ("encode_pre", ES, ["encode.py", "--pre"] + TRANSFER, {}, []),
    ("encode_icb", ES, ["encode.py", "--icb"] + TRANSFER, {}, []),
] + [
    (f"heads_{s}", ES, ["heads.py", s], {}, [f"error_scope/enc/{s}/heads.json"]) for s in TRANSFER
] + [
    (f"real_repair_{s}", ES, ["real_repair.py", s, "0.2"], {}, []) for s in TRANSFER
] + [
    (f"combined_{s}", ES, ["combined.py", s, "0.2"], {}, [f"error_scope/enc/{s}/combined.json"]) for s in TRANSFER
] + [
    (f"cmcs_paired_{s}", ES, ["cmcs_paired.py", s, "0.2"], {}, [f"error_scope/enc/{s}/cmcs_paired.json"])
    for s in TRANSFER
] + [
    (f"panel_sensitivity_{s}", ES, ["panel_sensitivity.py", s], {}, []) for s in FROZEN
] + [
    ("analyze_free", ES, ["analyze_free.py"], {}, ["error_scope/results_free.json"]),
    # --- collect ---
    # --- additional analyses ---
    ("telegram_rq1", ES, ["telegram_rq1.py"], {}, ["error_scope/telegram_rq1.json"]),
    ("exp2_seeds", RP, ["exp2_seeds.py"] + FROZEN, {}, [f"exp2/seeds_summary_{s}.json" for s in FROZEN]),
    ("joint_fix_seeds", RP, ["extend_joint_fix.py"], {"JOINT_SEEDS": "42,1,7"}, ["out/extend_joint_fix.json"]),
    ("icb_probe_head", ICB, ["icb_balanced_metrics.py", "--nested"], {}, ["out/icb_balanced_metrics.json"]),
] + [
    # --- RQ3 on real posts ---
    (f"slice_eval_{s}", ES, ["slice_eval.py", s, "0.2"], {}, [f"error_scope/enc/{s}/slice_eval.json"]) for s in TRANSFER
] + [
    (f"repair2_{s}", ES, ["repair2.py", s], {}, [f"error_scope/enc/{s}/repair2.json"]) for s in TRANSFER
] + [
    (f"repair2_heldout_{s}", ES, ["repair2_heldout.py", s], {}, [f"error_scope/enc/{s}/repair2_heldout.json"])
    for s in TRANSFER
] + [
    # --- Section 5.1 production census (published labels only) ---
    ("census_encode", CEN, ["encode_census.py"], {}, ["census/texts.parquet", "census/scores/AfroXLMR-Social.npz"]),
    ("census", CEN, ["census.py"], {}, ["census/census.json"]),
    ("census_indomain", CEN, ["census_indomain.py"], {}, ["census/census_indomain.json"]),
    ("census_groups", CEN, ["census_groups.py"], {}, ["census/census_groups.json"]),
    ("census_icb", CEN, ["census_icb.py"], {}, ["census/census_icb.json"]),
    ("census_fig", CEN, ["fig_census.py"], {}, ["figs/fig_census.pdf"]),
    ("census_cmcs", CEN, ["census_cmcs.py"], {}, ["census/census_cmcs.json", "census/census_cmcs_scores.json"]),
    ("gap_ci", RP, ["gap_ci.py"], {}, ["out/gap_ci.json"]),  # 5.3: probe vs head AUC with bootstrap CIs
    # --- Sections 5.2 (keyword lists, E1) and 5.4 (Run 2, calibration) ---
    ("lexicons", CB, ["build_lexicons.py"], {}, ["collection_bias/lexicons.json"]),
    ("e1_reach", CB, ["e1_lexicon_reach.py"], {}, ["collection_bias/e1.json"]),
    ("e1_length", CB, ["e1_length_matched.py"], {}, ["collection_bias/e1_length.json"]),
] + [
    (f"run2_{s}", R2, ["run2.py", s], {}, [f"run2/{s}.json"]) for s in TRANSFER
] + [
    ("run2_summary", R2, ["summarize.py"], {}, ["run2/summary.json"]),
    ("run2_calibrate", R2, ["calibrate.py"], {}, ["run2/calibration.json"]),
    ("run2_matched_ci", R2, ["matched_ci.py"], {}, ["run2/matched_ci.json"]),
    ("run2_fig", R2, ["fig_fix.py"], {}, ["figs/fig_fix.pdf"]),
    # --- review checks ---
] + [
    (f"check_{n}", RC, [f"{n}.py"], {"CHECKS_OUT": os.path.join(RES, "robustness_checks")}, [f"robustness_checks/{n}.json"])
    for n in ("checks_census", "check_native_split", "check_calibration_draws", "check_cmcs_artefacts",
              "check_afrihate_probe", "check_native_retrain", "check_probe_training_data", "check_author_gap")
] + [
    ("summary", HERE, ["summarize.py"], {}, ["summary.json"]),
]
OPT_IN = {"exp3", "exp3_analyze"}


def env_for(extra):
    e = dict(os.environ, PAPER_RESULTS=RES,
             RP_DATA_DIR=os.path.join(DATA_ROOT, "cmcs", current("cmcs")),
             RP_OUT_DIR=os.path.join(RES, "out"), RP_EXP_DIR=RES,
             ES_OUT_DIR=os.path.join(RES, "error_scope"), PAPER_FIGS=os.path.join(RES, "figs"),
             PUBLIC_ROWS=os.path.join(DATA_ROOT, "public", current("public"), "rows.json"),
             ICB_IN=os.path.join(DATA_ROOT, "icb", current("icb"), "icb.json"), ICB_PRED_DIR=os.path.join(RES, "icb"))
    for k in ("RP_OUT_DIR", "ES_OUT_DIR", "PAPER_FIGS"):
        os.makedirs(e[k], exist_ok=True)
    e.update(extra)
    return e


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force, with3 = "--force" in sys.argv, "--with-exp3" in sys.argv
    names = [s[0] for s in STEPS]
    if "--list" in sys.argv:
        print("\n".join(f"{n}{' (opt-in)' if n in OPT_IN else ''}" for n in names))
        return 0
    bad = [a for a in args if a not in names]
    if bad:
        sys.exit(f"unknown step(s): {bad}; see --list")
    want = args or [n for n in names if with3 or n not in OPT_IN]
    os.makedirs(RES, exist_ok=True)
    subprocess.call([PY, os.path.join(HERE, "env_snapshot.py"), os.path.join(RES, "ENVIRONMENT.json")])
    mp = os.path.join(RES, "RUN_MANIFEST.json")
    man = json.load(open(mp)) if os.path.exists(mp) else {"release": release(), "steps": []}
    done = {s["name"]: s for s in man["steps"]}
    for name, cwd, argv, extra, outs in STEPS:
        if name not in want:
            continue
        if not force and not args and done.get(name, {}).get("status") == "ok":
            print(f"[{RID}] {name}: already ok, skipped")
            continue
        log = os.path.join(RES, "logs", f"{name}.log")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        t0 = time.time()
        print(f"[{RID}] {name} ...", flush=True)
        rc = subprocess.call([PY] + argv, cwd=cwd, env=env_for(extra),
                             stdout=open(log, "w"), stderr=subprocess.STDOUT)
        ok = rc == 0 and all(os.path.exists(os.path.join(RES, o)) for o in outs)
        done[name] = {"name": name, "status": "ok" if ok else f"failed (rc={rc})", "cmd": " ".join(argv),
                      "outputs": outs, "seconds": round(time.time() - t0), "log": os.path.relpath(log, RES),
                      "finished": dt.datetime.now().isoformat(timespec="seconds")}
        man["steps"] = [done[n] for n in names if n in done]
        json.dump(man, open(mp, "w"), indent=1)
        print(f"  {done[name]['status']} in {done[name]['seconds']}s", flush=True)
        if not ok:
            print(f"  see {log}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
