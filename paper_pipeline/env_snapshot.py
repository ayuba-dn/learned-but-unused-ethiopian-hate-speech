"""Record the software and model versions a run used: Python, packages, hardware, and the exact Hugging Face
commit of every model in the local cache. run_paper.py writes it to results/<release>/ENVIRONMENT.json; this
script also writes paper_pipeline/requirements.lock (pip freeze) so the environment can be rebuilt.

Usage: .venv/bin/python paper_pipeline/env_snapshot.py [out.json]
"""
import json, os, platform, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
HF = os.path.expanduser(os.environ.get("HF_HOME", "~/.cache/huggingface") + "/hub")


def hf_revisions():
    """model id -> commit hash of refs/main for every model in the local HF cache."""
    out = {}
    if not os.path.isdir(HF):
        return out
    for d in sorted(os.listdir(HF)):
        if not d.startswith("models--"):
            continue
        ref = os.path.join(HF, d, "refs", "main")
        if os.path.exists(ref):
            out[d[len("models--"):].replace("--", "/")] = open(ref).read().strip()
    return out


def snapshot():
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    try:
        import torch
        dev = dict(torch=torch.__version__, mps=torch.backends.mps.is_available(), cuda=torch.cuda.is_available())
    except ImportError:
        dev = {}
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    mem = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
    git = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", HERE, "status", "--porcelain", "paper_pipeline"],
                                capture_output=True, text=True).stdout.strip())
    return dict(python=sys.version.split()[0], platform=platform.platform(), chip=chip,
                memory_gb=round(int(mem) / 2**30) if mem.isdigit() else None, device=dev,
                git_commit=git, pipeline_uncommitted_changes=dirty,
                packages=dict(l.split("==", 1) for l in freeze.splitlines() if "==" in l),
                hf_model_revisions=hf_revisions()), freeze


if __name__ == "__main__":
    snap, freeze = snapshot()
    open(os.path.join(HERE, "requirements.lock"), "w").write(freeze)
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "ENVIRONMENT.json")
    json.dump(snap, open(out, "w"), indent=1)
    print(f"python {snap['python']}, {snap['chip']}, {len(snap['packages'])} packages, "
          f"{len(snap['hf_model_revisions'])} cached models -> {out}")
