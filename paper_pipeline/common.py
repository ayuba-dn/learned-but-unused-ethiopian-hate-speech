"""Shared helpers for the paper pipeline: paths, read-only app access, versioned snapshots.

Layout
  data/<dataset>/<version>/      frozen snapshot (files + manifest.json); never edited after writing
  data/<dataset>/CURRENT         the version experiments use
  data/RELEASE.json              CURRENT version of every dataset, with one combined release id
  results/<release id>/          experiment outputs for that release
"""
import datetime as dt, hashlib, json, os, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
PAPER = os.environ.get("PAPER_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper"))
APP = os.environ.get("APP_DIR", "")
PY = os.path.join(ROOT, ".venv", "bin", "python")


# ---------- app (read-only; the key comes from the app's .env and is never printed) ----------
def _cred():
    env = dict(l.strip().split("=", 1) for l in open(os.path.join(APP, ".env")) if "=" in l and not l.startswith("#"))
    return (env.get("SUPABASE_URL") or env.get("VITE_SUPABASE_URL")).strip('"'), env["SUPABASE_SERVICE_ROLE_KEY"].strip('"')


def app_get(path):
    url, key = _cred()
    out, off = [], 0
    while True:
        req = urllib.request.Request(f"{url}/rest/v1/{path}", headers={
            "apikey": key, "Authorization": f"Bearer {key}", "Range": f"{off}-{off + 999}"})
        batch = json.load(urllib.request.urlopen(req))
        out += batch
        if len(batch) < 1000:
            return out
        off += 1000


def app_in(table, select, col, ids, extra=""):
    """GET with col=in.(ids), chunked to keep URLs short."""
    ids, out = sorted(set(i for i in ids if i)), []
    for k in range(0, len(ids), 150):
        out += app_get(f"{table}?select={select}&{col}=in.({','.join(ids[k:k + 150])}){extra}")
    return out


def pseudo(person_id):
    """Stable pseudonym for an annotator/reviewer id. Snapshots never store raw account ids."""
    return None if not person_id else "p_" + hashlib.sha256(("ecaf-paper:" + person_id).encode()).hexdigest()[:10]


# ---------- versioned snapshots ----------
def _sha(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def current(name):
    p = os.path.join(DATA, name, "CURRENT")
    return open(p).read().strip() if os.path.exists(p) else None


def freeze(name, files, meta, make_current=True):
    """files: {filename: json-serialisable object}. Same content -> same version (no new folder).
    Returns (version, changed)."""
    sha = _sha(files)
    base = os.path.join(DATA, name)
    os.makedirs(base, exist_ok=True)
    version = None
    for v in sorted(os.listdir(base)):
        m = os.path.join(base, v, "manifest.json")
        if os.path.exists(m) and json.load(open(m))["sha256"] == sha:
            version = v
    changed = version is None
    if changed:
        version = f"{name}-{dt.date.today():%Y%m%d}-{sha[:8]}"
        d = os.path.join(base, version)
        os.makedirs(d, exist_ok=True)
        for fn, obj in files.items():
            with open(os.path.join(d, fn), "w", encoding="utf-8") as f:
                json.dump(obj, f, ensure_ascii=False, indent=1)
        manifest = dict(dataset=name, version=version, sha256=sha, files=sorted(files),
                        created=dt.datetime.now().isoformat(timespec="seconds"), **meta)
        json.dump(manifest, open(os.path.join(d, "manifest.json"), "w"), indent=1, ensure_ascii=False)
    else:  # same data: keep the version, but refresh derived counts if the summary logic changed
        mp = os.path.join(base, version, "manifest.json")
        old = json.load(open(mp))
        new = dict(old, **meta)
        if new != old:
            new["meta_updated"] = dt.datetime.now().isoformat(timespec="seconds")
            json.dump(new, open(mp, "w"), indent=1, ensure_ascii=False)
    if make_current:
        open(os.path.join(base, "CURRENT"), "w").write(version + "\n")
    return version, changed


def manifest(name, version=None):
    version = version or current(name)
    return json.load(open(os.path.join(DATA, name, version, "manifest.json")))


def path(name, filename, version=None):
    return os.path.join(DATA, name, version or current(name), filename)


def write_release():
    """Combine the CURRENT version of every dataset into one release id (results are keyed by it)."""
    names = sorted(n for n in os.listdir(DATA) if os.path.isdir(os.path.join(DATA, n)) and current(n))
    versions = {n: current(n) for n in names}
    rid = f"release-{_sha(versions)[:8]}"
    rel = dict(release=rid, datasets=versions, written=dt.datetime.now().isoformat(timespec="seconds"))
    json.dump(rel, open(os.path.join(DATA, "RELEASE.json"), "w"), indent=1)
    return rel


def release():
    return json.load(open(os.path.join(DATA, "RELEASE.json")))
