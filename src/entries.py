# -*- coding: utf-8 -*-
"""Load post+comment "entries" from the cleaned level_4 corpus.

An entry is one post together with its comment thread:
    {source_folder, source_file, post, comments, n_comments}
where post/comments are normalized to {message_id, text_content, date}.

Sources per language folder (each post counted exactly once):
    - posts_without_comments/*.csv      -> lone posts (no comments)
    - posts_with_comments/json/*.json   -> post + comment threads

Shared by the curation pool builder (Phase 1) and the curator harness
(Phase 2).
"""

import os
import glob
import json

import pandas as pd

POST_FIELDS = ('message_id', 'text_content', 'date')


def _norm(d):
    """Normalize a raw post/comment dict to JSON-safe {message_id, text_content, date}."""
    mid = d.get('message_id')
    try:
        mid = None if mid is None or (isinstance(mid, float) and pd.isna(mid)) else int(mid)
    except (TypeError, ValueError):
        mid = None
    date = d.get('date')
    date = None if date is None or (isinstance(date, float) and pd.isna(date)) else str(date)
    txt = d.get('text_content')
    txt = '' if txt is None or (isinstance(txt, float) and pd.isna(txt)) else str(txt)
    out = {'uid': d.get('uid'), 'message_id': mid, 'text_content': txt, 'date': date}
    # Carry routing provenance through to the pools (used by Option-B pool
    # selection to decide whether to include relocated cross-language posts).
    for k in ('detected_language', 'relocated_from'):
        v = d.get(k)
        if v is not None and not (isinstance(v, float) and pd.isna(v)):
            out[k] = v
    return out


def _has_text(rec):
    return bool((rec.get('text_content') or '').strip())


def iter_entries(level4_root, lang_folder):
    """Yield post+comment entries for one language folder (deterministic order)."""
    base = os.path.join(level4_root, lang_folder)

    # Lone posts (no comments)
    for f in sorted(glob.glob(os.path.join(base, 'posts_without_comments', '*.csv'))):
        df = pd.read_csv(f)
        rows = df[df['type'] == 'message'] if 'type' in df.columns else df
        for _, row in rows.iterrows():
            post = _norm(row.to_dict())
            if not _has_text(post):
                continue
            yield {'source_folder': lang_folder, 'source_file': os.path.basename(f),
                   'post': post, 'comments': [], 'n_comments': 0}

    # Post + comment threads (from the structured JSON)
    for f in sorted(glob.glob(os.path.join(base, 'posts_with_comments', 'json', '*.json'))):
        with open(f, encoding='utf-8') as fh:
            data = json.load(fh)
        for item in data:
            post = _norm(item.get('post', {}) or {})
            if not _has_text(post):
                continue
            comments = [_norm(c) for c in (item.get('comments') or [])]
            comments = [c for c in comments if _has_text(c)]
            yield {'source_folder': lang_folder, 'source_file': os.path.basename(f),
                   'post': post, 'comments': comments, 'n_comments': len(comments)}
