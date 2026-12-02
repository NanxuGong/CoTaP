"""Development questions and image clusters: which pool images may enter the training, validation and gate questions.

The development questions are a fixed set drawn once from the split-E rows of the pool; their images, and every E image that shares a ``split_group`` or a ``patient_id`` with
one of them (their siblings), never enter a question set that is built or trained on.  ``exclude_rows`` drops those images from the pool rows, ``assert_disjoint`` checks
finished questions, and ``cluster_ids`` groups the remaining images into clusters linked by a shared patient or split group, so that one patient never lies on both sides of
a split.  The pool and the development questions are inputs (``cotap.utils.POOL`` and ``DEV_QUESTIONS``); the sibling lookup silently falls back to the development images
alone when no pool is readable.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

from cotap.utils import DEV_QUESTIONS, POOL


class DataPermissionError(RuntimeError):
    """A question set contains data it must not contain."""


def image_ids(path: Optional[str] = None) -> Set[str]:
    """Image ids of the development questions (empty set when the file does not exist)."""
    p = Path(path or DEV_QUESTIONS)
    if not p.exists():
        return set()
    return {json.loads(l)["image_id"] for l in open(p, encoding="utf-8") if l.strip()}


def _key(v: Any) -> Optional[str]:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    t = str(v).strip()
    return t if t and t.lower() not in ("nan", "none") else None


_POOL_CACHE: Dict[Any, List[Dict[str, Any]]] = {}


def _pool_e_rows(pool: Optional[str]) -> List[Dict[str, Any]]:
    """image_id / split_group / patient_id / split of the pool rows (cached per file and mtime); [] when no pool can be read."""
    pool = pool or POOL
    try:
        key = (pool, os.stat(pool).st_mtime_ns)
    except OSError:
        return []
    if key not in _POOL_CACHE:
        try:
            import pandas as pd

            df = pd.read_parquet(pool, columns=["image_id", "split_group", "patient_id", "split"])
            _POOL_CACHE.clear()
            _POOL_CACHE[key] = [dict(r) for r in df.to_dict("records")]
        except Exception:
            return []
    return _POOL_CACHE[key]


def sibling_ids(dev_images: Iterable[str], rows: Sequence[Mapping[str, Any]]) -> Set[str]:
    """Ids of the E rows that share a split_group or a patient_id with one of ``dev_images`` (the dev images themselves excluded)."""
    dev = set(dev_images)
    e_rows = [r for r in rows if r.get("split") == "E"]
    groups = {_key(r.get("split_group")) for r in e_rows if r["image_id"] in dev} - {None}
    pats = {_key(r.get("patient_id")) for r in e_rows if r["image_id"] in dev} - {None}
    return {r["image_id"] for r in e_rows if r["image_id"] not in dev
            and (_key(r.get("split_group")) in groups or _key(r.get("patient_id")) in pats)}


def excluded_image_ids(path: Optional[str] = None, pool: Optional[str] = None) -> Set[str]:
    """Development images plus every E image sharing a split_group or patient_id with one of them.  Without a readable pool only the development images are returned."""
    dev = image_ids(path)
    if not dev:
        return set()
    return dev | sibling_ids(dev, _pool_e_rows(pool))


def exclude_rows(rows: Iterable[Mapping[str, Any]], path: Optional[str] = None, pool: Optional[str] = None) -> List[Mapping[str, Any]]:
    """The pool rows without the development images and their siblings."""
    ids = excluded_image_ids(path, pool)
    return [r for r in rows if r["image_id"] not in ids] if ids else list(rows)


def assert_disjoint(questions: Iterable[Mapping[str, Any]], who: str, path: Optional[str] = None, siblings: bool = False,
                    pool: Optional[str] = None) -> None:
    """Refuse questions on development images (``siblings=True``: also on their split_group / patient siblings)."""
    ids = excluded_image_ids(path, pool) if siblings else image_ids(path)
    bad = sorted({q["image_id"] for q in questions if q.get("image_id") in ids})
    if bad:
        raise DataPermissionError(f"{who}: {len(bad)} question images belong to the development set (e.g. {bad[:3]}); it never feeds training or evaluation questions")


def assert_records_E(records: Iterable[Mapping[str, Any]], who: str = "questions") -> int:
    """Every record must be a training-side (split E) question: no other split, and no internal-test qid (S_... / V_...).  Returns the number of records."""
    n = 0
    for r in records:
        q = str(r.get("qid", ""))
        sp = r.get("split")
        if sp not in (None, "E"):
            raise DataPermissionError(f"{who}: record {q} has split {sp!r}")
        if q.startswith(("S_", "V_")):
            raise DataPermissionError(f"{who}: record {q} looks like an internal-test question")
        n += 1
    return n


def _union_find(rows: Sequence[Mapping[str, Any]]):
    par: Dict[Any, Any] = {}

    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for r in rows:
        a = ("i", r["image_id"])
        find(a)
        for kind, v in (("g", _key(r.get("split_group"))), ("p", _key(r.get("patient_id")))):
            if v is not None:
                par[find(a)] = find((kind, v))
    return find


def cluster_ids(rows: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    """image_id -> cluster id (``c:<smallest image_id of the component>``): images linked by a shared split_group or patient_id share a cluster."""
    find = _union_find(rows)
    members: Dict[Any, List[str]] = {}
    for r in rows:
        members.setdefault(find(("i", r["image_id"])), []).append(str(r["image_id"]))
    return {i: "c:" + min(m) for m in members.values() for i in m}
