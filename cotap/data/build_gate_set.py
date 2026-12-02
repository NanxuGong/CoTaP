"""Gate set: the validation questions with which the tool library is gated during training (1500 questions, up to 150 per question type).

The tool-update gate answers these questions with the previous and the candidate library and compares them per type.  The set is built from the images of the six question-set
sources (DDR, OCTDL, JSIEC, ODIR, RFMiD, TOP) that the question set itself never used:
  * images: the pool's split-E rows of the six sources, excluding the development images and their siblings (``splits.exclude_rows``, as in ``build_questions``), excluding every image used
    by a file of the question set (train, val, internal_test, val_ood and the two external test files; matched by image id, file path, sha256 or pHash distance <= PHASH_NEAR),
    excluding every image that shares a patient_id or a split_group with such an image (and, transitively, every image in their cluster);
  * questions: the same 10 types and the same builders and styles as the question set (``question_gen.generate``, ``build_questions.class_order`` / ``n_options``); T4 from DDR only,
    each image first once (style alternating funbench / omni), then again with the other style while the 150 are not full;
  * up to N_PER_TYPE = 150 questions per type, fewer when the images run out (the counts are reported); one question per image within a type and style; answer classes
    round-robin for T1 / T4 / T5; the position of the correct option cycles as in the question set;
  * every question has a full tool-cache entry (``ToolCache.entry(image_id, path)``): uncovered images are dropped before the questions are chosen and counted;
  * qids ``GATE_<family>_<modality>_<n>``; ``gate_splits.json`` beside the questions holds the counts per type x source x answer, every exclusion count and the checks.
  * extra images (``--extra rows.parquet``): images of the raw datasets of the six sources that the pool never took, as pool-format rows (same label rules) whose tool-cache entries
    were built and whose near-duplicate audit against the other sets was passed.  They go through the same exclusion rules and checks as the pool rows; a row's ``gate_types``
    keeps one image from feeding several types.  The pool leftovers and the extra images are drawn together.
Seed 1, deterministic.   Usage:  python -m cotap.data.build_gate_set <out_dir> [--question-set <dir>] [--extra <rows.parquet>] [--extra-info a.json,b.json] [--cache-roots a,b] [--no-cache-check]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from cotap.data import build_questions as BQ
from cotap.data import splits
from cotap.data import question_gen as mq
from cotap.utils import DATA_ROOT, read_jsonl

POOL, DEV_QUESTIONS, SOURCES, TYPES, BALANCED = BQ.POOL, BQ.DEV_QUESTIONS, BQ.SOURCES, BQ.TYPES, BQ.BALANCED
SEED = 1
N_PER_TYPE = 150
PHASH_NEAR = 2                      # pHash Hamming distance up to which two images count as the same image
SET_FILES = ("train", "val", "internal_test", "val_ood", "test_external_funbench", "test_external_omni")


# --------------------------------------------------------------------------- helpers
def sha256_file(path: str) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def phash_file(path: str) -> str:
    """imagehash.phash(Image.open(path).convert("L")) with the default hash_size 8 / highfreq_factor 4 (grey -> 32x32 LANCZOS -> 2-D DCT -> top-left 8x8 > median -> 16 hex
    digits): the pHash that the pool rows carry.  Re-implemented without the imagehash package; the builder's self-check verifies it against the stored pHash of real images.  Raises on an unreadable / undecodable file."""
    import numpy as np
    from PIL import Image
    from scipy.fftpack import dct

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as im:
        im.load()
        if im.mode not in ("L", "RGB"):
            im = im.convert("RGB")
        g = im.convert("L").resize((32, 32), Image.LANCZOS)
    px = np.asarray(g, dtype=float)
    low = dct(dct(px, axis=0), axis=1)[:8, :8]
    bits = (low > np.median(low)).flatten()
    return "{:0>16x}".format(int("".join("1" if b else "0" for b in bits), 2))


def file_identity(path: str) -> Tuple[str, str]:
    """(sha256, pHash hex) of an image file; raises OSError / ValueError when it cannot be read (the build fails closed)."""
    sha = sha256_file(path)
    if sha is None:
        raise OSError(f"gate set: cannot read {path}")
    try:
        return sha, phash_file(path)
    except Exception as e:                                                              # noqa: BLE001 -- any decode failure is fatal
        raise ValueError(f"gate set: cannot compute the pHash of {path}: {e}") from e


def _key(v: Any) -> Optional[str]:
    return splits._key(v)


def _hex(v: Any) -> Optional[int]:
    try:
        return int(str(v), 16)
    except (TypeError, ValueError):
        return None


def type_name(t: Tuple[str, str]) -> str:
    return f"{t[0]} {t[1]}"


def load_extra(path: str) -> List[Dict[str, Any]]:
    """the extra gate rows (``path`` = the image on THIS host) as plain dicts, buckets / families / vocab / gate_types as lists."""
    import pandas as pd

    rows = [dict(r) for r in pd.read_parquet(path).to_dict("records")]
    for r in rows:
        for k in ("buckets", "families", "vocab", "gate_types"):
            r[k] = list(r[k])
    return rows


def eligible_for(r: Mapping[str, Any], t: Tuple[str, str]) -> bool:
    """modality + family of the type, and the row's own ``gate_types`` restriction (extra rows only)."""
    return (r["modality"] == t[1] and t[0] in {f for b in r["buckets"] for f in mq.BUCKET_FAMILIES[b]}
            and ("gate_types" not in r or r["gate_types"] is None or type_name(t) in r["gate_types"]))


def phash_selfcheck(rows: Sequence[Mapping[str, Any]], n: int = 60, seed: int = SEED) -> Dict[str, Any]:
    """phash_file reproduces the stored pHash on a seeded sample of image files that exist on this host; raises when a sampled hash is more than 1 bit off."""
    rng = random.Random(f"{seed}-phash-selfcheck")
    have = [r for r in rows if _key(r.get("phash")) and r.get("path") and os.path.exists(str(r["path"]))]
    sample = rng.sample(have, min(n, len(have)))
    d = [bin(int(phash_file(str(r["path"])), 16) ^ int(str(r["phash"]), 16)).count("1") for r in sample]
    if any(x > 1 for x in d):
        raise ValueError(f"gate set: phash_file disagrees with the stored pHash (distances {sorted(d)[-5:]})")
    return {"sampled": len(d), "identical": sum(x == 0 for x in d), "one_bit_off": sum(x == 1 for x in d)}


# --------------------------------------------------------------------------- what the question set uses
def used_images(files: Mapping[str, Sequence[Mapping[str, Any]]], pool_rows: Sequence[Mapping[str, Any]],
                file_ident: Callable[[str], Tuple[str, str]] = file_identity) -> Dict[str, Any]:
    """the identity of every image of the question-set files: image ids, file paths, sha256, pHash, patient ids and split groups.  Rows with a pool image id take sha256 / pHash /
    patient / group from the pool (all splits, so internal_test's S / V images count); rows without one (the external tests: ``local_path``) get sha256 AND pHash computed from the file; a
    file that cannot be read or hashed raises (fail closed).  A pool row without a stored sha256 / pHash is hashed from its file the same way."""
    by_id = {str(r["image_id"]): r for r in pool_rows}
    u: Dict[str, Any] = {"ids": set(), "paths": set(), "sha": set(), "phash": set(), "patients": set(), "groups": set(), "files_hashed": 0, "per_file": {}}
    ident_cache: Dict[str, Tuple[str, str]] = {}
    outside = sorted({str(q.get("path") or q.get("local_path")) for rows in files.values() for q in rows
                      if not (q.get("image_id") and str(q["image_id"]) in by_id) and (q.get("path") or q.get("local_path"))})
    if outside:                                                                       # the external-test files: hashed in parallel, any failure raises
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(16) as ex:
            for pth, res in zip(outside, ex.map(file_ident, outside)):
                ident_cache[pth] = res

    def ident(path: str) -> Tuple[str, str]:
        if path not in ident_cache:
            ident_cache[path] = file_ident(path)
        return ident_cache[path]

    for name, rows in files.items():
        ids, n_files = set(), set()
        for q in rows:
            path = q.get("path") or q.get("local_path")
            if path:
                u["paths"].add(str(path))
            pr = by_id.get(str(q["image_id"])) if q.get("image_id") else None
            if pr is not None:
                ids.add(str(q["image_id"]))
                u["ids"].add(str(q["image_id"]))
                if not (_key(pr.get("sha256")) and _key(pr.get("phash"))) and (pr.get("path") or path):
                    sha_, ph_ = ident(str(pr.get("path") or path))
                    u["sha"].add(sha_)
                    u["phash"].add(ph_)
                for fld, key in (("sha256", "sha"), ("phash", "phash")):
                    if _key(pr.get(fld)):
                        u[key].add(str(pr[fld]))
                if pr.get("path"):
                    u["paths"].add(str(pr["path"]))
                for fld, key in (("patient_id", "patients"), ("split_group", "groups")):
                    if _key(pr.get(fld)):
                        u[key].add(_key(pr[fld]))
            else:
                if not path:
                    raise ValueError(f"gate set: a {name} question ({q.get('qid')}) has neither a pool image nor a file path")
                sha_, ph_ = ident(str(path))
                u["sha"].add(sha_)
                u["phash"].add(ph_)
                n_files.add(str(path))
                if q.get("image_id"):
                    u["ids"].add(str(q["image_id"]))
        u["per_file"][name] = {"questions": len(rows), "images_in_pool": len(ids), "files_outside_pool_hashed_sha256_and_phash": len(n_files)}
        u["files_hashed"] += len(n_files)
    u["phash_ints"] = sorted({_hex(h) for h in u["phash"]} - {None})
    return u


def exclude_used(rows: Sequence[Mapping[str, Any]], used: Mapping[str, Any], cluster_of: Mapping[str, str]) -> Tuple[List[Mapping[str, Any]], Dict[str, int]]:
    """drop the candidate rows that the question set uses or that sit next to its images.  Counted in this order (a row is counted once, at the first rule that removes it):
    same_image (image id / file path / sha256), near_duplicate_phash (pHash distance <= PHASH_NEAR; ``..._exact`` of them with distance 0), shares_patient_or_group (patient_id or
    split_group of a question-set image), shares_cluster (linked to a question-set image only through a chain of shared patients / groups)."""
    ph = used["phash_ints"]
    used_clusters = {cluster_of[i] for i in used["ids"] if i in cluster_of}
    out, c = [], collections.Counter()
    for r in rows:
        iid = str(r["image_id"])
        if iid in used["ids"] or str(r.get("path")) in used["paths"] or (_key(r.get("sha256")) and str(r["sha256"]) in used["sha"]):
            c["same_image"] += 1
            continue
        h = _hex(r.get("phash")) if _key(r.get("phash")) else None
        if h is not None:
            d = min((bin(h ^ x).count("1") for x in ph), default=99)
            if d <= PHASH_NEAR:
                c["near_duplicate_phash"] += 1
                c["near_duplicate_phash_exact"] += int(d == 0)
                continue
        if (_key(r.get("patient_id")) in used["patients"] and _key(r.get("patient_id"))) or (_key(r.get("split_group")) in used["groups"] and _key(r.get("split_group"))):
            c["shares_patient_or_group"] += 1
            continue
        if cluster_of.get(iid) in used_clusters:
            c["shares_cluster"] += 1
            continue
        out.append(r)
    return out, dict(c)


# --------------------------------------------------------------------------- choosing the questions
def pick(cand: Mapping[Tuple[str, str], Sequence[Mapping[str, Any]]], n: int = N_PER_TYPE, seed: int = SEED) -> List[Tuple[Mapping[str, Any], str, Optional[str]]]:
    """[(row, family, style)] per type in TYPES order (the training choice of ``build_questions``: class round-robin for the balanced families, T4 = every DDR image once with alternating
    styles, then once more with the other style), at most ``n`` per type."""
    rng = random.Random(f"{seed}-gate-pick")
    picked: List[Tuple[Mapping[str, Any], str, Optional[str]]] = []
    for t in TYPES:
        order = BQ.class_order(list(cand[t]), t[0], rng)
        if t[0] == "T4":
            first = [(r, "T4", ("funbench", "omni")[i % 2]) for i, r in enumerate(order)]
            second = [(r, "T4", "omni" if s == "funbench" else "funbench") for r, _, s in first]
            picked += (first + second)[:n]
        else:
            picked += [(r, t[0], None) for r in order[:n]]
    return picked


def generate(picked: Sequence[Tuple[Mapping[str, Any], str, Optional[str]]], seed: int = SEED) -> List[Dict[str, Any]]:
    """the questions (``question_gen.generate``, correct positions cycling per (family, style, number of options) as in the question set), qids GATE_<family>_<modality>_<n>."""
    grng = random.Random(f"{seed}-gate-gen")
    cyc: collections.Counter = collections.Counter()
    k: collections.Counter = collections.Counter()
    out = []
    for r, f, style in picked:
        n_opt = BQ.n_options(r, f, style)
        pos = cyc[(f, style, n_opt)] % n_opt
        cyc[(f, style, n_opt)] += 1
        q = mq.generate(r, f, grng, style=style, correct_pos=pos)
        key = (f, r["modality"])
        q["qid"] = f"GATE_{f}_{r['modality']}_{k[key]:03d}"
        k[key] += 1
        q["split"] = "E"
        out.append(q)
    return out


def answer_of(q: Mapping[str, Any]) -> str:
    return "multi" if q.get("multi") else str(q["gt_text"])


def counts(qs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    tn = lambda q: f"{q['family']} {q['modality']}"                                      # noqa: E731
    types = sorted({tn(q) for q in qs})
    return {"n": len(qs), "images": len({q["image_id"] for q in qs}),
            "by_type": dict(sorted(collections.Counter(tn(q) for q in qs).items())),
            "by_type_source": dict(sorted(collections.Counter(f"{tn(q)} | {q['source']}" for q in qs).items())),
            "by_type_source_answer": {t: {s: dict(sorted(collections.Counter(answer_of(q) for q in qs if tn(q) == t and q["source"] == s).items()))
                                          for s in sorted({q["source"] for q in qs if tn(q) == t})} for t in types}}


# --------------------------------------------------------------------------- checks
def check(qs: Sequence[Mapping[str, Any]], used: Mapping[str, Any], pool_rows: Sequence[Mapping[str, Any]], cluster_of: Mapping[str, str],
          cache_entry: Optional[Callable[..., Any]], n: int = N_PER_TYPE, dev_path: Optional[str] = DEV_QUESTIONS, pool: Optional[str] = POOL) -> Dict[str, Any]:
    """the builder's own checks (raises on any violation) -> what was checked."""
    by_id = {str(r["image_id"]): r for r in pool_rows}
    bad = lambda what, xs: ValueError(f"gate set: {len(xs)} questions {what} (e.g. {sorted(xs)[:3]})")               # noqa: E731
    if len({q["qid"] for q in qs}) != len(qs):
        raise ValueError("gate set: duplicate qids")
    if {q["source"] for q in qs} - SOURCES:
        raise ValueError(f"gate set: sources outside the six: {sorted({q['source'] for q in qs} - SOURCES)}")
    per = collections.Counter(f"{q['family']} {q['modality']}" for q in qs)
    if set(per) - {type_name(t) for t in TYPES} or max(per.values(), default=0) > n:
        raise ValueError(f"gate set: types / sizes out of range: {dict(per)}")
    splits.assert_records_E(qs, "gate set")
    if dev_path:
        splits.assert_disjoint(qs, "gate set", path=dev_path, siblings=True, pool=pool)
    shared_id = {q["qid"] for q in qs if str(q["image_id"]) in used["ids"] or str(q["path"]) in used["paths"]}
    if shared_id:
        raise bad("share an image id / file with a question-set file", shared_id)
    shared_hash, shared_pat, shared_cl = set(), set(), set()
    used_clusters = {cluster_of[i] for i in used["ids"] if i in cluster_of}
    for q in qs:
        r = by_id.get(str(q["image_id"]))
        if r is None:
            raise ValueError(f"gate set: {q['qid']}: image {q['image_id']} is not in the pool")
        if (_key(r.get("sha256")) and str(r["sha256"]) in used["sha"]) or str(r.get("path")) in used["paths"]:
            shared_hash.add(q["qid"])
        h = _hex(r.get("phash")) if _key(r.get("phash")) else None
        if h is not None and any(bin(h ^ x).count("1") <= PHASH_NEAR for x in used["phash_ints"]):
            shared_hash.add(q["qid"])
        if (_key(r.get("patient_id")) in used["patients"] and _key(r.get("patient_id"))) or (_key(r.get("split_group")) in used["groups"] and _key(r.get("split_group"))):
            shared_pat.add(q["qid"])
        if cluster_of.get(str(q["image_id"])) in used_clusters:
            shared_cl.add(q["qid"])
    for what, xs in (("share a sha256 / pHash / file with a question-set image", shared_hash), ("share a patient / split group with a question-set image", shared_pat),
                     ("lie in a cluster of a question-set image", shared_cl)):
        if xs:
            raise bad(what, xs)
    miss = set()
    if cache_entry is not None:
        miss = {q["qid"] for q in qs if cache_entry(q["image_id"], q.get("path")) is None}
        if miss:
            raise bad("have no tool-cache entry", miss)
    dup = [k for k, v in collections.Counter((q["family"], q["modality"], q["image_id"], q.get("style")) for q in qs).items() if v > 1]
    if dup:
        raise ValueError(f"gate set: the same image twice in a type and style: {dup[:3]}")
    return {"sources_subset_of_six": True, "records_E": True, "dev_and_siblings_disjoint": bool(dev_path),
            "no_shared_image_id_or_path": True, "no_shared_sha256_or_phash": True, "no_shared_patient_or_group": True, "no_shared_cluster": True,
            "cache_complete": cache_entry is not None, "unique_qids": True,
            "hash_rules": {"sha256": "exact match of the gate image's sha256 with the sha256 of every question-set image (pool rows: stored sha256; external-test files: computed from the file)",
                           "phash": f"Hamming distance <= {PHASH_NEAR} between the gate image's pHash and the pHash of every question-set image (pool rows: stored pHash; external-test files "
                                    "computed from the file with ``phash_file`` = imagehash.phash)",
                           "unreadable_files": "any external-test file of the question set that cannot be read or hashed aborts the build (fail closed)"}}


# --------------------------------------------------------------------------- main
def build(out_dir: str, question_set: Optional[str] = None, n: int = N_PER_TYPE, cache_entry: Optional[Callable[..., Any]] = None, pool: str = POOL, dev_questions: str = DEV_QUESTIONS,
          extra: Optional[str] = None, extra_info: Sequence[str] = ()) -> Dict[str, Any]:
    import pandas as pd

    question_set = question_set or f"{DATA_ROOT}/datasets/questions"
    files = {name: read_jsonl(f"{question_set}/{name}.jsonl") for name in SET_FILES}
    pool_rows = [dict(r) for r in pd.read_parquet(pool).to_dict("records")]
    e_all = [r for r in mq.load_rows("E", pool_path=pool)]
    e_source_rows = [r for r in e_all if r["source"] in SOURCES]
    rows = splits.exclude_rows(e_all, path=dev_questions, pool=pool)
    cluster_of = splits.cluster_ids(rows)                    # as in ``build_questions``: all E rows after the development exclusion
    rows = [r for r in rows if r["source"] in SOURCES]
    n_after_dev = len(rows)
    extra_rows = load_extra(extra) if extra else []
    if extra_rows:
        clash = {r["image_id"] for r in extra_rows} & {r["image_id"] for r in pool_rows}
        if clash:
            raise ValueError(f"gate set: {len(clash)} extra images are pool images (e.g. {sorted(clash)[:3]})")
        cluster_of = splits.cluster_ids(rows + [r for r in extra_rows if r["source"] in SOURCES])          # patients / groups of the extra images join the clusters
        rows = rows + [r for r in extra_rows if r["source"] in SOURCES]
        pool_rows = pool_rows + extra_rows                                                           # identity lookups (sha256 / pHash / patient) of the checks
    extra_ids = {r["image_id"] for r in extra_rows}
    used = used_images(files, pool_rows)
    selfcheck = phash_selfcheck(pool_rows if not extra_rows else extra_rows + pool_rows[:200])
    free, excl = exclude_used(rows, used, cluster_of)
    n_free = len(free)
    drop_cache: Dict[str, int] = {}
    if cache_entry is not None:
        ok = [cache_entry(r["image_id"], r.get("path")) is not None for r in free]
        drop_cache = dict(sorted(collections.Counter(r["source"] for r, o in zip(free, ok) if not o).items()))
        free = [r for r, o in zip(free, ok) if o]
    cand = {t: [r for r in free if eligible_for(r, t)] for t in TYPES}
    qs = generate(pick(cand, n))
    checks = check(qs, used, pool_rows, cluster_of, cache_entry, n, dev_questions, pool)
    by_src = lambda rs: dict(sorted(collections.Counter(r["source"] for r in rs).items()))                       # noqa: E731
    info = {"recipe": {"pool": pool, "dev_questions": dev_questions, "question_set": question_set, "seed": SEED, "sources": sorted(SOURCES), "types": [type_name(t) for t in TYPES], "n_per_type": n,
                       "phash_near": PHASH_NEAR, "t4": "DDR only; every image once (styles alternating), then again with the other style (as the question set's training set)",
                       "cache_check": "ToolCache.entry(image_id, path)" if cache_entry is not None else "NOT CHECKED"},
            "images": {"E_rows_of_the_sources": len(e_source_rows), "after_dev_and_siblings": n_after_dev, "dev_and_siblings_removed": len(e_source_rows) - n_after_dev, "extra_rows_added": len(extra_rows),
                       "removed_by_question_set": excl, "free_after_exclusion": n_free,
                       "dropped_without_cache_entry": drop_cache, "usable": len(free), "usable_by_source": by_src(free),
                       "usable_by_type": {type_name(t): len(cand[t]) for t in TYPES}},
            "question_set_files": used["per_file"], "question_set_external_files_hashed": used["files_hashed"], "phash_selfcheck": selfcheck,
            "gate": counts(qs), "checks": checks}
    if extra:
        info["extra"] = {"rows_file": extra, "rows": len(extra_rows), "rows_by_source": by_src(extra_rows), "usable_extra": sum(r["image_id"] in extra_ids for r in free),
                         "questions_on_extra_images": sum(q["image_id"] in extra_ids for q in qs),
                         "by_type_extra_vs_pool": {t: {"extra": sum(1 for q in qs if f"{q['family']} {q['modality']}" == t and q["image_id"] in extra_ids),
                                                       "pool_leftover": sum(1 for q in qs if f"{q['family']} {q['modality']}" == t and q["image_id"] not in extra_ids)}
                                                   for t in sorted({f"{q['family']} {q['modality']}" for q in qs})},
                         "image_reuse_across_types": sum(v - 1 for v in collections.Counter(q["image_id"] for q in qs if q["family"] != "T4").values() if v > 1),
                         "construction": {os.path.basename(f): json.load(open(f)) for f in extra_info if f}}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "gate.jsonl", "w", encoding="utf-8") as fh:
        for q in qs:
            fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    with open(out / "gate_splits.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=1)
    print(json.dumps({"n": info["gate"]["n"], "images": info["gate"]["images"], "by_type": info["gate"]["by_type"], "images_info": info["images"]}, ensure_ascii=False, indent=1))
    return info


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--question-set", default=None)
    ap.add_argument("--n-per-type", type=int, default=N_PER_TYPE)
    ap.add_argument("--cache-roots", default="", help="comma-separated tool-output cache roots (default: the cache under COTAP_DATA)")
    ap.add_argument("--no-cache-check", action="store_true")
    ap.add_argument("--extra", default=None, help="extra gate rows (parquet; pool format, survivors of the audit and the cache build; the image paths must exist on this machine)")
    ap.add_argument("--extra-info", default="", help="comma-separated json files (funnel / audit / cache reports) copied into gate_splits.json")
    a = ap.parse_args(argv)
    entry = None
    if not a.no_cache_check:
        from cotap.env.agent_env import ToolCache

        cache = ToolCache([r for r in a.cache_roots.split(",") if r] or None)
        entry = cache.entry
    build(a.out_dir, a.question_set, a.n_per_type, entry, extra=a.extra, extra_info=[f for f in a.extra_info.split(",") if f])
    return 0


if __name__ == "__main__":
    sys.exit(main())
