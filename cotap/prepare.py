"""Stage a run before training: freeze the question files and the gate set under ``<run>/data``, create the library store (``versions/v0000`` = the initial
library) and print the shell variables ``scripts/train.sh`` needs.

    eval "$(python -m cotap.prepare --config configs/cotap_qwen35_4b.yaml)"
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import shlex
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Tuple

from cotap.config import Config
from cotap.library.store import CURRENT_LABEL, LibraryStore
from cotap.utils import read_json, read_jsonl, sha256_file, write_json, write_jsonl

Question = Dict[str, Any]


def qtype(q: Mapping[str, Any]) -> Tuple[str, str]:
    """Question type: (family, modality)."""
    return str(q.get("family")), str(q.get("modality")).upper()


def type_counts(qs: Iterable[Question]) -> Dict[str, int]:
    return {f"{f}|{m}": c for (f, m), c in sorted(collections.Counter(qtype(q) for q in qs).items())}


def build_questions(cfg: Config) -> Dict[str, Any]:
    """Freeze the training order and the validation questions of ``cfg.question_set`` in ``<run>/data``.  The training order is ``steps * batch / len(train)``
    passes, each pass the whole train set in its own seeded order; pass k >= 2 gets fresh qids (the number grows by 10000 * (k - 1)) because a (qid, library
    label) may appear only once in the training rows.  Idempotent: an existing splits.json with the same recipe is kept, a different recipe is an error."""
    from cotap.data import splits as dev_splits

    d, src = cfg.data_dir, Path(cfg.question_set)
    recipe = {"question_set": str(src), "train_sha256": sha256_file(src / "train.jsonl"), "val_sha256": sha256_file(src / "val.jsonl"), "seed": cfg.seed,
              "n_train": cfg.steps * cfg.batch}
    if (d / "splits.json").is_file():
        old = read_json(d / "splits.json")
        if old.get("recipe") != recipe:
            raise ValueError(f"{d}/splits.json was built with another recipe: {old.get('recipe')} != {recipe}")
        return old
    base, val = read_jsonl(src / "train.jsonl"), read_jsonl(src / "val.jsonl")
    n = cfg.steps * cfg.batch
    if n % len(base):
        raise ValueError(f"steps * batch = {n} is not a whole number of passes over the {len(base)} training questions of {src}")
    train = []
    for k in range(n // len(base)):
        for q in random.Random(f"{cfg.seed}-pass{k + 1}").sample(base, len(base)):
            q = dict(q)
            if k:
                head, num = str(q["qid"]).rsplit("_", 1)
                q["qid"] = f"{head}_{int(num) + 10000 * k:05d}"
            train.append(q)
    ids = [q["qid"] for q in train] + [q["qid"] for q in val]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{src}: duplicate qids after the passes")
    for qs, who in ((train, "fixed-train"), (val, "fixed-val")):
        dev_splits.assert_records_E(qs, who)
        dev_splits.assert_disjoint(qs, who, path=str(cfg.dev_questions), siblings=True, pool=str(cfg.pool))
    d.mkdir(parents=True, exist_ok=True)
    write_jsonl(d / "val.jsonl", val)
    write_jsonl(d / "train.jsonl", train)
    write_jsonl(d / "questions.jsonl", train + val)
    write_jsonl(d / "train_rows.jsonl", [{"qid": q["qid"], "library_label": CURRENT_LABEL} for q in train])
    write_jsonl(d / "val_rows.jsonl", [{"qid": q["qid"], "library_label": CURRENT_LABEL} for q in val])
    info = {"recipe": recipe, "n_val": len(val), "n_train": len(train), "passes": n // len(base), "val_types": type_counts(val), "train_types": type_counts(train)}
    write_json(d / "splits.json", info)
    return info


def check_valset_disjoint(valset: Path, train: Path) -> Dict[str, int]:
    """The gate set must share no image (by image id or image file) with the training questions of this run."""

    def keys(f):
        ids, paths = set(), set()
        for line in open(f, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                ids.add(str(r.get("image_id")))
                if r.get("path") or r.get("local_path"):
                    paths.add(str(r.get("path") or r.get("local_path")))
        return ids, paths

    vi, vp = keys(valset)
    ti, tp = keys(train)
    bad_ids, bad_paths = vi & ti, vp & tp
    if bad_ids or bad_paths:
        raise SystemExit(f"the gate set shares {len(bad_ids)} image ids / {len(bad_paths)} image files with the training questions (e.g. {sorted(bad_ids)[:3]}); the gate needs disjoint images")
    return {"val_images": len(vi), "train_images": len(ti)}


def stage_gate_set(cfg: Config) -> Path:
    """Copy the gate set into ``<run>/data/valset.jsonl`` and check it against the training images."""
    from cotap.optim import gate

    if not Path(cfg.evidence).is_file():
        raise SystemExit(f"the evidence map {cfg.evidence!r} (config key evidence) does not exist")
    dst = gate.stage_valset(cfg.data_dir, cfg.valset)
    check_valset_disjoint(dst, cfg.data_dir / "train.jsonl")
    return dst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    cfg = Config.load(ap.parse_args(argv).config)
    build_questions(cfg)
    store = LibraryStore.create(cfg.lib_root, cfg.h0)
    stage_gate_set(cfg)
    env = {
        "RUN_DIR": cfg.run_dir, "OUT": cfg.run_dir / "train", "LIBRARY": store.current_link,
        "QUESTIONS": cfg.data_dir / "questions.jsonl", "ROWS": cfg.data_dir / "train_rows.jsonl", "VAL_ROWS": cfg.data_dir / "val_rows.jsonl",
        "STEPS": cfg.steps, "BATCH": cfg.batch, "N": cfg.rollouts, "SEED": cfg.seed, "SAVE_FREQ": cfg.save_freq, "ROLLOUT_MAX_BATCHED": cfg.max_batched_tokens,
        "PILOT_SHAPING_GAMMA": cfg.pilot_shaping_gamma,
        "VAL_ROWS_N": sum(1 for line in open(cfg.data_dir / "val_rows.jsonl", encoding="utf-8") if line.strip()),
    }
    print("\n".join(f"export {k}={shlex.quote(str(v))}" for k, v in env.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
