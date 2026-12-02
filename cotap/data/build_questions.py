"""Question set of the main experiment: 2400 training and 600 validation questions over the 10 question types of the six sources that the external tests cover, plus the internal test.

Sources: DDR, OCTDL, JSIEC, ODIR, RFMiD, TOP.  The candidate images are the E-split images of the pool excluding the development images and their siblings (``splits.exclude_rows``).
Types (family x modality): T1 CFP / OCT / UWF, T2 CFP / OCT, T3 CFP / UWF, T4 CFP (DDR only), T5 OCT, T6 CFP; 60 validation and 240 training questions each.
  * validation: per type, in a seeded order, one question per image cluster; clusters already used by another type's validation come first (a source with several types, such
    as OCTDL, would otherwise lose most of its patients to validation);
  * training: only images whose cluster has no validation question; distinct images per type;
  * T1 / T4 / T5: answer classes round-robin (the minority classes run out first, the rest fill up); validation takes at most VAL_SHARE of each class first;
  * T4: DDR only; each image first once (style alternating funbench / omni), then the same images with the other style until 240;
  * the position of the correct option cycles over the positions per (family, style, number of options).
Internal test: every S and V question of the six sources (``question_gen`` output for the held-out pool splits) except the glaucoma family T7.
Seed 1.  Usage: python -m cotap.data.build_questions <out_dir>      (writes train.jsonl, val.jsonl, internal_test.jsonl, splits.json)
"""
from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

from cotap.data import splits
from cotap.data import question_gen as mq
from cotap.utils import DATA_ROOT, DEV_QUESTIONS, POOL

SV = [f"{DATA_ROOT}/datasets/pool/S_questions.jsonl", f"{DATA_ROOT}/datasets/pool/V_questions.jsonl"]
SOURCES = {"DDR", "OCTDL", "JSIEC", "ODIR", "RFMiD", "TOP"}
TYPES = [("T1", "CFP"), ("T1", "OCT"), ("T1", "UWF"), ("T2", "CFP"), ("T2", "OCT"), ("T3", "CFP"), ("T3", "UWF"), ("T4", "CFP"), ("T5", "OCT"), ("T6", "CFP")]
N_VAL, N_TRAIN, SEED = 60, 240, 1
QID_BASE = 50000                    # qids E_<type>_5xxxx
VAL_SHARE = 0.2                     # share of each answer class of a balanced family that validation takes first (60 / 300)
BALANCED = {"T1", "T4", "T5"}


def class_order(rows, fam, rng, first=lambda r: False):
    """rows in a seeded order, answer classes round-robin for the balanced families; within a class the rows with ``first(row)`` come first."""
    rows = rng.sample(rows, len(rows))
    rows.sort(key=lambda r: not first(r))
    if fam not in BALANCED:
        return rows
    by = collections.defaultdict(list)
    for r in rows:
        by[mq.answer_class(r, fam)].append(r)
    queues = [by[c] for c in sorted(by)]
    out = []
    while any(queues):
        for q in queues:
            if q:
                out.append(q.pop(0))
    return out


def n_options(row, fam, style):
    if fam == "T2":
        bb = [b for b in row["buckets"] if "T2" in mq.BUCKET_FAMILIES[b]][0]
        return mq.FB4B[mq.SRC_OF[bb]]["n_options"]
    return {"T1": 2, "T5": 4, "T6": 4, "T3": 5}.get(fam) or (5 if style == "funbench" else 4)


def main(out_dir: str) -> None:
    out = Path(out_dir)
    rows = splits.exclude_rows(mq.load_rows("E", pool_path=POOL), path=DEV_QUESTIONS, pool=POOL)
    cluster_of = splits.cluster_ids(rows)
    rows = [r for r in rows if r["source"] in SOURCES]
    cand = {t: [r for r in rows if r["modality"] == t[1] and t[0] in {f for b in r["buckets"] for f in mq.BUCKET_FAMILIES[b]}] for t in TYPES}

    # ---- validation: per type one question per cluster; clusters already in validation (other types) are taken first, so the validation clusters stay few
    rng = random.Random(f"{SEED}-six-val")
    used, val = set(), []
    for t in TYPES:
        k, mine = 0, set()
        # balanced families: validation takes at most a VAL_SHARE of each answer class first (a rare class must stay in training too), then fills up
        tot = collections.Counter(mq.answer_class(r, t[0]) for r in cand[t]) if t[0] in BALANCED else {}
        cap = {c: max(1, round(n * VAL_SHARE)) for c, n in tot.items()}
        taken = collections.Counter()
        order = class_order(cand[t], t[0], rng, first=lambda r: cluster_of[r["image_id"]] in used)
        for capped in ((True, False) if cap else (False,)):
            for r in order:
                if k == N_VAL:
                    break
                c = cluster_of[r["image_id"]]
                if c in mine:
                    continue
                if capped:
                    a = mq.answer_class(r, t[0])
                    if taken[a] >= cap[a]:
                        continue
                    taken[a] += 1
                mine.add(c)
                used.add(c)
                val.append((r, t[0], ("funbench", "omni")[k % 2] if t[0] == "T4" else None))
                k += 1
        if k < N_VAL:
            raise ValueError(f"{t}: only {k} val questions")

    # ---- training: images outside the val clusters
    rng = random.Random(f"{SEED}-six-train")
    train = []
    for t in TYPES:
        avail = [r for r in cand[t] if cluster_of[r["image_id"]] not in used]
        order = class_order(avail, t[0], rng)
        if t[0] == "T4":
            first = [(r, "T4", ("funbench", "omni")[i % 2]) for i, r in enumerate(order)]
            second = [(r, "T4", "omni" if s == "funbench" else "funbench") for r, _, s in first]
            picked = (first + second)[:N_TRAIN]
        else:
            picked = [(r, t[0], None) for r in order[:N_TRAIN]]
        if len(picked) < N_TRAIN:
            raise ValueError(f"{t}: only {len(picked)} train questions")
        train += picked
    rng.shuffle(train)

    # ---- generate (balanced correct positions), qids in the E_ format
    grng = random.Random(f"{SEED}-six-gen")
    cyc = collections.Counter()
    qs = {"val": [], "train": []}
    k = QID_BASE
    for split, inst in (("val", val), ("train", train)):
        for r, f, style in inst:
            n_opt = n_options(r, f, style)
            pos = cyc[(f, style, n_opt)] % n_opt
            cyc[(f, style, n_opt)] += 1
            q = mq.generate(r, f, grng, style=style, correct_pos=pos)
            q["qid"] = f"E_{f}{'_' + style if style else ''}_{k:05d}"
            q["split"] = "E"
            k += 1
            qs[split].append(q)
    for name in ("val", "train"):
        splits.assert_records_E(qs[name], f"questions:{name}")
        splits.assert_disjoint(qs[name], f"questions:{name}", path=DEV_QUESTIONS, siblings=True, pool=POOL)
    tv = {cluster_of[q["image_id"]] for q in qs["train"]} & {cluster_of[q["image_id"]] for q in qs["val"]}
    if tv:
        raise ValueError(f"{len(tv)} clusters in both train and val")

    # ---- internal test: S + V of the six sources, no T7
    internal = []
    for p in SV:
        internal += [q for q in map(json.loads, open(p)) if q["source"] in SOURCES and q["family"] != "T7"]
    overlap = {q["image_id"] for q in internal} & {q["image_id"] for q in qs["train"] + qs["val"]}
    if overlap:
        raise ValueError(f"{len(overlap)} internal-test images also in train/val")

    out.mkdir(parents=True, exist_ok=True)
    for name, rows_ in (("train", qs["train"]), ("val", qs["val"]), ("internal_test", internal)):
        with open(out / f"{name}.jsonl", "w") as fh:
            for q in rows_:
                fh.write(json.dumps(q, ensure_ascii=False) + "\n")

    def counts(L):
        return {
            "n": len(L), "images": len({q["image_id"] for q in L}),
            "by_type": dict(sorted(collections.Counter(f"{q['family']} {q['modality']}" for q in L).items())),
            "by_type_source": dict(sorted(collections.Counter(f"{q['family']} {q['modality']} | {q['source']}" for q in L).items())),
            "by_type_answer": {t: dict(sorted(collections.Counter(str(q["gt_text"]) if not q["multi"] else "multi" for q in L
                                                               if f"{q['family']} {q['modality']}" == t).items())) for t in sorted({f"{q['family']} {q['modality']}" for q in L})
                               if t.split()[0] in BALANCED},
        }
    info = {"recipe": {"pool": POOL, "dev_questions": DEV_QUESTIONS, "seed": SEED, "sources": sorted(SOURCES), "types": [" ".join(t) for t in TYPES],
                       "n_val_per_type": N_VAL, "n_train_per_type": N_TRAIN, "t4": "DDR only, the same image may appear in both styles"},
            "train": counts(qs["train"]), "val": counts(qs["val"]), "internal_test": counts(internal)}
    with open(out / "splits.json", "w") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=1)
    print(json.dumps({k: (v["n"], v["images"], v["by_type"]) for k, v in info.items() if k != "recipe"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
