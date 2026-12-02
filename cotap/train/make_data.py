"""Training input: question rows -> verl parquet for the multimodal agent loop (``cotap/train/agent_loop.py``).

    python -m cotap.train.make_data --questions <questions.jsonl> --rows <rows.jsonl> --out <dir> --lib <tool library> --model <hf model> [--validation-rows]

``--rows`` lists the rows in training order, one ``{qid, library_label}`` per line; each row is its own GRPO group and the label is the one of the run's
tool library (``CURRENT_LABEL``).  The parquet has the columns data_source, agent_name, prompt (a placeholder: the agent loop renders the prompt itself),
ability, reward_model and extra_info = {index, qid, image_id, question_json, library_label[, validation]}.  Checks, each a refusal on failure: qids are unique, every
image has a tool-cache entry, training rows use only images of the pool's E split (validation rows may use others), and with ``--model`` every initial
prompt (chat template with the library's tool list and the expanded image tokens) fits ``--prompt-length``.
Also written: ``<out>/questions.jsonl`` (the rows' questions) and ``<out>/mix.json`` / ``mix.md`` (the realised mix of types and classes).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from cotap.library.store import CURRENT_LABEL

LETTERS = "ABCDEFGH"


def _sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mix_of(qs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Counts of the rows by family, modality, gold class, source and answer letter."""
    fam = collections.Counter(q["family"] for q in qs)
    mod = collections.Counter(q["modality"] for q in qs)
    fm = collections.Counter(f"{q['family']}|{q['modality']}" for q in qs)
    cls = collections.Counter()
    for q in qs:
        for x in q["gt_letters"]:
            i = LETTERS.index(x)
            if i < len(q["options"]):
                cls[f"{q['family']}{('/' + q['style']) if q.get('style') else ''}|{q['options'][i]}"] += 1
    src = collections.Counter(str(q.get("source")) for q in qs)
    return {"n": len(qs), "n_images": len({q["image_id"] for q in qs}), "family": dict(sorted(fam.items())),
            "modality": dict(sorted(mod.items())), "family_modality": dict(sorted(fm.items())),
            "class": dict(sorted(cls.items())), "source": dict(sorted(src.items())),
            "multi": sum(1 for q in qs if q.get("multi")), "answer_position": dict(sorted(collections.Counter(
                x for q in qs for x in q["gt_letters"]).items()))}


def load_rows_spec(path: str, questions: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """The rows file -> (the questions in row order, the library label of every row).  Refuses an unknown qid or label and a duplicate (qid, label)."""
    by = {r.get("qid"): r for r in questions}
    raw: List[Dict[str, Any]] = []
    labs: List[str] = []
    seen = set()
    for ln, line in enumerate(open(path, encoding="utf-8"), 1):
        if not line.strip():
            continue
        r = json.loads(line)
        qid, lab = r.get("qid"), r.get("library_label")
        if qid not in by:
            raise SystemExit(f"--rows line {ln}: qid {qid!r} is not in --questions")
        if lab != CURRENT_LABEL:
            raise SystemExit(f"--rows line {ln}: library label {lab!r} is not {CURRENT_LABEL!r}")
        if (qid, lab) in seen:
            raise SystemExit(f"--rows line {ln}: duplicate (qid, label) = ({qid!r}, {lab!r})")
        seen.add((qid, lab))
        raw.append(by[qid])
        labs.append(lab)
    if not raw:
        raise SystemExit("--rows is empty")
    return raw, labs


def row_prompt_lengths(qs: List[Dict[str, Any]], env: Any, model: str, max_side: int = 1024) -> List[int]:
    """Initial prompt tokens of every row: chat template with the library's tool list plus the image tokens the processor expands."""
    from PIL import Image
    from transformers import AutoProcessor

    from cotap.env.token_stream import MMTokenStream

    proc = AutoProcessor.from_pretrained(model)
    stream = MMTokenStream(proc)
    merge = getattr(proc.image_processor, "merge_size", 2)
    plen = []
    for q in qs:
        msgs = env.reset(q)
        img = Image.open(q["path"]).convert("RGB")
        img.thumbnail((max_side, max_side))
        t, hh, w = proc.image_processor(images=[img], return_tensors="pt")["image_grid_thw"][0].tolist()
        plen.append(len(stream.initial(msgs, env.tools)) - 1 + t * hh * w // (merge * merge))
    return plen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--questions", required=True)
    ap.add_argument("--rows", required=True, help="jsonl {qid, library_label}: the rows in training order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lib", required=True, help="the run's tool library (for the prompt-length check)")
    ap.add_argument("--model", default="", help="HF dir with the processor (enables the prompt-length check)")
    ap.add_argument("--prompt-length", type=int, default=4096)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--pool", default="")
    ap.add_argument("--validation-rows", action="store_true", help="the rows are validation questions answered inside the trainer: data_source = the row's library label "
                    "and extra_info.validation = true (the agent loop marks the trajectory as not training)")
    a = ap.parse_args(argv)
    import pandas as pd

    from cotap.data.question_gen import load_rows
    from cotap.env.agent_env import AgentEnv, ToolCache, normalize_question

    questions = [json.loads(l) for l in open(a.questions, encoding="utf-8") if l.strip()]
    qids = [r.get("qid") for r in questions]
    if len(set(qids)) != len(qids):
        raise SystemExit("duplicate qids")
    e_ids = {r["image_id"] for r in load_rows("E", pool_path=a.pool or None)}
    non_e = {r.get("qid") for r in questions if r.get("image_id") not in e_ids}
    raw, labels = load_rows_spec(a.rows, questions)
    used_non_e = sorted({r.get("qid") for r in raw} & non_e)        # only the questions the rows really use; images outside E only in validation rows
    if used_non_e and not a.validation_rows:
        raise SystemExit(f"{len(used_non_e)} questions of --rows are not on E images of the current pool (e.g. {used_non_e[:5]}) and the rows are not validation rows: refusing")
    cache = ToolCache()
    qs = [normalize_question(r, cache) for r in raw]
    miss = [q["qid"] for q in qs if cache.entry(q["image_id"], q.get("path"), q.get("sha256")) is None]
    if miss:
        raise SystemExit(f"{len(miss)} questions have no tool-cache entry (e.g. {miss[:5]}): refusing")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plen = None
    if a.model:
        plen = row_prompt_lengths(qs, AgentEnv(a.lib), a.model, a.max_side)
        if max(plen) > a.prompt_length:
            raise SystemExit(f"initial prompt up to {max(plen)} tokens > --prompt-length {a.prompt_length}")
    recs = []
    for i, (r, q) in enumerate(zip(raw, qs)):
        recs.append({"data_source": labels[i] if a.validation_rows else "cotap", "agent_name": "cotap_agent",
                     "prompt": [{"role": "user", "content": q["prompt"]}], "ability": q["family"],
                     "reward_model": {"style": "rule", "ground_truth": ",".join(q["gt_letters"])},
                     "extra_info": {"index": i, "qid": q["qid"], "image_id": q["image_id"],
                                    "question_json": json.dumps(r, ensure_ascii=False, default=str),
                                    "library_label": labels[i], **({"validation": True} if a.validation_rows else {})}})
    pd.DataFrame(recs).to_parquet(out / "train.parquet", index=False)
    with open(out / "questions.jsonl", "w", encoding="utf-8") as fh:
        for r, h in zip(raw, labels):
            fh.write(json.dumps({**r, "library_label": h}, ensure_ascii=False, default=str) + "\n")
    mix = mix_of(qs)
    if a.validation_rows and used_non_e:
        mix["non_e_validation_questions"] = len(used_non_e)
    mix.update(questions=str(Path(a.questions).resolve()), questions_sha256=_sha(a.questions),
               prompt_tokens_max=max(plen) if plen else None, prompt_tokens_median=sorted(plen)[len(plen) // 2] if plen else None,
               rows={"file": str(Path(a.rows).resolve()), "sha256": _sha(a.rows), "n_rows": len(labels), "n_distinct_qids": len({q["qid"] for q in qs})})
    (out / "mix.json").write_text(json.dumps(mix, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = [f"# training input mix ({mix['n']} questions, {mix['n_images']} images)", "",
             "family: " + ", ".join(f"{k} {v}" for k, v in mix["family"].items()),
             "modality: " + ", ".join(f"{k} {v}" for k, v in mix["modality"].items()),
             "family|modality: " + ", ".join(f"{k} {v}" for k, v in mix["family_modality"].items()),
             f"multi-answer: {mix['multi']}; answer letters: {mix['answer_position']}",
             f"initial prompt tokens (incl. image): max {mix['prompt_tokens_max']}, median {mix['prompt_tokens_median']}",
             "", "| family/style | gold class | n |", "| --- | --- | ---: |"]
    lines += [f"| {k.split('|')[0]} | {k.split('|')[1]} | {v} |" for k, v in mix["class"].items()]
    (out / "mix.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(recs)} rows -> {out / 'train.parquet'}; family {mix['family']}; modality {mix['modality']}; prompt tokens max {mix['prompt_tokens_max']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
