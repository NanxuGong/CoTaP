"""Evaluation of a policy on multiple-choice question files: multi-turn, image-seeing episodes of ``AgentEnv`` with offline multimodal vLLM.

    python -m cotap.eval.evaluate --model <hf dir> --lib <library dir> --questions <file.jsonl> [--questions ...] --out <dir>/out.md [--gpus 0] [--n 1]

``--questions`` (repeatable) are jsonl files of benchmark rows or pool questions; ``--lib`` is the tool library (``none``: the atomic tools only); ``--gpus`` is the id of the one GPU to run
on (default 0) and ``--n`` the number of episodes per question (default 1).  The sampling seed of every request depends only on (seed, qid, k, turn), so the results do not depend on
batching.  Thinking off; image max side 1024.  ``cotap.eval.score`` turns the episodes file into the paper's accuracy and macro-F1.

Outputs
  <out>.md             strict / lenient score and exact rate, finalize and format rates, final-prompt and reminder usage, calls and turns, by family, modality, source group and
                       benchmark task (accuracy and class-balanced F1), per-tool call rates with the score when called vs not called
  <out>.json           the summary and the per-question rows
  <out>.questions.json per-question rows {sample_id=<image_id>__<qid>, qid, score, hit, ...} (score = mean strict score over n, hit = strict exact rate)
  <out>.episodes.jsonl one trajectory per episode (qid, image_id, family, modality, source_group, gt, strict / lenient scores and letters, answer_source, ...)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from cotap.env.agent_env import DEFAULT_CACHE_ROOTS, AgentEnv, ToolCache, normalize_question
from cotap.utils import read_jsonl


# --------------------------------------------------------------------------- #
# questions
# --------------------------------------------------------------------------- #


def load_questions(paths: Sequence[str], cache: ToolCache) -> List[Dict[str, Any]]:
    """The questions of the jsonl files, normalised (first occurrence of a qid wins)."""
    out, seen = [], set()
    for path in paths:
        for r in read_jsonl(path):
            q = normalize_question(r, cache)
            if q["qid"] in seen:
                continue
            seen.add(q["qid"])
            out.append(q)
    return out


# --------------------------------------------------------------------------- #
# rollout on one GPU
# --------------------------------------------------------------------------- #


def _seed(base: int, key: str, turn: int) -> int:
    return int(hashlib.sha1(f"{base}|{key}|{turn}".encode()).hexdigest()[:8], 16)


class ImageCache:
    def __init__(self, max_side: int, max_items: int = 4000):
        self.max_side, self.max_items, self.d = max_side, max_items, {}

    def get(self, path: str):
        if path not in self.d:
            from PIL import Image

            if len(self.d) >= self.max_items:
                self.d.clear()
            img = Image.open(path).convert("RGB")
            img.thumbnail((self.max_side, self.max_side))
            self.d[path] = img
        return self.d[path]


def run_jobs(args, jobs: Sequence[Tuple[Dict[str, Any], int]]) -> List[Dict[str, Any]]:
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    from cotap.env.token_stream import MMTokenStream

    proc = AutoProcessor.from_pretrained(args.model)
    stream = MMTokenStream(proc)
    tok = proc.tokenizer
    count = lambda s: len(tok.encode(s, add_special_tokens=False))  # noqa: E731
    cache = ToolCache(args.cache_root)
    images = ImageCache(args.max_side)
    eps, init_cache = [], {}
    t_setup = time.time()
    for q, k in jobs:
        env = AgentEnv(args.lib, max_turns=args.max_turns, max_parallel_calls=args.max_parallel_calls, cache=cache, token_counter=count)
        msgs = env.reset(q, episode_id=f"{q['qid']}#{k}")
        if q["qid"] not in init_cache:                  # the initial prompt of a question is built once and shared by its episodes
            init_cache[q["qid"]] = stream.initial(msgs, env.tools)
        ids = list(init_cache[q["qid"]])
        e = {"q": q, "k": k, "env": env, "ids": ids, "n_prompt": len(ids), "resp": 0, "gen_tokens": [], "img": q["path"]}
        eps.append(e)
    print(f"[eval] {len(eps)} episodes set up in {time.time() - t_setup:.0f}s", flush=True)
    extra = {k: v for k, v in (("max_num_seqs", args.max_num_seqs), ("max_num_batched_tokens", args.max_num_batched_tokens)) if v}
    llm = LLM(model=args.model, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
              limit_mm_per_prompt={"image": 1, "video": 0}, seed=args.seed, enable_prefix_caching=True, dtype="bfloat16", **extra)
    t0 = time.time()
    active = [e for e in eps if not e["env"].done]

    def room_of(e):
        return min(args.response_budget - e["resp"], args.max_model_len - len(e["ids"]) - 1)

    def make_request(e, turn):
        room = room_of(e)
        req = {"prompt_token_ids": e["ids"], "multi_modal_data": {"image": images.get(e["img"])}}
        sp = SamplingParams(n=1, temperature=args.temperature, top_p=args.top_p,
                            max_tokens=max(1, min(args.max_tokens_per_turn, room)),
                            seed=_seed(args.seed, f"{e['q']['qid']}#{e['k']}", turn))
        return req, sp

    def consume(e, o):
        """one finished generation of episode e: env step + next observation; True while the episode stays open"""
        nonlocal gen_tok
        gen = list(o.outputs[0].token_ids)
        gen_tok += len(gen)
        e["ids"] += gen
        e["resp"] += len(gen)
        e["gen_tokens"].append(len(gen))
        text = tok.decode(gen, skip_special_tokens=False).replace("<|im_end|>", "").replace("<|endoftext|>", "")
        obs, done = e["env"].step_text(text)
        if done:
            return False
        add = stream.append_obs(e["ids"], obs, e["env"].obs_role, e["env"].tools)
        if e["resp"] + len(add) >= args.response_budget or len(e["ids"]) + len(add) >= args.max_model_len - 8:
            e["env"].abort("response_length")
            return False
        e["ids"] += add
        e["resp"] += len(add)
        return True

    gen_tok = 0
    # continuous scheduling: an episode's next turn is submitted the moment its previous generation finishes (the environment step and the tokenisation of the others overlap with
    # the GPU).  The seed of a request depends only on (seed, qid, k, the episode's own turn index).
    pending, n_done, t_log = {}, 0, time.time()
    n_turn = {id(e): 0 for e in active}

    def submit(e):
        if room_of(e) <= 0:
            e["env"].abort("response_length")
            return
        n_turn[id(e)] += 1
        req, sp = make_request(e, n_turn[id(e)])
        rid = llm.enqueue([req], [sp], use_tqdm=False)[0]
        pending[str(rid).split("-")[0]] = e      # enqueue() may return an internal id with a suffix; outputs carry the base id

    for e in active:
        submit(e)
    while pending:
        for o in llm.llm_engine.step():
            if not o.finished:
                continue
            e = pending.pop(str(o.request_id).split("-")[0])
            if consume(e, o):
                submit(e)
            else:
                n_done += 1
            if time.time() - t_log > 30:
                t_log = time.time()
                print(f"[eval] {len(pending)} open, {n_done} finished, {time.time() - t0:.0f}s, gen tokens {gen_tok}", flush=True)
    wall = time.time() - t0
    out = []
    for e in eps:
        tr = e["env"].trajectory()
        tr.update(k=e["k"], prompt_tokens=e["n_prompt"], response_tokens=e["resp"],
                  gen_tokens=e["gen_tokens"], sample_id=f"{e['q']['image_id']}__{e['q']['qid']}")
        out.append(tr)
    print(f"[eval] {len(eps)} episodes, generation {wall:.0f}s, {gen_tok} generated tokens", flush=True)
    return out


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #


def _mean(xs: Sequence[float]) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fb_f1(rows: Sequence[Tuple[set, set, set]]) -> Optional[float]:
    """FunBench class-balanced F1 (per class harmonic mean of sensitivity and specificity, averaged)."""
    classes = sorted({c for g, _, _ in rows for c in g})
    vals = []
    for c in classes:
        tp = fn = fp = tn = 0
        for g, p, o in rows:
            if c not in o:
                continue
            if c in g:
                tp += c in p
                fn += c not in p
            else:
                fp += c in p
                tn += c not in p
        if tp + fn == 0:
            continue
        se = tp / (tp + fn)
        sp = tn / (tn + fp) if tn + fp else 1.0
        vals.append(2 * se * sp / (se + sp) if se + sp else 0.0)
    return sum(vals) / len(vals) if vals else None


def summarize(eps: Sequence[Dict[str, Any]], qmap: Mapping[str, Dict[str, Any]]) -> Dict[str, Any]:
    n = len(eps) or 1

    def block(es: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        m = len(es) or 1
        return {"n_episodes": len(es), "n_items": len({e["qid"] for e in es}),
                "strict": _mean([e["strict_score"] for e in es]), "strict_exact": _mean([e["strict_exact"] for e in es]),
                "lenient": _mean([e["lenient_score"] for e in es]),
                "lenient_exact": _mean([e["lenient_exact"] for e in es]),
                "finalize_rate": sum(1 for e in es if str(e["answer_source"]).startswith("finalize")) / m,
                "strict_parsed": sum(1 for e in es if e["strict_letters"]) / m,
                "calls": _mean([e["n_calls"] for e in es]), "skill_calls": _mean([e["n_skill_calls"] for e in es]),
                "turns": _mean([e["n_turns"] for e in es]), "cost_s": _mean([e["cost_s"] for e in es]),
                "final_prompt_used": sum(1 for e in es if e["final_prompt_used"]) / m,
                "reminder_used": sum(1 for e in es if e.get("reminder_used")) / m,
                "finalize_after_reminder": sum(1 for e in es if e["answer_source"] == "finalize_after_reminder") / m,
                "final_prompt_rate": sum(1 for e in es if e["final_prompt_used"]) / m,
                "final_prompt_ignored": sum(1 for e in es if e.get("final_prompt_ignored")) / m,
                "reminder_rate": sum(1 for e in es if e.get("reminder_used")) / m,
                "invalid_tool_rate": sum(1 for e in es if e.get("n_invalid", 0) > 0) / m,
                "lenient_unparsed": sum(1 for e in es if not e["lenient_letters"]) / m}

    out: Dict[str, Any] = {"overall": block(eps)}
    for key in ("family", "modality", "source_group"):
        g = collections.defaultdict(list)
        for e in eps:
            g[str(e.get(key))].append(e)
        out[f"by_{key}"] = {k: block(v) for k, v in sorted(g.items())}
    bench = collections.defaultdict(list)
    for e in eps:
        if e.get("bench"):
            bench[f"{e['bench']}|{e['task']}"].append(e)
    bt = {}
    for k, es in sorted(bench.items()):
        rows_s, rows_l = [], []
        for e in es:
            q = qmap[e["qid"]]
            opts = q["options"]
            g = {opts["ABCDEFGH".index(x)] for x in q["gt_letters"]}
            ps = {opts["ABCDEFGH".index(x)] for x in (e["strict_letters"] or [])}
            pl = {opts["ABCDEFGH".index(x)] for x in (e["lenient_letters"] or []) if "ABCDEFGH".index(x) < len(opts)}
            rows_s.append((g, ps, set(opts)))
            rows_l.append((g, pl, set(opts)))
        bt[k] = {**block(es), "f1_strict": fb_f1(rows_s), "f1_lenient": fb_f1(rows_l)}
    out["by_bench_task"] = bt
    out["end_reason"] = dict(collections.Counter(str(e["end_reason"]).split(":")[0] for e in eps).most_common())
    out["answer_source"] = dict(collections.Counter(str(e["answer_source"]) for e in eps).most_common())
    out["calls_hist"] = dict(sorted(collections.Counter(e["n_calls"] for e in eps).items()))
    out["turns_hist"] = dict(sorted(collections.Counter(e["n_turns"] for e in eps).items()))
    out["cache_miss"] = sum(1 for e in eps if not e.get("cache_hit")) / n
    out["skipped_calls_per_episode"] = _mean([e.get("n_skipped", 0) for e in eps])
    out["invalid_calls_per_episode"] = _mean([e.get("n_invalid", 0) for e in eps])
    n_valid = sum(e["n_calls"] for e in eps)
    n_inv = sum(e.get("n_invalid", 0) for e in eps)
    fixed = []  # after an invalid call with suggestions: was the top suggestion called later in the episode?
    for e in eps:
        for i, t in enumerate(e["turns"]):
            if t.get("kind") == "invalid" and t.get("suggestions"):
                later = [x.get("name") for x in e["turns"][i + 1:] if x.get("turn", 0) > t.get("turn", 0)]
                fixed.append(t["suggestions"][0] in later)
    n_alias = sum(e.get("n_alias_resolved", 0) for e in eps)
    out["alias"] = {"episodes_with_alias": sum(1 for e in eps if e.get("n_alias_resolved", 0)) / n,
                    "episodes_with_2plus_alias": sum(1 for e in eps if e.get("n_alias_resolved", 0) >= 2) / n,
                    "alias_share_of_calls": n_alias / (n_inv + n_valid) if n_inv + n_valid else None,
                    "top_names": collections.Counter(f"{t.get('called_as')}->{t['name']}" for e in eps
                                                     for t in e["turns"] if t.get("alias_resolved")).most_common(8)}
    out["invalid"] = {"episodes_with_invalid": sum(1 for e in eps if e.get("n_invalid", 0)) / n,
                      "invalid_share_of_calls": n_inv / (n_inv + n_valid) if n_inv + n_valid else None,
                      "top_suggestion_called_later": _mean([float(x) for x in fixed]),
                      "top_names": collections.Counter(t["name"] for e in eps for t in e["turns"]
                                                       if t.get("kind") == "invalid").most_common(10)}

    def split(pred, name: str) -> Dict[str, Any]:
        """over the episodes where the tool was SHOWN: call rate, and strict score when called vs not called"""
        pool = [e for e in eps if name in (e.get("tools_shown") or [])]
        a = [e for e in pool if pred(e)]
        b = [e for e in pool if not pred(e)]
        return {"rate": len(a) / len(pool) if pool else None, "n_called": len(a),
                "strict_called": _mean([e["strict_score"] for e in a]), "strict_not": _mean([e["strict_score"] for e in b]),
                "lenient_called": _mean([e["lenient_score"] for e in a]),
                "lenient_not": _mean([e["lenient_score"] for e in b])}

    shown = collections.Counter(t for e in eps for t in e.get("tools_shown") or [] if t != "finalize")
    tools = sorted(set(shown) | {t["name"] for e in eps for t in e["turns"] if t.get("kind") in ("atomic", "skill")})
    generated = {t["name"] for e in eps for t in e["turns"] if t.get("kind") == "skill"}
    out["tools"] = {t: {**split(lambda e, t=t: any(x.get("name") == t and x.get("kind") in ("atomic", "skill")
                                                   for x in e["turns"]), t),
                        "kind": "generated" if t in generated else "atomic", "shown_in": shown.get(t, 0)}
                    for t in tools}
    return out


def per_sample(eps: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for e in eps:
        by[e["qid"]].append(e)
    rows = []
    for qid, es in sorted(by.items()):
        e0 = es[0]
        rows.append({"sample_id": e0["sample_id"], "qid": qid, "image_id": e0["image_id"], "family": e0["family"],
                     "modality": e0["modality"], "source_group": e0["source_group"], "bench": e0.get("bench"),
                     "task": e0.get("task"), "n": len(es),
                     "score": _mean([e["strict_score"] for e in es]), "hit": _mean([e["strict_exact"] for e in es]),
                     "score_lenient": _mean([e["lenient_score"] for e in es]),
                     "hit_lenient": _mean([e["lenient_exact"] for e in es]),
                     "n_calls": _mean([e["n_calls"] for e in es]), "n_skill_calls": _mean([e["n_skill_calls"] for e in es]),
                     "answers": [e["answer"] for e in es]})
    return rows


def _f(x: Any, nd: int = 3) -> str:
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def render_md(res: Dict[str, Any], header: str) -> str:
    s = res["summary"]
    o = s["overall"]
    L = [header, "",
         f"library `{res['lib']}`", "",
         "| slice | items | episodes | strict | strict exact | lenient | lenient exact | finalize | strict parsed |"
         " calls | skill calls | turns | final prompt | cost_s | reminder | fin. after reminder | lenient unparsed |",
         "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]

    def row(name: str, b: Mapping[str, Any]) -> str:
        return (f"| {name} | {b['n_items']} | {b['n_episodes']} | {_f(b['strict'])} | {_f(b['strict_exact'])} | "
                f"{_f(b['lenient'])} | {_f(b['lenient_exact'])} | {_f(b['finalize_rate'])} | {_f(b['strict_parsed'])} | "
                f"{_f(b['calls'], 2)} | {_f(b['skill_calls'], 2)} | {_f(b['turns'], 2)} | {_f(b['final_prompt_used'])} | "
                f"{_f(b['cost_s'], 1)} | {_f(b.get('reminder_used'))} | {_f(b.get('finalize_after_reminder'))} | "
                f"{_f(b.get('lenient_unparsed'))} |")

    L.append(row("ALL", o))
    for key in ("family", "modality", "source_group"):
        for k, b in s[f"by_{key}"].items():
            L.append(row(f"{key}={k}", b))
    if s["by_bench_task"]:
        L += ["", "| bench task | items | strict acc | lenient acc | F1 strict | F1 lenient | calls |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for k, b in s["by_bench_task"].items():
            L.append(f"| {k} | {b['n_items']} | {_f(b['strict_exact'])} | {_f(b['lenient_exact'])} | "
                     f"{_f(b['f1_strict'])} | {_f(b['f1_lenient'])} | {_f(b['calls'], 2)} |")
    L += ["", "| tool | kind | shown in (episodes) | call rate (when shown) | strict called | strict not | lenient called | lenient not |",
          "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for t, v in s["tools"].items():
        L.append(f"| {t} | {v['kind']} | {v['shown_in']} | {_f(v['rate'])} | {_f(v['strict_called'])} | "
                 f"{_f(v['strict_not'])} | {_f(v['lenient_called'])} | {_f(v['lenient_not'])} |")
    L += ["", f"end reasons: {s['end_reason']}; answer source: {s['answer_source']}",
          f"calls/episode: {s['calls_hist']}; turns/episode: {s['turns_hist']}; skipped calls/episode "
          f"{_f(s['skipped_calls_per_episode'])}; invalid calls/episode {_f(s['invalid_calls_per_episode'])}; "
          f"cache miss {_f(s['cache_miss'])}",
          f"unknown tool names: episodes with >=1 {_f(s['invalid']['episodes_with_invalid'])}, share of calls "
          f"{_f(s['invalid']['invalid_share_of_calls'])}, top suggestion called later "
          f"{_f(s['invalid']['top_suggestion_called_later'])}; most frequent {s['invalid']['top_names']}",
          f"prefix aliases resolved (valid calls): episodes with >=1 {_f(s['alias']['episodes_with_alias'])}, "
          f">=2 {_f(s['alias']['episodes_with_2plus_alias'])}, share of calls {_f(s['alias']['alias_share_of_calls'])}; "
          f"most frequent {s['alias']['top_names']}", ""]
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def build_jobs(args, cache: ToolCache):
    qs = load_questions(args.questions, cache)
    return qs, [(q, k) for q in qs for k in range(args.n)]


def _prompt_fingerprint(msgs, tools, tool_shas=None) -> str:
    """sha256 of everything the initial prompt is built from: the messages, the tool schemas and the code hashes of the generated tools and render overrides shown."""
    d = {"m": msgs, "t": tools}
    if tool_shas:
        d["p"] = tool_shas
    blob = json.dumps(d, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="the policy: a Hugging Face model directory")
    ap.add_argument("--lib", required=True, help="the tool library directory (none: the atomic tools only)")
    ap.add_argument("--questions", action="append", default=[], required=True, help="question file (jsonl; repeatable)")
    ap.add_argument("--out", required=True, help="path of the markdown report; the other outputs are written next to it")
    ap.add_argument("--n", type=int, default=1, help="episodes per question")
    ap.add_argument("--gpus", default="0", help="id of the one GPU to run on")
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-parallel-calls", type=int, default=4)
    ap.add_argument("--max-tokens-per-turn", type=int, default=2048)
    ap.add_argument("--response-budget", type=int, default=6144)
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--max-side", type=int, default=1024, help="longest image side in pixels")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.85, help="vLLM gpu_memory_utilization")
    ap.add_argument("--max-num-seqs", type=int, default=0, help="vLLM max_num_seqs (0 = vLLM default)")
    ap.add_argument("--max-num-batched-tokens", type=int, default=0, help="vLLM max_num_batched_tokens (0 = vLLM default)")
    ap.add_argument("--cache-root", action="append", default=[], help="tool-cache root (repeatable; default: the data root's cache)")
    ap.add_argument("--tag", default="", help="title of the report (default: the model directory name)")
    ap.add_argument("--require-cache", action="store_true", help="refuse to run (exit 3) when a question's image has no tool-cache entry")
    ap.add_argument("--check-cache", action="store_true", help="only report the cache coverage of the questions (exit 0 = complete, 3 = misses)")
    args = ap.parse_args()
    if not args.cache_root:
        args.cache_root = DEFAULT_CACHE_ROOTS
    gpu = args.gpus.strip()
    if "," in gpu or not gpu:
        raise SystemExit("--gpus takes the id of one GPU")
    cache = ToolCache(args.cache_root)
    qs, jobs = build_jobs(args, cache)
    if args.require_cache or args.check_cache:
        miss = sorted({q["qid"] for q in qs if cache.entry(q["image_id"], q.get("path"), q.get("sha256")) is None})
        print(f"[eval] cache coverage: {len(qs) - len(miss)}/{len(qs)} questions"
              + (f"; missing e.g. {miss[:5]}" if miss else ""), flush=True)
        if miss:
            sys.exit(3)
        if args.check_cache:
            return
    out_md = Path(args.out)
    ep_path = out_md.with_suffix(".episodes.jsonl")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    eps = run_jobs(args, jobs)
    wall = time.time() - t0
    eps.sort(key=lambda e: (e["qid"], e["k"]))
    with open(ep_path, "w", encoding="utf-8") as fh:
        for e in eps:
            fh.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")
    summary = summarize(eps, {q["qid"]: q for q in qs})
    rows = per_sample(eps)
    res: Dict[str, Any] = {"model": args.model, "lib": args.lib, "questions": args.questions, "n": args.n, "seed": args.seed,
                           "temperature": args.temperature, "max_turns": args.max_turns,
                           "max_tokens_per_turn": args.max_tokens_per_turn, "response_budget": args.response_budget,
                           "gpus": [gpu], "wall_s": wall, "n_episodes": len(eps), "cache_roots": args.cache_root,
                           "summary": summary, "per_sample": rows}
    out_md.with_suffix(".questions.json").write_text(json.dumps({"summary": summary["overall"], "per_sample": rows}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    header = (f"# Episode evaluation - {args.tag or Path(args.model).name}\n\nmodel `{args.model}`; questions "
              f"{args.questions}; {len(qs)} questions; n={args.n}; T={args.temperature}; max_turns {args.max_turns} "
              f"(+final prompt); "
              f"{args.max_tokens_per_turn} tokens/turn; GPU {gpu}; "
              f"{len(eps)} episodes; wall {wall:.0f}s")
    md = render_md(res, header)
    out_md.write_text(md + "\n", encoding="utf-8")
    out_md.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
