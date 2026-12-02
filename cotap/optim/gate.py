"""The gate of the tool optimizer: a candidate tool library is adopted only if the policy answers better with it on validation questions of the targeted type.

    gate set            up to 150 questions per type (family x modality), copied into the run's data directory at prepare time.  The optimizers never see its questions or labels.
    affected questions  per gate question the environment builds the policy's initial prompt with the OLD and with the CANDIDATE library; the question is affected iff
                        ``_prompt_fingerprint(msgs, tools, tool_shas)`` (cotap/eval/evaluate.py) differs: the message, the tool list with its descriptions, the code hash of every
                        generated tool.  A question whose prompt is identical is answered identically (the tools are deterministic) and is not evaluated.
    evaluation          full episodes with the training rollouts' environment settings on the affected questions: ``n_samples`` (default 4) sampled answers per question and library,
                        at the training rollout temperature (1.0, top_p 1, top_k -1), old and new in the same batch.  Sample k of a question uses the same seed under both libraries,
                        ``sample_seed(step, qid, k)``, so the comparison is paired and reproducible.  Per type: net = sum over its questions of (mean correctness new - mean correctness
                        old), in question-equivalents.  Episodes come from an injected ``run_pairs([(question, library path, sampling)]) -> list[{"correct", "calls"}]`` (the training
                        loop backs it with the trainer's replicas); ``sampling`` = {"temperature", "seed", "sample"}.
    adoption            the action's TARGET type must net more than 0 (any gain) and every other affected type must net more than -3.  Each action of a step is gated separately, in
                        order; an adopted action is part of "old" for the next.
    reported back       per type: n questions / mean old / mean new / net; never questions, never labels.
"""
from __future__ import annotations

import json
import os
import time
import zlib
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

OTHER_FLOOR = -3                        # every other affected type must stay strictly above this
EPS = 1e-9                              # float slack of the two comparisons (nets are sums of quarter-multiples with 4 samples)
N_SAMPLES = 4                           # sampled answers per question and library (config value ``gate_samples``)
TEMPERATURE = 1.0                       # the training rollouts' temperature (rollout temperature 1.0, top_p 1.0, top_k -1)
SEED = 1
#: the training rollouts' environment (cotap/train/agent_loop.py: max_turns 6, 4 parallel calls)
ENV_KW: Dict[str, Any] = dict(max_turns=6, max_parallel_calls=4)

RunPairs = Callable[[Sequence[Tuple[Mapping[str, Any], str, Mapping[str, Any]]]], List[Dict[str, Any]]]    # [(question, library path, sampling)] -> [{"correct": bool, "calls": [...]}], one batch


def type_of(q: Mapping[str, Any]) -> str:
    return f"{q['family']} {str(q['modality']).upper()}"


def sample_seed(step: int, qid: Any, k: int, seed: int = SEED) -> int:
    """the generation seed of sample ``k`` of question ``qid`` at step ``step`` (a 31-bit crc32 of "seed#step#qid#k"): the same under the old and the
    candidate library, so the paired comparison shares its randomness, and the same on every run."""
    return zlib.crc32(f"{int(seed)}#{int(step)}#{qid}#{int(k)}".encode()) & 0x7FFFFFFF


def sampling_spec(step: int, qid: Any, k: int, temperature: float = TEMPERATURE, seed: int = SEED) -> Dict[str, Any]:
    return {"temperature": float(temperature), "seed": sample_seed(step, qid, k, seed), "sample": int(k)}


# --------------------------------------------------------------------------- validation set
def stage_valset(data_dir: Any, src: Any) -> Path:
    """copy the gate set into the run's data directory (prepare time; idempotent) after checking its shape: a non-empty file, unique qids, every row with qid / family / modality / path."""
    import shutil

    src = Path(src)
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    miss = [k for k in ("qid", "family", "modality", "path") if any(not r.get(k) for r in rows)]
    if not rows or miss or len({r["qid"] for r in rows}) != len(rows):
        raise ValueError(f"{src}: expected a non-empty gate set with unique qids and the fields qid / family / modality / path; got {len(rows)} rows (missing {miss})")
    dst = Path(data_dir) / "valset.jsonl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.is_file() or dst.read_bytes() != src.read_bytes():
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copyfile(src, tmp)
        os.replace(tmp, dst)
    return dst


def load_valset(path: Any, cache: Any = None) -> List[Dict[str, Any]]:
    """the gate questions, normalized like every question the environment sees."""
    from cotap.env.agent_env import ToolCache, normalize_question

    cache = cache if cache is not None else ToolCache()
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    return [normalize_question(r, cache) for r in rows]


# --------------------------------------------------------------------------- which questions does a change touch?
def prompt_fingerprints(questions: Sequence[Mapping[str, Any]], lib: Any, cache: Any = None) -> Dict[str, str]:
    """{qid: fingerprint of the initial prompt under ``lib``} with the training environment (one env, reset per question)."""
    from cotap.env.agent_env import ToolCache, AgentEnv
    from cotap.eval.evaluate import _prompt_fingerprint

    env = AgentEnv(str(lib), cache=cache if cache is not None else ToolCache(), **ENV_KW)
    out = {}
    for q in questions:
        msgs = env.reset(q)
        out[str(q["qid"])] = _prompt_fingerprint(msgs, env.tools, env.tool_shas())
    return out


def affected(questions: Sequence[Mapping[str, Any]], old: Any, new: Any, cache: Any = None) -> Dict[str, Any]:
    """the questions whose initial prompt differs between the two libraries -> {"qids": [affected qids, input order], "by_type": {type: [qids]}, "counts": {type: n}}"""
    from cotap.env.agent_env import ToolCache

    cache = cache if cache is not None else ToolCache()
    fo = prompt_fingerprints(questions, old, cache)
    fn = prompt_fingerprints(questions, new, cache)
    qids, by_type = [], {}
    for q in questions:
        k = str(q["qid"])
        if fo[k] != fn[k]:
            qids.append(k)
            by_type.setdefault(type_of(q), []).append(k)
    return {"qids": qids, "by_type": by_type, "counts": {t: len(v) for t, v in sorted(by_type.items())}}


# --------------------------------------------------------------------------- paired evaluation and the adoption rule
def _unpack(r: Mapping[str, Any]) -> Tuple[bool, Optional[List[str]]]:
    """one episode result {"correct": bool, "calls": [tool names, repeats included]} -> (correct, calls or None when the runner does not say)."""
    return bool(r.get("correct")), (list(r["calls"]) if r.get("calls") is not None else None)


def _call_stats(calls: Sequence[Optional[List[str]]], tool: str) -> Optional[Dict[str, Any]]:
    """how often ``tool`` is called in a set of answers: {"answers", "answers_calling", "calls", "share"} (share = answers calling it at least once / answers); None when the runner
    gave no call lists."""
    if any(c is None for c in calls) or not calls:
        return None
    n_call = sum(1 for c in calls if tool in c)
    return {"answers": len(calls), "answers_calling": n_call, "calls": sum(c.count(tool) for c in calls), "share": round(n_call / len(calls), 4)}


def paired_eval(questions: Sequence[Mapping[str, Any]], old: Any, new: Any, run_pairs: RunPairs, n_samples: int = N_SAMPLES, temperature: float = TEMPERATURE, step: int = 0,
                tool: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """each question answered ``n_samples`` times (sampled at ``temperature``) under both libraries (one batch), paired by seed ->
    {type: {changed, n, mean_old, mean_new, net, samples}}: ``n`` = ``changed`` = the number of evaluated (affected) questions of the type, ``mean_*`` = the mean over them of each
    question's mean correctness, ``net`` = sum over the questions of (mean new - mean old) = n * (mean_new - mean_old), in question-equivalents.
    Logging only (the adoption rule does not use it): when ``tool`` (the tool the change touches) is given and the runner reports the tools each answer called, ``tool_calls`` =
    {"tool", "new": {answers, answers_calling, calls, share}, "old": {...}} per type, over all questions and samples."""
    qs = list(questions)
    n_samples = max(1, int(n_samples))
    flat = [(q, sampling_spec(step, q["qid"], k, temperature)) for q in qs for k in range(n_samples)]
    res = list(run_pairs([(q, str(old), sp) for q, sp in flat] + [(q, str(new), sp) for q, sp in flat]))
    a, b = res[:len(flat)], res[len(flat):]
    if len(a) != len(flat) or len(b) != len(flat):
        raise RuntimeError(f"the runner returned {len(a)} / {len(b)} results for {len(flat)} episodes ({len(qs)} questions x {n_samples} samples)")
    ua, ub = [_unpack(r) for r in a], [_unpack(r) for r in b]
    a, b = [r[0] for r in ua], [r[0] for r in ub]
    ca, cb = [r[1] for r in ua], [r[1] for r in ub]
    per: Dict[str, Dict[str, Any]] = {}
    calls_of: Dict[str, Tuple[List[Optional[List[str]]], List[Optional[List[str]]]]] = {}
    for i, q in enumerate(qs):
        x, y = a[i * n_samples:(i + 1) * n_samples], b[i * n_samples:(i + 1) * n_samples]
        p = per.setdefault(type_of(q), {"changed": 0, "_old": 0.0, "_new": 0.0})
        p["changed"] += 1
        p["_old"] += sum(map(float, x))
        p["_new"] += sum(map(float, y))
        co = calls_of.setdefault(type_of(q), ([], []))
        co[0].extend(ca[i * n_samples:(i + 1) * n_samples])
        co[1].extend(cb[i * n_samples:(i + 1) * n_samples])
    for p in per.values():
        n = p["changed"]
        old_total, new_total = p.pop("_old"), p.pop("_new")               # correct answers summed over the type's questions and samples (exact)
        p["n"], p["samples"] = n, n_samples
        p["net"] = round((new_total - old_total) / n_samples, 6)         # from the unrounded totals: the displayed means below are rounded, the net is not rebuilt from them
        p["mean_old"], p["mean_new"] = round(old_total / (n * n_samples), 4), round(new_total / (n * n_samples), 4)
    if tool:
        for t, (co, cn) in calls_of.items():
            new_st, old_st = _call_stats(cn, tool), _call_stats(co, tool)
            if new_st is not None:
                per[t]["tool_calls"] = {"tool": tool, "new": new_st, "old": old_st}
    return dict(sorted(per.items()))


def _num(x: Any) -> Any:
    """an integral float as an int (so a whole-question net prints as before), anything else rounded."""
    return int(x) if float(x).is_integer() else round(float(x), 6)


def decide(per_type: Mapping[str, Mapping[str, Any]], target: str) -> Dict[str, Any]:
    """the adoption rule (question-equivalents): the TARGET type must net strictly more than 0 (any gain) and every other affected type must net > -3.  The comparisons use the RAW net
    (a sum of multiples of 1 / n_samples, 6 decimals from paired_eval); only the displayed ``net`` and the reason text are rounded."""
    if target not in per_type:
        return {"adopt": False, "net": 0, "reason": f"the change does not alter what the 4B sees on the target type {target}"}
    raw = float(per_type[target]["net"])
    net = _num(raw)
    worse = sorted(t for t, v in per_type.items() if t != target and float(v["net"]) <= OTHER_FLOOR + EPS)
    if raw <= EPS:
        return {"adopt": False, "net": net, "reason": f"target {target} net {net:+g} is not above 0"}
    if worse:
        return {"adopt": False, "net": net, "reason": f"target {target} net {net:+g}, but {worse} lose {-OTHER_FLOOR} or more"}
    return {"adopt": True, "net": net, "reason": f"target {target} net {net:+g}"}


def optimizer_report(result: Mapping[str, Any]) -> Dict[str, Any]:
    """what the optimizer is told about a gated action: per type n questions (changed) / mean old / mean new / net, the verdict and the reason -- no question, no label."""
    return {"target": result.get("target"), "adopted": bool(result.get("adopt")), "reason": result.get("reason"), "error": result.get("error"),
            "per_type": {t: {k: v[k] for k in ("changed", "mean_old", "mean_new", "net", "tool_calls") if k in v} for t, v in (result.get("per_type") or {}).items()}}


def changed_tool(action: Mapping[str, Any]) -> Optional[str]:
    """the tool whose calls the gate logs for an action: the generated tool of a generate (its name) / code change, the atomic tool of a render or description change; a hide or a
    delete leaves nothing to call (None)."""
    kind = action.get("kind")
    if kind == "generate":
        return action.get("name")
    if kind in ("code", "render", "description"):
        return action.get("tool")
    return None


def gate_one(old: Any, new: Any, target: str, valset: Sequence[Mapping[str, Any]], run_pairs: RunPairs, cache: Any = None, n_samples: int = N_SAMPLES,
             temperature: float = TEMPERATURE, step: int = 0, tool: Optional[str] = None) -> Dict[str, Any]:
    """one candidate against ``old``: affected questions, paired sampled evaluation, verdict.  ``tool``: the tool the change touches (call-rate logging only)."""
    t0 = time.time()
    aff = affected(valset, old, new, cache)
    res: Dict[str, Any] = {"target": target, "affected": aff["counts"], "affected_questions": len(aff["qids"])}
    if not aff["qids"]:
        res.update(adopt=False, net=0, per_type={}, reason="the change does not alter what the 4B sees on any validation question")
    elif target not in aff["counts"]:
        res.update(adopt=False, net=0, per_type={}, reason=f"the change does not alter what the 4B sees on the target type {target}")
    else:
        want = set(aff["qids"])
        per = paired_eval([q for q in valset if str(q["qid"]) in want], old, new, run_pairs, n_samples, temperature, step, tool)
        res.update(per_type=per, samples=max(1, int(n_samples)), temperature=float(temperature), **decide(per, target))
    res["seconds"] = round(time.time() - t0)
    return res


def gate_actions(actions: Sequence[Mapping[str, Any]], store: Any, base: Any, valset: Sequence[Mapping[str, Any]], *, run_pairs: RunPairs,
                 cache: Any = None, n_samples: int = N_SAMPLES, temperature: float = TEMPERATURE, step: int = 0) -> Dict[str, Any]:
    """gate the actions of a step in order (``n_samples`` sampled answers per question and library at ``temperature``; ``step`` goes into the sample seeds).  Each action is applied to
    the current "old" (``base`` + the actions adopted before it), evaluated against it, and, if adopted, becomes the "old" of the next.
    -> {"results": [per action: action, candidate, adopt, reason, per_type, affected, ...], "final": version path, "adopted": [versions]}
    The links are not touched (the caller switches ``current`` to ``final``)."""
    from cotap.library import versions as library

    old = Path(base)
    results, adopted = [], []
    for a in actions:
        cand = library.build_candidate(store, old, a)
        if not cand.ok:
            results.append({"action": cand.action, "candidate": None, "adopt": False, "error": cand.error, "reason": f"cannot be applied: {cand.error}", "per_type": {}})
            continue
        r = gate_one(old, cand.version, cand.action["target"], valset, run_pairs, cache, n_samples, temperature, step, changed_tool(cand.action))
        r.update(action=cand.action, candidate=cand.version.name, base=old.name, diff=library.diff(old, cand.version))
        results.append(r)
        if r["adopt"]:
            old = cand.version
            adopted.append(cand.version.name)
    return {"results": results, "final": old, "adopted": adopted}
