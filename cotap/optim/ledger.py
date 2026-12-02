"""The ledger both optimizers read: facts about the step's answers, built by the program.

Facts only: no labels, no default owner, no operator suggestions.

    overview(s)    the shared overview both optimizers read at step s (accuracy, per-type "offered" lines with call shares, one block per question that is not all-right with one line
                   per distinct answer: tools ordered by mean first-call position, " > ", "| turns X.X", "| repeat N", "| skipped X" only when > 0), the non-tool names line, the
                   memory-card directory and the card lines of the previous step
    head(s)        "STEP s (...). Tools offered ... \\n\\nLEDGER FOR STEP s:\\n<overview>": the first user message without the round instruction
    query(s, name, args)   the seven queries: rollout / compare / tool_output / tool_stats / type_errors / uncalled / card

The current step's records are handed in (``add_step``) and earlier steps are read from the trajectory directory on demand (``load_history``); the step logs come from a provider function
(the loop's in-memory log or ``<run>/coevolution/step_NNNN.json``).  Trajectory files are read in sorted order (deterministic); that order matters only for ties (two answer groups of the same
size are listed in the order of their first answer, and ``j`` of the rollout query counts in that order).  A tool or type name is known if it appears in a step loaded so far.
"""
from __future__ import annotations

import collections
import json
import re
import threading
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

CODE = {"cfp_dr_421_assessment": "dr421", "cfp_pdr_cascade": "pdr", "cfp_dr_workup": "drwk", "cfp_od_detection": "od", "cfp_retsam_segmentation": "rsam", "cfp_efiqa": "efiqa",
        "cfp_eyeq": "eyeq", "cfp_clip_ensemble": "clipE", "cfp_clip_multi_disease": "clipM", "cfp_flair": "flair", "cfp_retizero": "rzero", "cfp_openvocab_zeroshot": "ovz",
        "cfp_paired5": "p5", "cfp_glaucoma": "glc", "cfp_glaucoma_workup": "glwk", "oct_fmue_16class": "fmue", "oct_fluid_segmentation": "fluid", "oct_layer_segmentation": "layer",
        "oct_quality": "octq", "uwf_multi_disease": "uwfM", "uwf_disease_7class": "uwf7", "uwf_vessel_segmentation": "uwfV"}
DECODE = {v.lower(): k for k, v in CODE.items()}
NAREX = re.compile(r"n/a|error", re.I)
TYPE_RX = re.compile(r"(?i)^t\d\s*(cfp|oct|uwf)$")


def code(t: str) -> str:
    return CODE.get(t, t)


def calls(e: Mapping[str, Any]) -> List[str]:
    return list(dict.fromkeys(t["name"] for t in e["turns"] if t.get("kind") in ("atomic", "skill")))


def typ(e: Mapping[str, Any]) -> str:
    return f'{e["family"]} {e["modality"]}'


def short(t: Any, n: int = 40) -> str:
    t = str(t)
    return t if len(t) <= n else t[:n - 1] + "~"


def abbr(t: Any, n: int = 60) -> str:
    t = str(t)
    for a, b in ((r"(?i)nonproliferative diabetic retinopathy", "NPDR"), (r"(?i)proliferative diabetic retinopathy", "PDR"), (r"(?i)diabetic retinopathy", "DR"),
                 (r"(?i)age-related macular degeneration", "AMD"), (r"(?i)choroidal neovascularization", "CNV"), (r"(?i)diabetic macular edema", "DME")):
        t = re.sub(a, b, t)
    return short(t, n)


# =========================================================================== the overview (question text cut at 70 characters)
def overview_text(step: int, qids: Sequence[str], E: Mapping[str, Sequence[Mapping[str, Any]]], QL: int = 70) -> str:
    """the step overview text (without trailing newlines).  ``E``: qid -> the step's answers (8 per question)."""
    def pshort(t: str, n: int = 20) -> str:                    # abbreviation + 20 characters (``short`` below keeps 40)
        for a, b in ((r"(?i)nonproliferative diabetic retinopathy", "NPDR"), (r"(?i)proliferative diabetic retinopathy", "PDR"), (r"(?i)diabetic retinopathy", "DR"),
                     (r"(?i)age-related macular degeneration", "AMD"), (r"(?i)choroidal neovascularization", "CNV"), (r"(?i)diabetic macular edema", "DME")):
            t = re.sub(a, b, t)
        return t if len(t) <= n else t[:n - 1] + "~"

    missing = [i for i, q in enumerate(qids, 1) if not E[q]]          # a scheduled question without recorded answers is left out and named in one extra line
    present = [q for q in qids if E[q]]
    if not present:
        raise ValueError("no recorded answers for any question of this step")
    allE = [x for q in present for x in E[q]]
    R = collections.Counter(len(E[q]) for q in present).most_common(1)[0][0]       # answers per question (8)

    def seq(x: Mapping[str, Any]) -> List[str]:
        return [t["name"] for t in x["turns"] if t.get("kind") in ("atomic", "skill")]

    def mean(x: float) -> str:
        return f"{x:.1f}" if x == 0 or round(x, 1) > 0 else f"{x:.2f}"

    def route(v: Sequence[Mapping[str, Any]]) -> str:
        n = len(v)
        sk = sum(sum(1 for t in x["turns"] if t.get("kind") == "skipped") for x in v) / n
        pos: Dict[str, List[int]] = collections.defaultdict(list)
        for x in v:
            for t in dict.fromkeys(seq(x)):
                pos[t].append(seq(x).index(t))
        tl = sorted(pos, key=lambda t: (sum(pos[t]) / len(pos[t]), -len(pos[t]), t))
        rep = sum(1 for x in v if any(c >= 2 for c in collections.Counter(seq(x)).values()))
        return (" > ".join(f"{code(t)} {len(pos[t])}" for t in tl) or "(no tool)") + f" | turns {sum(x['n_turns'] for x in v) / n:.1f}" + (f" | repeat {rep}" if rep else "") + (f" | skipped {sk:.1f}" if sk else "")

    acc = lambda xs: sum(x["strict_exact"] for x in xs) / max(1, len(xs))      # noqa: E731
    by: Dict[str, List[str]] = collections.defaultdict(list)
    for q in present:
        by[f'{E[q][0]["family"]} {E[q][0]["modality"]}'].append(q)
    st = collections.Counter("R" if all(x["strict_exact"] for x in E[q]) else "W" if not any(x["strict_exact"] for x in E[q]) else "M" for q in present)
    out = [f"STEP {step}: {len(present)} questions x {R} answers, accuracy {acc(allE):.2f}; all right {st['R']}, mixed {st['M']}, all wrong {st['W']}.",
           "By type (questions, accuracy): " + "; ".join(f"{t} {len(v)}q {acc([x for q in v for x in E[q]]):.2f}" for t, v in sorted(by.items())),
           "On answer lines, the tools the group's answers called are listed with the number of answers that called each (executed calls), joined by \" > \" in order of the mean position of their first call within those answers.",
           ]

    def offered_line(ty: str, qs: Sequence[str]) -> str:
        eps = [x for q in qs for x in E[q]]
        off = collections.Counter(t for x in eps for t in x.get("tools_shown", []) if t not in ("finalize", "guideline_lookup"))
        cal = collections.Counter(t for x in eps for t in calls(x) if t in off)
        return f"{ty} offered: " + ", ".join(f"{code(t)} {cal[t] / len(eps):.0%}" for t in sorted(off, key=lambda t: (cal[t] / len(eps), t)))

    out += [offered_line(t, v) for t, v in sorted(by.items())]
    if missing:
        out.append(f"Coverage: {len(present)} of {len(qids)} scheduled questions have recorded answers; no recorded answers for: " + ", ".join(f"Q{i}" for i in missing) + " (left out below; the Qn numbers are unchanged).")
    bad = collections.Counter(t.get("name") for x in allE for t in x["turns"] if t.get("kind") == "invalid")
    out += ["Codes: " + ", ".join(f"{v}={k}" for k, v in CODE.items()),
            f"Calls to names that are not tools: {sum(bad.values())} in total" + (": " + ", ".join(f"{n} x{c}" for n, c in bad.most_common(10)) if bad else "") + "\n"]
    for i, q in enumerate(qids, 1):
        es = E[q]
        if not es:
            continue
        e0 = es[0]
        gt = e0["gt"]
        n = sum(int(x["strict_exact"]) for x in es)
        head = f"Q{i} {e0['family']} {e0['modality']} | {e0['question'][:QL]}"
        if n == len(es):
            tl = collections.Counter(t for x in es for t in calls(x))
            out.append(f"{head} | {len(es)}/{len(es)} right | called: " + " ".join(code(t) for t, _ in tl.most_common(5)))
            continue
        opts = " | ".join(f"{chr(65 + k)} {pshort(o)}" for k, o in enumerate(e0.get("options") or []))
        ga: Dict[Any, List[Any]] = collections.defaultdict(list)
        for x in es:
            ga[(",".join(x.get("strict_letters") or []) or "none", bool(x["strict_exact"]))].append(x)
        ans = "\n".join(f"    {a} x{len(v)}{' RIGHT' if r else ''}: " + route(v) for (a, r), v in sorted(ga.items(), key=lambda kv: (not kv[0][1], -len(kv[1]))))
        out.append(f"{head} | {opts} | correct {','.join(gt)} | {n}/{len(es)} right\n{ans}")
    return "\n".join(out)


# =========================================================================== the card lines the optimizers write
class CardLines:
    """the 1-2 lines per side per step ({"step", "side", "card", "text"}); persisted as json.  ``truncate(step)`` forgets the lines of steps >= step (a restart)."""

    def __init__(self, path: Optional[Any] = None):
        self.path = Path(path) if path else None
        self.lines: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            try:
                self.lines = [dict(x) for x in json.loads(self.path.read_text(encoding="utf-8"))]
            except (OSError, ValueError):
                self.lines = []

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(self.lines, indent=1, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)

    def add(self, new: Iterable[Mapping[str, Any]]) -> None:
        with self._lock:
            self.lines += [dict(x) for x in new]
            self.save()

    def truncate(self, step: int) -> int:
        with self._lock:
            n = len(self.lines)
            self.lines = [x for x in self.lines if x["step"] < step]
            self.save()
            return n - len(self.lines)


class Step:
    def __init__(self, s: int, qids: Sequence[str]):
        self.s = s
        self.qids = list(qids)
        self.E: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)

    def all(self) -> List[Dict[str, Any]]:
        return [e for q in self.qids for e in self.E[q]]


# =========================================================================== the data layer
class Ledger:
    """``step_qids(s)``: the question ids of step s in training order (Qn = the n-th); ``step_log(s)``: the step log dict of step s (or None); ``evidence``: the path of the evidence map;
    ``traj_dir``: the training trajectory directory (earlier steps are read from it on demand); ``cards``: the ``CardLines`` store."""

    def __init__(self, step_qids: Callable[[int], Sequence[str]], step_log: Callable[[int], Optional[Mapping[str, Any]]], evidence: Optional[Any] = None, traj_dir: Optional[Any] = None,
                 cards: Optional[CardLines] = None, rollouts: int = 8):
        self.step_qids = step_qids
        self.rollouts = int(rollouts)                    # answers per question that were sampled (cfg.rollouts): coverage is measured against it
        self.step_log = step_log
        self.traj_dir = Path(traj_dir) if traj_dir else None
        self.cards = cards if cards is not None else CardLines()
        self.steps: Dict[int, Step] = {}
        self.evidence: Dict[Any, Dict[str, Any]] = {}
        if evidence:
            for line in open(evidence, encoding="utf-8"):
                if line.strip():
                    d = json.loads(line)
                    self.evidence[(d["qid"], d["tool"])] = d

    # ---------------------------------------------------------------- loading
    def add_step(self, s: int, rows: Iterable[Mapping[str, Any]]) -> None:
        """the answers of step s (the loop's records); only the question ids of the step are kept, in the order given."""
        st = Step(s, self.step_qids(s))
        own = set(st.qids)
        for e in rows:
            if str(e.get("qid")) in own:
                st.E[str(e["qid"])].append(dict(e) if not isinstance(e, dict) else e)
        self.steps[s] = st

    def load_history(self, upto: int) -> List[int]:
        """read the steps 1..upto that are not in memory from the trajectory files (one pass; a record belongs to a step if its qid is one of the step's and ``global_steps`` == step)."""
        missing = [s for s in range(1, upto + 1) if s not in self.steps]
        if not missing or self.traj_dir is None:
            return []
        want = {s: Step(s, self.step_qids(s)) for s in missing}
        qstep = {q: s for s, st in want.items() for q in st.qids}
        for f in sorted(self.traj_dir.glob("*.jsonl")):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    e = json.loads(line)
                    q = e.get("qid")
                    s = qstep.get(q)
                    if s is not None and e.get("training", True) and int(e.get("global_steps") or s) == s:        # validation answers (training false) are never a step's rollouts
                        want[s].E[q].append(e)
        for s, st in want.items():
            self.steps[s] = st
        return missing

    def coverage(self, s: int) -> Dict[str, Any]:
        """how many of the step's scheduled questions have recorded answers (logged by the loop): {"scheduled", "with_answers", "missing": [qid], "expected_answers", "partial": {qid: n answers != the sampled number}}"""
        st = self.steps[s]
        have = {q: len(st.E[q]) for q in st.qids if st.E[q]}
        return {"scheduled": len(st.qids), "with_answers": len(have), "missing": [q for q in st.qids if q not in have], "expected_answers": self.rollouts,
                "partial": {q: n for q, n in have.items() if n != self.rollouts}}

    def meta(self, s: int) -> Mapping[str, Any]:
        return self.step_log(s) or {}

    # ---------------------------------------------------------------- basic helpers
    def tools_offered(self, s: int, ty: Optional[str] = None) -> List[str]:
        out: Dict[str, int] = collections.OrderedDict()
        for e in self.steps[s].all():
            if ty and typ(e) != ty:
                continue
            for t in e["tools_shown"]:
                if t not in ("finalize", "guideline_lookup"):
                    out[t] = out.get(t, 0) + 1
        return list(out)

    def tools_called(self, s: int) -> collections.Counter:
        return collections.Counter(t for e in self.steps[s].all() for t in calls(e))

    def types(self, s: int) -> List[str]:
        return sorted({typ(e) for e in self.steps[s].all()})

    def groups(self, s: int, qid: str):
        ga: Dict[Any, List[Any]] = collections.defaultdict(list)
        for x in self.steps[s].E[qid]:
            ga[(",".join(x.get("strict_letters") or []) or "none", bool(x["strict_exact"]))].append(x)
        return sorted(ga.items(), key=lambda kv: (not kv[0][1], -len(kv[1])))

    def ordered(self, s: int, qid: str) -> List[Dict[str, Any]]:
        """answers of a question in the order the overview lists them (RIGHT groups first, then larger groups); j = 1..8 indexes this order"""
        return [x for _, v in self.groups(s, qid) for x in v]

    def qid_of(self, s: int, q: Any):
        m = re.search(r"\d+", str(q))
        if not m:
            raise ValueError(f"cannot read question number from {q!r}")
        i = int(m.group(0))
        if not 1 <= i <= len(self.steps[s].qids):
            raise ValueError(f"question number must be 1..{len(self.steps[s].qids)}")
        return i, self.steps[s].qids[i - 1]

    def known_tools(self) -> set:
        return {t for st in self.steps.values() for e in st.all() for t in e["tools_shown"]}

    def norm_tool(self, x: Any) -> str:
        x = str(x).strip()
        if x in CODE:
            return x
        if x.lower() in DECODE:
            return DECODE[x.lower()]
        known = self.known_tools()
        if x in known:
            return x
        raise ValueError(f"unknown tool {x!r}; tools: " + ", ".join(sorted(known - {'finalize'})))

    def norm_type(self, x: Any) -> str:
        x = re.sub(r"\s+", " ", str(x).strip().upper())
        allt = {typ(e) for st in self.steps.values() for e in st.all()}
        if x in allt:
            return x
        raise ValueError(f"unknown type {x!r}; types: " + ", ".join(sorted(allt)))

    @staticmethod
    def optstr(e: Mapping[str, Any]) -> str:
        return " | ".join(f"{chr(65 + k)} {o}" for k, o in enumerate(e.get("options") or []))

    # ---------------------------------------------------------------- the overview
    def ledger(self, s: int) -> str:
        st = self.steps[s]
        return overview_text(s, st.qids, st.E)

    def tools_ever(self, s: int) -> List[str]:
        out: Dict[str, int] = collections.OrderedDict()
        for st in range(1, s + 1):
            if st not in self.steps:
                continue
            for t in self.tools_offered(st):
                out[t] = 1
        return list(out)

    def cards_line(self, s: int) -> str:
        tools = [t for t in self.tools_ever(s)]
        types = sorted({typ(e) for st in range(1, s + 1) if st in self.steps for e in self.steps[st].all()})
        lined = [f"{k}" for k in sorted({ln["card"] for ln in self.cards.lines if ln["step"] < s})]
        names = ", ".join(code(t) for t in tools)
        x = (f"Memory cards (built by the program from steps 1..{s - 1} only; read one with the card(name) query): tool cards: {names}; type cards: " + ", ".join(types) + ".")
        if lined:
            x += " Cards that also carry optimizer-written lines: " + ", ".join(lined) + "."
        return x

    def overview(self, s: int) -> str:
        """the overview + the card directory + the card lines of the previous step."""
        ledger = self.ledger(s) + "\n" + self.cards_line(s)
        prev = [ln for ln in self.cards.lines if ln["step"] < s]
        if prev:
            ps = max(ln["step"] for ln in prev)
            ledger += f"\nCard lines written by the optimizers at the previous step (step {ps}):\n" + "\n".join(f"[step {ln['step']}, {ln['side']}] ({ln['card']}) {ln['text']}" for ln in prev if ln["step"] == ps)
        return ledger

    def tools_line(self, s: int, library_before: str) -> str:
        by: Dict[str, List[str]] = collections.OrderedDict()
        for t in self.tools_offered(s):
            key = "generated" if t.startswith("gen_") else t.split("_")[0].upper()
            by.setdefault(key, []).append(code(t))
        gen = [(t, sorted({typ(e) for e in self.steps[s].all() if t in e["tools_shown"]})) for t in self.tools_offered(s) if t.startswith("gen_")]
        return ("Tools offered this step (library " + library_before + "): " + "; ".join(f"{k}: {', '.join(v)}" for k, v in by.items() if k != "generated")
                + ("; generated: " + ", ".join(f"{t} (on {'/'.join(ty)})" for t, ty in gen) if gen else "; no generated tools") + ". Every question also had guideline_lookup and finalize.")

    def head(self, s: int, library_before: str, overview: Optional[str] = None) -> str:
        """the first user message of both optimizers (without the round instruction)."""
        return f"STEP {s} (memory cards cover steps 1..{s - 1}). {self.tools_line(s, library_before)}\n\nLEDGER FOR STEP {s}:\n{self.overview(s) if overview is None else overview}"

    # ---------------------------------------------------------------- rollout rendering
    def render_rollout(self, e: Mapping[str, Any], hdr: str) -> str:
        free_rx = re.compile(r"<tool_call>.*?</tool_call>", re.S)
        out = [hdr]
        for t in e["turns"]:
            k = t.get("kind")
            a = (t.get("assistant_text") or "")
            free = free_rx.sub("", a).strip()
            line = f"  turn {t.get('turn')}: "
            if k == "finalize":
                line += (f"[said: {short(free, 400)}] " if free else "") + f"FINALIZE {t.get('arguments')}"
            elif k == "text_answer":
                line += f"final text answer: {short(free, 600)}"
            elif k in ("atomic", "skill", "guideline"):
                line += (f"[said: {short(free, 400)}] " if free else "") + f"CALL {t.get('name')} {t.get('arguments') if t.get('arguments') not in (None, '{}', {}) else ''}\n    observation: {short(t.get('observation') or '', 1500)}"
            else:
                line += f"[{k}] {short(t.get('name') or free, 200)} (not executed)"
            out.append(line)
        out.append(f"  final answer: {','.join(e.get('strict_letters') or []) or 'none'} -> {'RIGHT' if e['strict_exact'] else 'WRONG'}")
        return "\n".join(out)

    # ---------------------------------------------------------------- queries
    def q_rollout(self, s: int, q: Any, j: Any) -> str:
        i, qid = self.qid_of(s, q)
        es = self.ordered(s, qid)
        if not es:
            raise ValueError(f"Q{i} has no recorded answers in this step")
        j = int(j)
        if not 1 <= j <= len(es):
            raise ValueError(f"j must be 1..{len(es)}")
        e = es[j - 1]
        hdr = f"Q{i} {typ(e)} | {e['question']} | {self.optstr(e)} | correct {','.join(e['gt'])} | answer j={j} (j counts the {len(es)} answers in ledger order: RIGHT groups first, then larger groups first)"
        return self.render_rollout(e, hdr)

    def q_compare(self, s: int, q: Any, wrong: Any = None) -> str:
        i, qid = self.qid_of(s, q)
        gs = self.groups(s, qid)
        es = self.ordered(s, qid)
        if not es:
            raise ValueError(f"Q{i} has no recorded answers in this step")
        rights = [x for (a, r), v in gs if r for x in v]
        wrongs = [(a, v) for (a, r), v in gs if not r and (wrong is None or a == str(wrong).upper())]
        if not rights:
            return f"Q{i}: no right answer among the {len(es)}; use rollout instead."
        if not wrongs:
            return f"Q{i}: no wrong answer" + (f" with chosen letters {wrong}" if wrong else "") + f" among the {len(es)}."
        a, v = wrongs[0]
        jr = es.index(rights[0]) + 1
        jw = es.index(v[0]) + 1
        return (f"Q{i} {typ(rights[0])} | {rights[0]['question']} | {self.optstr(rights[0])} | correct {','.join(rights[0]['gt'])}\n"
                f"RIGHT answer (j={jr}) vs WRONG answer chose {a} (j={jw}; the largest wrong group, {len(v)} of {len(es)} answers)\n"
                + self.render_rollout(rights[0], "=== RIGHT ===") + "\n" + self.render_rollout(v[0], "=== WRONG ==="))

    def q_tool_output(self, s: int, q: Any, tool: Any) -> str:
        i, qid = self.qid_of(s, q)
        tool = self.norm_tool(tool)
        es = self.ordered(s, qid)
        if not es:
            raise ValueError(f"Q{i} has no recorded answers in this step")
        e0 = es[0]
        obs: Dict[str, List[int]] = collections.OrderedDict()
        for j, e in enumerate(es, 1):
            seen: set = set()
            for t in e["turns"]:
                if t.get("kind") in ("atomic", "skill") and t.get("name") == tool and t.get("observation") and t["observation"] not in seen:
                    seen.add(t["observation"])
                    obs.setdefault(t["observation"], []).append(j)
        out = [f"Q{i} {typ(e0)} | correct {','.join(e0['gt'])} | tool {tool} ({code(tool)}) | offered on this question: {'yes' if tool in e0['tools_shown'] else 'no'}"]
        ev = self.evidence.get((qid, tool))
        if obs:
            for o, js in obs.items():
                out.append(f"shown to answers j={','.join(map(str, js))} ({len(js)} of {len(es)}):\n  {short(o, 1500)}")
        else:
            out.append("no answer called this tool on this question.")
            if ev:
                out.append(f"(offline evidence-map run of the tool on this question, not shown to any answer):\n  {short(ev['output'], 1500)}")
        out.append("reader opinion: not available for this tool on this question.")
        return "\n".join(out)

    def q_uncalled(self, s: int, ty: Any, budget: int = 8000, max_q: int = 8) -> str:
        ty = self.norm_type(ty)
        st = self.steps[s]
        R = collections.Counter(len(st.E[q]) for q in st.qids if st.E[q]).most_common(1)[0][0]
        blocks = []
        qs = []
        for i, qid in enumerate(st.qids, 1):
            es = st.E[qid]
            if es and typ(es[0]) == ty:
                nw = sum(1 for x in es if not x["strict_exact"])
                if nw:
                    qs.append((nw, i, qid))
        qs.sort(key=lambda t: (-t[0], t[1]))
        total = len(qs)
        qs = qs[:max_q]
        for nw, i, qid in qs:
            es = st.E[qid]
            e0 = es[0]
            cnt = collections.Counter(t for x in es for t in calls(x))
            off = [t for t in e0["tools_shown"] if t not in ("finalize", "guideline_lookup")]
            lines = [f"Q{i} {ty} | {short(e0['question'], 70)} | {self.optstr(e0)} | correct {','.join(e0['gt'])} | {len(es) - nw}/{len(es)} right ({nw} wrong)"]
            unc = [t for t in off if cnt[t] <= 1]
            if not unc:
                lines.append(f"  every offered tool was called by 2 or more of the {len(es)} answers.")
            for t in unc:
                obs = None
                if cnt[t] == 1:
                    obs = next((tt["observation"] for x in es for tt in x["turns"] if tt.get("kind") in ("atomic", "skill") and tt.get("name") == t and tt.get("observation")), None)
                ev = self.evidence.get((qid, t))
                if obs is None and ev:
                    obs = ev["output"]
                lines.append(f"  {code(t)} (called by {cnt[t]} of {len(es)}): " + (short(obs.replace("\n", " "), 300) if obs else "no stored output"))
            blocks.append("\n".join(lines))
        head = (f"uncalled {ty}: wrong questions of this type this step: {total}; shown (most wrong answers first, at most {max_q}): {len(qs)}. Tools listed were called by at most 1 of the {R} answers; "
                f"text is the tool's stored output on that question (truncated to 300 characters).")
        out = [head]
        used = len(head)
        for k, b in enumerate(blocks):
            if used + len(b) > budget:
                out.append(f"(output limit reached; {len(blocks) - k} more question(s) not shown)")
                break
            out.append(b)
            used += len(b)
        if not blocks:
            out.append("no wrong question of this type this step.")
        return "\n".join(out)

    def _stats(self, eps: Sequence[Mapping[str, Any]], tool: str) -> str:
        off = [e for e in eps if tool in e["tools_shown"]]
        if not off:
            return "tool not offered on this type in these steps"
        c = [e for e in off if tool in calls(e)]
        n = [e for e in off if tool not in calls(e)]
        acc = lambda xs: f"{sum(x['strict_exact'] for x in xs) / len(xs):.2f}" if xs else "-"      # noqa: E731
        byq: Dict[str, Any] = collections.defaultdict(lambda: ([], []))
        for e in off:
            byq[e["qid"]][0 if tool in calls(e) else 1].append(e)
        mix = [v for v in byq.values() if v[0] and v[1]]
        mc = [x for v in mix for x in v[0]]
        mn = [x for v in mix for x in v[1]]
        return (f"{len(off)} answers offered the tool; called in {len(c)} ({len(c) / len(off):.0%}); accuracy when called {acc(c)} (n={len(c)}) vs not called {acc(n)} (n={len(n)}); "
                f"within the same question ({len(mix)} questions with both): called {acc(mc)} (n={len(mc)}) vs not called {acc(mn)} (n={len(mn)})")

    def q_tool_stats(self, s: int, tool: Any, ty: Any) -> str:
        tool = self.norm_tool(tool)
        ty = self.norm_type(ty)
        this = [e for e in self.steps[s].all() if typ(e) == ty]
        earlier = [e for st in range(1, s) if st in self.steps for e in self.steps[st].all() if typ(e) == ty]
        return (f"tool_stats {tool} ({code(tool)}) on {ty}\nthis step (step {s}): {self._stats(this, tool)}\n"
                + (f"earlier steps (1..{s - 1}): {self._stats(earlier, tool)}" if s > 1 else "earlier steps: none"))

    @staticmethod
    def _pair(e: Mapping[str, Any]) -> str:
        gt = " + ".join(abbr(x) for x in e["gt_text"]) if isinstance(e["gt_text"], list) else abbr(e["gt_text"])
        pr = " + ".join(abbr(x) for x in (e.get("pred_text_strict") or [])) or "no valid answer"
        return f"{gt} -> {pr}"

    def _errs(self, eps: Sequence[Mapping[str, Any]], cap: int = 40) -> str:
        w = [e for e in eps if not e["strict_exact"]]
        c = collections.Counter(self._pair(e) for e in w)
        lines = [f"  {k}: {v}" for k, v in c.most_common(cap)]
        if len(c) > cap:
            lines.append(f"  (+{len(c) - cap} more pairs, {sum(v for _, v in c.most_common()[cap:])} answers)")
        return f"{len(w)} wrong of {len(eps)} answers" + ("\n" + "\n".join(lines) if lines else "")

    def q_type_errors(self, s: int, ty: Any) -> str:
        ty = self.norm_type(ty)
        this = [e for e in self.steps[s].all() if typ(e) == ty]
        earlier = [e for st in range(1, s) if st in self.steps for e in self.steps[st].all() if typ(e) == ty]
        return (f"type_errors {ty} (correct -> chosen: number of answers)\nthis step (step {s}): {self._errs(this)}\n"
                + (f"earlier steps (1..{s - 1}): {self._errs(earlier)}" if s > 1 else "earlier steps: none"))

    # ---------------------------------------------------------------- memory cards (earlier steps only)
    @staticmethod
    def _has(x: Any, tool: str) -> bool:
        if isinstance(x, dict):
            return tool in x
        return any(tool == i or (isinstance(i, (list, tuple)) and tool in i) for i in (x or []))

    def _outcome_line(self, s: int, o: Mapping[str, Any], what: str) -> str:
        pt = (o.get("per_type") or {})
        v = pt.get(o["target"]) or (next(iter(pt.values())) if pt else {})
        val = f"validation {v.get('mean_old', 0):.3f} -> {v.get('mean_new', 0):.3f}, net {v.get('net', 0):+g}" if v else "no validation"
        return f"  step {s}: {what} (target {o['target']}): {'ADOPTED' if o['adopted'] else 'rejected'} - {o['reason']}; {val}"

    def card_lines_for(self, name: str, s: int) -> List[str]:
        return [f"  [step {ln['step']}, {ln['side']}] {ln['text']}" for ln in self.cards.lines if ln["card"] == name and ln["step"] < s]

    def _outcomes(self, st: int) -> List[Mapping[str, Any]]:
        return (self.meta(st).get("gate") or {}).get("outcomes") or []

    def card_tool(self, s: int, tool: str) -> str:
        earlier = [st for st in range(1, s) if st in self.steps]
        off_types = sorted({typ(e) for st in earlier for e in self.steps[st].all() if tool in e["tools_shown"]})
        out = [f"TOOL CARD {tool}{'' if code(tool) == tool else ' (' + code(tool) + ')'} - steps 1..{s - 1}; facts only (op names and status are as recorded in the run; notes were written by the model optimizer at earlier steps of this run)"]
        if not off_types:
            return "\n".join(out + ["  not offered in any earlier step"])
        out.append("Per type, per step: call rate / accuracy when called (number of calls):")
        for ty in off_types:
            cells = []
            for st in earlier:
                off = [e for e in self.steps[st].all() if typ(e) == ty and tool in e["tools_shown"]]
                if not off:
                    cells.append(f"s{st} -")
                    continue
                c = [e for e in off if tool in calls(e)]
                cells.append(f"s{st} {len(c) / len(off):.0%}/" + (f"{sum(x['strict_exact'] for x in c) / len(c):.0%} (n={len(c)})" if c else "- (n=0)"))
            out.append(f"  {ty}: " + " | ".join(cells))
        na = []
        for st in earlier:
            tot = 0
            hit = []
            for e in self.steps[st].all():
                for t in e["turns"]:
                    if t.get("kind") in ("atomic", "skill") and t.get("name") == tool and t.get("observation"):
                        tot += 1
                        m = NAREX.search(t["observation"])
                        if m:
                            hit.append(t["observation"][max(0, m.start() - 50): m.end() + 50].replace("\n", " "))
            if hit:
                na.append(f"  step {st}: {len(hit)} of {tot} outputs contain n/a or error, e.g. \"...{hit[0]}...\"")
        out.append("Outputs containing n/a or error:" + ("\n" + "\n".join(na) if na else " none in steps " + f"1..{s - 1}"))
        ch = []
        for st in earlier:
            for o in self._outcomes(st):
                d = o["diff"]
                kinds = []
                if tool in (d.get("generated_added") or []):
                    kinds.append("tool added")
                if tool in (d.get("generated_changed") or []):
                    kinds.append("tool code changed")
                if tool in (d.get("generated_removed") or []):
                    kinds.append("tool removed")
                if tool in (d.get("descriptions_changed") or []):
                    kinds.append("description changed")
                if self._has(d.get("render_changed"), tool):
                    kinds.append("output rendering changed")
                if self._has(d.get("scope_changed"), tool):
                    kinds.append("scope (hidden/shown on types) changed")
                if self._has(d.get("deleted_added"), tool):
                    kinds.append("deleted")
                if kinds:
                    ch.append(self._outcome_line(st, o, ", ".join(kinds)))
        out.append("Library changes involving this tool (adopted or rejected by the validation gate):" + ("\n" + "\n".join(ch) if ch else " none"))
        out.append("Notes written on this tool: none")
        sl = self.card_lines_for(tool, s) + self.card_lines_for(code(tool), s)
        if sl:
            out.append("Optimizer-written lines:\n" + "\n".join(sl))
        return "\n".join(out)

    def card_type(self, s: int, ty: str) -> str:
        earlier = [st for st in range(1, s) if st in self.steps]
        out = [f"TYPE CARD {ty} - steps 1..{s - 1}; facts only"]
        acc = []
        for st in earlier:
            eps = [e for e in self.steps[st].all() if typ(e) == ty]
            if eps:
                acc.append(f"s{st} {sum(e['strict_exact'] for e in eps) / len(eps):.2f} ({len({e['qid'] for e in eps})}q)")
            else:
                acc.append(f"s{st} -")
        out.append("Accuracy per earlier step: " + " | ".join(acc))
        eps = [e for st in earlier for e in self.steps[st].all() if typ(e) == ty]
        out.append("Top 'correct -> chosen' wrong pairs over these steps: " + self._errs(eps, cap=8))
        ch = []
        for st in earlier:
            for o in self._outcomes(st):
                if o["target"] == ty:
                    d = o["diff"]
                    kinds = []
                    for k, lab in (("generated_added", "tool added"), ("generated_changed", "tool code changed"), ("generated_removed", "tool removed"), ("descriptions_changed", "description changed"),
                                   ("render_changed", "rendering changed"), ("scope_changed", "scope changed"), ("deleted_added", "deleted")):
                        if d.get(k):
                            kinds.append(lab + " " + (",".join(d[k]) if not isinstance(d[k], dict) else ",".join(d[k])))
                    ch.append(self._outcome_line(st, o, "; ".join(kinds) or "change"))
        out.append("Library changes aimed at this type (last 6):" + ("\n" + "\n".join(ch[-6:]) if ch else " none"))
        out.append("Notes for this type (last 5): none")
        sl = self.card_lines_for(ty, s)
        if sl:
            out.append("Optimizer-written lines:\n" + "\n".join(sl))
        return "\n".join(out)

    def q_card(self, s: int, name: Any) -> str:
        name = str(name).strip()
        try:
            return self.card_type(s, self.norm_type(name)) if TYPE_RX.match(name) else self.card_tool(s, self.norm_tool(name))
        except ValueError as ex:
            raise ValueError(f"no such card: {ex}")

    # ---------------------------------------------------------------- dispatcher
    ARGS = {"rollout": ("q", "j"), "compare": ("q",), "tool_output": ("q", "tool"), "tool_stats": ("tool", "type"), "type_errors": ("type",), "uncalled": ("type",), "card": ("name",)}

    def query(self, s: int, name: str, args: Any) -> str:
        if name not in self.ARGS:
            raise ValueError(f"unknown query {name!r}; allowed: {', '.join(self.ARGS)}")
        if not isinstance(args, dict):
            raise ValueError("args must be an object")
        for k in self.ARGS[name]:
            if k not in args:
                raise ValueError(f"query {name} needs arg {k!r}")
        if name == "rollout":
            return self.q_rollout(s, args["q"], args["j"])
        if name == "compare":
            return self.q_compare(s, args["q"], args.get("wrong"))
        if name == "tool_output":
            return self.q_tool_output(s, args["q"], args["tool"])
        if name == "tool_stats":
            return self.q_tool_stats(s, args["tool"], args["type"])
        if name == "type_errors":
            return self.q_type_errors(s, args["type"])
        if name == "uncalled":
            return self.q_uncalled(s, args["type"])
        return self.q_card(s, args["name"])
