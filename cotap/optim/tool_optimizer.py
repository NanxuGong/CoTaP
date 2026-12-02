"""The tool optimizer: turns the tool side's operations of a step into candidate changes of the tool library and checks them by program.

The communication between the two optimizers (``communication.py``) decides, per step, what to do with the library (generate / modify code / render / describe / hide / delete).  This module
designs the new or revised tools with the language model, runs the program checks on everything the model wrote, applies conflict rule (b) (a delete, or a hide on a taught type, is postponed one
step when the policy side uses the tool this step) and hands the candidates to the gate.  One step runs in a background thread (CPU and the language model only; the policy and the gate are not touched):

    opt = ToolOptimizer(work_dir, train_questions, llm_call=...)       # once per run
    opt.start(step, state, plan)   # decision + design + checks of the step, in a thread
    result = opt.wait()            # the step boundary: the result of the step
    #   result.candidates -> the gate (gate.py)

    design     generate / modify code / render: one round, a second only when the program check fails (errors, a constant tool, a bad description, a direct conclusion in a generated tool's
               output, option letters, "n/a" in most outputs, label access in the code).  A render of an atomic tool is checked differently (``check_render``).
    other      description edits: a failed check gets one rewrite
    output     ``ToolResult.candidates``: ``CandidateAction`` objects.  Each carries ``action`` (the dict ``versions.apply_action`` takes) and ``write(lib_dir)`` that applies it to a
               library version directory.

The tool namespace ``hx`` is ``cotap.tools.runtime.hx`` by default (any object with fields / field / mask_area / MASK_NAMES works: tests pass a fake).  Tool code never sees a label: the
namespace has no dev_labeled / task_questions / _Q, and ``label_access`` rejects code that mentions them.  The labels used here (the data card, the medians in the check feedback) come
from the training questions only.
"""
from __future__ import annotations

import ast
import collections
import concurrent.futures as cf
import copy
import json
import re
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from cotap.optim import llm as LLM

LlmCall = Callable[[str, str, str], Optional[str]]

# --------------------------------------------------------------------------- the content rules
STATS_IN_TEXT = re.compile(r"\b\d+\s*(?:of|/|out of)\s*\d+\b|\d+(?:\.\d+)?\s*%|\b(?:precision|accuracy|correct in|were correct)\b", re.I)    # no training-set statistics
DECISION_WORDS = re.compile(r"\b(should|must|do not|don't|never|always|ensure|select|choose|prefer|only if|unless|map(?:ped)? to|confirm)\b", re.I)
#: forbidden in the render output: a DIRECT CONCLUSION.  Probabilities, numbers, percentages, "likely", "confidence" are allowed (a tool may print what it measured).
CONCLUSION_RE = re.compile(r"\bthe\s+(?:final\s+|correct\s+)?answer\s+is\b|\banswer\s*:|\b(?:final|correct)\s+answer\b|\bdiagnosis\s*:|\bthe\s+diagnosis\s+is\b|"
                           r"\bthe\s+correct\s+(?:option|choice)\b|\bcorrect\s+(?:option|choice)\s*:", re.I)
#: "no value" markers of a generated tool's output (the n/a check): n/a, not available, unavailable, a printed nan / null, an empty value
UNAVAILABLE_RE = re.compile(r"(?i:\bn\s*/\s*a\b|\bnot\s+available\b|\bunavailable\b)|[=:(\[,][ \t]*(?:NaN|nan|null)\b|"
                            r"[=:][ \t]*(?:[;,)\]|]|$)|\(\s*\)|\[\s*\]|\{\s*\}", re.M)       # "none" / None is a measured absence (hemorrhage=none), not a missing value
UNAVAILABLE_MAX_SHARE = 0.5                   # more than this share of a tool's outputs with a "no value" marker fails the check
LETTER_RE = re.compile(r"(?i:\b(?:option|answer|choice|letter)s?\b[\s:=\-]*\(?[A-H]\b)|(?<![A-Za-z0-9])\([A-H]\)(?![A-Za-z0-9])")             # an option letter in the render output
FORBIDDEN_NAMES = ("dev_labeled", "task_questions", "_Q", "_VAL")             # as in the tool runtime: never in the tool namespace
LABEL_WORDS = ("train.jsonl", "valset")                                         # any string constant of the code that names a label file
LABEL_PATH_FUNCS = {"open", "load", "loads", "read_text", "read_bytes", "Path", "read_csv", "read_json", "read_parquet", "glob", "listdir", "walk", "scandir"}
TASK_RE = re.compile(r"(T[1-7])[ :_]+(CFP|OCT|UWF)", re.I)
MODALITY_OF_PREFIX = {"cfp_": "CFP", "oct_": "OCT", "uwf_": "UWF"}

CLINICAL_REFERENCE = """ (use these definitions, do not invent others):
- ICDR DR grades: no DR = no abnormalities; mild NPDR = microaneurysms only; moderate NPDR = more than microaneurysms but less than severe;
  severe NPDR (4-2-1 rule) = >20 intraretinal hemorrhages in each of 4 quadrants, or venous beading in >=2 quadrants, or IRMA in >=1 quadrant, and no PDR;
  PDR = neovascularization (disc or elsewhere) and/or vitreous / preretinal hemorrhage.  Laser scars indicate treated (often proliferative) DR.
- Glaucoma: enlarged cup (vertical cup-to-disc ratio typically >= 0.6-0.7 or asymmetry), neuroretinal rim thinning (ISNT rule violated), notching, disc hemorrhage, RNFL defects.
- AMD: drusen at the macula (intermediate drusen 63-125 um, large > 125 um), pigment changes, geographic atrophy, or neovascular signs (hemorrhage, exudate) at the macula.
- Hypertensive retinopathy: arteriolar narrowing (LOWER artery-to-vein ratio), AV nicking, flame hemorrhages, cotton-wool spots.  Pathological myopia: tessellation, peripapillary atrophy, chorioretinal atrophy."""

#: what a new or revised generated tool can read, per modality (design prompt; the data card's tail says the same for its modality).
VISUAL_MATERIALS = {
    "CFP": "the colour fundus image (hx.image); crops by box -- the optic-disc and fovea boxes (hx.od_box, hx.fovea_box) or any box you compute (hx.crop); enhancement (hx.green_clahe, hx.tiles); "
           "RetSAM masks (hx.mask, hx.mask_area, names in hx.MASK_NAMES) and RetSAM measurements (hx.retsam_analysis: vCDR, vessel AVR, lesion counts ...); the fundus CLIP scored with texts "
           "you write (hx.clip_scores); the outputs of the CFP atomic tools (hx.tool_output, hx.fields)",
    "OCT": "the OCT B-scan (hx.image: grey values); crops by pixel coordinates you compute (hx.crop); enhancement (hx.green_clahe is local-contrast enhancement on a grey scan, hx.tiles); "
           "numpy / cv2 pixel measurements on the scan or a crop (intensity profiles, thresholds, connected components); the outputs of the OCT atomic tools (hx.tool_output, hx.fields).  "
           "NOT available: optic-disc / fovea boxes (None), RetSAM masks and measurements (none: hx.mask is None, hx.mask_area raises), the fundus CLIP (CFP only)",
    "UWF": "the ultra-widefield fundus image (hx.image, colour); crops by pixel coordinates you compute (hx.crop); enhancement (hx.green_clahe, the usual enhancement for small red lesions, hx.tiles); "
           "numpy / cv2 pixel measurements on the image or a crop; the outputs of the UWF atomic tools (hx.tool_output, hx.fields).  "
           "NOT available: optic-disc / fovea boxes (None), RetSAM masks and measurements (none: hx.mask is None, hx.mask_area raises), the fundus CLIP (CFP only)",
}


@dataclass
class ToolSettings:
    max_actions: int = 3
    design_rounds: int = 2               # one round; the second only when the program check fails
    gen_desc_max: int = 600              # DESCRIPTION of a generated tool
    desc_max: int = 600                  # a description edit of an atomic tool
    render_max: int = 300                # characters of render(...)
    error_frac: float = 0.2              # more errors than this share of the type's training questions fails the check
    check_workers: int = 4
    card_top: int = 80                   # fields listed in a data card (at most card_per_group per group of sibling fields)
    card_per_group: int = 4


# --------------------------------------------------------------------------- program checks on text and code
def norm_task(x: Any) -> Optional[str]:
    """'T4 CFP' from 'T4 CFP' / 'T4:CFP' / 't4_cfp'; None when it is not a type."""
    m = TASK_RE.fullmatch(str(x or "").strip())
    return f"{m.group(1).upper()} {m.group(2).upper()}" if m else None


def check_description(text: str, limit: int) -> Optional[str]:
    """None, or why a description breaks the rules (length, decision wording, training-set statistics)."""
    t = str(text or "")
    if not (0 < len(t) <= limit):
        return f"description must be 1..{limit} characters"
    m = DECISION_WORDS.search(t)
    if m:
        return f"descriptions state facts only; found decision wording '{m.group(0)}'"
    s = STATS_IN_TEXT.search(t)
    if s:
        return f"descriptions contain no training-set statistics; found '{s.group(0)}'"
    return None


def conclusion_words(text: str) -> List[str]:
    """every direct conclusion in a render output ("the answer is", "answer:", "diagnosis:", "the correct option" ...; case-insensitive).  Probabilities, numbers, percentages,
    "likely" and "confidence" are NOT conclusions: a tool may print what it measured."""
    return [re.sub(r"\s+", " ", m.group(0)).lower() for m in CONCLUSION_RE.finditer(str(text))]


def conclusion_wording(text: str) -> Optional[str]:
    """the first direct conclusion of a render output, or None."""
    return next(iter(conclusion_words(text)), None)


def unavailable_markers(text: str) -> List[str]:
    """the "no value" markers in one tool output: n/a, not available, unavailable, a printed nan / null, an empty value (key=; key: , (), []), or an empty output."""
    t = str(text)
    if not t.strip():
        return ["(empty output)"]
    return [re.sub(r"\s+", " ", m.group(0)).strip() or m.group(0) for m in UNAVAILABLE_RE.finditer(t)]


def apply_check(code: str, kind: str) -> Optional[str]:
    """None, or why the library would refuse this code when it applies the action (``versions.validate_tool_source`` / ``validate_render_source``).  Run in the design check
    too, so such a failure gets the retry instead of surfacing only at the gate."""
    try:
        from cotap.library import versions
    except Exception:      # noqa: BLE001  (unit tests run without the runtime)
        return None
    return versions.validate_tool_source(code) if kind == "tool" else versions.validate_render_source(code)


def label_access(code: str) -> Optional[str]:
    """None, or why the tool code may reach labels: it names dev_labeled / task_questions / _Q / _VAL, a private attribute of hx, a label key, or opens a path with
    train.jsonl / valset / questions in it.  (A syntax error is reported too: the code cannot be checked.)"""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"the code does not parse: {e.msg} (line {e.lineno})"
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id in FORBIDDEN_NAMES:
            return f"the code references '{n.id}': a tool has no label access"
        if isinstance(n, ast.Attribute):
            if n.attr in FORBIDDEN_NAMES:
                return f"the code references '{n.attr}': a tool has no label access"
            if isinstance(n.value, ast.Name) and n.value.id == "hx" and n.attr.startswith("_"):
                return f"the code reads the private attribute hx.{n.attr}: use the documented primitives only"
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            low = n.value.lower()
            if any(w in low for w in LABEL_WORDS) or "gt_letters" in low or "dev_labeled" in low or "task_questions" in low:
                return f"the code mentions a label source ({n.value[:40]!r}): a tool has no label access"
        if isinstance(n, ast.Call):
            f = n.func
            name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
            if name in LABEL_PATH_FUNCS:
                for c in ast.walk(n):
                    if isinstance(c, ast.Constant) and isinstance(c.value, str) and "questions" in c.value.lower():
                        return f"the code opens a path containing 'questions' ({c.value[:40]!r}): a tool has no label access"
    return None


# --------------------------------------------------------------------------- render of an ATOMIC tool: static check and restricted execution
RENDER_IMPORTS = ("math", "re")
RENDER_MAX = 800
RENDER_BUILTINS = ("abs", "all", "any", "bool", "chr", "dict", "divmod", "enumerate", "filter", "float", "format", "int", "isinstance", "len", "list", "map", "max", "min", "ord", "pow",
                   "range", "repr", "reversed", "round", "set", "sorted", "str", "sum", "tuple", "zip", "Exception", "KeyError", "ValueError", "TypeError", "IndexError", "AttributeError",
                   "ZeroDivisionError")
RENDER_BANNED = ("open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input", "breakpoint", "getattr", "setattr", "delattr", "hx", "os", "sys", "subprocess",
                 "socket", "requests", "urllib", "pathlib", "shutil", "builtins", "importlib")


def render_static_check(code: str) -> Optional[str]:
    """None, or why this atomic-render source is rejected: it must define render(record) and use only the record, math and re (no hx, no file / network access, no private attributes,
    no name that is not defined in the code or one of the few pure builtins)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"the code does not parse: {e.msg} (line {e.lineno})"
    bound: Set[str] = set()
    loads: List[str] = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name not in RENDER_IMPORTS:
                    return f"imports are limited to math and re (found 'import {a.name}')"
                bound.add(a.asname or a.name)
        elif isinstance(n, ast.ImportFrom):
            if n.module not in RENDER_IMPORTS or n.level:
                return f"imports are limited to math and re (found 'from {'.' * n.level}{n.module} import ...')"
            bound.update(a.asname or a.name for a in n.names)
        elif isinstance(n, (ast.ClassDef, ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await)):
            return f"{type(n).__name__} is not allowed in a render"
        elif isinstance(n, ast.Name):
            if n.id in RENDER_BANNED:
                return f"the code uses '{n.id}': a render has no hx, file or network access"
            if isinstance(n.ctx, ast.Load):
                loads.append(n.id)
            else:
                bound.add(n.id)
        elif isinstance(n, ast.arg):
            bound.add(n.arg)
        elif isinstance(n, ast.FunctionDef):
            bound.add(n.name)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
        elif isinstance(n, ast.Attribute) and n.attr.startswith("_"):
            return f"the code reads the private attribute '.{n.attr}'"
    undefined = sorted({x for x in loads if x not in bound and x not in RENDER_BUILTINS})
    if undefined:
        return f"a render may use only its record, math and re: undefined name(s) {undefined}"
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "render"), None)
    if fn is None or len(fn.args.args) != 1:
        return "the code must define render(record) with exactly one parameter"
    return None


def exec_render(code: str) -> Dict[str, Any]:
    """execute an atomic-render source with restricted builtins and an import hook that only lets math and re in; -> its globals."""
    import builtins

    safe: Dict[str, Any] = {n: getattr(builtins, n) for n in RENDER_BUILTINS}

    def _import(name, globals=None, locals=None, fromlist=(), level=0):      # noqa: A002
        if name not in RENDER_IMPORTS or level:
            raise ImportError(f"import of {name!r} is not allowed in a render")
        return builtins.__import__(name, globals, locals, fromlist, level)

    safe["__import__"] = _import
    ns: Dict[str, Any] = {"__builtins__": safe, "__name__": "atomic_render"}
    exec(compile(code, "render.py", "exec"), ns)
    return ns


def new_matches(rx: "re.Pattern[str]", new: str, original: str) -> List[str]:
    """matches of ``rx`` in the new text that the original rendering does not contain (a tool's own measurements are not the designer's wording)."""
    low = original.lower()
    return [m.group(0) for m in rx.finditer(new) if m.group(0).lower() not in low]


def record_of(x: Any) -> Any:
    """the raw record of a tool_record result: a dict as it is, a JSON string parsed; None when there is none."""
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except ValueError:
            return None
    return x or None


def pretty_record(x: Any, limit: int = 3000) -> str:
    return (x if isinstance(x, str) else json.dumps(x, indent=1, ensure_ascii=False, default=str))[:limit]


# --------------------------------------------------------------------------- data card (no per-label medians)
def canon(task: str, opt: str) -> str:
    """the canonical label of an option text (task 'T4:CFP' or 'T4 CFP')."""
    task = re.split(r"[ :]", task)[0]
    o = opt.lower()
    if task == "T4":
        for k in ("no", "mild", "moderate", "severe", "proliferative"):
            if re.search(r"\bno\b|no any|without", o) and k == "no":
                return "no DR"
            if k != "no" and k in o:
                return {"mild": "mild NPDR", "moderate": "moderate NPDR", "severe": "severe NPDR", "proliferative": "PDR"}[k]
        return o
    if task == "T7" or o.strip().rstrip(".") in ("yes", "no"):
        return "yes" if o.strip().startswith("yes") else ("no" if o.strip().startswith("no") else o)
    if task != "T3":
        return re.sub(r"[^a-z0-9 ]", "", o).strip()
    for k, v in (("diabetic", "DR"), ("macular degeneration", "AMD"), ("hypertensive", "hypertensive retinopathy"), ("myopia", "pathological myopia"), ("glaucoma", "glaucoma"),
                 ("cupping", "glaucoma"), ("cataract", "cataract"), ("no abnormality", "normal"), ("other abnormalities", "other"), ("laser", "laser scar"), ("retinitis", "retinitis")):
        if k in o:
            return v
    return re.sub(r"[^a-z0-9 ]", "", o).strip()


def _rng(v: Sequence[float], nd: int = 4) -> List[float]:
    a = np.asarray(v, float)
    a = a[~np.isnan(a)]
    return [round(float(x), nd) for x in (a.min(), np.median(a), a.max())] if len(a) else []


CARD_VERSION = "1"      # bump when the data card format changes; cards cached by another version are rebuilt


def build_card(task: str, questions: Sequence[Mapping[str, Any]], hx: Any, top: int = 80, workers: int = 8, mask_sample: int = 60, per_group: int = 4) -> str:
    """Data card of one type from its TRAINING questions: field paths and overall value ranges only -- no label, no label-based ranking.  The numeric fields present on >= 80% of the
    images and not constant, at most ``per_group`` of each group of sibling fields (same path up to the last dot) and ``top`` in all, ordered by NAME, each with its overall
    [min, median, max]; the mask areas with their overall range (of an evenly spaced sample of at most ``mask_sample`` questions: reading the masks is the slow part).
    ``task``: 'T4:CFP' or 'T4 CFP'."""
    t = norm_task(task)
    fam, mod = t.split()
    mask_names = [m for m in hx.MASK_NAMES if m not in ("fundus_mask", "od_oc_mask", "artery_vein_mask")] if mod == "CFP" else []
    step = max(1, len(questions) // mask_sample)                  # the mask areas (PNG reads) of an evenly spaced sample of the questions are enough for their overall ranges

    def one(iq: Tuple[int, Mapping[str, Any]]) -> Tuple[Dict[str, float], Dict[str, float]]:
        i, q = iq
        return hx.fields(q["qid"]), ({m: hx.mask_area(q["qid"], m) for m in mask_names} if i % step == 0 else {})

    with cf.ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(one, enumerate(questions)))
    keys = collections.Counter(k for r in rows for k in r[0])
    keys = sorted(k for k, c in keys.items() if c >= 0.8 * len(rows))
    best: List[str] = []
    per: collections.Counter = collections.Counter()
    for k in keys:
        v = np.array([r[0].get(k, np.nan) for r in rows])
        if (~np.isnan(v)).sum() < 10 or np.nanstd(v) == 0:
            continue
        g = k.rsplit(".", 1)[0]
        if per[g] < per_group:
            per[g] += 1
            best.append(k)
    best = best[:top]
    L = [f"DATA CARD ({t}, {len(rows)} training questions).",
         "Numeric fields (path -> overall [min, median, max] over these images; ordered by name, a sample of each group of sibling fields)  [read with hx.field(qid, path)]:"]
    for k in best:
        L.append(f"  {k}   range {_rng([r[0].get(k, np.nan) for r in rows])}")
    L.append("Mask areas (fraction of the fundus) -- overall [min, median, max]  [hx.mask_area(qid, name)]:")
    if mod != "CFP":
        L.append(f"  (none: there are no RetSAM masks or measurements for {mod} images -- hx.mask is None, hx.mask_area raises)")
    for m in mask_names:
        r_ = _rng([r[1][m] for r in rows if r[1]], 5)
        if r_ and r_[2] > 0:
            L.append(f"  {m}   range {r_}")
    L.append(f"(There are {len(keys)} numeric fields in total; hx.fields(qid) lists all of them for one image.)")
    L.append(f"What {mod} offers: {VISUAL_MATERIALS[mod]}.")
    return "\n".join(L)


# --------------------------------------------------------------------------- candidate actions
@dataclass
class CandidateAction:
    """one action that passed bookkeeping, precheck and (generate / code) the program check; the gate evaluates it one step later."""
    id: str                                  # "s10_a0"
    step: int
    kind: str                                # generate | code | render | description | scope | delete
    target: str                              # "T4 CFP": the type that must gain
    action: Dict[str, Any]                   # what ``versions.apply_action`` takes
    proposed: Dict[str, Any] = field(default_factory=dict)
    item: Optional[str] = None
    summary: str = ""
    record: Dict[str, Any] = field(default_factory=dict)       # checks, design rounds, prechecks (the step log)

    def write(self, lib_dir: Any) -> Dict[str, Any]:
        """apply the candidate library diff to the version directory ``lib_dir`` (a copy of the base version) -> the canonical action."""
        from cotap.library import versions

        return versions.apply_action(lib_dir, self.action)

    def to_json(self) -> Dict[str, Any]:
        a = {k: v for k, v in self.action.items() if k != "code"}
        if self.action.get("code"):
            a["code_chars"] = len(self.action["code"])
        return {"id": self.id, "step": self.step, "kind": self.kind, "target": self.target, "item": self.item, "summary": self.summary, "action": a, "record": self.record}


@dataclass
class ToolResult:
    step: int
    record: Dict[str, Any]                   # the step log's harness part (JSON-able)
    candidates: List[CandidateAction]
    wait_s: float = 0.0


def fmt_net(n) -> str:
    return f"{n:+d}" if isinstance(n, int) else f"{n:+.2f}"


def per_type_net(v: Mapping[str, Any]) -> Union[int, float]:
    """the net of one gate result in question-equivalents (sum over the type's questions of mean correctness new - old); an integral value is returned as an int"""
    n = v["net"]
    return int(n) if float(n).is_integer() else round(float(n), 3)


def gate_text(per_type: Mapping[str, Mapping[str, Any]]) -> str:
    """per type: n questions, mean correctness old and new, net (question-equivalents) -- all the optimizer ever learns of a gate (never questions or labels)"""
    def one(t: str, v: Mapping[str, Any]) -> str:
        tc = v.get("tool_calls")
        calls = ""
        if isinstance(tc, Mapping) and tc.get("new"):
            n, o = tc["new"], tc.get("old")
            calls = f", {tc.get('tool')} called in {n['answers_calling']} of {n['answers']} new answers ({n['calls']} calls)" + (f" vs {o['answers_calling']} of {o['answers']} old" if o else "")
        return f"{t}: n {v.get('changed')}, mean old {float(v['mean_old']):.3f}, mean new {float(v['mean_new']):.3f}, net {fmt_net(per_type_net(v))}{calls}"

    return "; ".join(one(t, v) for t, v in sorted(per_type.items())) or "no type affected"


# --------------------------------------------------------------------------- the optimizer
class ToolOptimizer:
    """see the module docstring.  ``train_questions``: the run's training questions (with options and gt_letters)."""

    def __init__(self, work_dir: Any, train_questions: Union[Mapping[str, Mapping[str, Any]], Iterable[Mapping[str, Any]]], *,
                 atomic_tools: Optional[Sequence[str]] = None, atomic_descriptions: Optional[Mapping[str, str]] = None, settings: Optional[ToolSettings] = None,
                 llm_call: Optional[LlmCall] = None, hx: Any = None, api_doc: Optional[str] = None, exec_source: Optional[Callable[..., Dict[str, Any]]] = None,
                 register: Optional[Callable[[Sequence[Mapping[str, Any]]], Any]] = None, runner: Optional[Callable[[Callable[[], Any]], Any]] = None,
                 warm: Optional[Callable[[str], Any]] = None, tool_record: Optional[Callable[[Mapping[str, Any], str, Any], Optional[Mapping[str, Any]]]] = None):
        self.work_dir = Path(work_dir)
        self.tools_dir = self.work_dir / "tools"
        self.tools_dir.mkdir(parents=True, exist_ok=True)
        self.Q = dict(train_questions) if isinstance(train_questions, Mapping) else {q["qid"]: q for q in train_questions}
        self.s = settings or ToolSettings()
        self.llm_call: LlmCall = llm_call or LLM.call
        TR = None
        if hx is None or exec_source is None or register is None or runner is None or api_doc is None:
            from cotap.tools import runtime as TR            # noqa: N813  (the real runtime; tests pass fakes and never import it)
        self.hx = hx if hx is not None else TR.hx
        self.api_doc = api_doc if api_doc is not None else TR.api_doc()
        self.exec_source = exec_source or TR.exec_tool_source
        self.register = register or TR.register_questions
        self.runner = runner or TR.call_limited
        self.warm = warm if warm is not None else (self._default_warm if TR is not None else (lambda code: None))
        self.tool_record = tool_record or self._default_tool_record
        for n in FORBIDDEN_NAMES:
            if hasattr(self.hx, n):
                raise ValueError(f"the tool namespace must not provide '{n}'")
        self.atomic = sorted(atomic_tools) if atomic_tools is not None else self._default_atomic()
        self.atomic_descriptions = dict(atomic_descriptions or {})
        self._card_cache: Dict[str, str] = {}
        self._thread: Optional[threading.Thread] = None
        self._gen = 0                                   # the generation of the running step; start() and abandon() bump it under self._lock, a worker publishes only if it still owns it
        self._cancel: Optional[threading.Event] = None  # set = the running step is abandoned (its result and state changes are dropped)
        self._tl = threading.local()                    # per worker thread: the step's deadline and cancel token (an abandoned thread may still be running when the next step starts)
        self._result: Optional[ToolResult] = None
        self._lock = threading.Lock()
        self._card_lock = threading.Lock()
        self.postponed: List[Dict[str, Any]] = []       # actions postponed by rule (b): kept for exactly one step

    def reset(self) -> None:
        """forget everything that crosses steps (a start or a restart has no previous step): the postponed actions and the last result.  The data cards are kept."""
        with self._lock:
            self.postponed = []
            self._result = None

    # ---- defaults
    @staticmethod
    def _default_atomic() -> List[str]:
        from cotap.library import store

        return sorted(store.atomic_tools())

    @staticmethod
    def _default_warm(code: str) -> None:
        from cotap.tools import runtime as TR

        TR._retsam_index()
        if "clip_scores" in code:
            TR._clip("flair")

    @staticmethod
    def _default_tool_record(q: Mapping[str, Any], tool: str, lib: Any) -> Optional[Dict[str, Any]]:
        """{"record": the tool's raw cache record, "rendered": its current text} for one question"""
        from cotap.library import versions

        return versions.tool_record(q, tool, lib)

    def type_questions(self, task: str) -> List[Dict[str, Any]]:
        t = norm_task(task)
        fam, mod = t.split()
        return sorted((q for q in self.Q.values() if q["family"] == fam and str(q["modality"]).upper() == mod), key=lambda q: q["qid"])

    def _card_dir_current(self) -> None:
        """the cache key of the cards on disk is CARD_VERSION (the card format: modality materials, fields): cards written by another format version are deleted."""
        d = self.work_dir / "datacard"
        v = d / "card_version.txt"
        if d.exists() and (not v.exists() or v.read_text(encoding="utf-8").strip() != CARD_VERSION):
            for f in d.glob("*.txt"):
                f.unlink()
        d.mkdir(parents=True, exist_ok=True)
        v.write_text(CARD_VERSION, encoding="utf-8")

    def datacard(self, task: str) -> str:
        """the data card of a type (training questions only, static for the run): computed once, cached in memory and under <work_dir>/datacard/ (keyed by CARD_VERSION)."""
        t = norm_task(task)
        with self._card_lock:
            if t not in self._card_cache:
                self._card_dir_current()
                f = self.work_dir / "datacard" / f"{t.replace(' ', '_')}.txt"
                if f.exists():
                    self._card_cache[t] = f.read_text(encoding="utf-8")
                else:
                    qs = self.type_questions(t)
                    self.register(qs)
                    self._card_cache[t] = build_card(t, qs, self.hx, self.s.card_top)
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_text(self._card_cache[t], encoding="utf-8")
            return self._card_cache[t]

    # ---- the language model, under the step's deadline
    def chat(self, msgs: Sequence[Mapping[str, str]], tag: str) -> Optional[str]:
        dl, cancel = getattr(self._tl, "deadline", None), getattr(self._tl, "cancel", None)
        if cancel is not None and cancel.is_set():
            return None
        if dl is not None:                              # the step's shared deadline covers the design calls too
            if dl - time.time() <= 5:
                return None
            if self.llm_call is LLM.call:
                return LLM.call(LLM.CHAT_SYSTEM, LLM.flatten(msgs), tag, timeout_s=600, attempts=2, deadline=dl)
        return self.llm_call(LLM.CHAT_SYSTEM, LLM.flatten(msgs), tag)

    def cancelled(self) -> bool:
        """this thread's step was abandoned: nothing it has done is delivered or committed"""
        cancel = getattr(self._tl, "cancel", None)
        return bool(cancel is not None and cancel.is_set())

    def expired(self) -> bool:
        """this thread's step was abandoned or its deadline passed"""
        dl, cancel = getattr(self._tl, "deadline", None), getattr(self._tl, "cancel", None)
        return bool((cancel is not None and cancel.is_set()) or (dl is not None and time.time() >= dl))

    # ---- the program check of a generated tool (runs on the TRAINING questions of its type)
    def _run_one(self, ns: Mapping[str, Any], qid: str) -> Dict[str, Any]:
        def go() -> Tuple[Any, str]:
            v = ns["compute"](qid)
            return v, str(ns["render"](v))

        try:
            v, text = self.runner(go)
            return {"qid": qid, "ok": True, "values": {k: float(x) for k, x in (v or {}).items() if isinstance(x, (int, float, bool))}, "text": text}
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:      # noqa: BLE001  (any failure of the tool is an error row)
            return {"qid": qid, "ok": False, "err": traceback.format_exc()[-400:]}

    def check(self, code: str, task: str) -> Dict[str, Any]:
        """-> {"verdict": "PASS ..." | "FAIL: ...", "questions", "errors", "first_error", "values": {name: {CONSTANT, copy_of_existing_field, median_by_correct_label}}, "example_text",
        "render": {...}, "conclusion_wording": {...}, "unavailable": {...}}.  The medians by correct label are information for the retry (no threshold)."""
        t = norm_task(task)
        out: Dict[str, Any] = {"questions": 0, "errors": 0, "first_error": None, "values": {}}
        why = label_access(code) or apply_check(code, "tool")
        if why:
            out["verdict"] = f"FAIL: {why}"
            return out
        try:
            ns = self.runner(lambda: self.exec_source(code, "tool.py"))           # loading is inside the time limit too
        except BaseException as e:      # noqa: BLE001
            out["verdict"] = f"FAIL: the code fails when loaded: {type(e).__name__}: {e}"[:300]
            return out
        if not callable(ns.get("compute")):
            out["verdict"] = "FAIL: the code defines no compute(qid)"
            return out
        if not callable(ns.get("render")):
            out["verdict"] = "FAIL: the code defines no render(values)"
            return out
        reasons: List[str] = []
        d = str(ns.get("DESCRIPTION") or "")
        if not (0 < len(d) <= self.s.gen_desc_max):
            reasons.append(f"DESCRIPTION missing or longer than {self.s.gen_desc_max} characters")
        else:
            m = DECISION_WORDS.search(d)
            st_ = STATS_IN_TEXT.search(d)
            if m:
                reasons.append(f"DESCRIPTION states facts only; found decision wording '{m.group(0)}'")
            if st_:
                reasons.append(f"DESCRIPTION contains a training-set statistic ('{st_.group(0)}'); describe what is measured, output and its limits only")
        qs = self.type_questions(t)
        out["questions"] = len(qs)
        self.register(qs)
        try:
            self.warm(code)
        except BaseException:      # noqa: BLE001  (warming is best effort)
            pass
        with cf.ThreadPoolExecutor(max(1, self.s.check_workers)) as ex:
            res = list(ex.map(lambda q: self._run_one(ns, q["qid"]), qs))
        errs = [r["err"] for r in res if not r["ok"]]
        out["errors"], out["first_error"] = len(errs), (errs[0] if errs else None)
        ok_rows = [(q, r) for q, r in zip(qs, res) if r["ok"] and r["values"]]
        names = sorted({k for _, r in ok_rows for k in r["values"]})
        texts = [(r["qid"], r["text"]) for r in res if r["ok"]]
        if not ok_rows:
            reasons.append("no question computed")
        if errs and len(errs) > self.s.error_frac * len(qs):
            reasons.append(f"errors on >{int(self.s.error_frac * 100)}% of questions")
        bad_words = [(q, conclusion_words(x)) for q, x in texts if conclusion_words(x)]
        if bad_words:
            words = sorted({w for _, ws in bad_words for w in ws})
            out["conclusion_wording"] = {"count": len(bad_words), "words": words, "examples": [{"qid": q, "text": dict(texts)[q][:160]} for q, _ in bad_words[:3]]}
            reasons.append(f"render output states a conclusion {words} on {len(bad_words)} of {len(texts)} questions; print the measurements and the standard-based reading "
                           f"('<standard name>: <category> (<conditions met>)'), never the answer or a diagnosis as such")
        marked = [(q, unavailable_markers(x)) for q, x in texts if unavailable_markers(x)]
        out["unavailable"] = {"count": len(marked), "outputs": len(texts), "markers": sorted({m for _, ms in marked for m in ms})[:8],
                              "examples": [{"qid": q, "text": dict(texts)[q][:160]} for q, _ in marked[:3]]}
        if texts and len(marked) > UNAVAILABLE_MAX_SHARE * len(texts):
            reasons.append(f"{len(marked)} of {len(texts)} outputs contain a missing value ({out['unavailable']['markers'][:5]}; for example {dict(texts)[marked[0][0]][:120]!r}): the tool reads "
                           f"fields, masks or boxes that do not exist for these images (guessed field names, or data this modality does not have: no RetSAM masks, no optic-disc box on OCT / UWF). "
                           f"Read only real paths (the data card, hx.fields(qid)) and use the primitives this modality has; do not print a value you could not measure")
        letters = [(q, LETTER_RE.search(x).group(0)) for q, x in texts if LETTER_RE.search(x)]
        if letters:
            reasons.append(f"render output names an option letter (for example {letters[0][1]!r}); never refer to option letters")
        max_len = max([len(x) for _, x in texts] or [0])
        out["render"] = {"max_chars": max_len, "limit": self.s.render_max}
        if max_len > self.s.render_max:
            reasons.append(f"render output is up to {max_len} characters; at most {self.s.render_max}")
        if ok_rows:
            F = {q["qid"]: self.hx.fields(q["qid"]) for q, _ in ok_rows}
            fkeys = sorted(set().union(*[set(f) for f in F.values()]))
            renamed = 0
            for k in names[:30]:
                x = np.array([r["values"].get(k, np.nan) for _, r in ok_rows], float)
                okm = ~np.isnan(x)
                u = len(set(x[okm].tolist()))
                copy_of = None
                if u > 1:
                    for fk in fkeys:
                        y = np.array([F[q["qid"]].get(fk, np.nan) for q, _ in ok_rows], float)
                        mm = okm & ~np.isnan(y)
                        if mm.sum() > 10 and np.std(y[mm]) > 0 and np.std(x[mm]) > 0 and abs(np.corrcoef(x[mm], y[mm])[0, 1]) > 0.999:
                            copy_of = fk
                            break
                renamed += copy_of is not None
                labs: Dict[str, List[float]] = collections.defaultdict(list)
                for (q, _), xi in zip(ok_rows, x):
                    for g in q["gt_letters"]:
                        labs[canon(t, q["options"]["ABCDEFGH".index(g)])].append(xi)
                out["values"][k] = {"CONSTANT": u <= 1, "copy_of_existing_field": copy_of,
                                    "median_by_correct_label": {l: round(float(np.nanmedian(v)), 3) for l, v in sorted(labs.items(), key=lambda kv: -len(kv[1]))[:6]}}
            bad = [k for k, c in out["values"].items() if c["CONSTANT"]]
            out["renamed_values"] = renamed                  # information only: the gate judges whether a restated field helps the policy
            if names and len(bad) == len(names[:30]):
                reasons.append("every value is constant")
            out["example_text"] = ok_rows[0][1]["text"][:300]
            out["constant_values"] = bad
        out["verdict"] = ("FAIL: " + "; ".join(reasons)) if reasons else ("PASS" + (f" (constant values: {out.get('constant_values')})" if out.get("constant_values") else ""))
        return out

    # ---- bookkeeping: duplicate / contradictory / illegal actions are rejected with a reason
    def _tool_modality(self, tool: str, state: Mapping[str, Any]) -> Optional[str]:
        g = (state.get("generated") or {}).get(tool)
        if g:
            return norm_task(g["task"]).split()[1]
        return next((m for p, m in MODALITY_OF_PREFIX.items() if tool.startswith(p)), None)

    def precheck(self, a: Mapping[str, Any], state: Mapping[str, Any], batch: Sequence[Mapping[str, Any]] = ()) -> Tuple[bool, str]:
        """bookkeeping: legal operation, known tool, target type, duplicates and contradictions within the step's actions -> (ok, why).
        (The postponement of rule (b) is not a rejection: ``process_action`` applies it after this check.)"""
        op, ch, T = a.get("op"), a.get("change"), a.get("tool")
        gen, deleted = state.get("generated") or {}, set(state.get("deleted") or [])
        if op not in ("generate", "modify", "delete") or (op == "modify" and ch not in ("code", "scope", "description", "render")):
            return False, f"unknown action {op}/{ch}"
        if T and T in deleted:
            return False, f"{T} was deleted earlier"
        if op in ("modify", "delete") and T not in gen and T not in self.atomic:
            return False, f"unknown tool {T}"
        if op == "modify" and ch == "code" and T not in gen:
            return False, f"'code' applies to generated tools only; {T} is not one"
        if op == "modify" and ch == "code" and norm_task(a.get("target")) != norm_task(gen[T]["task"]):
            return False, f"{T} is a tool for {norm_task(gen[T]['task'])} (a generated tool serves ONE question type): modify it with type {norm_task(gen[T]['task'])}, not {a.get('target')}"
        if op == "modify" and ch == "scope":
            rem = [norm_task(x) for x in a.get("remove") or []]
            if not rem or None in rem:
                return False, "scope needs 'remove': a list of types like 'T7 CFP'"
            mod = self._tool_modality(T, state)
            if any(x.split()[1] != mod for x in rem):
                return False, f"{T} is a {mod} tool: it is never shown on {[x for x in rem if x.split()[1] != mod]}"
            if not [x for x in rem if x not in (state.get("scope_removed") or {}).get(T, [])]:
                return False, f"{T} is already not shown on {a.get('remove')}"
        if op == "modify" and ch == "description":
            why = check_description(str(a.get("text") or ""), self.s.gen_desc_max if T in gen else self.s.desc_max)
            if why:
                return False, why
        if op == "modify" and ch == "render":
            if T in gen:
                return False, f"'render' applies to atomic tools only; {T} is a generated tool (change its code)"
            types = [norm_task(x) for x in a.get("types") or []]
            mod = self._tool_modality(T, state)
            if not types or None in types:
                return False, "render needs 'types': a list of types like 'T7 CFP'"
            if any(x.split()[1] != mod for x in types):
                return False, f"{T} is a {mod} tool: it is never shown on {[x for x in types if x.split()[1] != mod]}"
            if a.get("target") and norm_task(a.get("target")) not in types:
                return False, "the render target must be one of its types"
        if op == "generate" and not (str(a.get("family") or "").upper() in {f"T{i}" for i in range(1, 8)} and str(a.get("modality") or "").upper() in ("CFP", "OCT", "UWF")):
            return False, "generate needs family T1..T7 and modality CFP|OCT|UWF"
        if op != "generate" and not re.fullmatch(r"T\d (CFP|OCT|UWF)", str(a.get("target") or "")):
            return False, "every action names its target type, e.g. \"target\": \"T4 CFP\" (the ledger item's type)"
        key = self._key(a)
        for b in batch:
            if self._key(b) == key:
                return False, "the same action was already proposed in this decision"
            if T and b.get("tool") == T and (op == "delete" or b.get("op") == "delete"):
                return False, f"{T} is also deleted in this decision: contradictory actions"
        return True, ""

    @staticmethod
    def _key(a: Mapping[str, Any]) -> str:
        idea = a.get("idea") if a.get("op") == "generate" or a.get("change") in ("code", "render") else None          # two generate / code / render actions differ by their idea
        return json.dumps([a.get("op"), a.get("change"), a.get("tool"), a.get("family"), a.get("modality"), a.get("target"), sorted(a.get("remove") or []), sorted(a.get("types") or []),
                           a.get("text"), idea], sort_keys=True)

    # ---- raw records of an atomic tool
    def record_examples(self, tool: str, task: str, state: Mapping[str, Any], n: int = 2, max_scan: int = 60) -> List[Dict[str, Any]]:
        """up to ``n`` training questions of the type where ``tool`` has a raw record, as {"qid", "record", "rendered"}"""
        order = [q["qid"] for q in self.type_questions(norm_task(task))][:max_scan]
        out: List[Dict[str, Any]] = []
        for qid in order:
            try:
                tr = self.tool_record(self.Q[qid], tool, state.get("lib_dir"))
            except Exception:      # noqa: BLE001  (a question without a usable record is skipped)
                tr = None
            rec = record_of((tr or {}).get("record"))
            if rec:
                out.append({"qid": qid, "record": rec, "rendered": str((tr or {}).get("rendered") or "")})
                if len(out) == n:
                    break
        return out

    @staticmethod
    def _scipy_text() -> str:
        """the scipy sentence of the design prompt: scipy.ndimage is on the import whitelist only where scipy is installed (tools_runtime.scipy_available)."""
        try:
            from cotap.tools import runtime as TR

            return ", scipy.ndimage" if TR.scipy_available() else " (scipy is NOT installed here: do not import it)"
        except Exception:      # noqa: BLE001  (unit tests run without the runtime)
            return ""

    # ---- the design (generate / modify code): one round, a second only when the program check fails
    def design_prompt(self, task: str, problem: Any, idea: Any, ledger_text: str, start_code: Optional[str]) -> str:
        t = norm_task(task)
        intro = f"""You build a TOOL for the 4B model on {t} questions.  The tool's text output and its description are added to what the
4B reads (on questions of this type only); the tool is kept only if the 4B answers the validation questions of this type better with it.  Useful tools compute clinically meaningful
indicators the 4B cannot compute itself from the raw outputs (e.g. an ICDR grade by the 4-2-1 rule from quadrant counts, a cup/rim glaucoma
assessment, an AREDS-style AMD stage, a sector pattern of hemorrhages), or extract visual evidence from the image itself with the visual raw materials of this modality
(listed under "Primitives" below).
Problem to address: {problem}
Idea: {idea}
This step's shared ledger (harness view), for context:
{ledger_text}

Primitives (module hx_api, imported as hx):
{self.api_doc}
Visual raw materials of {t.split()[1]} images: {VISUAL_MATERIALS[t.split()[1]]}

{self.datacard(t)}

CLINICAL REFERENCE:{CLINICAL_REFERENCE}

RULES: read data only through real paths (hx.field with a data-card path or one from hx.fields(qid)); never guess keys.  Thresholds come ONLY from the clinical reference above:
your code has no access to any label and must not tune a threshold to data; the data card shows overall value ranges only.  Output measurements and standard-based readings written
as "<standard name>: <category> (<conditions met>)", for example "4-2-1 rule: severe NPDR (hemorrhages in 4 quadrants)".  Numbers, probabilities and percentages are fine when you measured or
read them; but never state the conclusion itself: no "the answer is", "answer:", "diagnosis:", "the correct option", and never an option letter.  Print a value only if it exists: if more than
half of the outputs of the tool contain "n/a", "not available", "none" as a value or an empty value, the check fails (typical causes: guessed field names; masks, optic-disc boxes or CLIP on a modality
that has none).  Top-level code is allowed, but the module must finish loading within 10 s.  Write ONE python code block defining
DESCRIPTION = "<facts only: what it measures and outputs, no advice, no training-set statistics, <= {self.s.gen_desc_max} characters>"   def compute(qid) -> dict   (a few named numbers / flags)   and
def render(values) -> str   (the short text the 4B reads, <= {self.s.render_max} characters, stating what was measured and the indicator; never an answer letter).
numpy / PIL / cv2 allowed{self._scipy_text()}; < 3 s per question."""
        return intro + (f"\n\nCURRENT VERSION (revise it):\n```python\n{start_code}```" if start_code else "")

    def design(self, task: str, problem: Any, idea: Any, ledger_text: str, start_code: Optional[str] = None, tag: str = "x") -> Tuple[Optional[str], Dict[str, Any], List[Dict[str, Any]]]:
        """-> (passing code or None, the last check, one record per round)."""
        msgs = [{"role": "user", "content": self.design_prompt(task, problem, idea, ledger_text, start_code)}]
        hist: List[Dict[str, Any]] = []
        ck: Dict[str, Any] = {"verdict": "FAIL: no design"}
        for k in range(1, self.s.design_rounds + 1):
            txt = self.chat(msgs, f"{tag}_design{k}")
            if txt is None:
                ck = {"verdict": "FAIL: no reply from the optimizer"}
                hist.append({"round": k, "check": ck["verdict"], "example_text": None})
                break
            m = re.search(r"```(?:python)?\n(.*?)```", txt, re.S)
            code = m.group(1) if m else ""
            (self.tools_dir / f"{tag}_r{k}.py").write_text(code, encoding="utf-8")
            try:
                if not code.strip():
                    ck = {"verdict": "FAIL: the reply has no python code block"}
                elif start_code is not None and code.strip() == start_code.strip():          # an unchanged rewrite must not reach the gate
                    ck = {"verdict": "FAIL: the code is identical to the current version; change it or drop the action"}
                else:
                    ck = self.check(code, task)
            except Exception as e:      # noqa: BLE001  (a bug in a check must not stop the step)
                ck = {"verdict": f"FAIL: check crashed: {type(e).__name__}: {e}"[:300]}
            hist.append({"round": k, "check": ck["verdict"], "example_text": ck.get("example_text")})
            if ck["verdict"].startswith("PASS"):
                return code, ck, hist
            msgs += [{"role": "assistant", "content": f"```python\n{code}```"},
                     {"role": "user", "content": "PROGRAM CHECK FAILED:\n" + json.dumps(ck, indent=1, ensure_ascii=False)[:5000] + "\nFix it. Full code block only."}]
        return None, ck, hist

    # ---- render of an ATOMIC tool: design one round, a retry when the program check fails
    def check_render(self, code: str, tool: str, types: Sequence[str], state: Mapping[str, Any]) -> Dict[str, Any]:
        """the program check of an atomic render, run on every training question of ``types`` that has the tool's record: only the record (+ math / re) is used (static check, restricted
        execution), errors on at most 20%, non-empty output of at most 800 characters, no answer letters, no training statistics, no decision wording (new wording only: what the
        original rendering already contains is the tool's own), and a text that differs from the original on at least one question.  The direct-conclusion wording list of generated tools does NOT apply."""
        out: Dict[str, Any] = {"questions": 0, "errors": 0, "first_error": None}
        why = render_static_check(code) or apply_check(code, "render")
        if why:
            out["verdict"] = f"FAIL: {why}"
            return out
        try:
            ns = self.runner(lambda: exec_render(code))
        except BaseException as e:      # noqa: BLE001
            out["verdict"] = f"FAIL: the code fails when loaded: {type(e).__name__}: {e}"[:300]
            return out
        fn = ns.get("render")
        if not callable(fn):
            out["verdict"] = "FAIL: the code defines no render(record)"
            return out
        qs = sorted({q["qid"]: q for t in types for q in self.type_questions(t)}.values(), key=lambda q: q["qid"])
        lib = state.get("lib_dir")

        def one(q: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
            try:
                tr = self.tool_record(q, tool, lib)
            except Exception:      # noqa: BLE001
                return None
            rec = record_of((tr or {}).get("record"))
            if not rec:
                return None
            orig = str((tr or {}).get("rendered") or "")
            try:
                new = self.runner(lambda: fn(copy.deepcopy(rec)))
                if not isinstance(new, str):
                    return {"qid": q["qid"], "ok": False, "err": f"render returned {type(new).__name__}, not str", "orig": orig}
                return {"qid": q["qid"], "ok": True, "new": new, "orig": orig}
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException:      # noqa: BLE001
                return {"qid": q["qid"], "ok": False, "err": traceback.format_exc()[-400:], "orig": orig}

        with cf.ThreadPoolExecutor(max(1, self.s.check_workers)) as ex:
            rows = [r for r in ex.map(one, qs) if r is not None]
        out["questions"] = len(rows)
        errs = [r["err"] for r in rows if not r["ok"]]
        out["errors"], out["first_error"] = len(errs), (errs[0] if errs else None)
        ok = [r for r in rows if r["ok"]]
        reasons: List[str] = []
        if not rows:
            reasons.append(f"{tool} has no record on the training questions of {list(types)}")
        if errs and len(errs) > self.s.error_frac * len(rows):
            reasons.append(f"errors on >{int(self.s.error_frac * 100)}% of the questions")
        empty = [r for r in ok if not r["new"].strip()]
        if empty:
            reasons.append(f"the output is empty on {len(empty)} questions")
        longest = max([len(r["new"]) for r in ok] or [0])
        out["max_chars"] = longest
        if longest > RENDER_MAX:
            reasons.append(f"the output is up to {longest} characters; at most {RENDER_MAX}")
        for name, rx, msg in (("letter", LETTER_RE, "names an option letter"), ("stats", STATS_IN_TEXT, "contains a training-set statistic"),
                              ("decision", DECISION_WORDS, "contains decision wording addressed to the reader")):
            hit = [(r["qid"], m) for r in ok for m in new_matches(rx, r["new"], r["orig"])[:1]]
            if hit:
                reasons.append(f"the output {msg} (for example {hit[0][1]!r}); describe what the record says, nothing more")
        marked = [r for r in ok if unavailable_markers(r["new"]) and not unavailable_markers(r["orig"])]          # a missing value the original rendering did not have
        out["unavailable"] = {"count": len(marked), "outputs": len(ok)}
        if ok and len(marked) > UNAVAILABLE_MAX_SHARE * len(ok):
            reasons.append(f"{len(marked)} of {len(ok)} outputs contain a missing value ({sorted({m for r in marked for m in unavailable_markers(r['new'])})[:5]}; for example "
                           f"{marked[0]['new'][:120]!r}): the render reads fields the record does not have; use only fields shown in the raw records")
        out["differs"] = sum(1 for r in ok if r["new"] != r["orig"])
        if ok and not out["differs"]:
            reasons.append("the output is identical to the original rendering on every question")
        if ok:
            out["example"] = {"qid": ok[0]["qid"], "original": ok[0]["orig"][:300], "new": ok[0]["new"][:300]}
        out["verdict"] = ("FAIL: " + "; ".join(reasons)) if reasons else "PASS"
        return out

    def render_prompt(self, tool: str, target: str, types: Sequence[str], problem: Any, idea: Any, ledger_text: str, state: Mapping[str, Any], start_code: Optional[str] = None) -> str:
        ex = self.record_examples(tool, target, state)
        shown = "\n\n".join(f"RAW RECORD {i} (a {target} training question):\n{pretty_record(e['record'])}\nHOW IT IS RENDERED NOW:\n{e['rendered'][:1200]}" for i, e in enumerate(ex, 1)) or "(no record available)"
        desc = (state.get("descriptions") or {}).get(tool) or self.atomic_descriptions.get(tool, "")
        return f"""You rewrite how the output of the ATOMIC tool {tool} is written for the 4B model, on {', '.join(types)} questions (the target is {target}).  The 4B reads this text instead
of the current rendering; the change is kept only if the 4B answers the validation questions of {target} better with it.  You cannot change what the tool computes or add data: only
choose, name, order and combine the fields of the tool's raw record, so that what the record says is easy to read correctly (for example show a decisive field the current text hides,
or drop a field that misleads).
The tool's description: {desc}
Problem to address: {problem}
Idea: {idea}
This step's shared ledger (harness view), for context:
{ledger_text}

{shown}

RULES: write ONE python code block defining   def render(record) -> str   where `record` is the tool's raw record (a dict like the ones above).  Use ONLY the fields of `record`
(record.get(...), indexing); the only imports allowed are math and re; no hx primitives, no files, no network.  The text is non-empty, at most {RENDER_MAX} characters, differs from the
current rendering, and states facts of the record only: never an answer letter, a training-set statistic, an instruction to the reader (should, must, do not, ...) or a made-up diagnosis.
It must not fail on records of other questions: use .get with defaults for fields that may be missing.""" + (f"\n\nCURRENT VERSION (revise it):\n```python\n{start_code}```" if start_code else "")

    def design_render(self, tool: str, target: str, types: Sequence[str], problem: Any, idea: Any, ledger_text: str, state: Mapping[str, Any], tag: str = "x") -> Tuple[Optional[str], Dict[str, Any], List[Dict[str, Any]]]:
        """-> (passing source or None, the last check, one record per round); one round, a second only when the program check fails."""
        msgs = [{"role": "user", "content": self.render_prompt(tool, target, types, problem, idea, ledger_text, state)}]
        hist: List[Dict[str, Any]] = []
        ck: Dict[str, Any] = {"verdict": "FAIL: no design"}
        for k in range(1, self.s.design_rounds + 1):
            txt = self.chat(msgs, f"{tag}_design{k}")
            if txt is None:
                ck = {"verdict": "FAIL: no reply from the optimizer"}
                hist.append({"round": k, "check": ck["verdict"], "example": None})
                break
            m = re.search(r"```(?:python)?\n(.*?)```", txt, re.S)
            code = m.group(1) if m else ""
            (self.tools_dir / f"{tag}_r{k}.py").write_text(code, encoding="utf-8")
            try:
                ck = self.check_render(code, tool, types, state) if code.strip() else {"verdict": "FAIL: the reply has no python code block"}
            except Exception as e:      # noqa: BLE001
                ck = {"verdict": f"FAIL: check crashed: {type(e).__name__}: {e}"[:300]}
            hist.append({"round": k, "check": ck["verdict"], "example": ck.get("example")})
            if ck["verdict"].startswith("PASS"):
                return code, ck, hist
            msgs += [{"role": "assistant", "content": f"```python\n{code}```"},
                     {"role": "user", "content": "PROGRAM CHECK FAILED:\n" + json.dumps(ck, indent=1, ensure_ascii=False)[:5000] + "\nFix it. Full code block only."}]
        return None, ck, hist

    def _name_for(self, step: int, fam: str, mod: str, state: Mapping[str, Any], taken: Set[str]) -> str:
        base = f"gen_{fam}_{mod}_s{step}"
        used = set((state.get("generated") or {})) | set(state.get("deleted") or []) | set(self.atomic) | taken
        name, i = base, 0
        while name in used:
            i += 1
            name = f"{base}_{chr(ord('a') + i)}" if i < 26 else f"{base}_{i}"
        return name

    @staticmethod
    def postponement(a: Mapping[str, Any], taught_by_tool: Optional[Mapping[str, Any]]) -> Tuple[Optional[str], Optional[List[str]]]:
        """conflict rule (b): a delete of tool T, or a hide of T on type tau, is postponed one step if the policy side uses T this step (on tau).
        -> (reason or None, the types of a hide that may still go ahead (None: not a hide))."""
        taught = {t: {norm_task(x) for x in (ty or [])} for t, ty in (taught_by_tool or {}).items()}
        T = a.get("tool")
        if T not in taught:
            return None, None
        if a.get("op") == "delete":
            return f"the model side teaches {T} this step (rule (b)): the deletion is postponed one step", None
        if a.get("op") == "modify" and a.get("change") == "scope":
            rem = [norm_task(x) for x in a.get("remove") or []]
            keep = [x for x in rem if taught[T] and x not in taught[T]]            # an empty list of taught types means every type
            if not keep:
                return f"the model side teaches {T} on {sorted(taught[T]) or 'every type'} this step (rule (b)): hiding it is postponed one step", []
            return None, keep
        return None, None

    def process_action(self, step: int, i: int, a: Dict[str, Any], dec: Mapping[str, Any], dec_msgs_prefix: Sequence[Mapping[str, str]], ledger_text: str, state: Mapping[str, Any],
                       batch: Sequence[Mapping[str, Any]], taken: Set[str], *, taught: Optional[Mapping[str, Any]] = None) -> Tuple[Dict[str, Any], Optional[CandidateAction]]:
        """one action -> (record, candidate)"""
        op, ch = a.get("op"), a.get("change")
        res: Dict[str, Any] = {"action": a, "status": "rejected"}
        ok, why = self.precheck(a, state, batch)
        desc_limit = self.s.gen_desc_max if a.get("tool") in (state.get("generated") or {}) else self.s.desc_max
        if not ok and op == "modify" and ch == "description" and why == check_description(str(a.get("text") or ""), desc_limit):
            # a failed description check gets ONE rewrite with the reason
            txt = self.chat(list(dec_msgs_prefix) + [{"role": "assistant", "content": json.dumps(dec, ensure_ascii=False)[:6000]},
                                                    {"role": "user", "content": f"The description for {a.get('tool')} failed the check: {why}. Rewrite it: facts only (what it measures, what it outputs, "
                                                                                f"its limits), no advice or instructions to the reader, no statistics, at most "
                                                                                f"{desc_limit} characters. Reply with the new text only."}],
                            f"s{step}_a{i}_desc2")
            res["first_check_failed"] = why
            if txt is not None:
                a = {**a, "text": txt.strip().strip('"')}
                res["action"] = a
                ok, why = self.precheck(a, state, batch)
        if not ok:
            res["rejected_by_bookkeeping"] = why
            return res, None
        why, keep_types = self.postponement(a, taught)
        if why:
            res.update(status="postponed", postponed=why, to_postpone={k: v for k, v in a.items() if k != "code"})
            return res, None
        if keep_types is not None and keep_types != [norm_task(x) for x in a.get("remove") or []]:
            res["postponed_types"] = [x for x in a.get("remove") or [] if norm_task(x) not in keep_types]
            a = {**a, "remove": keep_types}
            res["action"] = a
        item = str(a.get("item") or "").strip().upper() or None
        T = a.get("tool")
        gen = state.get("generated") or {}
        if op == "generate" or (op == "modify" and ch == "code"):
            if op == "generate":
                fam, mod = str(a["family"]).upper(), str(a["modality"]).upper()
                task, start, name = f"{fam} {mod}", None, self._name_for(step, fam, mod, state, taken)
            else:
                task, start, name = norm_task(gen[T]["task"]), gen[T].get("code"), T
            code, ck, hist = self.design(task, a.get("problem"), a.get("idea"), ledger_text, start_code=start, tag=f"s{step}_a{i}")
            res.update({"design_rounds": hist, "check": {k: v for k, v in (ck or {}).items() if k in ("verdict", "errors", "values", "conclusion_wording", "unavailable", "render", "example_text")}})
            if code is None:
                res["status"] = "design_failed"
                return res, None
            taken.add(name)
            action = ({"kind": "generate", "task": task, "code": code, "step": step, "name": name, "target": task} if op == "generate"
                      else {"kind": "code", "tool": T, "code": code, "step": step, "target": task})
            cand = CandidateAction(f"s{step}_a{i}", step, action["kind"], task, action, dict(a), item, f"{'new tool ' + name if op == 'generate' else 'new code for ' + T} on {task}", {"check": res["check"], "design_rounds": hist})
        elif op == "modify" and ch == "render":
            types = [norm_task(x) for x in a["types"]]
            target = norm_task(a["target"])
            code, ck, hist = self.design_render(T, target, types, a.get("problem"), a.get("idea"), ledger_text, state, tag=f"s{step}_a{i}")
            res.update({"design_rounds": hist, "check": {k: v for k, v in (ck or {}).items() if k in ("verdict", "errors", "questions", "differs", "max_chars", "example")}})
            if code is None:
                res["status"] = "design_failed"
                return res, None
            cand = CandidateAction(f"s{step}_a{i}", step, "render", target, {"kind": "render", "tool": T, "code": code, "types": types, "target": target, "step": step}, dict(a), item,
                                   f"new rendering of {T} on {types}", {"check": res["check"], "design_rounds": hist})
        elif op == "modify" and ch == "scope":
            keep, pre = [], []
            for fk in [norm_task(x) for x in a.get("remove") or []]:           # no statistical veto: the gate decides
                pre.append({"type": fk, "pass": True, "skipped": "no statistical precheck"})
                if fk not in (state.get("scope_removed") or {}).get(T, []):
                    keep.append(fk)
            res["precheck"] = pre
            if not keep:
                res["status"] = "rejected_by_precheck"
                return res, None
            cand = CandidateAction(f"s{step}_a{i}", step, "scope", a["target"], {"kind": "scope", "tool": T, "remove": keep, "target": a["target"]}, dict(a), item, f"hide {T} on {keep}", {"precheck": pre})
        elif op == "modify" and ch == "description":
            cand = CandidateAction(f"s{step}_a{i}", step, "description", a["target"], {"kind": "description", "tool": T, "text": str(a["text"]).strip(), "target": a["target"]}, dict(a), item,
                                   f"new description of {T}", {"first_check_failed": res.get("first_check_failed")})
        else:                                                   # delete: no statistical veto, the gate decides; the target type is the documented rule's
            pre = {"pass": True, "skipped": "no statistical precheck", "target_rule": a.get("delete_target_rule")}
            res["precheck"] = pre
            cand = CandidateAction(f"s{step}_a{i}", step, "delete", a["target"], {"kind": "delete", "tool": T, "target": a["target"]}, dict(a), item, f"delete {T}", {"precheck": pre})
        res["status"] = "candidate"
        return res, cand

    # ---- one step (the thread body)
    def run(self, step: int, state: Mapping[str, Any], plan: Mapping[str, Any]) -> ToolResult:
        """one step: the actions postponed by rule (b) at the previous step whose conflict is gone, then the actions of the communication for the remaining slots of the cap of 3 (the rest
        dropped), design and program checks.  ``plan`` (from the loop): {"overview": the overview text the design prompts show, "decide": a callable -> {"actions": [...], "analysis",
        "dropped", "queries", "turns", "card_lines", "ops", "failures"}, "taught": {tool: [types]} the policy side uses this step (conflict rule (b)), "deadline": absolute time or None,
        "cancel": an Event or None}."""
        t0 = time.time()
        taught = dict(plan.get("taught") or {})
        self._tl.deadline = plan.get("deadline")
        self._tl.cancel = plan.get("cancel")
        rec: Dict[str, Any] = {"step": step, "skipped": False, "analysis": None, "queries": [], "actions": [], "dropped": [], "postponed_carried": [], "postponed_dropped": [], "postponed_new": [],
                               "taught": taught}
        cands: List[CandidateAction] = []
        new_post: List[Dict[str, Any]] = []
        batch: List[Dict[str, Any]] = []
        taken: Set[str] = set()
        cap = self.s.max_actions

        def strip_code(a: Any) -> Any:
            return {k: v for k, v in a.items() if k != "code"} if isinstance(a, Mapping) else a

        def do(a: Any, i: int, dec: Mapping[str, Any], dmsgs: Sequence[Mapping[str, str]], ledger_text: str, carried: bool = False) -> None:
            ta = time.time()
            if self.expired():           # the step's deadline passed (or the step was abandoned): nothing more is started
                rec["actions"].append({"action": strip_code(a), "status": "deadline", "rejected_by_bookkeeping": "the step's deadline passed before this action started"})
                return
            if not isinstance(a, dict):
                rec["actions"].append({"action": a, "status": "rejected", "rejected_by_bookkeeping": "not an object"})
                return
            try:
                res, cand = self.process_action(step, i, dict(a), dec, dmsgs, ledger_text, state, batch, taken, taught=taught)
            except Exception as e:      # noqa: BLE001  (one action's bug never stops the others)
                res, cand = {"action": a, "status": "error", "error": f"{type(e).__name__}: {e}"[:300], "trace": traceback.format_exc()[-800:]}, None
            res["seconds"] = round(time.time() - ta)
            if carried:
                res["carried_from_step"] = step - 1
            rec["actions"].append(res)
            batch.append(res["action"])
            if res.get("status") == "postponed":
                new_post.append({"step": step, "action": res["to_postpone"], "reason": res["postponed"]})
            elif res.get("postponed_types"):
                new_post.append({"step": step, "action": {**strip_code(res["action"]), "remove": res["postponed_types"]}, "reason": "rule (b): taught on these types"})
            if cand is not None:
                cand.record["carried"] = carried
                cands.append(cand)
                res["candidate"] = cand.id

        with LLM.capture() as usage:
            try:
                ledger_text = plan["overview"]
                # the actions postponed at the previous step run first when their conflict is gone (they count within the cap); otherwise they are dropped and logged.  The queue is
                # replaced only when the step completes in time (an abandoned step commits nothing)
                with self._lock:
                    old = list(self.postponed)
                ready: List[Dict[str, Any]] = []
                for p in old:
                    why, keep = self.postponement(p["action"], taught)
                    if step - p["step"] != 1:
                        rec["postponed_dropped"].append({"action": p["action"], "why": f"postponed at step {p['step']}: older than one step"})
                    elif why:
                        rec["postponed_dropped"].append({"action": p["action"], "why": "the conflict persists: " + why})
                    else:
                        ready.append({**p["action"], **({"remove": keep} if keep is not None else {})})
                for a in ready[cap:]:
                    rec["postponed_dropped"].append({"action": a, "why": f"over the cap of {cap} actions per step"})
                for k, a in enumerate(ready[:cap]):
                    rec["postponed_carried"].append(a)
                    do(a, k, {}, [], ledger_text, carried=True)
                slots = cap - len(rec["postponed_carried"])
                if slots <= 0:
                    rec.update(skipped=True, reason=f"the cap of {cap} actions is used by actions postponed from the previous step")
                else:
                    td = time.time()
                    decision = plan["decide"]()
                    rec.update(queries=decision.get("queries") or [], decision_s=round(time.time() - td), decision_turns=decision.get("turns"), card_lines=decision.get("card_lines") or [],
                               ops=decision.get("ops") or [])
                    if decision.get("failures"):
                        rec["failures"] = decision["failures"]
                    rec["analysis"] = decision.get("analysis")
                    proposed = list(decision.get("actions") or [])
                    rec["dropped"] = [{"action": strip_code(a), "why": f"over the cap of {cap} actions per step"} for a in proposed[slots:]]
                    rec["dropped"] += [d for d in (decision.get("dropped") or []) if isinstance(d, (Mapping, str))]
                    dec = {"analysis": decision.get("analysis"), "actions": proposed}
                    dmsgs = [{"role": "user", "content": "The harness optimizer's operation of this step, as the program turned it into an action (JSON):"}]
                    for i, a in enumerate(proposed[:slots], start=len(rec["postponed_carried"])):
                        do(a, i, dec, dmsgs, ledger_text)
            except Exception as e:      # noqa: BLE001
                rec.update(skipped=True, reason=f"{type(e).__name__}: {e}"[:300], trace=traceback.format_exc()[-1200:])
        # work that completed is never revoked by the deadline (it only stops new work); an abandoned step commits nothing -- the check and the commit are one atomic step under the lock
        with self._lock:
            abandoned = self.cancelled()
            if not abandoned:
                self.postponed = new_post                                # kept for exactly one step
        if abandoned:
            rec["expired"] = "the step was abandoned: no candidate, no postponement, no card lines are committed"
            cands.clear()
            new_post = []
        elif self.expired():
            rec["deadline_passed"] = "the step's deadline passed; the work that had completed is kept, nothing more was started"
        rec["postponed_new"] = new_post
        rec["candidates"] = [c.to_json() for c in cands]
        rec["usage"], rec["step_s"] = list(usage), round(time.time() - t0)
        result = ToolResult(step, rec, cands)
        try:
            (self.work_dir / f"step_{step:04d}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
        except OSError:
            pass
        return result

    # ---- the background thread
    def start(self, step: int, state: Mapping[str, Any], plan: Mapping[str, Any]) -> None:
        """start the design and checks of ``step`` in a background thread (arguments as in ``run``); ``state``: the library state (``state_from_library``) the candidates are built on."""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("the previous tool-optimizer step is still running: wait() for it first")
        cancel = plan.get("cancel")
        with self._lock:
            self._gen += 1
            my_gen = self._gen
            self._result = None
            self._cancel = cancel

        def body() -> None:
            res = self.run(step, state, plan)
            with self._lock:                                     # one atomic step: still the current generation (and not cancelled)? then publish the result
                if self._gen == my_gen and (cancel is None or not cancel.is_set()):
                    self._result = res

        self._thread = threading.Thread(target=body, daemon=True, name=f"tool-optimizer-{step}")
        self._thread.start()

    def abandon(self) -> bool:
        """forget the running step (a thread that outlived the boundary wait): its cancel token is set, so its remaining calls return nothing and it commits nothing; the next step
        starts fresh.  -> True when a thread was still alive."""
        with self._lock:
            th, c = self._thread, self._cancel
            if c is not None:
                c.set()
            self._gen += 1                                      # whatever the old worker publishes from now on is refused
            alive = bool(th is not None and th.is_alive())
            self._thread, self._result = None, None
        return alive

    def wait(self) -> Optional[ToolResult]:
        """join the thread (the wait is logged in the result) and return the result of the step it ran; None when nothing was started."""
        th = self._thread
        if th is None:
            return None
        t0 = time.time()
        th.join()
        self._thread = None
        r = self._result
        if r is not None:
            r.wait_s = round(time.time() - t0, 1)
            r.record["wait_s"] = r.wait_s
        return r

    # ---- the gate's outcome
    def report(self, result: Optional[ToolResult], outcomes: Sequence[Mapping[str, Any]] = ()) -> str:
        """the tool side's part of the step report: what was done and the measured effect (per-type numbers only)"""
        if result is None:
            return ""
        by = {o.get("id"): o for o in outcomes}
        lines = []
        for c in result.candidates:
            o = by.get(c.id)
            tail = "not gated" if o is None else (("ADOPTED" if o.get("adopted") else "rejected") + f" by the gate -- {gate_text(o.get('per_type') or {})}")
            lines.append(f"- {c.summary} (target {c.target}): {tail}")
        for d in result.record.get("dropped", []):
            lines.append(f"- dropped: {json.dumps(d, ensure_ascii=False)[:160]}")
        for a in result.record.get("actions", []):
            if a.get("status") != "candidate":
                lines.append(f"- {json.dumps({k: v for k, v in (a.get('action') or {}).items() if k != 'code'}, ensure_ascii=False)[:160]}: {a.get('status')} ({str(a.get('rejected_by_bookkeeping') or a.get('postponed') or (a.get('check') or {}).get('verdict') or a.get('precheck') or '')[:140]})")
        return "\n".join(lines)


# --------------------------------------------------------------------------- a library version -> the state the optimizer reads
def state_from_library(lib: Any) -> Dict[str, Any]:
    """the library state of a version directory: generated tools (task, description, code), description overrides, hidden scopes, deleted tools"""
    from cotap.library import versions

    gens = versions.generated_tools(lib)
    return {"version": Path(lib).name,
            "generated": {n: {"task": g.task, "description": g.description, "code": g.source, "created_step": g.created_step} for n, g in sorted(gens.items())},
            "descriptions": versions.description_overrides(lib), "scope_removed": versions.scope_removed(lib), "deleted": sorted(versions.removed(lib)), "lib_dir": str(lib)}
