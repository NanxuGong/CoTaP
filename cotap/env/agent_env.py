"""Environment of one episode: the image-seeing policy answers a multiple-choice question about one ophthalmic image, optionally calling tools.

Session
  system   task description, the tools of the question's modality (listed through the chat template) and the rules of the episode
  user     [the image, the question text with its options]
  tools    the atomic tools of the image's modality (their outputs come from the precomputed tool cache), the generated tools of the tool library that belong to the question's
           type, ``guideline_lookup`` when the library has guideline entries, and ``finalize(answer)`` with the option letter(s), e.g. "B" or "A,C"
  rules    a turn is one assistant message with 1..``max_parallel_calls`` tool calls (run in order, one tool message each; further calls are skipped and named) or a finalize call
           on its own; at most ``max_turns`` turns.  If the last turn ends without finalize, the final prompt asks for the answer and one more answer turn is allowed.  A turn
           without any tool call is answered ONCE with a reminder (a user message) and one more answer turn; an empty finalize answer gets one reminder too.  A call to an
           unknown name is not executed: the observation lists the closest tool names; a name that differs from exactly one shown tool only by its skill_ / cfp_ / oct_ / uwf_
           prefix is executed as that tool and the observation starts with ALIAS_NOTE.
  end      finalize -> scored; format errors (finalize together with other calls, bad arguments, an unterminated ``<tool_call>``) end the episode without an answer.

Scores (per episode)
  strict   ``reward.py`` on the finalize answer only: letters only; single 1 / 0, multi set-F1, ordinal 1 / 0.25 adjacent / 0; no finalize -> 0
  lenient  the lenient answer parser (letter patterns, then option-text mentions; reported by the evaluator only) on the finalize answer, or on the last plain-text reply

Library files (all optional): ``atomic_scope.json`` {tool: ["T7 CFP", ...]} hides an atomic tool on those question types; ``atomic_descriptions.json`` {tool: text} replaces the
description of an atomic tool; ``removed.json`` {"removed": [tool, ...]} deletes tools; ``gen_tools/<name>/`` are generated tools (``cotap/tools/runtime.py``), listed with name
and description on the questions of their own type only; a call runs render(compute(qid)) and is recorded as kind "skill" with ``generated=True``; ``atomic_render/<tool>.py`` +
``<tool>.json`` rewrite how an atomic tool's record is written on the listed question types (any failure falls back to ``renderers.render_atomic``).
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import json
import math
import os
import re
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from cotap.utils import DATA_ROOT, TOOL_CACHE
from cotap.env import guideline as GBK
from cotap.env import renderers as RV
from cotap.env import reward as RW
from cotap.env.tool_calls import parse_tool_calls

ALIAS_NOTE = "Note: '{x}' is not a tool name; ran '{y}'. Use '{y}' next time."
DEFAULT_CACHE_ROOTS = [TOOL_CACHE]
BENCH_ROOT = f"{DATA_ROOT}/benchmarks/images"
BENCH_DIR = f"{DATA_ROOT}/benchmarks"
FINALIZE = "finalize"
DEFAULT_MAX_TURNS = 6
DEFAULT_MAX_PARALLEL_CALLS = 4
LETTERS = "ABCDEFGH"

MODALITY_TEXT = {"CFP": "colour fundus photograph (CFP)", "OCT": "retinal OCT B-scan",
                 "UWF": "ultra-widefield fundus image (UWF)"}
SYSTEM_TEMPLATE = (
    "You are an ophthalmology assistant. The user shows you ONE {modality_text} and asks a multiple-choice question "
    "about it. Look at the image yourself.{tool_note}\n"
    "Rules: {rules}Answer by calling finalize with the option letter, or with several letters separated by commas "
    "when the question asks for all options that apply (for example \"B\" or \"A, C\"); only finalize counts as your "
    "answer."
)
TOOL_NOTE = (" You can also call the analysis tools listed above; each call returns that tool's automated output for "
             "this image. Tool outputs are estimates: they can be wrong or disagree, and [undetermined] marks a result "
             "below the tool's own confidence threshold.")
RULE_NOTE = (" The tool guideline_lookup(name) returns the guideline entry of one finding (definition, key thresholds with their sources, differentials and mimics, what one image cannot "
             "measure); it is reference text, not an answer for this image.")
RULES_TOOLS = ("in each turn either call 1 to {k} tools (they run in order and each returns its own result) or call "
               "finalize on its own. You have at most {t} turns. ")
RULES_NO_TOOLS = "no analysis tools are available in this session. "
LAST_TOOL_TURN_NOTICE = "[env] 1 turn left for tools; after it you must answer with finalize."
SKIP_NOTICE_NAMES = "[env] only the first {k} tool calls of a turn are executed; {n} calls were skipped (not run): {names}"
EMPTY_ANSWER_REMINDER = ("[env] Your finalize call did not contain an answer: you must choose at least one option "
                         "letter. Call finalize(answer=...) now with the option letter(s).")
EMPTY_ANSWERS = ("", "none", "undetermined", "[undetermined]", "null", "n/a", "unknown", "no answer")
FINAL_PROMPT = ("[env] You have used all {t} turns. Please give your answer now: call finalize with the option "
                "letter(s).")
TEXT_REMINDER = ("[env] Your reply did not call a tool or finalize, so no answer was recorded: only a finalize call "
                 "counts as your answer. Call finalize(answer=...) now with the option letter(s).")
STRICT_SOURCES = ("finalize", "finalize_after_prompt", "finalize_after_reminder")

FINALIZE_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": FINALIZE,
        "description": "End the case with your answer: the letter of the chosen option, or several letters separated "
                       "by commas when the question asks for all options that apply.",
        "parameters": {"type": "object",
                       "properties": {"answer": {"type": "string",
                                                 "description": "option letter(s), e.g. \"B\" or \"A, C\""}},
                       "required": ["answer"]},
    },
}


def atomic_schema(tool: str) -> Dict[str, Any]:
    return {"type": "function", "function": {"name": tool, "description": RV.DESCRIPTIONS[tool],
                                             "parameters": {"type": "object", "properties": {}, "required": []}}}


# --------------------------------------------------------------------------- #
# lenient answer parsing (reported by the evaluator only)
# --------------------------------------------------------------------------- #


def parse_lenient(text: str, opts: Sequence[str], multi: bool) -> Tuple[List[str], str]:
    valid = "ABCDEF"[:len(opts)]
    t = (text or "").strip()
    pats = [r"(?:answer|Answer|ANSWER)\s*(?:is|:)?\s*\**\(?([A-F](?:\s*,\s*[A-F])*)\)?",
            r"(?:option|Option)\s*\(?([A-F])\)?", r"^\(?([A-F](?:\s*,\s*[A-F])*)\)?(?:[.):,\s]|$)"]
    for pat in pats:
        m = re.findall(pat, t)
        if m:
            letters = sorted({c for c in re.findall(r"[A-F]", m[-1]) if c in valid})
            if letters:
                return (letters if multi else letters[-1:]), "letter"
    low = t.lower()
    hits = []
    for i, o in enumerate(opts):
        k = low.rfind(str(o).lower().strip(" ."))
        if k >= 0:
            hits.append((k, valid[i]))
    if hits:
        if multi:
            return sorted({c for _, c in hits}), "text"
        return [max(hits)[1]], "text"
    return [], "none"


def score_letters(q: Mapping[str, Any], letters: Optional[Sequence[str]]) -> float:
    """The reward of an already-parsed letter list."""
    if not letters:
        return 0.0
    return RW.reward(q, ", ".join(letters))


# --------------------------------------------------------------------------- #
# precomputed tool cache
# --------------------------------------------------------------------------- #


class ToolCache:
    """image_id -> cache entry.  ``roots``: directories with ``<sha[:2]>/<sha>.json`` entries and (optionally) ``_index/work.jsonl`` (image_id -> sha256).

    The cache is built once offline by running the expert models on every image; an entry is
    ``{"tools": {<tool>: {"status", "predictions", "confidence", "undetermined", "summary", "error", "elapsed_s"}}}``.
    """

    def __init__(self, roots: Optional[Sequence[str]] = None, max_entries: int = 20000):
        self.roots = [str(r) for r in (roots or DEFAULT_CACHE_ROOTS)]
        self.index: Dict[str, Dict[str, Any]] = {}
        for root in self.roots:
            wf = Path(root) / "_index" / "work.jsonl"
            if not wf.is_file():
                continue
            for line in open(wf, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                rec = {"sha256": r["sha256"], "modality": r.get("modality"), "path": r.get("path")}
                for iid in r.get("image_ids") or []:
                    self.index.setdefault(iid, rec)
        self._entries: Dict[str, Optional[Dict[str, Any]]] = {}
        self._sha_of_path: Dict[str, str] = {}
        self.max_entries = max_entries

    def resolve(self, image_id: str, path: Optional[str] = None, sha256: Optional[str] = None
                ) -> Optional[Dict[str, Any]]:
        """{sha256, modality, path} from the index (or the given sha256 / the file's sha256); None if unknown."""
        r = self.index.get(image_id)
        if r is not None:
            return r
        sha = sha256
        if sha is None and path and os.path.exists(path):
            sha = self._sha_of_path.get(path)
            if sha is None:
                h = hashlib.sha256()
                with open(path, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
                sha = self._sha_of_path[path] = h.hexdigest()
        return {"sha256": sha, "modality": None, "path": path} if sha else None

    def entry_file(self, sha: str) -> Optional[Path]:
        """Content-addressed: the first root that holds <sha[:2]>/<sha>.json."""
        for root in self.roots:
            p = Path(root) / sha[:2] / f"{sha}.json"
            if p.is_file():
                return p
        return None

    def entry(self, image_id: str, path: Optional[str] = None, sha256: Optional[str] = None
              ) -> Optional[Dict[str, Any]]:
        r = self.resolve(image_id, path, sha256)
        if r is None:
            return None
        sha = r["sha256"]
        if sha not in self._entries:
            if len(self._entries) > self.max_entries:
                self._entries.clear()
            p = self.entry_file(sha)
            try:
                self._entries[sha] = json.loads(p.read_text(encoding="utf-8")) if p else None
            except (OSError, ValueError):
                self._entries[sha] = None
        return self._entries[sha]


# --------------------------------------------------------------------------- #
# questions: pool format and the external benchmarks -> one normalised dict
# --------------------------------------------------------------------------- #

_DR5 = ["no", "mild", "moderate", "severe", "proliferative"]
_AMD4 = ["no", "early", "intermediate", "late"]
_BENCH_MODALITY = {"TOP": "UWF", "NEH": "OCT", "OCTDL": "OCT", "OCTID": "OCT", "UCSD": "OCT"}
_SOURCE_GROUP: Dict[str, str] = {}


def _ordinal_of(opt: str, scale: Sequence[str]) -> Optional[int]:
    """Grade / stage of a benchmark option text, None for anything off the scale (e.g. 'Advanced Diabetic Retinopathy', 'Diabetic Retinopathy Stage 3',
    'Diabetic Macular Edema', unrelated diseases)."""
    o = str(opt).lower().strip()
    key = "diabetic retinopathy" if scale is _DR5 else "macular degeneration"
    if key not in o or "edema" in o:
        return None
    for i, w in enumerate(scale):
        if o.startswith(w + " "):
            return i
    return None


def source_group(qid: str) -> str:
    if not _SOURCE_GROUP:
        p = Path(BENCH_DIR) / "source_group.jsonl"
        if p.is_file():
            for line in open(p, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    _SOURCE_GROUP[r["qid"]] = r["group"]
        _SOURCE_GROUP.setdefault("__loaded__", "1")
    return _SOURCE_GROUP.get(qid, "pool")


def normalize_question(item: Mapping[str, Any], cache: Optional[ToolCache] = None) -> Dict[str, Any]:
    """Pool questions pass through; benchmark rows (FunBench, OmniMedVQA) get image_id ``bench:<relpath>``, family (the analogous T1..T6 type), reward_type, ordinal,
    modality and source group."""
    q = dict(item)
    q["options"] = list(q["options"]) if not isinstance(q["options"], str) else ast.literal_eval(q["options"])
    q["gt_letters"] = list(q["gt_letters"]) if not isinstance(q["gt_letters"], str) else ast.literal_eval(q["gt_letters"])
    q["multi"] = q.get("multi") in (True, "True", "true", 1)
    if "bench" in q and "family" not in q:
        path = q.get("local_path") or q.get("path")
        q["path"] = path
        q["image_id"] = "bench:" + os.path.relpath(path, BENCH_ROOT)
        bench, task = q["bench"], q.get("task")
        src = q.get("dataset") or q.get("source")
        q["source"] = src
        style = None
        ordinal = None
        if bench == "FunBench":
            fam = {"L4a": "T1", "L4b": "T3" if q["multi"] else "T2", "L4c": "T4", "L4d": "T5"}[task]
            if task == "L4c":
                ordinal = [_ordinal_of(o, _DR5) for o in q["options"]]
                style = "funbench"
            elif task == "L4d":
                ordinal = [_ordinal_of(o, _AMD4) for o in q["options"]]
        elif bench == "OmniMedVQA":
            if task == "Lesion Grading":
                fam, style = "T4", "omni"
                ordinal = [_ordinal_of(o, _DR5) for o in q["options"]]
            else:
                fam, style = "T6", ("adam" if "Adam" in str(src) else "jsiec")
        else:
            raise ValueError(f"unknown benchmark {bench!r}: expected FunBench or OmniMedVQA")
        q["family"], q["style"] = fam, style
        q["reward_type"] = "multi" if q["multi"] else ("ordinal" if fam in ("T4", "T5") else "single")
        if q["reward_type"] == "ordinal":
            gi = LETTERS.index(q["gt_letters"][0])
            if ordinal is None or ordinal[gi] is None:  # gt not on the grade scale -> plain single-answer scoring
                q["reward_type"] = "single"
                ordinal = None
        q["ordinal"] = ordinal
        q["gt_ordinal"] = ordinal[LETTERS.index(q["gt_letters"][0])] if ordinal else None
        mod = None
        if cache is not None:
            r = cache.resolve(q["image_id"], path)
            mod = (r or {}).get("modality")
        if mod is None:
            mod = "UWF" if "ultra-widefield" in str(q.get("benchmark_image_path", path)).lower() else \
                _BENCH_MODALITY.get(str(src), "CFP")
        q["modality"] = mod
        q["source_group"] = source_group(q["qid"])
    else:
        q.setdefault("source_group", "pool")
    q.setdefault("style", None)
    return q


# --------------------------------------------------------------------------- #
# tool libraries
# --------------------------------------------------------------------------- #

_RULES: Dict[str, Dict[str, Any]] = {}


def _lib_key(lib: Optional[str]) -> str:
    """Cache key of a library directory: its RESOLVED path, so that a fixed path re-pointed at another library version (``lib/current`` is a symlink switched between
    versions) is read again; "none" stays as it is."""
    key = str(lib or "none")
    return key if key.lower() == "none" else os.path.realpath(key)


def load_rules(lib: Optional[str]) -> Dict[str, Any]:
    """The guideline entries of a library; their sha256 are verified against ``library_meta.json`` the first time a library is read."""
    key = _lib_key(lib)
    if key.lower() == "none":
        return {}
    if key not in _RULES:
        _RULES[key] = dict(GBK.load_rules(key, verify=True))
    return _RULES[key]


_DECL: Dict[Tuple[str, str], Tuple[Tuple[int, int], Any]] = {}
DESCRIPTIONS_FILE = "atomic_descriptions.json"
REMOVED_FILE = "removed.json"
SCOPE_FILE = "atomic_scope.json"
GEN_DIR = "gen_tools"
RENDER_DIR = "atomic_render"
_TASK_RE = re.compile(r"(T\d)[ :_]+([A-Za-z]{3})")


def _read_decl(lib: Optional[str], fname: str) -> Any:
    """A json declaration of the library (None when absent or unreadable), re-read when the file changes."""
    if not lib or str(lib).lower() == "none":
        return None
    p = Path(str(lib)) / fname
    try:
        st = p.stat()
    except OSError:
        return None
    sig = (st.st_mtime_ns, st.st_size)
    hit = _DECL.get((str(p), fname))
    if hit is not None and hit[0] == sig:
        return hit[1]
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        obj = None
    _DECL[(str(p), fname)] = (sig, obj)
    return obj


def alias_key(name: Any) -> str:
    """Normalised spelling of a tool name: stripped, lower case, runs of spaces / hyphens -> '_'."""
    return re.sub(r"[\s\-]+", "_", str(name or "").strip().lower())


def load_removed(lib: Optional[str]) -> Set[str]:
    """``<lib>/removed.json`` ``{"removed": [tool, ...]}``: tools deleted from the library.  They are not listed to the policy and a call to one is a call to an unknown tool."""
    raw = _read_decl(lib, REMOVED_FILE)
    names = raw.get("removed") if isinstance(raw, dict) else None
    return {str(x) for x in names} if isinstance(names, list) else set()


def load_atomic_scope(lib: Optional[str]) -> Dict[str, Set[str]]:
    """``<lib>/atomic_scope.json`` ``{tool: ["T7 CFP", ...]}`` (flat, or under ``scope``): the tool is NOT listed on questions of these types (family + modality, written
    ``T7 CFP``; ``T7:CFP`` is read too)."""
    raw = _read_decl(lib, SCOPE_FILE)
    if isinstance(raw, dict) and isinstance(raw.get("scope"), dict):
        raw = raw["scope"]
    out: Dict[str, Set[str]] = {}
    for tool, tasks in (raw.items() if isinstance(raw, dict) else ()):
        keys = set()
        for t in tasks if isinstance(tasks, list) else []:
            m = _TASK_RE.fullmatch(str(t).strip())
            if m:
                keys.add(f"{m.group(1).upper()} {m.group(2).upper()}")
        if keys:
            out[str(tool)] = keys
    return out


def load_tool_descriptions(lib: Optional[str]) -> Dict[str, str]:
    """``<lib>/atomic_descriptions.json`` -> ``{atomic tool: description shown to the policy}`` (flat ``{tool: text}``, or under ``descriptions``)."""
    raw = _read_decl(lib, DESCRIPTIONS_FILE)
    if isinstance(raw, dict):
        d = raw.get("descriptions") if isinstance(raw.get("descriptions"), dict) else raw
        return {str(k): str(v) for k, v in d.items() if isinstance(v, str) and v.strip()}
    return {}


def load_generated_tools(lib: Optional[str]) -> Dict[str, Any]:
    """The generated tool packages ``<lib>/gen_tools/<name>/`` -> ``{name: GeneratedTool}``; {} when the directory is absent."""
    if not lib or str(lib).lower() == "none" or not (Path(str(lib)) / GEN_DIR).is_dir():
        return {}
    from cotap.tools.runtime import load_generated

    return load_generated(str(lib))


def load_atomic_render(lib: Optional[str]) -> Dict[str, Any]:
    """The render overrides ``<lib>/atomic_render/<tool>.py`` (+ ``.json`` with the question types) -> ``{atomic tool: AtomicRender}``; {} when the directory is absent."""
    if not lib or str(lib).lower() == "none" or not (Path(str(lib)) / RENDER_DIR).is_dir():
        return {}
    from cotap.tools.runtime import load_atomic_render as _load

    return _load(str(lib))


# --------------------------------------------------------------------------- #
# unknown tool names
# --------------------------------------------------------------------------- #

_NAME_PREFIXES = ("skill", "cfp", "oct", "uwf")


def _core(name: str) -> List[str]:
    """Name tokens without the modality / skill prefixes (cfp_skill_dr_icdr_assessment -> [dr, icdr, assessment])."""
    toks = [t for t in re.split(r"[^a-z0-9]+", str(name).lower()) if t]
    while len(toks) > 1 and toks[0] in _NAME_PREFIXES:
        toks = toks[1:]
    return toks


def closest_tools(name: str, candidates: Sequence[str], k: int = 3) -> List[str]:
    """The k candidate names closest to ``name``: max of the character similarity of the prefix-stripped core names and their token overlap (Jaccard), plus a small weight on
    the full-name similarity; ties by name."""
    q_core, q_full = _core(name), str(name).lower()
    qs = "_".join(q_core)

    def score(c: str) -> float:
        c_core = _core(c)
        cs = "_".join(c_core)
        ratio = difflib.SequenceMatcher(None, qs, cs).ratio()
        a, b = set(q_core), set(c_core)
        jac = len(a & b) / len(a | b) if a | b else 0.0
        return max(ratio, jac) + 0.25 * difflib.SequenceMatcher(None, q_full, c.lower()).ratio()

    return sorted(dict.fromkeys(candidates), key=lambda c: (-score(c), c))[:k]


def resolve_alias(name: str, shown: Sequence[str]) -> Optional[str]:
    """The ONE shown tool whose prefix-stripped core name equals that of ``name`` (None if zero or several match, or if ``name`` is itself shown).  finalize is never a target;
    a name starting with ``skill_`` is never resolved."""
    if name in shown or str(name).lower().startswith("skill_"):
        return None
    core = _core(name)
    hits = [t for t in dict.fromkeys(shown) if t != FINALIZE and _core(t) == core]
    return hits[0] if len(hits) == 1 else None


# --------------------------------------------------------------------------- #
# the environment
# --------------------------------------------------------------------------- #


class AgentEnv:
    def __init__(self, library_dir: Optional[str] = None, *, max_turns: int = DEFAULT_MAX_TURNS, max_parallel_calls: int = DEFAULT_MAX_PARALLEL_CALLS,
                 cache: Optional[ToolCache] = None, token_counter: Optional[Callable[[str], int]] = None):
        self.lib_dir = None if str(library_dir or "none").lower() == "none" else str(library_dir)
        self.max_turns = int(max_turns)
        self.max_parallel_calls = max(1, int(max_parallel_calls))
        self.cache = cache or ToolCache()
        self.token_counter = token_counter
        self.all_rules = load_rules(self.lib_dir)               # guideline entries: the policy reads them through guideline_lookup(name)
        self.removed: Set[str] = set()                          # removed.json, read at reset
        self.tool_descriptions = load_tool_descriptions(self.lib_dir)
        self.atomic_scope = load_atomic_scope(self.lib_dir)     # atomic_scope.json: tool -> question types it is hidden on
        self.all_gen = load_generated_tools(self.lib_dir)       # gen_tools/: generated tool packages
        self.gen_tools: Dict[str, Any] = {}
        self.all_render = load_atomic_render(self.lib_dir)      # atomic_render/: rewritten observations of atomic tools
        self.render_over: Dict[str, Any] = {}                   # ... those that apply to the current question (tool shown, question type listed)
        self._render_error: Optional[str] = None
        self.done = True

    # ----------------------------------------------------------------- setup
    def reset(self, q: Mapping[str, Any], episode_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """``q`` = normalize_question(...).  Returns [system, user(image, text)]; ``self.tools`` = the tool schemas."""
        self.q = dict(q)
        self.modality = str(q["modality"]).upper()
        self.episode_id = episode_id or uuid.uuid4().hex[:16]
        self.entry = self.cache.entry(q["image_id"], q.get("path"), q.get("sha256"))
        removed = self.removed = load_removed(self.lib_dir)
        task_ = f"{q.get('family')} {self.modality}"           # the question type, e.g. "T7 CFP"
        hidden = {t for t, tasks in self.atomic_scope.items() if task_ in tasks}
        self.atomic_tools = [t for t in RV.TOOLS_BY_MODALITY.get(self.modality, ()) if t not in removed and t not in hidden]
        self.gen_tools = {n: g for n, g in sorted(self.all_gen.items()) if n not in removed and n not in hidden and g.applies_to(self.modality, q.get("family"))}
        self.render_over = {t: (r.for_type(task_) if hasattr(r, "for_type") else r) for t, r in self.all_render.items() if t in self.atomic_tools and task_ in r.types}
        self.rules = GBK.rules_for(self.all_rules, self.modality)
        self.tools = ([atomic_schema(t) for t in self.atomic_tools] + [g.schema() for g in self.gen_tools.values()]
                      + ([GBK.lookup_schema(self.rules)] if self.rules else []) + [FINALIZE_SCHEMA])
        for t_ in self.tools:                                   # the library's rewritten atomic-tool descriptions (same names, nothing hidden)
            fn_ = t_.get("function", {})
            if fn_.get("name") in self.tool_descriptions and fn_["name"] in self.atomic_tools:
                fn_["description"] = self.tool_descriptions[fn_["name"]]
        self.turns: List[Dict[str, Any]] = []
        self.turn = 0
        self.done = False
        self.awaiting_final = False
        self.final_prompt_used = False
        self.awaiting_reminder = False
        self.reminder_used = False
        self.empty_reminder_used = False
        self.finalize_extra_keys: List[str] = []
        self.obs_role = "tool"
        self.answer: Optional[str] = None
        self.answer_source: Optional[str] = None
        self.last_text: str = ""
        self.text_answer: str = ""  # last plain-text (no tool call) reply, for lenient scoring
        self.format_ok: Optional[bool] = None
        self.end_reason: Optional[str] = None
        self.cost_s = 0.0
        has_tools = bool(self.atomic_tools or self.rules or self.gen_tools)
        system = SYSTEM_TEMPLATE.format(
            modality_text=MODALITY_TEXT.get(self.modality, "fundus image"),
            tool_note=(TOOL_NOTE + (RULE_NOTE if self.rules else "")) if has_tools else "",
            rules=(RULES_TOOLS.format(k=self.max_parallel_calls, t=self.max_turns) if has_tools else RULES_NO_TOOLS))
        self.messages = [{"role": "system", "content": system},
                         {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q["prompt"]}]}]
        return self.messages

    def tool_shas(self) -> Dict[str, str]:
        """sha256 of the code of everything beyond names and descriptions that shapes the initial prompt or the observations: the guideline entries shown, the generated
        tools (code + name + type + description) and the render overrides that apply to THIS question.  Part of the initial-prompt fingerprint of the gate."""
        out = {"rule:" + n: r.sha256() for n, r in sorted(getattr(self, "rules", {}).items())}
        out.update({"gen:" + n: g.sha256() for n, g in sorted(getattr(self, "gen_tools", {}).items())})
        out.update({"render:" + t: r.sha256() for t, r in sorted(getattr(self, "render_over", {}).items())})
        return out

    # ----------------------------------------------------------------- step
    def step_text(self, text: str) -> Tuple[List[str], bool]:
        """One assistant turn.  Returns (observations -- one per executed call, done)."""
        if self.done:
            raise RuntimeError("step on a finished episode")
        self.turn += 1
        self.last_text = text or ""
        head: Dict[str, Any] = {"turn": self.turn, "assistant_text": (text or "")[:600], "assistant_tail": (text or "")[-300:]}
        calls, err = parse_tool_calls(text, self.tools)
        self.obs_role = "tool"
        if self.awaiting_final or self.awaiting_reminder:  # the extra answer turn after FINAL_PROMPT / TEXT_REMINDER
            after = "final prompt" if self.awaiting_final else "reminder"
            fin = [c for c in calls if c.get("name") == FINALIZE] if err is None else []
            if err is None and len(calls) == 1 and fin:
                return self._finalize(fin[0], head)
            if err == "no <tool_call> block":
                self.text_answer = text or ""
                if self.awaiting_final:
                    self.turns.append({**head, "call": 0, "name": None, "arguments": None, "kind": "final_text",
                                       "observation_tokens": 0})
                    return [], self._end(answer=text, source="final_prompt_text", fmt=True, reason="final_prompt_text")
                self.turns.append({**head, "call": 0, "name": None, "arguments": None, "kind": "text_answer",
                                   "observation_tokens": 0})
                return [], self._end(answer=None, source="text", fmt=False, reason="no tool call after reminder")
            self.turns.append({**head, "call": 0, "name": None, "arguments": None, "kind": "format_error",
                               "error": err or f"tool calls after the {after}", "observation_tokens": 0})
            return [], self._end(answer=None, source="text" if self.text_answer else None, fmt=False,
                                 reason=f"format: {after} ignored")
        if err == "no <tool_call> block":
            self.text_answer = text or ""
            self.turns.append({**head, "call": 0, "name": None, "arguments": None, "kind": "text_answer",
                               "observation_tokens": 0, "reminder": True})
            self.awaiting_reminder = self.reminder_used = True
            self.obs_role = "user"
            return [TEXT_REMINDER], False
        if err is None and len(calls) > 1 and any(c.get("name") == FINALIZE for c in calls):
            err = "finalize must be the only call of its turn"
        if err is not None:
            self.turns.append({**head, "call": 0, "name": None, "arguments": None, "kind": "format_error",
                               "error": err, "observation_tokens": 0})
            return [], self._end(answer=None, source=None, fmt=False, reason=f"format: {err}")
        if calls[0].get("name") == FINALIZE:
            return self._finalize(calls[0], head)
        run, skipped = calls[: self.max_parallel_calls], calls[self.max_parallel_calls:]
        obs: List[str] = []
        recs: List[Dict[str, Any]] = []
        for i, c in enumerate(run):
            name = str(c.get("name") or "")
            args = c.get("arguments")
            args = dict(args) if isinstance(args, Mapping) else args
            rec = ({**head} if i == 0 else {"turn": head["turn"]})
            rec.update(call=i, n_in_turn=len(calls), name=name, arguments=args, syntax=c.get("syntax"))
            note = ""
            if name not in self.atomic_tools and name not in self.gen_tools and alias_key(name) not in {alias_key(x) for x in self.removed}:   # a deleted tool stays unknown
                target = resolve_alias(name, self.atomic_tools + list(self.gen_tools))
                if target is not None:
                    note = ALIAS_NOTE.format(x=name, y=target) + "\n"
                    rec.update(name=target, called_as=name, alias_resolved=True)
                    name = target
            if name in self.atomic_tools:
                o, cost = self._atomic(name)
                rec.update(kind="atomic", cost_s=cost)
                if self._render_error:                        # the render override failed, the original rendering was used
                    rec["render_error"] = self._render_error
            elif name == GBK.GUIDELINE_LOOKUP and self.rules:
                o, ok_, rname = self._guideline(args if isinstance(args, dict) else {})
                if ok_:
                    rec.update(kind="guideline", cost_s=0.0, rule=rname)
                    cost = 0.0
                else:
                    rec.update(kind="invalid", cost_s=0.0, error="bad guideline_lookup arguments")
                    cost = 0.0
            elif name in self.gen_tools:                      # generated tool: render(compute(qid)), "error" on failure; recorded as a skill call
                res_ = self.gen_tools[name].execute(self.q, self.entry)
                o, cost = res_["text"], res_["cost_s"]
                rec.update(kind="skill", cost_s=cost, generated=True, **({"error": res_["error"]} if res_["error"] else {}))
            else:
                shown = self.atomic_tools + list(self.gen_tools) + ([GBK.GUIDELINE_LOOKUP] if self.rules else []) + [FINALIZE]
                sugg = closest_tools(name, shown, k=3)
                o = (f"Error: unknown tool '{name}' (not executed). The closest tools available in this session "
                     f"are: {', '.join(sugg)}. Call tools only by their exact names from the tool list.")
                cost = 0.0
                rec.update(suggestions=sugg, kind="invalid", cost_s=0.0, error="unknown tool")
            self.cost_s += cost
            obs.append(note + o)
            recs.append(rec)
        if skipped:
            obs[-1] += "\n" + SKIP_NOTICE_NAMES.format(k=self.max_parallel_calls, n=len(skipped),
                                                      names=", ".join(str(c.get("name") or "?") for c in skipped))
        if self.turn >= self.max_turns:
            obs[-1] += "\n" + FINAL_PROMPT.format(t=self.max_turns)
            self.awaiting_final = self.final_prompt_used = True
        elif self.turn == self.max_turns - 1:
            obs[-1] += "\n" + LAST_TOOL_TURN_NOTICE
        self._record(recs, obs, skipped)
        return obs, False

    def _record(self, recs, obs, skipped):
        for rec, o in zip(recs, obs):
            rec.update(observation=o, observation_tokens=self._ntok(o))
        for j, c in enumerate(skipped):
            recs.append({"turn": recs[0]["turn"] if recs else self.turn, "call": len(recs) + j, "name": str(c.get("name") or ""),
                         "arguments": c.get("arguments"), "kind": "skipped", "observation_tokens": 0})
        self.turns.extend(recs)

    def _finalize(self, call: Mapping[str, Any], head: Dict[str, Any]) -> Tuple[List[str], bool]:
        args = call.get("arguments")
        rec = {**head, "call": 0, "name": FINALIZE, "arguments": args, "kind": "finalize", "observation_tokens": 0,
               "syntax": call.get("syntax")}
        ans = None
        if isinstance(args, Mapping):
            extra = sorted(str(k) for k in args if k != "answer")
            if "answer" in args:
                ans = args["answer"]
                ans = ", ".join(map(str, ans)) if isinstance(ans, (list, tuple)) else ("" if ans is None else str(ans))
                if extra:
                    rec["ignored_keys"] = extra
                    self.finalize_extra_keys = sorted(set(self.finalize_extra_keys) | set(extra))
            else:
                ans = ""
            if ans.strip().lower().strip(".") in EMPTY_ANSWERS:
                if not self.empty_reminder_used:       # ONE reminder, then the answer turn
                    rec.update(kind="empty_answer", reminder=True, error="empty finalize answer")
                    self.turns.append(rec)
                    self.empty_reminder_used = self.reminder_used = True
                    self.awaiting_final, self.awaiting_reminder = False, True
                    self.obs_role = "user"
                    return [EMPTY_ANSWER_REMINDER], False
                ans = None
        if ans is None or not ans.strip():
            rec.update(kind="format_error", error=f"finalize needs exactly {{answer: letters}}, got {args!r}")
            self.turns.append(rec)
            return [], self._end(answer=None, source=None, fmt=False, reason="format: bad finalize arguments")
        self.turns.append(rec)
        src = ("finalize_after_prompt" if self.awaiting_final else
               "finalize_after_reminder" if self.awaiting_reminder else "finalize")
        return [], self._end(answer=ans, source=src, fmt=True, reason="finalize")

    def _end(self, *, answer: Optional[str], source: Optional[str], fmt: bool, reason: str) -> bool:
        self.done = True
        self.answer, self.answer_source, self.format_ok, self.end_reason = answer, source, fmt, reason
        return True

    def abort(self, reason: str) -> None:
        if not self.done:
            self._end(answer=None, source="text" if self.text_answer else None, fmt=True, reason=reason)

    # ----------------------------------------------------------------- tools
    def _ntok(self, s: str) -> int:
        if not s:
            return 0
        return int(self.token_counter(s)) if self.token_counter else int(math.ceil(len(s) / 2.6))

    def _atomic(self, tool: str) -> Tuple[str, float]:
        self._render_error = None
        if self.entry is None:
            return f"- {tool}: no cached output for this image", 0.0
        e = (self.entry.get("tools") or {}).get(tool)
        if not isinstance(e, Mapping):
            return f"- {tool}: no cached output for this image", 0.0
        over = self.render_over.get(tool)
        if over is not None and e.get("status") == "ok":            # render override (only for an ok record; "no result" texts stay the original's)
            text, self._render_error = over.observation(e, lambda: RV.render_atomic(tool, e))
            return text, RV.elapsed(e)
        return RV.render_atomic(tool, e), RV.elapsed(e)

    def _guideline(self, args: Dict[str, Any]) -> Tuple[str, bool, Optional[str]]:
        """guideline_lookup(name): the text of one guideline entry shown in this session; (text, ok, entry name)."""
        names = sorted(self.rules)
        nm = args.get("name")
        if not isinstance(nm, str) or nm not in self.rules:
            return (f"Error: guideline_lookup needs the argument name, one of: {', '.join(names)}." + (f" Got {nm!r}." if nm is not None else ""), False, None)
        return self.rules[nm].lookup_output(), True, nm

    # ----------------------------------------------------------------- result
    def scores(self) -> Dict[str, Any]:
        q = self.q
        opts, multi = q["options"], bool(q.get("multi"))
        strict_letters = None
        if self.answer_source in STRICT_SOURCES and self.answer:
            strict_letters = RW.parse_letters(self.answer, len(opts), multi=(q.get("reward_type") == "multi" or multi))
        strict = score_letters(q, strict_letters)
        lenient_src = self.answer if self.answer is not None else (self.text_answer if self.answer_source == "text" else "")
        len_letters, how = parse_lenient(lenient_src or "", opts, multi)
        lenient = score_letters(q, len_letters)
        return {"strict_score": strict, "lenient_score": lenient, "strict_letters": strict_letters,
                "lenient_letters": len_letters, "lenient_how": how,
                "strict_exact": float(strict == 1.0), "lenient_exact": float(lenient == 1.0)}

    def trajectory(self) -> Dict[str, Any]:
        calls = [t for t in self.turns if t.get("kind") in ("atomic", "skill")]
        q = self.q
        traj = {
            "episode_id": self.episode_id, "qid": q.get("qid"), "image_id": q["image_id"],
            "question": q.get("question") or q.get("prompt"), "family": q.get("family"), "style": q.get("style"),
            "modality": self.modality, "source": q.get("source"), "source_group": q.get("source_group"),
            "bench": q.get("bench"), "task": q.get("task"),
            "gt": q.get("gt_letters"), "library": self.lib_dir or "none",
            "tools_shown": [s["function"]["name"] for s in self.tools],
            "turns": self.turns, "answer": self.answer, "answer_source": self.answer_source,
            "final_grade": self.answer, "n_calls": len(calls),
            "n_skill_calls": sum(1 for t in calls if t["kind"] == "skill"),
            "n_rule_calls": sum(1 for t in self.turns if t.get("kind") == "guideline"), "rules_called": sorted({str(t["rule"]) for t in self.turns if t.get("kind") == "guideline" and t.get("rule")}),
            "n_invalid": sum(1 for t in self.turns if t.get("kind") == "invalid"),
            "n_skipped": sum(1 for t in self.turns if t.get("kind") == "skipped"),
            "n_alias_resolved": sum(1 for t in self.turns if t.get("alias_resolved")),
            "cost_s": round(self.cost_s, 4), "n_turns": self.turn, "format_ok": self.format_ok,
            "final_prompt_used": self.final_prompt_used, "end_reason": self.end_reason,
            "reminder_used": self.reminder_used, "empty_reminder_used": self.empty_reminder_used,
            "finalize_extra_keys": list(self.finalize_extra_keys),
            "final_prompt_ignored": bool(self.final_prompt_used and self.answer_source not in ("finalize_after_prompt", "finalize_after_reminder")),
            "truncated": self.end_reason in ("max_turns", "response_length"),
            "cache_hit": self.entry is not None,
        }
        traj.update(self.scores())
        traj["reward"] = traj["strict_score"]
        opts = q["options"]

        def texts(letters):
            return [opts[LETTERS.index(x)] for x in (letters or []) if LETTERS.index(x) < len(opts)]
        traj.update(options=opts, gt_text=q.get("gt_text") if q.get("gt_text") is not None else texts(q["gt_letters"]),
                    pred_text_strict=texts(traj["strict_letters"]), pred_text_lenient=texts(traj["lenient_letters"]),
                    bucket=q.get("bucket"), multi=bool(q.get("multi")), reward_type=q.get("reward_type"))
        return traj


__all__ = ["AgentEnv", "ToolCache", "normalize_question", "parse_lenient", "score_letters", "FINAL_PROMPT", "TEXT_REMINDER", "closest_tools",
           "resolve_alias", "ALIAS_NOTE", "load_tool_descriptions", "load_atomic_scope", "load_generated_tools", "load_atomic_render", "alias_key",
           "SKIP_NOTICE_NAMES", "EMPTY_ANSWER_REMINDER", "FINALIZE_SCHEMA", "DEFAULT_CACHE_ROOTS"]
