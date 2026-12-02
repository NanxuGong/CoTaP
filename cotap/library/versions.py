"""Library versions of a run: what the tool optimizer's actions do to a tool library.

The layout, versions and the current / candidate links are cotap/library/store.py's (``LibraryStore``: versions/vNNNN, current -> ..., candidate -> ...).  An action adds these to a
version directory, all optional (a library without them behaves as the initial library)::

    gen_tools/<name>/tool.py      a generated tool: DESCRIPTION, compute(qid) -> dict, render(values) -> str          (cotap/tools/runtime.py)
    gen_tools/<name>/meta.json    {"name", "task": "T4 CFP", "created_step", "description"?: override of DESCRIPTION}
    atomic_descriptions.json      {tool: text}  the policy sees this text instead of the tool's own (the environment's DESCRIPTIONS_FILE; flat or under "descriptions")
    atomic_scope.json             {tool: ["T7 CFP", ...]}  the tool is not shown on these question types (the environment builds the tool list without it)
    atomic_render/<tool>.py       def render(record) -> str : how an ATOMIC tool's raw record is written for the policy; used only on the types listed in
    atomic_render/<tool>.json     {"tool", "types": ["T7 CFP", ...]}  (elsewhere renderers.render_atomic); the code hash is in the environment's tool_shas()
    removed.json                  {"removed": [...]}  deleted tools: not listed, a call is unknown
    last_action.json              the action that produced this version (parent, action)

Actions (the code field is the tool.py / render.py text)::

    {"kind": "generate",    "task": "T4 CFP", "code": <tool.py>, "step": 10, "name": "gen_T4_CFP_s10"}
    {"kind": "code",        "tool": <generated tool>, "code": <tool.py>, "step": 20}
    {"kind": "description", "tool": <atomic or generated tool>, "text": <=600 chars, "target": "T4 CFP"}
    {"kind": "scope",       "tool": <atomic or generated tool>, "remove": ["T7 CFP", ...], "target": "T7 CFP"}
    {"kind": "render",      "tool": <atomic tool>, "types": ["T7 CFP", ...], "code": <render.py>, "target": "T7 CFP" (in types)}
    {"kind": "delete",      "tool": <atomic or generated tool>, "target": "T7 CFP"}

``target`` is the question type the action answers (a generate / code action targets its tool's own type); the gate (gate.py) adopts on it.  An action is a replayable diff:
``build_candidate`` applies it to ANY base version (the gate applies the actions of a step in order, each on top of the adopted ones).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Set

from cotap.library import store as L
from cotap.tools import runtime as TR

GEN_DIR = TR.GEN_DIR
SCOPE_FILE = "atomic_scope.json"
DESCRIPTIONS_FILE = L.ATOMIC_DESC_FILE
REMOVED_FILE = L.REMOVED_FILE
RENDER_DIR = TR.RENDER_DIR
LAST_FILE = "last_action.json"                  # the action that produced this version (parent, action)
MAX_DESCRIPTION = L.MAX_DESCRIPTION             # 600, the longest description anywhere (a generated tool's own limit, 400, is a program check of the tool optimizer)
KINDS = ("generate", "code", "description", "scope", "render", "delete")
_VERSION_LOCK = threading.Lock()


class ActionError(ValueError):
    """an action that cannot be applied (the message is what the optimizer is told)."""


# --------------------------------------------------------------------------- reading a version
def generated_tools(lib: Any) -> Dict[str, TR.GeneratedTool]:
    return TR.load_generated(str(lib))


def removed(lib: Any) -> Set[str]:
    return L.removed(Path(lib))


def scope_removed(lib: Any) -> Dict[str, List[str]]:
    """{tool: [task, ...]} of atomic_scope.json (flat or under "scope")."""
    raw = L.read_json(Path(lib) / SCOPE_FILE, {}) or {}
    raw = raw.get("scope", raw) if isinstance(raw.get("scope"), dict) else raw
    out: Dict[str, List[str]] = {}
    for tool, tasks in raw.items():
        keys = [k for k in (TR.task_key(t) for t in (tasks if isinstance(tasks, list) else [])) if k]
        if keys:
            out[str(tool)] = sorted(set(keys))
    return out


def description_overrides(lib: Any) -> Dict[str, str]:
    """{atomic tool: the text the policy sees instead of the tool's own} (atomic_descriptions.json)."""
    raw = L.read_json(Path(lib) / DESCRIPTIONS_FILE, {}) or {}
    raw = raw.get("descriptions", raw) if isinstance(raw.get("descriptions"), dict) else raw
    return {str(k): str(v) for k, v in raw.items() if isinstance(v, str) and v.strip()}


def render_overrides(lib: Any) -> Dict[str, Dict[str, Any]]:
    """{atomic tool: {"types": [...], "sha256": code hash}} of atomic_render/ in a version."""
    return {t: {"types": sorted(r.types), "sha256": r.sha256()[:12]} for t, r in sorted(TR.load_atomic_render(str(lib)).items())}


def view(lib: Any) -> Dict[str, Any]:
    """the state of a version that matters to the tool optimizer (json-able): what it reads as the library state and what a version diff compares."""
    lib = Path(lib)
    gone = removed(lib)
    return {"version": lib.name,
            "atomic_tools": {t: m for t, m in L.atomic_tools().items() if t not in gone},
            "generated_tools": {n: {"task": g.task, "created_step": g.created_step, "description": g.description, "sha256": g.sha256()[:12]}
                                for n, g in sorted(generated_tools(lib).items()) if n not in gone},
            "description_overrides": description_overrides(lib),
            "scope_removed": scope_removed(lib),
            "render_overrides": render_overrides(lib),
            "deleted": sorted(gone)}


def diff(old: Any, new: Any) -> Dict[str, Any]:
    """what changed between two versions (recorded in the step log)."""
    a, b = view(old), view(new)
    out: Dict[str, Any] = {"old": a["version"], "new": b["version"]}
    ga, gb = a["generated_tools"], b["generated_tools"]
    out["generated_added"] = sorted(set(gb) - set(ga))
    out["generated_removed"] = sorted(set(ga) - set(gb))
    out["generated_changed"] = sorted(n for n in set(ga) & set(gb) if ga[n] != gb[n])
    da, db = a["description_overrides"], b["description_overrides"]
    out["descriptions_changed"] = sorted(t for t in set(da) | set(db) if da.get(t) != db.get(t))
    sa, sb = a["scope_removed"], b["scope_removed"]
    out["scope_changed"] = {t: sb.get(t, []) for t in sorted(set(sa) | set(sb)) if sa.get(t) != sb.get(t)}
    ra, rb = a["render_overrides"], b["render_overrides"]
    out["render_changed"] = sorted(t for t in set(ra) | set(rb) if ra.get(t) != rb.get(t))
    out["deleted_added"] = sorted(set(b["deleted"]) - set(a["deleted"]))
    return out


# --------------------------------------------------------------------------- tool code checks
def validate_tool_source(code: str) -> Optional[str]:
    """None, or why this tool.py cannot be a generated tool: it must pass the static check (``tools.runtime.validate_tool_static``: DESCRIPTION and compute(qid) defined,
    whitelisted imports, no file reader, no label-access name; no rule on the top level), execute under the time limit with the restricted
    builtins, and give a DESCRIPTION string.  (The tool optimizer's program checks -- errors on the training questions, constants, description rules -- come on top.)"""
    err = TR.validate_tool_static(code)
    if err:
        return err
    try:
        ns = TR.exec_tool_source(code, "tool.py")
    except Exception as e:      # noqa: BLE001
        return f"tool.py fails when loaded: {type(e).__name__}: {str(e)[:200]}"
    d = ns.get("DESCRIPTION")
    if not isinstance(d, str) or not d.strip():
        return "DESCRIPTION must be a non-empty string"
    if len(d) > MAX_DESCRIPTION:
        return f"DESCRIPTION is longer than {MAX_DESCRIPTION} characters"
    if not callable(ns.get("compute")):
        return "compute is not callable"
    return None


def validate_render_source(code: str) -> Optional[str]:
    """None, or why this cannot be an ``atomic_render/<tool>.py``: it must define render(record) and read only that record (imports limited to math and re; no file,
    network, os, sys or hx).  The static check lives in tools.runtime, where the environment applies it again when it loads the file."""
    return TR.validate_render_source(code)


# --------------------------------------------------------------------------- actions
def normalize_action(a: Mapping[str, Any], lib: Any = None) -> Dict[str, Any]:
    """the canonical form of an action (see the module doc); ActionError when it is not an action.  ``lib``: the base version, needed to find the type a code action targets."""
    a = dict(a)
    kind = a.get("kind")
    if kind not in KINDS:
        raise ActionError(f"unknown action {a.get('op') or a.get('kind')}/{a.get('change')}")
    out: Dict[str, Any] = {"kind": kind}
    if kind == "generate":
        task = TR.task_key(a.get("task"))
        if not task:
            raise ActionError("generate needs a task ('T4 CFP')")
        if not a.get("name"):
            raise ActionError("generate needs a tool name")
        out.update(task=task, code=a.get("code") or "", step=int(a.get("step") or 0), target=task, name=str(a["name"]))
    else:
        tool = str(a.get("tool") or "")
        if not tool:
            raise ActionError(f"{kind} needs a tool")
        out["tool"] = tool
        if kind == "code":
            out.update(code=a.get("code") or "", step=int(a.get("step") or 0))
            g = generated_tools(lib).get(tool) if lib is not None else None
            out["target"] = g.task if g is not None else TR.task_key(a.get("target"))
            if out["target"] is None:
                raise ActionError(f"cannot tell the type of {tool}: 'code' applies to generated tools only")
        else:
            target = TR.task_key(a.get("target"))
            if target is None:
                raise ActionError("every action names its target type, e.g. \"target\": \"T4 CFP\" (the ledger item's type)")
            out["target"] = target
            if kind == "description":
                out["text"] = str(a.get("text") if a.get("text") is not None else "").strip()
            elif kind == "scope":
                rem = [TR.task_key(t) for t in (a.get("remove") or [])]
                if not rem or None in rem:
                    raise ActionError(f"scope needs 'remove': a list of types like 'T7 CFP', got {a.get('remove')}")
                out["remove"] = sorted(set(rem))
            elif kind == "render":
                types = [TR.task_key(t) for t in (a.get("types") or [])]
                if not types or None in types:
                    raise ActionError(f"render needs 'types': a list of types like 'T7 CFP', got {a.get('types')}")
                out.update(types=sorted(set(types)), code=a.get("code") or "")
                if target not in out["types"]:
                    raise ActionError(f"the target type {target} must be one of the render's types {out['types']}")
    return out


def _tool_modality(lib: Path, tool: str) -> Optional[str]:
    g = generated_tools(lib).get(tool)
    return g.modality if g is not None else L.atomic_tools().get(tool)


def _write_gen(lib: Path, name: str, task: str, code: str, step: int, extra: Optional[Mapping[str, Any]] = None) -> None:
    d = lib / GEN_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    (d / TR.TOOL_FILE).write_text(code if code.endswith("\n") else code + "\n", encoding="utf-8")
    meta = L.read_json(d / TR.META_FILE, {}) or {}
    meta.update({"name": name, "task": task})
    meta.setdefault("created_step", int(step))
    meta.update(extra or {})
    L.write_json(d / TR.META_FILE, meta)


def apply_action(lib: Any, action: Mapping[str, Any]) -> Dict[str, Any]:
    """apply one action to the version directory ``lib`` IN PLACE (a fresh copy, which ``build_candidate`` makes); -> the canonical action (a generate gets its name).
    Raises ActionError and leaves ``lib`` as it was when the action cannot be applied."""
    lib = Path(lib)
    a = normalize_action(action, lib)
    kind = a["kind"]
    gens = generated_tools(lib)
    gone = removed(lib)
    atomic = L.atomic_tools()
    if kind == "generate":
        err = validate_tool_source(a["code"])
        if err:
            raise ActionError(err)
        name = a["name"]
        if not TR.NAME_RE.fullmatch(name):
            raise ActionError(f"tool name {name!r} must be a plain identifier")
        if name in gens or name in atomic or (lib / GEN_DIR / name).exists():
            raise ActionError(f"{name} already exists")
        if name in gone:
            raise ActionError(f"{name} was deleted earlier: a deleted name is not used again")
        _write_gen(lib, name, a["task"], a["code"], a["step"])
        return a
    tool = a["tool"]
    if tool in gone:
        raise ActionError(f"{tool} was deleted earlier")
    is_gen, is_atomic = tool in gens, tool in atomic
    if not (is_gen or is_atomic):
        raise ActionError(f"unknown tool {tool}: only atomic tools and generated tools can be changed")
    if kind == "code":
        if not is_gen:
            raise ActionError(f"'code' applies to generated tools only; {tool} is not one")
        err = validate_tool_source(a["code"])
        if err:
            raise ActionError(err)
        _write_gen(lib, tool, gens[tool].task, a["code"], gens[tool].created_step or 0, {"modified_step": a["step"]})
    elif kind == "description":
        text = a["text"]
        if not (0 < len(text) <= MAX_DESCRIPTION):
            raise ActionError(f"description must be 1..{MAX_DESCRIPTION} characters")
        if is_gen:
            meta = L.read_json(gens[tool].dir / TR.META_FILE, {}) or {}
            meta["description"] = text
            L.write_json(gens[tool].dir / TR.META_FILE, meta)
        else:
            L.set_description(lib, tool, text)
    elif kind == "scope":
        mod = _tool_modality(lib, tool)
        have = set(scope_removed(lib).get(tool, []))
        new = [t for t in a["remove"] if t not in have]
        wrong = [t for t in a["remove"] if t.split()[1] != mod]
        if wrong:
            raise ActionError(f"{tool} is a {mod} tool: it is never shown on {wrong}")
        if not new:
            raise ActionError(f"{tool} is already not shown on {a['remove']}")
        d = L.read_json(lib / SCOPE_FILE, {}) or {}
        box = d["scope"] if isinstance(d.get("scope"), dict) else d
        box[tool] = sorted(have | set(new))
        L.write_json(lib / SCOPE_FILE, d)
    elif kind == "render":
        if not is_atomic:
            raise ActionError(f"'render' applies to atomic tools only; {tool} is not one")
        mod = L.atomic_tools()[tool]
        wrong = [t for t in a["types"] if t.split()[1] != mod]
        if wrong:
            raise ActionError(f"{tool} is a {mod} tool: it is never shown on {wrong}")
        err = validate_render_source(a["code"])
        if err:
            raise ActionError(err)
        d = lib / RENDER_DIR
        d.mkdir(parents=True, exist_ok=True)
        code_text = a["code"] if a["code"].endswith("\n") else a["code"] + "\n"
        new_types = set(a["types"])                         # per type: the tool's earlier entries keep the types this render does not name; the new code is one more entry (<tool>__<k>)
        for jf in sorted(d.glob("*.json")):
            meta = L.read_json(jf, {}) or {}
            if meta.get("tool") != tool:
                continue
            keep = [t for t in meta.get("types") or [] if TR.task_key(t) not in new_types]
            if keep:
                L.write_json(jf, {"tool": tool, "types": keep})
            else:
                jf.unlink()
                jf.with_suffix(".py").unlink(missing_ok=True)
        name = tool if not (d / f"{tool}.json").exists() else next(f"{tool}__{k}" for k in range(1, 1000) if not (d / f"{tool}__{k}.json").exists())
        (d / f"{name}.py").write_text(code_text, encoding="utf-8")
        L.write_json(d / f"{name}.json", {"tool": tool, "types": a["types"]})
    elif kind == "delete":
        L.write_json(lib / REMOVED_FILE, {"removed": sorted(gone | {tool})})        # every deletion is recorded: the name never comes back
        if is_gen:
            shutil.rmtree(gens[tool].dir, ignore_errors=True)
    return a


def tool_record(q: Any, tool: str, lib: Any, cache: Any = None) -> Dict[str, Any]:
    """what ``tool`` returned for question ``q`` and how this library writes it for the policy.
    -> {"record": the raw cache record (json copy; None when the image has none), "rendered": the observation text the policy would read (None when the tool is not
    shown to it on this question), "shown": bool, "render_override": bool}.  ``q``: a normalized question, or the qid of a question registered with tools.runtime."""
    from cotap.env.agent_env import AgentEnv

    if isinstance(q, str):
        r = TR._rec(q)
        q = {**{k: r.get(k) for k in TR._KEEP}, "prompt": ""}
    env = AgentEnv(str(lib), cache=cache if cache is not None else TR._cache())
    env.reset(q)
    rec = ((env.entry or {}).get("tools") or {}).get(tool)
    shown = tool in env.atomic_tools
    return {"record": json.loads(json.dumps(rec, default=str)) if isinstance(rec, dict) else None,
            "rendered": env._atomic(tool)[0] if shown else None, "shown": shown, "render_override": tool in env.render_over}


# --------------------------------------------------------------------------- versions
@dataclass
class Candidate:
    version: Path                              # the new version directory (a copy of base + the action)
    base: Path
    action: Dict[str, Any]                     # canonical, a generate has its name
    error: str = ""                            # non-empty: the action could not be applied (version is then None-like: removed)
    notes: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.error


def new_version_from(store: L.LibraryStore, base: Any) -> Path:
    """the next free version number, a copy of ``base`` (any version directory)."""
    with _VERSION_LOCK:
        store.versions.mkdir(parents=True, exist_ok=True)
        nums = [int(p.name[1:]) for p in store.versions.iterdir() if re.fullmatch(r"v\d{4}", p.name)]
        dst = store.versions / f"v{(max(nums) + 1) if nums else 0:04d}"
        tmp = store.versions / f".{dst.name}.tmp"
        L.copy_lib(base, tmp)
        os.replace(tmp, dst)
    return dst


def build_candidate(store: L.LibraryStore, base: Any, action: Mapping[str, Any]) -> Candidate:
    """a candidate library version = ``base`` + ONE action.  On an action that cannot be applied the new directory is removed and ``Candidate.error`` says why.
    The candidate is not linked (the gate decides; ``adopt`` / ``store.set_candidate`` do)."""
    base = Path(base)
    dst = new_version_from(store, base)
    try:
        a = apply_action(dst, action)
        L.write_json(dst / LAST_FILE, {"parent": base.name, "action": {k: v for k, v in a.items() if k != "code"}, "code_sha": hashlib.sha256(a["code"].encode()).hexdigest() if a.get("code") else None})
        L.refresh_meta(dst, dst.name, parent=base.name)
    except Exception as e:      # noqa: BLE001  (an action that fails is rejected with its reason; it never stops the step)
        shutil.rmtree(dst, ignore_errors=True)
        try:
            a = normalize_action(action, base)
        except ActionError:
            a = dict(action)
        return Candidate(dst, base, a, error=str(e) if isinstance(e, ActionError) else f"{type(e).__name__}: {str(e)[:300]}")
    return Candidate(dst, base, a)


def adopt(store: L.LibraryStore, version: Any) -> None:
    """the version becomes ``current`` (effective for the rollouts that start after the switch); the candidate link follows."""
    store.set_current(Path(version))
    store.reset_candidate()
