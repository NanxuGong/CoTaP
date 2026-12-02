"""Parser of the tool calls in one policy turn: the Qwen XML format ``<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>``, hermes-style JSON accepted."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_TC_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_FN_RE = re.compile(r"<function=([^>\n]*)>(.*?)(?:</function>|\Z)", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\n]*)>(.*?)(?:</parameter>|(?=<parameter=)|\Z)", re.S)


def _convert(value: str, ptype: Optional[str]) -> Any:
    """Parameter text -> python value by schema type (mirrors verl's Qwen3XMLToolParser.convert_param_value)."""
    v = value
    if v.lower() == "null":
        return None
    t = (ptype or "string").lower()
    try:
        if t.startswith("int"):
            f = float(v)
            return int(f) if f.is_integer() else v
        if t.startswith("num") or t.startswith("float"):
            f = float(v)
            return int(f) if f.is_integer() else f
        if t in ("boolean", "bool"):
            return v.strip().lower() == "true" if v.strip().lower() in ("true", "false") else v
        if t in ("object", "array") or t.startswith("dict") or t.startswith("list"):
            return json.loads(v)
    except (ValueError, TypeError):
        return v
    return v


def _param_types(schemas: Optional[Sequence[Mapping[str, Any]]]) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for s in schemas or ():
        fn = s.get("function", s) if isinstance(s, Mapping) else {}
        props = ((fn.get("parameters") or {}).get("properties") or {}) if isinstance(fn, Mapping) else {}
        out[str(fn.get("name"))] = {k: str((p or {}).get("type", "string")) for k, p in props.items()}
    return out


def parse_tool_calls(text: str, schemas: Optional[Sequence[Mapping[str, Any]]] = None
                     ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Parse the tool calls of ONE assistant turn.

    Returns ``(calls, error)``; each call is ``{"name", "arguments": dict, "syntax": "xml"|"json"}``.
    ``error`` is set when the text has no complete ``<tool_call>...</tool_call>`` block, an unterminated one, or a
    block that is neither the XML nor the JSON form.  Several blocks are all returned (the env rejects >1).
    """
    text = text or ""
    blocks = _TC_RE.findall(text)
    tail = _TC_RE.sub("", text)
    if "<tool_call>" in tail:
        return [], "unterminated <tool_call>"
    if not blocks:
        return [], "no <tool_call> block"
    types = _param_types(schemas)
    calls: List[Dict[str, Any]] = []
    for blk in blocks:
        fm = _FN_RE.search(blk)
        if fm:
            name = fm.group(1).strip()
            ptypes = types.get(name, {})
            args: Dict[str, Any] = {}
            for pm in _PARAM_RE.finditer(fm.group(2)):
                pname, pval = pm.group(1).strip(), pm.group(2)
                if pval.startswith("\n"):
                    pval = pval[1:]
                if pval.endswith("\n"):
                    pval = pval[:-1]
                args[pname] = _convert(pval, ptypes.get(pname))
            calls.append({"name": name, "arguments": args, "syntax": "xml"})
            continue
        try:
            obj = json.loads(blk.strip())
        except (ValueError, TypeError):
            return [], "tool_call block is neither <function=...> XML nor JSON"
        if not isinstance(obj, Mapping) or not isinstance(obj.get("name"), str):
            return [], "JSON tool_call without a name"
        args = obj.get("arguments", obj.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return [], "JSON tool_call arguments are not an object"
        if not isinstance(args, Mapping):
            return [], "JSON tool_call arguments are not an object"
        calls.append({"name": obj["name"].strip(), "arguments": dict(args), "syntax": "json"})
    return calls, None
