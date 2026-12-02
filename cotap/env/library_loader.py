"""Library metadata: the ``library_meta.json`` that every library version carries."""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Dict, Optional

from cotap.env.guideline import rule_dirs, rule_sha256

LIBRARY_META = "library_meta.json"


def write_library_meta(lib_dir: Any, *, version: str, notes: str = "", parent: Optional[str] = None) -> Dict[str, Any]:
    """Write ``<lib>/library_meta.json`` (with the sha256 of every guideline entry) and return it."""
    lib = Path(lib_dir)
    meta = {
        "library": lib.name, "version": version, "parent": parent,
        "created_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "notes": notes,
    }
    rules = [d.name for d in rule_dirs(lib)]
    if rules:
        meta["rules"] = rules
        meta["rule_sha256"] = {n: rule_sha256(lib / n) for n in rules}
    (lib / LIBRARY_META).write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta
