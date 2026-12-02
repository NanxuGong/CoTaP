"""Guideline entries of a tool library and the ``guideline_lookup`` tool that serves them.

A library holds one entry of the guideline book per finding and modality, as a package ``<library>/rule_<finding>_<modality>/rule.json``::

    {"name": "rule_glaucoma_cfp", "modalities": ["CFP"], "findings": ["glaucoma"],
     "text": "sections Definition / Thresholds / Differentials / Cannot measure", "sources": [{"id": ..., "citation": ...}, ...]}

Nothing runs: the policy reads the text of an entry through the single tool ``guideline_lookup(name)``, whose enum lists the entries of the image's modality.  ``sources`` is the
bibliography of the ids cited in the text (documentation only; it is not read).  ``rule_sha256`` hashes ``rule.json``; the hashes are recorded in ``library_meta.json`` and
verified when a library is loaded.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping

GUIDELINE_LOOKUP = "guideline_lookup"
RULE_FILE = "rule.json"


class GuidelineEntry:
    """One guideline entry."""

    def __init__(self, pkg_dir: Any):
        self.dir = Path(pkg_dir)
        d = json.loads((self.dir / RULE_FILE).read_text(encoding="utf-8"))
        self.name = str(d["name"])
        self.text = str(d["text"])
        self.modalities = [str(m).upper() for m in d.get("modalities") or []]
        self.findings = [str(f) for f in d.get("findings") or []]

    def applies(self, modality: str) -> bool:
        return str(modality).upper() in self.modalities

    def sha256(self) -> str:
        return rule_sha256(self.dir)

    def lookup_output(self) -> str:
        """What the policy reads when it calls guideline_lookup(name)."""
        return f"Guideline entry {self.name} ({'/'.join(self.findings)}, {'/'.join(self.modalities)}):\n{self.text}"


def rule_dirs(lib: Any):
    """The guideline-entry packages of a library: directories with a rule.json."""
    lib = Path(str(lib))
    if not lib.is_dir():
        return []
    return sorted(d for d in lib.iterdir() if d.is_dir() and not d.name.startswith(("_", ".")) and (d / RULE_FILE).is_file())


def rule_sha256(pkg: Any) -> str:
    return hashlib.sha256((Path(pkg) / RULE_FILE).read_bytes()).hexdigest()


def load_rules(lib: Any, *, verify: bool = False) -> Dict[str, GuidelineEntry]:
    """``{name: GuidelineEntry}`` of a library (empty for a library without entries).  With ``verify`` and a library_meta that lists the hashes, they must match."""
    out: Dict[str, GuidelineEntry] = {}
    lib = Path(str(lib))
    meta: Dict[str, Any] = {}
    mp = lib / "library_meta.json"
    if verify and mp.is_file():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    for d in rule_dirs(lib):
        r = GuidelineEntry(d)
        want = (meta.get("rule_sha256") or {}).get(r.name)
        if verify and meta and (want is None and "rule_sha256" in meta or (want is not None and want != r.sha256())):
            raise ValueError(f"{lib}/{d.name}: guideline entry sha256 differs from library_meta.json (re-run write_library_meta after editing a package)")
        out[r.name] = r
    return out


def rules_for(rules: Mapping[str, GuidelineEntry], modality: str) -> Dict[str, GuidelineEntry]:
    return {n: r for n, r in sorted(rules.items()) if r.applies(modality)}


def lookup_schema(rules: Mapping[str, GuidelineEntry]) -> Dict[str, Any]:
    """The OpenAI function schema of guideline_lookup for the entries shown (an enum of names; sorted)."""
    names = sorted(rules)
    return {"type": "function",
            "function": {"name": GUIDELINE_LOOKUP,
                         "description": "Look up the guideline entry for one finding (definition, key thresholds with their sources, differentials and mimics, what one image cannot measure). "
                                        "It is reference text, not an answer for this image. Available: " + ", ".join(names) + ".",
                         "parameters": {"type": "object", "properties": {"name": {"type": "string", "enum": names, "description": "the guideline entry to read"}}, "required": ["name"]}}}


__all__ = ["GuidelineEntry", "load_rules", "rules_for", "lookup_schema", "rule_sha256", "rule_dirs", "GUIDELINE_LOOKUP", "RULE_FILE"]
