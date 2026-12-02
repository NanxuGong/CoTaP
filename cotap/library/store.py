"""Tool-library versions of a run and the file operations on a library directory.

Layout under ``<run>/lib``::

    versions/v0000/      a copy of the initial library (never modified afterwards)
    versions/v0001/ ...  one directory per candidate library (a copy of its base version + one action; see cotap/library/versions.py)
    current   -> versions/vXXXX     the library the policy trains with   (agent-loop label H_t)
    candidate -> versions/vYYYY     the library being validated          (agent-loop label H_cand)

``current`` and ``candidate`` are fixed paths re-pointed atomically (symlink + os.replace); the environment reads the library again for every episode and keys its caches by the
resolved path, so a switch takes effect at the next episode.  Old versions are kept.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Set

CURRENT_LABEL = "H_t"
REMOVED_FILE = "removed.json"                 # read by the environment (agent_env.load_removed)
MAX_DESCRIPTION = 600
ATOMIC_DESC_FILE = "atomic_descriptions.json"
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")


def atomic_tools() -> Dict[str, str]:
    """{atomic tool: modality} of the environment's model-backed tools."""
    from cotap.env import renderers as RV

    return {t: m for m, ts in RV.TOOLS_BY_MODALITY.items() for t in ts}


# --------------------------------------------------------------------------- file operations
def copy_lib(src, dst) -> Path:
    dst = Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=IGNORE, symlinks=True)
    return dst


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(p, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def refresh_meta(lib, version: str, parent: Optional[str] = None) -> None:
    """write ``library_meta.json`` again (the rule-package hashes follow the edits); keeps the 'library' name of an existing meta."""
    from cotap.env.library_loader import write_library_meta

    mp = Path(lib) / "library_meta.json"
    m0 = read_json(mp, {}) or {}
    write_library_meta(str(lib), version=version, parent=parent if parent is not None else m0.get("parent"))
    if m0.get("library"):
        m1 = read_json(mp, {})
        m1["library"] = m0["library"]
        write_json(mp, m1)


def set_description(lib, tool: str, text: str) -> None:
    """the text the policy reads for an atomic tool instead of its own (``atomic_descriptions.json``, flat or under ``descriptions``)."""
    f = Path(lib) / ATOMIC_DESC_FILE
    d = read_json(f, {}) or {}
    box = d["descriptions"] if isinstance(d.get("descriptions"), dict) else d
    box[tool] = text
    write_json(f, d)


def removed(lib: Path) -> Set[str]:
    """the tools deleted from a library version (``removed.json``)."""
    d = read_json(Path(lib) / REMOVED_FILE, {}) or {}
    return {str(x) for x in d.get("removed") or []}


# --------------------------------------------------------------------------- versions
class LibraryStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.versions = self.root / "versions"

    @classmethod
    def create(cls, root: Path, h0: Path) -> "LibraryStore":
        """v0000 = a copy of the initial library; current and candidate point at it.  Idempotent."""
        st = cls(root)
        v0 = st.versions / "v0000"
        if not v0.is_dir():
            tmp = st.versions / ".v0000.tmp"
            copy_lib(h0, tmp)
            os.replace(tmp, v0)
        for link in (st.current_link, st.candidate_link):
            if not link.is_symlink():
                st._point(link, v0)
        return st

    @property
    def current_link(self) -> Path:
        return self.root / "current"

    @property
    def candidate_link(self) -> Path:
        return self.root / "candidate"

    def current(self) -> Path:
        return self.current_link.resolve()

    def set_current(self, version: Path) -> None:
        self._point(self.current_link, version)

    def reset_candidate(self) -> None:
        self._point(self.candidate_link, self.current())

    @staticmethod
    def _point(link: Path, target: Path) -> None:
        tmp = link.with_name(link.name + ".tmp")
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink()
        os.symlink(os.path.relpath(target, link.parent), tmp)
        os.replace(tmp, link)
