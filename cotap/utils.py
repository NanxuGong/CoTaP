"""Data and model roots (from the environment) and small json / jsonl / hashing helpers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List

# COTAP_DATA: data root (datasets, tool cache, evidence, runtime); COTAP_MODELS: model root; REPO_ROOT: the repository
DATA_ROOT = os.path.abspath(os.environ.get("COTAP_DATA", "data"))
MODELS_ROOT = os.path.abspath(os.environ.get("COTAP_MODELS", "models"))
REPO_ROOT = str(Path(__file__).resolve().parents[1])
POOL = f"{DATA_ROOT}/datasets/pool/pool.parquet"
DEV_QUESTIONS = f"{DATA_ROOT}/datasets/pool/dev_questions.jsonl"
TOOL_CACHE = f"{DATA_ROOT}/cache/tool_outputs"


def read_json(p) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write_json(p, obj) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def read_jsonl(p) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def write_jsonl(p, rows: Iterable[Dict[str, Any]]) -> None:
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
