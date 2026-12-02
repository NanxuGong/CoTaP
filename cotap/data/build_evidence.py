"""Evidence map of the training questions: what every atomic tool prints on every training question.

One JSON line per (question, tool): ``qid``, ``tool``, ``gold`` (the correct option letters), ``family``, ``modality``, ``output`` (the text the tool's record is rendered to for
the policy, ``renderers.render_atomic``) and ``source``.  The questions are rendered with the initial tool library in a ``free`` episode, so exactly the atomic tools shown for the question's modality appear, in their order.

    python -m cotap.data.build_evidence <question set dir> <library dir> <out.jsonl> [--cache-roots a,b]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from cotap.env import renderers as RV
from cotap.env.agent_env import AgentEnv, ToolCache, normalize_question


def build(question_set: str, library: str, out: str, cache_roots: Optional[Sequence[str]] = None) -> dict:
    cache = ToolCache(list(cache_roots) if cache_roots else None)
    n_items = n_questions = 0
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for line in open(Path(question_set) / "train.jsonl", encoding="utf-8"):
            q = normalize_question(json.loads(line), cache)
            n_questions += 1
            env = AgentEnv(library, max_turns=6, cache=cache)
            env.reset(q, episode_id="evidence")
            tools = (env.entry or {}).get("tools") or {}
            for tool in env.atomic_tools:
                if isinstance(tools.get(tool), dict):
                    fh.write(json.dumps({"qid": q["qid"], "tool": tool, "gold": q["gt_letters"], "family": q["family"], "modality": q["modality"],
                                         "output": RV.render_atomic(tool, tools[tool]), "source": "cache_only"}, ensure_ascii=False) + "\n")
                    n_items += 1
    return {"items": n_items, "questions": n_questions}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question_set")
    ap.add_argument("library")
    ap.add_argument("out")
    ap.add_argument("--cache-roots", default="", help="comma-separated tool-cache roots (default: the data root's cache)")
    a = ap.parse_args(argv)
    print(json.dumps(build(a.question_set, a.library, a.out, [r for r in a.cache_roots.split(",") if r] or None)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
