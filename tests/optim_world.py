"""A synthetic world for the optimizer tests: trajectory files, rows, step logs and an evidence map written under a temporary directory in the layout of a run.

The records have the fields of the training trajectories that the ledger reads (qid, family, modality, question, options, gt, gt_text, strict_exact, strict_letters, pred_text_strict,
tools_shown, turns, n_turns, global_steps, training).  The data are random but seeded; they contain what the text formats must survive: all-right / all-wrong / mixed questions, ties between
answer groups of the same size, repeated and skipped calls, invalid names, free text, long question and option texts, multi-select answers, "n/a" in tool outputs, a generated tool from step 2 on.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List


TOOLS = {"CFP": ["cfp_dr_421_assessment", "cfp_pdr_cascade", "cfp_od_detection", "cfp_retsam_segmentation", "cfp_efiqa", "cfp_clip_ensemble", "cfp_flair", "cfp_openvocab_zeroshot",
                 "cfp_glaucoma", "cfp_glaucoma_workup"],
         "OCT": ["oct_fmue_16class", "oct_fluid_segmentation", "oct_layer_segmentation", "oct_quality"],
         "UWF": ["uwf_multi_disease", "uwf_disease_7class", "uwf_vessel_segmentation"]}
TYPES = [("T1", "CFP"), ("T3", "CFP"), ("T4", "CFP"), ("T7", "CFP"), ("T2", "OCT"), ("T5", "OCT"), ("T1", "UWF"), ("T4", "UWF")]
OPTS = {"T1": ["Yes", "No"], "T2": ["Vitreomacular Interface Disease", "Diabetic macular edema", "Age-related macular degeneration", "Retinal vein occlusion"],
        "T3": ["No abnormality", "Tessellation", "Diabetic retinopathy", "Media haze or cataract", "Optic disc cupping"],
        "T4": ["Moderate nonproliferative diabetic retinopathy", "Proliferative diabetic retinopathy", "No any DR", "Mild nonproliferative diabetic retinopathy", "Severe nonproliferative diabetic retinopathy"],
        "T5": ["No AMD", "Early AMD", "Intermediate AMD", "Late AMD"], "T7": ["Yes", "No"]}
GEN = "gen_T4_CFP_s1"


def tools_for(mod: str, step: int, fam: str) -> List[str]:
    t = list(TOOLS[mod])
    if step >= 2 and mod == "CFP" and fam == "T4":
        t.append(GEN)
    return t


def make_record(rng: random.Random, step: int, qi: int, qid: str, fam: str, mod: str, n_right: int, j: int) -> Dict[str, Any]:
    opts = OPTS[fam]
    gt = [0] if fam != "T3" else [0, 2]
    right = j < n_right
    letters = "ABCDE"
    if right:
        chosen = list(gt)
    else:
        pool = [k for k in range(len(opts)) if k not in gt] or [1]
        grp = (j - n_right) % 3                       # three wrong groups -> ties between groups of the same size
        chosen = [pool[grp % len(pool)]] if grp < 2 else []
    tools = tools_for(mod, step, fam)
    k = rng.randint(0, min(len(tools), 6))
    called = [rng.choice(tools) for _ in range(k)]
    if j % 5 == 4 and called:
        called.append(called[0])                       # a repeated call
    turns: List[Dict[str, Any]] = []
    tn = 1
    for t in called:
        txt = f"{t} says value {rng.random():.2f}" + (" n/a" if rng.random() < 0.15 else "") + (" error: x" if rng.random() < 0.05 else "")
        turns.append({"turn": tn, "kind": rng.choice(["atomic", "atomic", "skill"]), "name": t, "arguments": "{}" if rng.random() < 0.7 else '{"x": 1}', "observation": txt,
                      "assistant_text": "" if rng.random() < 0.6 else "Let me check.<tool_call>{}</tool_call> then think"})
        tn += 1
        if rng.random() < 0.1:
            turns.append({"turn": tn, "kind": "skipped", "name": rng.choice(tools), "arguments": "{}", "observation": "", "assistant_text": ""})
            tn += 1
        if rng.random() < 0.05:
            turns.append({"turn": tn, "kind": "invalid", "name": "cfp_made_up_tool", "arguments": "{}", "observation": "unknown tool", "assistant_text": ""})
            tn += 1
    if rng.random() < 0.2:
        turns.append({"turn": tn, "kind": "text_answer", "name": "", "arguments": None, "observation": "", "assistant_text": "I think so."})
    else:
        turns.append({"turn": tn, "kind": "finalize", "name": "finalize", "arguments": json.dumps({"answer": [letters[c] for c in chosen]}), "observation": "", "assistant_text": "Final." if rng.random() < 0.3 else ""})
    return {"qid": qid, "family": fam, "modality": mod, "question": f"Question {qi} of type {fam} {mod}: what can be said about this image given everything that is visible in it?",
            "options": list(opts), "gt": [letters[c] for c in gt], "gt_text": [opts[c] for c in gt] if len(gt) > 1 else opts[gt[0]], "strict_exact": right,
            "strict_letters": [letters[c] for c in chosen], "pred_text_strict": [opts[c] for c in chosen], "tools_shown": tools + ["finalize", "guideline_lookup"], "turns": turns,
            "n_turns": len(turns) + (1 if j % 3 == 0 else 0), "global_steps": step, "training": True}


def make_world(root: Path, steps: int = 4, seed: int = 7, batch: int = 48) -> Dict[str, Any]:
    """writes the layout under ``root`` and returns {"root", "run", "qids": {step: [...]}, "rows": [...], "records": {step: [...]}, "logs": {step: {...}}, "evidence"}"""
    rng = random.Random(seed)
    root = Path(root)
    run = root / "run"
    (run / "train" / "trajectories").mkdir(parents=True)
    (run / "coevolution").mkdir(parents=True)
    all_qids: List[str] = []
    records: Dict[int, List[Dict[str, Any]]] = {}
    for s in range(1, steps + 1):
        recs = []
        for i in range(batch):
            fam, mod = TYPES[(i * 5 + s) % len(TYPES)]
            qid = f"E_{fam}_{s:02d}{i:03d}"
            all_qids.append(qid)
            n_right = [8, 0, 8, 3, 5, 2, 6, 1][(i + s) % 8]
            recs += [make_record(rng, s, i + 1, qid, fam, mod, n_right, j) for j in range(8)]
        records[s] = recs
    files = [open(run / "train" / "trajectories" / f"traj_{n}.jsonl", "w") for n in (11, 12, 13)]
    for s in range(1, steps + 1):
        for k, r in enumerate(records[s]):
            files[(k // 8 + s) % 3].write(json.dumps(r) + "\n")
    for f in files:
        f.close()
    (run / "train" / "rows.jsonl").write_text("".join(json.dumps({"qid": q}) + "\n" for q in all_qids))
    evidence = []
    for recs in records.values():
        for r in recs[::8]:
            for t in r["tools_shown"][:4]:
                if t in ("finalize", "guideline_lookup"):
                    continue
                evidence.append({"qid": r["qid"], "tool": t, "output": f"stored output of {t}\nline two"})
    (root / "evidence.jsonl").write_text("".join(json.dumps(d) + "\n" for d in evidence))
    logs: Dict[int, Dict[str, Any]] = {}
    for s in range(1, 13):
        lg: Dict[str, Any] = {"step": s, "library_before": "v0000" if s < 3 else "v0001", "gate": {"candidates": 0, "outcomes": []}}
        if s <= steps:
            lg["gate"]["outcomes"] = [
                {"id": f"s{s}_a0", "adopted": s % 2 == 0, "target": "T4 CFP", "reason": "target T4 CFP net +2.5" if s % 2 == 0 else "target T4 CFP net -1.25 < +2", "per_type": {"T4 CFP": {"changed": 50, "mean_old": 0.485, "mean_new": 0.5, "net": 2.5 if s % 2 == 0 else -1.25}},
                 "diff": {"generated_added": [GEN] if s == 1 else [], "generated_changed": [], "generated_removed": [], "descriptions_changed": ["cfp_pdr_cascade"] if s == 2 else [], "scope_changed": {"cfp_flair": ["T7 CFP"]} if s == 3 else {},
                          "render_changed": [["cfp_efiqa", "T1 CFP"]] if s == 4 else [], "deleted_added": []}}]
        logs[s] = lg
        (run / "coevolution" / f"step_{s:04d}.json").write_text(json.dumps(lg))
    return {"root": root, "run": run, "qids": {s: all_qids[(s - 1) * batch: s * batch] for s in range(1, steps + 1)}, "rows": all_qids, "records": records, "logs": logs,
            "evidence": root / "evidence.jsonl", "batch": batch, "steps": steps}
