#!/usr/bin/env bash
# Build the question set, the gate set and the evidence map from the pool.
#
#   COTAP_DATA=<data root> [PY=python] [EXTRA=<extra gate rows .parquet>] [EXTRA_INFO=<a.json,b.json>] bash scripts/build_data.sh
#
# Inputs (under $COTAP_DATA)
#   datasets/pool/pool.parquet            the image pool: one row per image with its labels, split (E / S / V), split_group, patient_id, sha256, pHash
#   datasets/pool/dev_questions.jsonl     the development questions; their images and their patient / split-group siblings never enter any set built here
#   datasets/pool/{S,V}_questions.jsonl   the internal-test questions of the held-out pool splits
#   datasets/questions/                      the question-set directory; it must already hold the external test files (test_external_funbench.jsonl, test_external_omni.jsonl) and
#                                         val_ood.jsonl, which the gate set has to keep its images away from; train.jsonl, val.jsonl and internal_test.jsonl are written here
#   cache/tool_outputs/                    the precomputed tool outputs (format below); needed by the gate set (every gate question needs a complete entry) and the evidence map
#   EXTRA (optional)                      extra gate images as pool-format rows (parquet; images of the raw datasets that the pool never took, with built cache entries and a passed
#                                         near-duplicate audit); EXTRA_INFO: json reports of how they were built, copied into gate_splits.json
# Outputs
#   datasets/questions/{train,val,internal_test}.jsonl, splits.json     2400 training, 600 validation questions (240 training and 60 validation questions per question type, seed 1) and the internal test
#   datasets/questions/gate.jsonl, gate_splits.json                     the gate set (up to 150 questions per type) and the counts and checks of its construction
#   evidence/train_evidence.jsonl                                    what every atomic tool prints on every training question (evidence map of the shared ledger)
#
# Precomputed atomic tool-output cache (cache/tool_outputs).  The expert models are run once, offline, on every image of the pool and the benchmarks; they are never run in training
# or evaluation.  An image is addressed by the sha256 of its file:
#   _index/work.jsonl            one json line per distinct image file: {"sha256", "path", "modality", "image_ids": [pool / benchmark image ids that point to it], "sets": [...]}
#   <sha256[:2]>/<sha256>.json   {"image_sha256", "modality", "cache_version", "image_ids", "sets", "path",
#                                 "tools": {<tool>: {"status": "ok" | other, "predictions": {...}, "confidence": float | null, "undetermined": bool, "summary": str,
#                                                    "error": str | null, "elapsed_s": float, "adapter_version": str}}}
#                                one record per atomic tool of the image's modality; "predictions" is the tool's own output (the keys each renderer reads are in
#                                cotap/env/renderers.py); only records with status "ok" are rendered as results, the others as "no result" lines
#   _retsam/.../shard_*          segmentation masks of the RetSAM tool (read by the generated-tool runtime, cotap/tools/runtime.py)
# The renderers (cotap/env/renderers.py) turn one record into the text the policy sees; the FLAIR CLIP is the only model that runs live, on CPU, inside generated tools.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${COTAP_DATA:?COTAP_DATA=<data root>}"
export COTAP_DATA=$(realpath "$COTAP_DATA")
PY=${PY:-python}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
SET=$COTAP_DATA/datasets/questions
for f in datasets/pool/pool.parquet datasets/pool/dev_questions.jsonl datasets/pool/S_questions.jsonl datasets/pool/V_questions.jsonl; do
  [ -e "$COTAP_DATA/$f" ] || { echo "missing input $COTAP_DATA/$f" >&2; exit 2; }
done
mkdir -p "$SET" "$COTAP_DATA/evidence"

echo "== question set" >&2
$PY -m cotap.data.build_questions "$SET"

echo "== gate set" >&2
for f in test_external_funbench.jsonl test_external_omni.jsonl val_ood.jsonl; do
  [ -e "$SET/$f" ] || { echo "missing $SET/$f (the gate set keeps its images away from the files of the question set)" >&2; exit 2; }
done
GATE_ARGS=()
[ -z "${EXTRA:-}" ] || GATE_ARGS+=(--extra "$EXTRA")
[ -z "${EXTRA_INFO:-}" ] || GATE_ARGS+=(--extra-info "$EXTRA_INFO")
$PY -m cotap.data.build_gate_set "$SET" --question-set "$SET" "${GATE_ARGS[@]+"${GATE_ARGS[@]}"}"

echo "== evidence map" >&2
$PY -m cotap.data.build_evidence "$SET" "$REPO/library/H0" "$COTAP_DATA/evidence/train_evidence.jsonl"
