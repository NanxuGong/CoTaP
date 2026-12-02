#!/usr/bin/env bash
# Evaluate a trained policy with a tool library on the two external benchmarks (sampled decoding, as in the paper).
#
#   COTAP_DATA=<data root> COTAP_MODELS=<model root> MODEL=<hf model dir> LIB=<library dir> [SEEDS="3 4 9"] [GPUS=0] [OUT=<dir>] bash scripts/evaluate.sh
#
# MODEL: the final model of a run, <run>/train/ckpt/global_step_<last>/actor/huggingface; LIB: the final library, <run>/lib/versions/<last>.
# Optional: PY (python of the training environment), ENV_SH (sourced first), TEMP / TOP_P (defaults 0.7 / 0.95), MAX_NUM_SEQS (vLLM max_num_seqs, default 512; the hybrid
# attention cache of Qwen3.5 limits it on smaller GPUs: 128 with about 24 to 38 GB available to vLLM, 64 below).
# Afterwards `python -m cotap.eval.score $OUT/seed*/out.episodes.jsonl` prints accuracy and macro-F1 per benchmark and their mean over the seeds.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -z "${ENV_SH:-}" ] || source "$ENV_SH"
: "${COTAP_DATA:?COTAP_DATA=<data root>}" "${COTAP_MODELS:?COTAP_MODELS=<model root>}" "${MODEL:?MODEL=<hf model dir>}" "${LIB:?LIB=<library dir>}"
export COTAP_DATA=$(realpath "$COTAP_DATA") COTAP_MODELS=$(realpath "$COTAP_MODELS")
GPUS=${GPUS:-0}; SEEDS=${SEEDS:-"3 4 9"}; TEMP=${TEMP:-0.7}; TOP_P=${TOP_P:-0.95}; MAX_NUM_SEQS=${MAX_NUM_SEQS:-512}
OUT=${OUT:-$REPO/eval_out}
PY=${PY:-python}
export PATH=$(dirname "$(command -v "$PY")"):$PATH
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
QS=(--questions "$COTAP_DATA/datasets/questions/test_external_funbench.jsonl" --questions "$COTAP_DATA/datasets/questions/test_external_omni.jsonl")
for p in "$MODEL/config.json" "$LIB" "${QS[1]}" "${QS[3]}"; do [ -e "$p" ] || { echo "missing $p" >&2; exit 2; }; done
for SEED in $SEEDS; do
  D=$OUT/seed$SEED; mkdir -p "$D"
  $PY -m cotap.eval.evaluate --seed "$SEED" --require-cache --temperature "$TEMP" --top-p "$TOP_P" \
    --model "$MODEL" "${QS[@]}" --lib "$LIB" --n 1 --gpus "$GPUS" \
    --out "$D/out.md" --tag "seed$SEED" --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens 16384 > "$D/eval.log" 2>&1
done
