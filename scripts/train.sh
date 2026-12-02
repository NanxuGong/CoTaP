#!/usr/bin/env bash
# CoTaP training launcher.  Stages the questions, the gate set and the initial tool library (cotap.prepare), builds the verl parquet files and runs one verl GRPO job
# whose trainer hooks drive the co-evolution loop (cotap/train/trainer_hooks.py).
#
#   COTAP_DATA=<data root> COTAP_MODELS=<model root> [CONFIG=configs/cotap_qwen35_4b.yaml] [GPUS=0,1,2,3] bash scripts/train.sh [extra verl overrides]
#
# Environment variables
#   COTAP_DATA     required. Data root: datasets/{questions,pool}, cache/tool_outputs (tool cache), benchmarks, evidence, runtime.
#   COTAP_MODELS   required. Model root: the policy is $COTAP_MODELS/Qwen3.5-4B.
#   CONFIG         run config, default configs/cotap_qwen35_4b.yaml (run directory, schedule, optimizer LLM, pilot settings).
#   GPUS           comma-separated GPU ids, default 0,1,2,3 (one FSDP worker and one vLLM replica per GPU).
#   PY             python of the training environment (verl, vLLM), default python.
#   ENV_SH         optional file sourced first (cache directories, CUDA_HOME for JIT kernels).
#   MODEL          policy checkpoint directory, default $COTAP_MODELS/Qwen3.5-4B.
#   ATTN           attention implementation, default kernels-community/flash-attn2@v1 (resolved from the Hugging Face hub; weights stay local).
#   RESUME         auto (default: continue after the latest complete checkpoint, a fresh run directory starts at step 1) | disable (archive earlier output and start over).
#   SAVE_CONTENTS  checkpoint contents, default [model,optimizer,extra,hf_model] (hf_model is what scripts/evaluate.sh loads).
#   MAX_CKPT_KEEP  checkpoints kept by verl, default 1.
#   ANTHROPIC_API_KEY   required for training: the Anthropic API key the two optimizers' Claude calls use (model, effort and max tokens: llm_* keys of the config).
#   PYTHONPATH     the repository root is prepended.
# Set by this script for the trainer and the workers (do not set them yourself):
#   COTAP_CONFIG          the run config, read by cotap/train/trainer_hooks.py in the trainer process.
#   PILOT_SHAPING_GAMMA   gamma of the pilot loss, from the config (cotap/train/loss.py, read in the verl workers).
#   CUDA_VISIBLE_DEVICES, NCCL_P2P_DISABLE, NCCL_IB_DISABLE, VLLM_DISABLE_CUSTOM_ALL_REDUCE, TOKENIZERS_PARALLELISM, HF_HUB_OFFLINE   verl / vLLM settings.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[ -z "${ENV_SH:-}" ] || source "$ENV_SH"
: "${COTAP_DATA:?COTAP_DATA=<data root>}" "${COTAP_MODELS:?COTAP_MODELS=<model root>}"
export COTAP_DATA=$(realpath "$COTAP_DATA") COTAP_MODELS=$(realpath "$COTAP_MODELS")
CONFIG=$(realpath "${CONFIG:-$REPO/configs/cotap_qwen35_4b.yaml}")      # the trainer changes directory before it loads the config
GPUS=${GPUS:-0,1,2,3}
PY=${PY:-python}
export PATH=$(dirname "$(command -v "$PY")"):$PATH                       # vllm and ninja (JIT kernels) of the same environment
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}

# --- stage the run: question files, gate set, library store (lib/versions/v0000 = library/H0); prints RUN_DIR OUT LIBRARY QUESTIONS ROWS VAL_ROWS STEPS BATCH N SEED ...
eval "$($PY -m cotap.prepare --config "$CONFIG")"
mkdir -p "$RUN_DIR" "$OUT"

# --- settings of the paper run
MODEL=${MODEL:-$COTAP_MODELS/Qwen3.5-4B}
KL=0.01; PROMPT_LEN=6144; RESP_LEN=6144
MAX_TURNS=6; TOK_TURN=2048; MAX_SIDE=1024
LR=1e-6; MINI=$BATCH
ROLLOUT_MEM=0.45
ATTN=${ATTN:-kernels-community/flash-attn2@v1}
NGPUS=$(echo $GPUS | tr ',' '\n' | grep -c .)
SAVE_CONTENTS=${SAVE_CONTENTS:-'[model,optimizer,extra,hf_model]'}
RESUME=${RESUME:-auto}
MAX_CKPT_KEEP=${MAX_CKPT_KEEP:-1}
NAME=$(basename "$RUN_DIR")
export COTAP_CONFIG=$CONFIG

# --- resume: the records of the steps verl redoes are set aside; a fresh start archives what an earlier attempt left in the run directory
if [ "$RESUME" = disable ]; then
  ATT=$OUT/_attempt_$(date +%Y%m%d_%H%M%S)
  for f in trajectories train.log; do
    [ -e "$OUT/$f" ] || continue
    mkdir -p "$ATT" && mv "$OUT/$f" "$ATT/"
  done
else
  $PY -m cotap.train.resume_trim --out "$OUT" --dest "$OUT/_resume_$(date +%Y%m%d_%H%M%S)"
fi
mkdir -p "$OUT/trajectories"

# --- training rows (one per question, in the order of the pass over the question set) and validation rows (answered inside the trainer, cotap/train/val_curve.py)
$PY -m cotap.train.make_data --questions "$QUESTIONS" --out "$OUT/data" --lib "$LIBRARY" --model "$MODEL" --rows "$ROWS" \
    --prompt-length $PROMPT_LEN --max-side $MAX_SIDE > "$OUT/data.log" 2>&1 || { cat "$OUT/data.log"; exit 2; }
rm -rf "$OUT/data_val"
$PY -m cotap.train.make_data --questions "$QUESTIONS" --out "$OUT/data_val" --lib "$LIBRARY" --model "$MODEL" --rows "$VAL_ROWS" --validation-rows \
    --prompt-length $PROMPT_LEN --max-side $MAX_SIDE > "$OUT/data_val.log" 2>&1 || { cat "$OUT/data_val.log"; exit 2; }

# --- verl settings
export CUDA_VISIBLE_DEVICES=$GPUS
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 VLLM_DISABLE_CUSTOM_ALL_REDUCE=1 TOKENIZERS_PARALLELISM=false
[ "$ATTN" = "${ATTN#kernels-}" ] || export HF_HUB_OFFLINE=0                 # the flash-attn2 hub kernel is resolved online
# the agent loop reads the live library path (lib/current), which the loop re-points between steps
cat > "$OUT/agent_loop.yaml" <<YAML
- name: cotap_agent
  _target_: cotap.train.agent_loop.AgentLoop
  library: $LIBRARY
  max_turns: $MAX_TURNS
  max_tokens_per_turn: $TOK_TURN
  max_side: $MAX_SIDE
  traj_dir: $OUT/trajectories
YAML
cd "$OUT"
LOG=$OUT/train.log; [ "$RESUME" = disable ] || LOG=$OUT/train_resume_$(date +%H%M%S).log
# Fixed by the method: GRPO with the exactly-on-policy pilot loss (loss.py), one optimizer step per batch (ppo_mini_batch_size = batch, one epoch), KL loss 0.01,
# FSDP2 with the vision tower frozen (worker_libs.py), no data shuffling (the row order is the order of the pass).
$PY -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false algorithm.norm_adv_by_std_in_grpo=true \
  data.train_files=$OUT/data/train.parquet data.val_files=$OUT/data_val/train.parquet data.train_batch_size=$BATCH \
  data.max_prompt_length=$PROMPT_LEN data.max_response_length=$RESP_LEN \
  data.filter_overlong_prompts=false data.truncation=error data.return_raw_chat=true data.dataloader_num_workers=2 \
  data.seed=$SEED \
  +data.apply_chat_template_kwargs.enable_thinking=false \
  actor_rollout_ref.model.path=$MODEL actor_rollout_ref.model.use_remove_padding=true \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  +actor_rollout_ref.model.override_config.attn_implementation=$ATTN \
  actor_rollout_ref.model.use_fused_kernels=true \
  actor_rollout_ref.actor.optim.lr=$LR actor_rollout_ref.actor.ppo_mini_batch_size=$MINI \
  actor_rollout_ref.actor.optim.override_optimizer_config='{fused:true}' \
  actor_rollout_ref.actor.use_dynamic_bsz=true actor_rollout_ref.actor.ppo_max_token_len_per_gpu=24576 \
  actor_rollout_ref.actor.ppo_epochs=1 actor_rollout_ref.actor.policy_loss.loss_mode=cotap_pilot \
  actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.kl_loss_coef=$KL \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.fsdp_config.param_offload=false \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
  actor_rollout_ref.actor.checkpoint.save_contents=$SAVE_CONTENTS \
  actor_rollout_ref.ref.fsdp_config.param_offload=true \
  actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=49152 \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 actor_rollout_ref.rollout.n=$N \
  actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_MEM \
  actor_rollout_ref.rollout.max_model_len=$((PROMPT_LEN + RESP_LEN)) \
  actor_rollout_ref.rollout.max_num_batched_tokens=$ROLLOUT_MAX_BATCHED \
  actor_rollout_ref.rollout.temperature=1.0 actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=49152 \
  actor_rollout_ref.rollout.multi_turn.enable=true actor_rollout_ref.rollout.multi_turn.format=qwen3_coder \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=$((MAX_TURNS + 1)) \
  actor_rollout_ref.rollout.agent.default_agent_loop=cotap_agent \
  actor_rollout_ref.rollout.agent.agent_loop_config_path=$OUT/agent_loop.yaml \
  actor_rollout_ref.rollout.agent.num_workers=4 \
  trainer.n_gpus_per_node=$NGPUS trainer.nnodes=1 trainer.total_training_steps=$STEPS trainer.total_epochs=100 \
  trainer.save_freq=$SAVE_FREQ trainer.test_freq=-1 trainer.val_before_train=false \
  trainer.logger='[console]' trainer.project_name=cotap trainer.experiment_name=$NAME \
  trainer.default_local_dir=$OUT/ckpt trainer.resume_mode=$RESUME \
  data.val_batch_size=$VAL_ROWS_N actor_rollout_ref.rollout.val_kwargs.do_sample=false \
  actor_rollout_ref.rollout.val_kwargs.temperature=0 actor_rollout_ref.rollout.val_kwargs.n=1 \
  trainer.max_actor_ckpt_to_keep=$MAX_CKPT_KEEP \
  actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.fsdp_config.strategy=fsdp2 actor_rollout_ref.ref.fsdp_config.strategy=fsdp2 \
  actor_rollout_ref.model.external_lib=cotap.train.worker_libs \
  data.shuffle=false data.custom_cls.path=$REPO/cotap/train/dataset.py data.custom_cls.name=RLDataset \
  "$@" > "$LOG" 2>&1 && RC=0 || RC=$?
echo "log=$LOG rc=$RC"
exit $RC
