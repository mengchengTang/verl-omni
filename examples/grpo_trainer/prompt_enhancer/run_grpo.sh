#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$root"
: "${DATA_DIR:?Set DATA_DIR to the prompt-enhancer parquet directory}"
: "${REWRITER_MODEL:?Set REWRITER_MODEL to a chat model checkpoint}"
: "${MODEL_PATH:?Set MODEL_PATH to the frozen video checkpoint}"
devices=${NUM_GPUS:-16}
tp=${ROLLOUT_TP:-4}
m=${REWRITES_PER_PROMPT:-2}
if (( devices < 1 || tp < 1 || devices % tp != 0 || m < 2 )); then
    echo "Require positive NUM_GPUS divisible by ROLLOUT_TP and at least two rewrites per prompt" >&2
    exit 1
fi

python -m verl_omni.trainer.main_omni --config-name prompt_enhancer \
    actor_rollout_ref.model.path="$MODEL_PATH" actor_rollout_ref.ar_model.path="$REWRITER_MODEL" \
    actor_rollout_ref.ar_model.lora_rank=16 actor_rollout_ref.ar_model.lora_alpha=32 \
    'actor_rollout_ref.ar_model.target_modules=[q_proj,v_proj]' \
    actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.fsdp_config.param_offload=true actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.actor.optim.lr=1e-5 actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.n="$m" actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    generator.rollout.tensor_model_parallel_size="$tp" \
    '++generator.generation_kwargs={width:384,height:256,num_frames:81,fps:24,num_inference_steps:24,guidance_scale:4.0}' \
    data.train_files="$DATA_DIR/train.parquet" data.val_files="$DATA_DIR/test.parquet" \
    data.train_batch_size=16 data.max_prompt_length=512 data.max_response_length=256 \
    algorithm.use_kl_in_reward=false trainer.project_name=prompt_enhancer trainer.experiment_name=grpo \
    trainer.nnodes=1 trainer.n_gpus_per_node="$devices" trainer.save_freq=20 trainer.test_freq=20 "$@"
