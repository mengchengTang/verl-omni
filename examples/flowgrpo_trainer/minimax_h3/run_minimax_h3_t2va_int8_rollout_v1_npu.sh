#!/usr/bin/env bash
# MODEL_PATH points to FL2VA/. DATA_DIR and reward model paths follow the base recipe.
# The actor exports merged weights on every sync. The INT8 preset sends quantized weights and scales.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir/../../.."
precision=${ROLLOUT_PRECISION:-int8}
case "$precision" in
    int8) quant_args=(actor_rollout_ref.rollout.quantization.linear=INT8) ;;
    bf16) quant_args=() ;;
    *) echo "ROLLOUT_PRECISION must be int8 or bf16." >&2; exit 2 ;;
esac
export OUTPUT_DIR=${OUTPUT_DIR:-"$PWD/outputs/minimax_h3_t2va_${precision}_rollout_v1_npu"}
export NUM_GPUS=${NUM_GPUS:-4}
export ROLLOUT_TP=${ROLLOUT_TP:-4}
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-2}

exec bash "$script_dir/run_minimax_h3_t2va_lora_v1_npu.sh" \
    actor_rollout_ref.model.lora.merge=True \
    actor_rollout_ref.rollout.load_format=dummy \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.trust_remote_code=True \
    "${quant_args[@]}" \
    data.train_batch_size=2 actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.rollout.n=2 \
    reward.models.imagebind.offload=true \
    trainer.resume_mode=disable trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=-1 \
    'trainer.logger=[console]' "trainer.experiment_name=minimax_h3_t2va_${precision}_rollout_v1_npu" "$@"
