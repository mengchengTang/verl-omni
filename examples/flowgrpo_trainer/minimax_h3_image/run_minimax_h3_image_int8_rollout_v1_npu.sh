#!/usr/bin/env bash
# Set MODEL_PATH to MiniMax-H3-Image and TRAIN_FILES / VAL_FILES to prompt parquet files.
# Run in an Ascend environment with Diffusers >=0.43.0 and a lazy-INT8-capable diffusion loader.
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir/../../.."
precision=${ROLLOUT_PRECISION:-int8}
case "$precision" in
    int8) quant_args=(actor_rollout_ref.rollout.quantization.linear=INT8) ;;
    bf16) quant_args=() ;;
    *) echo "ROLLOUT_PRECISION must be int8 or bf16." >&2; exit 2 ;;
esac
export OUTPUT_DIR=${OUTPUT_DIR:-"$PWD/outputs/minimax_h3_image_${precision}_rollout_v1_npu"}
export DEVICE=npu
export NUM_DEVICES=${NUM_DEVICES:-4}
export ROLLOUT_TP=${ROLLOUT_TP:-2}
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-2}

exec bash "$script_dir/run_minimax_h3_image_lora.sh" \
    "${quant_args[@]}" \
    data.train_batch_size=2 actor_rollout_ref.actor.ppo_mini_batch_size=2 actor_rollout_ref.rollout.n=2 \
    trainer.resume_mode=disable trainer.test_freq=-1 trainer.save_freq=-1 \
    "trainer.experiment_name=minimax_h3_image_${precision}_rollout_v1_npu" "$@"
