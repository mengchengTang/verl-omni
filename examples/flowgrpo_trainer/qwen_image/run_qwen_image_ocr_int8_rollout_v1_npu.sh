#!/usr/bin/env bash
# Qwen-Image Flow-GRPO on eight Ascend devices with a TP2 W8A8 rollout DiT.
# Run with the Ascend environment active. WORKSPACE holds data/ocr/qwen_image.
# Requires a vLLM-Omni custom-pipeline loader that preserves lazy INT8 weights until checkpoint loading.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$script_dir/../../.."
exec bash "$script_dir/run_qwen_image_ocr_lora_v1.sh" \
    trainer.device=npu trainer.n_gpus_per_node=8 \
    actor_rollout_ref.model.attn_backend=_native_npu \
    actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.agent.num_workers=4 \
    '+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.diffusion_quantization_config.transformer.method=int8' \
    reward.models.ocr.n_gpus_per_node=8 reward.models.ocr.rollout.tensor_model_parallel_size=8 \
    trainer.experiment_name=qwen_image_ocr_int8_rollout_v1_npu "$@"
