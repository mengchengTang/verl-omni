# Low-precision diffusion rollout

Last updated: 12/04/2026

Use `actor_rollout_ref.rollout.quantization.linear` to select the DiT weight format.
The field uses verl's `RolloutQuantizationConfig`. With the field unset, rollout uses
the recipe's original precision. See [verl low-precision rollout](https://github.com/verl-project/verl/blob/v0.10.0/docs/low_precision/qat.md).

## Trainer-side quantization and weight synchronization

The trainer exports full weights for the inference engine before the first rollout and
after each policy update. With a LoRA actor, set `model.lora.merge=True` to include the
current adapter in the exported weights. Training and optimizer state remain in the
actor's configured precision. The selected format defines the serialized weight and scale
tensors. The pipeline maps them into its local tensor-parallel layout.

The MiniMax-H3 FL2VA Flow-GRPO recipe uses the following overrides on Ascend:

```bash
actor_rollout_ref.rollout.quantization.linear=INT8 \
actor_rollout_ref.rollout.load_format=dummy \
actor_rollout_ref.model.lora.merge=True
```

On each sync the FSDP actor quantizes the main DiT blocks' attention Q/K/V, attention
output and two feed-forward projections. It sends INT8 weights in `[out, in]` order and
one FP32 scale per output channel. The remaining actor parameters keep their usual export
dtype. Rollout allocates the DiT on the target device, with quantized layers in serialized
checkpoint mode. Each replica maps weights and scales to its TP shards, including the
fused QKV and gate/up projections. The text encoder and VAEs load their pretrained
weights from the release. Dynamic activation quantization runs during inference.

This path uses the repository's pinned vLLM-Omni release directly. The recipe runs the
BF16 comparison with the same merged-weight sync and sample count. See the
[MiniMax-H3 audio/video recipe](../examples/minimax_h3/flowgrpo_trainer_minimax_h3.md#ascend-int8-rollout).

## Compatibility with engine-side quantization

The earlier frozen-base recipes load a real base checkpoint in the engine and synchronize
unmerged LoRA tensors. The native engine configuration can select this mode explicitly.
The existing real-checkpoint, unmerged-LoRA combinations also accept `INT8` or the ROCm
online `FP8_BLOCK` preset. The ROCm mapping has CPU configuration coverage. No trainer
FP8 or FP4 refit is enabled until both the export and the pipeline weight layout support it.
The [MiniMax-H3-Image example](../examples/minimax_h3_image/flowgrpo_trainer_minimax_h3_image.md#ascend-int8-rollout)
documents the separate lazy-weight loader patch used by its earlier engine-side INT8 run.

## Compare with BF16

Use the same initial actor, prompts, seeds, number of samples, parallelism and reward
for both runs. On Ascend, verify `npu_dynamic_quant` and an INT8 matmul in the DiT.
After warm-up, divide BF16 time by quantized time separately for `timing_s/gen` (rollout)
and `timing_s/step` (end to end). Record `timing_s/update_weights` and reward as well.

In Flow-GRPO, keep `actor_rollout_ref.rollout.calculate_log_probs=True` and
`algorithm.rollout_correction.bypass_mode=False` to compare the rollout and old-actor
scores on the same sampled transitions. Inspect `rollout_corr/logprob_abs_diff/ts_*`
and `actor/pg_clipfrac`. To test truncated importance sampling separately, add
`algorithm.rollout_correction.rollout_is=token` and `algorithm.rollout_correction.rollout_is_threshold=2.0`.
Evaluate trained checkpoints on held-out prompts with common seeds and a common BF16 configuration.
See [diffusion rollout correction](../algo/rollout_correction.md).
