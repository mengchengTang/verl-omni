# Standalone prompt enhancer training

Last updated: 12/01/2026.

Train a single-turn text rewriter with token GRPO and feedback from a frozen video generator. The V1 sync trainer owns both rollouts. For each original request it samples multiple rewrites, sleeps the text rollout, renders one video per rewrite, and sleeps all video replicas before updating the text actor. PickScore compares the middle frame with the original user message. Validation uses the same phase boundaries.

## Configuration

Select `--config-name prompt_enhancer` with `verl_omni.trainer.main_omni`. The composite model selects AR-only training through `actor_rollout_ref.model.train_ar=true` and `freeze_diffusion=true`. Configure the frozen Diffusers checkpoint in `actor_rollout_ref.model.path` and the Hugging Face text policy in `actor_rollout_ref.ar_model.path`. Actor optimizer, checkpoint and rollout weight updates apply to the text policy. The frozen generator restores its base weights from host memory on subsequent batches.

The `generator.rollout` group configures the vLLM-Omni replicas, including tensor parallelism and deployment options under `engine_kwargs.vllm_omni`. Replicas share the text policy's Ray allocation. Each replica must fit on a single node. `generator.generation_kwargs` accepts text-to-video parameters supported by vLLM-Omni's video serving interface. A compatible native video pipeline can use the same configuration and training code. The reward runs on CPU; local PickScore checkpoints can be supplied through `generator.pickscore_kwargs.model_path` and `processor_path`.

## LTX-2.3 on Ascend

In an environment set up for the LTX-2.3 NPU recipe, prepare raw requests in `train.txt` and `test.txt`, one request per line. Existing parquet rows can supply a single user text message plus an optional system instruction in `prompt`.

```bash
export DATA_DIR=/data/prompt_enhancer
python examples/grpo_trainer/prompt_enhancer/prepare_data.py \
  --input-dir /data/raw_prompts --output-dir "$DATA_DIR"
export REWRITER_MODEL=/models/Qwen3-VL-8B-Instruct
export MODEL_PATH=/models/LTX-2.3-Diffusers
NUM_GPUS=16 ROLLOUT_TP=4 REWRITES_PER_PROMPT=2 \
  bash examples/grpo_trainer/prompt_enhancer/run_grpo.sh trainer.device=npu
```

One launch creates four TP4 video replicas on the same 16 devices as the rewriter. The frozen engines load lazily at the first video phase. Allow host memory for all four offloaded replicas and the text actor's offloaded parameters and optimizer state.
