# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""V1 single-turn text policy training with a colocated frozen video generator."""

import asyncio
from uuid import uuid4

from omegaconf import OmegaConf, open_dict


def configure_prompt_enhancer(config):
    """Project the composite model config onto verl's text actor and the frozen rollout."""
    model = config.actor_rollout_ref.model
    if not (model.train_ar and model.freeze_diffusion):
        raise ValueError("A decoupled prompt enhancer requires train_ar=true and freeze_diffusion=true")
    if config.trainer.v1.trainer_mode != "sync" or not config.actor_rollout_ref.hybrid_engine:
        raise ValueError("Colocated prompt enhancement requires V1 sync with hybrid_engine=true")
    if config.actor_rollout_ref.rollout.n < 2 or config.algorithm.adv_estimator != "grpo":
        raise ValueError("Prompt enhancement requires GRPO and rollout.n >= 2")
    if config.reward.num_workers or config.reward.reward_model.enable or config.algorithm.filter_groups.enable:
        raise ValueError("Prompt enhancer rewards are computed after sampling; disable streaming workers and filtering")
    rollout = config.generator.rollout
    if not (rollout.free_cache_engine and config.actor_rollout_ref.rollout.free_cache_engine):
        raise ValueError("Both rollout engines require free_cache_engine=true for shared devices")
    if rollout.name != "vllm_omni" or rollout.load_format != "safetensors":
        raise ValueError("Frozen video rollout requires vllm_omni with load_format=safetensors")
    if not all(r.get("enable_sleep_mode", True) for r in (rollout, config.actor_rollout_ref.rollout)):
        raise ValueError("Shared device rollout requires sleep mode on both engines")
    if rollout.engine_kwargs.vllm_omni.get("enable_sleep_mode") is False:
        raise ValueError("Frozen video rollout requires sleep mode")
    if config.generator.generation_kwargs.get("num_outputs_per_prompt", 1) != 1:
        raise ValueError("Expected one video per rewrite")
    if "prompt" in config.generator.generation_kwargs:
        raise ValueError("The video prompt is supplied by the rewriter")
    with open_dict(config.generator):
        config.generator.model = OmegaConf.masked_copy(
            model, [k for k in model if k not in ("train_ar", "freeze_diffusion")]
        )
    with open_dict(config.actor_rollout_ref):
        config.actor_rollout_ref.model = config.actor_rollout_ref.pop("ar_model")


async def _wait_all(operations):
    """Wait for every replica before changing phase, including after a sibling fails."""
    results = await asyncio.gather(*operations, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results


class FrozenVideoRewardLoop:
    """Batch reward provider for the V1 colocated reward phase."""

    reward_loop_worker_handles = None

    def __init__(self, config, tokenizer, worker_group):
        from verl_omni.workers.rollout.base import get_rollout_world_size
        from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniReplica

        rollout = config.generator.rollout
        width = get_rollout_world_size(rollout)
        per_node = config.trainer.n_gpus_per_node
        if width < 1 or per_node % width or worker_group.world_size % width:
            raise ValueError("Frozen video replica size must divide both the devices per node and the actor pool")
        self.replicas = [
            vLLMOmniReplica(i, rollout, config.generator.model, per_node, name_suffix="prompt_enhancer")
            for i in range(worker_group.world_size // width)
        ]
        self.worker_group = worker_group
        self.tokenizer = tokenizer
        self.generation_kwargs = OmegaConf.to_container(config.generator.generation_kwargs, resolve=True)
        self.pickscore_kwargs = OmegaConf.to_container(config.generator.pickscore_kwargs, resolve=True)
        self.loaded = False
        self.scorer = None

    async def _render(self, rewrites):
        # V1 sleeps the text rollout before calling compute_rm_score, including during validation.
        if not self.loaded:
            await _wait_all(r.init_hybrid(self.worker_group) for r in self.replicas)
            self.loaded = True
        else:
            await _wait_all(r.wake_up() for r in self.replicas)
        try:

            async def render_shard(replica, rows):
                videos = []
                for row in rows:
                    if rewrites[row]:
                        video = await replica.server_handle.generate_video_bytes.remote(
                            rewrites[row], self.generation_kwargs, uuid4().hex
                        )
                        videos.append((row, video))
                return videos

            shards = await _wait_all(
                render_shard(replica, range(i, len(rewrites), len(self.replicas)))
                for i, replica in enumerate(self.replicas)
            )
        finally:
            await _wait_all(r.sleep() for r in self.replicas)
        return [item for shard in shards for item in shard]

    def compute_rm_score(self, data):
        """Place each visual reward on the final unpadded token of its own rewrite."""
        from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase
        from verl.protocol import DataProto
        from verl.utils.ray_utils import get_event_loop

        from verl_omni.utils.reward_score.video_prompt_pickscore import score_videos

        responses = data.batch["responses"]
        mask = data.batch["attention_mask"][:, data.batch["prompts"].shape[1] :]
        lengths = mask.sum(dim=1).tolist()
        rewrites = [
            self.tokenizer.decode(row[:length].tolist(), skip_special_tokens=True).strip()
            for row, length in zip(responses, lengths, strict=True)
        ]
        originals = []
        for chat in data.non_tensor_batch["raw_prompt"]:
            users = [message["content"] for message in chat if message["role"] == "user"]
            if len(users) != 1:
                raise ValueError("Prompt enhancement requires one user message per row")
            content = users[0]
            if isinstance(content, list) and all(part.get("type") == "text" for part in content):
                content = "".join(part["text"] for part in content)
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Prompt enhancement requires a nonempty text-only user message")
            originals.append(content)
        videos = get_event_loop().run_until_complete(self._render(rewrites)) if any(rewrites) else []
        scores = [0.0] * len(rewrites)
        if videos:
            if self.scorer is None:
                from verl_omni.utils.reward_score.scorers.pickscore import PickScoreScorer

                self.scorer = PickScoreScorer(**self.pickscore_kwargs)
                self.scorer.load("cpu")
            for row, score in score_videos(self.scorer, originals, videos):
                scores[row] = score
        return DataProto.from_dict(tensors={"rm_scores": RewardManagerBase.assemble_rm_scores(data, scores)})

    def close(self):
        import ray

        for replica in self.replicas:
            for server in replica.servers:
                ray.kill(server, no_restart=True)
        if self.scorer is not None:
            self.scorer.close()
