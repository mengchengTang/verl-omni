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

"""Check composite config projection, phase barriers and token credit assignment."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from verl_omni.trainer.omni.prompt_enhancer import FrozenVideoRewardLoop, configure_prompt_enhancer


def test_config_projects_the_two_checkpoints():
    config_dir = Path(__file__).resolve().parents[3] / "verl_omni/trainer/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(
            config_name="prompt_enhancer",
            overrides=[
                "actor_rollout_ref.model.path=/weights/frozen",
                "actor_rollout_ref.ar_model.path=/weights/rewriter",
                "generator.rollout.tensor_model_parallel_size=4",
            ],
        )
    cfg.actor_rollout_ref.model.freeze_diffusion = False
    with pytest.raises(ValueError, match="freeze_diffusion"):
        configure_prompt_enhancer(cfg)
    cfg.actor_rollout_ref.model.freeze_diffusion = True
    configure_prompt_enhancer(cfg)
    OmegaConf.resolve(cfg)
    assert cfg.actor_rollout_ref.model.path == "/weights/rewriter"
    assert cfg.generator.model.path == "/weights/frozen"
    assert cfg.generator.rollout.tensor_model_parallel_size == 4
    assert cfg.generator.model.algorithm == "inference"
    assert "freeze_diffusion" not in cfg.generator.model
    assert cfg.trainer.v1.trainer_mode == "sync"


def test_render_waits_for_all_replicas_before_sleep_on_failure():
    events = []

    def replica(rank):
        async def generate(text, options, request_id):
            assert request_id
            if text == "bad":
                raise ValueError("generation failed")
            await asyncio.sleep(0)
            events.append(("complete", rank))
            return text.encode()

        return SimpleNamespace(
            init_hybrid=AsyncMock(),
            wake_up=AsyncMock(),
            sleep=AsyncMock(side_effect=lambda: events.append(("sleep", rank))),
            server_handle=SimpleNamespace(generate_video_bytes=SimpleNamespace(remote=generate)),
        )

    manager = object.__new__(FrozenVideoRewardLoop)
    manager.replicas = [replica(0), replica(1)]
    manager.worker_group = object()
    manager.generation_kwargs = {"seed": 42}
    manager.loaded = False
    assert sorted(asyncio.run(manager._render(["one", "", "two"]))) == [(0, b"one"), (2, b"two")]
    events.clear()
    with pytest.raises(ValueError, match="generation failed"):
        asyncio.run(manager._render(["bad", "complete"]))
    assert events == [("complete", 1), ("sleep", 0), ("sleep", 1)]
    for r in manager.replicas:
        r.init_hybrid.assert_awaited_once_with(manager.worker_group)
        r.wake_up.assert_awaited_once()
        assert r.sleep.await_count == 2


def test_credit_on_last_valid_token(monkeypatch):
    from verl_omni.utils.reward_score import video_prompt_pickscore

    manager = object.__new__(FrozenVideoRewardLoop)
    manager.tokenizer = Mock()
    manager.tokenizer.decode.side_effect = ["A", "", "C"]
    manager._render = AsyncMock(return_value=[(2, b"c"), (0, b"a")])
    manager.scorer = object()
    scorer = Mock(return_value=[(2, 0.75), (0, 0.5)])
    monkeypatch.setattr(video_prompt_pickscore, "score_videos", scorer)
    data = SimpleNamespace(
        batch={
            "prompts": torch.ones(3, 2),
            "responses": torch.tensor([[7, 8, 0], [4, 0, 0], [1, 2, 3]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]),
        },
        non_tensor_batch={"raw_prompt": [[{"role": "user", "content": c}] for c in ("boat", "boat", "cat")]},
    )
    result = manager.compute_rm_score(data)
    scorer.assert_called_once_with(manager.scorer, ["boat", "boat", "cat"], [(2, b"c"), (0, b"a")])
    torch.testing.assert_close(result.batch["rm_scores"], torch.tensor([[0, 0.5, 0], [0, 0, 0], [0, 0, 0.75]]))
