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

import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from verl_omni.workers.rollout.quantization import DIFFUSION_REFIT_PRESETS, build_diffusion_rollout_weight_quantizer


def test_trainer_exports_weights_and_scales_on_each_refit(monkeypatch):
    # The Ascend operator is exercised in the A3 run. On CPU supply its per-row semantics.
    def dynamic_quant(weight):
        scale = weight.abs().amax(dim=1).float() / 127
        return (weight / scale[:, None]).round().to(torch.int8), scale

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_dynamic_quant=dynamic_quant))
    monkeypatch.setattr("verl.utils.device.get_device_name", lambda: "cpu")
    preset = DIFFUSION_REFIT_PRESETS["INT8"]
    name = "transformer.block.linear.weight"
    targets = re.compile(re.escape(name))
    weight = torch.tensor([[2, -9, 4], [7, -3, 2]], dtype=torch.bfloat16)
    bias = torch.ones(2, dtype=torch.bfloat16)

    for updated in (weight, weight * 2):
        payload = dict(preset.export([(name, updated), ("transformer.block.linear.bias", bias)], targets=targets))
        encoded, scale = payload[name], payload["transformer.block.linear.weight_scale"]
        assert encoded.dtype == torch.int8
        assert scale.dtype == torch.float32
        assert scale.shape == (2, 1)
        torch.testing.assert_close(encoded.float() * scale, updated.float(), rtol=0, atol=0.08)
        assert payload["transformer.block.linear.bias"] is bias


def test_refit_layout_writes_through_to_kernel_and_restores_on_error():
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(torch.zeros(3, 2, dtype=torch.int8), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(torch.zeros(2), requires_grad=False)
    weight = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int8)
    scale = torch.tensor([[0.25], [0.5]])

    with pytest.raises(RuntimeError, match="interrupt"):
        with DIFFUSION_REFIT_PRESETS["INT8"].checkpoint_layout(layer):
            layer.weight.data.copy_(weight)
            layer.weight_scale.data.copy_(scale)
            raise RuntimeError("interrupt")

    torch.testing.assert_close(layer.weight, weight.T)
    torch.testing.assert_close(layer.weight_scale, scale.flatten())


def test_no_trainer_export_for_bf16_or_legacy_online():
    config = SimpleNamespace(linear="INT8")
    assert (
        build_diffusion_rollout_weight_quantizer({"load_format": "safetensors", "quantization": config}, None) is None
    )
    assert build_diffusion_rollout_weight_quantizer({"load_format": "dummy"}, None) is None


@pytest.mark.parametrize("is_actor", [False, True])
def test_only_diffusion_actor_installs_the_trainer_refit(is_actor):
    from omegaconf import DictConfig

    from verl_omni.workers.config import DiffusionModelConfig
    from verl_omni.workers.engine_workers import ActorRolloutRefWorker

    model = object.__new__(DiffusionModelConfig)
    object.__setattr__(model, "architecture", "MiniMaxH3Pipeline")
    object.__setattr__(model, "algorithm", "flow_grpo")
    object.__setattr__(model, "lora", {"merge": True})
    config = SimpleNamespace(rollout=DictConfig({"load_format": "dummy", "quantization": {"linear": "INT8"}}))
    engine = Mock()
    worker = SimpleNamespace(config=config, _is_actor=is_actor, actor=SimpleNamespace(engine=engine))

    ActorRolloutRefWorker._init_weight_sync_knobs(worker, model)

    if is_actor:
        engine.set_rollout_weight_quantizer.assert_called_once()
        quantizer = engine.set_rollout_weight_quantizer.call_args.args[0]
        assert quantizer.func == DIFFUSION_REFIT_PRESETS["INT8"].export
    else:
        engine.set_rollout_weight_quantizer.assert_not_called()
