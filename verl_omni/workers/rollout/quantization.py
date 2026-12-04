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
"""Checkpoint tensor formats supported by both the DiT exporter and the rollout engine."""

import logging
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from functools import partial
from re import Pattern
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from verl_omni.workers.config import DiffusionModelConfig, DiffusionRolloutConfig

logger = logging.getLogger(__name__)

NamedWeight = tuple[str, torch.Tensor]


def _ascend_w8a8(name: str, weight: torch.Tensor) -> Iterator[NamedWeight]:
    """Export an output-channel scale and an INT8 checkpoint weight in [out, in] order."""
    import torch_npu
    from verl.utils.device import get_device_name

    quantized, scale = torch_npu.npu_dynamic_quant(weight.to(get_device_name()).contiguous())
    yield name, quantized
    yield name.removesuffix(".weight") + ".weight_scale", scale.reshape(-1, 1)


@contextmanager
def _ascend_checkpoint_layout(layer: torch.nn.Module) -> Iterator[None]:
    """Expose NPU kernel buffers in serialized [out, in] order for native TP loading."""
    weight, scale = layer.weight.data, layer.weight_scale.data
    layer.weight.data = weight.t()
    layer.weight_scale.data = scale.reshape(-1, 1)
    try:
        yield
    finally:
        layer.weight.data = weight
        layer.weight_scale.data = scale


@dataclass(frozen=True)
class DiffusionRefitPreset:
    """Pair the engine's serialized-checkpoint layout with its trainer-side encoder."""

    engine_config: dict[str, Any]
    quantize: Callable[[str, torch.Tensor], Iterable[NamedWeight]]
    checkpoint_layout: Callable[[torch.nn.Module], AbstractContextManager[None]]

    def export(self, weights: Iterable[NamedWeight], *, targets: Pattern[str]) -> Iterator[NamedWeight]:
        """Encode only the weight names that the paired pipeline can load in this format."""
        encoded = 0
        for name, weight in weights:
            if targets.fullmatch(name):
                yield from self.quantize(name, weight)
                encoded += 1
            else:
                yield name, weight
        if not encoded:
            raise ValueError("The actor export contained none of the configured quantized diffusion weights.")
        logger.info("Exported %d quantized diffusion weights for rollout", encoded)


DIFFUSION_ONLINE_PRESETS = {
    "INT8": {"method": "int8"},
    "FP8_BLOCK": {"method": "fp8", "online_block_size": 128},
}

DIFFUSION_REFIT_PRESETS = {
    "INT8": DiffusionRefitPreset(
        {"method": "int8", "is_checkpoint_int8_serialized": True}, _ascend_w8a8, _ascend_checkpoint_layout
    ),
}


def build_diffusion_rollout_weight_quantizer(
    rollout_config: "DiffusionRolloutConfig", model_config: "DiffusionModelConfig"
) -> Callable[[Iterable[NamedWeight]], Iterator[NamedWeight]] | None:
    """Select the shared checkpoint format and the registered pipeline's refit targets."""
    if "dummy" not in rollout_config.get("load_format", ""):
        return None
    config = rollout_config.get("quantization")
    preset = DIFFUSION_REFIT_PRESETS.get(config.linear) if config is not None else None
    if preset is None:
        return None
    from verl_omni.pipelines.model_base import VllmOmniPipelineBase

    pipeline = VllmOmniPipelineBase.get_class(model_config.architecture, model_config.algorithm)
    targets = getattr(pipeline, "quantized_rollout_weights", None)
    if targets is None:
        raise ValueError(f"{model_config.architecture}/{model_config.algorithm} has no quantized rollout refit layout.")
    return partial(preset.export, targets=targets)
