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

from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from verl.workers.config.rollout import RolloutQuantizationConfig

from verl_omni.workers.rollout.vllm_rollout.vllm_omni_diffusion_strategy import DiffusionStrategy


def _engine_args(overrides=(), *, native=None, lora_as_adapter=True, load_format="safetensors"):
    config_dir = str(Path(__file__).resolve().parents[4] / "verl_omni/trainer/config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(
            config_name="diffusion_trainer",
            overrides=[
                "actor_rollout_ref.rollout.name=vllm_omni",
                f"actor_rollout_ref.rollout.load_format={load_format}",
                *[f"actor_rollout_ref.rollout.{spec}" for spec in overrides],
            ],
        )
    OmegaConf.resolve(config)
    server = SimpleNamespace(
        model_config=SimpleNamespace(architecture="MiniMaxH3Pipeline", algorithm="flow_grpo"),
        lora_as_adapter=lora_as_adapter,
    )
    strategy = DiffusionStrategy(server)
    server.config = strategy.init_config(config.actor_rollout_ref.rollout)
    engine_args = dict(native or {})
    strategy.prepare_engine_args(engine_args, Namespace())
    return server.config, engine_args


@pytest.mark.parametrize(
    ("linear", "expected"),
    [("INT8", {"method": "int8"}), ("FP8_BLOCK", {"method": "fp8", "online_block_size": 128})],
)
def test_quantization_override_reaches_only_diffusion_transformer(linear, expected):
    config, args = _engine_args([f"quantization.linear={linear}"])

    assert isinstance(config.quantization, RolloutQuantizationConfig)
    assert config.quantization.linear == linear
    assert args["diffusion_quantization_config"] == {"transformer": expected}


def test_trainer_refit_allocates_serialized_weights_and_passes_preset_to_pipeline():
    _, args = _engine_args(["quantization.linear=INT8"], lora_as_adapter=False, load_format="dummy")

    assert args["diffusion_quantization_config"] == {
        "transformer": {"method": "int8", "is_checkpoint_int8_serialized": True}
    }
    assert args["custom_pipeline_args"]["trainer_quantization"] == "INT8"


@pytest.mark.parametrize("overrides", [[], ["quantization=null"]])
def test_unquantized_rollout_does_not_require_adapters(overrides):
    _, args = _engine_args(overrides, lora_as_adapter=False, load_format="dummy")

    assert "diffusion_quantization_config" not in args


def test_native_transformer_quantization_survives_without_public_override():
    native = {"transformer": {"method": "int8"}}

    _, args = _engine_args(native={"diffusion_quantization_config": native})

    assert args["diffusion_quantization_config"] == native


@pytest.mark.parametrize(
    ("overrides", "kwargs", "message"),
    [
        (["quantization.linear=INT8"], {"lora_as_adapter": False}, "LoRA"),
        (["quantization.linear=INT8"], {"load_format": "dummy"}, "LoRA"),
        (["quantization.linear=FP8_BLOCK"], {"load_format": "dummy", "lora_as_adapter": False}, "FP8_BLOCK"),
        (
            ["quantization.linear=INT8"],
            {"native": {"diffusion_quantization_config": {"transformer": {"method": "int8"}}}},
            "quantization",
        ),
        (["quantization.linear=INT8"], {"native": {"stage_overrides": {"0": {"quantization": None}}}}, "quantization"),
        (["quantization.linear=NVFP4"], {}, "NVFP4"),
        (["quantization.moe=MXFP4"], {}, "linear"),
        (["quantization.moe_activation=nvfp4_per_token"], {}, "linear"),
        (["quantization.ignore=[ignored]"], {}, "linear"),
        (["quantization.config_file=config.json"], {}, "linear"),
    ],
)
def test_incompatible_quantization_fails_before_engine_start(overrides, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _engine_args(overrides, **kwargs)
