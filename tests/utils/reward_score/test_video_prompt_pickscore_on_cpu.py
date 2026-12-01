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

"""Visual rewards preserve the association between replica results and input rows."""

from unittest.mock import Mock

import imageio.v2 as imageio
import numpy as np
import pytest
import torch

from verl_omni.utils.reward_score.video_prompt_pickscore import score_videos


def test_score_videos_preserves_rows_and_uses_middle_frame(tmp_path):
    path = tmp_path / "clip.mp4"
    imageio.mimwrite(path, [np.full((32, 32, 3), v, dtype=np.uint8) for v in (0, 120, 240)], fps=8)
    scorer = Mock(max_batch_size=1)
    scorer.score_batch.side_effect = [[{"score": 0.7}], [{"score": 0.2}]]
    videos = [(2, path.read_bytes()), (0, path.read_bytes())]
    assert list(score_videos(scorer, ["boat", "tree", "cat"], videos)) == [(2, 0.7), (0, 0.2)]
    requests = [c.args[0][0] for c in scorer.score_batch.call_args_list]
    assert [r["ground_truth"] for r in requests] == ["cat", "boat"]
    frame = requests[0]["solution_image"]
    assert frame.dtype == torch.uint8 and frame.shape == (3, 32, 32)
    assert frame.float().mean().item() == pytest.approx(120, abs=3)
