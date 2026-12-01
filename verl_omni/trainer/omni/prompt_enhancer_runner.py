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

"""Install the batch video reward phase before V1 creates its agent loop."""

import ray
from verl.trainer.main_ppo import TaskRunnerV1

from verl_omni.trainer.omni.prompt_enhancer import FrozenVideoRewardLoop


@ray.remote
class PromptEnhancerTaskRunner(TaskRunnerV1.__ray_actor_class__):
    def init_agent_loop_manager(self):
        self.video_reward = FrozenVideoRewardLoop(self.config, self.trainer.tokenizer, self.trainer.actor_rollout_wg)
        self.trainer.reward_loop_manager = self.video_reward
        super().init_agent_loop_manager()

    def run(self, config):
        self.video_reward = None
        try:
            return super().run(config)
        finally:
            if self.video_reward is not None:
                self.video_reward.close()
