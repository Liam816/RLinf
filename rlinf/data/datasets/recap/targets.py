# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Supervision strategies independent of the trajectory storage format."""

from dataclasses import dataclass

import numpy as np

from .episodes import Episode, EpisodeTarget


@dataclass(frozen=True)
class ReCapTarget(EpisodeTarget):
    """Discounted reward-to-go, optionally mapped to the value head's [-1, 0] range."""

    step_reward: float = -1.0
    success_reward: float = 0.0
    failure_reward: float = -300.0
    gamma: float = 1.0
    normalize: bool = False
    return_min: float | None = None
    return_max: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be in [0, 1]")
        if self.normalize and (
            self.return_min is None or not self.return_min < self.return_max
        ):
            raise ValueError("Normalization requires return_min < return_max")

    def rewards(self, episode: Episode) -> np.ndarray:
        """Replace the last step cost with the observed terminal reward."""
        if not len(episode):
            raise ValueError("Cannot label an empty episode")
        rewards = np.full(len(episode), self.step_reward, dtype=np.float64)
        rewards[-1] = self.success_reward if episode.is_success else self.failure_reward
        return rewards

    def returns(self, episode: Episode) -> np.ndarray:
        """Accumulate rewards backwards without bootstrapping across boundaries."""
        values = self.rewards(episode)
        for i in range(len(values) - 2, -1, -1):
            values[i] += self.gamma * values[i + 1]
        return values

    def __call__(self, episode: Episode) -> np.ndarray:
        """Apply fixed normalization bounds shared by train and test."""
        values = self.returns(episode)
        if self.normalize:
            values = (values - self.return_max) / (self.return_max - self.return_min)
            if np.any((values < -1) | (values > 0)):
                raise ValueError("Returns exceed configured normalization bounds")
        return values.astype(np.float32)
