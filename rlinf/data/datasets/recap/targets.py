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


@dataclass(frozen=True)
class DualReCapTarget(EpisodeTarget):
    """Decoupled success-probability and execution-speed targets (Scheme A loss mask).

    Splits the coupled ReCap return into two orthogonal supervision signals:
    - ``target_success`` (for ``V_succ`` in ``[0, 1]``):
        Undiscounted (``gamma = 1.0``) terminal indicator reward:
        ``r_t^succ = 1.0`` at ``t = T`` if ``episode.is_success`` else ``0.0``,
        giving ``R_t^succ = I(episode.is_success)`` on every frame of every episode.
    - ``target_speed`` (for ``V_speed`` in ``[-1, 0]``) + ``speed_loss_mask``:
        Pure step-cost reward (``step_reward = -1.0``, terminal ``success_reward = 0.0``,
        with no failure penalty ``-C_fail``).
        * Successful episodes: exact discounted time-to-completion return mapped to
          ``[-1, 0]`` with ``speed_loss_mask = 1.0``.
        * Failed episodes (Scheme A): time-to-completion is right-censored, so
          ``speed_loss_mask = 0.0`` masks them out of the speed head loss while
          storing a finite ``0.0`` placeholder in ``target_speed`` (avoiding NaN*0).
    """

    step_reward: float = -1.0
    success_reward: float = 0.0
    speed_gamma: float = 1.0
    normalize_speed: bool = True
    speed_return_min: float | None = None
    speed_return_max: float = 0.0
    clip_speed: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.speed_gamma <= 1:
            raise ValueError("speed_gamma must be in [0, 1]")
        if self.normalize_speed and (
            self.speed_return_min is None
            or not self.speed_return_min < self.speed_return_max
        ):
            raise ValueError(
                "Speed normalization requires speed_return_min < speed_return_max"
            )

    def success_rewards(self, episode: Episode) -> np.ndarray:
        """Terminal-only binary success reward with zero per-step cost."""
        if not len(episode):
            raise ValueError("Cannot label an empty episode")
        rewards = np.zeros(len(episode), dtype=np.float64)
        if episode.is_success:
            rewards[-1] = 1.0
        return rewards

    def success_returns(self, episode: Episode) -> np.ndarray:
        """Undiscounted success return: exact {0.0, 1.0} indicator per frame."""
        rewards = self.success_rewards(episode)
        return np.full(len(episode), rewards[-1], dtype=np.float64)

    def speed_rewards(self, episode: Episode) -> np.ndarray:
        """Pure per-step time cost without failure terminal penalty."""
        if not len(episode):
            raise ValueError("Cannot label an empty episode")
        rewards = np.full(len(episode), self.step_reward, dtype=np.float64)
        if episode.is_success:
            rewards[-1] = self.success_reward
        return rewards

    def speed_returns(self, episode: Episode) -> np.ndarray:
        """Time-to-completion return for successful episodes; 0.0 placeholder for failures."""
        if not len(episode):
            raise ValueError("Cannot label an empty episode")
        if not episode.is_success:
            return np.zeros(len(episode), dtype=np.float64)
        values = self.speed_rewards(episode)
        for i in range(len(values) - 2, -1, -1):
            values[i] += self.speed_gamma * values[i + 1]
        return values

    def speed_mask(self, episode: Episode) -> np.ndarray:
        """Scheme A loss mask: 1.0 for successful episodes, 0.0 for failed episodes."""
        if not len(episode):
            raise ValueError("Cannot label an empty episode")
        fill = 1.0 if episode.is_success else 0.0
        return np.full(len(episode), fill, dtype=np.float32)

    def __call__(self, episode: Episode) -> dict[str, np.ndarray]:
        """Return per-frame dual targets and Scheme A speed loss mask."""
        success_targets = self.success_returns(episode).astype(np.float32)
        mask = self.speed_mask(episode)
        if episode.is_success:
            speed_values = self.speed_returns(episode)
            if self.normalize_speed:
                speed_values = (speed_values - self.speed_return_max) / (
                    self.speed_return_max - self.speed_return_min
                )
                if self.clip_speed:
                    speed_values = np.clip(speed_values, -1.0, 0.0)
                elif np.any((speed_values < -1.0) | (speed_values > 0.0)):
                    raise ValueError(
                        "Speed returns exceed configured normalization bounds"
                    )
            speed_targets = speed_values.astype(np.float32)
        else:
            # Finite placeholder in [-1, 0]; masked out of speed loss by speed_loss_mask=0.
            speed_targets = np.zeros(len(episode), dtype=np.float32)

        return {
            "target_values": speed_targets,
            "target_speed": speed_targets,
            "target_success": success_targets,
            "speed_loss_mask": mask,
        }
