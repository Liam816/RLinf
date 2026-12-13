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

"""N-step RECAP scores for offline labelling and replay."""

from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np


class ReCapStep(NamedTuple):
    """Continuous score and its terms for one source frame."""

    advantage: float
    value_next: float
    reward_sum: float
    reward_sum_raw: float
    num_valid_rewards: int


class DualReCapStep(NamedTuple):
    """Decoupled speed and success N-step advantages for one source frame."""

    speed_advantage: float
    success_advantage: float
    speed_value_next: float
    success_value_next: float
    speed_reward_sum: float
    speed_reward_sum_raw: float
    num_valid_rewards: int


@dataclass(frozen=True)
class ReCapAdvantage:
    """Score a window of rewards against two predictions in the same value scale."""

    lookahead_step: int
    gamma: float
    return_min: float | None
    return_max: float
    discount_next_value: bool = True

    def __post_init__(self) -> None:
        if self.lookahead_step < 1:
            raise ValueError(
                f"Expected a positive lookahead, got {self.lookahead_step}"
            )

    @cached_property
    def _gamma_powers(self) -> np.ndarray:
        return np.array(
            [self.gamma**i for i in range(self.lookahead_step)], dtype=np.float64
        )

    def __call__(
        self,
        values: np.ndarray,
        returns: np.ndarray,
        rewards: np.ndarray,
        *,
        index: int,
        episode_end: int,
    ) -> ReCapStep:
        """Use local indices and an exclusive episode end, even for a partial shard."""
        next_index = index + self.lookahead_step
        count = min(self.lookahead_step, episode_end - index)
        if count <= 0:
            raise ValueError(f"Expected frame {index} before episode end {episode_end}")
        terminal = next_index >= episode_end
        if not terminal and next_index >= len(values):
            raise RuntimeError(
                f"Expected a prediction at index {next_index}, got {len(values)} values"
            )
        next_value = 0.0 if terminal else float(values[next_index])
        if abs(self.gamma - 1.0) < 1e-8:
            raw = float(returns[index])
            if not terminal:
                raw -= float(returns[next_index])
        else:
            window = rewards[index : index + count]
            if len(window) != count or not np.isfinite(window).all():
                raise ValueError(f"Expected {count} finite rewards at index {index}")
            raw = float(np.sum(self._gamma_powers[:count] * window))

        reward_sum = raw
        if self.return_min is not None:
            span = self.return_max - self.return_min
            reward_sum = (raw - self.return_min) / span - 1.0 if span > 0 else -0.5
        discount = self.gamma**count if self.discount_next_value else 1.0
        advantage = reward_sum + discount * next_value - float(values[index])
        return ReCapStep(advantage, next_value, reward_sum, raw, count)


@dataclass(frozen=True)
class DualReCapAdvantage:
    """Decoupled N-step advantage estimator for dual-head (V_speed, V_succ) critics.

    - ``success_advantage`` (gamma_succ = 1.0):
        ``V_succ(o_{t+N}) - V_succ(o_t)`` before episode end, and
        ``I(is_success) - V_succ(o_t)`` once the lookahead reaches episode end.
    - ``speed_advantage``:
        ``r_speed_window + gamma^k * V_speed_next - V_speed(o_t)``.
        * Before episode end (both success & failure): ``k = N``,
          ``V_speed_next = V_speed(o_{t+N})``, so fast transitions inside failed
          episodes receive positive speed advantage rather than collapsing to -1.
        * At terminal window of a successful episode: absorbs at ``V_speed_next = 0.0``
          with terminal reward ``success_reward`` on the last frame.
        * At truncated tail of a failed episode: transitions ``index -> episode_end - 1``
          incur step cost and bootstrap from ``V_speed(o_{episode_end - 1})``.
    """

    lookahead_step: int
    speed_gamma: float = 1.0
    step_reward: float = -1.0
    success_reward: float = 0.0
    speed_return_min: float | None = None
    speed_return_max: float = 0.0
    discount_next_value: bool = True

    def __post_init__(self) -> None:
        if self.lookahead_step < 1:
            raise ValueError(
                f"Expected a positive lookahead, got {self.lookahead_step}"
            )
        if not 0 <= self.speed_gamma <= 1:
            raise ValueError("speed_gamma must be in [0, 1]")
        if self.speed_return_min is not None and not (
            self.speed_return_min < self.speed_return_max
        ):
            raise ValueError("Expected speed_return_min < speed_return_max")

    @cached_property
    def _gamma_powers(self) -> np.ndarray:
        return np.array(
            [self.speed_gamma**i for i in range(self.lookahead_step)],
            dtype=np.float64,
        )

    def _normalize_speed_reward_sum(self, raw: float) -> float:
        if self.speed_return_min is None:
            return raw
        span = self.speed_return_max - self.speed_return_min
        return raw / span

    def __call__(
        self,
        speed_values: np.ndarray,
        success_values: np.ndarray,
        *,
        is_success: bool,
        index: int,
        episode_end: int,
    ) -> DualReCapStep:
        """Compute decoupled speed and success N-step advantages for frame ``index``."""
        count = min(self.lookahead_step, episode_end - index)
        if count <= 0:
            raise ValueError(f"Expected frame {index} before episode end {episode_end}")
        if index >= len(speed_values) or index >= len(success_values):
            raise RuntimeError(f"Missing prediction at index {index}")

        next_index = index + self.lookahead_step
        terminal = next_index >= episode_end
        if not terminal and (
            next_index >= len(speed_values) or next_index >= len(success_values)
        ):
            raise RuntimeError(
                f"Expected predictions at index {next_index}, got "
                f"speed={len(speed_values)}, success={len(success_values)}"
            )

        # Success head advantage (undiscounted, pure probability delta).
        next_success = (
            (1.0 if is_success else 0.0) if terminal else float(success_values[next_index])
        )
        success_advantage = next_success - float(success_values[index])

        # Speed head advantage (time-to-completion delta, uncorrupted by failure).
        if not terminal:
            raw_speed = float(np.sum(self._gamma_powers[:count]) * self.step_reward)
            next_speed = float(speed_values[next_index])
            bootstrap_steps = count
        elif is_success:
            # Last frame (episode_end - 1) has reward success_reward; preceding steps cost step_reward.
            window = np.full(count, self.step_reward, dtype=np.float64)
            window[-1] = self.success_reward
            raw_speed = float(np.sum(self._gamma_powers[:count] * window))
            next_speed = 0.0
            bootstrap_steps = count
        else:
            # Truncated failure tail: count - 1 transitions reach last observed frame (episode_end - 1).
            last_index = episode_end - 1
            if last_index >= len(speed_values):
                raise RuntimeError(
                    f"Expected speed prediction at terminal index {last_index}, "
                    f"got {len(speed_values)}"
                )
            transitions = last_index - index
            raw_speed = (
                float(np.sum(self._gamma_powers[:transitions]) * self.step_reward)
                if transitions > 0
                else 0.0
            )
            next_speed = float(speed_values[last_index])
            bootstrap_steps = transitions

        speed_reward_sum = self._normalize_speed_reward_sum(raw_speed)
        discount = (
            self.speed_gamma**bootstrap_steps if self.discount_next_value else 1.0
        )
        speed_advantage = (
            speed_reward_sum + discount * next_speed - float(speed_values[index])
        )
        return DualReCapStep(
            speed_advantage=speed_advantage,
            success_advantage=success_advantage,
            speed_value_next=next_speed,
            success_value_next=next_success,
            speed_reward_sum=speed_reward_sum,
            speed_reward_sum_raw=raw_speed,
            num_valid_rewards=count,
        )
