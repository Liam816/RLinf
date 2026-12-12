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
