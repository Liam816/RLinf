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

"""Format-independent episode loading and frame-level supervision for offline RL."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset, DistributedSampler


@dataclass(frozen=True)
class Episode:
    """Compact labels in temporal order. Subclasses may add format-specific fields."""

    states: np.ndarray
    actions: np.ndarray
    is_success: bool

    def __len__(self) -> int:
        return len(self.states)


class EpisodeDataLoader(ABC):
    """Read a private dataset without assigning rewards or choosing a model."""

    @property
    @abstractmethod
    def episodes(self) -> Sequence[Episode]:
        """Return ordered metadata and low-dimensional signals, without video."""

    @abstractmethod
    def read_frame(self, episode_index: int, frame_index: int) -> dict[str, Any]:
        """Load one observation and its action on demand."""

    def iter_images(self, episode_index: int) -> Iterator[dict[str, np.ndarray]]:
        """Stream RGB views in frame order for offline replay and inspection."""
        for index in range(len(self.episodes[episode_index])):
            yield self.read_frame(episode_index, index)["images"]


class EpisodeTarget(ABC):
    """Strategy for computing scalar VF, critic or Q labels from a trajectory."""

    @abstractmethod
    def __call__(self, episode: Episode) -> np.ndarray:
        """Return one finite target per frame in the original order."""


class EpisodeDataset(Dataset):
    """Expose a whole-episode split as a map-style dataset for distributed SFT."""

    def __init__(
        self,
        loader: EpisodeDataLoader,
        target: EpisodeTarget,
        episode_ids: Sequence[int],
    ) -> None:
        self.loader = loader
        self.episode_ids = tuple(episode_ids)
        if not self.episode_ids or len(set(episode_ids)) != len(episode_ids):
            raise ValueError("Expected nonempty, unique episode IDs")
        self.offsets = [0]
        self.targets = []
        for index in self.episode_ids:
            if not 0 <= index < len(loader.episodes):
                raise IndexError(index)
            episode = loader.episodes[index]
            values = np.asarray(target(episode), dtype=np.float32)
            if (
                not len(episode)
                or values.shape != (len(episode),)
                or not np.isfinite(values).all()
            ):
                raise ValueError(f"Invalid frame targets for episode {index}")
            self.targets.append(values)
            self.offsets.append(self.offsets[-1] + len(episode))

    def __len__(self) -> int:
        return self.offsets[-1]

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        pos = bisect_right(self.offsets, index) - 1
        episode_id = self.episode_ids[pos]
        frame = index - self.offsets[pos]
        return {
            **self.loader.read_frame(episode_id, frame),
            "episode_index": episode_id,
            "frame_index": frame,
            "target_values": self.targets[pos][frame],
        }


def split_episodes(
    loader: EpisodeDataLoader, target: EpisodeTarget, train_count: int
) -> tuple[EpisodeDataset, EpisodeDataset]:
    """Hold out every episode after the first train_count in source order."""
    count = len(loader.episodes)
    if not 0 < train_count < count:
        raise ValueError(f"train_count must be between 1 and {count - 1}")
    return (
        EpisodeDataset(loader, target, range(train_count)),
        EpisodeDataset(loader, target, range(train_count, count)),
    )


class _BatchLoader(DataLoader):
    """Forward RLinf epoch updates to the distributed sampler."""

    def set_epoch(self, epoch: int) -> None:
        self.sampler.set_epoch(epoch)


def build_episode_dataloaders(
    cfg: DictConfig, rank: int, world_size: int
) -> tuple[DataLoader, list[tuple[str, DataLoader]], DictConfig]:
    """Instantiate the format, label strategy and model-specific collator independently."""
    data = cfg.data
    if len(data.train_data_paths) != 1:
        raise ValueError("An episode split requires one source dataset")
    source = instantiate(
        data.loader, dataset_path=data.train_data_paths[0].dataset_path
    )
    target = instantiate(data.target)
    train, test = split_episodes(source, target, data.train_count)
    if rank == 0:
        manifest = {
            name: {"episode_ids": ds.episode_ids, "frames": len(ds)}
            for name, ds in (("train", train), ("test", test))
        }
        path = Path(cfg.runner.logger.log_path) / "split.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2) + "\n")

    def batches(dataset: EpisodeDataset, training: bool) -> DataLoader:
        workers = data.train_num_workers if training else data.eval_num_workers
        kwargs = {}
        if workers:
            kwargs.update(
                persistent_workers=data.persistent_workers,
                prefetch_factor=data.prefetch_factor,
                multiprocessing_context=data.multiprocessing_context,
            )
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=training,
            seed=data.seed,
            drop_last=training,
        )
        return _BatchLoader(
            dataset,
            sampler=sampler,
            drop_last=training,
            batch_size=cfg.actor.micro_batch_size if training else data.eval_batch_size,
            collate_fn=instantiate(data.collator, train=training, _convert_="all"),
            num_workers=workers,
            pin_memory=data.pin_memory,
            **kwargs,
        )

    train_loader = batches(train, True)
    if not len(train_loader):
        raise ValueError("Training split is smaller than one distributed batch")
    return train_loader, [("test", batches(test, False))], data
