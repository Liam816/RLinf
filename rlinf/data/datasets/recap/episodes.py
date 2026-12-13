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
import logging
from abc import ABC, abstractmethod
from bisect import bisect_right
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch.utils.data import ConcatDataset, DataLoader, Dataset, DistributedSampler

logger = logging.getLogger(__name__)

_PER_ENTRY_LOADER_KEYS = (
    "expected_episodes",
    "expected_frames",
    "expected_successes",
    "override_is_success",
    "task_id",
)
_PER_ENTRY_MULTI_KEYS = (
    *_PER_ENTRY_LOADER_KEYS,
    "name",
    "max_train_episodes",
    "train_count",
    "eval_remaining",
    "truncate_after_first_grasp_fail",
    "grasp_fail_post_frames",
    "grasp_fail_interval_source",
)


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

    def load_grasp_fail_intervals(
        self,
        *,
        source_key: str = "state",
        filename: str = "extra_annotations.json",
    ) -> dict[int, list[tuple[int, int]]]:
        """Optional hook for loaders exposing per-episode failed-grasp intervals."""
        raise NotImplementedError(
            f"{type(self).__name__} does not implement load_grasp_fail_intervals"
        )

    def iter_images(self, episode_index: int) -> Iterator[dict[str, np.ndarray]]:
        """Stream RGB views in frame order for offline replay and inspection."""
        for index in range(len(self.episodes[episode_index])):
            yield self.read_frame(episode_index, index)["images"]


class EpisodeTarget(ABC):
    """Strategy for computing scalar or multi-field VF/critic labels from a trajectory."""

    @abstractmethod
    def __call__(self, episode: Episode) -> np.ndarray | dict[str, np.ndarray]:
        """Return per-frame finite target array or dict of per-frame finite arrays."""


def compute_grasp_fail_frame_limits(
    loader: EpisodeDataLoader,
    episode_ids: Sequence[int],
    *,
    post_frames: int = 60,
    interval_source: str = "state",
) -> list[int | None]:
    """Compute per-episode frame counts retaining ``[0, first_fail_end + post_frames]``.

    Uses 0-based inclusive frame indexing: keeping frame ``0`` through
    ``grasp_fail_intervals[0][-1] + post_frames`` inclusive yields
    ``min(len(episode), grasp_fail_intervals[0][-1] + post_frames + 1)`` frames.
    Episodes without any ``grasp_fail_intervals`` keep all frames (``None``).
    """
    if post_frames < 0:
        raise ValueError(f"grasp_fail_post_frames must be >= 0, got {post_frames}")
    intervals_by_ep = loader.load_grasp_fail_intervals(source_key=interval_source)
    limits: list[int | None] = []
    for ep_id in episode_ids:
        intervals = intervals_by_ep.get(ep_id)
        if intervals:
            first_end = int(intervals[0][-1])
            ep_len = len(loader.episodes[ep_id])
            limits.append(min(ep_len, first_end + post_frames + 1))
        else:
            limits.append(None)
    return limits


class EpisodeDataset(Dataset):
    """Expose a whole-episode split as a map-style dataset for distributed SFT."""

    def __init__(
        self,
        loader: EpisodeDataLoader,
        target: EpisodeTarget,
        episode_ids: Sequence[int],
        frame_limits: Sequence[int | None] | None = None,
    ) -> None:
        self.loader = loader
        self.episode_ids = tuple(episode_ids)
        if not self.episode_ids or len(set(episode_ids)) != len(episode_ids):
            raise ValueError("Expected nonempty, unique episode IDs")
        if frame_limits is not None and len(frame_limits) != len(self.episode_ids):
            raise ValueError(
                f"frame_limits length ({len(frame_limits)}) must match "
                f"episode_ids length ({len(self.episode_ids)})"
            )
        self.offsets = [0]
        self.frame_counts: list[int] = []
        self.targets: list[np.ndarray | dict[str, np.ndarray]] = []
        expected_keys: tuple[str, ...] | None = None
        for pos, index in enumerate(self.episode_ids):
            if not 0 <= index < len(loader.episodes):
                raise IndexError(index)
            episode = loader.episodes[index]
            if not len(episode):
                raise ValueError(f"Invalid frame targets for episode {index}")
            limit = None if frame_limits is None else frame_limits[pos]
            if limit is None:
                used_len = len(episode)
            else:
                limit = int(limit)
                if limit <= 0:
                    raise ValueError(
                        f"frame_limit must be positive for episode {index}, got {limit}"
                    )
                used_len = min(len(episode), limit)

            raw_target = target(episode)
            if isinstance(raw_target, Mapping):
                if not raw_target:
                    raise ValueError(f"Invalid frame targets for episode {index}")
                keys = tuple(sorted(raw_target.keys()))
                if expected_keys is None:
                    expected_keys = keys
                elif keys != expected_keys:
                    raise ValueError(
                        f"Inconsistent target keys for episode {index}: "
                        f"expected {expected_keys}, got {keys}"
                    )
                frame_targets: dict[str, np.ndarray] = {}
                for key, arr in raw_target.items():
                    values = np.asarray(arr, dtype=np.float32)
                    if values.shape != (len(episode),) or not np.isfinite(values).all():
                        raise ValueError(
                            f"Invalid frame targets for episode {index} key '{key}'"
                        )
                    frame_targets[key] = values[:used_len]
                self.targets.append(frame_targets)
            else:
                if expected_keys is not None:
                    raise ValueError(
                        f"Inconsistent target structure for episode {index}"
                    )
                values = np.asarray(raw_target, dtype=np.float32)
                if values.shape != (len(episode),) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid frame targets for episode {index}")
                self.targets.append(values[:used_len])
            self.frame_counts.append(used_len)
            self.offsets.append(self.offsets[-1] + used_len)

    def __len__(self) -> int:
        return self.offsets[-1]

    def __getitem__(self, index: int) -> dict[str, Any]:
        if not 0 <= index < len(self):
            raise IndexError(index)
        pos = bisect_right(self.offsets, index) - 1
        episode_id = self.episode_ids[pos]
        frame = index - self.offsets[pos]
        item = {
            **self.loader.read_frame(episode_id, frame),
            "episode_index": episode_id,
            "frame_index": frame,
        }
        ep_target = self.targets[pos]
        if isinstance(ep_target, dict):
            for key, values in ep_target.items():
                item[key] = values[frame]
        else:
            item["target_values"] = ep_target[frame]
        return item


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


def _use_legacy_single_split(data: DictConfig) -> bool:
    if len(data.train_data_paths) != 1:
        return False
    if bool(data.get("enable_grasp_fail_truncation", False)):
        return False
    entry = data.train_data_paths[0]
    if any(entry.get(key) is not None for key in _PER_ENTRY_MULTI_KEYS):
        return False
    return data.get("train_count") is not None


def build_episode_dataloaders(
    cfg: DictConfig, rank: int, world_size: int
) -> tuple[DataLoader, list[tuple[str, DataLoader]], DictConfig]:
    """Instantiate one or more episode sources, targets, truncation rules, and collators."""
    data = cfg.data
    if not data.train_data_paths:
        raise ValueError("data.train_data_paths must contain at least one dataset")
    target = instantiate(data.target)

    def batches(dataset: Dataset, training: bool) -> DataLoader:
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

    # Preserve exact legacy single-dataset split behavior for existing configs.
    if _use_legacy_single_split(data):
        source = instantiate(
            data.loader, dataset_path=data.train_data_paths[0].dataset_path
        )
        train, test = split_episodes(source, target, data.train_count)
        if rank == 0:
            manifest = {
                name: {"episode_ids": ds.episode_ids, "frames": len(ds)}
                for name, ds in (("train", train), ("test", test))
            }
            path = Path(cfg.runner.logger.log_path) / "split.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(manifest, indent=2) + "\n")

        train_loader = batches(train, True)
        if not len(train_loader):
            raise ValueError("Training split is smaller than one distributed batch")
        return train_loader, [("test", batches(test, False))], data

    # Multi-dataset / per-dataset episode cap & grasp-fail truncation path.
    enable_grasp_fail_truncation = bool(
        data.get("enable_grasp_fail_truncation", False)
    )
    default_post_frames = int(data.get("grasp_fail_post_frames", 60))
    default_interval_source = str(data.get("grasp_fail_interval_source", "state"))

    train_datasets: list[EpisodeDataset] = []
    eval_datasets: list[tuple[str, EpisodeDataset]] = []
    manifest_entries: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for idx, entry in enumerate(data.train_data_paths):
        ds_path = entry.dataset_path
        ds_name = str(entry.get("name") or Path(ds_path).name)
        if ds_name in seen_names:
            ds_name = f"{ds_name}_{idx}"
        seen_names.add(ds_name)

        loader_overrides = {
            key: entry.get(key)
            for key in _PER_ENTRY_LOADER_KEYS
            if entry.get(key) is not None
        }
        source = instantiate(data.loader, dataset_path=ds_path, **loader_overrides)
        total_eps = len(source.episodes)

        max_train = entry.get("max_train_episodes", entry.get("train_count", None))
        if max_train is not None:
            max_train = int(max_train)
            if not 0 < max_train <= total_eps:
                raise ValueError(
                    f"Dataset '{ds_name}': max_train_episodes must be in "
                    f"[1, {total_eps}], got {max_train}"
                )
            train_ids = list(range(max_train))
            eval_remaining = bool(entry.get("eval_remaining", True))
            eval_ids = list(range(max_train, total_eps)) if eval_remaining else []
        else:
            train_ids = list(range(total_eps))
            eval_ids = []

        do_trunc = enable_grasp_fail_truncation and bool(
            entry.get("truncate_after_first_grasp_fail", False)
        )
        post_frames = int(entry.get("grasp_fail_post_frames", default_post_frames))
        interval_source = str(
            entry.get("grasp_fail_interval_source", default_interval_source)
        )
        if do_trunc:
            frame_limits = compute_grasp_fail_frame_limits(
                source,
                train_ids,
                post_frames=post_frames,
                interval_source=interval_source,
            )
        else:
            frame_limits = None

        train_ds = EpisodeDataset(
            source, target, train_ids, frame_limits=frame_limits
        )
        train_datasets.append(train_ds)

        eval_frames = 0
        if eval_ids:
            # Held-out evaluation splits always keep full untruncated episodes.
            eval_ds = EpisodeDataset(source, target, eval_ids, frame_limits=None)
            eval_datasets.append((ds_name, eval_ds))
            eval_frames = len(eval_ds)

        raw_train_frames = sum(len(source.episodes[i]) for i in train_ids)
        train_succ = sum(1 for i in train_ids if source.episodes[i].is_success)
        train_fail = len(train_ids) - train_succ
        manifest_entries.append(
            {
                "name": ds_name,
                "dataset_path": str(ds_path),
                "override_is_success": entry.get("override_is_success", None),
                "truncate_after_first_grasp_fail": do_trunc,
                "grasp_fail_post_frames": post_frames if do_trunc else None,
                "grasp_fail_interval_source": interval_source if do_trunc else None,
                "train": {
                    "episode_ids": list(train_ds.episode_ids),
                    "episodes": len(train_ds.episode_ids),
                    "frames": len(train_ds),
                    "raw_frames": raw_train_frames,
                    "success_episodes": train_succ,
                    "failure_episodes": train_fail,
                },
                "test": {
                    "episode_ids": eval_ids,
                    "episodes": len(eval_ids),
                    "frames": eval_frames,
                },
            }
        )
        if rank == 0:
            logger.info(
                "[EpisodeData] %s: train=%d/%d eps (%d frames, raw=%d, succ=%d, fail=%d, trunc=%s), eval=%d eps (%d frames)",
                ds_name,
                len(train_ids),
                total_eps,
                len(train_ds),
                raw_train_frames,
                train_succ,
                train_fail,
                f"on(+{post_frames})" if do_trunc else "off",
                len(eval_ids),
                eval_frames,
            )

    combined_train: Dataset = (
        train_datasets[0]
        if len(train_datasets) == 1
        else ConcatDataset(train_datasets)
    )

    if rank == 0:
        manifest = {
            "enable_grasp_fail_truncation": enable_grasp_fail_truncation,
            "datasets": manifest_entries,
            "train": {
                "episodes": sum(e["train"]["episodes"] for e in manifest_entries),
                "frames": sum(e["train"]["frames"] for e in manifest_entries),
                "raw_frames": sum(e["train"]["raw_frames"] for e in manifest_entries),
                "success_episodes": sum(
                    e["train"]["success_episodes"] for e in manifest_entries
                ),
                "failure_episodes": sum(
                    e["train"]["failure_episodes"] for e in manifest_entries
                ),
            },
            "test": {
                "episodes": sum(e["test"]["episodes"] for e in manifest_entries),
                "frames": sum(e["test"]["frames"] for e in manifest_entries),
            },
        }
        path = Path(cfg.runner.logger.log_path) / "split.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2) + "\n")

    train_loader = batches(combined_train, True)
    if not len(train_loader):
        raise ValueError("Training split is smaller than one distributed batch")
    eval_loaders = [(name, batches(ds, False)) for name, ds in eval_datasets]
    return train_loader, eval_loaders, data
