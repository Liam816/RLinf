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

"""Adapter for trusted Atom dual-arm KVDB demonstrations."""

from __future__ import annotations

import json
import pickle
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from rlinf.data.storage.kvdb import BoundedKVDBValue, decode_kvdb_video_frame, scan_kvdb

from .episodes import Episode, EpisodeDataLoader

_CAMERAS = {
    "top": "base_0_rgb",
    "left_wrist": "left_wrist_0_rgb",
    "right_wrist": "right_wrist_0_rgb",
}


class AtomKVDBLoader(EpisodeDataLoader):
    """Read compact Atom labels once and decode three synchronized RGB views lazily."""

    def __init__(
        self,
        dataset_path: str,
        joint_state_dim: int,
        task_id: int,
        expected_episodes: int | None = None,
        expected_frames: int | None = None,
        expected_successes: int | None = None,
        override_is_success: bool | None = None,
    ) -> None:
        import lz4.frame

        root = Path(dataset_path).expanduser()
        self.root = root
        self.task_id = task_id
        self.override_is_success = (
            bool(override_is_success) if override_is_success is not None else None
        )
        meta = json.loads((root / "conversion_meta.json").read_text())
        if not meta["episode_labels"]["is_success"]["source_column_present"]:
            raise ValueError("Atom KVDB requires explicit success labels")
        self.fps = int(meta["fps"])
        if self.fps <= 0:
            raise ValueError("Invalid KVDB video frame rate")
        self.video_path = root / "data.kvdb"
        self._stream: BinaryIO | None = None
        self.index = scan_kvdb(self.video_path)
        with lz4.frame.open(root / "label.pkl", "rb") as stream:
            labels = pickle.load(stream)  # noqa: S301 - trusted local demonstrations
        self._episodes = tuple(
            self._parse_episode(
                i, label, joint_state_dim, override_is_success=self.override_is_success
            )
            for i, label in enumerate(labels)
        )
        counts = {
            "episodes": (len(self.episodes), expected_episodes),
            "frames": (sum(map(len, self.episodes)), expected_frames),
            "successes": (sum(e.is_success for e in self.episodes), expected_successes),
        }
        for name, (actual, expected) in counts.items():
            if expected is not None and actual != expected:
                raise ValueError(f"KVDB {name}: expected {expected}, got {actual}")
        expected_keys = {
            f"{camera}/{i:04d}" for camera in _CAMERAS for i in range(len(labels))
        }
        if self.index.keys() != expected_keys:
            raise ValueError("Video keys do not match the Atom episodes and cameras")

    @staticmethod
    def _parse_episode(
        index: int,
        label: dict[str, Any],
        dim: int,
        *,
        override_is_success: bool | None = None,
    ) -> Episode:
        poses = label["pose"]
        indices = [int(v.as_py() if hasattr(v, "as_py") else v) for v in label["index"]]
        if not poses or indices != list(range(len(poses))):
            raise ValueError(f"Non-contiguous frame indices in episode {index}")
        if not isinstance(label["is_success"], (bool, np.bool_)):
            raise ValueError(f"Missing boolean success in episode {index}")

        def joints(key: str) -> np.ndarray:
            vectors = np.asarray([pose[key] for pose in poses], dtype=np.float32)
            if vectors.shape != (len(poses), dim) or not np.isfinite(vectors).all():
                raise ValueError(f"Invalid {key} in episode {index}")
            return vectors

        is_success = (
            bool(override_is_success)
            if override_is_success is not None
            else bool(label["is_success"])
        )
        return Episode(joints("joint_state"), joints("act_joint_state"), is_success)

    def load_grasp_fail_intervals(
        self,
        *,
        source_key: str = "state",
        filename: str = "extra_annotations.json",
    ) -> dict[int, list[tuple[int, int]]]:
        """Load per-episode 0-based inclusive failed-grasp intervals from extra_annotations."""
        path = self.root / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Expected extra annotations file for grasp-fail truncation: {path}"
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        binding = payload.get("binding") or {}
        if (
            "episode_count" in binding
            and int(binding["episode_count"]) != len(self.episodes)
        ):
            raise ValueError(
                f"{path}: binding episode_count ({binding['episode_count']}) "
                f"does not match loader episodes ({len(self.episodes)})"
            )
        raw_episodes = payload.get("episodes")
        if not isinstance(raw_episodes, list):
            raise ValueError(f"{path}: expected 'episodes' list")

        intervals_by_ep: dict[int, list[tuple[int, int]]] = {}
        for entry in raw_episodes:
            ep_idx = int(entry["episode_index"])
            if not 0 <= ep_idx < len(self.episodes):
                raise IndexError(
                    f"{path}: episode_index {ep_idx} out of range [0, {len(self.episodes)})"
                )
            if ep_idx in intervals_by_ep:
                raise ValueError(f"{path}: duplicate episode_index {ep_idx}")
            ep_len = len(self.episodes[ep_idx])
            if "num_frames" in entry and int(entry["num_frames"]) != ep_len:
                raise ValueError(
                    f"{path}: episode {ep_idx} num_frames ({entry['num_frames']}) "
                    f"does not match label length ({ep_len})"
                )

            annotations = entry.get("annotations")
            if isinstance(annotations, dict) and "grasp_fail_intervals" in annotations:
                raw_gfi = annotations["grasp_fail_intervals"]
            else:
                raw_gfi = entry.get("grasp_fail_intervals")

            if raw_gfi is None:
                raw_list = []
            elif isinstance(raw_gfi, dict):
                if source_key not in raw_gfi:
                    raise KeyError(
                        f"{path}: episode {ep_idx} grasp_fail_intervals missing "
                        f"source_key '{source_key}' (available: {sorted(raw_gfi)})"
                    )
                raw_list = raw_gfi[source_key] or []
            elif isinstance(raw_gfi, list):
                raw_list = raw_gfi
            else:
                raise ValueError(
                    f"{path}: invalid grasp_fail_intervals format for episode {ep_idx}"
                )

            parsed: list[tuple[int, int]] = []
            for iv in raw_list:
                if not isinstance(iv, (list, tuple)) or len(iv) < 2:
                    raise ValueError(
                        f"{path}: invalid interval {iv!r} in episode {ep_idx}"
                    )
                start, end = int(iv[0]), int(iv[-1])
                if not (0 <= start <= end < ep_len):
                    raise ValueError(
                        f"{path}: interval [{start}, {end}] out of bounds for "
                        f"episode {ep_idx} (len={ep_len})"
                    )
                parsed.append((start, end))
            intervals_by_ep[ep_idx] = parsed

        if len(intervals_by_ep) != len(self.episodes):
            raise ValueError(
                f"{path}: annotated {len(intervals_by_ep)} episodes, "
                f"expected {len(self.episodes)}"
            )
        return intervals_by_ep

    @property
    def episodes(self) -> tuple[Episode, ...]:
        """Return trajectories in source order."""
        return self._episodes

    def __getstate__(self) -> dict[str, Any]:
        # A spawned worker must open its own handle. The decoder uses pread.
        return {**vars(self), "_stream": None}

    def read_frame(self, episode_index: int, frame_index: int) -> dict[str, Any]:
        """Decode raw views and preserve the unpadded state and action for other models."""
        if self._stream is None:
            self._stream = self.video_path.open("rb")
        episode = self.episodes[episode_index]
        images = {
            key: decode_kvdb_video_frame(
                self._stream.fileno(),
                self.index[f"{camera}/{episode_index:04d}"],
                frame_index,
                self.fps,
            )
            for camera, key in _CAMERAS.items()
        }
        return {
            "images": images,
            "image_masks": dict.fromkeys(images, True),
            "state": episode.states[frame_index].copy(),
            "actions": episode.actions[frame_index].copy(),
            "task_id": self.task_id,
        }

    def iter_images(self, episode_index: int) -> Iterator[dict[str, np.ndarray]]:
        """Decode each video once and reject frames out of sync with the labels."""
        import av

        with ExitStack() as stack:
            source = stack.enter_context(self.video_path.open("rb"))
            decoders = {}
            for camera, name in _CAMERAS.items():
                ref = self.index[f"{camera}/{episode_index:04d}"]
                view = stack.enter_context(BoundedKVDBValue(source.fileno(), ref))
                container = stack.enter_context(av.open(view, format="mp4"))
                container.streams.video[0].codec_context.thread_count = 1
                decoders[name] = container.decode(video=0)

            for index, frames in enumerate(zip(*decoders.values(), strict=True)):
                images = {}
                for name, frame in zip(decoders, frames, strict=True):
                    if frame.pts is None or abs(frame.time * self.fps - index) >= 0.5:
                        raise ValueError(
                            f"Episode {episode_index}, {name}: expected frame {index} "
                            f"at {self.fps} fps, got timestamp {frame.time}"
                        )
                    images[name] = frame.to_ndarray(format="rgb24")
                yield images
