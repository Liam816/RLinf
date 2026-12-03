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
    ) -> None:
        import lz4.frame

        root = Path(dataset_path).expanduser()
        self.task_id = task_id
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
            self._parse_episode(i, label, joint_state_dim)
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
    def _parse_episode(index: int, label: dict[str, Any], dim: int) -> Episode:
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

        return Episode(
            joints("joint_state"), joints("act_joint_state"), bool(label["is_success"])
        )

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
