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

"""Inspect saved value predictions alongside synchronized camera views.

Run from the checkout with a trusted RLinf run directory containing
tensorboard/config.yaml, split.json and eval/step_<N>/test.npz:

    python -m examples.offline_rl.advantage_labeling.recap.process.serve_value_replay \
        --run-dir /path/to/run --step 4000 --port 18765

Place train.npz beside test.npz to enable both evaluation splits. Each file
contains the episode, frame, prediction and target arrays for its full split.
The first launch uses the configured episode loader and PyAV to prepare a
single H.264 clip per episode. The browser reads all views from the same
decoded frame. Subsequent launches reuse the clips unless --refresh is set.
RECAP runs use the training reward scale and the lookahead from
recap_compute_advantages.yaml unless --advantage-lookahead-step is supplied.
The server binds to loopback for local access or SSH port forwarding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

from rlinf.algorithms.offline.process.recap import ReCapAdvantage
from rlinf.data.datasets.recap.episodes import Episode
from rlinf.data.datasets.recap.targets import ReCapTarget
from rlinf.utils.logging import get_logger

CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
ASSETS = Path(__file__).with_name("value_replay")
ADVANTAGE_CONFIG = (
    Path(__file__).resolve().parents[3] / "config" / "recap_compute_advantages.yaml"
)


def read_predictions(path: Path, split: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate split membership and restore the exact source frame order."""
    with np.load(path, allow_pickle=False) as saved:
        episodes, frames, predicted, target = (
            saved[key] for key in ("episode", "frame", "prediction", "target")
        )
    for column in (episodes, frames, predicted, target):
        if column.shape != (split["frames"],) or not np.isfinite(column).all():
            raise ValueError(
                f"Expected {split['frames']} finite entries per column in {path}"
            )
    if episodes.dtype.kind not in "iu" or frames.dtype.kind not in "iu":
        raise ValueError("Expected integer episode and frame IDs")
    expected = split["episode_ids"]
    if not expected or sorted(expected) != np.unique(episodes).tolist():
        raise ValueError(f"Episode IDs in {path} disagree with the {path.stem} split")

    records = []
    for episode in expected:
        indices = np.flatnonzero(episodes == episode)
        indices = indices[np.argsort(frames[indices])]
        if not np.array_equal(frames[indices], np.arange(indices.size)):
            raise ValueError(
                f"Expected unique consecutive frames from zero for episode {episode}"
            )
        error = np.abs(predicted[indices] - target[indices])
        records.append(
            {
                "id": episode,
                "prediction": predicted[indices].tolist(),
                "target": target[indices].tolist(),
                "mae": float(error.mean()),
                "peak": int(error.argmax()),
            }
        )
    return records


def encode_views(
    frames: Iterator[dict[str, np.ndarray]],
    cameras: tuple[str, ...],
    destination: Path,
    fps: int,
    count: int,
) -> None:
    """Pack three equal-sized RGB views into one seekable, constant-rate video."""
    import av

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        temp = Path(tmp) / "clip.mp4"
        with av.open(str(temp), "w", options={"movflags": "+faststart"}) as output:
            stream = output.add_stream("libx264", rate=fps)
            stream.pix_fmt = "yuv420p"
            stream.thread_count = 4
            stream.options = {
                "crf": "18",
                "preset": "veryfast",
                "g": str(max(1, fps // 2)),
                "bf": "0",
            }
            for i, views in zip(range(count), frames, strict=True):
                images = [views[camera] for camera in cameras]
                if i == 0:
                    shape = images[0].shape
                    stream.height, stream.width = shape[0], shape[1] * len(cameras)
                if any(
                    image.shape != shape or image.dtype != np.uint8 for image in images
                ):
                    raise ValueError(
                        f"Expected matching uint8 camera views at frame {i}"
                    )
                frame = av.VideoFrame.from_ndarray(
                    np.concatenate(images, axis=1), format="rgb24"
                )
                frame.pts = i
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        temp.replace(destination)


def replay_advantage(
    cfg: DictConfig, target: ReCapTarget, lookahead_step: int | None
) -> ReCapAdvantage:
    """Use the training reward scale and the offline labelling defaults."""
    defaults = OmegaConf.load(ADVANTAGE_CONFIG)
    if lookahead_step is None:
        lookahead_step = cfg.data.get(
            "advantage_lookahead_step", defaults.data.advantage_lookahead_step
        )
    return ReCapAdvantage(
        lookahead_step=lookahead_step,
        gamma=target.gamma,
        return_min=target.return_min if target.normalize else None,
        return_max=target.return_max,
        discount_next_value=OmegaConf.select(
            cfg,
            "advantage.discount_next_value",
            default=defaults.advantage.discount_next_value,
        ),
    )


def score_episode(
    record: dict[str, Any], episode: Episode, target: ReCapTarget, score: ReCapAdvantage
) -> list[float]:
    """Check the target against the saved GT before using the episode rewards."""
    if not np.allclose(target(episode), record["target"], rtol=1e-6, atol=1e-7):
        raise ValueError(
            f"Episode {record['id']}: saved targets disagree with the RECAP training config"
        )
    values = np.asarray(record["prediction"], dtype=np.float64)
    returns, rewards = target.returns(episode), target.rewards(episode)
    return [
        score(values, returns, rewards, index=i, episode_end=len(episode)).advantage
        for i in range(len(episode))
    ]


def prepare_replay(
    run: Path,
    step: int | None,
    cameras: tuple[str, ...],
    fps: int | None,
    refresh: bool,
    advantage_lookahead_step: int | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[int, Path]]:
    """Read the training configuration and cache video only for scored episodes."""
    from hydra.utils import instantiate

    cfg = OmegaConf.load(run / "tensorboard" / "config.yaml")
    splits = json.loads((run / "split.json").read_text())
    if step is None:
        steps = [
            int(p.parent.name[5:])
            for p in run.glob("eval/step_*/test.npz")
            if p.parent.name[5:].isdigit()
        ]
        if not steps:
            raise FileNotFoundError(f"No eval/step_*/test.npz found in {run}")
        step = max(steps)
    folder = run / "eval" / f"step_{step}"
    available = ["test"]
    if (folder / "train.npz").is_file():
        available.append("train")
        if set(splits["train"]["episode_ids"]).intersection(
            splits["test"]["episode_ids"]
        ):
            raise ValueError("Train and test episode IDs must be disjoint")
    source_path = cfg.data.train_data_paths[0].dataset_path
    loader = instantiate(cfg.data.loader, dataset_path=source_path)
    rate = fps if fps is not None else getattr(loader, "fps", None)
    if not isinstance(rate, int) or rate <= 0:
        raise ValueError(
            f"Expected a positive integer frame rate, got {rate}. Set --fps."
        )
    if len(set(cameras)) != 3:
        raise ValueError("Select three distinct camera keys")
    key = json.dumps(
        [
            source_path,
            OmegaConf.to_container(cfg.data.loader, resolve=True),
            cameras,
            rate,
        ],
        sort_keys=True,
    )
    cache = folder / "replay_media" / hashlib.sha256(key.encode()).hexdigest()[:16]
    target = instantiate(cfg.data.get("target"))
    score = (
        replay_advantage(cfg, target, advantage_lookahead_step)
        if isinstance(target, ReCapTarget)
        else None
    )
    model = cfg.actor.model
    model_path = model.get("qwen3_vl_path") or model.get("model_path")
    videos = {}
    manifests = {}
    for name in available:
        split = splits[name]
        records = read_predictions(folder / f"{name}.npz", split)
        for record in records:
            episode = record["id"]
            count = len(record["prediction"])
            if (
                not 0 <= episode < len(loader.episodes)
                or len(loader.episodes[episode]) != count
            ):
                raise ValueError(
                    f"Episode {episode}: expected {count} source frames in {source_path}"
                )
            if score is not None:
                record["advantage"] = score_episode(
                    record, loader.episodes[episode], target, score
                )
            clip = cache / f"{episode}-{count}.mp4"
            if refresh or not clip.is_file():
                get_logger().info(f"Preparing episode {episode} ({count} frames)")
                encode_views(loader.iter_images(episode), cameras, clip, rate, count)
            videos[episode] = clip

        manifests[name] = {
            "split": name,
            "available_splits": available,
            "experiment": cfg.runner.logger.experiment_name,
            "model": Path(model_path).name if model_path else model.model_type,
            "step": step,
            "fps": rate,
            "cameras": cameras,
            "frames": split["frames"],
            "mae": sum(row["mae"] * len(row["prediction"]) for row in records)
            / split["frames"],
            "advantage": asdict(score) if score is not None else None,
            "episodes": records,
        }
    return manifests, videos


def create_app(manifests: dict[str, dict[str, Any]], videos: dict[int, Path]) -> Any:
    """Serve just the viewer assets, saved predictions and allowlisted clips."""
    from starlette.applications import Starlette
    from starlette.exceptions import HTTPException
    from starlette.responses import FileResponse, JSONResponse
    from starlette.routing import Mount, Route
    from starlette.staticfiles import StaticFiles

    async def index(request):
        return FileResponse(
            ASSETS / "index.html", headers={"Cache-Control": "no-cache"}
        )

    async def data(request):
        name = request.query_params.get("split", "test")
        if name not in manifests:
            raise HTTPException(404, "Evaluation split unavailable")
        return JSONResponse(manifests[name], headers={"Cache-Control": "no-store"})

    async def video(request):
        clip = videos.get(request.path_params["episode"])
        if clip is None:
            raise HTTPException(404)
        return FileResponse(
            clip, media_type="video/mp4", headers={"Cache-Control": "private, no-cache"}
        )

    return Starlette(
        routes=[
            Route("/", index),
            Route("/api/replay", data),
            Route("/media/{episode:int}.mp4", video),
            Mount("/assets", StaticFiles(directory=ASSETS)),
        ]
    )


def main() -> None:
    """Prepare browser playback, then start the local HTTP server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument(
        "--step", type=int, help="Default: most recent step with test predictions"
    )
    parser.add_argument(
        "--cameras", nargs=3, default=CAMERAS, metavar=("TOP", "LEFT", "RIGHT")
    )
    parser.add_argument(
        "--fps", type=int, help="Frame rate for loaders without an fps attribute"
    )
    parser.add_argument(
        "--advantage-lookahead-step",
        type=int,
        help="Override the RECAP advantage horizon in frames",
    )
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument(
        "--refresh", action="store_true", help="Regenerate cached clips"
    )
    parser.add_argument(
        "--prepare-only", action="store_true", help="Cache the videos and exit"
    )
    args = parser.parse_args()

    manifests, videos = prepare_replay(
        args.run_dir.resolve(),
        args.step,
        tuple(args.cameras),
        args.fps,
        args.refresh,
        args.advantage_lookahead_step,
    )
    if not args.prepare_only:
        import uvicorn

        uvicorn.run(
            create_app(manifests, videos),
            host="127.0.0.1",
            port=args.port,
            access_log=False,
        )


if __name__ == "__main__":
    main()
