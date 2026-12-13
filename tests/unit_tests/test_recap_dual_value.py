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

"""Unit tests for decoupled dual-value (V_speed + V_succ) ReCap training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rlinf.algorithms.offline.process.recap import DualReCapAdvantage
from rlinf.data.datasets.recap.episodes import (
    Episode,
    EpisodeDataLoader,
    split_episodes,
)
from rlinf.data.datasets.recap.targets import DualReCapTarget, ReCapTarget
from rlinf.models.embodiment.value_model.recap.configuration import ValueCriticConfig
from rlinf.models.embodiment.value_model.recap.data_collator import VisionValueCollator
from rlinf.models.embodiment.value_model.recap.processing import ValueImageProcessor
from rlinf.models.embodiment.value_model.recap.qwen3_vl_critic import (
    Qwen3VLValueCriticModel,
)
from rlinf.workers.sft.fsdp_value_sft_worker import FSDPValueSftWorker


def _make_episode(steps: int, success: bool = True) -> Episode:
    return Episode(
        states=np.zeros((steps, 4), dtype=np.float32),
        actions=np.arange(steps, dtype=np.float32)[:, None],
        is_success=success,
    )


def _tiny_qwen3_vl_config():
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig

    return Qwen3VLConfig(
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 64,
            "num_position_embeddings": 64,
            "deepstack_visual_indexes": [],
        }
    )


def _make_tiny_obs(batch_size: int = 4) -> dict:
    return {
        "images": {
            "base_0_rgb": torch.randn(batch_size, 3, 32, 64),
            "left_wrist_0_rgb": torch.randn(batch_size, 3, 32, 64),
            "right_wrist_0_rgb": torch.randn(batch_size, 3, 32, 64),
        },
        "image_masks": {
            "base_0_rgb": torch.ones(batch_size, dtype=torch.bool),
            "left_wrist_0_rgb": torch.ones(batch_size, dtype=torch.bool),
            "right_wrist_0_rgb": torch.ones(batch_size, dtype=torch.bool),
        },
        "state": torch.randn(batch_size, 8),
        "task_id": torch.zeros(batch_size, dtype=torch.long),
    }


def test_dual_recap_target_success_and_failure_scheme_a():
    target = DualReCapTarget(
        step_reward=-1.0,
        success_reward=0.0,
        speed_gamma=1.0,
        normalize_speed=True,
        speed_return_min=-10.0,
        speed_return_max=0.0,
        clip_speed=False,
    )

    succ_ep = _make_episode(4, success=True)
    np.testing.assert_array_equal(target.success_rewards(succ_ep), [0, 0, 0, 1])
    np.testing.assert_array_equal(target.success_returns(succ_ep), [1, 1, 1, 1])
    np.testing.assert_array_equal(target.speed_rewards(succ_ep), [-1, -1, -1, 0])
    np.testing.assert_array_equal(target.speed_returns(succ_ep), [-3, -2, -1, 0])
    np.testing.assert_array_equal(target.speed_mask(succ_ep), [1, 1, 1, 1])

    out_succ = target(succ_ep)
    np.testing.assert_allclose(out_succ["target_speed"], [-0.3, -0.2, -0.1, 0.0])
    np.testing.assert_allclose(out_succ["target_values"], out_succ["target_speed"])
    np.testing.assert_array_equal(out_succ["target_success"], [1, 1, 1, 1])
    np.testing.assert_array_equal(out_succ["speed_loss_mask"], [1, 1, 1, 1])

    # Failed episode: speed target is finite 0.0 placeholder masked by speed_loss_mask=0.0.
    # Even a long timeout failure (> |speed_return_min|) must not raise bounds errors.
    fail_ep = _make_episode(50, success=False)
    np.testing.assert_array_equal(target.success_rewards(fail_ep), np.zeros(50))
    np.testing.assert_array_equal(target.success_returns(fail_ep), np.zeros(50))
    np.testing.assert_array_equal(target.speed_rewards(fail_ep), np.full(50, -1.0))
    np.testing.assert_array_equal(target.speed_mask(fail_ep), np.zeros(50))

    out_fail = target(fail_ep)
    assert np.isfinite(out_fail["target_speed"]).all()
    np.testing.assert_array_equal(out_fail["target_speed"], np.zeros(50))
    np.testing.assert_array_equal(out_fail["target_success"], np.zeros(50))
    np.testing.assert_array_equal(out_fail["speed_loss_mask"], np.zeros(50))

    # Out-of-bounds successful episode: raises when clip_speed=False, clips when True.
    long_succ = _make_episode(15, success=True)
    with pytest.raises(ValueError, match="bounds"):
        target(long_succ)

    clipped_target = DualReCapTarget(
        normalize_speed=True,
        speed_return_min=-10.0,
        speed_return_max=0.0,
        clip_speed=True,
    )
    out_clipped = clipped_target(long_succ)
    assert out_clipped["target_speed"][0] == pytest.approx(-1.0)
    assert out_clipped["target_speed"][-1] == pytest.approx(0.0)

    with pytest.raises(ValueError, match="empty"):
        target(_make_episode(0, True))
    with pytest.raises(ValueError, match="speed_return_min"):
        DualReCapTarget(normalize_speed=True, speed_return_min=0.0)
    with pytest.raises(ValueError, match="speed_gamma"):
        DualReCapTarget(speed_gamma=1.5, normalize_speed=False)


def test_dual_recap_episode_dataset_and_collator():
    processor = ValueImageProcessor(image_size=(32, 64), do_augment=False)

    class MixedMemoryLoader(EpisodeDataLoader):
        def __init__(self):
            self._eps = (
                _make_episode(3, success=True),
                _make_episode(2, success=False),
                _make_episode(2, success=True),
            )

        @property
        def episodes(self):
            return self._eps

        def read_frame(self, episode_index: int, frame_index: int):
            return {
                "images": {
                    k: np.zeros((32, 64, 3), dtype=np.uint8)
                    for k in processor.image_keys
                },
                "image_masks": dict.fromkeys(processor.image_keys, True),
                "state": self._eps[episode_index].states[frame_index].copy(),
                "actions": self._eps[episode_index].actions[frame_index].copy(),
                "task_id": 0,
            }

    loader = MixedMemoryLoader()
    dual_target = DualReCapTarget(normalize_speed=True, speed_return_min=-10.0)
    train_ds, test_ds = split_episodes(loader, dual_target, train_count=2)
    assert len(train_ds) == 5
    assert len(test_ds) == 2

    collate = VisionValueCollator(processor, state_width=8, train=False)
    batch = collate([train_ds[0], train_ds[2], train_ds[3], train_ds[4]])
    assert batch["target_speed"].shape == (4,)
    assert batch["target_success"].shape == (4,)
    assert batch["speed_loss_mask"].shape == (4,)
    np.testing.assert_allclose(batch["target_speed"].numpy(), [-0.2, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(batch["target_success"].numpy(), [1.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(batch["speed_loss_mask"].numpy(), [1.0, 1.0, 0.0, 0.0])

    # Backward compatibility: single-head ReCapTarget still returns scalar target_values only.
    single_train, _ = split_episodes(
        loader, ReCapTarget(normalize=True, return_min=-400.0), train_count=2
    )
    assert "target_values" in single_train[0]
    assert "target_success" not in single_train[0]


def test_dual_recap_advantage_preserves_fast_frames_in_failed_episodes():
    scorer = DualReCapAdvantage(
        lookahead_step=2,
        speed_gamma=1.0,
        step_reward=-1.0,
        success_reward=0.0,
        speed_return_min=-10.0,
        speed_return_max=0.0,
    )

    # 1) Perfect predictions on a successful episode => zero speed & success advantages everywhere.
    succ_ep = _make_episode(4, success=True)
    target = DualReCapTarget(normalize_speed=True, speed_return_min=-10.0)
    gt = target(succ_ep)
    for idx in range(4):
        step = scorer(
            gt["target_speed"],
            gt["target_success"],
            is_success=True,
            index=idx,
            episode_end=4,
        )
        assert step.speed_advantage == pytest.approx(0.0, abs=1e-6)
        assert step.success_advantage == pytest.approx(0.0, abs=1e-6)

    # 2) Failed episode:
    #    - Frame 0->2 makes 4 steps of visual progress in 2 actual steps (2x faster!)
    #      while success prob stays 0.8 -> 0.8.
    #    - Frame 2->4 stalls (0 visual progress) and drops object (V_succ: 0.8 -> 0.05).
    #    - Tail frames 4, 5 truncate without completing.
    speed_v = np.array([-0.8, -0.6, -0.4, -0.4, -0.4, -0.35], dtype=np.float64)
    succ_v = np.array([0.8, 0.8, 0.8, 0.4, 0.05, 0.02], dtype=np.float64)

    fast_step = scorer(speed_v, succ_v, is_success=False, index=0, episode_end=6)
    assert fast_step.speed_advantage == pytest.approx(-0.2 + (-0.4) - (-0.8))
    assert fast_step.speed_advantage > 0.0  # Fast pre-failure frame is NOT suppressed!
    assert fast_step.success_advantage == pytest.approx(0.0)

    fail_step = scorer(speed_v, succ_v, is_success=False, index=2, episode_end=6)
    assert fail_step.speed_advantage == pytest.approx(-0.2)
    assert fail_step.success_advantage == pytest.approx(0.05 - 0.8)

    tail_step = scorer(speed_v, succ_v, is_success=False, index=4, episode_end=6)
    assert tail_step.speed_advantage == pytest.approx(-0.1 + (-0.35) - (-0.4))
    assert tail_step.success_advantage == pytest.approx(0.0 - 0.05)

    last_step = scorer(speed_v, succ_v, is_success=False, index=5, episode_end=6)
    assert last_step.speed_advantage == pytest.approx(0.0)
    assert last_step.success_advantage == pytest.approx(0.0 - 0.02)


def test_qwen3_vl_dual_head_model_scheme_a_mask_and_gradients():
    torch.manual_seed(0)
    vl_cfg = _tiny_qwen3_vl_config()
    cfg = ValueCriticConfig(
        backbone_type="qwen3_vl",
        precision="float32",
        fusion_dim=32,
        fusion_layers=2,
        fusion_heads=4,
        fusion_dropout=0.0,
        value_dropout=0.0,
        use_state=True,
        state_dim=4,
        state_hidden_dim=32,
        state_dropout=0.0,
        num_bins=21,
        v_min=-1.0,
        v_max=0.0,
        hl_sigma=1.0,
        dual_value_heads=True,
        success_num_bins=2,
        success_v_min=0.0,
        success_v_max=1.0,
        success_hl_sigma=0.0,
        speed_loss_weight=1.0,
        success_loss_weight=1.0,
    )
    model = Qwen3VLValueCriticModel(cfg, qwen3_vl_config=vl_cfg, load_pretrained=False)
    model.train()

    # Verify FSDP optimizer param-group naming convention ("value_head" in name -> value_lr).
    critic_names = [n for n, _ in model.named_parameters() if "value_head" in n]
    actor_names = [n for n, _ in model.named_parameters() if "value_head" not in n]
    assert any(n.startswith("value_head_fusion.") for n in critic_names)
    assert any(n.startswith("value_head.") for n in critic_names)
    assert any(n.startswith("value_head_success.") for n in critic_names)
    assert all(n.startswith("visual.") for n in actor_names)

    obs = _make_tiny_obs(batch_size=4)
    target_speed_a = torch.tensor([-0.8, -0.2, 0.0, 0.0])
    target_speed_b = torch.tensor([-0.8, -0.2, -0.95, -0.5])  # altered only on masked failed rows
    target_success = torch.tensor([1.0, 1.0, 0.0, 0.0])
    speed_mask = torch.tensor([1.0, 1.0, 0.0, 0.0])

    # Run A
    model.zero_grad(set_to_none=True)
    out_a = model(
        observation=obs,
        target_speed=target_speed_a,
        target_success=target_success,
        speed_loss_mask=speed_mask,
    )
    assert out_a.predicted_speed.shape == (4,)
    assert out_a.predicted_success.shape == (4,)
    assert (out_a.predicted_speed >= -1.0001).all() and (out_a.predicted_speed <= 0.0001).all()
    assert (out_a.predicted_success >= -0.0001).all() and (out_a.predicted_success <= 1.0001).all()
    assert out_a.speed_valid_fraction.item() == pytest.approx(0.5)
    assert out_a.loss.item() == pytest.approx(
        out_a.speed_loss.item() + out_a.success_loss.item(), rel=1e-5
    )
    out_a.loss.backward()
    grad_speed_a = model.value_head.value_proj.weight.grad.detach().clone()
    grad_succ_a = model.value_head_success.value_proj.weight.grad.detach().clone()
    assert grad_speed_a.abs().sum().item() > 0.0
    assert grad_succ_a.abs().sum().item() > 0.0

    # Run B: perturbing masked failure frames' speed target must NOT alter speed loss or grads!
    model.zero_grad(set_to_none=True)
    out_b = model(
        observation=obs,
        target_speed=target_speed_b,
        target_success=target_success,
        speed_loss_mask=speed_mask,
    )
    assert out_b.speed_loss.item() == pytest.approx(out_a.speed_loss.item(), abs=1e-6)
    assert out_b.loss.item() == pytest.approx(out_a.loss.item(), abs=1e-6)
    out_b.loss.backward()
    torch.testing.assert_close(
        model.value_head.value_proj.weight.grad, grad_speed_a, atol=1e-6, rtol=1e-6
    )

    # All-failure micro-batch: speed_loss == 0, finite zero grad on speed head (FSDP-safe),
    # while success head still receives valid non-zero gradients!
    model.zero_grad(set_to_none=True)
    out_all_fail = model(
        observation=obs,
        target_speed=torch.zeros(4),
        target_success=torch.zeros(4),
        speed_loss_mask=torch.zeros(4),
    )
    assert out_all_fail.speed_loss.item() == pytest.approx(0.0, abs=1e-7)
    assert out_all_fail.speed_valid_fraction.item() == pytest.approx(0.0)
    assert torch.isfinite(out_all_fail.loss)
    out_all_fail.loss.backward()
    assert model.value_head.value_proj.weight.grad is not None
    assert torch.all(model.value_head.value_proj.weight.grad == 0.0)
    assert model.value_head_success.value_proj.weight.grad.abs().sum().item() > 0.0

    # Inference mode (no targets).
    model.eval()
    pred_speed, pred_succ = model.predict_dual_values(obs)
    assert pred_speed.shape == (4,)
    assert pred_succ.shape == (4,)

    # Missing target_success during loss computation raises clearly.
    with pytest.raises(ValueError, match="target_success"):
        model(observation=obs, target_values=target_speed_a)

    # Single-head backward compatibility check.
    single_cfg = ValueCriticConfig(
        backbone_type="qwen3_vl",
        precision="float32",
        fusion_dim=32,
        fusion_layers=2,
        fusion_heads=4,
        use_state=True,
        state_dim=4,
        num_bins=21,
        dual_value_heads=False,
    )
    single_model = Qwen3VLValueCriticModel(
        single_cfg, qwen3_vl_config=vl_cfg, load_pretrained=False
    )
    assert single_model.value_head_success is None
    single_out = single_model(observation=obs, target_values=target_speed_a)
    assert single_out.loss is not None
    assert single_out.predicted_success is None


def test_dual_frame_metrics_and_step_metrics():
    # Rows: [episode, frame, speed_pred, speed_target, succ_pred, succ_target, speed_mask]
    rows = np.asarray(
        [
            [10, 0, -0.5, -1.0, 0.9, 1.0, 1.0],
            [10, 1, 0.0, 0.0, 0.95, 1.0, 1.0],
            [11, 0, -0.9, 0.0, 0.1, 0.0, 0.0],  # failed frame: masked out of speed metrics!
            [10, 0, -0.5, -1.0, 0.9, 1.0, 1.0],  # duplicate from DistributedSampler padding
        ],
        dtype=np.float64,
    )
    dedup, scores = FSDPValueSftWorker._dual_frame_metrics(rows, expected_count=3)
    assert len(dedup) == 3
    assert scores["episode_count"] == 2.0
    assert scores["frame_count"] == 3.0
    assert scores["speed_valid_frame_count"] == 2.0
    # Speed MAE only over episode 10 frames (|(-0.5)-(-1.0)| + |0-0|) / 2 = 0.25
    assert scores["speed_expected_value_mae"] == pytest.approx(0.25)
    assert scores["expected_value_mae"] == pytest.approx(0.25)
    assert scores["speed_value_spearman"] == pytest.approx(1.0)
    # Success metrics over all 3 frames: errors [-0.1, -0.05, +0.1]
    assert scores["success_acc"] == pytest.approx(1.0)
    assert scores["success_mae"] == pytest.approx((0.1 + 0.05 + 0.1) / 3.0)
    assert scores["success_rate_target"] == pytest.approx(2.0 / 3.0)

    # All-failure split produces finite zeros for speed metrics (no NaN).
    all_fail_rows = np.asarray([[11, 0, -0.9, 0.0, 0.1, 0.0, 0.0]], dtype=np.float64)
    _, fail_scores = FSDPValueSftWorker._dual_frame_metrics(all_fail_rows, expected_count=1)
    assert all(np.isfinite(v) for v in fail_scores.values())
    assert fail_scores["speed_valid_frame_count"] == 0.0

    # Verify _collect_step_metrics produces identical finite keys across mixed & all-fail batches.
    from rlinf.models.embodiment.value_model.recap.modeling_critic import CriticOutput

    dummy_out = CriticOutput(
        loss=torch.tensor(1.5),
        predicted_values=torch.tensor([-0.5, -0.1]),
        predicted_speed=torch.tensor([-0.5, -0.1]),
        predicted_success=torch.tensor([0.9, 0.2]),
        speed_loss=torch.tensor(1.0),
        success_loss=torch.tensor(0.5),
        speed_valid_fraction=torch.tensor(0.5),
        cat_acc_best=torch.tensor(0.5),
        cat_acc_neighbor=torch.tensor(1.0),
        mae=torch.tensor(0.05),
        success_acc=torch.tensor(1.0),
        success_mae=torch.tensor(0.15),
    )
    m_mixed = FSDPValueSftWorker._collect_step_metrics(
        dummy_out,
        torch.tensor([-0.4, 0.0]),
        {
            "target_speed": torch.tensor([-0.4, 0.0]),
            "target_success": torch.tensor([1.0, 0.0]),
            "speed_loss_mask": torch.tensor([1.0, 0.0]),
        },
        include_expected_mae=True,
    )
    m_all_fail = FSDPValueSftWorker._collect_step_metrics(
        dummy_out,
        torch.tensor([0.0, 0.0]),
        {
            "target_speed": torch.tensor([0.0, 0.0]),
            "target_success": torch.tensor([0.0, 0.0]),
            "speed_loss_mask": torch.tensor([0.0, 0.0]),
        },
        include_expected_mae=True,
    )
    assert set(m_mixed.keys()) == set(m_all_fail.keys())
    assert all(np.isfinite(v) for v in m_mixed.values())
    assert all(np.isfinite(v) for v in m_all_fail.values())


def test_dual_musa_hydra_config_loads_cleanly(monkeypatch):
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    repo_root = Path(__file__).resolve().parents[2]
    config_dir = repo_root / "examples/offline_rl/config"
    monkeypatch.setenv("REPO_PATH", str(repo_root))

    with initialize_config_dir(version_base="1.1", config_dir=str(config_dir)):
        single_cfg = compose(config_name="recap_scissors_qwen3_vl_value_sft_musa")
        dual_cfg = compose(config_name="recap_scissors_qwen3_vl_dual_value_sft_musa")

    assert dual_cfg.actor.model.dual_value_heads is True
    assert dual_cfg.actor.model.num_bins == 201
    assert dual_cfg.actor.model.success_num_bins == 2
    assert dual_cfg.actor.model.qwen3_vl_path == single_cfg.actor.model.qwen3_vl_path
    assert (
        dual_cfg.data.train_data_paths[0].dataset_path
        == single_cfg.data.train_data_paths[0].dataset_path
    )
    assert dual_cfg.data.train_count == single_cfg.data.train_count
    assert dual_cfg.data.loader.expected_episodes == single_cfg.data.loader.expected_episodes
    assert dual_cfg.data.loader.expected_frames == single_cfg.data.loader.expected_frames
    assert dual_cfg.data.loader.expected_successes == single_cfg.data.loader.expected_successes

    target = instantiate(dual_cfg.data.target)
    assert isinstance(target, DualReCapTarget)
    assert target.speed_return_min == -664.0
    assert target.speed_return_max == 0.0
    assert target.speed_gamma == 1.0


def test_grasp_fail_truncation_frame_limits_and_full_episode_targets():
    from rlinf.data.datasets.recap.episodes import (
        EpisodeDataset,
        compute_grasp_fail_frame_limits,
    )

    class AnnotatedLoader(EpisodeDataLoader):
        def __init__(self):
            # ep 0: failure, len=162, 1 interval [16, 41] => keep 0..101 (102 frames)
            # ep 1: failure, len=120, 2 intervals [[10, 30], [70, 90]] => first only: 0..90 (91 frames)
            # ep 2: failure, len=80, interval [15, 40] => 40+60+1=101 clamped to 80
            # ep 3: failure, len=90, no intervals => keep full 90
            # ep 4: success, len=200, interval [20, 40] => keep 0..100 (101 frames), targets from full len=200!
            self._eps = (
                _make_episode(162, success=False),
                _make_episode(120, success=False),
                _make_episode(80, success=False),
                _make_episode(90, success=False),
                _make_episode(200, success=True),
            )
            self._intervals = {
                0: [(16, 41)],
                1: [(10, 30), (70, 90)],
                2: [(15, 40)],
                3: [],
                4: [(20, 40)],
            }

        @property
        def episodes(self):
            return self._eps

        def load_grasp_fail_intervals(self, *, source_key="state", filename="extra_annotations.json"):
            return self._intervals

        def read_frame(self, episode_index: int, frame_index: int):
            return {
                "state": self._eps[episode_index].states[frame_index].copy(),
                "actions": self._eps[episode_index].actions[frame_index].copy(),
                "task_id": 0,
            }

    loader = AnnotatedLoader()
    limits = compute_grasp_fail_frame_limits(loader, [0, 1, 2, 3, 4], post_frames=60)
    assert limits == [102, 91, 80, None, 101]

    target = DualReCapTarget(normalize_speed=True, speed_return_min=-200.0)
    ds = EpisodeDataset(loader, target, [0, 1, 2, 3, 4], frame_limits=limits)
    assert ds.frame_counts == [102, 91, 80, 90, 101]
    assert len(ds) == 102 + 91 + 80 + 90 + 101

    # Last frame of ep 0 is frame_index == 41 + 60 == 101, masked out of speed loss.
    ep0_last = ds[101]
    assert ep0_last["episode_index"] == 0
    assert ep0_last["frame_index"] == 101
    assert ep0_last["target_success"] == pytest.approx(0.0)
    assert ep0_last["speed_loss_mask"] == pytest.approx(0.0)

    # Last frame of ep 1 uses first interval end 30 + 60 = 90 (ignores second interval [70, 90]).
    ep1_last = ds[102 + 91 - 1]
    assert ep1_last["episode_index"] == 1
    assert ep1_last["frame_index"] == 90

    # Successful ep 4 truncated at frame 100 retains full-episode target -(199 - 100) / 200 = -0.495 (NOT 0.0!).
    ep4_last = ds[len(ds) - 1]
    assert ep4_last["episode_index"] == 4
    assert ep4_last["frame_index"] == 100
    assert ep4_last["target_speed"] == pytest.approx(-99.0 / 200.0)
    assert ep4_last["target_success"] == pytest.approx(1.0)
    assert ep4_last["speed_loss_mask"] == pytest.approx(1.0)


def _dummy_multi_loader(
    dataset_path: str,
    *,
    joint_state_dim: int = 4,
    task_id: int = 0,
    expected_episodes: int | None = None,
    expected_frames: int | None = None,
    expected_successes: int | None = None,
    override_is_success: bool | None = None,
):
    import json

    root = Path(dataset_path)
    spec = json.loads((root / "spec.json").read_text())
    eps = tuple(
        _make_episode(
            ep["len"],
            success=(
                bool(override_is_success)
                if override_is_success is not None
                else bool(ep["is_success"])
            ),
        )
        for ep in spec["episodes"]
    )
    if expected_episodes is not None:
        assert len(eps) == expected_episodes
    if expected_frames is not None:
        assert sum(map(len, eps)) == expected_frames
    if expected_successes is not None:
        assert sum(e.is_success for e in eps) == expected_successes

    class _MemLoader(EpisodeDataLoader):
        def __init__(self):
            self.root = root
            self._eps = eps

        @property
        def episodes(self):
            return self._eps

        def load_grasp_fail_intervals(self, *, source_key="state", filename="extra_annotations.json"):
            from rlinf.data.datasets.recap.atom_kvdb import AtomKVDBLoader

            return AtomKVDBLoader.load_grasp_fail_intervals(
                self, source_key=source_key, filename=filename
            )

        def read_frame(self, episode_index: int, frame_index: int):
            return {
                "images": {
                    "base_0_rgb": np.zeros((32, 64, 3), dtype=np.uint8),
                    "left_wrist_0_rgb": np.zeros((32, 64, 3), dtype=np.uint8),
                    "right_wrist_0_rgb": np.zeros((32, 64, 3), dtype=np.uint8),
                },
                "image_masks": {
                    "base_0_rgb": True,
                    "left_wrist_0_rgb": True,
                    "right_wrist_0_rgb": True,
                },
                "state": self._eps[episode_index].states[frame_index].copy(),
                "actions": self._eps[episode_index].actions[frame_index].copy(),
                "task_id": task_id,
            }

    return _MemLoader()


def test_build_episode_dataloaders_multi_dataset_cap_and_truncation_switch(tmp_path):
    import json

    from omegaconf import OmegaConf

    from rlinf.data.datasets.recap.episodes import build_episode_dataloaders

    # Dataset A: 4 success eps (len 100 each => 400 frames), no cap, no truncation.
    ds_a = tmp_path / "ds_a"
    ds_a.mkdir()
    (ds_a / "spec.json").write_text(
        json.dumps({"episodes": [{"len": 100, "is_success": True} for _ in range(4)]})
    )

    # Dataset B: 5 failure eps (label.pkl says True, overridden to False), len=150 each.
    # Grasp fail interval [20, 40] => truncated to 0..100 (101 frames/ep).
    # max_train_episodes=3 => train gets eps 0,1,2 (3*101=303 frames); eval gets eps 3,4 untruncated (2*150=300 frames).
    ds_b = tmp_path / "ds_b"
    ds_b.mkdir()
    (ds_b / "spec.json").write_text(
        json.dumps({"episodes": [{"len": 150, "is_success": True} for _ in range(5)]})
    )
    (ds_b / "extra_annotations.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "binding": {"episode_count": 5},
                "episodes": [
                    {
                        "episode_index": i,
                        "num_frames": 150,
                        "annotations": {
                            "grasp_fail_intervals": {
                                "state": [[20, 40]],
                                "action": [[12, 40]],
                            }
                        },
                    }
                    for i in range(5)
                ],
            }
        )
    )

    def make_cfg(enable_trunc: bool, out_dir: Path):
        return OmegaConf.create(
            {
                "runner": {"logger": {"log_path": str(out_dir)}},
                "actor": {"micro_batch_size": 4},
                "data": {
                    "enable_grasp_fail_truncation": enable_trunc,
                    "grasp_fail_post_frames": 60,
                    "grasp_fail_interval_source": "state",
                    "train_data_paths": [
                        {
                            "name": "ds_a",
                            "dataset_path": str(ds_a),
                            "expected_episodes": 4,
                            "expected_frames": 400,
                            "expected_successes": 4,
                            "truncate_after_first_grasp_fail": False,
                            "max_train_episodes": None,
                        },
                        {
                            "name": "ds_b",
                            "dataset_path": str(ds_b),
                            "override_is_success": False,
                            "expected_episodes": 5,
                            "expected_frames": 750,
                            "expected_successes": 0,
                            "truncate_after_first_grasp_fail": True,
                            "grasp_fail_post_frames": 60,
                            "max_train_episodes": 3,
                            "eval_remaining": True,
                        },
                    ],
                    "loader": {
                        "_target_": f"{__name__}._dummy_multi_loader",
                        "joint_state_dim": 4,
                        "task_id": 0,
                    },
                    "target": {
                        "_target_": "rlinf.data.datasets.recap.targets.DualReCapTarget",
                        "normalize_speed": True,
                        "speed_return_min": -200.0,
                        "speed_return_max": 0.0,
                    },
                    "collator": {
                        "_target_": "rlinf.models.embodiment.value_model.recap.data_collator.VisionValueCollator",
                        "state_width": 8,
                        "image_processor": {
                            "_target_": "rlinf.models.embodiment.value_model.recap.processing.ValueImageProcessor",
                            "image_size": [32, 64],
                            "do_augment": False,
                        },
                    },
                    "train_num_workers": 0,
                    "eval_num_workers": 0,
                    "eval_batch_size": 4,
                    "pin_memory": False,
                    "seed": 42,
                },
            }
        )

    # 1) Switch ON: ds_b train truncated to 3*101=303 frames; total train=400+303=703; eval=[("ds_b", 300)].
    out_on = tmp_path / "run_on"
    train_loader, eval_loaders, _ = build_episode_dataloaders(
        make_cfg(True, out_on), rank=0, world_size=1
    )
    assert len(train_loader.dataset) == 400 + 303
    assert len(eval_loaders) == 1
    assert eval_loaders[0][0] == "ds_b"
    assert eval_loaders[0][1].dataset.episode_ids == (3, 4)
    assert len(eval_loaders[0][1].dataset) == 300  # eval split stays untruncated!
    manifest_on = json.loads((out_on / "split.json").read_text())
    assert manifest_on["train"]["episodes"] == 7
    assert manifest_on["train"]["success_episodes"] == 4
    assert manifest_on["train"]["failure_episodes"] == 3
    assert manifest_on["train"]["frames"] == 703
    assert manifest_on["datasets"][1]["truncate_after_first_grasp_fail"] is True
    assert manifest_on["datasets"][1]["test"]["episode_ids"] == [3, 4]

    # 2) Master switch OFF: truncation disabled globally => ds_b train keeps 3*150=450 frames!
    out_off = tmp_path / "run_off"
    train_loader_off, eval_loaders_off, _ = build_episode_dataloaders(
        make_cfg(False, out_off), rank=0, world_size=1
    )
    assert len(train_loader_off.dataset) == 400 + 450
    assert len(eval_loaders_off[0][1].dataset) == 300


def test_mixed_dual_musa_hydra_config_matches_requirements(monkeypatch):
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    repo_root = Path(__file__).resolve().parents[2]
    config_dir = repo_root / "examples/offline_rl/config"
    monkeypatch.setenv("REPO_PATH", str(repo_root))

    with initialize_config_dir(version_base="1.1", config_dir=str(config_dir)):
        base_cfg = compose(config_name="recap_scissors_qwen3_vl_dual_value_sft_musa")
        mixed_cfg = compose(
            config_name="recap_scissors_mixed_qwen3_vl_dual_value_sft_musa"
        )

    assert mixed_cfg.data.enable_grasp_fail_truncation is True
    assert mixed_cfg.data.grasp_fail_post_frames == 60
    entries = {e.name: e for e in mixed_cfg.data.train_data_paths}
    assert list(entries.keys()) == [
        "atom_20261201_150115",
        "atom_20261201_161428",
        "atom_20261211_153717",
        "atom_20261211_154507",
        "atom_20261211_155447",
    ]
    # Requirement 1: truncation enabled ONLY on 153717, 154507, 155447
    assert entries["atom_20261201_150115"].truncate_after_first_grasp_fail is False
    assert entries["atom_20261201_161428"].truncate_after_first_grasp_fail is False
    for name in ("atom_20261211_153717", "atom_20261211_154507", "atom_20261211_155447"):
        assert entries[name].truncate_after_first_grasp_fail is True
        assert entries[name].grasp_fail_post_frames == 60
        assert entries[name].override_is_success is False

    # Requirement 2: first 20 episodes cap ONLY on 154507 and 155447
    assert entries["atom_20261201_150115"].max_train_episodes is None
    assert entries["atom_20261201_161428"].max_train_episodes is None
    assert entries["atom_20261211_153717"].max_train_episodes is None
    assert entries["atom_20261211_154507"].max_train_episodes == 20
    assert entries["atom_20261211_155447"].max_train_episodes == 20

    # Other training/model/optim/fsdp hyperparameters stay identical to base dual config.
    assert mixed_cfg.actor.model == base_cfg.actor.model
    assert mixed_cfg.actor.optim == base_cfg.actor.optim
    assert mixed_cfg.actor.fsdp_config == base_cfg.actor.fsdp_config
    assert mixed_cfg.actor.micro_batch_size == base_cfg.actor.micro_batch_size
    assert mixed_cfg.actor.global_batch_size == base_cfg.actor.global_batch_size
    assert mixed_cfg.runner.max_steps == base_cfg.runner.max_steps
    target = instantiate(mixed_cfg.data.target)
    assert isinstance(target, DualReCapTarget)
    assert target.speed_return_min == -696.0

