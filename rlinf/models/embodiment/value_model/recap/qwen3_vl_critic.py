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

"""Qwen3-VL ViT + lightweight cross-view Transformer ReCap value critic.

Architecture (~320M params total):
  - Vision backbone: Qwen3-VL-4B ViT (24 blocks + main 2x2 merger, ~315M;
    unused DeepStack mergers and all LLM layers are omitted). Natively supports
    high-resolution 4:3 inputs (e.g. 384x512 or 480x640, any multiple of 32).
    Weight loader accepts both standard HuggingFace Qwen3-VL directories and
    standalone vision-only safetensors checkpoints (e.g. lingbot_vla_v2_vision).
  - Cross-view fusion (``value_head_fusion``, receives ``value_lr``):
    Visual projection (2560 -> 256) + camera-ID embedding + 2D spatial PE +
    learned ``task_id`` tokens + optional proprioceptive ``StateEncoder`` with
    strong training-time modality dropout (default 0.8) + 8-layer bidirectional
    Pre-LN Transformer (``d=256, heads=8``, ~7M params).
  - Head: Single 201-bin categorical ``ValueHead`` trained with HL-Gauss
    (``hl_sigma=1.0``) cross-entropy on the ``[CLS]`` token.
"""

from __future__ import annotations

import glob
import json
import logging
import math
from pathlib import Path
from typing import Any, Optional

import safetensors
import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .configuration import ValueCriticConfig
from .modeling_critic import CriticOutput, ValueHead, prepare_target_values

logger = logging.getLogger(__name__)


def _import_qwen3_vl_classes():
    """Lazily import Qwen3-VL vision classes so older transformers envs can still import recap."""
    try:
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
    except ImportError as exc:
        raise ImportError(
            "Qwen3VLValueCriticModel requires transformers>=4.57 with Qwen3-VL support."
        ) from exc
    return Qwen3VLConfig, Qwen3VLVisionModel


def patchify_images_for_qwen3_vl(
    images: Tensor,
    *,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    spatial_merge_size: int = 2,
) -> tuple[Tensor, tuple[int, int, int]]:
    """Patchify a batch of BCHW images into Qwen3-VL ViT input tokens.

    Bit-exact with Qwen2VLImageProcessorFast for inputs already in [-1, 1]
    (or uint8 / [0, 1] which are linearly mapped to [-1, 1]).
    """
    if images.ndim != 4:
        raise ValueError(
            f"Expected 4D [B, C, H, W] images, got shape {tuple(images.shape)}"
        )
    batch_size, channels, height, width = images.shape
    if channels != 3:
        raise ValueError(f"Expected 3-channel RGB images, got C={channels}")
    factor = patch_size * spatial_merge_size
    if height % factor != 0 or width % factor != 0:
        raise ValueError(
            f"Image size ({height}, {width}) must be divisible by "
            f"patch_size * spatial_merge_size = {factor}"
        )

    x = images
    if x.dtype == torch.uint8:
        x = x.float() / 127.5 - 1.0
    else:
        x = x.float()
        if x.numel() > 0 and x.min() >= 0.0 and x.max() > 1.0:
            x = x / 127.5 - 1.0

    grid_h = height // patch_size
    grid_w = width // patch_size
    merged_h = grid_h // spatial_merge_size
    merged_w = grid_w // spatial_merge_size

    xt = x.unsqueeze(1).expand(-1, temporal_patch_size, -1, -1, -1)
    xt = xt.reshape(
        batch_size,
        1,
        temporal_patch_size,
        channels,
        merged_h,
        spatial_merge_size,
        patch_size,
        merged_w,
        spatial_merge_size,
        patch_size,
    )
    xt = xt.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9).contiguous()
    patches = xt.reshape(
        batch_size,
        grid_h * grid_w,
        channels * temporal_patch_size * patch_size * patch_size,
    )
    return patches, (1, grid_h, grid_w)


def compute_hl_gauss_targets(
    target_values: Tensor,
    *,
    num_bins: int,
    v_min: float,
    v_max: float,
    hl_sigma: float = 1.0,
) -> Tensor:
    """Compute HL-Gauss (or two-hot when ``hl_sigma <= 0``) target bin probabilities.

    Implements Farebrother et al. (2024) Histogram Loss with Gaussian targets:
    each bin ``k`` centered at ``b_k = v_min + k * delta`` integrates a Gaussian
    ``N(y, (hl_sigma * delta)^2)`` over ``[b_k - delta/2, b_k + delta/2]`` and
    renormalizes so boundary values sum strictly to 1.0.
    """
    y = target_values.float().view(-1)
    delta = (float(v_max) - float(v_min)) / float(num_bins - 1)
    batch_size = y.shape[0]

    if hl_sigma <= 0.0:
        b = (y - float(v_min)) / delta
        lower = b.floor().long().clamp(0, num_bins - 1)
        upper = b.ceil().long().clamp(0, num_bins - 1)
        d_to_l = b - lower.float()
        d_to_u = upper.float() - b
        same = lower == upper
        d_to_l = torch.where(same, torch.zeros_like(d_to_l), d_to_l)
        d_to_u = torch.where(same, torch.ones_like(d_to_u), d_to_u)
        probs = torch.zeros(batch_size, num_bins, device=y.device, dtype=torch.float32)
        batch_idx = torch.arange(batch_size, device=y.device)
        probs[batch_idx, lower] += d_to_u
        probs[batch_idx, upper] += d_to_l
        return probs

    sigma = float(hl_sigma) * delta
    edges = torch.linspace(
        float(v_min) - 0.5 * delta,
        float(v_max) + 0.5 * delta,
        num_bins + 1,
        device=y.device,
        dtype=torch.float32,
    )
    cdf = 0.5 * (
        1.0 + torch.erf((edges[None, :] - y[:, None]) / (math.sqrt(2.0) * sigma))
    )
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return probs


def load_qwen3_vl_visual_weights(
    checkpoint_path: str | Path,
    visual: nn.Module,
) -> int:
    """Selectively load Qwen3-VL ViT weights from a HF directory or vision safetensors file.

    Automatically skips LLM weights and any unused ``deepstack_merger_list.*`` keys
    when the target ``visual`` module was constructed without DeepStack mergers.
    """
    target_keys = set(visual.state_dict().keys())
    root = Path(checkpoint_path)

    def _match_visual_key(raw_key: str) -> str | None:
        key = raw_key
        for prefix in ("model.visual.", "visual."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        if key in target_keys:
            return key
        return None

    file_to_keys: dict[Path, list[tuple[str, str]]] = {}
    if root.is_file() and root.suffix == ".safetensors":
        with safetensors.safe_open(str(root), framework="pt", device="cpu") as handle:
            for raw_key in handle.keys():
                sub_key = _match_visual_key(raw_key)
                if sub_key is not None:
                    file_to_keys.setdefault(root, []).append((raw_key, sub_key))
    elif root.is_dir():
        index_path = root / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text()).get("weight_map", {})
            for raw_key, filename in weight_map.items():
                sub_key = _match_visual_key(raw_key)
                if sub_key is not None:
                    file_to_keys.setdefault(root / filename, []).append(
                        (raw_key, sub_key)
                    )
        else:
            st_files = sorted(glob.glob(str(root / "*.safetensors")))
            if not st_files:
                raise FileNotFoundError(
                    f"No .safetensors weight files found in {root}."
                )
            for fp in st_files:
                with safetensors.safe_open(fp, framework="pt", device="cpu") as handle:
                    for raw_key in handle.keys():
                        sub_key = _match_visual_key(raw_key)
                        if sub_key is not None:
                            file_to_keys.setdefault(Path(fp), []).append(
                                (raw_key, sub_key)
                            )
    else:
        raise FileNotFoundError(f"Qwen3-VL visual checkpoint path not found: {root}")

    if not file_to_keys:
        raise RuntimeError(f"No matching Qwen3-VL visual tensors found in {root}")

    visual_sd: dict[str, Tensor] = {}
    for st_path, entries in sorted(file_to_keys.items()):
        if not st_path.is_file():
            raise FileNotFoundError(f"Indexed weight shard missing: {st_path}")
        with safetensors.safe_open(
            str(st_path), framework="pt", device="cpu"
        ) as handle:
            for raw_key, sub_key in entries:
                visual_sd[sub_key] = handle.get_tensor(raw_key)

    missing, unexpected = visual.load_state_dict(visual_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Visual key mismatch loading Qwen3-VL ViT from {root}: "
            f"missing={missing}, unexpected={unexpected}"
        )
    logger.info(
        "Loaded Qwen3-VL ViT weights from %s (%d tensors)",
        root,
        len(visual_sd),
    )
    return len(visual_sd)


class StateEncoder(nn.Module):
    """Projects low-dimensional normalized robot state into a single fusion token."""

    def __init__(self, state_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.state_dim = state_dim
        self.norm = nn.LayerNorm(state_dim)
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, state: Tensor) -> Tensor:
        x = state[:, : self.state_dim].to(
            device=self.fc1.weight.device, dtype=self.fc1.weight.dtype
        )
        x = self.norm(x)
        x = self.fc2(self.act(self.fc1(x)))
        return x.unsqueeze(1)  # [B, 1, out_dim]


class FusionTransformerBlock(nn.Module):
    """Pre-LN bidirectional Transformer block with SDPA attention."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by num_heads ({num_heads})"
            )
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = float(dropout)

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

        mlp_hidden = int(round(dim * mlp_ratio))
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mlp_hidden, dim)
        self.mlp_drop = nn.Dropout(dropout)

    def forward(self, x: Tensor, attn_mask: Optional[Tensor] = None) -> Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        sdpa_mask = None
        if attn_mask is not None:
            # attn_mask: [B, S] bool where True=valid token; SDPA expects [B, 1, 1, S] bool
            sdpa_mask = attn_mask[:, None, None, :].to(dtype=torch.bool)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=sdpa_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + self.proj_drop(self.proj(attn_out))

        m = self.fc2(self.mlp_drop(self.act(self.fc1(self.norm2(x)))))
        x = x + self.mlp_drop(m)
        return x


class CrossViewValueFusion(nn.Module):
    """Lightweight cross-view + task + state Transformer fusion head (default d=256 x 8L).

    Named ``value_head_fusion`` on ``Qwen3VLValueCriticModel`` so FSDP's optimizer
    param-group rule (``"value_head" in name``) automatically assigns ``value_lr``
    to all newly-initialized fusion parameters while keeping ``lr`` on the pretrained ViT.
    """

    def __init__(
        self,
        *,
        visual_in_dim: int,
        fusion_dim: int = 256,
        fusion_layers: int = 8,
        fusion_heads: int = 8,
        fusion_mlp_ratio: float = 4.0,
        fusion_dropout: float = 0.1,
        num_tasks: int = 32,
        num_task_tokens: int = 4,
        max_cameras: int = 8,
        use_state: bool = True,
        state_dim: int = 26,
        state_hidden_dim: int = 256,
        state_dropout: float = 0.8,
    ):
        super().__init__()
        self.fusion_dim = int(fusion_dim)
        self.fusion_layers = int(fusion_layers)
        self.num_tasks = int(num_tasks)
        self.num_task_tokens = int(num_task_tokens)
        self.use_state = bool(use_state)
        self.state_dropout = float(state_dropout)
        self.gradient_checkpointing = False

        self.visual_norm = nn.LayerNorm(visual_in_dim)
        self.visual_proj = nn.Linear(visual_in_dim, fusion_dim)
        self.cam_embedding = nn.Embedding(max_cameras, fusion_dim)
        # Resolution-agnostic 2D Fourier spatial PE: [sin/cos(y*f), sin/cos(x*f)] -> fusion_dim
        self.num_pos_freqs = 8
        self.spatial_pe_proj = nn.Linear(4 * self.num_pos_freqs, fusion_dim)

        self.task_embedding = nn.Embedding(
            self.num_tasks, self.num_task_tokens * fusion_dim
        )
        nn.init.normal_(self.cam_embedding.weight, std=0.02)
        nn.init.normal_(self.task_embedding.weight, std=0.02)

        if self.use_state:
            self.state_encoder = StateEncoder(
                state_dim=state_dim,
                hidden_dim=state_hidden_dim,
                out_dim=fusion_dim,
            )
        else:
            self.state_encoder = None

        self.blocks = nn.ModuleList(
            [
                FusionTransformerBlock(
                    dim=fusion_dim,
                    num_heads=fusion_heads,
                    mlp_ratio=fusion_mlp_ratio,
                    dropout=fusion_dropout,
                )
                for _ in range(self.fusion_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(fusion_dim)

    def _build_2d_spatial_pe(
        self,
        merged_hw_per_cam: list[tuple[int, int]],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Compute camera-ID + 2D sinusoidal spatial embeddings for all visual tokens."""
        freqs = (
            torch.pow(
                2.0,
                torch.arange(self.num_pos_freqs, device=device, dtype=torch.float32),
            )
            * math.pi
        )
        per_cam: list[Tensor] = []
        for cam_idx, (mh, mw) in enumerate(merged_hw_per_cam):
            ys = torch.linspace(-1.0, 1.0, mh, device=device, dtype=torch.float32)
            xs = torch.linspace(-1.0, 1.0, mw, device=device, dtype=torch.float32)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            coords_y = gy.reshape(-1, 1) * freqs[None, :]
            coords_x = gx.reshape(-1, 1) * freqs[None, :]
            fourier = torch.cat(
                [coords_y.sin(), coords_y.cos(), coords_x.sin(), coords_x.cos()],
                dim=-1,
            ).to(dtype=dtype)
            pe = self.spatial_pe_proj(fourier)
            cam_emb = self.cam_embedding(
                torch.tensor(cam_idx, dtype=torch.long, device=device)
            ).to(dtype=dtype)
            per_cam.append(pe + cam_emb.unsqueeze(0))
        return torch.cat(per_cam, dim=0).unsqueeze(0)  # [1, total_vis_tokens, D]

    def _encode_task_ids(
        self,
        task_id: Optional[Tensor | int | list[int]],
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        if task_id is None:
            task_ids = torch.zeros(batch_size, dtype=torch.long, device=device)
        elif isinstance(task_id, int):
            task_ids = torch.full(
                (batch_size,), task_id, dtype=torch.long, device=device
            )
        elif isinstance(task_id, Tensor):
            task_ids = task_id.to(device=device, dtype=torch.long).reshape(-1)
            if task_ids.numel() == 1 and batch_size > 1:
                task_ids = task_ids.expand(batch_size)
        else:
            task_ids = torch.as_tensor(
                task_id, dtype=torch.long, device=device
            ).reshape(-1)
        task_ids = task_ids.clamp(0, self.num_tasks - 1)
        emb = self.task_embedding(task_ids)
        return emb.reshape(batch_size, self.num_task_tokens, self.fusion_dim).to(
            dtype=dtype
        )

    def _encode_state(
        self,
        state: Optional[Tensor],
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor]:
        if self.state_encoder is None:
            raise RuntimeError("_encode_state called with use_state=False")

        if state is None:
            zeros = torch.zeros(
                batch_size, 1, self.fusion_dim, device=device, dtype=dtype
            )
            mask = torch.zeros(batch_size, 1, device=device, dtype=torch.bool)
            return zeros, mask

        state_emb = self.state_encoder(state).to(dtype=dtype)
        if self.training and self.state_dropout > 0.0:
            keep = torch.rand(batch_size, 1, device=device) >= self.state_dropout
            state_emb = state_emb * keep.unsqueeze(-1).to(dtype=dtype)
            mask = keep.to(dtype=torch.bool)
        else:
            mask = torch.ones(batch_size, 1, device=device, dtype=torch.bool)
        return state_emb, mask

    def forward(
        self,
        *,
        visual_embeds: Tensor,
        merged_hw_per_cam: list[tuple[int, int]],
        visual_attn_mask: Tensor,
        cls_emb: Tensor,
        task_id: Optional[Tensor | int | list[int]] = None,
        state: Optional[Tensor] = None,
    ) -> Tensor:
        batch_size = visual_embeds.shape[0]
        device = visual_embeds.device
        dtype = self.visual_proj.weight.dtype

        vis = self.visual_proj(self.visual_norm(visual_embeds.to(dtype=dtype)))
        vis = vis + self._build_2d_spatial_pe(
            merged_hw_per_cam, device=device, dtype=dtype
        )

        tokens: list[Tensor] = []
        masks: list[Tensor] = []

        task_emb = self._encode_task_ids(
            task_id, batch_size=batch_size, device=device, dtype=dtype
        )
        tokens.append(task_emb)
        masks.append(
            torch.ones(
                batch_size, self.num_task_tokens, dtype=torch.bool, device=device
            )
        )

        if self.use_state:
            state_emb, state_mask = self._encode_state(
                state, batch_size=batch_size, device=device, dtype=dtype
            )
            tokens.append(state_emb)
            masks.append(state_mask)

        tokens.append(vis)
        masks.append(visual_attn_mask.to(dtype=torch.bool))

        if cls_emb.ndim == 2:
            cls_emb = cls_emb.unsqueeze(1)
        num_cls = cls_emb.shape[1]
        tokens.append(cls_emb.to(device=device, dtype=dtype))
        masks.append(torch.ones(batch_size, num_cls, dtype=torch.bool, device=device))

        x = torch.cat(tokens, dim=1)
        attn_mask = torch.cat(masks, dim=1)

        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = grad_checkpoint(block, x, attn_mask, use_reentrant=False)
            else:
                x = block(x, attn_mask)

        x = self.final_norm(x)
        if num_cls == 1:
            return x[:, -1, :]  # trailing [CLS] token
        return x[:, -num_cls:, :]  # [B, num_cls, D] trailing [CLS] tokens


class Qwen3VLValueCriticModel(nn.Module):
    """Qwen3-VL ViT + lightweight d=256x8 cross-view fusion ReCap value critic."""

    def __init__(
        self,
        config: ValueCriticConfig,
        *,
        qwen3_vl_config: Any | None = None,
        load_pretrained: bool = True,
    ):
        super().__init__()
        self.config = config
        Qwen3VLConfig, Qwen3VLVisionModel = _import_qwen3_vl_classes()

        self.use_language = False
        self.num_tasks = int(getattr(config, "num_tasks", 32))
        self.num_task_tokens = int(getattr(config, "num_task_tokens", 4))
        self.use_state = bool(getattr(config, "use_state", True))
        self.state_dim = int(getattr(config, "state_dim", 26))
        self.state_hidden_dim = int(getattr(config, "state_hidden_dim", 256))
        self.state_dropout = float(getattr(config, "state_dropout", 0.8))
        self.fusion_dim = int(getattr(config, "fusion_dim", 256))
        self.fusion_layers = int(getattr(config, "fusion_layers", 8))
        self.fusion_heads = int(getattr(config, "fusion_heads", 8))
        self.fusion_mlp_ratio = float(getattr(config, "fusion_mlp_ratio", 4.0))
        self.fusion_dropout = float(getattr(config, "fusion_dropout", 0.1))
        self.hl_sigma = float(getattr(config, "hl_sigma", 1.0))
        self.dual_value_heads = bool(getattr(config, "dual_value_heads", False))
        self.success_num_bins = int(getattr(config, "success_num_bins", 2))
        self.success_v_min = float(getattr(config, "success_v_min", 0.0))
        self.success_v_max = float(getattr(config, "success_v_max", 1.0))
        self.success_hl_sigma = float(getattr(config, "success_hl_sigma", 0.0))
        self.speed_loss_weight = float(getattr(config, "speed_loss_weight", 1.0))
        self.success_loss_weight = float(getattr(config, "success_loss_weight", 1.0))
        self.freeze_vision_encoder = bool(
            getattr(config, "freeze_vision_encoder", False)
        )
        self.freeze_vlm = bool(getattr(config, "freeze_vlm", False))
        self.stop_gradient_to_vlm = bool(getattr(config, "stop_gradient_to_vlm", False))

        if qwen3_vl_config is not None:
            vl_cfg = qwen3_vl_config
        else:
            qwen3_vl_path = getattr(config, "qwen3_vl_path", None)
            if not qwen3_vl_path:
                raise ValueError(
                    "qwen3_vl_path must be set when backbone_type='qwen3_vl'"
                )
            vl_cfg = Qwen3VLConfig.from_pretrained(qwen3_vl_path)

        # Drop unused DeepStack mergers so ViT has zero unused parameters and runs faster.
        vl_cfg.vision_config.deepstack_visual_indexes = []
        attn_impl = getattr(config, "attention_implementation", None)
        if attn_impl is not None:
            vl_cfg.vision_config._attn_implementation = attn_impl

        self.vl_config = vl_cfg
        self.patch_size = int(vl_cfg.vision_config.patch_size)
        self.temporal_patch_size = int(vl_cfg.vision_config.temporal_patch_size)
        self.spatial_merge_size = int(vl_cfg.vision_config.spatial_merge_size)
        self.visual_out_dim = int(vl_cfg.vision_config.out_hidden_size)
        self.hidden_size = self.fusion_dim

        self.visual = Qwen3VLVisionModel._from_config(vl_cfg.vision_config)
        if load_pretrained:
            weights_src = getattr(config, "vision_weights_path", None) or getattr(
                config, "qwen3_vl_path", None
            )
            load_qwen3_vl_visual_weights(weights_src, self.visual)

        self.value_head_fusion = CrossViewValueFusion(
            visual_in_dim=self.visual_out_dim,
            fusion_dim=self.fusion_dim,
            fusion_layers=self.fusion_layers,
            fusion_heads=self.fusion_heads,
            fusion_mlp_ratio=self.fusion_mlp_ratio,
            fusion_dropout=self.fusion_dropout,
            num_tasks=self.num_tasks,
            num_task_tokens=self.num_task_tokens,
            use_state=self.use_state,
            state_dim=self.state_dim,
            state_hidden_dim=self.state_hidden_dim,
            state_dropout=self.state_dropout,
        )

        self.value_head = ValueHead(
            hidden_size=self.fusion_dim,
            num_bins=config.num_bins,
            v_min=config.v_min,
            v_max=config.v_max,
            dropout=config.value_dropout,
        )
        self.num_bins = config.num_bins
        self.v_min = config.v_min
        self.v_max = config.v_max
        self.delta_z = (config.v_max - config.v_min) / (config.num_bins - 1)

        if self.dual_value_heads:
            # Named ``value_head_success`` so FSDP assigns ``value_lr`` via ``"value_head" in name``.
            self.value_head_success = ValueHead(
                hidden_size=self.fusion_dim,
                num_bins=self.success_num_bins,
                v_min=self.success_v_min,
                v_max=self.success_v_max,
                dropout=config.value_dropout,
            )
            self.success_delta_z = (self.success_v_max - self.success_v_min) / (
                self.success_num_bins - 1
            )
        else:
            self.value_head_success = None
            self.success_delta_z = None

        precision = (
            getattr(config, "precision", None)
            or getattr(config, "dtype", None)
            or "bfloat16"
        )
        self._apply_precision(precision)
        self._set_requires_grad()

    @property
    def task_embedding(self) -> nn.Embedding:
        return self.value_head_fusion.task_embedding

    @property
    def state_encoder(self) -> Optional[StateEncoder]:
        return self.value_head_fusion.state_encoder

    @property
    def _no_split_modules(self) -> list[str]:
        return ["Qwen3VLVisionBlock", "FusionTransformerBlock"]

    @property
    def _no_split_names(self) -> list[str]:
        return ["cls_embedding", "task_embedding", "cam_embedding"]

    def _apply_precision(self, precision: str | torch.dtype) -> None:
        if isinstance(precision, torch.dtype):
            dtype = precision
        elif precision in ("bfloat16", "bf16", "bf16-mixed"):
            dtype = torch.bfloat16
        elif precision in ("float16", "fp16", "16", "16-mixed"):
            dtype = torch.float16
        elif precision in ("float32", "fp32"):
            dtype = torch.float32
        else:
            raise ValueError(f"Unsupported precision: {precision!r}")

        self.to(dtype=dtype)
        # Keep categorical support atoms in float32 for accurate bin expectation.
        self.value_head.atoms = self.value_head.atoms.float()
        if self.value_head_success is not None:
            self.value_head_success.atoms = self.value_head_success.atoms.float()

    def _set_requires_grad(self) -> None:
        if self.freeze_vision_encoder or self.freeze_vlm:
            for param in self.visual.parameters():
                param.requires_grad = False
            self.visual.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_vision_encoder or self.freeze_vlm:
            self.visual.eval()
        return self

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        gc_kwargs = gradient_checkpointing_kwargs or {"use_reentrant": False}
        if hasattr(self.visual, "gradient_checkpointing_enable"):
            self.visual.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs=gc_kwargs
            )
        self.value_head_fusion.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        if hasattr(self.visual, "gradient_checkpointing_disable"):
            self.visual.gradient_checkpointing_disable()
        self.value_head_fusion.gradient_checkpointing = False

    def _model_dtype(self) -> torch.dtype:
        return self.value_head.value_proj.weight.dtype

    def _encode_cameras(
        self,
        images: dict[str, Tensor],
        image_masks: dict[str, Tensor],
        device: torch.device,
    ) -> tuple[Tensor, list[tuple[int, int]], Tensor]:
        """Encode all camera views in sample-major order through Qwen3-VL ViT."""
        sorted_keys = sorted(images.keys())
        if not sorted_keys:
            raise ValueError("observation['images'] must contain at least one camera")

        first_img = images[sorted_keys[0]]
        batch_size = first_img.shape[0]
        vit_dtype = self.visual.patch_embed.proj.weight.dtype

        cam_patches: list[Tensor] = []
        cam_grids: list[tuple[int, int, int]] = []
        merged_hw_per_cam: list[tuple[int, int]] = []
        cam_masks: list[Tensor] = []

        for cam_key in sorted_keys:
            img = images[cam_key].to(device=device)
            patches, grid_thw = patchify_images_for_qwen3_vl(
                img,
                patch_size=self.patch_size,
                temporal_patch_size=self.temporal_patch_size,
                spatial_merge_size=self.spatial_merge_size,
            )
            cam_patches.append(patches)
            cam_grids.append(grid_thw)
            merged_h = grid_thw[1] // self.spatial_merge_size
            merged_w = grid_thw[2] // self.spatial_merge_size
            merged_hw_per_cam.append((merged_h, merged_w))

            raw_mask = image_masks.get(cam_key)
            if raw_mask is None:
                raw_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
            else:
                raw_mask = raw_mask.to(device=device, dtype=torch.bool).reshape(
                    batch_size
                )
            cam_masks.append(raw_mask[:, None].expand(batch_size, merged_h * merged_w))

        same_shape = len({p.shape[1] for p in cam_patches}) == 1
        if same_shape:
            pixel_values = torch.stack(cam_patches, dim=1).reshape(
                -1, cam_patches[0].shape[-1]
            )
        else:
            pixel_values = torch.cat(
                [
                    cam_patches[c][b]
                    for b in range(batch_size)
                    for c in range(len(sorted_keys))
                ],
                dim=0,
            )

        grid_thw_tensor = torch.tensor(
            cam_grids * batch_size, dtype=torch.long, device=device
        )

        vis_out = self.visual(
            pixel_values.to(device=device, dtype=vit_dtype),
            grid_thw=grid_thw_tensor,
        )
        if hasattr(vis_out, "pooler_output"):
            image_embeds = vis_out.pooler_output
        elif isinstance(vis_out, tuple):
            image_embeds = vis_out[0]
        else:
            image_embeds = vis_out

        total_vis_tokens = sum(mh * mw for mh, mw in merged_hw_per_cam)
        visual_embeds = image_embeds.reshape(
            batch_size, total_vis_tokens, self.visual_out_dim
        )
        visual_attn_mask = torch.cat(cam_masks, dim=1).to(dtype=torch.bool)
        return visual_embeds, merged_hw_per_cam, visual_attn_mask

    @staticmethod
    def _compute_head_output(
        head: ValueHead, cls_hidden: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        logits = head(cls_hidden)
        probs = F.softmax(logits.float(), dim=-1)
        atoms = head.atoms.to(device=probs.device, dtype=torch.float32)
        values = (probs * atoms).sum(dim=-1)
        return values, logits, probs

    def _compute_value_from_hidden(
        self, cls_hidden: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        return self._compute_head_output(self.value_head, cls_hidden)

    def _compute_categorical_loss(
        self,
        logits: Tensor,
        target_values: Tensor,
        *,
        num_bins: int | None = None,
        v_min: float | None = None,
        v_max: float | None = None,
        hl_sigma: float | None = None,
        sample_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        num_bins = self.num_bins if num_bins is None else int(num_bins)
        v_min = self.v_min if v_min is None else float(v_min)
        v_max = self.v_max if v_max is None else float(v_max)
        hl_sigma = self.hl_sigma if hl_sigma is None else float(hl_sigma)
        delta_z = (v_max - v_min) / float(num_bins - 1)

        target_values = prepare_target_values(
            target_values,
            v_min=v_min,
            v_max=v_max,
            expected_batch_size=logits.shape[0],
        )
        target_probs = compute_hl_gauss_targets(
            target_values,
            num_bins=num_bins,
            v_min=v_min,
            v_max=v_max,
            hl_sigma=hl_sigma,
        )
        loss = -(target_probs * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)

        b = (target_values - v_min) / delta_z
        lower = b.floor().long().clamp(0, num_bins - 1)
        upper = b.ceil().long().clamp(0, num_bins - 1)
        d_to_l = b - lower.float()
        d_to_u = upper.float() - b
        pred_bin = logits.argmax(dim=-1)
        best_target_bin = torch.where(d_to_u >= d_to_l, lower, upper)
        acc_best_vec = (pred_bin == best_target_bin).float()
        acc_neighbor_vec = ((pred_bin == lower) | (pred_bin == upper)).float()
        min_dist = torch.min((pred_bin - lower).abs(), (pred_bin - upper).abs()).float()
        mae_vec = min_dist * delta_z

        if sample_mask is not None:
            mask = (
                sample_mask.to(device=logits.device, dtype=torch.float32)
                .view(-1)
                .clamp_min(0.0)
            )
            if mask.shape[0] != logits.shape[0]:
                raise ValueError(
                    "sample_mask batch size does not match logits: "
                    f"logits_batch={logits.shape[0]}, mask_batch={mask.shape[0]}"
                )
            denom = mask.sum().clamp_min(1.0)
            acc_best = (acc_best_vec * mask).sum() / denom
            acc_neighbor = (acc_neighbor_vec * mask).sum() / denom
            mae = (mae_vec * mask).sum() / denom
        else:
            acc_best = acc_best_vec.mean()
            acc_neighbor = acc_neighbor_vec.mean()
            mae = mae_vec.mean()

        return loss, {
            "acc_best": acc_best,
            "acc_neighbor": acc_neighbor,
            "mae": mae,
        }

    def forward(
        self,
        observation: dict[str, Any],
        target_values: Optional[Tensor] = None,
        target_speed: Optional[Tensor] = None,
        target_success: Optional[Tensor] = None,
        speed_loss_mask: Optional[Tensor] = None,
        **kwargs,
    ) -> CriticOutput:
        images = observation["images"]
        image_masks = observation.get("image_masks", {})
        device = self.value_head.value_proj.weight.device
        model_dtype = self._model_dtype()

        visual_embeds, merged_hw_per_cam, visual_attn_mask = self._encode_cameras(
            images, image_masks, device=device
        )
        if self.stop_gradient_to_vlm:
            visual_embeds = visual_embeds.detach()

        batch_size = visual_embeds.shape[0]
        speed_cls_emb = self.value_head.get_cls_embedding(batch_size).to(
            device=device, dtype=model_dtype
        )

        if not self.dual_value_heads:
            cls_hidden = self.value_head_fusion(
                visual_embeds=visual_embeds,
                merged_hw_per_cam=merged_hw_per_cam,
                visual_attn_mask=visual_attn_mask,
                cls_emb=speed_cls_emb,
                task_id=observation.get("task_id"),
                state=observation.get("state"),
            )
            values, logits, probs = self._compute_value_from_hidden(cls_hidden)

            loss = None
            cat_metrics = None
            if target_values is not None:
                loss_vec, cat_metrics = self._compute_categorical_loss(
                    logits, target_values
                )
                loss = loss_vec.mean()

            return CriticOutput(
                loss=loss,
                predicted_values=values,
                logits=logits,
                probs=probs,
                atoms=self.value_head.atoms,
                hidden_states=cls_hidden,
                cat_acc_best=cat_metrics["acc_best"] if cat_metrics else None,
                cat_acc_neighbor=cat_metrics["acc_neighbor"] if cat_metrics else None,
                mae=cat_metrics["mae"] if cat_metrics else None,
            )

        assert self.value_head_success is not None
        success_cls_emb = self.value_head_success.get_cls_embedding(batch_size).to(
            device=device, dtype=model_dtype
        )
        dual_cls_emb = torch.cat([speed_cls_emb, success_cls_emb], dim=1)
        dual_hidden = self.value_head_fusion(
            visual_embeds=visual_embeds,
            merged_hw_per_cam=merged_hw_per_cam,
            visual_attn_mask=visual_attn_mask,
            cls_emb=dual_cls_emb,
            task_id=observation.get("task_id"),
            state=observation.get("state"),
        )
        speed_hidden = dual_hidden[:, 0, :]
        success_hidden = dual_hidden[:, 1, :]

        speed_values, speed_logits, speed_probs = self._compute_head_output(
            self.value_head, speed_hidden
        )
        success_values, success_logits, success_probs = self._compute_head_output(
            self.value_head_success, success_hidden
        )

        loss = None
        speed_loss = None
        success_loss = None
        speed_valid_fraction = None
        cat_metrics = None
        success_acc = None
        success_mae = None

        resolved_speed_target = (
            target_speed if target_speed is not None else target_values
        )
        has_any_target = (
            resolved_speed_target is not None or target_success is not None
        )
        if has_any_target:
            if resolved_speed_target is None or target_success is None:
                raise ValueError(
                    "dual_value_heads=True requires both target_speed (or target_values) "
                    "and target_success when computing loss; configure DualReCapTarget."
                )
            if speed_loss_mask is not None:
                mask = (
                    speed_loss_mask.to(device=device, dtype=torch.float32)
                    .view(-1)
                    .clamp_min(0.0)
                )
                if mask.shape[0] != batch_size:
                    raise ValueError(
                        "speed_loss_mask batch size does not match logits: "
                        f"logits_batch={batch_size}, mask_batch={mask.shape[0]}"
                    )
            else:
                mask = torch.ones(batch_size, device=device, dtype=torch.float32)

            speed_loss_vec, cat_metrics = self._compute_categorical_loss(
                speed_logits,
                resolved_speed_target,
                num_bins=self.num_bins,
                v_min=self.v_min,
                v_max=self.v_max,
                hl_sigma=self.hl_sigma,
                sample_mask=mask,
            )
            # Scheme A loss mask: FSDP-safe zero-grad multiplication when a batch has no successes.
            valid_count = mask.sum()
            speed_loss = (speed_loss_vec * mask).sum() / valid_count.clamp_min(1.0)
            speed_valid_fraction = valid_count / float(max(batch_size, 1))

            success_loss_vec, _ = self._compute_categorical_loss(
                success_logits,
                target_success,
                num_bins=self.success_num_bins,
                v_min=self.success_v_min,
                v_max=self.success_v_max,
                hl_sigma=self.success_hl_sigma,
            )
            success_loss = success_loss_vec.mean()

            target_success_flat = prepare_target_values(
                target_success,
                v_min=self.success_v_min,
                v_max=self.success_v_max,
                expected_batch_size=batch_size,
            )
            mid = 0.5 * (self.success_v_min + self.success_v_max)
            success_acc = (
                ((success_values >= mid) == (target_success_flat >= mid)).float().mean()
            )
            success_mae = (success_values - target_success_flat).abs().mean()

            loss = (
                self.speed_loss_weight * speed_loss
                + self.success_loss_weight * success_loss
            )

        return CriticOutput(
            loss=loss,
            predicted_values=speed_values,
            logits=speed_logits,
            probs=speed_probs,
            atoms=self.value_head.atoms,
            hidden_states=dual_hidden,
            cat_acc_best=cat_metrics["acc_best"] if cat_metrics else None,
            cat_acc_neighbor=cat_metrics["acc_neighbor"] if cat_metrics else None,
            mae=cat_metrics["mae"] if cat_metrics else None,
            speed_loss=speed_loss,
            success_loss=success_loss,
            predicted_speed=speed_values,
            predicted_success=success_values,
            speed_logits=speed_logits,
            speed_probs=speed_probs,
            success_logits=success_logits,
            success_probs=success_probs,
            success_atoms=self.value_head_success.atoms,
            speed_valid_fraction=speed_valid_fraction,
            success_acc=success_acc,
            success_mae=success_mae,
        )

    @torch.inference_mode()
    def predict(self, observation: dict[str, Any]) -> CriticOutput:
        return self.forward(observation=observation, target_values=None)

    @torch.inference_mode()
    def predict_value(self, observation: dict[str, Any]) -> Tensor:
        return self.predict(observation).predicted_values

    @torch.inference_mode()
    def predict_dual_values(self, observation: dict[str, Any]) -> tuple[Tensor, Tensor]:
        if not self.dual_value_heads:
            raise RuntimeError("predict_dual_values requires dual_value_heads=True")
        out = self.predict(observation)
        assert out.predicted_speed is not None and out.predicted_success is not None
        return out.predicted_speed, out.predicted_success
