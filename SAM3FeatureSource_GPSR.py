"""SAM3 feature-source head with a Global-Q residual LoRA.

  source = F3 = B15 + B31
  shared 1x1 projection 1024->128, fixed arithmetic mean
  ProgressiveDiagnosticDecoder 72->126->252->504->1008
"""
from __future__ import annotations

import os
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from timm.layers import trunc_normal_
except ImportError:
    from torch.nn.init import trunc_normal_

from projection_residual_lora import (
    GLOBAL_ATTENTION_BLOCKS,
    ProjectionResidualLoRALinear,
    inject_projection_residual_lora,
)
from sam3.model.vitdet import ViT

CLASS_NAMES: Tuple[str, ...] = (
    "Background", "Crack", "Exposed rebar", "Spalling"
)
GLOBAL_BLOCKS: Tuple[int, ...] = (7, 15, 23, 31)
SOURCE_BLOCKS: Tuple[int, ...] = (15, 31)
_BLOCK_TO_OUTPUT_INDEX = {block: idx for idx, block in enumerate(GLOBAL_BLOCKS)}
VALID_EXPERIMENTS = {'k', 'q', 'v'}


class Adapter(nn.Module):
    """Simple Adapter."""
    def __init__(self, block: nn.Module, adapter_dim: int = 32) -> None:
        super().__init__()
        self.block = block
        embed_dim = block.attn.qkv.in_features
        self.prompt_learn = nn.Sequential(
            nn.Linear(embed_dim, adapter_dim), nn.GELU(),
            nn.Linear(adapter_dim, embed_dim), nn.GELU(),
        )
        self.prompt_learn.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x + self.prompt_learn(x))


class SpatialRefine(nn.Module):
    """SpatialRefine block."""
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pre = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels), nn.GELU(),
        )
        self.dw = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1,
                      groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels), nn.GELU(),
        )
        self.pw = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        return self.act(x + self.pw(self.dw(x)))


class ProgressiveDiagnosticDecoder(nn.Module):
    """Progressive diagnostic decoder."""
    def __init__(self, in_channels: int = 128, num_classes: int = 4) -> None:
        super().__init__()
        self.refine72 = SpatialRefine(in_channels, 128)
        self.refine126 = SpatialRefine(128, 128)
        self.refine252 = SpatialRefine(128, 96)
        self.refine504 = SpatialRefine(96, 64)
        self.refine1008 = SpatialRefine(64, 32)
        self.head = nn.Conv2d(32, num_classes, 1)

    @staticmethod
    def _resize(x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor, output_size: Tuple[int, int]) -> torch.Tensor:
        h, w = output_size
        x = self.refine72(x)
        x = self.refine126(self._resize(x, (h // 8, w // 8)))
        x = self.refine252(self._resize(x, (h // 4, w // 4)))
        x = self.refine504(self._resize(x, (h // 2, w // 2)))
        x = self.refine1008(self._resize(x, (h, w)))
        return self.head(x)


def _create_vit_backbone(img_size: int, *, use_act_checkpoint: bool) -> ViT:
    return ViT(
        img_size=img_size, pretrain_img_size=336, patch_size=14,
        embed_dim=1024, depth=32, num_heads=16, mlp_ratio=4.625,
        norm_layer="LayerNorm", drop_path_rate=0.1, qkv_bias=True,
        use_abs_pos=True, tile_abs_pos=True,
        global_att_blocks=GLOBAL_BLOCKS, rel_pos_blocks=(),
        use_rope=True, use_interp_rope=True, window_size=24,
        pretrain_use_cls_token=True, retain_cls_token=False,
        ln_pre=True, ln_post=False, return_interm_layers=True,
        bias_patch_embed=False, compile_mode=None,
        use_act_checkpoint=use_act_checkpoint,
    )


def _resolve_checkpoint_path(checkpoint_path: Optional[str]) -> Optional[str]:
    if checkpoint_path is None:
        return None
    checkpoint_path = os.path.expanduser(checkpoint_path)
    if os.path.isdir(checkpoint_path):
        checkpoint_path = os.path.join(checkpoint_path, "sam3.pt")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"SAM3 checkpoint not found: {checkpoint_path}")
    return checkpoint_path


def _load_checkpoint(path: str) -> Mapping[str, torch.Tensor]:
    kwargs = {"map_location": "cpu"}
    try:
        loaded = torch.load(path, weights_only=True, mmap=True, **kwargs)
    except TypeError:
        loaded = torch.load(path, **kwargs)
    if not isinstance(loaded, Mapping):
        raise TypeError(f"Expected checkpoint dict, got {type(loaded).__name__}")
    for key in ("model", "state_dict", "model_state_dict"):
        wrapped = loaded.get(key)
        if isinstance(wrapped, Mapping):
            return wrapped
    return loaded


class SAM3FeatureSourceGPSR(nn.Module):
    model_type = "sam3_feature_source_gpsr"

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        img_size: int = 1008,
        num_classes: int = 4,
        *,
        use_act_checkpoint: bool = True,
        adapter_dim: int = 32,
        fusion_dim: int = 128,
        projection: str = "q",
        base_rank: int = 8,
        base_alpha: float = 16.0,
        residual_rank: int = 16,
        residual_alpha: float = 32.0,
        lora_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        projection = projection.lower()
        if projection not in VALID_EXPERIMENTS:
            raise ValueError(f"projection must be one of {sorted(VALID_EXPERIMENTS)}, got {projection!r}")
        if abs(base_alpha / base_rank - 2.0) > 1e-12:
            raise ValueError("Base LoRA requires alpha/r = 2")
        if abs(residual_alpha / residual_rank - 2.0) > 1e-12:
            raise ValueError("Residual LoRA requires alpha/r = 2")

        self.img_size = int(img_size)
        self.num_classes = int(num_classes)
        self.adapter_dim = int(adapter_dim)
        self.fusion_dim = int(fusion_dim)
        self.projection = projection
        self.base_rank = int(base_rank)
        self.base_alpha = float(base_alpha)
        self.residual_rank = int(residual_rank)
        self.residual_alpha = float(residual_alpha)
        self.lora_dropout = float(lora_dropout)
        self.source_blocks = SOURCE_BLOCKS

        self.sam3_vit = _create_vit_backbone(
            self.img_size, use_act_checkpoint=use_act_checkpoint
        )

        resolved = _resolve_checkpoint_path(checkpoint_path)
        self.checkpoint_report: Dict[str, Any] = {}
        if resolved is not None:
            state = _load_checkpoint(resolved)
            prefix = "detector.backbone.vision_backbone.trunk."
            target = self.sam3_vit.state_dict()
            trunk_state = {
                key[len(prefix):]: value
                for key, value in state.items()
                if key.startswith(prefix)
                and "freqs_cis" not in key
                and key[len(prefix):] in target
                and target[key[len(prefix):]].shape == value.shape
            }
            if not trunk_state:
                raise KeyError(f"No compatible SAM3 ViT weights with prefix {prefix!r} found in {resolved}")
            incompatible = self.sam3_vit.load_state_dict(trunk_state, strict=False)
            unexpected = [k for k in incompatible.unexpected_keys if "freqs_cis" not in k]
            if unexpected:
                raise RuntimeError(f"Unexpected SAM3 trunk keys: {unexpected[:20]}")
            self.checkpoint_report = {
                "path": resolved,
                "loaded_tensors": len(trunk_state),
                "missing_tensors": list(incompatible.missing_keys),
            }
            print(f"Loaded {len(trunk_state)} SAM3 ViT tensors from {resolved}")

        for parameter in self.sam3_vit.parameters():
            parameter.requires_grad_(False)
        self.sam3_vit.blocks = nn.Sequential(
            *[Adapter(block, adapter_dim=self.adapter_dim) for block in self.sam3_vit.blocks]
        )
        if len(self.sam3_vit.blocks) != 32:
            raise RuntimeError(f"Expected 32 ViT blocks, got {len(self.sam3_vit.blocks)}")

        # Shared 1024->128 projection, fixed mean, progressive decoder.
        self.source_proj = nn.Conv2d(1024, self.fusion_dim, kernel_size=1)
        self.decoder = ProgressiveDiagnosticDecoder(
            in_channels=self.fusion_dim, num_classes=self.num_classes
        )

        # Keep the head RNG stream intact.
        with torch.random.fork_rng(devices=[]):
            self.lora_profile = inject_projection_residual_lora(
                self.sam3_vit,
                projection=self.projection,
                base_rank=self.base_rank,
                base_alpha=self.base_alpha,
                residual_rank=self.residual_rank,
                residual_alpha=self.residual_alpha,
                dropout=self.lora_dropout,
            )

        actual = sum(item["lora_parameters"] for item in self.lora_profile)
        if actual != 1_179_648:
            raise RuntimeError(
                f"Controlled GPSR LoRA budget mismatch: got {actual:,}, expected 1,179,648"
            )

    def forward_all_global_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        features = self.sam3_vit(x)
        if len(features) != 4:
            raise RuntimeError(
                f"return_interm_layers=True should return B7/B15/B23/B31; got {len(features)}"
            )
        return tuple(features)

    def fuse_f3(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        # B15 + B31 through the same projection.
        f15 = self.source_proj(features[_BLOCK_TO_OUTPUT_INDEX[15]])
        f31 = self.source_proj(features[_BLOCK_TO_OUTPUT_INDEX[31]])
        return 0.5 * (f15 + f31)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected [B,3,H,W], got {tuple(x.shape)}")
        h, w = x.shape[-2:]
        features = self.forward_all_global_features(x)
        fused = self.fuse_f3(features)
        return self.decoder(fused, (h, w))

    @property
    def head(self) -> nn.Conv2d:
        return self.decoder.head

    def adaptation_profile(self) -> Dict[str, Any]:
        layers = []
        for index, wrapper in enumerate(self.sam3_vit.blocks):
            qkv = wrapper.block.attn.qkv
            if not isinstance(qkv, ProjectionResidualLoRALinear):
                raise RuntimeError(f"Block {index} qkv is not ProjectionResidualLoRALinear")
            item = {
                "block": index,
                "attention_type": "global" if index in GLOBAL_ATTENTION_BLOCKS else "window",
                "base_rank": qkv.base_rank,
                "base_alpha": qkv.base_alpha,
                "base_scaling": qkv.base_scaling,
                "residual_projection": qkv.residual_projection,
                "residual_rank": qkv.residual_rank if qkv.residual_projection else 0,
                "residual_alpha": qkv.residual_alpha if qkv.residual_projection else 0.0,
                "residual_scaling": qkv.residual_scaling if qkv.residual_projection else 0.0,
                "base_lora_parameters": qkv.base_lora_parameters,
                "residual_lora_parameters": qkv.residual_lora_parameters,
                "lora_parameters": qkv.total_lora_parameters,
            }
            if hasattr(qkv, "residual_projections"):
                item["residual_projections"] = list(qkv.residual_projections)
            layers.append(item)
        return {
            "method": f"F3_B15_B31_global_{self.projection}_projection_residual_lora",
            "source_mode": "F3_B15_B31",
            "source_blocks": [15, 31],
            "fusion": "shared_1x1_projection_then_fixed_mean",
            "fusion_dim": self.fusion_dim,
            "decoder": "fixed_progressive_72_126_252_504_1008",
            "projection": self.projection,
            "global_blocks": sorted(GLOBAL_ATTENTION_BLOCKS),
            "base_rank": self.base_rank,
            "base_alpha": self.base_alpha,
            "residual_rank": self.residual_rank,
            "residual_alpha": self.residual_alpha,
            "base_lora_parameters": sum(i["base_lora_parameters"] for i in layers),
            "residual_lora_parameters": sum(i["residual_lora_parameters"] for i in layers),
            "total_lora_parameters": sum(i["lora_parameters"] for i in layers),
            "layers": layers,
        }

    def parameter_summary(self) -> Dict[str, Any]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        adapter = lora = head = 0
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if (name.endswith((".base_lora_A", ".base_lora_B", ".res_lora_A", ".res_lora_B"))
                or ".res_lora_A." in name or ".res_lora_B." in name):
                lora += p.numel()
            elif ".prompt_learn." in name:
                adapter += p.numel()
            elif not name.startswith("sam3_vit."):
                head += p.numel()
        return {
            "model": "SAM3FeatureSourceGPSR",
            "source_mode": "F3_B15_B31",
            "projection": self.projection,
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
            "simple_adapter_trainable": adapter,
            "lora_trainable": lora,
            "feature_source_head_trainable": head,
        }


__all__ = [
    "CLASS_NAMES", "GLOBAL_BLOCKS", "SOURCE_BLOCKS", "VALID_EXPERIMENTS",
    "Adapter", "SpatialRefine", "ProgressiveDiagnosticDecoder",
    "SAM3FeatureSourceGPSR",
]
