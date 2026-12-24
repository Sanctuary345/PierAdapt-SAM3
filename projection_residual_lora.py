"""Residual LoRA on the Q projection of SAM3 global-attention blocks.

Base fused-QKV LoRA r8 (alpha 16) is attached to all 32 blocks. The four
global-attention blocks B7/B15/B23/B31 receive an additional Q-only residual
branch at r16 (alpha 32), so both branches use alpha/r = 2.
"""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


GLOBAL_ATTENTION_BLOCKS = {7, 15, 23, 31}
VALID_PROJECTIONS = {"q", "k", "v"}


class ProjectionResidualLoRALinear(nn.Module):
    """Frozen fused-QKV Linear + base fused LoRA + optional projection-only residual LoRA."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        base_rank: int = 8,
        base_alpha: float = 16.0,
        residual_projection: str | None = None,
        residual_rank: int = 16,
        residual_alpha: float = 32.0,
        dropout: float = 0.0,
        block_index: int = -1,
    ) -> None:
        super().__init__()
        if base_rank <= 0 or base_alpha <= 0:
            raise ValueError("base_rank and base_alpha must be positive")
        if residual_rank <= 0 or residual_alpha <= 0:
            raise ValueError("residual_rank and residual_alpha must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0,1)")
        if base.out_features % 3 != 0:
            raise ValueError(
                f"Fused QKV output dimension must be divisible by 3, got {base.out_features}"
            )
        if residual_projection is not None:
            residual_projection = residual_projection.lower()
            if residual_projection not in VALID_PROJECTIONS:
                raise ValueError(
                    f"residual_projection must be one of {sorted(VALID_PROJECTIONS)}, "
                    f"got {residual_projection!r}"
                )

        self.base = base
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.projection_dim = self.out_features // 3
        self.block_index = int(block_index)

        self.base_rank = int(base_rank)
        self.base_alpha = float(base_alpha)
        self.base_scaling = self.base_alpha / self.base_rank

        self.residual_projection = residual_projection
        self.residual_rank = int(residual_rank)
        self.residual_alpha = float(residual_alpha)
        self.residual_scaling = self.residual_alpha / self.residual_rank

        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        kwargs = {"device": base.weight.device, "dtype": base.weight.dtype}

        # Base fused-QKV LoRA on every block.
        self.base_lora_A = nn.Parameter(
            torch.empty(self.base_rank, self.in_features, **kwargs)
        )
        self.base_lora_B = nn.Parameter(
            torch.empty(self.out_features, self.base_rank, **kwargs)
        )
        nn.init.kaiming_uniform_(self.base_lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.base_lora_B)

        # Residual branch on the four global-attention blocks.
        if self.residual_projection is not None:
            self.res_lora_A = nn.Parameter(
                torch.empty(self.residual_rank, self.in_features, **kwargs)
            )
            self.res_lora_B = nn.Parameter(
                torch.empty(self.projection_dim, self.residual_rank, **kwargs)
            )
            nn.init.kaiming_uniform_(self.res_lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.res_lora_B)
        else:
            self.register_parameter("res_lora_A", None)
            self.register_parameter("res_lora_B", None)

        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

    @property
    def base_lora_parameters(self) -> int:
        return self.base_lora_A.numel() + self.base_lora_B.numel()

    @property
    def residual_lora_parameters(self) -> int:
        if self.res_lora_A is None:
            return 0
        return self.res_lora_A.numel() + self.res_lora_B.numel()

    @property
    def total_lora_parameters(self) -> int:
        return self.base_lora_parameters + self.residual_lora_parameters

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dropped = self.dropout(x)

        base_update = F.linear(
            F.linear(dropped, self.base_lora_A),
            self.base_lora_B,
        )
        output = self.base(x) + self.base_scaling * base_update

        if self.residual_projection is None:
            return output

        residual_update = F.linear(
            F.linear(dropped, self.res_lora_A),
            self.res_lora_B,
        )
        residual_update = self.residual_scaling * residual_update

        q, k, v = output.split(self.projection_dim, dim=-1)
        if self.residual_projection == "q":
            q = q + residual_update
        elif self.residual_projection == "k":
            k = k + residual_update
        else:
            v = v + residual_update
        return torch.cat((q, k, v), dim=-1)


def inject_projection_residual_lora(
    vit: nn.Module,
    *,
    projection: str,
    base_rank: int = 8,
    base_alpha: float = 16.0,
    residual_rank: int = 16,
    residual_alpha: float = 32.0,
    dropout: float = 0.0,
) -> List[dict]:
    """Inject base fused-QKV LoRA into every block and a projection residual into global blocks."""
    projection = projection.lower()
    if projection not in VALID_PROJECTIONS:
        raise ValueError(f"projection must be q/k/v, got {projection!r}")
    if len(vit.blocks) != 32:
        raise ValueError(f"Expected 32 SAM3 ViT blocks, got {len(vit.blocks)}")

    profile: List[dict] = []
    for block_index, block in enumerate(vit.blocks):
        native_block = getattr(block, "block", block)
        qkv = native_block.attn.qkv
        if not isinstance(qkv, nn.Linear):
            raise TypeError(
                f"Block {block_index} qkv must be nn.Linear before injection, "
                f"got {type(qkv).__name__}"
            )

        residual_projection = (
            projection if block_index in GLOBAL_ATTENTION_BLOCKS else None
        )
        wrapped = ProjectionResidualLoRALinear(
            qkv,
            base_rank=base_rank,
            base_alpha=base_alpha,
            residual_projection=residual_projection,
            residual_rank=residual_rank,
            residual_alpha=residual_alpha,
            dropout=dropout,
            block_index=block_index,
        )
        native_block.attn.qkv = wrapped

        profile.append(
            {
                "block": block_index,
                "attention_type": (
                    "global" if block_index in GLOBAL_ATTENTION_BLOCKS else "window"
                ),
                "base_rank": wrapped.base_rank,
                "base_alpha": wrapped.base_alpha,
                "base_scaling": wrapped.base_scaling,
                "residual_projection": wrapped.residual_projection,
                "residual_rank": (
                    wrapped.residual_rank if wrapped.residual_projection else 0
                ),
                "residual_alpha": (
                    wrapped.residual_alpha if wrapped.residual_projection else 0.0
                ),
                "residual_scaling": (
                    wrapped.residual_scaling if wrapped.residual_projection else 0.0
                ),
                "base_lora_parameters": wrapped.base_lora_parameters,
                "residual_lora_parameters": wrapped.residual_lora_parameters,
                "lora_parameters": wrapped.total_lora_parameters,
            }
        )
    return profile


__all__ = [
    "GLOBAL_ATTENTION_BLOCKS",
    "VALID_PROJECTIONS",
    "ProjectionResidualLoRALinear",
    "inject_projection_residual_lora",
]
