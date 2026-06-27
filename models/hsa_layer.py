"""HSA layer: Hierarchical Sparse Attention with cross-layer residuals and MMF gating.

Implements the HSM-LCR paper (§2.1–2.2):
  - L-level hierarchy (default L=3: sentence → paragraph → chapter)
  - Sparse structure-aware attention per level (Eq. 1)
  - Cross-layer residual propagation: H^l = A^l + λ·W^{l,l-1}·H^{l-1} (Eq. 2)
  - MMF gating: αt = σ(Wq·Qt) blending WM context with LTM retrieval (Eq. 3)
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class HSALevel(nn.Module):
    """Single hierarchy level: sparse attention + optional cross-level residual."""

    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        hierarchy_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sparse self-attention within level.

        Args:
            x: [B, S, D]
            hierarchy_mask: [B, S, S] — 0 outside neighborhood → -inf

        Returns:
            [B, S, D]
        """
        B, S, D = x.shape
        H, Dh = self.num_heads, self.head_dim

        q = self.q_proj(x).view(B, S, H, Dh).transpose(1, 2)  # [B, H, S, Dh]
        k = self.k_proj(x).view(B, S, H, Dh).transpose(1, 2)
        v = self.v_proj(x).view(B, S, H, Dh).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (Dh ** 0.5)  # [B, H, S, S]

        if hierarchy_mask is not None:
            # Expand mask over heads
            mask = hierarchy_mask.unsqueeze(1)  # [B, 1, S, S]
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)  # handle all-inf rows (empty neighborhoods)
        out = torch.matmul(attn, v)  # [B, H, S, Dh]
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.out_proj(out)


class HSAStack(nn.Module):
    """L-level HSA stack with cross-layer residual coupling (Eq. 2).

    H^1 = Attn_1(x)
    H^l = Attn_l(H^{l-1}) + λ · cross_proj[l](H^{l-1}),  l ≥ 2
    """

    def __init__(self, hidden_dim: int, num_heads: int, num_levels: int = 3, lambda_residual: float = 0.5) -> None:
        super().__init__()
        self.num_levels = num_levels
        self.lambda_residual = lambda_residual

        self.levels = nn.ModuleList([
            HSALevel(hidden_dim, num_heads) for _ in range(num_levels)
        ])
        # W^{l, l-1}: cross-level projection (one per level starting from l=2)
        self.cross_proj = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_levels - 1)
        ])

    def forward(
        self,
        x: torch.Tensor,
        masks: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Run L-level HSA with residual coupling.

        Args:
            x: [B, S, D] — input (sentence-level tokens)
            masks: list of L optional [B, S, S] masks, one per level.
                   None entries skip masking for that level.

        Returns:
            H^L: [B, S, D] — top-level representation
        """
        if masks is None:
            masks = [None] * self.num_levels

        H = self.levels[0](x, masks[0])  # H^1

        for l in range(1, self.num_levels):
            A_l = self.levels[l](H, masks[l])
            residual = self.lambda_residual * self.cross_proj[l - 1](H)
            H = A_l + residual  # Eq. 2

        return H


class HSALayer(nn.Module):
    """Full HSM-LCR layer: L-level HSA stack + Multi-Level Memory Fusion (MMF).

    Combines hierarchical sparse attention (§2.1) with working/long-term
    memory fusion (§2.2) via a learned gate αt = σ(Wq · Qt).
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_levels: int = 3,
        lambda_residual: float = 0.5,
    ) -> None:
        super().__init__()
        self.hsa_stack = HSAStack(hidden_dim, num_heads, num_levels, lambda_residual)

        # LTM cross-attention: Q from WM, K/V from LTM
        self.ltm_q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.ltm_k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.ltm_v_proj = nn.Linear(hidden_dim, hidden_dim)

        # MMF gate: αt = σ(Wq · Qt)  (paper Eq. 3)
        self.mmf_gate = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        ltm_memory: torch.Tensor,
        hierarchy_masks: Optional[List[Optional[torch.Tensor]]] = None,
        ltm_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        """Forward pass.

        Args:
            x: [B, S, D] — current working memory (WM) / sentence tokens.
            ltm_memory: [B, L_ltm, D] — long-term memory key-value store.
            hierarchy_masks: per-level [B, S, S] structural masks (None = dense).
            ltm_mask: [B, S, L_ltm] optional mask for LTM retrieval.

        Returns:
            output: [B, S, D] — fused representation.
            alpha_mean: float — mean gate value for observability.
        """
        # Stage 1: L-level hierarchical sparse attention on WM (Eq. 1–2)
        wm_context = self.hsa_stack(x, hierarchy_masks)  # [B, S, D]

        # Stage 2: LTM cross-attention retrieval (Eq. 4)
        B, S, D = wm_context.shape
        Lltm = ltm_memory.size(1)
        Dh = D // self.hsa_stack.levels[0].num_heads

        q = self.ltm_q_proj(wm_context)   # [B, S, D]
        k = self.ltm_k_proj(ltm_memory)   # [B, Lltm, D]
        v = self.ltm_v_proj(ltm_memory)   # [B, Lltm, D]

        ltm_scores = torch.matmul(q, k.transpose(-2, -1)) / (Dh ** 0.5)  # [B, S, Lltm]
        if ltm_mask is not None:
            ltm_scores = ltm_scores.masked_fill(ltm_mask == 0, float("-inf"))
        ltm_attn = F.softmax(ltm_scores, dim=-1)
        ltm_attn = torch.nan_to_num(ltm_attn, nan=0.0)
        ltm_context = torch.matmul(ltm_attn, v)  # [B, S, D]

        # Stage 3: MMF gating — αt = σ(Wq · Qt), Eq. 3
        alpha_t = torch.sigmoid(self.mmf_gate(wm_context))  # [B, S, 1]
        alpha_mean = float(alpha_t.mean().item())
        logger.debug("HSALayer alpha_t mean=%.4f", alpha_mean)

        # Fuse: Mt = αt · Attn(WM) + (1-αt) · Ret(LTM)
        output = alpha_t * wm_context + (1.0 - alpha_t) * ltm_context
        return output, alpha_mean
