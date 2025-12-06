
"""HSA layer: Hierarchical Sparse Attention with MMF gating.

This is a *local* PyTorch implementation of the core idea.
In a real system, this would likely run behind a model server.
"""

from __future__ import annotations

from typing import Optional, Tuple
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class HSALayer(nn.Module):
    """Hierarchical Sparse Attention + Multi-scale Memory Fusion (MMF)."""

    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # Standard Q/K/V projections
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)

        # MMF gate: decides how much to trust LTM vs WM
        self.mmf_gate = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x: torch.Tensor,
        ltm_memory: torch.Tensor,
        hierarchy_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float]:
        """Forward pass.

        Args:
            x: [batch, seq_len, hidden_dim] - current working memory (WM).
            ltm_memory: [batch, ltm_seq, hidden_dim] - long-term memory (LTM).
            hierarchy_mask: [batch, seq_len, ltm_seq], 0/1 mask derived from graph.

        Returns:
            output: [batch, seq_len, hidden_dim]
            alpha_mean: scalar mean of alpha_t for observability.
        """
        bsz, seq_len, _ = x.size()
        _, ltm_len, _ = ltm_memory.size()

        # Project Q (only WM here), K/V from LTM for simplicity
        q = self.q_proj(x)  # [B, S, D]
        k = self.k_proj(ltm_memory)  # [B, L, D]
        v = self.v_proj(ltm_memory)  # [B, L, D]

        # Compute raw attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # [B, S, L]

        # Apply structural mask: where mask == 0, we set score to -inf
        if hierarchy_mask is not None:
            if hierarchy_mask.shape != scores.shape:
                raise ValueError(
                    f"hierarchy_mask shape {hierarchy_mask.shape} != scores shape {scores.shape}"
                )
            scores = scores.masked_fill(hierarchy_mask == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)  # [B, S, L]
        context_ltm = torch.matmul(attn_weights, v)  # [B, S, D]

        # MMF gating: how much LTM vs WM to use
        alpha_t = torch.sigmoid(self.mmf_gate(x))  # [B, S, 1]
        alpha_mean = float(alpha_t.mean().item())
        logger.debug("HSALayer alpha_t mean=%.4f", alpha_mean)

        # Fuse LTM context with WM (x)
        output = alpha_t * context_ltm + (1.0 - alpha_t) * x
        return output, alpha_mean
