"""
Cross-Scale Vector-Graph Rectified Flow Transformer.

Conditions polygonal 2-cell room vertex velocities on:
  - Continuous flow time t in [0, 1]
  - Semantic zone types & active room masks
  - Surrounding urban canyon microclimate boundary tokens (via Cross-Attention)
  - Intra-room cyclic boundary structure & inter-room spatial context
"""

from __future__ import annotations

import math

import torch
from torch import nn

from physarch.config import FlowModelConfig


class SinusoidalTimeEmbedding(nn.Module):
    """Standard Fourier time-step embedding for continuous flow time t in [0, 1]."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        args = t.unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.nn.functional.pad(emb, (0, 1))
        return self.proj(emb)


class CyclicPolygonConv(nn.Module):
    """Circular 1D convolution capturing local corner & edge tangent geometry."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=0, groups=1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, K, M, D]
        bsz, k_max, m_pts, dim = x.shape
        flat = x.reshape(bsz * k_max, m_pts, dim).transpose(1, 2)  # [B*K, D, M]
        padded = torch.cat([flat[:, :, -1:], flat, flat[:, :, :1]], dim=-1)
        out = self.conv(padded).transpose(1, 2).reshape(bsz, k_max, m_pts, dim)
        return self.norm(x + self.act(out))


class CrossScaleFlowBlock(nn.Module):
    """
    One cross-scale reasoning block:
      1. Cyclic boundary convolution along room polygon loops
      2. Cross-Attention from building tokens to Urban Canyon boundary sectors
      3. Global spatial Self-Attention across all active zone vertices
      4. AdaLN-modulated MLP conditioned on flow time t
    """

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.cyclic = CyclicPolygonConv(hidden_dim)

        self.norm_urban_q = nn.LayerNorm(hidden_dim)
        self.norm_urban_kv = nn.LayerNorm(hidden_dim)
        self.urban_cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )

        self.norm_self = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )

        self.norm_mlp = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        # FiLM / AdaLN scale & shift from flow time embedding
        self.time_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 4),
        )

    def forward(
        self,
        h: torch.Tensor,
        t_emb: torch.Tensor,
        urban_tokens: torch.Tensor,
        token_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        # h: [B, K, M, D], urban_tokens: [B, S, D], token_pad_mask: [B, K*M] True=masked
        bsz, k_max, m_pts, dim = h.shape
        h = self.cyclic(h)

        flat = h.reshape(bsz, k_max * m_pts, dim)
        scale1, shift1, scale2, shift2 = self.time_mod(t_emb).unsqueeze(1).chunk(4, dim=-1)

        # Cross-scale urban attention
        q = self.norm_urban_q(flat) * (1.0 + scale1) + shift1
        kv = self.norm_urban_kv(urban_tokens)
        urban_out, _ = self.urban_cross_attn(q, kv, kv, need_weights=False)
        flat = flat + urban_out

        # Global building self-attention
        q_self = self.norm_self(flat)
        self_out, _ = self.self_attn(
            q_self, q_self, q_self, key_padding_mask=token_pad_mask, need_weights=False
        )
        flat = flat + self_out

        # Time-conditioned feed-forward
        h_mlp = self.norm_mlp(flat) * (1.0 + scale2) + shift2
        flat = flat + self.mlp(h_mlp)
        return flat.reshape(bsz, k_max, m_pts, dim)


class CrossScaleFlowTransformer(nn.Module):
    """
    Predicts continuous velocity field v_theta(X_t, t, room_types, urban_context)
    for polygonal 2-cell building complexes.
    """

    def __init__(self, cfg: FlowModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim

        # Input features per vertex: (x, y, dx_prev, dy_prev, dx_next, dy_next, target_area, env_w, env_h) = 9 dims
        self.coord_embed = nn.Sequential(
            nn.Linear(9, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.room_type_embed = nn.Embedding(cfg.num_room_types, d)
        self.room_id_embed = nn.Embedding(cfg.max_rooms, d)
        self.vertex_pos_embed = nn.Embedding(cfg.vertices_per_room, d)
        self.time_embed = SinusoidalTimeEmbedding(d)

        # Urban canyon sector encoder (6 features -> hidden_dim)
        self.urban_embed = nn.Sequential(
            nn.Linear(6, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        self.blocks = nn.ModuleList(
            [CrossScaleFlowBlock(d, cfg.num_heads, cfg.dropout) for _ in range(cfg.num_layers)]
        )
        self.final_norm = nn.LayerNorm(d)
        self.velocity_head = nn.Linear(d, 2)
        nn.init.zeros_(self.velocity_head.weight)
        nn.init.zeros_(self.velocity_head.bias)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        room_types: torch.Tensor,
        room_mask: torch.Tensor,
        urban_features: torch.Tensor,
        target_areas: torch.Tensor | None = None,
        envelope_extents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x_t: [B, K, M, 2] noisy/intermediate room polygon vertices [m]
            t: [B] flow time in [0, 1]
            room_types: [B, K] int room semantic class
            room_mask: [B, K] bool True for active rooms
            urban_features: [B, S, 6] directional urban canyon context
            target_areas: [B, K] target room floor areas [m^2]
            envelope_extents: [B, 2] building half-width & half-depth [m]
        Returns:
            velocity: [B, K, M, 2] masked to zero on inactive rooms
        """
        bsz, k_max, m_pts, _ = x_t.shape
        device = x_t.device
        dtype = x_t.dtype

        # Relative cyclic edge geometry + architectural brief conditioning normalized to ~[0, 1]
        x_norm = x_t / 12.0
        x_prev = torch.roll(x_norm, shifts=1, dims=-2)
        x_next = torch.roll(x_norm, shifts=-1, dims=-2)

        t_area = (
            (target_areas / 40.0).clamp(0.0, 2.0)
            if target_areas is not None
            else torch.full((bsz, k_max), 0.35, device=device, dtype=dtype)
        )
        t_area_exp = t_area.view(bsz, k_max, 1, 1).expand(bsz, k_max, m_pts, 1)

        env = (
            (envelope_extents / 12.0).clamp(0.1, 1.5)
            if envelope_extents is not None
            else torch.full((bsz, 2), 0.75, device=device, dtype=dtype)
        )
        env_exp = env.view(bsz, 1, 1, 2).expand(bsz, k_max, m_pts, 2)

        vert_feats = torch.cat(
            [x_norm, x_norm - x_prev, x_next - x_norm, t_area_exp, env_exp], dim=-1
        )  # [B, K, M, 9]

        h = self.coord_embed(vert_feats)
        type_clamped = room_types.clamp(min=0, max=self.cfg.num_room_types - 1)
        h = h + self.room_type_embed(type_clamped).unsqueeze(2)

        r_ids = torch.arange(k_max, device=device)
        v_ids = torch.arange(m_pts, device=device)
        h = h + self.room_id_embed(r_ids).view(1, k_max, 1, -1)
        h = h + self.vertex_pos_embed(v_ids).view(1, 1, m_pts, -1)

        t_emb = self.time_embed(t)
        urban_tokens = self.urban_embed(urban_features)  # [B, S, D]

        # MultiheadAttention key_padding_mask expects True where tokens are ignored
        token_pad_mask = ~room_mask.unsqueeze(-1).expand(bsz, k_max, m_pts).reshape(bsz, k_max * m_pts)

        for block in self.blocks:
            h = block(h, t_emb, urban_tokens, token_pad_mask)

        vel = self.velocity_head(self.final_norm(h)) * 12.0
        return vel * room_mask.unsqueeze(-1).unsqueeze(-1).to(vel.dtype)
