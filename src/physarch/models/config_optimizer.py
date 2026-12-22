"""
Multi-Objective Gradient Conflict Resolution (PCGrad, Standard ConFIG, and
Hierarchical Norm-Preserving Tangent-ConFIG).

Resolves opposing gradient directions across generative flow-matching fidelity,
embedded building physics residuals, and architectural code compliance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

MergeMethod = Literal["tangent_config", "std_config", "pcgrad"]


@dataclass
class ConFIGStats:
    """Diagnostics for multi-objective gradient alignment during training."""

    cosine_fm_phys: float
    cosine_fm_code: float
    cosine_phys_code: float
    merged_norm: float
    had_conflict: bool
    all_aligned: bool = True


def _flatten_grads(
    grads: list[torch.Tensor | None],
    params: list[torch.nn.Parameter],
) -> torch.Tensor:
    parts = []
    for g, p in zip(grads, params):
        if g is None:
            parts.append(torch.zeros_like(p).reshape(-1))
        else:
            parts.append(g.reshape(-1))
    return torch.cat(parts)


def _pcgrad_direction(g_active: list[torch.Tensor], eps: float) -> torch.Tensor:
    """Project out opposing components per task against companion tasks (Yu et al., 2020)."""
    proj_cols: list[torch.Tensor] = []
    for idx_i, gi in enumerate(g_active):
        gi_mod = gi.clone()
        for idx_j, gj in enumerate(g_active):
            if idx_i == idx_j:
                continue
            dot_ij = torch.dot(gi_mod, gj)
            if dot_ij < 0.0:
                gi_mod = gi_mod - (dot_ij / (gj.square().sum() + eps)) * gj
        proj_cols.append(gi_mod)
    return torch.stack(proj_cols, dim=0).sum(dim=0)


def _std_config_direction(
    g_active: list[torch.Tensor],
    u_cols: list[torch.Tensor],
    active_weights: list[float],
    eps: float,
) -> torch.Tensor:
    """
    Standard unit-normalized dual-Gram ConFIG direction (Liu et al., ICLR 2025).

    Solves (U^T U + ridge * I) alpha = w over unit-normalized gradients U and
    scales the resulting conflict-free direction by the sum of positive task projections.
    """
    u_mat = torch.stack(u_cols, dim=1)  # [D, N_active]
    gram = u_mat.transpose(0, 1) @ u_mat
    n_act = len(u_cols)
    reg = 1e-4 * torch.eye(n_act, device=gram.device, dtype=gram.dtype)
    rhs = torch.tensor(active_weights, device=gram.device, dtype=gram.dtype)
    try:
        alpha = torch.linalg.solve(gram + reg, rhs)
    except RuntimeError:
        alpha = torch.linalg.lstsq(gram + reg, rhs.unsqueeze(-1)).solution.squeeze(-1)

    d_dir = u_mat @ alpha
    d_unit = d_dir / (d_dir.norm() + eps)
    proj_sum = sum(torch.dot(gi, d_unit).clamp(min=0.0) for gi in g_active)
    return proj_sum * d_unit


def _tangent_config_direction(g_active: list[torch.Tensor], eps: float) -> torch.Tensor:
    """
    Hierarchical Norm-Preserving Tangent-ConFIG.

    Projects destructive opposing components in reverse constraint priority
    (code -> physics -> flow) while preserving natural quadratic restoring magnitudes,
    followed by dual half-space repair across obtuse multi-way cones.
    """
    proj_cols: list[torch.Tensor] = []
    for idx_i, gi in enumerate(g_active):
        gi_mod = gi.clone()
        for idx_j in reversed(range(len(g_active))):
            if idx_i == idx_j:
                continue
            gj = g_active[idx_j]
            dot_ij = torch.dot(gi_mod, gj)
            if dot_ij < 0.0:
                gi_mod = gi_mod - (dot_ij / (gj.square().sum() + eps)) * gj
        proj_cols.append(gi_mod)

    merged = torch.stack(proj_cols, dim=0).sum(dim=0)
    for gj in reversed(g_active):
        dot_mj = torch.dot(merged, gj)
        if dot_mj < 0.0:
            merged = merged - (dot_mj / (gj.square().sum() + eps)) * gj
    return merged


def compute_config_direction(
    grad_vectors: list[torch.Tensor],
    weights: list[float] | None = None,
    eps: float = 1e-8,
    merge_method: MergeMethod = "tangent_config",
) -> tuple[torch.Tensor, ConFIGStats]:
    """Compute a conflict-resolved multi-task update direction and alignment diagnostics."""
    n_tasks = len(grad_vectors)
    if n_tasks == 0:
        raise ValueError("grad_vectors must be non-empty.")

    if weights is None:
        weights = [1.0] * n_tasks

    norms = [g.norm() for g in grad_vectors]
    active_idx = [i for i, n in enumerate(norms) if n.item() > 1e-10]

    def safe_cos(a: torch.Tensor, b: torch.Tensor) -> float:
        na, nb = a.norm(), b.norm()
        if na.item() < 1e-10 or nb.item() < 1e-10:
            return 1.0
        return float(torch.dot(a, b) / (na * nb))

    c01 = safe_cos(grad_vectors[0], grad_vectors[1]) if n_tasks >= 2 else 1.0
    c02 = safe_cos(grad_vectors[0], grad_vectors[2]) if n_tasks >= 3 else 1.0
    c12 = safe_cos(grad_vectors[1], grad_vectors[2]) if n_tasks >= 3 else 1.0
    had_conflict = min(c01, c02, c12) < 0.0

    if not active_idx:
        zero = torch.zeros_like(grad_vectors[0])
        return zero, ConFIGStats(c01, c02, c12, 0.0, False)

    if len(active_idx) == 1:
        idx = active_idx[0]
        d = weights[idx] * grad_vectors[idx]
        return d, ConFIGStats(c01, c02, c12, float(d.norm().item()), had_conflict)

    if merge_method == "tangent_config" and len(active_idx) == 2 and active_idx[0] == 0:
        g0, g1 = grad_vectors[0], grad_vectors[1]
        n0, n1 = norms[0], norms[1]
        u0, u1 = g0 / (n0 + eps), g1 / (n1 + eps)
        cos_01 = torch.dot(u0, u1)
        if cos_01.item() >= 0.0:
            d = weights[0] * u0 + weights[1] * u1
        else:
            o0 = u0 - cos_01 * u1
            o1 = u1 - cos_01 * u0
            o0 = o0 / (o0.norm() + eps)
            o1 = o1 / (o1.norm() + eps)
            d = weights[0] * o0 + weights[1] * o1
        d_unit = d / (d.norm() + eps)
        proj_sum = torch.dot(g0, d_unit).clamp(min=0.0) + torch.dot(g1, d_unit).clamp(min=0.0)
        merged = proj_sum.clamp(min=0.5 * n0) * d_unit
        all_aligned = bool(
            torch.dot(merged, u0).item() >= -1e-6 and torch.dot(merged, u1).item() >= -1e-6
        )
        return merged, ConFIGStats(c01, c02, c12, float(merged.norm().item()), had_conflict, all_aligned)

    u_cols = [grad_vectors[i] / (norms[i] + eps) for i in active_idx]
    g_active = [weights[i] * grad_vectors[i] for i in active_idx]
    active_weights = [weights[i] for i in active_idx]

    if merge_method == "pcgrad":
        merged = _pcgrad_direction(g_active, eps)
    elif merge_method == "std_config":
        merged = _std_config_direction(g_active, u_cols, active_weights, eps)
    else:
        merged = _tangent_config_direction(g_active, eps)

    all_aligned = all(torch.dot(merged, u_col).item() >= -1e-5 for u_col in u_cols)
    return merged, ConFIGStats(c01, c02, c12, float(merged.norm().item()), had_conflict, all_aligned)


def merge_gradients_config(
    model: torch.nn.Module,
    losses: list[torch.Tensor],
    weights: list[float] | None = None,
    merge_method: MergeMethod = "tangent_config",
) -> ConFIGStats:
    """
    Compute task-wise gradients via autograd, merge them using the selected
    conflict-resolution strategy, and write the result directly into `param.grad`.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    task_grads: list[torch.Tensor] = []

    for idx, loss in enumerate(losses):
        retain = idx < len(losses) - 1
        grads = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
        task_grads.append(_flatten_grads(list(grads), params))

    merged, stats = compute_config_direction(
        task_grads, weights=weights, merge_method=merge_method
    )

    offset = 0
    for p in params:
        numel = p.numel()
        p.grad = merged[offset : offset + numel].view_as(p).detach().clone()
        offset += numel

    return stats
