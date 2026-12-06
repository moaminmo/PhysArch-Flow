"""
Differentiable architectural code-compliance operators and spectral reachability.

Includes:
  1. Winding-number + penetration-depth polygon non-overlap (works for concave/L-shapes).
  2. Site boundary containment and minimum habitable/service room area & clear-width bounds.
  3. Structural wall orthogonality regularization.
  4. Spectral fire-egress connectivity via the Fiedler eigenvalue lambda_2(L_egress).
  5. Mandatory exterior daylight facade exposure on habitable rooms.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from physarch.config import CodeComplianceConfig
from physarch.topology.cell_complex import (
    DAYLIGHT_REQUIRED_MASK,
    HABITABLE_MASK,
    PolygonGeometry,
    WallIncidence,
)


@dataclass
class CodeComplianceReport:
    """Differentiable code-compliance losses and discrete violation metrics."""

    overlap_loss: torch.Tensor          # [B]
    containment_loss: torch.Tensor      # [B]
    area_width_loss: torch.Tensor       # [B]
    egress_spectral_loss: torch.Tensor  # [B]
    daylight_facade_loss: torch.Tensor  # [B]
    orthogonality_loss: torch.Tensor    # [B]
    fiedler_values: torch.Tensor        # [B] lambda_2 of egress Laplacian
    total_code_loss: torch.Tensor       # [B]
    is_compliant: torch.Tensor          # [B] bool summary for discrete CVR evaluation


def _point_to_polygon_penetration(
    probes: torch.Tensor,
    target_polys: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Compute smooth signed penetration of probe points `probes` [B, K, Q, 2]
    inside target polygons `target_polys` [B, K, M, 2].
    Returns penetration matrix [B, K_probe, K_target] (0 when outside).
    """
    v0 = target_polys                                       # [B, K, M, 2]
    v1 = torch.roll(target_polys, shifts=-1, dims=-2)       # [B, K, M, 2]

    # Broadcast probes [B, K_p, 1, Q, 1, 2] against edges [B, 1, K_t, 1, M, 2]
    p = probes[:, :, None, :, None, :]
    a = v0[:, None, :, None, :, :]
    b = v1[:, None, :, None, :, :]

    pa = a - p
    pb = b - p
    cross = pa[..., 0] * pb[..., 1] - pa[..., 1] * pb[..., 0]
    dot = pa[..., 0] * pb[..., 0] + pa[..., 1] * pb[..., 1]
    angles = torch.atan2(cross, dot + eps)                  # [B, Kp, Kt, Q, M]
    winding = angles.sum(dim=-1) / (2.0 * torch.pi)         # ~ +-1 inside, ~0 outside
    inside_prob = torch.sigmoid((winding.abs() - 0.5) * 14.0)

    # Distance from probe p to edge segment ab
    ab = b - a
    ab_len2 = (ab.square()).sum(dim=-1) + eps
    t = torch.clamp(((p - a) * ab).sum(dim=-1) / ab_len2, min=0.0, max=1.0)
    proj = a + t.unsqueeze(-1) * ab
    dist_to_edge = torch.sqrt((p - proj).square().sum(dim=-1) + eps)  # [B, Kp, Kt, Q, M]
    min_edge_dist = dist_to_edge.min(dim=-1).values                   # [B, Kp, Kt, Q]

    penetration = (inside_prob * min_edge_dist).mean(dim=-1)          # [B, Kp, Kt]
    return penetration


def evaluate_code_compliance(
    vertices: torch.Tensor,
    geom: PolygonGeometry,
    incidence: WallIncidence,
    room_types: torch.Tensor,
    room_mask: torch.Tensor,
    cfg: CodeComplianceConfig,
    envelope_extents: torch.Tensor | None = None,
    target_areas: torch.Tensor | None = None,
) -> CodeComplianceReport:
    """
    Evaluate all differentiable architectural code and topological reachability losses.
    """
    bsz, k_max, _m_pts, _ = vertices.shape
    device = vertices.device
    dtype = vertices.dtype
    active = room_mask.to(dtype)

    # 1. Polygon non-overlap via inward-offset edge midpoints (safe for narrow corridors & L-shapes)
    inward_mid = geom.edge_midpoints - 0.18 * geom.edge_normals  # [B, K, M, 2]
    inward_vert = vertices - 0.12 * 0.5 * (
        geom.edge_normals + torch.roll(geom.edge_normals, shifts=1, dims=-2)
    )
    probes = torch.cat([inward_mid, inward_vert], dim=2)        # [B, K, 2*M, 2]

    pen = _point_to_polygon_penetration(probes, vertices)   # [B, K, K]
    # Add soft AABB overlap gated by winding penetration to separate nested rooms cleanly
    xy_min_p = vertices.min(dim=-2).values                 # [B, K, 2]
    xy_max_p = vertices.max(dim=-2).values                 # [B, K, 2]
    ix_min = torch.maximum(xy_min_p.unsqueeze(2), xy_min_p.unsqueeze(1))
    ix_max = torch.minimum(xy_max_p.unsqueeze(2), xy_max_p.unsqueeze(1))
    aabb_inter = F.relu(ix_max - ix_min)
    aabb_overlap = aabb_inter[..., 0] * aabb_inter[..., 1] # [B, K, K]

    pair_mask = active.unsqueeze(2) * active.unsqueeze(1)
    off_diag = (1.0 - torch.eye(k_max, device=device, dtype=dtype)).unsqueeze(0)
    pen_combined = pen + 0.15 * torch.sqrt(aabb_overlap + 1e-6) * (pen > 1e-3).to(dtype)
    pen_masked = pen_combined * pair_mask * off_diag
    overlap_loss = pen_masked.sum(dim=(1, 2))

    # 2. Building footprint / site boundary containment
    bounds = (
        envelope_extents.view(bsz, 1, 1, 2)
        if envelope_extents is not None
        else torch.full((bsz, 1, 1, 2), cfg.site_half_extent_m, device=device, dtype=dtype)
    )
    excess_bound = F.relu(vertices.abs() - bounds)
    containment_loss = (excess_bound.square().sum(dim=(-1, -2)) * active).sum(dim=-1)

    # 3. Minimum room area, target brief area adherence, orientation positivity, & clear width
    hab_table = torch.tensor(HABITABLE_MASK, device=device, dtype=dtype)
    type_clamped = room_types.clamp(min=0, max=len(HABITABLE_MASK) - 1)
    is_hab = hab_table[type_clamped]
    min_areas = torch.where(
        is_hab > 0.5,
        torch.full_like(geom.areas, cfg.min_habitable_area_m2),
        torch.full_like(geom.areas, cfg.min_service_area_m2),
    )
    if target_areas is not None:
        min_areas = torch.minimum(min_areas, torch.clamp(target_areas * 0.85, min=1.5))
    area_deficit = F.relu(min_areas - geom.areas) / torch.clamp(min_areas, min=1.0)
    area_brief_err = (
        ((geom.areas - target_areas) / torch.clamp(target_areas, min=2.0)).square()
        if target_areas is not None
        else torch.zeros_like(geom.areas)
    )
    # Prevent collapsed/inverted CW polygons
    inversion_pen = F.relu(0.5 - geom.signed_areas)

    # Hydraulic diameter proxy: 4 * A / P approximates minimum room width for rectangles
    eff_width = 4.0 * geom.areas / (geom.perimeters + 1e-4)
    width_deficit = F.relu(cfg.min_clear_width_m - eff_width) / cfg.min_clear_width_m

    # Aspect ratio bound via bounding box: tighter compactness (<=2.3) for habitable zones
    xy_min = vertices.min(dim=-2).values
    xy_max = vertices.max(dim=-2).values
    span = torch.clamp(xy_max - xy_min, min=0.1)
    ratio = torch.maximum(span[..., 0] / span[..., 1], span[..., 1] / span[..., 0])
    max_ratio_per_room = torch.where(
        is_hab > 0.5,
        torch.full_like(ratio, min(2.3, cfg.max_aspect_ratio)),
        torch.full_like(ratio, cfg.max_aspect_ratio),
    )
    aspect_pen = F.relu(ratio - max_ratio_per_room)

    active_count = torch.clamp(active.sum(dim=-1), min=1.0)
    area_width_loss = (
        (
            (
                area_deficit.square()
                + 4.5 * area_brief_err
                + 0.5 * inversion_pen
                + width_deficit.square()
                + 0.2 * aspect_pen
            )
            * active
        ).sum(dim=-1)
        / active_count
    )

    # 4. Structural wall orthogonality: sin^2(2 * theta) = 4 * tx^2 * ty^2
    tx, ty = geom.edge_tangents[..., 0], geom.edge_tangents[..., 1]
    ortho_err = 4.0 * (tx * ty).square()
    orthogonality_loss = ((ortho_err.mean(dim=-1)) * active).sum(dim=-1) / active_count

    # 5. Spectral fire-egress connectivity + multi-scale wall-to-wall cohesion
    # Coarse proximity graph captures separated rooms up to ~2.5m gap and pulls them into
    # exact wall-to-wall contact where fine door_adj activates.
    door_adj = torch.sigmoid((incidence.shared_lengths - 0.85) / 0.12)
    door_adj = 0.5 * (door_adj + door_adj.transpose(1, 2)) * off_diag

    # Smooth edge-midpoint pairwise gap [B, K, K] for long-range topological cohesion.
    # Tight 0.65m kernel ensures rooms are pulled cleanly into the 0.25m wall-contact zone.
    mids_a = geom.edge_midpoints.unsqueeze(2).unsqueeze(4)     # [B, K, 1, M, 1, 2]
    mids_b = geom.edge_midpoints.unsqueeze(1).unsqueeze(3)     # [B, 1, K, 1, M, 2]
    edge_dists = torch.sqrt(((mids_a - mids_b).square()).sum(dim=-1) + 1e-6)  # [B, K, K, M, M]
    min_room_gap = edge_dists.amin(dim=(-1, -2))               # [B, K, K]
    coarse_adj = torch.exp(-0.5 * (min_room_gap / 0.65).square()) * off_diag

    # Encourage every active room to touch at least one neighbor wall-to-wall
    eye_inf = torch.eye(k_max, device=device, dtype=dtype).unsqueeze(0) * 1e4
    inactive_pen = (1.0 - active).unsqueeze(1) * 1e4
    nearest_gap = (min_room_gap + eye_inf + inactive_pen).amin(dim=-1)  # [B, K]
    contact_gap_loss = (nearest_gap.square() * active).sum(dim=-1) / active_count

    fiedler_list = []
    coarse_fiedler_list = []
    for b in range(bsz):
        idx = torch.nonzero(room_mask[b], as_tuple=False).squeeze(-1)
        if idx.numel() < 2:
            one = torch.tensor(1.0, device=device, dtype=dtype)
            fiedler_list.append(one)
            coarse_fiedler_list.append(one)
            continue
        adj_sub = door_adj[b][idx][:, idx]
        deg = torch.diag(adj_sub.sum(dim=-1))
        lap = deg - adj_sub + 1e-6 * torch.eye(idx.numel(), device=device, dtype=dtype)
        fiedler_list.append(torch.linalg.eigvalsh(lap)[1])

        c_sub = coarse_adj[b][idx][:, idx]
        c_deg = torch.diag(c_sub.sum(dim=-1))
        c_lap = c_deg - c_sub + 1e-6 * torch.eye(idx.numel(), device=device, dtype=dtype)
        coarse_fiedler_list.append(torch.linalg.eigvalsh(c_lap)[1])

    fiedler_values = torch.stack(fiedler_list, dim=0)
    coarse_fiedler = torch.stack(coarse_fiedler_list, dim=0)
    egress_spectral_loss = (
        F.relu(cfg.min_egress_fiedler_value - fiedler_values) / cfg.min_egress_fiedler_value
        + 1.5 * F.relu(0.55 - coarse_fiedler) / 0.55
        + 0.8 * contact_gap_loss
    )

    # 6. Daylight facade exposure on habitable rooms
    dl_table = torch.tensor(DAYLIGHT_REQUIRED_MASK, device=device, dtype=dtype)
    dl_req = dl_table[type_clamped] * active
    ext_shortfall = F.relu(cfg.min_exterior_exposure_m - incidence.exterior_total) / max(
        cfg.min_exterior_exposure_m, 1e-3
    )
    daylight_facade_loss = (ext_shortfall.square() * dl_req).sum(dim=-1) / torch.clamp(
        dl_req.sum(dim=-1), min=1.0
    )

    total_code_loss = (
        3.5 * overlap_loss
        + 1.0 * containment_loss
        + 1.5 * area_width_loss
        + 2.5 * egress_spectral_loss
        + 1.5 * daylight_facade_loss
        + 0.6 * orthogonality_loss
    )

    # Discrete compliance threshold for CVR benchmark metric
    is_compliant = (
        (overlap_loss < 0.25)
        & (containment_loss < 0.05)
        & (fiedler_values >= 0.5 * cfg.min_egress_fiedler_value)
        & (daylight_facade_loss < 0.05)
    )

    return CodeComplianceReport(
        overlap_loss=overlap_loss,
        containment_loss=containment_loss,
        area_width_loss=area_width_loss,
        egress_spectral_loss=egress_spectral_loss,
        daylight_facade_loss=daylight_facade_loss,
        orthogonality_loss=orthogonality_loss,
        fiedler_values=fiedler_values,
        total_code_loss=total_code_loss,
        is_compliant=is_compliant,
    )


def proximal_code_projection(
    vertices: torch.Tensor,
    room_types: torch.Tensor,
    room_mask: torch.Tensor,
    cfg: CodeComplianceConfig,
    steps: int = 25,
    step_size: float = 0.12,
    envelope_extents: torch.Tensor | None = None,
    target_areas: torch.Tensor | None = None,
    urban: object | None = None,
    phys_cfg: object | None = None,
    phys_weight: float = 0.25,
) -> torch.Tensor:
    """
    Inference-time physics-aware proximal gradient projection onto the code-compliant
    geometric manifold (boundary clamping + non-overlap, egress & urban thermal coherence).
    """
    bounds = (
        envelope_extents.view(vertices.shape[0], 1, 1, 2).to(vertices.device)
        if envelope_extents is not None
        else cfg.site_half_extent_m
    )
    if steps <= 0:
        return torch.clamp(vertices, min=-bounds, max=bounds)

    from physarch.physics.thermal_rc import evaluate_thermal_daylight_physics
    from physarch.topology.cell_complex import compute_polygon_geometry, compute_wall_incidence

    x = vertices.detach().clone()
    for _ in range(steps):
        x.requires_grad_(True)
        geom = compute_polygon_geometry(x, room_mask=room_mask)
        inc = compute_wall_incidence(x, geom, room_mask=room_mask)
        rep = evaluate_code_compliance(
            x,
            geom,
            inc,
            room_types,
            room_mask,
            cfg,
            envelope_extents=envelope_extents,
            target_areas=target_areas,
        )
        loss = rep.total_code_loss.sum()
        if urban is not None and phys_cfg is not None and phys_weight > 0.0:
            phys = evaluate_thermal_daylight_physics(
                geom,
                inc,
                urban,  # type: ignore[arg-type]
                room_types,
                room_mask,
                phys_cfg,  # type: ignore[arg-type]
                target_areas=target_areas,
            )
            loss = loss + phys_weight * phys.physics_loss.sum()
        (grad,) = torch.autograd.grad(loss, x)
        with torch.no_grad():
            grad_norm = grad.norm(dim=-1, keepdim=True).clamp(min=1.0)
            x = x - step_size * (grad / grad_norm)
            x = torch.clamp(x, min=-bounds, max=bounds)
            x = x * room_mask.unsqueeze(-1).unsqueeze(-1).to(x.dtype)
    return x.detach()
