"""
Quantitative benchmark evaluation suite for PhysArch-Flow.

Measures:
  - Constraint Violation Rate (CVR %)
  - Building Energy Use Intensity (EUI [kWh/(m^2*day)])
  - Thermal Discomfort Degree-Hours [C*h]
  - Habitable Daylight Deficit [-]
  - Spectral Egress Connectivity (Fiedler lambda_2 & connected %)
  - Cross-Scale Urban Adaptation Gain (UAG): matched vs. permuted urban canyons
    with paired Wilcoxon signed-rank significance p-value.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from scipy.stats import wilcoxon
from shapely.geometry import Polygon

from physarch.config import ExperimentConfig
from physarch.constraints.code_compliance import evaluate_code_compliance
from physarch.physics.thermal_rc import evaluate_thermal_daylight_physics
from physarch.topology.cell_complex import compute_polygon_geometry, compute_wall_incidence
from physarch.urban.microclimate import UrbanBoundaryField, build_urban_boundary_field


@dataclass
class BenchmarkReport:
    method_name: str
    cvr_percent: float
    eui_mean: float
    eui_std: float
    discomfort_dh_mean: float
    daylight_deficit_mean: float
    fiedler_mean: float
    egress_connected_percent: float
    orthogonality_error_mean: float
    area_mae_m2: float
    urban_adaptation_gain_pct: float
    uag_p_value: float
    latency_ms_per_plan: float = 0.0
    diversity_m: float = 0.0

    def to_dict(self) -> dict[str, float | str]:
        return {
            "method": self.method_name,
            "cvr_pct": round(self.cvr_percent, 2),
            "eui_mean": round(self.eui_mean, 4),
            "eui_std": round(self.eui_std, 4),
            "discomfort_dh": round(self.discomfort_dh_mean, 3),
            "daylight_deficit": round(self.daylight_deficit_mean, 4),
            "fiedler_lambda2": round(self.fiedler_mean, 4),
            "egress_connected_pct": round(self.egress_connected_percent, 2),
            "ortho_error": round(self.orthogonality_error_mean, 4),
            "area_mae_m2": round(self.area_mae_m2, 3),
            "uag_pct": round(self.urban_adaptation_gain_pct, 2),
            "uag_p_value": float(self.uag_p_value),
            "latency_ms": round(self.latency_ms_per_plan, 2),
            "diversity_m": round(self.diversity_m, 3),
        }


@torch.no_grad()
def evaluate_generated_batch(
    method_name: str,
    vertices: torch.Tensor,
    room_types: torch.Tensor,
    room_mask: torch.Tensor,
    horizon_angles: torch.Tensor,
    wind_dirs: torch.Tensor,
    uhi_offsets: torch.Tensor,
    cfg: ExperimentConfig,
    envelope_extents: torch.Tensor | None = None,
    target_areas: torch.Tensor | None = None,
    latency_ms_per_plan: float = 0.0,
    diversity_m: float = 0.0,
) -> BenchmarkReport:
    """Evaluate a batch of generated floorplans across physics, code, and urban adaptation."""
    device = vertices.device
    horizon_angles = horizon_angles.to(device)
    wind_dirs = wind_dirs.to(device)
    uhi_offsets = uhi_offsets.to(device)
    env_dev = envelope_extents.to(device) if envelope_extents is not None else None
    t_areas_dev = target_areas.to(device) if target_areas is not None else None
    urban_matched: UrbanBoundaryField = build_urban_boundary_field(
        horizon_angles, cfg.urban, wind_dirs, uhi_offsets
    )

    geom = compute_polygon_geometry(vertices, room_mask=room_mask)
    inc = compute_wall_incidence(vertices, geom, room_mask=room_mask)
    phys = evaluate_thermal_daylight_physics(
        geom, inc, urban_matched, room_types, room_mask, cfg.physics
    )
    code = evaluate_code_compliance(
        vertices,
        geom,
        inc,
        room_types,
        room_mask,
        cfg.code,
        envelope_extents=env_dev,
        target_areas=t_areas_dev,
    )

    # Directional Urban Adaptation Gain (UAG): hold canyon depth (H/W), ambient temp, and UHI fixed
    # while rotating building-surrounding horizon & wind orientation orthogonally by 90 degrees.
    bsz = vertices.shape[0]
    n_sec = horizon_angles.shape[-1]
    shift_sec = max(1, n_sec // 4)
    horizon_rot90 = torch.roll(horizon_angles, shifts=shift_sec, dims=-1)
    wind_rot90 = torch.remainder(wind_dirs + 0.5 * torch.pi, 2.0 * torch.pi)
    urban_mismatched = build_urban_boundary_field(
        horizon_rot90,
        cfg.urban,
        wind_rot90,
        uhi_offsets,
    )
    phys_perm = evaluate_thermal_daylight_physics(
        geom, inc, urban_mismatched, room_types, room_mask, cfg.physics
    )
    matched_loss = phys.physics_loss.detach().cpu().numpy()
    perm_loss = phys_perm.physics_loss.detach().cpu().numpy()
    gain_pct = float(100.0 * (perm_loss.mean() - matched_loss.mean()) / max(perm_loss.mean(), 1e-6))
    try:
        _, p_val = wilcoxon(perm_loss, matched_loss, alternative="greater")
    except ValueError:
        p_val = 1.0

    # Exact Shapely geometric non-overlap & code compliance check for discrete CVR
    verts_np = vertices.detach().cpu().numpy()
    mask_np = room_mask.detach().cpu().numpy()
    compliant_flags = []
    for b in range(bsz):
        k_act = int(mask_np[b].sum())
        polys = [Polygon(verts_np[b, k]).buffer(0) for k in range(k_act)]
        tot_a = sum(p.area for p in polys)
        ov_a = sum(
            polys[i].intersection(polys[j]).area
            for i in range(k_act)
            for j in range(i + 1, k_act)
        )
        ov_ratio = ov_a / max(tot_a, 1.0)
        ok = (
            (ov_ratio <= 0.04)
            and (float(code.containment_loss[b].item()) < 0.10)
            and (float(code.fiedler_values[b].item()) >= 0.5 * cfg.code.min_egress_fiedler_value)
            and (float(code.daylight_facade_loss[b].item()) < 0.08)
        )
        compliant_flags.append(ok)

    cvr_pct = 100.0 * (1.0 - sum(compliant_flags) / max(len(compliant_flags), 1))
    egress_ok = 100.0 * float((code.fiedler_values >= 0.5 * cfg.code.min_egress_fiedler_value).float().mean().item())

    if t_areas_dev is not None:
        active_f = room_mask.to(vertices.dtype)
        area_mae = float(
            (((geom.areas - t_areas_dev).abs() * active_f).sum() / active_f.sum().clamp(min=1.0)).item()
        )
    else:
        area_mae = 0.0

    return BenchmarkReport(
        method_name=method_name,
        cvr_percent=cvr_pct,
        eui_mean=float(phys.total_eui_kwh_m2.mean().item()),
        eui_std=float(phys.total_eui_kwh_m2.std(unbiased=False).item()),
        discomfort_dh_mean=float(phys.discomfort_degree_h.mean().item()),
        daylight_deficit_mean=float(phys.daylight_deficit.mean().item()),
        fiedler_mean=float(code.fiedler_values.mean().item()),
        egress_connected_percent=egress_ok,
        orthogonality_error_mean=float(code.orthogonality_loss.mean().item()),
        area_mae_m2=area_mae,
        urban_adaptation_gain_pct=gain_pct,
        uag_p_value=float(p_val),
        latency_ms_per_plan=latency_ms_per_plan,
        diversity_m=diversity_m,
    )
