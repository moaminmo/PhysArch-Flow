"""
Unrolled Physics-Based Flow Matching (PBFM) + ConFIG training loop and Heun ODE sampler.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from physarch.config import ExperimentConfig
from physarch.constraints.code_compliance import (
    evaluate_code_compliance,
    proximal_code_projection,
)
from physarch.models.config_optimizer import ConFIGStats, MergeMethod, merge_gradients_config
from physarch.models.flow_transformer import CrossScaleFlowTransformer
from physarch.physics.thermal_rc import evaluate_thermal_daylight_physics
from physarch.topology.cell_complex import compute_polygon_geometry, compute_wall_incidence
from physarch.urban.microclimate import UrbanBoundaryField, build_urban_boundary_field

TrainMode = Literal[
    "unconstrained",
    "weighted",
    "pcgrad",
    "std_config",
    "no_urban",
    "physarch_config",
]


@dataclass
class TrainStepMetrics:
    loss_fm: float
    loss_phys: float
    loss_code: float
    eui_mean: float
    fiedler_mean: float
    compliance_rate: float
    config_stats: ConFIGStats | None = None


def sample_topological_prior(
    batch_size: int,
    max_rooms: int,
    vertices_per_room: int,
    room_mask: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None = None,
    target_areas: torch.Tensor | None = None,
    envelope_extents: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Sample a clean, non-self-intersecting CCW polygonal prior X_0 inside the
    target building envelope with radii matched to target room areas.
    """
    angles = (
        torch.linspace(0.0, 2.0 * math.pi, vertices_per_room + 1, device=device, dtype=dtype)[:-1]
        - 0.75 * math.pi
    )
    unit_loop = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)  # [M, 2]

    if envelope_extents is not None:
        env = envelope_extents.to(device=device, dtype=dtype).view(batch_size, 1, 1, 2) * 0.55
    else:
        env = torch.full((batch_size, 1, 1, 2), 4.0, device=device, dtype=dtype)

    centroids = (
        torch.randn((batch_size, max_rooms, 1, 2), generator=generator, device=device, dtype=dtype)
        * 0.55
        * env
    )
    if target_areas is not None:
        radii = torch.sqrt(torch.clamp(target_areas.to(device=device, dtype=dtype), min=2.0) / math.pi)
        radii = radii.view(batch_size, max_rooms, 1, 1) * 0.85
    else:
        radii = (
            torch.rand((batch_size, max_rooms, 1, 1), generator=generator, device=device, dtype=dtype)
            * 1.2
            + 1.3
        )
    jitter = (
        torch.randn(
            (batch_size, max_rooms, vertices_per_room, 2),
            generator=generator,
            device=device,
            dtype=dtype,
        )
        * 0.10
    )
    x0 = centroids + radii * unit_loop.view(1, 1, vertices_per_room, 2) + jitter
    mask_4d = room_mask.unsqueeze(-1).unsqueeze(-1).to(dtype)
    return x0 * mask_4d


class FlowTrainer:
    """
    Unified Rectified Flow trainer supporting vanilla Flow Matching, naive linear
    scalarization, non-urban ablation, and full ConFIG-steered PBFM.
    """

    def __init__(
        self,
        model: CrossScaleFlowTransformer,
        cfg: ExperimentConfig,
        device: torch.device,
        mode: TrainMode = "physarch_config",
    ) -> None:
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.mode = mode
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(cfg.max_epochs, 1), eta_min=1e-6
        )

    def _prepare_urban(self, batch: dict[str, torch.Tensor]) -> UrbanBoundaryField:
        horizon = batch["horizon_angles"].to(self.device)
        wind_dir = batch["wind_dir"].to(self.device)
        uhi = batch["uhi_delta"].to(self.device)
        return build_urban_boundary_field(
            horizon_angles=horizon,
            cfg=self.cfg.urban,
            wind_dirs=wind_dir,
            uhi_offsets=uhi,
        )

    def _unroll_terminal_state(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        room_types: torch.Tensor,
        room_mask: torch.Tensor,
        urban_feats: torch.Tensor,
        unroll_steps: int,
        target_areas: torch.Tensor | None = None,
        envelope_extents: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Integrate the learned velocity field from t to 1 via `unroll_steps` steps
        to eliminate Jensen's gap when evaluating nonlinear physics & code operators.
        """
        x = x_t
        bsz = x.shape[0]
        dt_rem = (1.0 - t) / float(unroll_steps)
        for s in range(unroll_steps):
            tau = t + s * dt_rem
            v = self.model(
                x,
                tau,
                room_types,
                room_mask,
                urban_feats,
                target_areas=target_areas,
                envelope_extents=envelope_extents,
            )
            x = x + dt_rem.view(bsz, 1, 1, 1) * v
        return x

    def train_step(
        self,
        batch: dict[str, torch.Tensor],
        progress: float = 1.0,
    ) -> TrainStepMetrics:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        x1 = batch["vertices"].to(self.device)
        room_types = batch["room_types"].to(self.device)
        room_mask = batch["room_mask"].to(self.device)
        target_areas = batch["target_areas"].to(self.device) if "target_areas" in batch else None
        envelope_extents = (
            batch["envelope_extents"].to(self.device) if "envelope_extents" in batch else None
        )
        urban = self._prepare_urban(batch)

        urban_feats = (
            torch.zeros_like(urban.canyon_features)
            if self.mode == "no_urban"
            else urban.canyon_features
        )

        bsz, k_max, m_pts, _ = x1.shape
        mask_4d = room_mask.unsqueeze(-1).unsqueeze(-1).to(x1.dtype)
        x0 = sample_topological_prior(
            bsz,
            k_max,
            m_pts,
            room_mask,
            device=self.device,
            dtype=x1.dtype,
            target_areas=target_areas,
            envelope_extents=envelope_extents,
        )

        t = torch.rand(bsz, device=self.device, dtype=x1.dtype) * 0.96 + 0.02
        x_t = (1.0 - t.view(bsz, 1, 1, 1)) * x0 + t.view(bsz, 1, 1, 1) * x1
        target_v = (x1 - x0) * mask_4d

        pred_v = self.model(
            x_t,
            t,
            room_types,
            room_mask,
            urban_feats,
            target_areas=target_areas,
            envelope_extents=envelope_extents,
        )
        active_elems = torch.clamp(mask_4d.sum() * float(m_pts * 2), min=1.0)
        loss_fm = F.mse_loss(pred_v, target_v, reduction="sum") / active_elems

        if self.mode == "unconstrained":
            loss_fm.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            return TrainStepMetrics(
                loss_fm=float(loss_fm.item()),
                loss_phys=0.0,
                loss_code=0.0,
                eui_mean=0.0,
                fiedler_mean=0.0,
                compliance_rate=0.0,
            )

        # Curriculum ramp: lock onto geometric manifold first, then intensify physics & code
        ramp = min(1.0, max(0.05, (progress - 0.15) / 0.35)) if progress < 0.50 else 1.0

        # Sample near-terminal sub-trajectory t in [0.35, 0.98] for sharp unrolled physics/code grads
        t_phys = torch.rand(bsz, device=self.device, dtype=x1.dtype) * 0.60 + 0.35
        x_tp = (1.0 - t_phys.view(bsz, 1, 1, 1)) * x0 + t_phys.view(bsz, 1, 1, 1) * x1
        x1_hat = self._unroll_terminal_state(
            x_tp,
            t_phys,
            room_types,
            room_mask,
            urban_feats,
            unroll_steps=self.cfg.model.ode_steps_train_unroll,
            target_areas=target_areas,
            envelope_extents=envelope_extents,
        )
        geom = compute_polygon_geometry(x1_hat, room_mask=room_mask)
        inc = compute_wall_incidence(x1_hat, geom, room_mask=room_mask)
        phys_rep = evaluate_thermal_daylight_physics(
            geom,
            inc,
            urban,
            room_types,
            room_mask,
            self.cfg.physics,
            target_areas=target_areas,
        )
        code_rep = evaluate_code_compliance(
            x1_hat,
            geom,
            inc,
            room_types,
            room_mask,
            self.cfg.code,
            envelope_extents=envelope_extents,
            target_areas=target_areas,
        )

        loss_phys = phys_rep.physics_loss.mean()
        loss_code = code_rep.total_code_loss.mean()

        stats: ConFIGStats | None = None
        if self.mode in ("physarch_config", "no_urban", "pcgrad", "std_config") and self.cfg.use_config_projection:
            method_map: dict[str, MergeMethod] = {
                "pcgrad": "pcgrad",
                "std_config": "std_config",
                "physarch_config": "tangent_config",
                "no_urban": "tangent_config",
            }
            stats = merge_gradients_config(
                self.model,
                losses=[
                    loss_fm,
                    ramp * self.cfg.physics_weight * loss_phys,
                    ramp * self.cfg.code_weight * loss_code,
                ],
                weights=[1.0, 1.0, 1.0],
                merge_method=method_map[self.mode],
            )
        else:
            total = loss_fm + ramp * (
                self.cfg.physics_weight * loss_phys + self.cfg.code_weight * loss_code
            )
            total.backward()

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        return TrainStepMetrics(
            loss_fm=float(loss_fm.item()),
            loss_phys=float(loss_phys.item()),
            loss_code=float(loss_code.item()),
            eui_mean=float(phys_rep.total_eui_kwh_m2.mean().item()),
            fiedler_mean=float(code_rep.fiedler_values.mean().item()),
            compliance_rate=float(code_rep.is_compliant.float().mean().item()),
            config_stats=stats,
        )


@torch.no_grad()
def _heun_step(
    model: CrossScaleFlowTransformer,
    x: torch.Tensor,
    t0: torch.Tensor,
    dt: float,
    room_types: torch.Tensor,
    room_mask: torch.Tensor,
    urban_feats: torch.Tensor,
    target_areas: torch.Tensor | None = None,
    envelope_extents: torch.Tensor | None = None,
) -> torch.Tensor:
    v1 = model(
        x,
        t0,
        room_types,
        room_mask,
        urban_feats,
        target_areas=target_areas,
        envelope_extents=envelope_extents,
    )
    x_euler = x + dt * v1
    v2 = model(
        x_euler,
        t0 + dt,
        room_types,
        room_mask,
        urban_feats,
        target_areas=target_areas,
        envelope_extents=envelope_extents,
    )
    return x + 0.5 * dt * (v1 + v2)


def sample_floorplans(
    model: CrossScaleFlowTransformer,
    room_types: torch.Tensor,
    room_mask: torch.Tensor,
    urban: UrbanBoundaryField,
    cfg: ExperimentConfig,
    seed: int | None = None,
    posthoc_guidance_lr: float = 0.0,
    use_urban_conditioning: bool = True,
    apply_projection: bool = True,
    target_areas: torch.Tensor | None = None,
    envelope_extents: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Generate polygonal floorplans from the topological CCW prior using 2nd-order Heun ODE
    integration, optional post-hoc guidance (for baseline comparison), and
    proximal code-compliance manifold projection.
    """
    model.eval()
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    room_types = room_types.to(device)
    room_mask = room_mask.to(device)
    t_areas_dev = target_areas.to(device) if target_areas is not None else None
    env_dev = envelope_extents.to(device) if envelope_extents is not None else None
    bsz, k_max = room_types.shape
    m_pts = cfg.model.vertices_per_room

    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    mask_4d = room_mask.unsqueeze(-1).unsqueeze(-1).to(dtype)
    x = sample_topological_prior(
        bsz,
        k_max,
        m_pts,
        room_mask,
        device=device,
        dtype=dtype,
        generator=gen,
        target_areas=t_areas_dev,
        envelope_extents=env_dev,
    )

    urban_feats = (
        urban.canyon_features.to(device)
        if use_urban_conditioning
        else torch.zeros_like(urban.canyon_features, device=device)
    )

    n_steps = cfg.model.ode_steps_inference
    dt = 1.0 / float(n_steps)
    for step in range(n_steps):
        t0 = torch.full((bsz,), step * dt, device=device, dtype=dtype)
        x = _heun_step(
            model,
            x,
            t0,
            dt,
            room_types,
            room_mask,
            urban_feats,
            target_areas=t_areas_dev,
            envelope_extents=env_dev,
        )

        # Optional inference-time gradient guidance baseline (applied in late integration)
        if posthoc_guidance_lr > 0.0 and step >= int(0.5 * n_steps):
            x_g = x.detach().requires_grad_(True)
            geom = compute_polygon_geometry(x_g, room_mask=room_mask)
            inc = compute_wall_incidence(x_g, geom, room_mask=room_mask)
            phys = evaluate_thermal_daylight_physics(
                geom,
                inc,
                urban,
                room_types,
                room_mask,
                cfg.physics,
                target_areas=t_areas_dev,
            )
            code = evaluate_code_compliance(
                x_g,
                geom,
                inc,
                room_types,
                room_mask,
                cfg.code,
                envelope_extents=env_dev,
                target_areas=t_areas_dev,
            )
            g_loss = (phys.physics_loss + 1.5 * code.total_code_loss).sum()
            (grad,) = torch.autograd.grad(g_loss, x_g)
            with torch.no_grad():
                g_norm = grad.norm(dim=-1, keepdim=True).clamp(min=1.0)
                x = x - posthoc_guidance_lr * (grad / g_norm) * mask_4d

    if apply_projection and cfg.model.projection_steps_inference > 0:
        x = proximal_code_projection(
            x,
            room_types,
            room_mask,
            cfg.code,
            steps=cfg.model.projection_steps_inference,
            envelope_extents=env_dev,
            target_areas=t_areas_dev,
            urban=urban if use_urban_conditioning else None,
            phys_cfg=cfg.physics if use_urban_conditioning else None,
            phys_weight=0.30,
        )

    return x * mask_4d
