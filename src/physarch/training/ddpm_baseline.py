"""
Cosine-schedule Vector-Graph DDPM baseline (HouseDiffusion-style continuous branch)
for apples-to-apples comparison against Unrolled ConFIG Rectified Flow.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from physarch.config import ExperimentConfig
from physarch.constraints.code_compliance import evaluate_code_compliance
from physarch.models.flow_transformer import CrossScaleFlowTransformer
from physarch.physics.thermal_rc import evaluate_thermal_daylight_physics
from physarch.topology.cell_complex import compute_polygon_geometry, compute_wall_incidence
from physarch.urban.microclimate import UrbanBoundaryField, build_urban_boundary_field


def _cosine_alpha_bar(num_steps: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    s = 0.008
    steps = torch.arange(num_steps + 1, device=device, dtype=dtype)
    t = steps / float(num_steps)
    f_t = torch.cos(((t + s) / (1.0 + s)) * (0.5 * math.pi)).square()
    alpha_bar = f_t / f_t[0]
    return torch.clamp(alpha_bar, min=1e-4, max=0.9999)


class DDPMBaselineTrainer:
    """
    Epsilon-prediction DDPM trainer on the Flow Transformer backbone.

    Supports both standard HouseDiffusion-style denoising (`geo_aux_weight=0.0`)
    and GSDiff-style geometry-enhanced structural diffusion (`geo_aux_weight > 0.0`)
    with auxiliary overlap, orthogonality, and brief-area supervision on predicted clean layouts.
    """

    def __init__(
        self,
        model: CrossScaleFlowTransformer,
        cfg: ExperimentConfig,
        device: torch.device,
        num_timesteps: int = 100,
        coord_scale: float = 8.0,
        geo_aux_weight: float = 0.0,
    ) -> None:
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.num_timesteps = num_timesteps
        self.coord_scale = coord_scale
        self.geo_aux_weight = geo_aux_weight
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(cfg.max_epochs, 1), eta_min=1e-6
        )
        self.alpha_bar = _cosine_alpha_bar(num_timesteps, device=device, dtype=torch.float32)

    def train_step(self, batch: dict[str, torch.Tensor]) -> float:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        x0 = batch["vertices"].to(self.device) / self.coord_scale
        room_types = batch["room_types"].to(self.device)
        room_mask = batch["room_mask"].to(self.device)
        t_areas = batch["target_areas"].to(self.device) if "target_areas" in batch else None
        env_ext = batch["envelope_extents"].to(self.device) if "envelope_extents" in batch else None

        urban = build_urban_boundary_field(
            batch["horizon_angles"].to(self.device),
            self.cfg.urban,
            batch["wind_dir"].to(self.device),
            batch["uhi_delta"].to(self.device),
        )

        bsz, _k, m_pts, _ = x0.shape
        mask_4d = room_mask.unsqueeze(-1).unsqueeze(-1).to(x0.dtype)
        t_idx = torch.randint(1, self.num_timesteps + 1, (bsz,), device=self.device)
        ab = self.alpha_bar[t_idx].view(bsz, 1, 1, 1)
        eps = torch.randn_like(x0) * mask_4d
        x_noisy = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps

        t_cont = t_idx.to(x0.dtype) / float(self.num_timesteps)
        eps_pred = self.model(
            x_noisy * self.coord_scale,
            t_cont,
            room_types,
            room_mask,
            urban.canyon_features,
            target_areas=t_areas,
            envelope_extents=env_ext,
        ) / self.coord_scale

        active_elems = torch.clamp(mask_4d.sum() * float(m_pts * 2), min=1.0)
        loss = F.mse_loss(eps_pred, eps, reduction="sum") / active_elems

        if self.geo_aux_weight > 0.0:
            # Restrict structural geometry supervision to low-noise steps (alpha_bar >= 0.25)
            # where x0_hat inversion is numerically stable, mirroring GSDiff segment alignment.
            low_noise_mask = (ab.view(bsz) >= 0.25).to(x0.dtype)
            if float(low_noise_mask.sum().item()) > 0.0:
                x0_hat = (x_noisy - torch.sqrt(1.0 - ab) * eps_pred) / torch.sqrt(ab.clamp(min=0.25))
                x0_hat = torch.clamp(x0_hat, min=-1.5, max=1.5)
                verts_hat = x0_hat * self.coord_scale * mask_4d
                geom = compute_polygon_geometry(verts_hat, room_mask=room_mask)
                inc = compute_wall_incidence(verts_hat, geom, room_mask=room_mask)
                code = evaluate_code_compliance(
                    verts_hat,
                    geom,
                    inc,
                    room_types,
                    room_mask,
                    self.cfg.code,
                    envelope_extents=env_ext,
                    target_areas=t_areas,
                )
                geo_loss = (
                    1.0 * code.overlap_loss
                    + 0.5 * code.area_width_loss
                    + 0.8 * code.orthogonality_loss
                    + 0.5 * code.containment_loss
                )
                snr_w = ab.view(bsz) * low_noise_mask
                loss = loss + self.geo_aux_weight * (snr_w * geo_loss).sum() / low_noise_mask.sum().clamp(min=1.0)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.item())


def sample_ddpm_guided(
    model: CrossScaleFlowTransformer,
    room_types: torch.Tensor,
    room_mask: torch.Tensor,
    urban: UrbanBoundaryField,
    cfg: ExperimentConfig,
    num_timesteps: int = 100,
    coord_scale: float = 8.0,
    guidance_lr: float = 0.08,
    seed: int | None = None,
    target_areas: torch.Tensor | None = None,
    envelope_extents: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Reverse DDPM sampling (100 steps) with late-stage gradient guidance as a
    classical diffusion baseline (no unrolled PBFM / ConFIG).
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
    alpha_bar = _cosine_alpha_bar(num_timesteps, device=device, dtype=dtype)
    x = torch.randn((bsz, k_max, m_pts, 2), generator=gen, device=device, dtype=dtype) * mask_4d
    urban_feats = urban.canyon_features.to(device)

    for step in range(num_timesteps, 0, -1):
        t_cont = torch.full((bsz,), step / float(num_timesteps), device=device, dtype=dtype)
        with torch.no_grad():
            eps_pred = model(
                x * coord_scale,
                t_cont,
                room_types,
                room_mask,
                urban_feats,
                target_areas=t_areas_dev,
                envelope_extents=env_dev,
            ) / coord_scale

            ab_t = alpha_bar[step]
            ab_prev = alpha_bar[step - 1]
            beta_t = torch.clamp(1.0 - ab_t / ab_prev, min=1e-5, max=0.999)
            alpha_t = 1.0 - beta_t

            mean = (1.0 / torch.sqrt(alpha_t)) * (
                x - (beta_t / torch.sqrt(1.0 - ab_t)) * eps_pred
            )
            if step > 1:
                noise = torch.randn((bsz, k_max, m_pts, 2), generator=gen, device=device, dtype=dtype)
                x = mean + torch.sqrt(beta_t) * noise
            else:
                x = mean
            x = x * mask_4d

        if guidance_lr > 0.0 and step <= int(0.30 * num_timesteps):
            x_m = (x * coord_scale).detach().requires_grad_(True)
            geom = compute_polygon_geometry(x_m, room_mask=room_mask)
            inc = compute_wall_incidence(x_m, geom, room_mask=room_mask)
            phys = evaluate_thermal_daylight_physics(
                geom, inc, urban, room_types, room_mask, cfg.physics
            )
            code = evaluate_code_compliance(
                x_m,
                geom,
                inc,
                room_types,
                room_mask,
                cfg.code,
                envelope_extents=env_dev,
                target_areas=t_areas_dev,
            )
            g_loss = (phys.physics_loss + 1.5 * code.total_code_loss).sum()
            (grad,) = torch.autograd.grad(g_loss, x_m)
            with torch.no_grad():
                g_norm = grad.norm(dim=-1, keepdim=True).clamp(min=1.0)
                x = (x_m - guidance_lr * (grad / g_norm) * mask_4d) / coord_scale

    return (x * coord_scale) * mask_4d
