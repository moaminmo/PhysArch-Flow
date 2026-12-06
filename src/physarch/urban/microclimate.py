"""
Cross-scale urban microclimate & solar-wind boundary field calculator.

Translates surrounding urban block morphology (canyon height-to-width ratios,
neighboring massing blocks, azimuth orientation, UHI temperature elevation)
into directional facade boundary fields that couple differentiably to the
exterior 1-cells of the building complex.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from physarch.config import UrbanContextConfig


@dataclass
class UrbanBoundaryField:
    """Precomputed directional microclimate boundary tensor for a batch of urban sites."""

    sector_azimuths: torch.Tensor       # [S] azimuth angles [rad], 0=+x (East), pi/2=+y (North)
    horizon_angles: torch.Tensor        # [B, S] obstruction elevation [rad]
    sky_view_factor: torch.Tensor       # [B] integrated SVF in (0, 1]
    wind_cp_sectors: torch.Tensor       # [B, S] facade wind pressure coefficient [-]
    outdoor_temp_24h: torch.Tensor      # [B, 24] hourly outdoor air temp [C] (incl. UHI)
    facade_solar_24h: torch.Tensor      # [B, S, 24] incident vertical irradiance [W/m^2]
    daylight_lux_sectors: torch.Tensor  # [B, S] daytime mean vertical illuminance [lux]
    canyon_features: torch.Tensor       # [B, S, 6] compact conditioning tensor for neural cross-attn


@dataclass
class FacadeBoundaryConditions:
    """Boundary conditions evaluated differentiably on each polygon edge normal."""

    incident_solar_24h: torch.Tensor  # [B, K, M, 24] [W/m^2]
    wind_cp: torch.Tensor             # [B, K, M] [-]
    daylight_lux: torch.Tensor        # [B, K, M] [lux]


def compute_solar_position(
    latitude_deg: float,
    day_of_year: int = 172,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compute 24-hour solar altitude and azimuth (mathematical convention: 0=East, pi/2=North)
    using standard Spencer/Duffie-Beckman solar geometry.
    """
    lat = math.radians(latitude_deg)
    declination = math.radians(23.45 * math.sin(math.radians(360.0 * (284 + day_of_year) / 365.0)))
    hours = torch.arange(24, device=device, dtype=dtype) + 0.5
    hour_angle = (hours - 12.0) * (math.pi / 12.0)

    sin_alt = (
        math.sin(lat) * math.sin(declination)
        + math.cos(lat) * math.cos(declination) * torch.cos(hour_angle)
    )
    sin_alt = torch.clamp(sin_alt, min=-1.0, max=1.0)
    altitude = torch.asin(sin_alt)

    # Geographic azimuth from South (positive West), mapped to math angle (0=East, pi/2=North)
    cos_alt = torch.clamp(torch.cos(altitude), min=1e-5)
    sin_az_south = math.cos(declination) * torch.sin(hour_angle) / cos_alt
    cos_az_south = (
        sin_alt * math.sin(lat) - math.sin(declination)
    ) / (cos_alt * math.cos(lat) + 1e-6)
    az_from_south = torch.atan2(sin_az_south, cos_az_south)
    # South is -pi/2 in standard (East=0, North=+pi/2); rotating clockwise toward West decreases angle
    az_math = (-math.pi / 2.0) - az_from_south
    return altitude, az_math


def generate_synthetic_urban_canyons(
    batch_size: int,
    cfg: UrbanContextConfig,
    seed: int | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Sample diverse, physically realistic urban neighborhood occlusion profiles
    (e.g., open suburban, asymmetric street canyon, dense high-rise core).

    Returns:
        horizon_angles: [B, S] radians
        wind_dirs: [B] radians
        uhi_offsets: [B] degrees Celsius
    """
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    s_cnt = cfg.num_azimuth_sectors
    az = torch.linspace(0.0, 2.0 * math.pi, s_cnt + 1, device=device, dtype=dtype)[:-1]

    # Sample urban block archetype per batch element
    density_hw = torch.rand((batch_size, 1), generator=gen, device=device, dtype=dtype) * 2.6 + 0.15
    canyon_rot = torch.rand((batch_size, 1), generator=gen, device=device, dtype=dtype) * math.pi
    block_asym = torch.rand((batch_size, 1), generator=gen, device=device, dtype=dtype) * 0.7 + 0.65

    # Two opposing urban street walls + cross-street gap modulation
    wall_profile = torch.abs(torch.sin(az.unsqueeze(0) - canyon_rot))
    asymmetry = 1.0 + (block_asym - 1.0) * torch.cos(az.unsqueeze(0) - canyon_rot)
    smooth_noise = 0.85 + 0.30 * torch.sin(3.0 * az.unsqueeze(0) + canyon_rot * 2.0)

    effective_hw = torch.clamp(density_hw * wall_profile * asymmetry * smooth_noise, min=0.05)
    horizon_angles = torch.atan(effective_hw)

    wind_dirs = (
        math.radians(cfg.wind_direction_deg)
        + (torch.rand((batch_size,), generator=gen, device=device, dtype=dtype) - 0.5) * 0.8
    )
    svf = (torch.cos(horizon_angles).square()).mean(dim=-1)
    # Empirical Oke urban canyon UHI correlation with SVF reduction
    uhi_offsets = cfg.uhi_delta_c * torch.clamp(1.15 - svf, min=0.0, max=1.5)
    return horizon_angles, wind_dirs, uhi_offsets


def build_urban_boundary_field(
    horizon_angles: torch.Tensor,
    cfg: UrbanContextConfig,
    wind_dirs: torch.Tensor | None = None,
    uhi_offsets: torch.Tensor | None = None,
    day_of_year: int = 172,
) -> UrbanBoundaryField:
    """
    Build directional 24-hour irradiance, sky-view factor, wind Cp, and outdoor
    temperature fields from urban horizon occlusion angles [B, S].
    """
    device = horizon_angles.device
    dtype = horizon_angles.dtype
    bsz, s_cnt = horizon_angles.shape

    sector_az = torch.linspace(0.0, 2.0 * math.pi, s_cnt + 1, device=device, dtype=dtype)[:-1]
    svf = torch.cos(horizon_angles).square().mean(dim=-1)  # [B]

    if wind_dirs is None:
        wind_dirs = torch.full((bsz,), math.radians(cfg.wind_direction_deg), device=device, dtype=dtype)
    if uhi_offsets is None:
        uhi_offsets = cfg.uhi_delta_c * torch.clamp(1.15 - svf, min=0.0, max=1.5)

    # ASHRAE-style Cp profile: +0.6 windward, -0.35 leeward, -0.5 side
    angle_diff = sector_az.unsqueeze(0) - wind_dirs.unsqueeze(1)
    cos_w = torch.cos(angle_diff)
    wind_cp = 0.48 * cos_w + 0.12 * (2.0 * cos_w.square() - 1.0) - 0.10

    # Diurnal temperature wave peaking around 15:00 local solar time
    hours = torch.arange(24, device=device, dtype=dtype) + 0.5
    diurnal = -torch.cos(2.0 * math.pi * (hours - 3.0) / 24.0)
    outdoor_temp_24h = (
        cfg.ambient_temp_mean_c
        + uhi_offsets.unsqueeze(1)
        + cfg.ambient_temp_amp_c * diurnal.unsqueeze(0)
    )

    # Solar irradiation on vertical facades with smooth urban horizon ray occlusion
    sun_alt, sun_az = compute_solar_position(cfg.latitude_deg, day_of_year, device=device, dtype=dtype)
    sun_above = torch.sigmoid(sun_alt * 25.0) * (sun_alt > 0.0).to(dtype)

    # Interpolate neighbor horizon elevation at each hourly solar azimuth
    az_delta = torch.atan2(
        torch.sin(sector_az.view(1, s_cnt, 1) - sun_az.view(1, 1, 24)),
        torch.cos(sector_az.view(1, s_cnt, 1) - sun_az.view(1, 1, 24)),
    )
    sector_weights = torch.softmax(-az_delta.square() / (2.0 * (2.0 * math.pi / s_cnt) ** 2), dim=1)
    horizon_at_sun = (horizon_angles.unsqueeze(-1) * sector_weights).sum(dim=1)  # [B, 24]

    # Smooth visibility indicator when solar altitude exceeds urban obstruction
    unshaded = torch.sigmoid((sun_alt.unsqueeze(0) - horizon_at_sun) * 20.0) * sun_above.unsqueeze(0)

    # Cosine incidence angle on vertical facade facing sector_az
    cos_inc = torch.clamp(
        torch.cos(sun_alt).view(1, 1, 24) * torch.cos(sector_az.view(1, s_cnt, 1) - sun_az.view(1, 1, 24)),
        min=0.0,
    )
    direct_facade = cfg.peak_direct_irradiance_w_m2 * unshaded.unsqueeze(1) * cos_inc

    # Vertical sky diffuse scaled by local unobstructed sky sector + ground albedo reflection (0.2)
    sector_svf = torch.cos(horizon_angles).square()  # [B, S]
    diffuse_vert = (
        cfg.peak_diffuse_irradiance_w_m2
        * sun_above.view(1, 1, 24)
        * (0.5 * sector_svf.unsqueeze(-1) + 0.1 * svf.view(bsz, 1, 1))
    )
    facade_solar_24h = direct_facade + diffuse_vert  # [B, S, 24]

    # Diffuse overcast sky vertical illuminance (EN 17037 / DF basis) scaled by urban SVF:
    # unobstructed vertical sky ~ 4,500 lux; deep canyons drop below ~1,200 lux, creating
    # realistic indoor daylight deficits below 300 lux on occluded habitable facades.
    daylight_lux_sectors = 4500.0 * (0.65 * sector_svf + 0.15 * svf.unsqueeze(-1))

    # 6-dim conditioning features per sector for Cross-Scale Flow Transformer
    mean_solar = facade_solar_24h.mean(dim=-1) / 500.0
    peak_solar = facade_solar_24h.max(dim=-1).values / 1000.0
    canyon_features = torch.stack(
        [
            torch.cos(sector_az).unsqueeze(0).expand(bsz, s_cnt),
            torch.sin(sector_az).unsqueeze(0).expand(bsz, s_cnt),
            horizon_angles / (math.pi / 2.0),
            wind_cp,
            mean_solar,
            peak_solar,
        ],
        dim=-1,
    )

    return UrbanBoundaryField(
        sector_azimuths=sector_az,
        horizon_angles=horizon_angles,
        sky_view_factor=svf,
        wind_cp_sectors=wind_cp,
        outdoor_temp_24h=outdoor_temp_24h,
        facade_solar_24h=facade_solar_24h,
        daylight_lux_sectors=daylight_lux_sectors,
        canyon_features=canyon_features,
    )


def evaluate_facade_boundary_fields(
    edge_normals: torch.Tensor,
    urban: UrbanBoundaryField,
    concentration: float = 12.0,
) -> FacadeBoundaryConditions:
    """
    Differentiably query the urban boundary field at each polygon edge's outward
    unit normal `edge_normals` [B, K, M, 2] using circular von-Mises kernel weights.
    """
    bsz, k_max, m_pts, _ = edge_normals.shape

    sector_vecs = torch.stack(
        [torch.cos(urban.sector_azimuths), torch.sin(urban.sector_azimuths)],
        dim=-1,
    )  # [S, 2]

    flat_normals = edge_normals.reshape(bsz, k_max * m_pts, 2)
    # Cosine similarity between outward edge normal and each urban sector direction
    cos_sim = torch.matmul(flat_normals, sector_vecs.t())  # [B, K*M, S]
    weights = torch.softmax(concentration * cos_sim, dim=-1)

    solar = torch.bmm(weights, urban.facade_solar_24h)  # [B, K*M, 24]
    wind_cp = torch.bmm(weights, urban.wind_cp_sectors.unsqueeze(-1)).squeeze(-1)
    daylight = torch.bmm(weights, urban.daylight_lux_sectors.unsqueeze(-1)).squeeze(-1)

    return FacadeBoundaryConditions(
        incident_solar_24h=solar.reshape(bsz, k_max, m_pts, 24),
        wind_cp=wind_cp.reshape(bsz, k_max, m_pts),
        daylight_lux=daylight.reshape(bsz, k_max, m_pts),
    )
