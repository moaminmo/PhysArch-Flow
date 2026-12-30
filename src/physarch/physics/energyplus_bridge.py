"""
EnergyPlus (.idf) Exporter for Independent Physical Ground-Truth Verification.

Converts a discrete 2-cell floorplan and urban horizon occlusion profile into a
valid EnergyPlus 23/24 IDF model with ThermalZone:IdealLoadsAirSystem and
surrounding Shading:Site:Detailed urban massing blocks.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from physarch.config import ThermalPhysicsConfig, UrbanContextConfig
from physarch.topology.cell_complex import (
    INTERNAL_GAIN_MULTIPLIER,
    RoomType,
    extract_discrete_cell_complex,
)


def export_complex_to_idf(
    polygons: list[np.ndarray],
    room_types: list[int],
    horizon_angles: np.ndarray,
    output_path: str | Path,
    phys_cfg: ThermalPhysicsConfig | None = None,
    urban_cfg: UrbanContextConfig | None = None,
    canyon_radius_m: float = 25.0,
    *,
    run_period: tuple[int, int, int, int] = (7, 1, 7, 7),
    site_location: tuple[str, float, float, float, float] | None = None,
    include_internal_gains: bool = False,
    output_freq: str = "RunPeriod",
    run_name: str = "SimPeriod",
) -> Path:
    """
    Serialize a floorplan's polygonal zones and surrounding urban canyon blocks
    into an EnergyPlus 24.1 IDF file for ground-truth thermal simulation.

    Optional keyword arguments enable full-year TMY3 simulation with matched
    site metadata, infiltration, and room-type internal heat gains while
    preserving backwards compatibility with legacy summer-week defaults.
    """
    phys_cfg = phys_cfg or ThermalPhysicsConfig()
    urban_cfg = urban_cfg or UrbanContextConfig()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cc = extract_discrete_cell_complex(polygons)
    h = phys_cfg.ceiling_height_m
    wwr = phys_cfg.default_wwr

    m_start, d_start, m_end, d_end = run_period
    if site_location is None:
        loc_line = f"Site:Location,UrbanSite,{urban_cfg.latitude_deg:.4f},8.55,1.0,400.0;"
    else:
        loc_name, s_lat, s_lon, s_tz, s_elev = site_location
        loc_safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in loc_name)[:40]
        loc_line = f"Site:Location,{loc_safe},{s_lat:.4f},{s_lon:.4f},{s_tz:.2f},{s_elev:.1f};"

    # Map edge -> list of (face_idx, u, v)
    edge_faces: dict[int, list[tuple[int, int, int]]] = {}
    for f_idx, face_edges in enumerate(cc.faces):
        for s_ref in face_edges:
            e_idx = abs(s_ref) - 1
            u, v = cc.edges[e_idx]
            if s_ref < 0:
                u, v = v, u
            edge_faces.setdefault(e_idx, []).append((f_idx, int(u), int(v)))

    lines: list[str] = [
        "Version,24.1;",
        "Timestep,4;",
        "SimulationControl,No,No,No,No,Yes;",
        f"RunPeriod,{run_name},{m_start},{d_start},,{m_end},{d_end},,Tuesday,Yes,Yes,No,Yes,Yes;",
        "Building,PhysArch_Generated,0.0,Urban,0.04,0.4,FullExterior,25,6;",
        loc_line,
        "GlobalGeometryRules,UpperLeftCorner,CounterClockWise,World;",
        # Simplified single-layer effective constructions matching ThermalPhysicsConfig
        "Material:NoMass,ExtWallMat,Rough,3.40,0.9,0.7,0.7;",
        "Material:NoMass,IntWallMat,MediumSmooth,0.45,0.9,0.7,0.7;",
        "Material:NoMass,AdiabaticSlab,Smooth,2.0,0.9,0.7,0.7;",
        f"WindowMaterial:SimpleGlazingSystem,GlazingSys,{phys_cfg.u_window:.3f},{phys_cfg.shgc:.3f},{phys_cfg.visible_transmittance:.3f};",
        "Construction,ExtWallConst,ExtWallMat;",
        "Construction,IntWallConst,IntWallMat;",
        "Construction,SlabConst,AdiabaticSlab;",
        "Construction,WinConst,GlazingSys;",
        "ScheduleTypeLimits,TempLimits,-50,100,Continuous;",
        "ScheduleTypeLimits,AnyNumber;",
        f"Schedule:Compact,HeatSched,TempLimits,Through: 12/31,For: AllDays,Until: 24:00,{phys_cfg.hvac_setpoint_heat_c:.1f};",
        f"Schedule:Compact,CoolSched,TempLimits,Through: 12/31,For: AllDays,Until: 24:00,{phys_cfg.hvac_setpoint_cool_c:.1f};",
        "Schedule:Compact,DualModeSched,AnyNumber,Through: 12/31,For: AllDays,Until: 24:00,4;",
        "Schedule:Compact,AlwaysOn,AnyNumber,Through: 12/31,For: AllDays,Until: 24:00,1;",
        f"Output:Variable,*,Zone Ideal Loads Supply Air Total Cooling Energy,{output_freq};",
        f"Output:Variable,*,Zone Ideal Loads Supply Air Total Heating Energy,{output_freq};",
        "Output:Table:SummaryReports,AllSummary;",
        "OutputControl:Table:Style,Comma;",
    ]

    for z_idx, poly in enumerate(polygons):
        pts = np.asarray(poly, dtype=np.float64)
        rtype_idx = int(room_types[z_idx]) if z_idx < len(room_types) else 0
        rtype_clamped = max(0, min(rtype_idx, len(INTERNAL_GAIN_MULTIPLIER) - 1))
        rtype = RoomType(rtype_clamped).name if z_idx < len(room_types) else "ROOM"
        z_name = f"Zone_{z_idx}_{rtype}"
        lines.append(f"Zone,{z_name},0,0,0,0,1,1,{h:.2f};")

        # Floor and ceiling (adiabatic between typical apartment levels); skip tiny degenerate walls
        # EnergyPlus requires >= 3 non-collinear vertices and non-zero area
        floor_verts = ",".join(f"{p[0]:.3f},{p[1]:.3f},0.000" for p in pts[::-1])
        ceil_verts = ",".join(f"{p[0]:.3f},{p[1]:.3f},{h:.3f}" for p in pts)
        lines.append(
            f"BuildingSurface:Detailed,{z_name}_Floor,Floor,SlabConst,{z_name},,Adiabatic,,NoSun,NoWind,0.0,{len(pts)},{floor_verts};"
        )
        lines.append(
            f"BuildingSurface:Detailed,{z_name}_Roof,Ceiling,SlabConst,{z_name},,Adiabatic,,NoSun,NoWind,0.0,{len(pts)},{ceil_verts};"
        )

        # Ideal loads HVAC thermostat & equipment wiring per zone (EnergyPlus 24.1 IDD)
        lines.append(
            f"ZoneControl:Thermostat,{z_name}_Tstat,{z_name},DualModeSched,ThermostatSetpoint:DualSetpoint,{z_name}_DualSP;"
        )
        lines.append(
            f"ThermostatSetpoint:DualSetpoint,{z_name}_DualSP,HeatSched,CoolSched;"
        )
        lines.append(
            f"ZoneHVAC:IdealLoadsAirSystem,{z_name}_Ideal,AlwaysOn,{z_name}_InletNode;"
        )
        lines.append(
            f"ZoneHVAC:EquipmentList,{z_name}_EqList,SequentialLoad,ZoneHVAC:IdealLoadsAirSystem,{z_name}_Ideal,1,1,,;"
        )
        lines.append(
            f"ZoneHVAC:EquipmentConnections,{z_name},{z_name}_EqList,{z_name}_InletNode,,{z_name}_AirNode,{z_name}_RetNode;"
        )
        if include_internal_gains:
            gain_w_m2 = phys_cfg.internal_gain_w_m2 * INTERNAL_GAIN_MULTIPLIER[rtype_clamped]
            if gain_w_m2 > 1e-4:
                lines.append(
                    f"ElectricEquipment,{z_name}_IntGain,{z_name},AlwaysOn,Watts/Area,,{gain_w_m2:.3f},,0.0,0.5,0.0,InternalGains;"
                )
            if phys_cfg.infiltration_ach > 1e-4:
                lines.append(
                    f"ZoneInfiltration:DesignFlowRate,{z_name}_Infil,{z_name},AlwaysOn,AirChanges/Hour,,,,{phys_cfg.infiltration_ach:.3f},1.0,0.0,0.0,0.0;"
                )

    # Walls and exterior glazing from 1-cells (skip ultra-short <0.15m edges)
    for e_idx, owners in edge_faces.items():
        if len(owners) == 1:
            f_idx, u, v = owners[0]
            p0, p1 = cc.vertices[u], cc.vertices[v]
            seg_len = float(np.linalg.norm(p1 - p0))
            if seg_len < 0.15:
                continue
            z_name = f"Zone_{f_idx}_{RoomType(room_types[f_idx]).name}"
            wall_name = f"Wall_Ext_{e_idx}_{z_name}"
            verts = (
                f"{p0[0]:.3f},{p0[1]:.3f},{h:.3f},"
                f"{p0[0]:.3f},{p0[1]:.3f},0.000,"
                f"{p1[0]:.3f},{p1[1]:.3f},0.000,"
                f"{p1[0]:.3f},{p1[1]:.3f},{h:.3f}"
            )
            lines.append(
                f"BuildingSurface:Detailed,{wall_name},Wall,ExtWallConst,{z_name},,Outdoors,,SunExposed,WindExposed,0.5,4,{verts};"
            )
            if seg_len > 0.8 and wwr > 0.05:
                margin = 0.5 * (1.0 - math.sqrt(wwr))
                w_p0 = p0 + margin * (p1 - p0)
                w_p1 = p1 - margin * (p1 - p0)
                z_bot = margin * h
                z_top = (1.0 - margin) * h
                win_verts = (
                    f"{w_p0[0]:.3f},{w_p0[1]:.3f},{z_top:.3f},"
                    f"{w_p0[0]:.3f},{w_p0[1]:.3f},{z_bot:.3f},"
                    f"{w_p1[0]:.3f},{w_p1[1]:.3f},{z_bot:.3f},"
                    f"{w_p1[0]:.3f},{w_p1[1]:.3f},{z_top:.3f}"
                )
                lines.append(
                    f"FenestrationSurface:Detailed,Win_{e_idx},Window,WinConst,{wall_name},,{0.5},,1,4,{win_verts};"
                )
        elif len(owners) >= 2:
            f_a, u, v = owners[0]
            f_b, _, _ = owners[1]
            p0, p1 = cc.vertices[u], cc.vertices[v]
            if float(np.linalg.norm(p1 - p0)) < 0.15 or f_a == f_b:
                continue
            za = f"Zone_{f_a}_{RoomType(room_types[f_a]).name}"
            zb = f"Zone_{f_b}_{RoomType(room_types[f_b]).name}"
            w_a = f"Wall_Int_{e_idx}_A"
            w_b = f"Wall_Int_{e_idx}_B"
            va = (
                f"{p0[0]:.3f},{p0[1]:.3f},{h:.3f},{p0[0]:.3f},{p0[1]:.3f},0.000,"
                f"{p1[0]:.3f},{p1[1]:.3f},0.000,{p1[0]:.3f},{p1[1]:.3f},{h:.3f}"
            )
            vb = (
                f"{p1[0]:.3f},{p1[1]:.3f},{h:.3f},{p1[0]:.3f},{p1[1]:.3f},0.000,"
                f"{p0[0]:.3f},{p0[1]:.3f},0.000,{p0[0]:.3f},{p0[1]:.3f},{h:.3f}"
            )
            lines.append(
                f"BuildingSurface:Detailed,{w_a},Wall,IntWallConst,{za},,Surface,{w_b},NoSun,NoWind,0.0,4,{va};"
            )
            lines.append(
                f"BuildingSurface:Detailed,{w_b},Wall,IntWallConst,{zb},,Surface,{w_a},NoSun,NoWind,0.0,4,{vb};"
            )

    # Surrounding urban canyon shading planes from horizon occlusion angles
    s_cnt = len(horizon_angles)
    d_theta = 2.0 * math.pi / s_cnt
    for s_idx, alpha in enumerate(horizon_angles):
        block_h = max(0.5, canyon_radius_m * math.tan(float(alpha)))
        a0 = s_idx * d_theta - 0.5 * d_theta
        a1 = s_idx * d_theta + 0.5 * d_theta
        x0, y0 = canyon_radius_m * math.cos(a0), canyon_radius_m * math.sin(a0)
        x1, y1 = canyon_radius_m * math.cos(a1), canyon_radius_m * math.sin(a1)
        shade_verts = (
            f"{x0:.3f},{y0:.3f},{block_h:.3f},"
            f"{x0:.3f},{y0:.3f},0.000,"
            f"{x1:.3f},{y1:.3f},0.000,"
            f"{x1:.3f},{y1:.3f},{block_h:.3f}"
        )
        lines.append(f"Shading:Site:Detailed,UrbanBlock_{s_idx},,4,{shade_verts};")

    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
