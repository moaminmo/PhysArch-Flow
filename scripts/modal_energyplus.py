"""
Independent Ground-Truth Verification in Official NREL EnergyPlus 24.1.0 on Modal.

Runs EnergyPlus (-r for ReadVarsESO -> eplusout.csv) on generated apartments from
Vanilla-FM vs. PhysArch-Flow under the exact same EPW weather week, computes
Pearson r / R^2 correlation between the differentiable RC-network EUI and
EnergyPlus IdealLoads cooling+heating energy, and reports true EUI savings.
"""

from __future__ import annotations

import modal

app = modal.App("physarch-energyplus-validation")
volume = modal.Volume.from_name("physarch-artifacts", create_if_missing=True)

ep_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("curl", "ca-certificates", "libgomp1", "libgfortran5", "libx11-6")
    .run_commands(
        "curl -L -o /tmp/ep.sh https://github.com/NREL/EnergyPlus/releases/download/v24.1.0/EnergyPlus-24.1.0-9d7789a3ac-Linux-Ubuntu22.04-x86_64.sh",
        "chmod +x /tmp/ep.sh",
        "printf 'y\\n/usr/local/EnergyPlus-24-1-0\\ny\\n' | /tmp/ep.sh",
        "rm -f /tmp/ep.sh",
    )
    .pip_install(
        "torch>=2.5.0",
        "numpy>=1.26.0,<2.3.0",
        "scipy>=1.13.0",
        "shapely>=2.0.0",
        "networkx>=3.2",
        "einops>=0.8.0",
        "pydantic>=2.7.0",
        "datasets>=3.0.0",
        "huggingface-hub>=0.25.0",
        "pyarrow>=17.0.0",
        "pillow>=10.0.0",
    )
    .add_local_dir("src", remote_path="/root/project/src")
)


def _parse_eplus_zone_loads_kwh(csv_path: str) -> float | None:
    import csv

    with open(csv_path, encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return None
        load_cols = [
            i for i, h in enumerate(header)
            if "Cooling Energy" in h or "Heating Energy" in h
        ]
        if not load_cols:
            return None
        total_j = 0.0
        for row in reader:
            for c in load_cols:
                if c < len(row):
                    try:
                        total_j += float(row[c])
                    except ValueError:
                        pass
        return total_j / 3.6e6  # Joules -> kWh


def _extract_epw_week_stats(epw_path: str, month: int = 7, day_start: int = 1, day_end: int = 7) -> tuple[float, float, float, float]:
    """Return (latitude_deg, mean_temp_c, swing_amp_c, peak_dir_w_m2) for target EPW week."""
    temps: list[float] = []
    dirs: list[float] = []
    lat = 37.62
    with open(epw_path, encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            parts = line.strip().split(",")
            if i == 0 and len(parts) > 6:
                try:
                    lat = float(parts[6])
                except ValueError:
                    pass
                continue
            if i < 8 or len(parts) < 16:
                continue
            try:
                m = int(parts[1])
                d = int(parts[2])
                if m == month and day_start <= d <= day_end:
                    temps.append(float(parts[6]))
                    dirs.append(float(parts[14]))
            except ValueError:
                continue
    if not temps:
        return lat, 18.0, 5.0, 820.0
    mean_t = sum(temps) / len(temps)
    amp_t = 0.5 * (max(temps) - min(temps))
    peak_dir = max(dirs) if dirs else 820.0
    return lat, mean_t, amp_t, peak_dir


@app.function(
    image=ep_image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={"/artifacts": volume},
)
def validate_energyplus(
    artifact_subdir: str = "msd_e80_n3500_v3",
    dataset: str = "msd",
    climate: str = "tampa",
    num_eval: int = 24,
) -> dict[str, object]:
    import glob
    import os
    import subprocess
    import sys
    from pathlib import Path

    import numpy as np
    import torch
    from scipy.stats import pearsonr
    from shapely.geometry import Polygon

    volume.reload()
    os.environ["PYTHONPATH"] = "/root/project/src"
    sys.path.insert(0, "/root/project/src")

    from physarch.config import ExperimentConfig
    from physarch.data.floorplan_dataset import (
        collate_floorplan_batch,
        load_msd_hf,
        load_resplan_hf,
    )
    from physarch.models.flow_transformer import CrossScaleFlowTransformer
    from physarch.physics.energyplus_bridge import export_complex_to_idf
    from physarch.physics.thermal_rc import evaluate_thermal_daylight_physics
    from physarch.topology.cell_complex import compute_polygon_geometry, compute_wall_incidence
    from physarch.training.flow_trainer import sample_floorplans
    from physarch.urban.microclimate import build_urban_boundary_field

    epw_candidates = glob.glob("/usr/local/EnergyPlus-24-1-0/WeatherData/*.epw")
    if not epw_candidates:
        raise FileNotFoundError("No EPW weather file found in EnergyPlus WeatherData directory.")
    climate_key = climate.lower()
    matched = [p for p in epw_candidates if climate_key in Path(p).name.lower()]
    epw_path = matched[0] if matched else min(epw_candidates)
    lat_deg, mean_t, amp_t, peak_dir = _extract_epw_week_stats(epw_path)

    cfg = ExperimentConfig()
    cfg.model.hidden_dim = 256
    cfg.model.num_layers = 6
    cfg.urban.latitude_deg = lat_deg
    cfg.urban.ambient_temp_mean_c = mean_t
    cfg.urban.ambient_temp_amp_c = amp_t
    cfg.urban.peak_direct_irradiance_w_m2 = peak_dir
    device = torch.device("cpu")

    loader_fn = load_msd_hf if dataset == "msd" else load_resplan_hf
    ds = loader_fn(
        split="train",
        max_samples=num_eval + 120,
        max_rooms=cfg.model.max_rooms,
        vertices_per_room=cfg.model.vertices_per_room,
        urban_cfg=cfg.urban,
        seed=cfg.seed,
    )
    # Use tail items as held-out evaluation samples
    start_idx = max(0, len(ds) - num_eval)
    batch = collate_floorplan_batch([ds[i] for i in range(start_idx, start_idx + num_eval)])
    urban = build_urban_boundary_field(
        batch["horizon_angles"], cfg.urban, batch["wind_dir"], batch["uhi_delta"]
    )

    ckpt_dir = Path("/artifacts") / artifact_subdir
    results: dict[str, dict[str, list[float]]] = {}

    for label, ckpt_name, proj in [
        ("Vanilla-FM", "ckpt_unconstrained.pt", False),
        ("PhysArch-Flow", "ckpt_physarch_config.pt", True),
    ]:
        model = CrossScaleFlowTransformer(cfg.model)
        model.load_state_dict(
            torch.load(ckpt_dir / ckpt_name, map_location=device, weights_only=True)
        )
        gen = sample_floorplans(
            model,
            batch["room_types"],
            batch["room_mask"],
            urban,
            cfg,
            seed=cfg.seed + 100,
            apply_projection=proj,
            target_areas=batch["target_areas"],
            envelope_extents=batch["envelope_extents"],
        )
        geom = compute_polygon_geometry(gen, room_mask=batch["room_mask"])
        inc = compute_wall_incidence(gen, geom, room_mask=batch["room_mask"])
        rc_metrics = evaluate_thermal_daylight_physics(
            geom, inc, urban, batch["room_types"], batch["room_mask"], cfg.physics
        )

        rc_vals: list[float] = []
        ep_vals: list[float] = []
        for idx in range(num_eval):
            k_act = int(batch["room_mask"][idx].sum().item())
            raw_polys = [gen[idx, k].numpy() for k in range(k_act)]
            clean_polys = []
            clean_types = []
            for k, p in enumerate(raw_polys):
                sp = Polygon(p).buffer(0)
                if sp.is_empty or sp.area < 0.5:
                    continue
                if sp.geom_type == "MultiPolygon":
                    sp = max(sp.geoms, key=lambda g: g.area)
                coords = np.asarray(sp.exterior.coords, dtype=np.float64)[:-1]
                if len(coords) >= 3:
                    clean_polys.append(coords)
                    clean_types.append(int(batch["room_types"][idx, k].item()))
            if len(clean_polys) < 2:
                continue

            tot_area = sum(Polygon(p).area for p in clean_polys)
            run_dir = Path(f"/tmp/ep_run_{label}_{idx}")
            run_dir.mkdir(parents=True, exist_ok=True)
            idf_file = export_complex_to_idf(
                clean_polys,
                clean_types,
                batch["horizon_angles"][idx].numpy(),
                run_dir / "model.idf",
                phys_cfg=cfg.physics,
                urban_cfg=cfg.urban,
            )
            proc = subprocess.run(
                [
                    "/usr/local/EnergyPlus-24-1-0/energyplus",
                    "-r",
                    "-w",
                    epw_path,
                    "-d",
                    str(run_dir),
                    str(idf_file),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            csv_file = run_dir / "eplusout.csv"
            if proc.returncode == 0 and csv_file.exists():
                kwh_week = _parse_eplus_zone_loads_kwh(str(csv_file))
                if kwh_week is not None and tot_area > 1.0:
                    ep_eui_daily = kwh_week / (7.0 * tot_area)
                    rc_vals.append(float(rc_metrics.total_eui_kwh_m2[idx].item()))
                    ep_vals.append(float(ep_eui_daily))

        results[label] = {"rc_eui": rc_vals, "ep_eui": ep_vals}

    all_rc = results["Vanilla-FM"]["rc_eui"] + results["PhysArch-Flow"]["rc_eui"]
    all_ep = results["Vanilla-FM"]["ep_eui"] + results["PhysArch-Flow"]["ep_eui"]
    r_val, r_p = pearsonr(all_rc, all_ep) if len(all_rc) >= 4 else (0.0, 1.0)

    van_ep_mean = float(np.mean(results["Vanilla-FM"]["ep_eui"])) if results["Vanilla-FM"]["ep_eui"] else 0.0
    phy_ep_mean = float(np.mean(results["PhysArch-Flow"]["ep_eui"])) if results["PhysArch-Flow"]["ep_eui"] else 0.0
    ep_reduction_pct = 100.0 * (van_ep_mean - phy_ep_mean) / max(van_ep_mean, 1e-6)

    return {
        "dataset": dataset,
        "climate": climate,
        "artifact_subdir": artifact_subdir,
        "epw_used": Path(epw_path).name,
        "epw_week_temp_c": round(mean_t, 2),
        "n_valid_vanilla": len(results["Vanilla-FM"]["ep_eui"]),
        "n_valid_physarch": len(results["PhysArch-Flow"]["ep_eui"]),
        "vanilla_ep_eui_kwh_m2_day": round(van_ep_mean, 4),
        "physarch_ep_eui_kwh_m2_day": round(phy_ep_mean, 4),
        "ep_eui_reduction_pct": round(ep_reduction_pct, 2),
        "pearson_r_rc_vs_eplus": round(float(r_val), 4),
        "r2_rc_vs_eplus": round(float(r_val ** 2), 4),
        "pearson_p_value": float(r_p),
        "raw": results,
    }


@app.local_entrypoint()
def main(
    artifact_subdir: str = "msd_e80_n3500_v3",
    dataset: str = "msd",
    climate: str = "tampa",
    num_eval: int = 24,
    local_out: str = "outputs/energyplus_validation_msd_tampa.json",
) -> None:
    import json
    from pathlib import Path

    report = validate_energyplus.remote(
        artifact_subdir=artifact_subdir,
        dataset=dataset,
        climate=climate,
        num_eval=num_eval,
    )
    out = Path(local_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary = {k: v for k, v in report.items() if k != "raw"}
    print(json.dumps(summary, indent=2))
