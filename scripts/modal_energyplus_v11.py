"""
Full-Year (8,760-hr) Multi-Baseline & Ground-Truth Verification in NREL EnergyPlus 24.1.0 on Modal.

Upgrades over v9:
  1. Strictly leak-free held-out test split (matching v10 N=400 evaluation indices).
  2. Real EPW Site:Location (lat, lon, tz, elev), ZoneInfiltration:DesignFlowRate (0.35 ACH),
     and room-type ElectricEquipment internal heat gains (5.0 W/m^2 * multiplier).
  3. All 8 configurations in EnergyPlus 24.1.0: Ground-Truth, Vanilla-FM, GSDiff-Guided,
     Vanilla-FM+Proj, Weighted-PBFM, PCGrad-PBFM, No-Urban-Ablation, and PhysArch-Flow.
  4. Full annual (Jan 1 - Dec 31) Daily output yielding Annual Cooling/Heating/Total EUI,
     Monthly (Jan-Dec) load curves, and July 1-7 peak-week EUI for RC surrogate parity
     (both overall AND strictly within compliant layouts).
"""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path

import modal

app = modal.App("physarch-energyplus-v11")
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

MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def _extract_epw_metadata(
    epw_path: str, month: int = 7, day_start: int = 1, day_end: int = 7
) -> tuple[tuple[str, float, float, float, float], float, float, float, float]:
    """Parse EPW header Site:Location and July design-week forcing."""
    city = Path(epw_path).stem
    lat, lon, tz, elev = 37.62, -122.38, -8.0, 2.0
    temps: list[float] = []
    dirs: list[float] = []
    with open(epw_path, encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            parts = line.strip().split(",")
            if i == 0 and len(parts) >= 10:
                city = parts[1].strip() or city
                try:
                    lat = float(parts[6])
                    lon = float(parts[7])
                    tz = float(parts[8])
                    elev = float(parts[9])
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
    mean_t = sum(temps) / len(temps) if temps else 20.0
    amp_t = 0.5 * (max(temps) - min(temps)) if temps else 5.0
    peak_dir = max(dirs) if dirs else 820.0
    return (city, lat, lon, tz, elev), mean_t, amp_t, peak_dir, sum(temps) / len(temps) if temps else 20.0


def _parse_daily_eplus_csv(csv_path: str) -> dict[str, object] | None:
    """Parse EnergyPlus Daily eplusout.csv into cooling/heating annual, monthly, and July 1-7 totals [kWh]."""
    import csv

    with open(csv_path, encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return None
        cool_cols = [i for i, h in enumerate(header) if "Cooling Energy" in h]
        heat_cols = [i for i, h in enumerate(header) if "Heating Energy" in h]
        if not cool_cols and not heat_cols:
            return None

        monthly_cool_j = [0.0] * 12
        monthly_heat_j = [0.0] * 12
        july_week_j = 0.0
        n_days = 0

        for row in reader:
            if not row:
                continue
            dt_str = row[0].strip()
            # Format: "01/01  24:00:00" or "01/01"
            try:
                date_part = dt_str.split()[0]
                mm_str, dd_str = date_part.split("/")
                mm, dd = int(mm_str), int(dd_str)
            except (ValueError, IndexError):
                continue
            if not (1 <= mm <= 12):
                continue

            c_j = 0.0
            for c in cool_cols:
                if c < len(row):
                    try:
                        c_j += float(row[c])
                    except ValueError:
                        pass
            h_j = 0.0
            for c in heat_cols:
                if c < len(row):
                    try:
                        h_j += float(row[c])
                    except ValueError:
                        pass
            monthly_cool_j[mm - 1] += c_j
            monthly_heat_j[mm - 1] += h_j
            if mm == 7 and 1 <= dd <= 7:
                july_week_j += c_j + h_j
            n_days += 1

    if n_days < 300:
        return None
    mc = [v / 3.6e6 for v in monthly_cool_j]
    mh = [v / 3.6e6 for v in monthly_heat_j]
    return {
        "n_days": n_days,
        "annual_cool_kwh": sum(mc),
        "annual_heat_kwh": sum(mh),
        "annual_total_kwh": sum(mc) + sum(mh),
        "monthly_cool_kwh": mc,
        "monthly_heat_kwh": mh,
        "july_week_kwh": july_week_j / 3.6e6,
    }


def _run_one_ep_job(args: tuple[str, str, str, float]) -> tuple[str, bool, dict[str, object] | None, str]:
    """Subprocess worker executing one EnergyPlus 24.1.0 annual simulation."""
    import subprocess

    idf_path, epw_path, run_dir, tot_area = args
    proc = subprocess.run(
        ["/usr/local/EnergyPlus-24-1-0/energyplus", "-r", "-w", epw_path, "-d", run_dir, idf_path],
        check=False,
        capture_output=True,
        text=True,
    )
    err_path = Path(run_dir) / "eplusout.err"
    severe_tail = ""
    if err_path.exists():
        errs = [
            ln.strip()
            for ln in err_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if "** Severe **" in ln or "**  Fatal  **" in ln
        ]
        if errs:
            severe_tail = " | ".join(errs[:3])
    csv_file = Path(run_dir) / "eplusout.csv"
    if proc.returncode != 0 or not csv_file.exists():
        return run_dir, False, None, severe_tail or f"rc={proc.returncode}"
    parsed = _parse_daily_eplus_csv(str(csv_file))
    if parsed is None or tot_area <= 1.0:
        return run_dir, False, None, severe_tail or "parse_fail"
    parsed["area_m2"] = tot_area
    return run_dir, True, parsed, severe_tail


def _bootstrap_ci_mean(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    import numpy as np

    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) < 2:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


@app.function(image=ep_image, cpu=8, memory=16384, timeout=2400, volumes={"/artifacts": volume})
def validate_energyplus_annual_v11(
    artifact_subdir: str = "msd_e80_n3500_v10",
    dataset: str = "msd",
    climate: str = "chicago",
    num_eval: int = 24,
    pilot_only: bool = False,
) -> dict[str, object]:
    import glob
    import os
    import sys
    import tempfile

    import numpy as np
    import torch
    from scipy.stats import pearsonr, spearmanr, wilcoxon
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
    from physarch.training.ddpm_baseline import sample_ddpm_guided
    from physarch.training.flow_trainer import sample_floorplans
    from physarch.urban.microclimate import build_urban_boundary_field

    epw_candidates = glob.glob("/usr/local/EnergyPlus-24-1-0/WeatherData/*.epw")
    if not epw_candidates:
        raise FileNotFoundError("No EPW weather file found in EnergyPlus WeatherData directory.")
    climate_key = climate.lower()
    matched = [p for p in epw_candidates if climate_key in Path(p).name.lower()]
    if not matched:
        raise FileNotFoundError(f"No EPW matching '{climate}' in {epw_candidates}")
    epw_path = matched[0]
    site_loc, mean_t, amp_t, peak_dir, _ = _extract_epw_metadata(epw_path, month=7, day_start=1, day_end=7)

    cfg = ExperimentConfig()
    cfg.model.hidden_dim = 256
    cfg.model.num_layers = 6
    cfg.urban.latitude_deg = site_loc[1]
    cfg.urban.ambient_temp_mean_c = mean_t
    cfg.urban.ambient_temp_amp_c = amp_t
    cfg.urban.peak_direct_irradiance_w_m2 = peak_dir
    device = torch.device("cpu")

    # Strictly leak-free held-out split matching v10 N=400 benchmark
    max_samples = 3500 if dataset == "msd" else 5000
    loader_fn = load_msd_hf if dataset == "msd" else load_resplan_hf
    full_ds = loader_fn(
        split="train",
        max_samples=max_samples,
        max_rooms=cfg.model.max_rooms,
        vertices_per_room=cfg.model.vertices_per_room,
        urban_cfg=cfg.urban,
        seed=cfg.seed,
    )
    n_total = len(full_ds)
    n_val = max(16, int(0.15 * n_total))
    n_train = n_total - n_val
    val_pool_end = min(n_total, n_train + 400)
    pick_indices = np.linspace(n_train, val_pool_end - 1, num=1 if pilot_only else num_eval, dtype=int).tolist()
    batch = collate_floorplan_batch([full_ds[i] for i in pick_indices])
    urban = build_urban_boundary_field(
        batch["horizon_angles"], cfg.urban, batch["wind_dir"], batch["uhi_delta"]
    )

    ckpt_dir = Path("/artifacts") / artifact_subdir
    specs = [
        ("Ground-Truth", None, "gt", {}),
        ("Vanilla-FM", "ckpt_unconstrained.pt", "flow", {"apply_projection": False}),
        ("GSDiff-Guided", "ckpt_gsdiff.pt", "ddpm", {"guidance_lr": 0.08}),
        ("Vanilla-FM+Proj", "ckpt_unconstrained.pt", "flow", {"apply_projection": True}),
        ("Weighted-PBFM", "ckpt_weighted.pt", "flow", {"apply_projection": True}),
        ("PCGrad-PBFM", "ckpt_pcgrad.pt", "flow", {"apply_projection": True}),
        ("No-Urban-Ablation", "ckpt_no_urban.pt", "flow", {"apply_projection": True, "use_urban_conditioning": False}),
        ("PhysArch-Flow (Ours)", "ckpt_physarch_config.pt", "flow", {"apply_projection": True}),
    ]
    if pilot_only:
        specs = [specs[-1]]

    # Generate all layouts first (CPU inference on 24 plans takes ~5-15s/model)
    per_method_records: dict[str, dict[int, dict[str, object]]] = {}
    rc_eui_by_method: dict[str, dict[int, float]] = {}
    sv_by_method: dict[str, dict[int, float]] = {}
    shared_ratio_by_method: dict[str, dict[int, float]] = {}
    severe_warnings: dict[str, list[str]] = {}

    with tempfile.TemporaryDirectory() as tmp_root:
        ep_jobs: list[tuple[str, str, str, float]] = []
        job_meta: dict[str, tuple[str, int]] = {}

        for label, ckpt_name, kind, kw in specs:
            if kind == "gt":
                gen = batch["vertices"].clone()
            else:
                model = CrossScaleFlowTransformer(cfg.model)
                model.load_state_dict(
                    torch.load(ckpt_dir / ckpt_name, map_location=device, weights_only=True)
                )
                model.eval()
                if kind == "ddpm":
                    gen = sample_ddpm_guided(
                        model,
                        batch["room_types"],
                        batch["room_mask"],
                        urban,
                        cfg,
                        seed=cfg.seed + 100,
                        target_areas=batch["target_areas"],
                        envelope_extents=batch["envelope_extents"],
                        **kw,
                    )
                else:
                    gen = sample_floorplans(
                        model,
                        batch["room_types"],
                        batch["room_mask"],
                        urban,
                        cfg,
                        seed=cfg.seed + 100,
                        target_areas=batch["target_areas"],
                        envelope_extents=batch["envelope_extents"],
                        **kw,
                    )

            # Evaluate July peak-week RC surrogate using matched EPW site forcing
            geom = compute_polygon_geometry(gen, room_mask=batch["room_mask"])
            inc = compute_wall_incidence(gen, geom, room_mask=batch["room_mask"])
            rc_metrics = evaluate_thermal_daylight_physics(
                geom, inc, urban, batch["room_types"], batch["room_mask"], cfg.physics
            )
            rc_eui_by_method[label] = {}
            sv_by_method[label] = {}
            shared_ratio_by_method[label] = {}
            per_method_records[label] = {}
            severe_warnings[label] = []

            for local_i in range(len(pick_indices)):
                k_act = int(batch["room_mask"][local_i].sum().item())
                active_a = geom.areas[local_i, :k_act].sum().item()
                active_p = geom.perimeters[local_i, :k_act].sum().item()
                ext_p = inc.exterior_total[local_i, :k_act].sum().item()
                h = cfg.physics.ceiling_height_m
                # Envelope area = exterior walls + adiabatic-free exposed? Use true exterior wall / volume
                sv_ratio = ext_p * h / max(active_a * h, 1.0)
                shared_ratio = max(0.0, (active_p - ext_p) / max(active_p, 1.0))

                clean_polys = []
                clean_types = []
                for k in range(k_act):
                    sp = Polygon(gen[local_i, k].numpy()).buffer(0)
                    if sp.is_empty or sp.area < 0.5:
                        continue
                    if sp.geom_type == "MultiPolygon":
                        sp = max(sp.geoms, key=lambda g: g.area)
                    coords = np.asarray(sp.exterior.coords, dtype=np.float64)[:-1]
                    if len(coords) >= 3:
                        clean_polys.append(coords)
                        clean_types.append(int(batch["room_types"][local_i, k].item()))
                if len(clean_polys) < 2:
                    continue

                tot_area = sum(Polygon(p).area for p in clean_polys)
                safe_lbl = label.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "p")
                run_dir = str(Path(tmp_root) / f"{safe_lbl}_{local_i}")
                Path(run_dir).mkdir(parents=True, exist_ok=True)
                idf_file = export_complex_to_idf(
                    clean_polys,
                    clean_types,
                    batch["horizon_angles"][local_i].numpy(),
                    Path(run_dir) / "model.idf",
                    phys_cfg=cfg.physics,
                    urban_cfg=cfg.urban,
                    run_period=(1, 1, 12, 31),
                    site_location=site_loc,
                    include_internal_gains=True,
                    output_freq="Daily",
                    run_name="AnnualTMY3",
                )
                rc_eui_by_method[label][local_i] = float(rc_metrics.total_eui_kwh_m2[local_i].item())
                sv_by_method[label][local_i] = float(sv_ratio)
                shared_ratio_by_method[label][local_i] = float(shared_ratio)
                ep_jobs.append((str(idf_file), epw_path, run_dir, float(tot_area)))
                job_meta[run_dir] = (label, local_i)

        # Execute all EnergyPlus 24.1.0 annual simulations in parallel across 8 CPU cores
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
            for run_dir, ok, parsed, err_txt in pool.map(_run_one_ep_job, ep_jobs):
                lbl, local_i = job_meta[run_dir]
                if err_txt:
                    severe_warnings[lbl].append(f"s{local_i}:{err_txt}")
                if ok and parsed is not None:
                    per_method_records[lbl][local_i] = parsed

    if pilot_only:
        lbl = "PhysArch-Flow (Ours)"
        recs = per_method_records[lbl]
        return {
            "pilot_ok": len(recs) == 1,
            "site_location": list(site_loc),
            "epw_used": Path(epw_path).name,
            "n_ok": len(recs),
            "warnings": severe_warnings[lbl],
            "sample": next(iter(recs.values())) if recs else None,
        }

    # Summarize every method with 95% bootstrap CIs and monthly profiles
    summary_rows: list[dict[str, object]] = []
    all_rc_july: list[float] = []
    all_ep_july: list[float] = []
    comp_rc_july: list[float] = []
    comp_ep_july: list[float] = []
    compliant_set = {"Ground-Truth", "Weighted-PBFM", "PCGrad-PBFM", "No-Urban-Ablation", "PhysArch-Flow (Ours)"}

    raw_export: dict[str, dict[str, object]] = {}
    for label, _, _, _ in specs:
        recs = per_method_records[label]
        keys = sorted(recs.keys())
        ann_tot = [float(recs[k]["annual_total_kwh"]) / float(recs[k]["area_m2"]) for k in keys]
        ann_cool = [float(recs[k]["annual_cool_kwh"]) / float(recs[k]["area_m2"]) for k in keys]
        ann_heat = [float(recs[k]["annual_heat_kwh"]) / float(recs[k]["area_m2"]) for k in keys]
        july_ep = [float(recs[k]["july_week_kwh"]) / (7.0 * float(recs[k]["area_m2"])) for k in keys]
        july_rc = [rc_eui_by_method[label][k] for k in keys]
        sv_list = [sv_by_method[label][k] for k in keys]
        shr_list = [shared_ratio_by_method[label][k] for k in keys]

        monthly_cool_mean = [
            float(np.mean([recs[k]["monthly_cool_kwh"][m] / float(recs[k]["area_m2"]) for k in keys]))
            if keys else 0.0
            for m in range(12)
        ]
        monthly_heat_mean = [
            float(np.mean([recs[k]["monthly_heat_kwh"][m] / float(recs[k]["area_m2"]) for k in keys]))
            if keys else 0.0
            for m in range(12)
        ]

        all_rc_july.extend(july_rc)
        all_ep_july.extend(july_ep)
        if label in compliant_set:
            comp_rc_july.extend(july_rc)
            comp_ep_july.extend(july_ep)

        tot_m, tot_lo, tot_hi = _bootstrap_ci_mean(ann_tot)
        cool_m, _, _ = _bootstrap_ci_mean(ann_cool)
        heat_m, _, _ = _bootstrap_ci_mean(ann_heat)
        jw_ep_m, _, _ = _bootstrap_ci_mean(july_ep)
        jw_rc_m, _, _ = _bootstrap_ci_mean(july_rc)

        summary_rows.append(
            {
                "method": label,
                "n_valid": len(keys),
                "n_total": len(pick_indices),
                "n_severe_warnings": len(severe_warnings[label]),
                "annual_total_kwh_m2_yr": round(tot_m, 2),
                "annual_total_ci95": [round(tot_lo, 2), round(tot_hi, 2)],
                "annual_cool_kwh_m2_yr": round(cool_m, 2),
                "annual_heat_kwh_m2_yr": round(heat_m, 2),
                "july_week_ep_kwh_m2_day": round(jw_ep_m, 4),
                "july_week_rc_kwh_m2_day": round(jw_rc_m, 4),
                "sv_ratio_mean": round(float(np.mean(sv_list)), 4) if sv_list else 0.0,
                "shared_wall_ratio_mean": round(float(np.mean(shr_list)), 4) if shr_list else 0.0,
                "monthly_cool_kwh_m2": [round(x, 3) for x in monthly_cool_mean],
                "monthly_heat_kwh_m2": [round(x, 3) for x in monthly_heat_mean],
            }
        )
        raw_export[label] = {
            "sample_indices": [int(pick_indices[k]) for k in keys],
            "annual_total": [round(x, 4) for x in ann_tot],
            "annual_cool": [round(x, 4) for x in ann_cool],
            "annual_heat": [round(x, 4) for x in ann_heat],
            "july_ep": [round(x, 5) for x in july_ep],
            "july_rc": [round(x, 5) for x in july_rc],
        }

    # Paired Wilcoxon tests on Annual Total EUI (PhysArch-Flow vs every other method)
    paired_tests: list[dict[str, object]] = []
    ours_recs = per_method_records["PhysArch-Flow (Ours)"]
    for label, _, _, _ in specs:
        if label == "PhysArch-Flow (Ours)":
            continue
        other_recs = per_method_records[label]
        common = sorted(set(ours_recs.keys()) & set(other_recs.keys()))
        if len(common) < 4:
            continue
        ours_arr = np.array([float(ours_recs[k]["annual_total_kwh"]) / float(ours_recs[k]["area_m2"]) for k in common])
        oth_arr = np.array([float(other_recs[k]["annual_total_kwh"]) / float(other_recs[k]["area_m2"]) for k in common])
        diff = oth_arr - ours_arr  # positive means PhysArch-Flow uses less energy
        red_pct = float(100.0 * (oth_arr.mean() - ours_arr.mean()) / max(oth_arr.mean(), 1e-6))
        try:
            _, p_two = wilcoxon(oth_arr, ours_arr, alternative="two-sided")
        except ValueError:
            p_two = 1.0
        dm, dlo, dhi = _bootstrap_ci_mean(diff.tolist())
        paired_tests.append(
            {
                "comparison": f"PhysArch-Flow vs. {label}",
                "n_pairs": len(common),
                "other_mean": round(float(oth_arr.mean()), 2),
                "ours_mean": round(float(ours_arr.mean()), 2),
                "saving_kwh_m2_yr": round(dm, 2),
                "saving_ci95": [round(dlo, 2), round(dhi, 2)],
                "saving_pct": round(red_pct, 2),
                "wilcoxon_p_two_sided": float(p_two),
            }
        )

    def _corr_block(rc_list: list[float], ep_list: list[float]) -> dict[str, float]:
        if len(rc_list) < 4:
            return {"n": len(rc_list), "pearson_r": 0.0, "r2": 0.0, "pearson_p": 1.0, "spearman_rho": 0.0, "spearman_p": 1.0}
        pr, pp = pearsonr(rc_list, ep_list)
        sr, sp = spearmanr(rc_list, ep_list)
        return {
            "n": len(rc_list),
            "pearson_r": round(float(pr), 4),
            "r2": round(float(pr ** 2), 4),
            "pearson_p": float(pp),
            "spearman_rho": round(float(sr), 4),
            "spearman_p": float(sp),
        }

    return {
        "dataset": dataset,
        "climate": climate,
        "epw_used": Path(epw_path).name,
        "site_location": list(site_loc),
        "july_week_mean_temp_c": round(mean_t, 2),
        "n_train_split": n_train,
        "n_val_split": n_val,
        "eval_indices": [int(x) for x in pick_indices],
        "summary": summary_rows,
        "paired_tests_annual": paired_tests,
        "rc_vs_eplus_july_all_8": _corr_block(all_rc_july, all_ep_july),
        "rc_vs_eplus_july_compliant_5": _corr_block(comp_rc_july, comp_ep_july),
        "raw": raw_export,
    }


@app.local_entrypoint()
def main(
    mode: str = "all",
    num_eval: int = 24,
    out_dir: str = "outputs/energyplus_v11",
) -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if mode == "pilot":
        rep = validate_energyplus_annual_v11.remote(
            artifact_subdir="msd_e80_n3500_v10",
            dataset="msd",
            climate="chicago",
            num_eval=1,
            pilot_only=True,
        )
        print(json.dumps(rep, indent=2))
        return

    jobs = [
        ("msd", "msd_e80_n3500_v10", "san.francisco"),
        ("msd", "msd_e80_n3500_v10", "tampa"),
        ("msd", "msd_e80_n3500_v10", "chicago"),
        ("resplan", "resplan_e80_n5000_v10", "san.francisco"),
        ("resplan", "resplan_e80_n5000_v10", "tampa"),
        ("resplan", "resplan_e80_n5000_v10", "chicago"),
    ]
    handles = [
        (ds, cl, validate_energyplus_annual_v11.spawn(sub, ds, cl, num_eval, False))
        for ds, sub, cl in jobs
    ]
    for ds, cl, h in handles:
        rep = h.get()
        slug = cl.replace(".", "_")
        fp = out_path / f"ep_annual_{ds}_{slug}.json"
        fp.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"=== Saved {fp} ===")
        print("  All-8 corr:", rep["rc_vs_eplus_july_all_8"])
        print("  Compliant-5 corr:", rep["rc_vs_eplus_july_compliant_5"])
        for row in rep["summary"]:
            print(
                f"  {row['method']:22s} | n={row['n_valid']:2d}/{row['n_total']:2d} | "
                f"Tot={row['annual_total_kwh_m2_yr']:6.2f} (C={row['annual_cool_kwh_m2_yr']:5.2f}, H={row['annual_heat_kwh_m2_yr']:5.2f}) | "
                f"S/V={row['sv_ratio_mean']:.3f}"
            )
