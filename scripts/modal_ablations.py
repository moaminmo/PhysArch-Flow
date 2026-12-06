"""
Modal Cloud Sensitivity, Controlled Urban Intervention, and Multi-Seed Stability Suite.

Runs:
  1. ODE integration steps sweep (4, 8, 16, 32, 64) on trained PhysArch-Flow.
  2. Proximal manifold projection steps sweep (0, 5, 15, 25) showing raw-ODE capability.
  3. Controlled Urban Canyon H/W sweep (0.2, 0.8, 1.5, 2.5) + paired E-W vs. N-S
     cross-evaluation with Wilcoxon signed-rank significance p-values.
  4. Multi-seed stability across 3 random seeds (42, 123, 777) on MSD.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("physarch-ablations-suite")
volume = modal.Volume.from_name("physarch-artifacts", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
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
        "matplotlib>=3.9.0",
        "tqdm>=4.66.0",
    )
    .add_local_dir("src", remote_path="/root/project/src")
    .add_local_dir("scripts", remote_path="/root/project/scripts")
    .add_local_file("pyproject.toml", remote_path="/root/project/pyproject.toml")
)


@app.function(image=image, gpu="A10G", timeout=1800, volumes={"/artifacts": volume})
def run_sensitivity_and_urban_intervention(
    artifact_subdir: str = "msd_e80_n3500_v3",
    dataset: str = "msd",
    max_samples: int = 3500,
) -> dict[str, object]:
    import math
    import os
    import sys
    import time

    import numpy as np
    import torch
    from scipy.stats import ttest_rel, wilcoxon

    volume.reload()
    os.environ["PYTHONPATH"] = "/root/project/src"
    sys.path.insert(0, "/root/project/src")

    from physarch.config import ExperimentConfig
    from physarch.data.floorplan_dataset import (
        collate_floorplan_batch,
        load_msd_hf,
        load_resplan_hf,
    )
    from physarch.eval.metrics import evaluate_generated_batch
    from physarch.models.flow_transformer import CrossScaleFlowTransformer
    from physarch.physics.thermal_rc import evaluate_thermal_daylight_physics
    from physarch.topology.cell_complex import compute_polygon_geometry, compute_wall_incidence
    from physarch.training.flow_trainer import sample_floorplans
    from physarch.urban.microclimate import build_urban_boundary_field

    cfg = ExperimentConfig()
    cfg.model.hidden_dim = 256
    cfg.model.num_layers = 6
    device = torch.device("cuda")

    loader_fn = load_msd_hf if dataset == "msd" else load_resplan_hf
    full_ds = loader_fn(
        split="train",
        max_samples=max_samples,
        max_rooms=cfg.model.max_rooms,
        vertices_per_room=cfg.model.vertices_per_room,
        urban_cfg=cfg.urban,
        seed=cfg.seed,
    )
    n_val = min(256, max(32, int(0.15 * len(full_ds))))
    start_idx = len(full_ds) - n_val
    val_batch = collate_floorplan_batch([full_ds[i] for i in range(start_idx, len(full_ds))])

    ckpt_path = Path("/artifacts") / artifact_subdir / "ckpt_physarch_config.pt"
    model = CrossScaleFlowTransformer(cfg.model).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    val_urban = build_urban_boundary_field(
        val_batch["horizon_angles"].to(device),
        cfg.urban,
        val_batch["wind_dir"].to(device),
        val_batch["uhi_delta"].to(device),
    )

    # 1. ODE Integration Steps Sweep (Latency vs Quality)
    ode_sweep = []
    for n_steps in [4, 8, 16, 32, 64]:
        cfg.model.ode_steps_inference = n_steps
        cfg.model.projection_steps_inference = 25
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        gen = sample_floorplans(
            model,
            val_batch["room_types"],
            val_batch["room_mask"],
            val_urban,
            cfg,
            seed=142,
            target_areas=val_batch["target_areas"],
            envelope_extents=val_batch["envelope_extents"],
        )
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / n_val
        rep = evaluate_generated_batch(
            f"ODE-{n_steps}",
            gen,
            val_batch["room_types"].to(device),
            val_batch["room_mask"].to(device),
            val_batch["horizon_angles"],
            val_batch["wind_dir"],
            val_batch["uhi_delta"],
            cfg,
            envelope_extents=val_batch["envelope_extents"],
            target_areas=val_batch["target_areas"],
            latency_ms_per_plan=ms,
        )
        ode_sweep.append(rep.to_dict())

    # 2. Proximal Projection Steps Sweep (Raw ODE=0 vs Projected)
    cfg.model.ode_steps_inference = 32
    proj_sweep = []
    for p_steps in [0, 5, 15, 25]:
        cfg.model.projection_steps_inference = p_steps
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        gen = sample_floorplans(
            model,
            val_batch["room_types"],
            val_batch["room_mask"],
            val_urban,
            cfg,
            seed=142,
            apply_projection=(p_steps > 0),
            target_areas=val_batch["target_areas"],
            envelope_extents=val_batch["envelope_extents"],
        )
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) * 1000.0 / n_val
        rep = evaluate_generated_batch(
            f"Proj-{p_steps}",
            gen,
            val_batch["room_types"].to(device),
            val_batch["room_mask"].to(device),
            val_batch["horizon_angles"],
            val_batch["wind_dir"],
            val_batch["uhi_delta"],
            cfg,
            envelope_extents=val_batch["envelope_extents"],
            target_areas=val_batch["target_areas"],
            latency_ms_per_plan=ms,
        )
        proj_sweep.append(rep.to_dict())

    # 3. Controlled Urban Canyon Density Sweep (H/W in {0.2, 0.8, 1.5, 2.5})
    s_cnt = cfg.urban.num_azimuth_sectors
    az = torch.linspace(0.0, 2.0 * math.pi, s_cnt + 1, device=device)[:-1]
    hw_sweep = []
    cfg.model.projection_steps_inference = 25
    for hw in [0.2, 0.8, 1.5, 2.5]:
        h_ang = torch.atan(hw * torch.abs(torch.sin(az))).unsqueeze(0).expand(n_val, s_cnt)
        svf = torch.cos(h_ang).square().mean(dim=-1)
        uhi = cfg.urban.uhi_delta_c * torch.clamp(1.15 - svf, min=0.0, max=1.5)
        wdir = torch.full((n_val,), math.radians(240.0), device=device)
        u_hw = build_urban_boundary_field(h_ang, cfg.urban, wdir, uhi)
        gen = sample_floorplans(
            model,
            val_batch["room_types"],
            val_batch["room_mask"],
            u_hw,
            cfg,
            seed=142,
            target_areas=val_batch["target_areas"],
            envelope_extents=val_batch["envelope_extents"],
        )
        rep = evaluate_generated_batch(
            f"HW-{hw}",
            gen,
            val_batch["room_types"].to(device),
            val_batch["room_mask"].to(device),
            h_ang,
            wdir,
            uhi,
            cfg,
            envelope_extents=val_batch["envelope_extents"],
            target_areas=val_batch["target_areas"],
        )
        d = rep.to_dict()
        d["mean_svf"] = round(float(svf.mean().item()), 3)
        hw_sweep.append(d)

    # 4. Controlled Paired Canyon Cross-Evaluation: East-West (rot=0) vs North-South (rot=pi/2)
    h_ew = torch.atan(2.5 * torch.abs(torch.sin(az))).unsqueeze(0).expand(n_val, s_cnt)
    h_ns = torch.atan(2.5 * torch.abs(torch.cos(az))).unsqueeze(0).expand(n_val, s_cnt)
    w_ew = torch.full((n_val,), math.radians(0.0), device=device)
    w_ns = torch.full((n_val,), math.radians(90.0), device=device)
    uhi_c = torch.full((n_val,), 2.2, device=device)

    u_ew = build_urban_boundary_field(h_ew, cfg.urban, w_ew, uhi_c)
    u_ns = build_urban_boundary_field(h_ns, cfg.urban, w_ns, uhi_c)

    gen_ew = sample_floorplans(
        model, val_batch["room_types"], val_batch["room_mask"], u_ew, cfg, seed=142,
        target_areas=val_batch["target_areas"], envelope_extents=val_batch["envelope_extents"]
    )
    gen_ns = sample_floorplans(
        model, val_batch["room_types"], val_batch["room_mask"], u_ns, cfg, seed=142,
        target_areas=val_batch["target_areas"], envelope_extents=val_batch["envelope_extents"]
    )

    def _eval_phys(verts: torch.Tensor, urban_field) -> torch.Tensor:
        g = compute_polygon_geometry(verts, room_mask=val_batch["room_mask"].to(device))
        inc = compute_wall_incidence(verts, g, room_mask=val_batch["room_mask"].to(device))
        return evaluate_thermal_daylight_physics(
            g, inc, urban_field, val_batch["room_types"].to(device), val_batch["room_mask"].to(device), cfg.physics
        ).physics_loss.detach().cpu()

    loss_ew_in_ew = _eval_phys(gen_ew, u_ew)
    loss_ns_in_ew = _eval_phys(gen_ns, u_ew)
    loss_ns_in_ns = _eval_phys(gen_ns, u_ns)
    loss_ew_in_ns = _eval_phys(gen_ew, u_ns)

    matched_all = torch.cat([loss_ew_in_ew, loss_ns_in_ns]).numpy()
    swapped_all = torch.cat([loss_ns_in_ew, loss_ew_in_ns]).numpy()
    cross_gain = float(100.0 * (swapped_all.mean() - matched_all.mean()) / max(swapped_all.mean(), 1e-6))
    diffs = swapped_all - matched_all
    if np.all(diffs == 0):
        cross_p_w, cross_p_t = 1.0, 1.0
    else:
        _, cross_p_w = wilcoxon(diffs, alternative="greater", zero_method="wilcox", method="asymptotic")
        _, cross_p_t = ttest_rel(swapped_all, matched_all, alternative="greater")

    return {
        "dataset": dataset,
        "n_val": n_val,
        "ode_steps_sweep": ode_sweep,
        "projection_steps_sweep": proj_sweep,
        "canyon_hw_sweep": hw_sweep,
        "paired_canyon_adaptation": {
            "matched_phys_loss": round(float(matched_all.mean()), 4),
            "swapped_phys_loss": round(float(swapped_all.mean()), 4),
            "adaptation_gain_pct": round(cross_gain, 2),
            "wilcoxon_p_value": float(cross_p_w),
            "paired_t_p_value": float(cross_p_t),
            "pct_improved_pairs": round(float(100.0 * np.mean(diffs > 0.0)), 2),
        },
    }


@app.function(image=image, gpu="A10G", timeout=1800, volumes={"/artifacts": volume})
def run_seed_trial(seed: int, dataset: str = "msd", max_samples: int = 2500, epochs: int = 60) -> dict[str, object]:
    import os
    import subprocess
    import sys

    os.chdir("/root/project")
    env = os.environ.copy()
    env["PYTHONPATH"] = "/root/project/src"
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    out_dir = f"/artifacts/multiseed_{dataset}_s{seed}_v9"
    for mode in ["unconstrained", "physarch_config"]:
        subprocess.run(
            [
                sys.executable,
                "scripts/run_benchmark.py",
                "--dataset", dataset,
                "--max-samples", str(max_samples),
                "--epochs", str(epochs),
                "--batch-size", "64",
                "--lr", "5e-4",
                "--hidden-dim", "192",
                "--num-layers", "4",
                "--seed", str(seed),
                "--output-dir", out_dir,
                "--only-mode", mode,
                "--train-only",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            "scripts/run_benchmark.py",
            "--dataset", dataset,
            "--max-samples", str(max_samples),
            "--epochs", str(epochs),
            "--batch-size", "64",
            "--hidden-dim", "192",
            "--num-layers", "4",
            "--seed", str(seed),
            "--output-dir", out_dir,
            "--eval-only",
        ],
        env=env,
        check=True,
    )
    volume.commit()
    res = json.loads((Path(out_dir) / "benchmark_results.json").read_text(encoding="utf-8"))
    return {"seed": seed, "results": res}


@app.local_entrypoint()
def main(
    run_mode: str = "all",
    local_dir: str = "outputs/ablations",
) -> None:
    import numpy as np

    out = Path(local_dir)
    out.mkdir(parents=True, exist_ok=True)

    if run_mode in ("all", "sensitivity"):
        sens_msd = run_sensitivity_and_urban_intervention.remote("msd_e80_n3500_v9", "msd", 3500)
        (out / "sensitivity_msd.json").write_text(json.dumps(sens_msd, indent=2), encoding="utf-8")
        print("Saved MSD sensitivity:", json.dumps(sens_msd["paired_canyon_adaptation"], indent=2))
        sens_res = run_sensitivity_and_urban_intervention.remote("resplan_e80_n5000_v9", "resplan", 5000)
        (out / "sensitivity_resplan.json").write_text(json.dumps(sens_res, indent=2), encoding="utf-8")
        print("Saved ResPlan sensitivity:", json.dumps(sens_res["paired_canyon_adaptation"], indent=2))

    if run_mode in ("all", "multiseed"):
        handles = [run_seed_trial.spawn(s, "msd", 2500, 60) for s in [42, 123, 777]]
        seed_runs = [h.get() for h in handles]
        summary: dict[str, dict[str, str]] = {}
        for method in ["Vanilla-FM", "PhysArch-Flow (Ours)"]:
            rows = [r for run in seed_runs for r in run["results"] if r["method"] == method]
            if not rows:
                continue
            summary[method] = {}
            for key in ["cvr_pct", "eui_mean", "egress_connected_pct", "area_mae_m2", "uag_pct"]:
                vals = np.array([float(row[key]) for row in rows])
                summary[method][key] = f"{vals.mean():.2f} +/- {vals.std():.2f}"
        payload = {"seeds": [42, 123, 777], "summary_mean_std": summary, "raw": seed_runs}
        (out / "multiseed_msd.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("Saved multi-seed summary:", json.dumps(summary, indent=2))
