"""
Modal Statistical Rigor & Multi-Seed Baseline Suite (v11 — Building Simulation Edition).

1. Evaluates all 12 model configurations + Ground-Truth on the exact N=400 held-out
   test complexes of MSD and ResPlan, computing:
   - 95% bootstrap confidence intervals (2,000 resamples)
   - Envelope Surface-to-Volume ratio (S/V) and Shared Interior Wall Ratio
   - Two-sided paired Wilcoxon signed-rank tests + Holm-Bonferroni correction
     (PhysArch-Flow vs. Ground-Truth and key baselines)
   - Exact failure diagnostics for every non-compliant PhysArch-Flow complex
2. Trains 3-seed Weighted-PBFM and PCGrad-PBFM on MSD (seeds 42, 123, 777;
   4-layer, d=192, 60 epochs, 2,500 units) matching outputs/ablations_v9/multiseed_msd.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("physarch-stats-v11")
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
        "pillow>=10.0.0",
        "matplotlib>=3.9.0",
        "tqdm>=4.66.0",
    )
    .add_local_dir("src", remote_path="/root/project/src")
    .add_local_dir("scripts", remote_path="/root/project/scripts")
    .add_local_file("pyproject.toml", remote_path="/root/project/pyproject.toml")
)


def _boot_ci(arr, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    import numpy as np

    a = np.asarray(arr, dtype=np.float64)
    m = float(a.mean())
    if len(a) < 2:
        return m, m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    bm = a[idx].mean(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return m, float(lo), float(hi)


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj


@app.function(image=image, gpu="A10G", timeout=1800, volumes={"/artifacts": volume})
def run_full_stats_v11(dataset: str = "msd", artifact_subdir: str = "msd_e80_n3500_v10") -> dict[str, object]:
    import os
    import sys

    import numpy as np
    import torch
    from scipy.stats import wilcoxon
    from shapely.geometry import Polygon

    volume.reload()
    os.environ["PYTHONPATH"] = "/root/project/src"
    sys.path.insert(0, "/root/project/src")

    from physarch.config import ExperimentConfig
    from physarch.constraints.code_compliance import evaluate_code_compliance
    from physarch.data.floorplan_dataset import (
        collate_floorplan_batch,
        load_msd_hf,
        load_resplan_hf,
    )
    from physarch.models.flow_transformer import CrossScaleFlowTransformer
    from physarch.physics.thermal_rc import evaluate_thermal_daylight_physics
    from physarch.topology.cell_complex import compute_polygon_geometry, compute_wall_incidence
    from physarch.training.ddpm_baseline import sample_ddpm_guided
    from physarch.training.flow_trainer import sample_floorplans
    from physarch.urban.microclimate import build_urban_boundary_field

    cfg = ExperimentConfig()
    cfg.model.hidden_dim = 256
    cfg.model.num_layers = 6
    device = torch.device("cuda")
    ckpt_dir = Path("/artifacts") / artifact_subdir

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
    val_ds = [full_ds[i] for i in range(n_train, min(n_total, n_train + 400))]
    batch = collate_floorplan_batch(val_ds)
    n_eval = len(val_ds)

    rtypes = batch["room_types"].to(device)
    rmask = batch["room_mask"].to(device)
    horiz = batch["horizon_angles"].to(device)
    wdir = batch["wind_dir"].to(device)
    uhi = batch["uhi_delta"].to(device)
    env_ext = batch["envelope_extents"].to(device)
    t_areas = batch["target_areas"].to(device)

    urban = build_urban_boundary_field(horiz, cfg.urban, wdir, uhi)
    shift_sec = max(1, horiz.shape[-1] // 4)
    urban_rot = build_urban_boundary_field(
        torch.roll(horiz, shifts=shift_sec, dims=-1),
        cfg.urban,
        torch.remainder(wdir + 0.5 * torch.pi, 2.0 * torch.pi),
        uhi,
    )

    specs = [
        ("Ground-Truth", None, "gt", {}),
        ("DDPM-Guided", "ckpt_ddpm.pt", "ddpm", {"guidance_lr": 0.08}),
        ("GSDiff-Guided", "ckpt_gsdiff.pt", "ddpm", {"guidance_lr": 0.08}),
        ("Vanilla-FM", "ckpt_unconstrained.pt", "flow", {"apply_projection": False}),
        ("Vanilla-FM+Proj", "ckpt_unconstrained.pt", "flow", {"apply_projection": True}),
        ("PostHoc-Guided", "ckpt_unconstrained.pt", "flow", {"apply_projection": False, "posthoc_guidance_lr": 0.12}),
        ("Weighted-RawODE", "ckpt_weighted.pt", "flow", {"apply_projection": False}),
        ("Weighted-PBFM", "ckpt_weighted.pt", "flow", {"apply_projection": True}),
        ("PCGrad-PBFM", "ckpt_pcgrad.pt", "flow", {"apply_projection": True}),
        ("Std-ConFIG-PBFM", "ckpt_std_config.pt", "flow", {"apply_projection": True}),
        ("No-Urban-Ablation", "ckpt_no_urban.pt", "flow", {"apply_projection": True, "use_urban_conditioning": False}),
        ("PhysArch-RawODE", "ckpt_physarch_config.pt", "flow", {"apply_projection": False}),
        ("PhysArch-Flow (Ours)", "ckpt_physarch_config.pt", "flow", {"apply_projection": True}),
    ]

    cache: dict[str, dict[str, np.ndarray]] = {}
    summary: list[dict[str, object]] = []
    failure_diags: list[dict[str, object]] = []

    def _infer_full(model, kind, kw):
        if kind == "ddpm":
            return sample_ddpm_guided(
                model,
                rtypes,
                rmask,
                urban,
                cfg,
                seed=cfg.seed + 100,
                target_areas=t_areas,
                envelope_extents=env_ext,
                **kw,
            )
        return sample_floorplans(
            model,
            rtypes,
            rmask,
            urban,
            cfg,
            seed=cfg.seed + 100,
            target_areas=t_areas,
            envelope_extents=env_ext,
            **kw,
        )

    loaded_models: dict[str, CrossScaleFlowTransformer] = {}
    for label, ckpt_name, kind, kw in specs:
        if kind == "gt":
            verts = batch["vertices"].to(device)
        else:
            if ckpt_name not in loaded_models:
                m = CrossScaleFlowTransformer(cfg.model).to(device)
                m.load_state_dict(torch.load(ckpt_dir / ckpt_name, map_location=device, weights_only=True))
                m.eval()
                loaded_models[ckpt_name] = m
            verts = _infer_full(loaded_models[ckpt_name], kind, kw)

        with torch.no_grad():
            geom = compute_polygon_geometry(verts, room_mask=rmask)
            inc = compute_wall_incidence(verts, geom, room_mask=rmask)
            phys = evaluate_thermal_daylight_physics(geom, inc, urban, rtypes, rmask, cfg.physics)
            phys_rot = evaluate_thermal_daylight_physics(geom, inc, urban_rot, rtypes, rmask, cfg.physics)
            code = evaluate_code_compliance(
                verts, geom, inc, rtypes, rmask, cfg.code, envelope_extents=env_ext, target_areas=t_areas
            )

            active_f = rmask.to(verts.dtype)
            area_mae_per = ((geom.areas - t_areas).abs() * active_f).sum(dim=-1) / active_f.sum(dim=-1).clamp(min=1.0)
            tot_area = (geom.areas * active_f).sum(dim=-1).clamp(min=1.0)
            tot_perim = (geom.perimeters * active_f).sum(dim=-1).clamp(min=1.0)
            ext_perim = (inc.exterior_total * active_f).sum(dim=-1)
            shared_wall_ratio = ((tot_perim - ext_perim) / tot_perim).clamp(min=0.0, max=1.0)
            sv_ext = ext_perim / tot_area  # equals ext_wall_area / volume since h_ceil cancels

        # Exact Shapely overlap + compliance flags
        v_np = verts.detach().cpu().numpy()
        m_np = rmask.detach().cpu().numpy()
        cvr_flags = np.zeros(n_eval, dtype=np.float64)
        for b in range(n_eval):
            k_act = int(m_np[b].sum())
            polys = [Polygon(v_np[b, k]).buffer(0) for k in range(k_act)]
            ta = sum(p.area for p in polys)
            ov = sum(polys[i].intersection(polys[j]).area for i in range(k_act) for j in range(i + 1, k_act))
            ov_r = ov / max(ta, 1.0)
            c_loss = float(code.containment_loss[b].item())
            f_val = float(code.fiedler_values[b].item())
            dl_fac = float(code.daylight_facade_loss[b].item())
            ok = (ov_r <= 0.04) and (c_loss < 0.10) and (f_val >= 0.5 * cfg.code.min_egress_fiedler_value) and (dl_fac < 0.08)
            cvr_flags[b] = 0.0 if ok else 1.0
            if label == "PhysArch-Flow (Ours)" and not ok:
                failure_diags.append(
                    {
                        "val_local_idx": b,
                        "dataset_idx": n_train + b,
                        "k_rooms": k_act,
                        "overlap_ratio": round(ov_r, 5),
                        "containment_loss": round(c_loss, 5),
                        "fiedler_lambda2": round(f_val, 5),
                        "daylight_facade_loss": round(dl_fac, 5),
                        "reasons": [
                            r
                            for cond, r in [
                                (ov_r > 0.04, "overlap>4%"),
                                (c_loss >= 0.10, "containment>=0.10"),
                                (f_val < 0.5 * cfg.code.min_egress_fiedler_value, "fiedler<0.04"),
                                (dl_fac >= 0.08, "daylight_facade>=0.08"),
                            ]
                            if cond
                        ],
                    }
                )

        eui_np = phys.total_eui_kwh_m2.cpu().numpy()
        dh_np = phys.discomfort_degree_h.cpu().numpy()
        dl_np = phys.daylight_deficit.cpu().numpy()
        l2_np = code.fiedler_values.cpu().numpy()
        eg_np = (code.fiedler_values >= 0.5 * cfg.code.min_egress_fiedler_value).float().cpu().numpy()
        or_np = code.orthogonality_loss.cpu().numpy()
        am_np = area_mae_per.cpu().numpy()
        sw_np = shared_wall_ratio.cpu().numpy()
        sv_np = sv_ext.cpu().numpy()
        ml = phys.physics_loss.cpu().numpy()
        pl = phys_rot.physics_loss.cpu().numpy()
        uag_pct = float(100.0 * (pl.mean() - ml.mean()) / max(pl.mean(), 1e-6))
        try:
            _, uag_p = wilcoxon(pl, ml, alternative="greater")
        except ValueError:
            uag_p = 1.0

        cache[label] = {
            "eui": eui_np,
            "dh": dh_np,
            "dl": dl_np,
            "l2": l2_np,
            "or": or_np,
            "am": am_np,
            "sw": sw_np,
            "sv": sv_np,
            "cvr": cvr_flags,
        }

        em, elo, ehi = _boot_ci(eui_np)
        dm, dlo, dhi = _boot_ci(dh_np)
        dlm, dllo, dlhi = _boot_ci(dl_np)
        l2m, l2lo, l2hi = _boot_ci(l2_np)
        orm, orlo, orhi = _boot_ci(or_np)
        amm, amlo, amhi = _boot_ci(am_np)
        swm, swlo, swhi = _boot_ci(sw_np)
        svm, svlo, svhi = _boot_ci(sv_np)

        summary.append(
            {
                "method": label,
                "cvr_pct": round(100.0 * float(cvr_flags.mean()), 2),
                "n_violations": int(cvr_flags.sum()),
                "eui_mean": round(em, 4),
                "eui_ci95": [round(elo, 4), round(ehi, 4)],
                "dh_mean": round(dm, 2),
                "dh_ci95": [round(dlo, 2), round(dhi, 2)],
                "daylight_def_mean": round(dlm, 4),
                "daylight_def_ci95": [round(dllo, 4), round(dlhi, 4)],
                "fiedler_mean": round(l2m, 4),
                "fiedler_ci95": [round(l2lo, 4), round(l2hi, 4)],
                "egress_pct": round(100.0 * float(eg_np.mean()), 2),
                "ortho_err_mean": round(orm, 4),
                "ortho_err_ci95": [round(orlo, 4), round(orhi, 4)],
                "area_mae_mean": round(amm, 3),
                "area_mae_ci95": [round(amlo, 3), round(amhi, 3)],
                "shared_wall_ratio_mean": round(swm, 4),
                "shared_wall_ratio_ci95": [round(swlo, 4), round(swhi, 4)],
                "sv_ratio_mean": round(svm, 4),
                "sv_ratio_ci95": [round(svlo, 4), round(svhi, 4)],
                "uag_pct": round(uag_pct, 2),
                "uag_p_value": float(uag_p),
            }
        )

    # Paired Wilcoxon + Holm-Bonferroni: PhysArch-Flow vs key comparators
    comps = [
        "Ground-Truth",
        "Vanilla-FM",
        "GSDiff-Guided",
        "Vanilla-FM+Proj",
        "Weighted-PBFM",
        "PCGrad-PBFM",
        "Std-ConFIG-PBFM",
        "No-Urban-Ablation",
    ]
    ours = cache["PhysArch-Flow (Ours)"]
    raw_tests = []
    for metric_key in ("eui", "dh", "am", "or", "sw", "sv"):
        p_list = []
        block = []
        for comp in comps:
            oth = cache[comp][metric_key]
            cur = ours[metric_key]
            diff = cur - oth
            try:
                _, pv = wilcoxon(cur, oth, alternative="two-sided")
            except ValueError:
                pv = 1.0
            dm, dlo, dhi = _boot_ci(diff)
            p_list.append(float(pv))
            block.append(
                {
                    "metric": metric_key,
                    "comparator": comp,
                    "ours_minus_other_mean": round(dm, 5),
                    "diff_ci95": [round(dlo, 5), round(dhi, 5)],
                    "wilcoxon_p_raw": float(pv),
                }
            )
        p_adj = _holm_adjust(p_list)
        for item, pa in zip(block, p_adj):
            item["wilcoxon_p_holm"] = float(pa)
        raw_tests.extend(block)

    return {
        "dataset": dataset,
        "n_eval": n_eval,
        "n_train_split": n_train,
        "n_val_split": n_val,
        "summary_with_ci95": summary,
        "paired_wilcoxon_holm": raw_tests,
        "physarch_failure_diagnostics": failure_diags,
    }


@app.function(image=image, gpu="A10G", timeout=1800, volumes={"/artifacts": volume})
def run_multiseed_baseline(mode: str, seed: int) -> dict[str, object]:
    """Train & evaluate Weighted-PBFM or PCGrad-PBFM matching multiseed_msd.json (4L, d=192, 60ep, N=2500)."""
    import os
    import subprocess
    import sys

    volume.reload()
    out_dir = f"/artifacts/multiseed_msd_s{seed}_v11_{mode}"
    os.chdir("/root/project")
    env = os.environ.copy()
    env["PYTHONPATH"] = "/root/project/src"
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    subprocess.run(
        [
            sys.executable,
            "scripts/run_benchmark.py",
            "--dataset",
            "msd",
            "--max-samples",
            "2500",
            "--epochs",
            "60",
            "--batch-size",
            "64",
            "--lr",
            "5e-4",
            "--hidden-dim",
            "192",
            "--num-layers",
            "4",
            "--seed",
            str(seed),
            "--output-dir",
            out_dir,
            "--only-mode",
            mode,
            "--train-only",
        ],
        env=env,
        check=True,
    )
    volume.commit()

    # Evaluate the trained checkpoint on the identical held-out split
    sys.path.insert(0, "/root/project/src")
    import torch

    from physarch.config import ExperimentConfig
    from physarch.data.floorplan_dataset import collate_floorplan_batch, load_msd_hf
    from physarch.eval.metrics import evaluate_generated_batch
    from physarch.models.flow_transformer import CrossScaleFlowTransformer
    from physarch.training.flow_trainer import sample_floorplans
    from physarch.urban.microclimate import build_urban_boundary_field

    cfg = ExperimentConfig()
    cfg.seed = seed
    cfg.model.hidden_dim = 192
    cfg.model.num_layers = 4
    device = torch.device("cuda")

    full_ds = load_msd_hf(
        split="train",
        max_samples=2500,
        max_rooms=cfg.model.max_rooms,
        vertices_per_room=cfg.model.vertices_per_room,
        urban_cfg=cfg.urban,
        seed=seed,
    )
    n_val = max(16, int(0.15 * len(full_ds)))
    n_train = len(full_ds) - n_val
    val_batch = collate_floorplan_batch([full_ds[i] for i in range(n_train, len(full_ds))])
    urban = build_urban_boundary_field(
        val_batch["horizon_angles"].to(device),
        cfg.urban,
        val_batch["wind_dir"].to(device),
        val_batch["uhi_delta"].to(device),
    )
    model = CrossScaleFlowTransformer(cfg.model).to(device)
    model.load_state_dict(torch.load(Path(out_dir) / f"ckpt_{mode}.pt", map_location=device, weights_only=True))
    model.eval()
    gen = sample_floorplans(
        model,
        val_batch["room_types"].to(device),
        val_batch["room_mask"].to(device),
        urban,
        cfg,
        seed=seed + 100,
        apply_projection=True,
        target_areas=val_batch["target_areas"].to(device),
        envelope_extents=val_batch["envelope_extents"].to(device),
    )
    rep = evaluate_generated_batch(
        "Weighted-PBFM" if mode == "weighted" else "PCGrad-PBFM",
        gen,
        val_batch["room_types"].to(device),
        val_batch["room_mask"].to(device),
        val_batch["horizon_angles"],
        val_batch["wind_dir"],
        val_batch["uhi_delta"],
        cfg,
        envelope_extents=val_batch["envelope_extents"],
        target_areas=val_batch["target_areas"],
    )
    return {"mode": mode, "seed": seed, "result": rep.to_dict()}


@app.local_entrypoint()
def main(task: str = "all", out_dir: str = "outputs/stats_v11") -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if task in ("all", "stats"):
        h_msd = run_full_stats_v11.spawn("msd", "msd_e80_n3500_v10")
        h_res = run_full_stats_v11.spawn("resplan", "resplan_e80_n5000_v10")
        for ds_name, h in [("msd", h_msd), ("resplan", h_res)]:
            rep = h.get()
            fp = out_path / f"stats_{ds_name}_v11.json"
            fp.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print(f"=== Saved {fp} ===")
            print(f"  PhysArch-Flow failures ({len(rep['physarch_failure_diagnostics'])}):", rep["physarch_failure_diagnostics"])
            for row in rep["summary_with_ci95"]:
                print(
                    f"  {row['method']:22s} | CVR={row['cvr_pct']:5.2f} | EUI={row['eui_mean']:.4f} {row['eui_ci95']} | "
                    f"SW={row['shared_wall_ratio_mean']:.3f} | S/V={row['sv_ratio_mean']:.3f} | MAE={row['area_mae_mean']:.3f}"
                )

    if task in ("all", "multiseed"):
        ms_handles = [
            run_multiseed_baseline.spawn(mode, seed)
            for mode in ("weighted", "pcgrad")
            for seed in (42, 123, 777)
        ]
        ms_results = [h.get() for h in ms_handles]
        fp = out_path / "multiseed_baselines_v11.json"
        fp.write_text(json.dumps(ms_results, indent=2), encoding="utf-8")
        print(f"=== Saved {fp} ===")
        for item in ms_results:
            r = item["result"]
            print(f"  {item['mode']:10s} s{item['seed']} | CVR={r['cvr_pct']:5.2f} | EUI={r['eui_mean']:.4f} | MAE={r['area_mae_m2']:.3f} | UAG={r['uag_pct']:+.2f}")
