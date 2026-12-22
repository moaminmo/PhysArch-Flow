"""
Modal Cloud Runner for SOTA Baselines (GSDiff-Guided, Vanilla-FM+Proj, PCGrad-PBFM,
Std-ConFIG-PBFM) and 400-Complex Discrete BIM/IDF Chain-Complex Homology Audit.
"""

from __future__ import annotations

import modal

app = modal.App("physarch-sota-v10")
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


@app.function(image=image, gpu="A10G", timeout=3600, volumes={"/artifacts": volume})
def seed_v10_from_v9(src_dir: str, dst_dir: str) -> list[str]:
    import shutil
    from pathlib import Path

    volume.reload()
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    for m in ["ddpm", "unconstrained", "weighted", "no_urban", "physarch_config"]:
        p = src / f"ckpt_{m}.pt"
        if p.exists() and not (dst / p.name).exists():
            shutil.copy2(p, dst / p.name)
            copied.append(m)
    volume.commit()
    return copied


@app.function(image=image, gpu="A10G", timeout=3600, volumes={"/artifacts": volume})
def train_new_mode(
    mode: str,
    dataset: str,
    max_samples: int,
    epochs: int,
    batch_size: int,
    out_dir: str,
) -> str:
    import os
    import subprocess
    import sys
    from pathlib import Path

    volume.reload()
    if (Path(out_dir) / f"ckpt_{mode}.pt").exists():
        print(f"Skipping {mode}; already exists in {out_dir}")
        return mode

    os.chdir("/root/project")
    env = os.environ.copy()
    env["PYTHONPATH"] = "/root/project/src"
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    cmd = [
        sys.executable,
        "scripts/run_benchmark.py",
        "--dataset",
        dataset,
        "--max-samples",
        str(max_samples),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--lr",
        "5e-4",
        "--hidden-dim",
        "256",
        "--num-layers",
        "6",
        "--output-dir",
        out_dir,
        "--only-mode",
        mode,
        "--train-only",
    ]
    subprocess.run(cmd, env=env, check=True)
    volume.commit()
    return mode


@app.function(image=image, gpu="A10G", timeout=3600, volumes={"/artifacts": volume})
def evaluate_v10_and_topology_audit(
    dataset: str,
    max_samples: int,
    epochs: int,
    batch_size: int,
    out_dir: str,
) -> dict[str, object]:
    import json
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    import numpy as np
    import torch
    from shapely.geometry import Polygon

    volume.reload()
    os.chdir("/root/project")
    env = os.environ.copy()
    env["PYTHONPATH"] = "/root/project/src"
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    sys.path.insert(0, "/root/project/src")

    # 1. Run full 12-method benchmark evaluation
    subprocess.run(
        [
            sys.executable,
            "scripts/run_benchmark.py",
            "--dataset",
            dataset,
            "--max-samples",
            str(max_samples),
            "--epochs",
            str(epochs),
            "--batch-size",
            str(batch_size),
            "--hidden-dim",
            "256",
            "--num-layers",
            "6",
            "--output-dir",
            out_dir,
            "--eval-only",
        ],
        env=env,
        check=True,
    )
    volume.commit()

    out_path = Path(out_dir)
    results = json.loads((out_path / "benchmark_results.json").read_text(encoding="utf-8"))

    # 2. Discrete 2-Cell BIM/IDF Chain-Complex Homology Audit on all N=400 held-out complexes
    from physarch.config import ExperimentConfig
    from physarch.data.floorplan_dataset import (
        collate_floorplan_batch,
        load_msd_hf,
        load_resplan_hf,
    )
    from physarch.models.flow_transformer import CrossScaleFlowTransformer
    from physarch.physics.energyplus_bridge import export_complex_to_idf
    from physarch.topology.cell_complex import extract_discrete_cell_complex
    from physarch.training.ddpm_baseline import sample_ddpm_guided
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
    n_total = len(full_ds)
    n_val = max(16, int(0.15 * n_total))
    n_train = n_total - n_val
    val_ds = [full_ds[i] for i in range(n_train, min(n_total, n_train + 400))]
    val_batch = collate_floorplan_batch(val_ds)
    val_urban = build_urban_boundary_field(
        val_batch["horizon_angles"].to(device),
        cfg.urban,
        val_batch["wind_dir"].to(device),
        val_batch["uhi_delta"].to(device),
    )

    audit_specs = [
        ("Vanilla-FM", "ckpt_unconstrained.pt", "flow", {"apply_projection": False}),
        ("GSDiff-Guided", "ckpt_gsdiff.pt", "ddpm", {"guidance_lr": 0.08}),
        ("Vanilla-FM+Proj", "ckpt_unconstrained.pt", "flow", {"apply_projection": True}),
        ("Weighted-PBFM", "ckpt_weighted.pt", "flow", {"apply_projection": True}),
        ("Std-ConFIG-PBFM", "ckpt_std_config.pt", "flow", {"apply_projection": True}),
        ("PhysArch-Flow (Ours)", "ckpt_physarch_config.pt", "flow", {"apply_projection": True}),
    ]

    audit_report: list[dict[str, float | int | str]] = []
    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_dir = Path(tmp_d)
        for label, ckpt_name, kind, kw in audit_specs:
            model = CrossScaleFlowTransformer(cfg.model).to(device)
            model.load_state_dict(
                torch.load(out_path / ckpt_name, map_location=device, weights_only=True)
            )
            if kind == "ddpm":
                gen = sample_ddpm_guided(
                    model,
                    val_batch["room_types"],
                    val_batch["room_mask"],
                    val_urban,
                    cfg,
                    seed=cfg.seed + 100,
                    target_areas=val_batch["target_areas"],
                    envelope_extents=val_batch["envelope_extents"],
                    **kw,
                )
            else:
                gen = sample_floorplans(
                    model,
                    val_batch["room_types"],
                    val_batch["room_mask"],
                    val_urban,
                    cfg,
                    seed=cfg.seed + 100,
                    target_areas=val_batch["target_areas"],
                    envelope_extents=val_batch["envelope_extents"],
                    **kw,
                )

            verts_np = gen.detach().cpu().numpy()
            mask_np = val_batch["room_mask"].cpu().numpy()
            rtypes_np = val_batch["room_types"].cpu().numpy()
            h_np = val_batch["horizon_angles"].cpu().numpy()

            n_complexes = verts_np.shape[0]
            homology_pass = 0
            idf_pass = 0
            simple_poly_rooms = 0
            total_rooms = 0
            shared_edge_counts: list[int] = []
            ext_edge_counts: list[int] = []
            vert_counts: list[int] = []

            for b in range(n_complexes):
                k_act = int(mask_np[b].sum())
                polys = []
                types = []
                for k in range(k_act):
                    total_rooms += 1
                    raw = verts_np[b, k]
                    sp = Polygon(raw)
                    if sp.is_valid and not sp.is_empty and sp.area > 0.5:
                        simple_poly_rooms += 1
                    sp_clean = sp.buffer(0)
                    if sp_clean.is_empty or sp_clean.area < 0.5:
                        continue
                    if sp_clean.geom_type == "MultiPolygon":
                        sp_clean = max(sp_clean.geoms, key=lambda g: g.area)
                    coords = np.asarray(sp_clean.exterior.coords, dtype=np.float64)[:-1]
                    if len(coords) >= 3:
                        polys.append(coords)
                        types.append(int(rtypes_np[b, k]))

                if len(polys) >= 1:
                    try:
                        cc = extract_discrete_cell_complex(polys, snap_tol_m=0.15)
                        if cc.b1.shape[1] == cc.b2.shape[0] and np.all(cc.b1 @ cc.b2 == 0):
                            homology_pass += 1
                            shared_edge_counts.append(int((~cc.is_exterior_edge).sum()))
                            ext_edge_counts.append(int(cc.is_exterior_edge.sum()))
                            vert_counts.append(int(cc.vertices.shape[0]))
                    except (AssertionError, ValueError, RuntimeError) as err:
                        print(f"[Audit] Homology skip ({label}, sample={b}): {err}")

                    try:
                        idf_file = export_complex_to_idf(
                            polys, types, h_np[b], tmp_dir / f"{b}.idf",
                            phys_cfg=cfg.physics, urban_cfg=cfg.urban,
                        )
                        if idf_file.exists() and idf_file.stat().st_size > 500:
                            idf_pass += 1
                    except (OSError, ValueError, RuntimeError) as err:
                        print(f"[Audit] IDF skip ({label}, sample={b}): {err}")

            audit_report.append({
                "method": label,
                "n_complexes": n_complexes,
                "valid_raw_polygons_pct": round(100.0 * simple_poly_rooms / max(total_rooms, 1), 2),
                "chain_complex_b1b2_zero_pct": round(100.0 * homology_pass / max(n_complexes, 1), 2),
                "idf_export_success_pct": round(100.0 * idf_pass / max(n_complexes, 1), 2),
                "mean_snapped_vertices": round(float(np.mean(vert_counts)) if vert_counts else 0.0, 1),
                "mean_shared_interior_1cells": round(float(np.mean(shared_edge_counts)) if shared_edge_counts else 0.0, 2),
                "mean_exterior_facade_1cells": round(float(np.mean(ext_edge_counts)) if ext_edge_counts else 0.0, 2),
            })

    return {
        "dataset": dataset,
        "results": results,
        "topology_audit": audit_report,
        "floorplan_png": (out_path / "floorplan_comparison.png").read_bytes(),
        "pareto_png": (out_path / "pareto_comparison.png").read_bytes(),
        "idf_text": (out_path / "physarch_sample_0.idf").read_text(encoding="utf-8"),
    }


@app.local_entrypoint()
def main() -> None:
    import json
    from pathlib import Path

    configs = [
        ("msd", 3500, "/artifacts/msd_e80_n3500_v9", "/artifacts/msd_e80_n3500_v10", "outputs/modal_msd_v10"),
        ("resplan", 5000, "/artifacts/resplan_e80_n5000_v9", "/artifacts/resplan_e80_n5000_v10", "outputs/modal_resplan_v10"),
    ]

    for ds, max_s, src_v9, dst_v10, _ in configs:
        copied = seed_v10_from_v9.remote(src_v9, dst_v10)
        print(f"[{ds}] Seeded v10 from v9: {copied}")

    # Train all 3 new SOTA baselines on both corpora concurrently (6 A10G GPUs)
    new_modes = ["gsdiff", "pcgrad", "std_config"]
    handles = []
    for ds, max_s, _, dst_v10, _ in configs:
        for m in new_modes:
            handles.append((ds, m, train_new_mode.spawn(m, ds, max_s, 80, 64, dst_v10)))

    for ds, m, h in handles:
        done = h.get()
        print(f"[{ds}] Completed training: {done}")

    # Evaluate all 12 methods + 400-complex discrete topology audit concurrently
    eval_handles = [
        (ds, local_out, evaluate_v10_and_topology_audit.spawn(ds, max_s, 80, 64, dst_v10))
        for ds, max_s, _, dst_v10, local_out in configs
    ]

    for ds, local_out, h in eval_handles:
        payload = h.get()
        dest = Path(local_out)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "benchmark_results.json").write_text(
            json.dumps(payload["results"], indent=2), encoding="utf-8"
        )
        (dest / "topology_audit.json").write_text(
            json.dumps(payload["topology_audit"], indent=2), encoding="utf-8"
        )
        (dest / "floorplan_comparison.png").write_bytes(payload["floorplan_png"])
        (dest / "pareto_comparison.png").write_bytes(payload["pareto_png"])
        (dest / "physarch_sample_0.idf").write_text(payload["idf_text"], encoding="utf-8")
        print(f"[{ds}] Saved v10 benchmark & topology audit to {dest.resolve()}")
        print(json.dumps(payload["topology_audit"], indent=2))
