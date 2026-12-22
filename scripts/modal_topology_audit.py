"""
Fast Modal Audit: Discrete 2-Cell BIM/IDF Chain-Complex Homology Verification (N = 400).
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("physarch-topology-audit-v10")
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
)


@app.function(image=image, gpu="A10G", timeout=1200, volumes={"/artifacts": volume})
def run_topology_audit(dataset: str, max_samples: int, artifact_dir: str) -> list[dict[str, float | int | str]]:
    import os
    import sys
    import tempfile

    import numpy as np
    import torch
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
    from physarch.topology.cell_complex import extract_discrete_cell_complex
    from physarch.training.ddpm_baseline import sample_ddpm_guided
    from physarch.training.flow_trainer import sample_floorplans
    from physarch.urban.microclimate import build_urban_boundary_field

    cfg = ExperimentConfig()
    cfg.model.hidden_dim = 256
    cfg.model.num_layers = 6
    device = torch.device("cuda")
    out_path = Path(artifact_dir)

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
        ("DDPM-Guided", "ckpt_ddpm.pt", "ddpm", {"guidance_lr": 0.08}),
        ("GSDiff-Guided", "ckpt_gsdiff.pt", "ddpm", {"guidance_lr": 0.08}),
        ("Vanilla-FM", "ckpt_unconstrained.pt", "flow", {"apply_projection": False}),
        ("Vanilla-FM+Proj", "ckpt_unconstrained.pt", "flow", {"apply_projection": True}),
        ("Weighted-PBFM", "ckpt_weighted.pt", "flow", {"apply_projection": True}),
        ("PCGrad-PBFM", "ckpt_pcgrad.pt", "flow", {"apply_projection": True}),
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
                            polys,
                            types,
                            h_np[b],
                            tmp_dir / f"{b}.idf",
                            phys_cfg=cfg.physics,
                            urban_cfg=cfg.urban,
                        )
                        if idf_file.exists() and idf_file.stat().st_size > 500:
                            idf_pass += 1
                    except (OSError, ValueError, RuntimeError) as err:
                        print(f"[Audit] IDF skip ({label}, sample={b}): {err}")

            audit_report.append(
                {
                    "method": label,
                    "n_complexes": n_complexes,
                    "valid_raw_polygons_pct": round(
                        100.0 * simple_poly_rooms / max(total_rooms, 1), 2
                    ),
                    "chain_complex_b1b2_zero_pct": round(
                        100.0 * homology_pass / max(n_complexes, 1), 2
                    ),
                    "idf_export_success_pct": round(100.0 * idf_pass / max(n_complexes, 1), 2),
                    "mean_snapped_vertices": round(
                        float(np.mean(vert_counts)) if vert_counts else 0.0, 1
                    ),
                    "mean_shared_interior_1cells": round(
                        float(np.mean(shared_edge_counts)) if shared_edge_counts else 0.0, 2
                    ),
                    "mean_exterior_facade_1cells": round(
                        float(np.mean(ext_edge_counts)) if ext_edge_counts else 0.0, 2
                    ),
                }
            )

    (out_path / "topology_audit.json").write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    volume.commit()
    return audit_report


@app.local_entrypoint()
def main() -> None:
    jobs = [
        ("msd", 3500, "/artifacts/msd_e80_n3500_v10", "outputs/modal_msd_v10/topology_audit.json"),
        (
            "resplan",
            5000,
            "/artifacts/resplan_e80_n5000_v10",
            "outputs/modal_resplan_v10/topology_audit.json",
        ),
    ]
    handles = [(ds, out, run_topology_audit.spawn(ds, n, adir)) for ds, n, adir, out in jobs]
    for ds, out, h in handles:
        rep = h.get()
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"[{ds}] Topology Audit:")
        print(json.dumps(rep, indent=2))
