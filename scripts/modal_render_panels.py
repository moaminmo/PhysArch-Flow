"""Render publication 2x4 qualitative floorplan comparison panels from saved v10 checkpoints."""

from __future__ import annotations

from pathlib import Path

import modal

app = modal.App("physarch-render-panels-v10")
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


@app.function(image=image, gpu="A10G", timeout=600, volumes={"/artifacts": volume})
def render_panel(dataset: str, max_samples: int, artifact_dir: str) -> bytes:
    import json
    import os
    import sys

    import torch

    volume.reload()
    os.environ["PYTHONPATH"] = "/root/project/src"
    sys.path.insert(0, "/root/project/src")

    from physarch.config import ExperimentConfig
    from physarch.data.floorplan_dataset import (
        collate_floorplan_batch,
        load_msd_hf,
        load_resplan_hf,
    )
    from physarch.eval.plotting import plot_floorplan_panel
    from physarch.models.flow_transformer import CrossScaleFlowTransformer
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
    sample_batch = collate_floorplan_batch([full_ds[n_train]])
    sample_urban = build_urban_boundary_field(
        sample_batch["horizon_angles"].to(device),
        cfg.urban,
        sample_batch["wind_dir"].to(device),
        sample_batch["uhi_delta"].to(device),
    )

    rep_list = json.loads((out_path / "benchmark_results.json").read_text(encoding="utf-8"))
    by_method = {r["method"]: r for r in rep_list}

    specs = [
        ("DDPM-Guided", "ckpt_ddpm.pt", "ddpm", {"guidance_lr": 0.08}),
        ("GSDiff-Guided", "ckpt_gsdiff.pt", "ddpm", {"guidance_lr": 0.08}),
        ("Vanilla-FM", "ckpt_unconstrained.pt", "flow", {"apply_projection": False}),
        ("Vanilla-FM+Proj", "ckpt_unconstrained.pt", "flow", {"apply_projection": True}),
        ("Weighted-PBFM", "ckpt_weighted.pt", "flow", {"apply_projection": True}),
        ("Std-ConFIG-PBFM", "ckpt_std_config.pt", "flow", {"apply_projection": True}),
        ("No-Urban-Ablation", "ckpt_no_urban.pt", "flow", {"use_urban_conditioning": False, "apply_projection": True}),
        ("PhysArch-Flow (Ours)", "ckpt_physarch_config.pt", "flow", {"apply_projection": True}),
    ]

    verts_list, types_list, masks_list, titles = [], [], [], []
    for label, ckpt_name, kind, kw in specs:
        model = CrossScaleFlowTransformer(cfg.model).to(device)
        model.load_state_dict(torch.load(out_path / ckpt_name, map_location=device, weights_only=True))
        if kind == "ddpm":
            gen = sample_ddpm_guided(
                model,
                sample_batch["room_types"],
                sample_batch["room_mask"],
                sample_urban,
                cfg,
                seed=cfg.seed + 100,
                target_areas=sample_batch["target_areas"],
                envelope_extents=sample_batch["envelope_extents"],
                **kw,
            )
        else:
            gen = sample_floorplans(
                model,
                sample_batch["room_types"],
                sample_batch["room_mask"],
                sample_urban,
                cfg,
                seed=cfg.seed + 100,
                target_areas=sample_batch["target_areas"],
                envelope_extents=sample_batch["envelope_extents"],
                **kw,
            )
        r = by_method[label]
        verts_list.append(gen[0].detach().cpu().numpy())
        types_list.append(sample_batch["room_types"][0].cpu().numpy())
        masks_list.append(sample_batch["room_mask"][0].cpu().numpy())
        titles.append(f"{label}\nEUI={float(r['eui_mean']):.2f} | CVR={float(r['cvr_pct']):.1f}%")

    png_path = out_path / "floorplan_comparison_2x4.png"
    plot_floorplan_panel(
        verts_list, types_list, masks_list, titles, png_path, site_half_extent_m=cfg.code.site_half_extent_m
    )
    volume.commit()
    return png_path.read_bytes()


@app.local_entrypoint()
def main() -> None:
    jobs = [
        ("msd", 3500, "/artifacts/msd_e80_n3500_v10", "outputs/modal_msd_v10/floorplan_comparison.png"),
        ("resplan", 5000, "/artifacts/resplan_e80_n5000_v10", "outputs/modal_resplan_v10/floorplan_comparison.png"),
    ]
    handles = [(out, render_panel.spawn(ds, n, adir)) for ds, n, adir, out in jobs]
    for out, h in handles:
        data = h.get()
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        print(f"Saved crisp 2x4 panel to {p.resolve()}")
