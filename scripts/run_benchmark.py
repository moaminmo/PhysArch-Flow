"""
End-to-end training, baseline comparison, ablation study, and figure generation CLI.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from physarch.config import ExperimentConfig
from physarch.data.floorplan_dataset import (
    FloorplanUrbanDataset,
    collate_floorplan_batch,
    load_msd_hf,
    load_resplan_hf,
)
from physarch.eval.metrics import evaluate_generated_batch
from physarch.eval.plotting import plot_floorplan_panel, plot_method_comparison
from physarch.models.flow_transformer import CrossScaleFlowTransformer
from physarch.physics.energyplus_bridge import export_complex_to_idf
from physarch.training.ddpm_baseline import DDPMBaselineTrainer, sample_ddpm_guided
from physarch.training.flow_trainer import FlowTrainer, TrainMode, sample_floorplans
from physarch.urban.microclimate import build_urban_boundary_field


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_datasets(args: argparse.Namespace, cfg: ExperimentConfig) -> tuple[FloorplanUrbanDataset, FloorplanUrbanDataset]:
    if args.dataset == "resplan":
        full_ds = load_resplan_hf(
            split="train",
            max_samples=args.max_samples,
            max_rooms=cfg.model.max_rooms,
            vertices_per_room=cfg.model.vertices_per_room,
            urban_cfg=cfg.urban,
            seed=cfg.seed,
        )
    elif args.dataset == "msd":
        full_ds = load_msd_hf(
            split="train",
            max_samples=args.max_samples,
            max_rooms=cfg.model.max_rooms,
            vertices_per_room=cfg.model.vertices_per_room,
            urban_cfg=cfg.urban,
            seed=cfg.seed,
        )
    else:
        full_ds = FloorplanUrbanDataset.from_parametric(
            num_samples=args.max_samples or 640,
            max_rooms=cfg.model.max_rooms,
            vertices_per_room=cfg.model.vertices_per_room,
            urban_cfg=cfg.urban,
            seed=cfg.seed,
        )

    n_total = len(full_ds)
    n_val = max(16, int(0.15 * n_total))
    n_train = n_total - n_val
    train_ds = Subset(full_ds, list(range(n_train)))
    val_ds = Subset(full_ds, list(range(n_train, n_total)))
    return train_ds, val_ds  # type: ignore[return-value]


def run_benchmark(args: argparse.Namespace) -> None:
    cfg = ExperimentConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        learning_rate=args.lr,
    )
    cfg.model.hidden_dim = args.hidden_dim
    cfg.model.num_layers = args.num_layers
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds = build_datasets(args, cfg)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_floorplan_batch,
    )
    val_batch = collate_floorplan_batch([val_ds[i] for i in range(min(len(val_ds), 400))])
    val_urban = build_urban_boundary_field(
        val_batch["horizon_angles"].to(device),
        cfg.urban,
        val_batch["wind_dir"].to(device),
        val_batch["uhi_delta"].to(device),
    )

    # Fair evaluation suite: compare DDPM-Guided, Unconstrained FM, Post-hoc FM,
    # Naive Weighted PBFM, No-Urban Ablation, Raw ConFIG ODE, and Full PhysArch-Flow
    experiments: list[tuple[str, str, dict[str, object]]] = [
        (
            "DDPM-Guided",
            "ddpm",
            {"guidance_lr": 0.08},
        ),
        (
            "GSDiff-Guided",
            "gsdiff",
            {"guidance_lr": 0.08},
        ),
        (
            "Vanilla-FM",
            "unconstrained",
            {"posthoc_guidance_lr": 0.0, "use_urban_conditioning": True, "apply_projection": False},
        ),
        (
            "Vanilla-FM+Proj",
            "unconstrained",
            {"posthoc_guidance_lr": 0.0, "use_urban_conditioning": True, "apply_projection": True},
        ),
        (
            "PostHoc-Guided",
            "unconstrained",
            {"posthoc_guidance_lr": 0.12, "use_urban_conditioning": True, "apply_projection": False},
        ),
        (
            "Weighted-RawODE",
            "weighted",
            {"posthoc_guidance_lr": 0.0, "use_urban_conditioning": True, "apply_projection": False},
        ),
        (
            "Weighted-PBFM",
            "weighted",
            {"posthoc_guidance_lr": 0.0, "use_urban_conditioning": True, "apply_projection": True},
        ),
        (
            "PCGrad-PBFM",
            "pcgrad",
            {"posthoc_guidance_lr": 0.0, "use_urban_conditioning": True, "apply_projection": True},
        ),
        (
            "Std-ConFIG-PBFM",
            "std_config",
            {"posthoc_guidance_lr": 0.0, "use_urban_conditioning": True, "apply_projection": True},
        ),
        (
            "No-Urban-Ablation",
            "no_urban",
            {"posthoc_guidance_lr": 0.0, "use_urban_conditioning": False, "apply_projection": True},
        ),
        (
            "PhysArch-RawODE",
            "physarch_config",
            {"posthoc_guidance_lr": 0.0, "use_urban_conditioning": True, "apply_projection": False},
        ),
        (
            "PhysArch-Flow (Ours)",
            "physarch_config",
            {"posthoc_guidance_lr": 0.0, "use_urban_conditioning": True, "apply_projection": True},
        ),
    ]

    if args.only_mode:
        experiments = [e for e in experiments if e[1] == args.only_mode]

    trained_models: dict[str, CrossScaleFlowTransformer] = {}
    all_reports: list[dict[str, float | str]] = []
    panel_verts = []
    panel_types = []
    panel_masks = []
    panel_titles = []

    for label, mode, sample_kw in experiments:
        ckpt_path = out_dir / f"ckpt_{mode}.pt"
        if mode not in trained_models:
            model = CrossScaleFlowTransformer(cfg.model)
            if args.eval_only:
                if not ckpt_path.exists():
                    continue
                model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
                model.to(device)
                print(f"\n[Load] Mode={mode} from {ckpt_path}")
            elif mode in ("ddpm", "gsdiff"):
                geo_w = 0.05 if mode == "gsdiff" else 0.0
                print(f"\n[Train] Mode={mode} | Device={device} | Epochs={cfg.max_epochs}")
                ddpm_trainer = DDPMBaselineTrainer(model, cfg, device=device, geo_aux_weight=geo_w)
                for epoch in range(1, cfg.max_epochs + 1):
                    ep_losses = [ddpm_trainer.train_step(b) for b in train_loader]
                    ddpm_trainer.scheduler.step()
                    if epoch == 1 or epoch % max(1, cfg.max_epochs // 5) == 0:
                        print(
                            f"  Epoch {epoch:03d}/{cfg.max_epochs:03d} | "
                            f"{mode.upper()}_Loss={sum(ep_losses)/len(ep_losses):.4f}"
                        )
                torch.save(model.state_dict(), ckpt_path)
            else:
                print(f"\n[Train] Mode={mode} | Device={device} | Epochs={cfg.max_epochs}")
                flow_mode: TrainMode = mode  # type: ignore[assignment]
                trainer = FlowTrainer(model, cfg, device=device, mode=flow_mode)
                for epoch in range(1, cfg.max_epochs + 1):
                    epoch_fm = []
                    epoch_eui = []
                    epoch_conf = []
                    epoch_align = []
                    progress = float(epoch) / float(cfg.max_epochs)
                    for batch in train_loader:
                        m = trainer.train_step(batch, progress=progress)
                        epoch_fm.append(m.loss_fm)
                        epoch_eui.append(m.eui_mean)
                        if m.config_stats is not None:
                            epoch_conf.append(1.0 if m.config_stats.had_conflict else 0.0)
                            epoch_align.append(1.0 if m.config_stats.all_aligned else 0.0)
                    trainer.scheduler.step()
                    if epoch == 1 or epoch % max(1, cfg.max_epochs // 5) == 0:
                        conf_str = (
                            f" | Conflict={100.0*sum(epoch_conf)/len(epoch_conf):.1f}%"
                            f" | Aligned={100.0*sum(epoch_align)/len(epoch_align):.1f}%"
                            if epoch_conf
                            else ""
                        )
                        print(
                            f"  Epoch {epoch:03d}/{cfg.max_epochs:03d} | "
                            f"FM={sum(epoch_fm)/len(epoch_fm):.4f} | "
                            f"EUI={sum(epoch_eui)/len(epoch_eui):.4f}{conf_str}"
                        )
                torch.save(model.state_dict(), ckpt_path)
            trained_models[mode] = model

        if args.train_only or mode not in trained_models:
            continue

        model = trained_models[mode]

        def _run_sample(
            draw_seed: int,
            _mode: str = mode,
            _model: CrossScaleFlowTransformer = model,
            _kw: dict[str, object] = sample_kw,
        ) -> torch.Tensor:
            if _mode in ("ddpm", "gsdiff"):
                return sample_ddpm_guided(
                    _model,
                    val_batch["room_types"],
                    val_batch["room_mask"],
                    val_urban,
                    cfg,
                    seed=draw_seed,
                    target_areas=val_batch.get("target_areas"),
                    envelope_extents=val_batch.get("envelope_extents"),
                    **_kw,  # type: ignore[arg-type]
                )
            return sample_floorplans(
                _model,
                val_batch["room_types"],
                val_batch["room_mask"],
                val_urban,
                cfg,
                seed=draw_seed,
                target_areas=val_batch.get("target_areas"),
                envelope_extents=val_batch.get("envelope_extents"),
                **_kw,  # type: ignore[arg-type]
            )

        t_start = time.perf_counter()
        gen = _run_sample(cfg.seed + 100)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0 / max(gen.shape[0], 1)

        # Measure multi-draw generative diversity across 2 additional random seeds on first 64 briefs
        gen_b = _run_sample(cfg.seed + 200)[:64]
        gen_a = gen[:64]
        m64 = val_batch["room_mask"][:64].to(device).unsqueeze(-1).unsqueeze(-1).to(gen.dtype)
        div_m = float(
            torch.sqrt(((gen_a - gen_b).square() * m64).sum() / (m64.sum() * gen.shape[2] + 1e-6)).item()
        )

        rep = evaluate_generated_batch(
            method_name=label,
            vertices=gen,
            room_types=val_batch["room_types"].to(device),
            room_mask=val_batch["room_mask"].to(device),
            horizon_angles=val_batch["horizon_angles"],
            wind_dirs=val_batch["wind_dir"],
            uhi_offsets=val_batch["uhi_delta"],
            cfg=cfg,
            envelope_extents=val_batch.get("envelope_extents"),
            target_areas=val_batch.get("target_areas"),
            latency_ms_per_plan=elapsed_ms,
            diversity_m=div_m,
        )
        rep_dict = rep.to_dict()
        all_reports.append(rep_dict)
        print(f"[Eval] {json.dumps(rep_dict)}")

        if not label.endswith("RawODE") and label not in ("PCGrad-PBFM", "PostHoc-Guided"):
            panel_verts.append(gen[0].detach().cpu().numpy())
            panel_types.append(val_batch["room_types"][0].cpu().numpy())
            panel_masks.append(val_batch["room_mask"][0].cpu().numpy())
            panel_titles.append(f"{label}\nEUI={rep.eui_mean:.2f} | CVR={rep.cvr_percent:.1f}%")

        if mode == "physarch_config":
            n_act = int(val_batch["room_mask"][0].sum().item())
            export_complex_to_idf(
                [gen[0, k].detach().cpu().numpy() for k in range(n_act)],
                [int(val_batch["room_types"][0, k].item()) for k in range(n_act)],
                val_batch["horizon_angles"][0].cpu().numpy(),
                out_dir / "physarch_sample_0.idf",
                phys_cfg=cfg.physics,
                urban_cfg=cfg.urban,
            )

    if not args.train_only:
        (out_dir / "benchmark_results.json").write_text(
            json.dumps(all_reports, indent=2), encoding="utf-8"
        )
        if panel_verts:
            plot_floorplan_panel(
                panel_verts,
                panel_types,
                panel_masks,
                panel_titles,
                out_dir / "floorplan_comparison.png",
                site_half_extent_m=cfg.code.site_half_extent_m,
            )
            plot_method_comparison(all_reports, out_dir / "pareto_comparison.png")
    print(f"\nSaved benchmark artifacts to: {out_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PhysArch-Flow Benchmark Runner")
    p.add_argument("--dataset", choices=["parametric", "resplan", "msd"], default="parametric")
    p.add_argument("--max-samples", type=int, default=512)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--hidden-dim", type=int, default=192)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default="outputs/benchmark")
    p.add_argument("--only-mode", type=str, default=None)
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
