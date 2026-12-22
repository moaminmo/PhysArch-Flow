"""Mathematical invariant, gradient-flow, and physics tests for PhysArch."""

from __future__ import annotations

import numpy as np
import torch

from physarch.config import ExperimentConfig
from physarch.constraints.code_compliance import evaluate_code_compliance
from physarch.data.floorplan_dataset import FloorplanUrbanDataset, collate_floorplan_batch
from physarch.models.config_optimizer import compute_config_direction
from physarch.models.flow_transformer import CrossScaleFlowTransformer
from physarch.physics.energyplus_bridge import export_complex_to_idf
from physarch.physics.thermal_rc import evaluate_thermal_daylight_physics
from physarch.topology.cell_complex import (
    compute_polygon_geometry,
    compute_wall_incidence,
    extract_discrete_cell_complex,
    resample_polygon_uniform,
)
from physarch.training.flow_trainer import FlowTrainer, sample_floorplans
from physarch.urban.microclimate import build_urban_boundary_field


def test_discrete_chain_complex_identity() -> None:
    """B1 @ B2 == 0 must hold identically on touching 2-cell room complexes with T-junctions."""
    poly_a = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]])
    poly_b = np.array([[4.0, 0.0], [8.0, 0.0], [8.0, 3.0], [4.0, 3.0]])
    poly_c = np.array([[0.0, 3.0], [8.0, 3.0], [8.0, 6.0], [0.0, 6.0]])

    cc = extract_discrete_cell_complex([poly_a, poly_b, poly_c])
    assert cc.b1.shape[1] == cc.b2.shape[0]
    assert np.all(cc.b1 @ cc.b2 == 0)
    # After T-junction splitting at (4,3): 7 exterior perimeter 1-cells and 3 interior shared 1-cells
    assert cc.is_exterior_edge.sum() == 7
    assert (~cc.is_exterior_edge).sum() == 3


def test_differentiable_wall_incidence_conservation() -> None:
    """Two touching rectangles should detect their exact shared partition length."""
    poly_a = resample_polygon_uniform(np.array([[-4.0, 0.0], [0.0, 0.0], [0.0, 4.0], [-4.0, 4.0]]), 8)
    poly_b = resample_polygon_uniform(np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]), 8)
    verts = torch.tensor(np.stack([poly_a, poly_b], axis=0), dtype=torch.float32).unsqueeze(0)
    mask = torch.ones((1, 2), dtype=torch.bool)

    geom = compute_polygon_geometry(verts, room_mask=mask)
    inc = compute_wall_incidence(verts, geom, room_mask=mask)

    shared = float(inc.shared_lengths[0, 0, 1].item())
    assert 3.7 <= shared <= 4.1, f"Expected ~4.0m shared wall, got {shared}"
    assert torch.allclose(geom.areas[0], torch.tensor([16.0, 16.0]), atol=0.05)


def test_spectral_egress_and_physics_gradients() -> None:
    """Disconnected rooms must fail spectral egress while touching rooms pass with finite grads."""
    cfg = ExperimentConfig()
    ds = FloorplanUrbanDataset.from_parametric(
        num_samples=2,
        max_rooms=cfg.model.max_rooms,
        vertices_per_room=cfg.model.vertices_per_room,
        urban_cfg=cfg.urban,
        seed=7,
    )
    batch = collate_floorplan_batch([ds[0], ds[1]])
    verts = batch["vertices"].clone().requires_grad_(True)
    rtypes = batch["room_types"]
    rmask = batch["room_mask"]

    urban = build_urban_boundary_field(
        batch["horizon_angles"], cfg.urban, batch["wind_dir"], batch["uhi_delta"]
    )
    geom = compute_polygon_geometry(verts, room_mask=rmask)
    inc = compute_wall_incidence(verts, geom, room_mask=rmask)
    phys = evaluate_thermal_daylight_physics(geom, inc, urban, rtypes, rmask, cfg.physics)
    code = evaluate_code_compliance(verts, geom, inc, rtypes, rmask, cfg.code)

    assert torch.all(code.fiedler_values > 0.05)
    assert torch.all(torch.isfinite(phys.total_eui_kwh_m2))

    total = (phys.physics_loss + code.total_code_loss).sum()
    total.backward()
    assert verts.grad is not None and torch.all(torch.isfinite(verts.grad))
    assert float(verts.grad.abs().sum().item()) > 0.0

    # Disconnect room 0 by shifting it far away -> Fiedler lambda_2 drops near 0
    verts_disc = batch["vertices"].clone()
    verts_disc[0, 0] += torch.tensor([15.0, 0.0])
    geom_d = compute_polygon_geometry(verts_disc, room_mask=rmask)
    inc_d = compute_wall_incidence(verts_disc, geom_d, room_mask=rmask)
    code_d = evaluate_code_compliance(verts_disc, geom_d, inc_d, rtypes, rmask, cfg.code)
    assert float(code_d.fiedler_values[0].item()) < 0.02


def test_config_conflict_resolution() -> None:
    """PCGrad, Std-ConFIG, and Tangent-ConFIG must resolve opposing gradient components."""
    g1 = torch.tensor([1.0, 0.2, 0.0, 0.0])
    g2 = torch.tensor([-0.6, 0.9, 0.1, 0.0])  # Conflicting x-component (<g1, g2> < 0)
    g3 = torch.tensor([0.1, -0.3, 1.0, 0.2])

    for method in ("tangent_config", "std_config", "pcgrad"):
        d, stats = compute_config_direction([g1, g2, g3], weights=[1.0, 1.0, 1.0], merge_method=method)
        assert stats.had_conflict
        assert float(torch.dot(d, g1).item()) >= -1e-5
        assert float(torch.dot(d, g2).item()) >= -1e-5
        assert float(torch.dot(d, g3).item()) >= -1e-5


def test_end_to_end_training_and_idf_export(tmp_path) -> None:
    """Verify full train_step -> Heun sampling -> EnergyPlus IDF export."""
    cfg = ExperimentConfig()
    cfg.model.hidden_dim = 64
    cfg.model.num_layers = 2
    cfg.model.num_heads = 4
    cfg.model.ode_steps_train_unroll = 2
    cfg.model.ode_steps_inference = 6
    cfg.model.projection_steps_inference = 2

    ds = FloorplanUrbanDataset.from_parametric(
        num_samples=4,
        max_rooms=cfg.model.max_rooms,
        vertices_per_room=cfg.model.vertices_per_room,
        urban_cfg=cfg.urban,
        seed=11,
    )
    batch = collate_floorplan_batch([ds[i] for i in range(4)])

    model = CrossScaleFlowTransformer(cfg.model)
    trainer = FlowTrainer(model, cfg, device=torch.device("cpu"), mode="physarch_config")
    metrics = trainer.train_step(batch)
    assert np.isfinite(metrics.loss_fm)
    assert np.isfinite(metrics.loss_phys)
    assert np.isfinite(metrics.loss_code)

    urban = build_urban_boundary_field(
        batch["horizon_angles"], cfg.urban, batch["wind_dir"], batch["uhi_delta"]
    )
    gen_verts = sample_floorplans(model, batch["room_types"], batch["room_mask"], urban, cfg, seed=123)
    assert gen_verts.shape == batch["vertices"].shape

    # Export first parametric apartment to EnergyPlus IDF and inspect key objects
    n_act = int(batch["room_mask"][0].sum().item())
    polys = [batch["vertices"][0, k].numpy() for k in range(n_act)]
    rtypes = [int(batch["room_types"][0, k].item()) for k in range(n_act)]
    idf_path = export_complex_to_idf(
        polys, rtypes, batch["horizon_angles"][0].numpy(), tmp_path / "test_model.idf"
    )
    idf_text = idf_path.read_text(encoding="utf-8")
    assert "BuildingSurface:Detailed" in idf_text
    assert "FenestrationSurface:Detailed" in idf_text
    assert "Shading:Site:Detailed" in idf_text
