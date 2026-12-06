"""Generate all publication-grade figures for the PhysArch-Flow research artifacts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches

from physarch.eval.plotting import plot_method_comparison


def make_architecture_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.5, 4.2), dpi=300)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center", fontsize=7.6, color="#1E293B", linespacing=1.35)

    def arrow(x0: float, y0: float, x1: float, y1: float, lbl: str = "") -> None:
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={"arrowstyle": "-|>,head_width=0.22,head_length=0.35", "lw": 1.3, "color": "#334155"},
        )
        if lbl:
            ax.text(
                (x0 + x1) / 2,
                (y0 + y1) / 2 + 0.14,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#0F172A",
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.85},
            )

    box(0.15, 2.35, 2.25, 1.5, "1. Urban Boundary Field", "Solar Horizon Occlusion\nSVF, UHI Offset, Wind Cp\nCircular Normal Kernel", "#EFF6FF", "#2563EB")
    box(0.15, 0.35, 2.25, 1.5, "2. Architectural Brief", "Target Room Areas A_k\nEnvelope Bounds (W, H)\nCCW Topological Prior X_0", "#F5F3FF", "#7C3AED")
    box(2.95, 1.25, 2.6, 1.7, "3. Cross-Scale Flow Net", "Cyclic Polygon Conv\nUrban Cross-Attention\nGlobal Spatial Self-Attn\nv_theta(X_t, t, r, U)", "#ECFDF5", "#059669")
    box(6.35, 2.35, 2.25, 1.5, "4. Physics RC Operator", "2-Cell Wall Incidence\nLaplacian L_th(X) = B G B^T\n24h Cholesky + BRE Daylight", "#FFF7ED", "#EA580C")
    box(6.35, 0.35, 2.25, 1.5, "5. Code & Egress Spec", "Inward-Probe Non-Overlap\nFiedler lambda_2(L_egress)\nArea & Habitable Ratio", "#FEF2F2", "#DC2626")
    box(9.25, 1.25, 2.1, 1.7, "6. Tangent-ConFIG", "3-Task Norm-Preserving\nOrthogonal Merge\nPhysics-Coupled Prox.\nEnergyPlus 24.1 IDF", "#F8FAFC", "#0F172A")

    arrow(2.48, 3.1, 2.88, 2.35)
    arrow(2.48, 1.1, 2.88, 1.85)
    arrow(5.63, 2.35, 6.27, 3.05, r"$\hat{X}_1$")
    arrow(5.63, 1.85, 6.27, 1.1, r"$\hat{X}_1$")
    arrow(8.68, 3.05, 9.18, 2.35, r"$g_{\mathrm{phys}}$")
    arrow(8.68, 1.1, 9.18, 1.85, r"$g_{\mathrm{code}}$")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_energyplus_figure(msd_tampa: Path, res_tampa: Path, out_path: Path) -> None:
    msd = json.loads(msd_tampa.read_text(encoding="utf-8"))
    res = json.loads(res_tampa.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.1), dpi=300)
    panels = [
        (axes[0], msd, "MSD — Tampa Cooling Climate (27.2°C)", "#1D4ED8", "#059669"),
        (axes[1], res, "ResPlan — Tampa Cooling Climate (27.2°C)", "#1D4ED8", "#059669"),
    ]

    for ax, data, title, c_van, c_phy in panels:
        van_rc = np.array(data["raw"]["Vanilla-FM"]["rc_eui"])
        van_ep = np.array(data["raw"]["Vanilla-FM"]["ep_eui"])
        phy_rc = np.array(data["raw"]["PhysArch-Flow"]["rc_eui"])
        phy_ep = np.array(data["raw"]["PhysArch-Flow"]["ep_eui"])

        ax.scatter(van_rc, van_ep, s=42, alpha=0.80, color=c_van, edgecolors="#0F172A", linewidths=0.5, label="Vanilla-FM")
        ax.scatter(phy_rc, phy_ep, s=46, alpha=0.85, color=c_phy, marker="^", edgecolors="#064E3B", linewidths=0.5, label="PhysArch-Flow (Ours)")

        all_x = np.concatenate([van_rc, phy_rc])
        all_y = np.concatenate([van_ep, phy_ep])
        m, b = np.polyfit(all_x, all_y, 1)
        xs = np.linspace(all_x.min(), all_x.max(), 100)
        ax.plot(
            xs,
            m * xs + b,
            linestyle="--",
            color="#DC2626",
            linewidth=1.4,
            label=f"Linear Fit ($r={data['pearson_r_rc_vs_eplus']:.3f}, R^2={data['r2_rc_vs_eplus']:.3f}$)",
        )

        ax.set_title(title, fontsize=9.8, pad=7)
        ax.set_xlabel(r"Differentiable RC-Network EUI [kWh/(m$^2\cdot$day)]", fontsize=8.8)
        ax.set_ylabel(r"EnergyPlus 24.1.0 EUI [kWh/(m$^2\cdot$day)]", fontsize=8.8)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(fontsize=7.6, loc="upper left", frameon=True)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_sensitivity_figure(msd_sens: Path, res_sens: Path, out_path: Path) -> None:
    msd = json.loads(msd_sens.read_text(encoding="utf-8"))
    res = json.loads(res_sens.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), dpi=300)

    # Panel (a): ODE steps vs CVR & Latency
    ode_steps = [4, 8, 16, 32, 64]
    msd_cvr = [r["cvr_pct"] for r in msd["ode_steps_sweep"]]
    res_cvr = [r["cvr_pct"] for r in res["ode_steps_sweep"]]
    msd_ms = [r["latency_ms"] for r in msd["ode_steps_sweep"]]
    axes[0].plot(ode_steps, msd_cvr, "-o", color="#1D4ED8", label="MSD CVR (%)")
    axes[0].plot(ode_steps, res_cvr, "-s", color="#059669", label="ResPlan CVR (%)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(ode_steps)
    axes[0].set_xticklabels([str(s) for s in ode_steps])
    axes[0].set_xlabel("Heun ODE Steps ($N_{\\mathrm{ODE}}$)", fontsize=8.8)
    axes[0].set_ylabel("Constraint Violation Rate (%)", fontsize=8.8)
    axes[0].set_title("(a) ODE Step Convergence", fontsize=9.8)
    axes[0].grid(True, linestyle=":", alpha=0.45)
    ax0_t = axes[0].twinx()
    ax0_t.plot(ode_steps, msd_ms, "--^", color="#DC2626", alpha=0.8, label="Latency (ms)")
    ax0_t.set_ylabel("Latency [ms/plan]", fontsize=8.5, color="#DC2626")
    axes[0].legend(fontsize=7.5, loc="upper left")

    # Panel (b): Projection steps sweep (RawODE=0 vs Projected)
    p_steps = [0, 5, 15, 25]
    axes[1].plot(p_steps, [r["cvr_pct"] for r in msd["projection_steps_sweep"]], "-o", color="#1D4ED8", label="MSD CVR (%)")
    axes[1].plot(p_steps, [r["cvr_pct"] for r in res["projection_steps_sweep"]], "-s", color="#059669", label="ResPlan CVR (%)")
    axes[1].plot(p_steps, [r["egress_connected_pct"] for r in msd["projection_steps_sweep"]], "--^", color="#7C3AED", label="MSD Egress (%)")
    axes[1].set_xticks(p_steps)
    axes[1].set_xlabel("Proximal Projection Steps ($S_{\\mathrm{proj}}$)", fontsize=8.8)
    axes[1].set_ylabel("Rate (%)", fontsize=8.8)
    axes[1].set_title("(b) Raw ODE vs. Manifold Projection", fontsize=9.8)
    axes[1].grid(True, linestyle=":", alpha=0.45)
    axes[1].legend(fontsize=7.5, loc="center right")

    # Panel (c): Controlled Urban Canyon H/W sweep
    hws = [0.2, 0.8, 1.5, 2.5]
    axes[2].plot(hws, [r["eui_mean"] for r in msd["canyon_hw_sweep"]], "-o", color="#1D4ED8", label="MSD EUI")
    axes[2].plot(hws, [r["eui_mean"] for r in res["canyon_hw_sweep"]], "-s", color="#059669", label="ResPlan EUI")
    axes[2].set_xlabel("Urban Canyon Aspect Ratio ($H/W$)", fontsize=8.8)
    axes[2].set_ylabel(r"Daily Thermal EUI [kWh/(m$^2\cdot$day)]", fontsize=8.8)
    axes[2].set_title("(c) Urban Density Response", fontsize=9.8)
    axes[2].grid(True, linestyle=":", alpha=0.45)
    axes[2].legend(fontsize=7.8, loc="upper right")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig_dir = Path("paper/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    make_architecture_diagram(fig_dir / "fig1_architecture.png")
    shutil.copy2("outputs/modal_resplan_v9/floorplan_comparison.png", fig_dir / "fig2_resplan_layouts.png")
    shutil.copy2("outputs/modal_msd_v9/floorplan_comparison.png", fig_dir / "fig3_msd_layouts.png")
    msd_rep = json.loads(Path("outputs/modal_msd_v9/benchmark_results.json").read_text(encoding="utf-8"))
    plot_method_comparison(msd_rep, fig_dir / "fig4_msd_pareto.png")
    make_energyplus_figure(
        Path("outputs/energyplus_msd_tampa_v9.json"),
        Path("outputs/energyplus_resplan_tampa_v9.json"),
        fig_dir / "fig5_energyplus_validation.png",
    )
    make_sensitivity_figure(
        Path("outputs/ablations_v9/sensitivity_msd.json"),
        Path("outputs/ablations_v9/sensitivity_resplan.json"),
        fig_dir / "fig6_sensitivity_sweeps.png",
    )
    print(f"Generated all manuscript figures in {fig_dir.resolve()}")


if __name__ == "__main__":
    main()
