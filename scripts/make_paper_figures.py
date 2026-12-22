"""Generate all publication-grade figures for the PhysArch-Flow Automation in Construction package."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches

from physarch.eval.plotting import plot_method_comparison


def _draw_rounded_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    fc: str,
    ec: str,
) -> None:
    rect = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.08,rounding_size=0.14",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
    )
    ax.add_patch(rect)
    ax.text(
        x + w / 2,
        y + h - 0.28,
        title,
        ha="center",
        va="top",
        fontsize=9.4,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        x + w / 2,
        y + h / 2 - 0.14,
        body,
        ha="center",
        va="center",
        fontsize=7.7,
        color="#1E293B",
        linespacing=1.42,
    )


def _draw_arrow(
    ax: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    lbl: str = "",
) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={"arrowstyle": "-|>,head_width=0.22,head_length=0.34", "lw": 1.4, "color": "#334155"},
    )
    if lbl:
        ax.text(
            (x0 + x1) / 2,
            (y0 + y1) / 2 + 0.14,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="#0F172A",
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.9},
        )


def make_architecture_diagram(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.6, 4.3), dpi=300)
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 4.3)
    ax.axis("off")

    _draw_rounded_box(
        ax,
        0.15,
        2.40,
        2.30,
        1.55,
        "1. Urban Boundary Field",
        "Horizon occlusion ($\\alpha_s$)\nSVF, UHI ($\\Delta T_{\\mathrm{UHI}}$), wind $C_p$\nvon Mises kernel ($\\kappa = 12$)",
        "#EFF6FF",
        "#0284C7",
    )
    _draw_rounded_box(
        ax,
        0.15,
        0.35,
        2.30,
        1.55,
        "2. Architectural Brief",
        "Target areas $A_k^{\\mathrm{target}}$, room types\nFootprint envelope $(b_x, b_y)$\nCCW 2-cell prior $\\mathbf{X}_0$",
        "#F5F3FF",
        "#7C3AED",
    )
    _draw_rounded_box(
        ax,
        3.00,
        1.30,
        2.65,
        1.75,
        "3. Cross-Scale Flow Net",
        "Cyclic 1D polygon conv\nUrban sector cross-attention\nGlobal spatial self-attention\nVelocity $\\mathbf{v}_\\theta(\\mathbf{X}_t, t, \\mathbf{r}, \\mathbf{U})$",
        "#ECFDF5",
        "#059669",
    )
    _draw_rounded_box(
        ax,
        6.40,
        2.40,
        2.35,
        1.55,
        "4. Thermal RC & Daylight",
        "2-cell wall incidence kernel\n$\\mathbf{L}_{\\mathrm{th}} = \\mathbf{B}_2^{\\top}\\mathbf{G}_{\\mathrm{int}}\\mathbf{B}_2 + \\mathbf{G}_{\\mathrm{ext}}$\n48 h Cholesky + BRE split-flux",
        "#FFF7ED",
        "#EA580C",
    )
    _draw_rounded_box(
        ax,
        6.40,
        0.35,
        2.35,
        1.55,
        "5. Code & Egress Spec",
        "Inward-probe non-overlap\nFiedler $\\lambda_2(\\mathbf{L}_{\\mathrm{egress}})$\nArea, clear width & daylight",
        "#FEF2F2",
        "#DC2626",
    )
    _draw_rounded_box(
        ax,
        9.35,
        1.30,
        2.10,
        1.75,
        "6. Tangent-ConFIG & BIM",
        "Norm-preserving merge\n25-step proximal projection\nT-junction $\\mathbf{B}_1\\mathbf{B}_2 = \\mathbf{0}$\nEnergyPlus 24.1 IDF",
        "#F8FAFC",
        "#0F172A",
    )

    _draw_arrow(ax, 2.53, 3.15, 2.93, 2.40, r"$\mathbf{U}$")
    _draw_arrow(ax, 2.53, 1.10, 2.93, 1.90, r"$\mathbf{r}, \mathbf{X}_0$")
    _draw_arrow(ax, 5.73, 2.40, 6.32, 3.12, r"$\hat{\mathbf{X}}_1$")
    _draw_arrow(ax, 5.73, 1.90, 6.32, 1.12, r"$\hat{\mathbf{X}}_1$")
    _draw_arrow(ax, 8.83, 3.12, 9.28, 2.40, r"$\mathbf{g}_{\mathrm{phys}}$")
    _draw_arrow(ax, 8.83, 1.12, 9.28, 1.90, r"$\mathbf{g}_{\mathrm{code}}$")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_graphical_abstract(out_png: Path, out_pdf: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    ax.text(
        5.25,
        3.95,
        "PhysArch-Flow: Climate- and Code-Constrained Vector Floorplan Synthesis",
        ha="center",
        va="top",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
    )

    _draw_rounded_box(
        ax,
        0.25,
        0.40,
        3.0,
        3.1,
        "1. Cross-Scale Inputs",
        "Urban Canyon Field (36 sectors)\n• Horizon occlusion (H/W, SVF)\n• Wind pressure $C_p(\\theta_s)$\n• UHI offset ($\\Delta T_{\\mathrm{UHI}}$)\n\nArchitectural Brief\n• Room types & target areas $A_k$\n• Non-overlapping CCW prior $\\mathbf{X}_0$",
        "#EFF6FF",
        "#0284C7",
    )
    _draw_rounded_box(
        ax,
        3.75,
        0.40,
        3.0,
        3.1,
        "2. Differentiable Physics Flow",
        "Cross-Scale Flow Transformer\n• 2-cell wall-incidence kernel\n• Thermal RC Laplacian $\\mathbf{L}_{\\mathrm{th}}(\\mathbf{X})$\n• BRE split-flux daylight (EN 17037)\n• Spectral Fiedler egress $\\lambda_2$\n\nHierarchical Tangent-ConFIG\n• Norm-preserving gradient merge\n• 25-step proximal projection",
        "#ECFDF5",
        "#059669",
    )
    _draw_rounded_box(
        ax,
        7.25,
        0.40,
        3.0,
        3.1,
        "3. Verified BIM & Energy Outcomes",
        "MSD & ResPlan (N = 400 each)\n• 0.00%–0.25% CVR (from 98%–99%)\n• 100.00% $\\mathbf{B}_1\\mathbf{B}_2=\\mathbf{0}$ & IDF export\n• 33.2%–35.9% RC EUI reduction\n• 6.6%–15.8% canyon adaptation\n\nEnergyPlus 24.1.0 (288 runs)\n• 13.0%–20.9% EUI reduction\n• Correlation $r = 0.789\\text{–}0.932$",
        "#FFF7ED",
        "#EA580C",
    )

    _draw_arrow(ax, 3.33, 1.95, 3.67, 1.95)
    _draw_arrow(ax, 6.83, 1.95, 7.17, 1.95)

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def make_energyplus_figure(msd_tampa: Path, res_tampa: Path, out_path: Path) -> None:
    msd = json.loads(msd_tampa.read_text(encoding="utf-8"))
    res = json.loads(res_tampa.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
    panels = [
        (axes[0], msd, "(a) MSD — Tampa Cooling Climate (27.2 °C)"),
        (axes[1], res, "(b) ResPlan — Tampa Cooling Climate (27.2 °C)"),
    ]

    for ax, data, title in panels:
        van_rc = np.array(data["raw"]["Vanilla-FM"]["rc_eui"])
        van_ep = np.array(data["raw"]["Vanilla-FM"]["ep_eui"])
        phy_rc = np.array(data["raw"]["PhysArch-Flow"]["rc_eui"])
        phy_ep = np.array(data["raw"]["PhysArch-Flow"]["ep_eui"])

        ax.scatter(
            van_rc,
            van_ep,
            s=44,
            alpha=0.82,
            color="#2563EB",
            edgecolors="#0F172A",
            linewidths=0.6,
            label="Vanilla-FM",
        )
        ax.scatter(
            phy_rc,
            phy_ep,
            s=48,
            alpha=0.88,
            color="#059669",
            marker="^",
            edgecolors="#064E3B",
            linewidths=0.6,
            label="PhysArch-Flow (Ours)",
        )

        all_x = np.concatenate([van_rc, phy_rc])
        all_y = np.concatenate([van_ep, phy_ep])
        m, b = np.polyfit(all_x, all_y, 1)
        xs = np.linspace(all_x.min(), all_x.max(), 100)
        ax.plot(
            xs,
            m * xs + b,
            linestyle="--",
            color="#DC2626",
            linewidth=1.5,
            label=f"Linear Fit ($r={data['pearson_r_rc_vs_eplus']:.3f}, R^2={data['r2_rc_vs_eplus']:.3f}$)",
        )

        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=7)
        ax.set_xlabel(r"Differentiable RC-Network EUI [kWh/(m$^2\cdot$day)]", fontsize=8.9)
        ax.set_ylabel(r"EnergyPlus 24.1.0 EUI [kWh/(m$^2\cdot$day)]", fontsize=8.9)
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.legend(fontsize=7.8, loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_sensitivity_figure(msd_sens: Path, res_sens: Path, out_path: Path) -> None:
    msd = json.loads(msd_sens.read_text(encoding="utf-8"))
    res = json.loads(res_sens.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=300)

    ode_steps = [4, 8, 16, 32, 64]
    msd_cvr = [r["cvr_pct"] for r in msd["ode_steps_sweep"]]
    res_cvr = [r["cvr_pct"] for r in res["ode_steps_sweep"]]
    msd_ms = [r["latency_ms"] for r in msd["ode_steps_sweep"]]
    l1 = axes[0].plot(ode_steps, msd_cvr, "-o", color="#1D4ED8", label="MSD CVR (%)")
    l2 = axes[0].plot(ode_steps, res_cvr, "-s", color="#059669", label="ResPlan CVR (%)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(ode_steps)
    axes[0].set_xticklabels([str(s) for s in ode_steps])
    axes[0].set_xlabel(r"Heun ODE Steps ($N_{\mathrm{ODE}}$)", fontsize=8.9)
    axes[0].set_ylabel("Constraint Violation Rate (%)", fontsize=8.9)
    axes[0].set_title("(a) ODE Step Convergence", fontsize=9.9, fontweight="bold")
    axes[0].grid(True, linestyle=":", alpha=0.45)
    ax0_t = axes[0].twinx()
    l3 = ax0_t.plot(ode_steps, msd_ms, "--^", color="#DC2626", alpha=0.85, label="MSD Latency (ms)")
    ax0_t.set_ylabel("Latency [ms/plan]", fontsize=8.6, color="#DC2626")
    lines_0 = l1 + l2 + l3
    axes[0].legend(lines_0, [ln.get_label() for ln in lines_0], fontsize=7.5, loc="center left")

    p_steps = [0, 5, 15, 25]
    axes[1].plot(p_steps, [r["cvr_pct"] for r in msd["projection_steps_sweep"]], "-o", color="#1D4ED8", label="MSD CVR (%)")
    axes[1].plot(p_steps, [r["cvr_pct"] for r in res["projection_steps_sweep"]], "-s", color="#059669", label="ResPlan CVR (%)")
    axes[1].plot(p_steps, [r["egress_connected_pct"] for r in msd["projection_steps_sweep"]], "--^", color="#7C3AED", label="MSD Egress (%)")
    axes[1].set_xticks(p_steps)
    axes[1].set_xlabel(r"Proximal Projection Steps ($S_{\mathrm{proj}}$)", fontsize=8.9)
    axes[1].set_ylabel("Rate (%)", fontsize=8.9)
    axes[1].set_title("(b) Raw ODE vs. Manifold Projection", fontsize=9.9, fontweight="bold")
    axes[1].grid(True, linestyle=":", alpha=0.45)
    axes[1].legend(fontsize=7.6, loc="center right")

    hws = [0.2, 0.8, 1.5, 2.5]
    axes[2].plot(hws, [r["eui_mean"] for r in msd["canyon_hw_sweep"]], "-o", color="#1D4ED8", label="MSD EUI")
    axes[2].plot(hws, [r["eui_mean"] for r in res["canyon_hw_sweep"]], "-s", color="#059669", label="ResPlan EUI")
    axes[2].set_xlabel(r"Urban Canyon Aspect Ratio ($H/W$)", fontsize=8.9)
    axes[2].set_ylabel(r"Daily Thermal EUI [kWh/(m$^2\cdot$day)]", fontsize=8.9)
    axes[2].set_title("(c) Urban Density Response", fontsize=9.9, fontweight="bold")
    axes[2].grid(True, linestyle=":", alpha=0.45)
    axes[2].legend(fontsize=7.8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig_dir = Path("paper/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    sub2_dir = Path("paper/submit2/Automation in Construction")
    sub2_dir.mkdir(parents=True, exist_ok=True)

    make_architecture_diagram(fig_dir / "fig1_architecture.png")
    shutil.copy2("outputs/modal_resplan_v10/floorplan_comparison.png", fig_dir / "fig2_resplan_layouts.png")
    shutil.copy2("outputs/modal_msd_v10/floorplan_comparison.png", fig_dir / "fig3_msd_layouts.png")
    msd_rep = json.loads(Path("outputs/modal_msd_v10/benchmark_results.json").read_text(encoding="utf-8"))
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

    make_graphical_abstract(sub2_dir / "Graphical_Abstract.png", sub2_dir / "Graphical_Abstract.pdf")

    mapping = [
        ("fig1_architecture.png", "Figure_1.png"),
        ("fig2_resplan_layouts.png", "Figure_2.png"),
        ("fig3_msd_layouts.png", "Figure_3.png"),
        ("fig4_msd_pareto.png", "Figure_4.png"),
        ("fig5_energyplus_validation.png", "Figure_5.png"),
        ("fig6_sensitivity_sweeps.png", "Figure_6.png"),
    ]
    for src_name, dst_name in mapping:
        shutil.copy2(fig_dir / src_name, sub2_dir / dst_name)
    print(f"Generated all figures in {fig_dir.resolve()} and {sub2_dir.resolve()}")


if __name__ == "__main__":
    main()
