"""Publication-quality vector visualizations for generated complexes and benchmarks."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches

from physarch.topology.cell_complex import RoomType

_ROOM_COLORS = {
    int(RoomType.LIVING): "#E6F2FF",
    int(RoomType.BEDROOM): "#F3E8FF",
    int(RoomType.KITCHEN): "#FFF2CC",
    int(RoomType.BATH): "#D9F7BE",
    int(RoomType.CORRIDOR): "#F0F0F0",
    int(RoomType.BALCONY): "#E6FFFB",
    int(RoomType.ENTRY): "#FFE7BA",
}


def plot_floorplan_panel(
    samples_verts: list[np.ndarray],
    samples_types: list[np.ndarray],
    samples_mask: list[np.ndarray],
    titles: list[str],
    output_path: str | Path,
    site_half_extent_m: float = 12.0,
) -> Path:
    """Save a multi-panel architectural layout comparison figure (PDF/PNG)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(samples_verts)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.2), dpi=200)
    if n == 1:
        axes = [axes]

    for ax, verts, rtypes, rmask, title in zip(
        axes, samples_verts, samples_types, samples_mask, titles
    ):
        for k in range(len(rmask)):
            if not rmask[k]:
                continue
            poly_pts = verts[k]
            rt = int(rtypes[k])
            color = _ROOM_COLORS.get(rt, "#EEEEEE")
            patch = patches.Polygon(
                poly_pts,
                closed=True,
                facecolor=color,
                edgecolor="#262626",
                linewidth=1.2,
                alpha=0.92,
            )
            ax.add_patch(patch)
            cx, cy = poly_pts.mean(axis=0)
            ax.text(
                cx,
                cy,
                RoomType(rt).name[:3],
                ha="center",
                va="center",
                fontsize=7.5,
                fontweight="bold",
                color="#1F1F1F",
            )
        ax.set_xlim(-site_half_extent_m, site_half_extent_m)
        ax.set_ylim(-site_half_extent_m, site_half_extent_m)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10, pad=8)
        ax.set_xlabel("x [m]", fontsize=8)
        ax.set_ylabel("y [m]", fontsize=8)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_method_comparison(
    reports: list[dict[str, float | str]],
    output_path: str | Path,
) -> Path:
    """Plot Pareto comparison of EUI vs. Constraint Violation Rate across baselines."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), dpi=200)
    methods = [str(r["method"]) for r in reports]
    cvrs = [float(r["cvr_pct"]) for r in reports]
    euis = [float(r["eui_mean"]) for r in reports]
    fiedlers = [float(r["fiedler_lambda2"]) for r in reports]

    axes[0].scatter(cvrs, euis, s=105, c="#1D4ED8", edgecolors="#0F172A", zorder=3)
    axes[0].set_xlim(-6, 108)
    y_span = max(max(euis) - min(euis), 0.1)
    axes[0].set_ylim(min(euis) - 0.14 * y_span, max(euis) + 0.14 * y_span)
    dy_cycle = [9, -12, 16, -20, 4, -8, 13, -15]
    for idx, (m, x, y) in enumerate(zip(methods, cvrs, euis)):
        dx = -8 if x > 75.0 else 8
        ha = "right" if x > 75.0 else "left"
        dy = dy_cycle[idx % len(dy_cycle)]
        # Stagger nearby low-CVR or high-CVR points clearly
        if m == "PhysArch-Flow (Ours)":
            dy = -12
            dx = 10
        elif m == "Weighted-PBFM":
            dy = 12
            dx = 10
        elif m == "No-Urban-Ablation":
            dy = 10
            dx = 8
        axes[0].annotate(
            m,
            (x, y),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=7.6,
            arrowprops={"arrowstyle": "-", "color": "#64748B", "lw": 0.6},
        )
    axes[0].set_xlabel("Constraint Violation Rate (CVR %)", fontsize=9)
    axes[0].set_ylabel("Daily Thermal EUI [kWh/(m^2*day)]", fontsize=9)
    axes[0].set_title("Physics vs. Code-Compliance Pareto Front", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    x_idx = np.arange(len(methods))
    axes[1].bar(x_idx, fiedlers, color="#059669", edgecolor="#064E3B", width=0.55)
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(methods, rotation=20, ha="right", fontsize=8)
    axes[1].set_ylabel("Mean Fiedler Value (lambda_2)", fontsize=9)
    axes[1].set_title("Topological Fire-Egress Connectivity", fontsize=10)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
