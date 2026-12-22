"""Publication-quality vector visualizations for generated complexes and benchmarks."""

from __future__ import annotations

import math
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
    """Save a multi-panel architectural layout comparison figure (2-row grid for >=6 panels)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(samples_verts)
    if n <= 4:
        nrows, ncols = 1, n
    else:
        nrows = 2
        ncols = math.ceil(n / 2)

    fig, axes_arr = plt.subplots(nrows, ncols, figsize=(3.9 * ncols, 3.9 * nrows), dpi=300)
    axes_flat = list(np.atleast_1d(axes_arr).ravel())

    for idx, ax in enumerate(axes_flat):
        if idx >= n:
            ax.axis("off")
            continue
        verts = samples_verts[idx]
        rtypes = samples_types[idx]
        rmask = samples_mask[idx]
        title = titles[idx]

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
                edgecolor="#1E293B",
                linewidth=1.15,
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
                fontsize=7.6,
                fontweight="bold",
                color="#0F172A",
            )
        ax.set_xlim(-site_half_extent_m, site_half_extent_m)
        ax.set_ylim(-site_half_extent_m, site_half_extent_m)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9.6, pad=7)
        ax.set_xlabel("x [m]", fontsize=8.2)
        ax.set_ylabel("y [m]", fontsize=8.2)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.5)

    fig.tight_layout(pad=1.2)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_method_comparison(
    reports: list[dict[str, float | str]],
    output_path: str | Path,
) -> Path:
    """Plot Pareto comparison of EUI vs. Constraint Violation Rate and Fiedler connectivity."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=300)
    methods = [str(r["method"]) for r in reports]
    cvrs = [float(r["cvr_pct"]) for r in reports]
    euis = [float(r["eui_mean"]) for r in reports]
    fiedlers = [float(r["fiedler_lambda2"]) for r in reports]

    # Left panel: Pareto front with curated non-overlapping callout offsets
    custom_offsets: dict[str, tuple[float, float, str]] = {
        "PhysArch-Flow (Ours)": (16, -18, "left"),
        "PCGrad-PBFM": (18, -2, "left"),
        "Weighted-PBFM": (18, 14, "left"),
        "Std-ConFIG-PBFM": (18, -8, "left"),
        "No-Urban-Ablation": (14, 14, "left"),
        "Vanilla-FM+Proj": (10, 12, "left"),
        "Weighted-RawODE": (10, -14, "left"),
        "PostHoc-Guided": (-12, 14, "right"),
        "PhysArch-RawODE": (10, -6, "left"),
        "DDPM-Guided": (-16, -18, "right"),
        "GSDiff-Guided": (-14, 14, "right"),
        "Vanilla-FM": (-14, 4, "right"),
    }

    for m, x, y in zip(methods, cvrs, euis):
        is_ours = m == "PhysArch-Flow (Ours)"
        marker = "*" if is_ours else "o"
        size = 220 if is_ours else 82
        color = "#059669" if is_ours else ("#1D4ED8" if x <= 5.0 else "#64748B")
        axes[0].scatter(
            x,
            y,
            s=size,
            c=color,
            marker=marker,
            edgecolors="#0F172A",
            linewidths=0.9,
            zorder=4 if is_ours else 3,
        )
        dx, dy, ha = custom_offsets.get(m, (8, 8, "left"))
        axes[0].annotate(
            m,
            (x, y),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=7.3,
            fontweight="bold" if is_ours else "normal",
            color="#064E3B" if is_ours else "#1E293B",
            arrowprops={"arrowstyle": "-", "color": "#94A3B8", "lw": 0.65},
        )

    axes[0].set_xlim(-6, 108)
    y_span = max(max(euis) - min(euis), 0.1)
    axes[0].set_ylim(min(euis) - 0.16 * y_span, max(euis) + 0.16 * y_span)
    axes[0].set_xlabel("Constraint Violation Rate (CVR %)", fontsize=9.2)
    axes[0].set_ylabel(r"Daily Thermal EUI [kWh/(m$^2\cdot$day)]", fontsize=9.2)
    axes[0].set_title("(a) Physics vs. Code-Compliance Pareto Front", fontsize=10.2, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Right panel: Fiedler algebraic connectivity vs compliance threshold
    x_idx = np.arange(len(methods))
    bar_colors = [
        "#059669" if m == "PhysArch-Flow (Ours)" else ("#1D4ED8" if cv <= 5.0 else "#94A3B8")
        for m, cv in zip(methods, cvrs)
    ]
    axes[1].bar(x_idx, fiedlers, color=bar_colors, edgecolor="#0F172A", linewidth=0.7, width=0.6)
    axes[1].axhline(0.04, color="#DC2626", linestyle="--", linewidth=1.2, label=r"Compliant threshold ($\lambda_2 = 0.04$)")
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(methods, rotation=28, ha="right", fontsize=7.6)
    axes[1].set_ylabel(r"Mean Fiedler Connectivity ($\lambda_2$)", fontsize=9.2)
    axes[1].set_title("(b) Topological Fire-Egress Connectivity", fontsize=10.2, fontweight="bold")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.0, loc="upper left", frameon=True)

    fig.tight_layout(pad=1.2)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
