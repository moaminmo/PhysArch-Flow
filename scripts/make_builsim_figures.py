"""
Generate publication-grade 300 DPI figures for the Building Simulation (Springer/Tsinghua) package.

Reads verified outputs from:
  - outputs/stats_v11/stats_msd_v11.json & stats_resplan_v11.json
  - outputs/stats_v11/multiseed_baselines_v11.json & outputs/ablations_v9/
  - outputs/energyplus_v11/ep_annual_*.json
  - outputs/modal_*_v10/floorplan_comparison.png (qualitative 2x4 panels)
  - paper/figures/fig1_architecture.png (system overview)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

OUT_FIG_DIR = Path("paper/figures_builsim")
SUB_DIR = Path("paper/submit3-Building Simulation")
STATS_DIR = Path("outputs/stats_v11")
EP_DIR = Path("outputs/energyplus_v11")
ABL_DIR = Path("outputs/ablations_v9")

METHOD_SHORT = {
    "Ground-Truth": "GT",
    "DDPM-Guided": "DDPM",
    "GSDiff-Guided": "GSDiff",
    "Vanilla-FM": "V-FM",
    "Vanilla-FM+Proj": "V-FM+P",
    "PostHoc-Guided": "PostHoc",
    "Weighted-RawODE": "W-Raw",
    "Weighted-PBFM": "W-PBFM",
    "PCGrad-PBFM": "PCGrad",
    "Std-ConFIG-PBFM": "Std-CFG",
    "No-Urban-Ablation": "No-Urb",
    "PhysArch-RawODE": "PA-Raw",
    "PhysArch-Flow (Ours)": "Ours",
}

METHOD_COLORS = {
    "Ground-Truth": "#0F172A",
    "Vanilla-FM": "#94A3B8",
    "GSDiff-Guided": "#F59E0B",
    "Vanilla-FM+Proj": "#FB7185",
    "Weighted-PBFM": "#38BDF8",
    "PCGrad-PBFM": "#818CF8",
    "Std-ConFIG-PBFM": "#A855F7",
    "No-Urban-Ablation": "#F97316",
    "PhysArch-Flow (Ours)": "#0F766E",
}


def make_fig4_pareto_envelope(out_path: Path) -> None:
    """3-panel: (a) MSD EUI vs CVR w/ 95% CI, (b) ResPlan EUI vs CVR w/ 95% CI, (c) Shared Wall Ratio."""
    msd = json.loads((STATS_DIR / "stats_msd_v11.json").read_text(encoding="utf-8"))["summary_with_ci95"]
    res = json.loads((STATS_DIR / "stats_resplan_v11.json").read_text(encoding="utf-8"))["summary_with_ci95"]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.35), dpi=300)

    for ax, rows, title in [(axes[0], msd, "(a) MSD (N = 400): RC EUI vs. CVR"), (axes[1], res, "(b) ResPlan (N = 400): RC EUI vs. CVR")]:
        ax.axvspan(-2.5, 5.0, color="#CCFBF1", alpha=0.55, zorder=0, label="Compliant zone (CVR ≤ 5%)")
        for r in rows:
            name = str(r["method"])
            x = float(r["cvr_pct"])
            y = float(r["eui_mean"])
            lo, hi = float(r["eui_ci95"][0]), float(r["eui_ci95"][1])
            color = METHOD_COLORS.get(name, "#64748B")
            marker = "*" if name == "PhysArch-Flow (Ours)" else ("D" if name == "Ground-Truth" else "o")
            size = 120 if name == "PhysArch-Flow (Ours)" else (62 if name == "Ground-Truth" else 42)
            ax.errorbar(
                x, y, yerr=[[y - lo], [hi - y]],
                fmt=marker, color=color, markersize=np.sqrt(size),
                ecolor=color, elinewidth=1.0, capsize=2.2, zorder=4 if name == "PhysArch-Flow (Ours)" else 3,
                markeredgecolor="#0F172A" if name in ("PhysArch-Flow (Ours)", "Ground-Truth") else "white",
                markeredgewidth=0.6,
            )
            short = METHOD_SHORT.get(name, name)
            dx, dy = 2.0, 0.008
            ha = "left"
            if name == "PhysArch-Flow (Ours)":
                dx, dy = 2.6, -0.020 if "MSD" in title else -0.008
            elif name == "Weighted-PBFM":
                dx, dy = 2.6, 0.022 if "MSD" in title else -0.008
            elif name == "PCGrad-PBFM":
                dx, dy = 2.6, 0.002 if "MSD" in title else 0.008
            elif name == "Std-ConFIG-PBFM":
                dx, dy = 2.6, 0.016 if "MSD" in title else 0.015
            elif name == "No-Urban-Ablation":
                dx, dy = 2.6, 0.018 if "MSD" in title else 0.016
            elif name == "Vanilla-FM" or name == "GSDiff-Guided":
                dx, dy, ha = -2.2, 0.018, "right"
            elif name == "DDPM-Guided":
                dx, dy, ha = -2.2, -0.026, "right"
            elif name == "PhysArch-RawODE":
                dx, dy = 2.0, -0.012
            elif name == "Ground-Truth":
                dx, dy = 2.2, 0.010
            ax.text(
                x + dx, y + dy, short, fontsize=6.9, ha=ha, va="center",
                fontweight="bold" if name in ("PhysArch-Flow (Ours)", "Ground-Truth") else "normal",
                color="#0F172A",
            )
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=8)
        ax.set_xlabel("Constraint Violation Rate, CVR (%) ↓")
        ax.set_ylabel("Daily RC EUI [kWh/(m²·day)] ↓")
        ax.set_xlim(-3, 105)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)

    # Panel (c): Shared interior wall ratio on MSD vs ResPlan (grouped bars)
    ax_c = axes[2]
    key_order = [
        "Ground-Truth", "Vanilla-FM", "GSDiff-Guided", "Vanilla-FM+Proj",
        "Weighted-PBFM", "PCGrad-PBFM", "No-Urban-Ablation", "PhysArch-Flow (Ours)",
    ]
    msd_map = {r["method"]: r for r in msd}
    res_map = {r["method"]: r for r in res}
    x_pos = np.arange(len(key_order))
    w = 0.36
    msd_sw = [100.0 * msd_map[k]["shared_wall_ratio_mean"] for k in key_order]
    res_sw = [100.0 * res_map[k]["shared_wall_ratio_mean"] for k in key_order]
    ax_c.bar(x_pos - w / 2, msd_sw, width=w, color="#0F766E", label="MSD", edgecolor="white", linewidth=0.4)
    ax_c.bar(x_pos + w / 2, res_sw, width=w, color="#38BDF8", label="ResPlan", edgecolor="white", linewidth=0.4)
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels([METHOD_SHORT[k] for k in key_order], rotation=35, ha="right", fontsize=7.6)
    ax_c.set_ylabel("Shared Interior Wall Ratio (%) ↑")
    ax_c.set_title("(c) Envelope Compactness (Shared Walls)", fontsize=9.5, fontweight="bold", pad=8)
    ax_c.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)
    ax_c.legend(frameon=False, fontsize=7.8, loc="upper left")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig5_energyplus_annual(out_path: Path) -> None:
    """2x3 stacked bar chart: Annual Heating + Cooling EUI [kWh/(m2*yr)] across 8 methods & 3 climates."""
    datasets = [("msd", "MSD"), ("resplan", "ResPlan")]
    climates = [
        ("san_francisco", "Marine Mild 3C (San Francisco)"),
        ("tampa", "Hot-Humid 2A (Tampa)"),
        ("chicago", "Continental 5A (Chicago)"),
    ]
    method_order = [
        "Ground-Truth", "Vanilla-FM", "GSDiff-Guided", "Vanilla-FM+Proj",
        "Weighted-PBFM", "PCGrad-PBFM", "No-Urban-Ablation", "PhysArch-Flow (Ours)",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.6, 6.9), dpi=300, sharey=False)
    for ri, (ds_key, ds_lbl) in enumerate(datasets):
        for ci, (cl_key, cl_lbl) in enumerate(climates):
            ax = axes[ri, ci]
            data = json.loads((EP_DIR / f"ep_annual_{ds_key}_{cl_key}.json").read_text(encoding="utf-8"))
            s_map = {row["method"]: row for row in data["summary"]}
            x = np.arange(len(method_order))
            cool = np.array([s_map[m]["annual_cool_kwh_m2_yr"] for m in method_order])
            heat = np.array([s_map[m]["annual_heat_kwh_m2_yr"] for m in method_order])
            tot = cool + heat
            ci_lo = np.array([s_map[m]["annual_total_ci95"][0] for m in method_order])
            ci_hi = np.array([s_map[m]["annual_total_ci95"][1] for m in method_order])

            ax.bar(x, heat, color="#E11D48", alpha=0.84, width=0.68, label="Heating" if (ri == 0 and ci == 0) else None)
            ax.bar(x, cool, bottom=heat, color="#0284C7", alpha=0.84, width=0.68, label="Cooling" if (ri == 0 and ci == 0) else None)
            ax.errorbar(
                x, tot, yerr=[np.maximum(0, tot - ci_lo), np.maximum(0, ci_hi - tot)],
                fmt="none", ecolor="#0F172A", elinewidth=1.0, capsize=2.3, zorder=5,
            )
            # Highlight PhysArch-Flow bar outline
            ax.patches[len(method_order) - 1].set_edgecolor("#0F172A")
            ax.patches[len(method_order) - 1].set_linewidth(1.1)
            ax.patches[2 * len(method_order) - 1].set_edgecolor("#0F172A")
            ax.patches[2 * len(method_order) - 1].set_linewidth(1.1)
            for xi, tv in enumerate(tot):
                ax.text(xi, ci_hi[xi] + 0.025 * max(ci_hi), f"{tv:.0f}", ha="center", va="bottom", fontsize=6.4,
                        fontweight="bold" if method_order[xi] == "PhysArch-Flow (Ours)" else "normal", color="#0F172A")

            ax.set_xticks(x)
            ax.set_xticklabels([METHOD_SHORT[m] for m in method_order], rotation=35, ha="right", fontsize=7.2)
            ax.set_title(f"{ds_lbl} — {cl_lbl}", fontsize=9.0, fontweight="bold", pad=6)
            if ci == 0:
                ax.set_ylabel("Annual EUI [kWh/(m²·yr)] ↓")
            ax.set_ylim(0, max(ci_hi) * 1.18)
            ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, 1.01))
    fig.suptitle(
        "Full-Year (8,760 h) EnergyPlus 24.1.0 IdealLoads EUI Breakdown Across Eight Configurations (N = 24 Held-Out Pairs)",
        fontsize=10.2, fontweight="bold", y=1.045,
    )
    fig.tight_layout(h_pad=2.1, w_pad=1.2)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig6_monthly_and_parity(out_path: Path) -> None:
    """2x2: Monthly curves (MSD Chicago, MSD Tampa, ResPlan Chicago) + July RC vs EP parity (All-8 vs Compliant-5)."""
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), dpi=300)
    months = np.arange(1, 13)
    m_lbls = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    plot_methods = ["Ground-Truth", "Vanilla-FM", "Weighted-PBFM", "No-Urban-Ablation", "PhysArch-Flow (Ours)"]
    lstyles = {
        "Ground-Truth": ("#0F172A", "--", 1.5),
        "Vanilla-FM": ("#94A3B8", ":", 1.6),
        "Weighted-PBFM": ("#0284C7", "-.", 1.5),
        "No-Urban-Ablation": ("#EA580C", "-.", 1.4),
        "PhysArch-Flow (Ours)": ("#0F766E", "-", 2.2),
    }

    panels = [
        (axes[0, 0], "ep_annual_msd_chicago.json", "(a) MSD — Chicago 5A Monthly Total EUI"),
        (axes[0, 1], "ep_annual_msd_tampa.json", "(b) MSD — Tampa 2A Monthly Total EUI"),
        (axes[1, 0], "ep_annual_resplan_chicago.json", "(c) ResPlan — Chicago 5A Monthly Total EUI"),
    ]
    for ax, fname, title in panels:
        data = json.loads((EP_DIR / fname).read_text(encoding="utf-8"))
        s_map = {row["method"]: row for row in data["summary"]}
        for m in plot_methods:
            col, ls, lw = lstyles[m]
            tot_m = np.array(s_map[m]["monthly_cool_kwh_m2"]) + np.array(s_map[m]["monthly_heat_kwh_m2"])
            ax.plot(months, tot_m, color=col, linestyle=ls, linewidth=lw, label=METHOD_SHORT[m] if m != "PhysArch-Flow (Ours)" else "PhysArch-Flow")
        ax.set_xticks(months)
        ax.set_xticklabels(m_lbls)
        ax.set_xlabel("Month")
        ax.set_ylabel("Monthly EUI [kWh/(m²·mo)]")
        ax.set_title(title, fontsize=9.3, fontweight="bold", pad=6)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)

    axes[0, 0].legend(frameon=False, fontsize=7.6, loc="upper center", ncol=3)

    # Panel (d): July peak-week parity scatter (ResPlan Chicago 5A + MSD Chicago 5A)
    ax_p = axes[1, 1]
    all_rc, all_ep = [], []
    comp_set = {"Ground-Truth", "Weighted-PBFM", "PCGrad-PBFM", "No-Urban-Ablation", "PhysArch-Flow (Ours)"}
    comp_rc, comp_ep = [], []
    for ds_file, mkr in [("ep_annual_msd_chicago.json", "o"), ("ep_annual_resplan_chicago.json", "^")]:
        data = json.loads((EP_DIR / ds_file).read_text(encoding="utf-8"))
        for m, raw in data["raw"].items():
            rc_v = raw["july_rc"]
            ep_v = raw["july_ep"]
            col = METHOD_COLORS.get(m, "#64748B")
            ax_p.scatter(rc_v, ep_v, s=20, alpha=0.68, color=col, marker=mkr, linewidths=0)
            all_rc.extend(rc_v)
            all_ep.extend(ep_v)
            if m in comp_set:
                comp_rc.extend(rc_v)
                comp_ep.extend(ep_v)
    x_arr = np.asarray(all_rc)
    y_arr = np.asarray(all_ep)
    slope, intercept = np.polyfit(x_arr, y_arr, 1)
    xs = np.linspace(x_arr.min(), x_arr.max(), 100)
    ax_p.plot(xs, slope * xs + intercept, color="#0F172A", linewidth=1.4, linestyle="-")
    r_all = np.corrcoef(x_arr, y_arr)[0, 1]
    r_comp = np.corrcoef(comp_rc, comp_ep)[0, 1]
    ax_p.text(
        0.04, 0.94,
        f"All 8 methods (n = {len(all_rc)}): r = {r_all:.3f} (R² = {r_all**2:.3f})\n"
        f"Compliant 5 only (n = {len(comp_rc)}): r = {r_comp:.3f} (R² = {r_comp**2:.3f})\n"
        "Circles: MSD · Triangles: ResPlan",
        transform=ax_p.transAxes, ha="left", va="top", fontsize=7.4,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F8FAFC", "ec": "#CBD5E1"},
    )
    ax_p.set_xlabel("Differentiable RC Surrogate EUI [kWh/(m²·day)]")
    ax_p.set_ylabel("EnergyPlus 24.1.0 July-Week EUI [kWh/(m²·day)]")
    ax_p.set_title("(d) RC Surrogate vs. EnergyPlus 24.1.0 (Chicago 5A)", fontsize=9.3, fontweight="bold", pad=6)
    ax_p.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)

    fig.tight_layout(h_pad=2.0, w_pad=1.6)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig7_multiseed_and_canyon(out_path: Path) -> None:
    """1x3: (a) 3-Seed MSD Stability (4 methods!), (b) Urban H/W sweep, (c) Paired E-W vs N-S loss."""
    ms_v9 = json.loads((ABL_DIR / "multiseed_msd.json").read_text(encoding="utf-8"))["raw"]
    ms_v11 = json.loads((STATS_DIR / "multiseed_baselines_v11.json").read_text(encoding="utf-8"))
    sens_msd = json.loads((ABL_DIR / "sensitivity_msd.json").read_text(encoding="utf-8"))
    sens_res = json.loads((ABL_DIR / "sensitivity_resplan.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=300)

    # Panel (a): 3-seed MSD EUI & Area MAE across Vanilla-FM, Weighted-PBFM, PCGrad-PBFM, PhysArch-Flow
    eui_by_m: dict[str, list[float]] = {k: [] for k in ("Vanilla-FM", "Weighted-PBFM", "PCGrad-PBFM", "PhysArch-Flow (Ours)")}
    cvr_by_m: dict[str, list[float]] = {k: [] for k in eui_by_m}
    for s_block in ms_v9:
        for r in s_block["results"]:
            if r["method"] in eui_by_m:
                eui_by_m[r["method"]].append(float(r["eui_mean"]))
                cvr_by_m[r["method"]].append(float(r["cvr_pct"]))
    for item in ms_v11:
        r = item["result"]
        lbl = "Weighted-PBFM" if item["mode"] == "weighted" else "PCGrad-PBFM"
        eui_by_m[lbl].append(float(r["eui_mean"]))
        cvr_by_m[lbl].append(float(r["cvr_pct"]))

    ax_a = axes[0]
    m_keys = list(eui_by_m.keys())
    x = np.arange(len(m_keys))
    means = [float(np.mean(eui_by_m[k])) for k in m_keys]
    stds = [float(np.std(eui_by_m[k], ddof=1)) for k in m_keys]
    cols = [METHOD_COLORS[k] for k in m_keys]
    bars = ax_a.bar(x, means, yerr=stds, color=cols, capsize=4, edgecolor="#0F172A", linewidth=0.7, width=0.62)
    for b, k, mv, sv in zip(bars, m_keys, means, stds):
        cvr_m = float(np.mean(cvr_by_m[k]))
        ax_a.text(b.get_x() + b.get_width() / 2, mv + sv + 0.03, f"{mv:.2f}\n(CVR {cvr_m:.1f}%)",
                  ha="center", va="bottom", fontsize=6.6, color="#0F172A")
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([METHOD_SHORT[k] for k in m_keys], fontsize=8.0)
    ax_a.set_ylabel("RC Thermal EUI [kWh/(m²·day)] ↓")
    ax_a.set_ylim(0, 1.24)
    ax_a.set_title("(a) 3-Seed MSD Stability (4L, d = 192)", fontsize=9.3, fontweight="bold", pad=8)
    ax_a.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)

    # Panel (b): Urban Canyon H/W Sweep on MSD
    ax_b = axes[1]
    hw_rows = sens_msd["canyon_hw_sweep"]
    hws = [float(str(r["method"]).split("-")[1]) for r in hw_rows]
    euis = [float(r["eui_mean"]) for r in hw_rows]
    dls = [float(r["daylight_deficit"]) for r in hw_rows]
    ax_b.plot(hws, euis, marker="o", color="#0F766E", linewidth=2.0, label="RC EUI [kWh/(m²·day)]")
    ax_b.set_xlabel("Urban Canyon Aspect Ratio (H/W)")
    ax_b.set_ylabel("RC Thermal EUI [kWh/(m²·day)]", color="#0F766E")
    ax_b.tick_params(axis="y", labelcolor="#0F766E")
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.plot(hws, dls, marker="s", linestyle="--", color="#EA580C", linewidth=1.8, label="Daylight Deficit")
    ax_b2.set_ylabel("EN 17037 Daylight Deficit [-]", color="#EA580C")
    ax_b2.tick_params(axis="y", labelcolor="#EA580C")
    ax_b.set_title("(b) Canyon H/W Thermal–Daylight Trade-Off", fontsize=9.3, fontweight="bold", pad=8)
    ax_b.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)

    # Panel (c): Paired E-W vs N-S Canyon Orientation Intervention (N=512 pairs)
    ax_c = axes[2]
    iv_m = sens_msd["paired_canyon_adaptation"]
    iv_r = sens_res["paired_canyon_adaptation"]
    xp = np.arange(2)
    w = 0.34
    matched_vals = [float(iv_m["matched_phys_loss"]), float(iv_r["matched_phys_loss"])]
    swap_vals = [float(iv_m["swapped_phys_loss"]), float(iv_r["swapped_phys_loss"])]
    ax_c.bar(xp - w / 2, matched_vals, width=w, color="#0F766E", label="Matched canyon")
    ax_c.bar(xp + w / 2, swap_vals, width=w, color="#FB7185", label="Orthogonal swap")
    for xi, (mv, sv, pct) in enumerate([
        (matched_vals[0], swap_vals[0], float(iv_m["adaptation_gain_pct"])),
        (matched_vals[1], swap_vals[1], float(iv_r["adaptation_gain_pct"])),
    ]):
        ax_c.text(xi, max(mv, sv) + 0.22, f"+{pct:.1f}% gain\n(p < 10⁻¹⁶)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax_c.set_xticks(xp)
    ax_c.set_xticklabels(["MSD (N=512)", "ResPlan (N=512)"], fontsize=8.4)
    ax_c.set_ylabel("Composite Physics Loss ↓")
    ax_c.set_ylim(0, max(swap_vals) * 1.32)
    ax_c.set_title("(c) Paired E–W vs. N–S Orientation Swap", fontsize=9.3, fontweight="bold", pad=8)
    ax_c.legend(frameon=False, fontsize=7.6, loc="upper right")
    ax_c.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    SUB_DIR.mkdir(parents=True, exist_ok=True)

    # Copy unchanged Fig 1 architecture & v10 2x4 qualitative layout panels (ResPlan & MSD)
    shutil.copy2("paper/figures/fig1_architecture.png", OUT_FIG_DIR / "Figure_1.png")
    shutil.copy2("outputs/modal_resplan_v10/floorplan_comparison.png", OUT_FIG_DIR / "Figure_2.png")
    shutil.copy2("outputs/modal_msd_v10/floorplan_comparison.png", OUT_FIG_DIR / "Figure_3.png")

    make_fig4_pareto_envelope(OUT_FIG_DIR / "Figure_4.png")
    make_fig5_energyplus_annual(OUT_FIG_DIR / "Figure_5.png")
    make_fig6_monthly_and_parity(OUT_FIG_DIR / "Figure_6.png")
    make_fig7_multiseed_and_canyon(OUT_FIG_DIR / "Figure_7.png")

    for k in range(1, 8):
        shutil.copy2(OUT_FIG_DIR / f"Figure_{k}.png", SUB_DIR / f"Figure_{k}.png")
    print(f"Generated all 7 Building Simulation figures into {OUT_FIG_DIR} and {SUB_DIR}")


if __name__ == "__main__":
    main()
