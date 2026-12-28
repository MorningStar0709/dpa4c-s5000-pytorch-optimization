"""Figure 1: paired host model_run vs GPU gpu_model before and after graph capture.

Data source: data/host_device_capture.csv (within-run profile_100 pairs from c1-shim).
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from _style import OI_BLUE, OI_VERMILLION, apply_style, repo_root, save_outputs


def load_fig1_pairs(data_dir: Path) -> list[dict]:
    """Return the 10 matched within-run profile pairs, sorted by case and variant."""
    with (Path(data_dir) / "host_device_capture.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["capacity_variant"] != "perstep_ablation_artifact"]

    def variant_order(v: str) -> int:
        return {"wide_capacity": 0, "exact_capacity": 1}.get(v, 2)

    # Order S-tier first (both load regimes together), then M and L tiers; wide before tight for each case.
    case_order = {"A08-S": 0, "A01-S": 1, "A08-M": 2, "A01-M": 3, "A08-L": 4, "A01-L": 5}

    # Keep per-step ablation out of the headline plot (harness alternation artifact) and flag it in CSV.
    rows = [r for r in rows if r["capacity_variant"] != "perstep_ablation_artifact"]
    rows.sort(key=lambda r: (case_order[r["case"]], variant_order(r["capacity_variant"])))

    out = []
    for r in rows:
        var_label = "wide cap, lower load" if r["capacity_variant"] == "wide_capacity" else "tight cap"
        out.append(
            {
                "pair_id": r["pair_id"],
                "label": f"{r['case']} ({var_label})",
                "a_host_ms": float(r["a_model_run_ms"]),
                "b_host_ms": float(r["b_model_run_ms"]),
                "a_gpu_ms": float(r["a_gpu_model_ms"]),
                "b_gpu_ms": float(r["b_gpu_model_ms"]),
                "n_steps": int(r["prof_steps_per_arm"]),
            }
        )
    return out


def make_figure(data_dir: Path, out_dir: Path) -> None:
    apply_style()
    pairs = load_fig1_pairs(data_dir)

    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    n = len(pairs)
    y_positions = list(range(n))[::-1]
    dy = 0.28
    # GPU eager A sits on the row center; replay B is dodged one sub-row below it.
    gpu_dy_b = 0.30

    # Shaded band for cross-run S-tier replay GPU window (0.803-0.876 ms).
    ax.axvspan(0.803, 0.876, color="#0072B2", alpha=0.15, zorder=0)

    for y, p in zip(y_positions, pairs):
        # Host dumbbell above row center (solid blue arrow-like line with direction markers)
        ax.plot([p["a_host_ms"], p["b_host_ms"]], [y + dy, y + dy], color=OI_BLUE, lw=1.4, zorder=2)
        ax.scatter([p["a_host_ms"]], [y + dy], marker="o", s=26, facecolor="white", edgecolor=OI_BLUE, linewidth=1.2, zorder=3)
        ax.scatter([p["b_host_ms"]], [y + dy], marker="o", s=26, facecolor=OI_BLUE, edgecolor=OI_BLUE, linewidth=1.2, zorder=4)

        # GPU event window dumbbell below row center: open square (A) -> filled diamond (B).
        # A and B are dodged onto two sub-rows and joined by a stepped connector, so the two
        # shapes stay separately readable when their values differ by only a few percent;
        # x values are unchanged. Markers are 14 pt^2 to keep the dodged pair inside the row band.
        ax.plot([p["a_gpu_ms"], p["b_gpu_ms"], p["b_gpu_ms"]], [y, y, y - gpu_dy_b],
                color=OI_VERMILLION, lw=1.3, ls="--", zorder=2)
        ax.scatter([p["a_gpu_ms"]], [y], marker="s", s=14, facecolor="white", edgecolor=OI_VERMILLION, linewidth=1.2, zorder=3)
        ax.scatter([p["b_gpu_ms"]], [y - gpu_dy_b], marker="D", s=14, facecolor=OI_VERMILLION, edgecolor="white", linewidth=0.7, zorder=5)

    ax.set_xscale("log")
    ax.set_xlim(0.011, 22.0)
    ticks = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_yticks(y_positions)
    ax.set_yticklabels([p["label"] for p in pairs])
    ax.set_ylim(-0.65, n - 0.15)
    ax.set_xlabel("Time per step window (ms, log scale)")
    ax.grid(axis="x", which="major", ls=":", zorder=0)
    ax.axvline(0.803, color=OI_BLUE, lw=0.6, alpha=0.3, zorder=0)

    handles = [
        Line2D([0], [0], marker="o", color=OI_BLUE, lw=1.4, markerfacecolor="white", markeredgecolor=OI_BLUE, markersize=5.0, label="Host eager A"),
        Line2D([0], [0], marker="o", color=OI_BLUE, lw=1.4, markerfacecolor=OI_BLUE, markersize=5.0, label="Host replay B"),
        Line2D([0], [0], marker="s", color=OI_VERMILLION, lw=1.3, ls="--", markerfacecolor="white", markeredgecolor=OI_VERMILLION, markersize=3.8, label="GPU eager A"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=OI_VERMILLION, markeredgecolor=OI_VERMILLION, markersize=3.8, label="GPU replay B"),
        Patch(facecolor="#0072B2", alpha=0.35, edgecolor=OI_BLUE, linewidth=0.5, label="Band 0.803-0.876"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=5,
               frameon=False, columnspacing=0.9, handletextpad=0.3, fontsize=8.0)

    fig.subplots_adjust(left=0.30, right=0.985, top=0.985, bottom=0.21)
    save_outputs(fig, Path(out_dir), "fig1_host_device_capture", "fig1")


if __name__ == "__main__":
    make_figure(repo_root() / "data", repo_root() / "figures")
