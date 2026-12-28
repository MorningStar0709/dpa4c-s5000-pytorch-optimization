"""Figure 2: forest plot of measured framework-level lever speedups.

Data source: data/lever_effects.csv. Each row is an independent comparison
against its own stated baseline; overlapping mechanisms are never multiplied.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from _style import (
    OI_BLUE,
    OI_BLUISH_GREEN,
    OI_GREY,
    OI_ORANGE,
    OI_PURPLE,
    OI_SKY_BLUE,
    OI_VERMILLION,
    apply_style,
    repo_root,
    save_outputs,
)


def load_fig2_rows(data_dir: Path) -> list[dict]:
    with (Path(data_dir) / "lever_effects.csv").open(encoding="utf-8") as f:
        raw = [r for r in csv.DictReader(f) if r["plot_fig2"] == "1"]

    out = []
    for r in raw:
        speedup = float(r["speedup"])
        base_ms = float(r["base_ms"])
        opt_ms = float(r["opt_ms"])
        if abs(speedup - base_ms / opt_ms) > 1e-6:
            raise ValueError(f"speedup mismatch in row {r['row_id']}: {speedup} vs {base_ms / opt_ms}")

        seeds = [float(r[k]) for k in ("per_seed_1", "per_seed_2", "per_seed_3") if r[k]]
        err_low = min(seeds) if seeds else None
        err_high = max(seeds) if seeds else None

        # Visual encoding driven by CSV columns only.
        lid = r["lever_id"]
        if lid == "L2":
            color, marker, face = OI_BLUE, "D", "white"
        elif r["family"] == "data_residency":
            color, marker, face = OI_BLUE, "o", OI_BLUE
        elif r["family"] == "host_guard":
            color, marker, face = OI_ORANGE, "s", OI_ORANGE
        elif r["family"] == "loss_fusion":
            color, marker, face = OI_BLUISH_GREEN, "h", OI_BLUISH_GREEN
        elif lid == "X7":
            color, marker, face = OI_PURPLE, "P", OI_PURPLE
        else:
            color, marker, face = OI_SKY_BLUE, "^", OI_SKY_BLUE

        if r["gate_outcome"].startswith("FAIL"):
            color, face = OI_VERMILLION, OI_VERMILLION

        out.append(
            {
                "row_id": r["row_id"],
                "label": r["plot_label"],
                "speedup": speedup,
                "err_low": err_low,
                "err_high": err_high,
                "n_seeds": len(seeds) if seeds else 0,
                "color": color,
                "marker": marker,
                "face": face,
                "tier": r["evidence_tier"],
            }
        )
    return out


def make_figure(data_dir: Path, out_dir: Path) -> None:
    apply_style()
    rows = load_fig2_rows(data_dir)

    fig, ax = plt.subplots(figsize=(6.3, 3.85))
    n = len(rows)
    ys = list(range(n))[::-1]

    ax.axvline(1.0, color=OI_GREY, ls="--", lw=1.0, zorder=1)

    for y, r in zip(ys, rows):
        if r["err_low"] is not None:
            lo, hi = r["err_low"], r["err_high"]
            ax.plot([lo, hi], [y, y], color=r["color"], lw=1.2, zorder=2)
            ax.plot([lo, lo], [y - 0.13, y + 0.13], color=r["color"], lw=1.0, zorder=2)
            ax.plot([hi, hi], [y - 0.13, y + 0.13], color=r["color"], lw=1.0, zorder=2)
        ax.scatter([r["speedup"]], [y], marker=r["marker"], s=34, facecolor=r["face"],
                   edgecolor=r["color"], linewidth=1.1, zorder=4)

        if r["err_low"] is not None:
            label = f"{r['speedup']:.4f} [{r['err_low']:.4f}, {r['err_high']:.4f}]"
        else:
            label = f"{r['speedup']:.4f}"
        if r["speedup"] > 2.5:
            ax.annotate(label, xy=(r["speedup"], y), xytext=(-8, 0), textcoords="offset points",
                        va="center", ha="right", fontsize=8.0, color="#222222")
        else:
            ax.annotate(label, xy=(r["speedup"], y), xytext=(8, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=8.0, color="#222222")

    ax.set_xscale("log")
    ax.set_xlim(0.92, 4.75)
    ax.set_xticks([1.0, 1.25, 1.5, 2.0, 3.0, 4.0])
    ax.set_xticklabels(["1.0", "1.25", "1.5", "2.0", "3.0", "4.0"])
    ax.minorticks_off()
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [r["label"] + (" *" if r["tier"] != "primary" else "") for r in rows],
        fontsize=8.0,
    )
    ax.set_ylim(-0.7, n - 0.15)

    # Free-space legend notes (upper-right interior is empty except top G06 point).
    ax.text(0.98, 0.56, "* Secondary compilation (handbook)\nBracketed values: min-max\nrange across n=3 seeds",
            transform=ax.transAxes, fontsize=8.0, va="top", ha="right", color="#333333", linespacing=1.35)
    ax.set_xlabel("Speedup over stated baseline (log scale)")
    ax.grid(axis="x", which="major", ls=":", zorder=0)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=OI_BLUE, markeredgecolor=OI_BLUE, markersize=6, label="L1 pool"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=OI_BLUE, markersize=6, label="L2 (overlaps L1)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=OI_ORANGE, markeredgecolor=OI_ORANGE, markersize=6, label="L3 slim guard"),
        Line2D([0], [0], marker="h", color="none", markerfacecolor=OI_BLUISH_GREEN, markeredgecolor=OI_BLUISH_GREEN, markersize=6, label="L6 loss"),
        Line2D([0], [0], marker="P", color="none", markerfacecolor=OI_PURPLE, markeredgecolor=OI_PURPLE, markersize=6, label="X7 split-K"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=OI_SKY_BLUE, markeredgecolor=OI_SKY_BLUE, markersize=6, label="L7/L8 compiler"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=OI_VERMILLION, markeredgecolor=OI_VERMILLION, markersize=6, label="Gate OFF (fails 1.03 gate)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.52, 0.004), ncol=4,
               frameon=False, columnspacing=1.0, handletextpad=0.35, labelspacing=0.3, fontsize=8.0)

    fig.subplots_adjust(left=0.365, right=0.985, top=0.985, bottom=0.245)
    save_outputs(fig, Path(out_dir), "fig2_lever_effects", "fig2")


if __name__ == "__main__":
    make_figure(repo_root() / "data", repo_root() / "figures")
