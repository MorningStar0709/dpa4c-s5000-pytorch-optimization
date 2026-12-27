"""Figure 3: hardware peak vs operator-realized compute and bandwidth anchors.

Data sources: data/hardware_anchors.csv and data/skinny_gemm_r6.csv.
Two panels with independent unit axes: TFLOPS (log x) and GB/s (linear x from 0).
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from _style import (
    OI_BLUE,
    OI_GREY,
    OI_VERMILLION,
    apply_style,
    repo_root,
    save_outputs,
)


def load_fig3_data(data_dir: Path) -> dict:
    data_dir = Path(data_dir)
    with (data_dir / "hardware_anchors.csv").open(encoding="utf-8") as f:
        hw = list(csv.DictReader(f))
    with (data_dir / "skinny_gemm_r6.csv").open(encoding="utf-8") as f:
        sk = list(csv.DictReader(f))

    by_id = {r["anchor_id"]: r for r in hw if r["plot_fig3"] == "1"}

    # Compute panel rows: each row holds optional FP32 and FP16 measured values.
    compute_rows = [
        {
            "label": "GEMM n=4096",
            "fp32": float(by_id["fp32_4096"]["value"]),
            "fp16": float(by_id["fp16_4096"]["value"]),
        },
        {
            "label": "GEMM n=8192",
            "fp32": float(by_id["fp32_8192"]["value"]),
            "fp16": float(by_id["fp16_8192"]["value"]),
        },
        {
            "label": "SDPA FP16",
            "fp32": None,
            "fp16": float(by_id["sdpa_fp16"]["value"]),
        },
    ]
    for r in sk:
        compute_rows.append(
            {
                "label": f"Skinny {r['shape']}",
                "fp32": float(r["fp32_tflops"]),
                "fp16": float(r["fp16_tflops"]),
            }
        )

    bw_ids = ["bs_double_triad", "affine_0", "edge_front_bw"]
    bw_rows = []
    for aid in bw_ids:
        r = by_id[aid]
        bw_rows.append(
            {
                "label": r["label"],
                "value": float(r["value"]),
                "kind": r["measurement_kind"],
                "bar_label": r["bar_label"],
            }
        )
    return {"compute": compute_rows, "bandwidth": bw_rows}


def make_figure(data_dir: Path, out_dir: Path) -> None:
    apply_style()
    data = load_fig3_data(data_dir)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.75), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): compute TFLOPS on log scale, pure point plot (no truncated bars).
    crows = data["compute"]
    n1 = len(crows)
    ys = list(range(n1))[::-1]
    dy = 0.17

    for y, r in zip(ys, crows):
        if r["fp32"] is not None and r["fp16"] is not None:
            y32, y16 = y + dy, y - dy
        elif r["fp32"] is not None:
            y32, y16 = y, y
        else:
            y32, y16 = y, y

        if r["fp32"] is not None:
            ax1.scatter([r["fp32"]], [y32], marker="o", s=28, color=OI_BLUE, zorder=4)
            ax1.annotate(f"{r['fp32']:.2f}", xy=(r["fp32"], y32), xytext=(-6, 0), textcoords="offset points",
                         va="center", ha="right", fontsize=8.0, color=OI_BLUE)
        if r["fp16"] is not None:
            ax1.scatter([r["fp16"]], [y16], marker="D", s=26, color=OI_VERMILLION, zorder=4)
            ax1.annotate(f"{r['fp16']:.2f}", xy=(r["fp16"], y16), xytext=(6, 0), textcoords="offset points",
                         va="center", ha="left", fontsize=8.0, color=OI_VERMILLION)

    ax1.set_xscale("log")
    ax1.set_xlim(0.5, 1100)
    ax1.set_xticks([1, 10, 100, 500])
    ax1.set_xticklabels(["1", "10", "100", "500"])
    ax1.minorticks_off()
    ax1.set_yticks(ys)
    ax1.set_yticklabels([r["label"] for r in crows], fontsize=8.0)
    ax1.set_ylim(-0.6, n1 - 0.2)
    ax1.set_xlabel("Compute throughput (TFLOPS, log scale)", fontsize=8.5)
    ax1.grid(axis="x", which="major", ls=":", zorder=0)
    ax1.text(0.0, 1.02, "(a)", transform=ax1.transAxes, fontsize=9.0, fontweight="bold", va="bottom")

    h1 = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=OI_BLUE, markeredgecolor=OI_BLUE, markersize=5.5, label="FP32"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=OI_VERMILLION, markeredgecolor=OI_VERMILLION, markersize=5.0, label="FP16"),
    ]
    fig.legend(handles=h1, loc="lower left", bbox_to_anchor=(0.225, 0.008), ncol=2, frameon=False,
               handletextpad=0.3, columnspacing=1.0, fontsize=8.0)

    # Panel (b): bandwidth GB/s, linear axis starting at 0, lollipops + filled/open markers.
    brows = data["bandwidth"]
    n2 = len(brows)
    y2s = list(range(n2))[::-1]
    for y, r in zip(y2s, brows):
        is_direct = r["kind"] == "direct_measurement"
        col = OI_BLUE if is_direct else OI_GREY
        mfc = OI_BLUE if is_direct else "white"
        ax2.plot([0, r["value"]], [y, y], color=col, lw=1.6, zorder=2)
        ax2.scatter([r["value"]], [y], marker="o", s=42, facecolor=mfc, edgecolor=col, linewidth=1.4, zorder=4)
        ax2.annotate(f"{r['bar_label']} GB/s", xy=(r["value"], y), xytext=(7, 0), textcoords="offset points",
                     va="center", ha="left", fontsize=8.0, color="#222222")

    ax2.set_xlim(0, 2300)
    ax2.set_xticks([0, 500, 1000, 1500, 2000])
    ax2.set_xticklabels(["0", "500", "1000", "1500", "2000"])
    ax2.set_yticks(y2s)
    ax2.set_yticklabels([r["label"] for r in brows], fontsize=8.0)
    ax2.set_ylim(-0.6, n2 - 0.2)
    ax2.set_xlabel("Bandwidth (GB/s)", fontsize=8.5)
    ax2.grid(axis="x", which="major", ls=":", zorder=0)
    ax2.text(0.0, 1.02, "(b)", transform=ax2.transAxes, fontsize=9.0, fontweight="bold", va="bottom")

    h2 = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=OI_BLUE, markeredgecolor=OI_BLUE, markersize=6, label="Direct meas."),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=OI_GREY, markersize=6, label="Model est."),
    ]
    fig.legend(handles=h2, loc="lower left", bbox_to_anchor=(0.60, 0.008), ncol=2, frameon=False,
               handletextpad=0.35, columnspacing=0.8, fontsize=8.0)

    fig.subplots_adjust(left=0.215, right=0.99, top=0.91, bottom=0.24, wspace=0.68)

    # Closed-loop margin fit: keep every data label >=5 px inside its own axes frame
    # (preserving log scale on panel a and xmin=0 linear scale on panel b).
    for _ in range(40):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        changed = False
        for ax, log_x, skip_labels in ((ax1, True, {"(a)"}), (ax2, False, {"(b)"})):
            labels = [t for t in ax.texts if t.get_text() not in skip_labels]
            if not labels:
                continue
            min_l = min(t.get_window_extent(renderer).x0 - ax.bbox.x0 for t in labels)
            min_r = min(ax.bbox.x1 - t.get_window_extent(renderer).x1 for t in labels)
            lo, hi = ax.get_xlim()
            if min_l < 5.0:
                if log_x:
                    ax.set_xlim(lo / 1.18, hi)
                changed = True
            if min_r < 5.0:
                ax.set_xlim(ax.get_xlim()[0], hi * (1.12 if log_x else 1.06))
                changed = True
        if not changed:
            break

    save_outputs(fig, Path(out_dir), "fig3_hardware_anchors", "fig3")


if __name__ == "__main__":
    make_figure(repo_root() / "data", repo_root() / "figures")
