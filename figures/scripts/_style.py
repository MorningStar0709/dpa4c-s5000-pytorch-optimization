"""Shared matplotlib style and layout self-checks for public figures.

All figure scripts read data from the repository data/ directory and use only
matplotlib and numpy plus the Python standard library.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Okabe-Ito colorblind-safe palette
OI_BLUE = "#0072B2"
OI_VERMILLION = "#D55E00"
OI_BLUISH_GREEN = "#009E73"
OI_ORANGE = "#E69F00"
OI_SKY_BLUE = "#56B4E9"
OI_PURPLE = "#CC79A7"
OI_BLACK = "#000000"
OI_GREY = "#666666"

FIG_WIDTH_IN = 6.3


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 9.0,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "figure.titlesize": 9.5,
            "axes.unicode_minus": False,
            "axes.formatter.use_mathtext": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "savefig.format": "pdf",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.35,
            "lines.linewidth": 1.2,
        }
    )


def check_text_bounds(fig, tag: str) -> None:
    """Fail if any visible text falls outside the figure canvas.

    Also checks that x tick labels and y tick labels do not overlap pairwise.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fw, fh = fig.bbox.width, fig.bbox.height

    def all_texts():
        items = list(fig.texts)
        for ax in fig.axes:
            items.extend(ax.texts)
            items.extend([ax.title, ax.xaxis.label, ax.yaxis.label])
            items.extend(ax.get_xticklabels())
            items.extend(ax.get_yticklabels())
            if ax.get_legend() is not None:
                items.extend(ax.get_legend().get_texts())
        for leg in fig.legends:
            items.extend(leg.get_texts())
        return items

    for t in all_texts():
        if not t.get_visible() or not t.get_text().strip():
            continue
        if t.get_fontsize() < 8.0 - 1e-6:
            raise RuntimeError(f"[{tag}] font size below 8 pt: {t.get_fontsize()} for {t.get_text()!r}")
        bb = t.get_window_extent(renderer)
        if bb.x0 < -2 or bb.y0 < -2 or bb.x1 > fw + 2 or bb.y1 > fh + 2:
            raise RuntimeError(
                f"[{tag}] text outside canvas: {t.get_text()!r} bbox=({bb.x0:.1f},{bb.y0:.1f},{bb.x1:.1f},{bb.y1:.1f}) canvas=({fw:.1f},{fh:.1f})"
            )

    for ax in fig.axes:
        xl = ax.xaxis.label
        if xl.get_visible() and xl.get_text().strip():
            xb = xl.get_window_extent(renderer)
            leg_texts = []
            for leg in list(fig.legends) + ([ax.get_legend()] if ax.get_legend() is not None else []):
                leg_texts.extend(leg.get_texts())
            for lt in leg_texts:
                if not lt.get_visible():
                    continue
                lb = lt.get_window_extent(renderer)
                ox = min(xb.x1, lb.x1) - max(xb.x0, lb.x0)
                oy = min(xb.y1, lb.y1) - max(xb.y0, lb.y0)
                if ox > 1.0 and oy > 1.0:
                    raise RuntimeError(f"[{tag}] xlabel overlaps legend text {lt.get_text()!r}")
        for labels in (ax.get_xticklabels(), ax.get_yticklabels()):
            boxes = []
            for t in labels:
                if t.get_visible() and t.get_text().strip():
                    boxes.append((t.get_text(), t.get_window_extent(renderer)))
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    a, b = boxes[i][1], boxes[j][1]
                    ox = min(a.x1, b.x1) - max(a.x0, b.x0)
                    oy = min(a.y1, b.y1) - max(a.y0, b.y0)
                    if ox > 1.0 and oy > 1.0:
                        raise RuntimeError(
                            f"[{tag}] overlapping tick labels: {boxes[i][0]!r} vs {boxes[j][0]!r} (overlap {ox:.1f}x{oy:.1f} px)"
                        )


def save_outputs(fig, out_dir: Path, stem: str, tag: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    check_text_bounds(fig, tag)
    pdf_path = out_dir / f"{stem}.pdf"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    print(f"saved {pdf_path.name} and {png_path.name} (300 dpi)")
