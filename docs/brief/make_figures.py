"""Build brief figures: an architecture diagram, print-sized result charts redrawn from
docs/results/metrics.json, and copies of the two figures that need per-engine arrays."""

import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).parent
FIG = HERE / "figures"
RES = HERE.parent / "results"
BLUE, LIGHT, GREY = "#1f4e9e", "#eef3fb", "#374151"
DPI = 300
# serif text so figure labels sit well next to the Libertinus body text of the brief
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})


def box(ax, x, y, w, h, title, body, fc=LIGHT):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=BLUE, lw=1.2))
    ax.text(x + w / 2, y + h - 0.17, title, ha="center", va="top", fontsize=9.5,
            weight="bold", color="black")
    ax.text(x + w / 2, y + h - 0.48, body, ha="center", va="top", fontsize=7.6, color=GREY,
            linespacing=1.35)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", color=GREY, lw=1.1))


def architecture():
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    box(ax, 0.1, 2.5, 2.1, 1.9, "C-MAPSS data",
        "FD001-FD004\nrun-to-failure train\ntruncated test + RUL\nRUL capped at 125")
    box(ax, 2.6, 2.5, 2.2, 1.9, "Preprocess",
        "engine-level split\n75% fit / 25% calibrate\n(15% of fit engines\n"
        "for early stopping)\nper-condition z-score")
    box(ax, 5.2, 2.5, 2.2, 1.9, "Models",
        "LightGBM, XGBoost\n(window features)\n1D-CNN, LSTM\n(3 training seeds)\n"
        "Weibull AFT survival")
    box(ax, 7.8, 2.5, 2.1, 1.9, "Conformal",
        "split conformal\nCQR on LightGBM\nquantiles (5%, 95%)\ntarget: 90% coverage")
    box(ax, 2.6, 0.05, 3.2, 1.62, "Evaluate (official test sets)",
        "RMSE + bootstrap CI, NASA score\n"
        "coverage and width per subset\none prediction per test engine")
    box(ax, 6.3, 0.05, 3.6, 1.62, "Maintenance decision",
        "schedule at predicted RUL - margin\nfailure = 10x planned visit\n"
        "margin tuned on calibration engines\nvs. conformal lower bound")
    arrow(ax, 2.2, 3.45, 2.6, 3.45)
    arrow(ax, 4.8, 3.45, 5.2, 3.45)
    arrow(ax, 7.4, 3.45, 7.8, 3.45)
    # Point predictions feed both evaluation and the margin policy, and conformal intervals
    # feed both coverage/width evaluation and the lower-bound policies (pipeline._evaluate_seed).
    arrow(ax, 5.5, 2.5, 5.5, 1.67)
    arrow(ax, 6.9, 2.5, 6.9, 1.67)
    arrow(ax, 8.1, 2.5, 5.75, 1.67)
    arrow(ax, 8.85, 2.5, 8.85, 1.67)
    fig.tight_layout()
    fig.savefig(FIG / "architecture.png", dpi=DPI)
    plt.close(fig)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.tick_params(labelsize=8)


def coverage_width(payload):
    """Same data as results/coverage_width.png, sized to stay readable in print."""
    subs = list(payload["subsets"])
    methods = ["QR-LightGBM (uncalibrated)", "CQR-LightGBM", "SC-LightGBM", "SC-LSTM"]
    labels = ["Raw quantiles", "CQR, LightGBM", "SC, LightGBM", "SC, LSTM"]
    colors = ["#9ca3af", BLUE, "#60a5fa", "#d97706"]
    alpha = payload["config"]["alpha"]
    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.25))
    width = 0.8 / len(methods)
    for i, (m, lab, c) in enumerate(zip(methods, labels, colors, strict=True)):
        cov = [payload["subsets"][s]["intervals"][m]["coverage_mean"] for s in subs]
        wid = [payload["subsets"][s]["intervals"][m]["width_mean"] for s in subs]
        xs = [j + i * width - 0.4 + width / 2 for j in range(len(subs))]
        axes[0].bar(xs, cov, width, color=c, label=lab)
        axes[1].bar(xs, wid, width, color=c, label=lab)
    axes[0].axhline(1 - alpha, color="#b91c1c", lw=1, ls="--")
    axes[0].set_ylim(0.5, 1.0)
    axes[0].set_ylabel("Empirical coverage", fontsize=8.5)
    axes[1].set_ylabel("Mean width (cycles)", fontsize=8.5)
    for ax in axes:
        ax.set_xticks(range(len(subs)), subs, fontsize=8)
        _style(ax)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.legend(handles, labs, fontsize=7.8, frameon=False, loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.9), pad=0.3)
    fig.savefig(FIG / "coverage_width.png", dpi=DPI)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    architecture()
    metrics = json.loads((RES / "metrics.json").read_text(encoding="utf-8"))
    coverage_width(metrics)
    # These two need per-engine arrays that metrics.json does not store, so they are copied
    # from the run's own output.
    for name in ("intervals_FD001.png", "cost_vs_margin.png"):
        shutil.copy(RES / name, FIG / name)
