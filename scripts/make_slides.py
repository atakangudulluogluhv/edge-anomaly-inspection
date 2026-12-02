"""Four one-chart slides (PDF) from the result files: python scripts/make_slides.py OUT.pdf"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from anomaly.config import load_config  # noqa: E402
from evaluate_tabular import prepare  # noqa: E402

INK, SOFT, GRID, BLUE, GREY, RED = "#0b0b0b", "#52514e", "#e1e0d9", "#2a78d6", "#a5a49c", "#d03b3b"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 17, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def slide(title, source):
    fig = plt.figure(figsize=(13.33, 7.5))
    fig.text(0.06, 0.9, title, fontsize=34, weight="bold", va="center")
    fig.text(0.06, 0.035, source, fontsize=11, color=SOFT)
    return fig


def bars(fig, labels, values, colors):
    ax = fig.add_axes([0.25, 0.16, 0.6, 0.6])
    ax.barh(labels[::-1], values[::-1], color=colors[::-1], height=0.5)
    for i, v in enumerate(values[::-1]):
        ax.text(v + max(values) * 0.015, i, f"{v:.0%}", va="center", fontsize=30, weight="bold")
    ax.set_xlim(0, max(values) * 1.15)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=24, labelcolor=INK)
    return ax


def main() -> None:
    out = Path(sys.argv[1])
    head = (REPO / "edge/m5stick/src/model_data.h").read_text(encoding="utf8")

    def arr(n):
        t = re.search(rf"{n}\[\d+\] = \{{(.*?)\}};", head, re.S).group(1)
        return np.array([float(v.strip().rstrip("f")) if "NAN" not in v else np.nan for v in t.split(",")])

    def num(n):
        return float(re.search(rf"float {n} = ([^;]+)f;", head).group(1))

    K = 20
    Z = np.nan_to_num((arr("STREAM").reshape(-1, K) - arr("MEDIAN")) / arr("SCALE"))
    ids, band = arr("MEAS_ID").astype(int), arr("LIMIT") * num("THR_LIMITS")
    ref = pd.read_csv(REPO / "edge/m5stick/reference.csv")
    _, pre, Zc, _ = prepare(load_config(None))
    fit = Zc["fit"][:, [int(np.where(pre.keep == i)[0][0]) for i in ids]]

    with PdfPages(out) as pdf:
        u, j, k = 40, 15, 6                          # unit 41 on the device: broken relation
        fig = slide("Each value is fine. Together they are not.",
                    "SECOM healthy units, robust z. The red unit is a healthy unit with an injected broken relation.")
        ax = fig.add_axes([0.1, 0.16, 0.5, 0.66])
        ax.scatter(fit[:, k], fit[:, j], s=26, color=BLUE, alpha=0.45, lw=0)
        ax.add_patch(Rectangle((-band[k], -band[j]), 2 * band[k], 2 * band[j], fill=False, ec=SOFT, lw=2, ls="--"))
        ax.scatter(Z[u, k], Z[u, j], s=320, color=RED, marker="X", ec="white", lw=1.5, zorder=3)
        m = 1.35 * max(band[k], band[j])
        ax.set(xlim=(-m, m), ylim=(-m, m), xlabel=f"measurement m{ids[k]}", ylabel=f"measurement m{ids[j]}")
        for y, c, mk, t in ((0.66, BLUE, "o", "healthy units"), (0.56, RED, "X", "this unit")):
            fig.add_artist(plt.Line2D([0.68], [y], color=c, marker=mk, ms=15, ls=""))
            fig.text(0.705, y, t, fontsize=22, va="center")
        fig.add_artist(plt.Line2D([0.665, 0.695], [0.46, 0.46], color=SOFT, lw=2, ls="--"))
        fig.text(0.705, 0.46, "limits", fontsize=22, va="center")
        pdf.savefig(fig)
        fig.savefig(out.with_name("slide1.png"), dpi=55)

        d = pd.read_csv(REPO / "results/tabular/injection.csv")
        d = d[(d.n_features == 20) & (d.kind == "corr_break")].groupby("method").detected.mean()
        fig = slide("Broken relation: detected", "Injected faults, 20 measurements, mean of 5 stations, 5% target false rejects.")
        bars(fig, ["Limits", "Mahalanobis"], [d["limits"], d["mahalanobis"]], [GREY, BLUE])
        pdf.savefig(fig)
        fig.savefig(out.with_name("slide2.png"), dpi=55)

        fig = slide("Slow drift adds up", "Real healthy units; drift injected from unit 200. Alarms before 200 follow injected single-unit faults. Dashed: limits / threshold. λ = 0.2.")
        j = int(ref.loc[200:, "where"].iloc[0])
        x = np.arange(100, 400)
        for y0, v, t, lo, hi in ((0.51, Z[100:, j], "one sensor", -4, 6), (0.13, (ref.mewma / num("THR_MEWMA")).to_numpy()[100:], "score with memory", 0, 1.1 * ref.mewma.max() / num("THR_MEWMA"))):
            ax = fig.add_axes([0.1, y0, 0.83, 0.28])
            ax.axvspan(200, 400, color="#f3f2ec", lw=0)
            for lim in ([-band[j], band[j]] if lo < 0 else [1]):
                ax.axhline(lim, color=SOFT, lw=1.5, ls="--")
            ax.plot(x, np.clip(v, lo, hi), color=BLUE, lw=2)
            if lo == 0:
                a = v > 1
                ax.scatter(x[a], np.clip(v[a], lo, hi), color=RED, s=22, zorder=3, label="alarm")
                ax.legend(frameon=False, loc="upper left", fontsize=15)
            ax.set(xlim=(100, 400), ylim=(lo, hi), yticks=[])
            ax.set_title(t, loc="left", fontsize=17, color=SOFT)
            if lo < 0:
                ax.set_xticks([])
                ax.text(203, hi * 0.8, "drift starts", fontsize=15, color=SOFT)
        ax.set_xlabel("unit")
        pdf.savefig(fig)
        fig.savefig(out.with_name("slide3.png"), dpi=55)

        c = ref[ref.truth == 0]
        fig = slide("The open problem: false alarms", f"{len(c)} demo units without an injected fault, thresholds set on older units.")
        bars(fig, ["Target", "Mahalanobis", "Limits"], [0.05, c.maha_alarm.mean(), c.limits_alarm.mean()], [SOFT, BLUE, GREY])
        pdf.savefig(fig)
        fig.savefig(out.with_name("slide4.png"), dpi=55)


if __name__ == "__main__":
    main()
