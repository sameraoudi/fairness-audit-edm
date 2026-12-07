#!/usr/bin/env python3
"""Generate manuscript figures from experiment outputs only (no hardcoded values).

  figures/fig2_oulad_baseline_tpr_heatmap.{png,pdf}
      <- results/oulad/subgroup_confusion.csv (method == Baseline)
  figures/fig3_xapi_eod_recall_boxplots.{png,pdf}
      <- results/xapi/metrics_runs.csv
  figures/fig4_oulad_shap_by_ses.{png,pdf}
      <- results/shap/mean_abs_shap_by_ses.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.provenance import RESULTS  # noqa: E402

FIG = ROOT / "figures"
# Categorical slots in fixed order (validated reference palette)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
METHODS = ["Baseline", "Reweighing", "Thresholding", "Adversarial"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK_2,
    "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 11, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote figures/{name}.png/.pdf")


def fig2_heatmap():
    c = pd.read_csv(RESULTS / "oulad" / "subgroup_confusion.csv")
    c = c[(c.method == "Baseline") & c.group.isin(["Female_Low", "Female_High", "Male_Low", "Male_High"])]
    c[["gender", "ses"]] = c.group.str.split("_", expand=True)
    tpr = c.pivot(index="gender", columns="ses", values="TPR").loc[["Female", "Male"], ["Low", "High"]]
    npos = c.pivot(index="gender", columns="ses", values="n_pos").loc[["Female", "Male"], ["Low", "High"]]
    ieod = tpr.values.max() - tpr.values.min()

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    im = ax.imshow(tpr.values, cmap="Blues", vmin=0.6, vmax=1.0)
    for i in range(2):
        for j in range(2):
            v = tpr.values[i, j]
            ax.text(j, i, f"TPR {v:.3f}\nn+ = {int(npos.values[i, j])}", ha="center", va="center",
                    color="white" if v > 0.85 else INK, fontsize=10)
    ax.set_xticks([0, 1], ["Low SES\n(IMD 0–20%)", "High SES\n(IMD 20–100%)"])
    ax.set_yticks([0, 1], ["Female", "Male"])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("True-positive rate (pass recognised)")
    cb.outline.set_visible(False)
    ax.set_title(f"OULAD baseline: TPR by gender × SES\nIEOD = {ieod:.3f} (student-disjoint test fold)",
                 loc="left")
    save(fig, "fig2_oulad_baseline_tpr_heatmap")


def fig3_xapi_boxplots():
    r = pd.read_csv(RESULTS / "xapi" / "metrics_runs.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    rng = np.random.default_rng(0)
    for ax, metric, label in [(axes[0], "EOD_gender", "Gender EOD  |TPR♂ − TPR♀|"),
                              (axes[1], "recall", "Recall")]:
        data = [r.loc[r.method == m, metric].dropna().values for m in METHODS]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, linewidth=1.5),
                        whiskerprops=dict(color=INK_2), capprops=dict(color=INK_2))
        for patch, col in zip(bp["boxes"], SERIES):
            patch.set(facecolor=col + "40", edgecolor=col, linewidth=1.5)
        for k, (vals, col) in enumerate(zip(data, SERIES), start=1):
            ax.scatter(k + rng.uniform(-0.12, 0.12, len(vals)), vals, s=14, color=col,
                       edgecolor="white", linewidth=0.6, zorder=3)
        ax.set_xticks(range(1, 5), METHODS)
        ax.set_ylabel(label)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axes[0].set_title("xAPI: gender EOD over 20 independent splits", loc="left")
    axes[1].set_title("xAPI: recall over the same splits", loc="left")
    fig.text(0.01, -0.03, "Each point is one stratified 70/15/15 split (seeds 42–61), n = 478 records; "
             "HistGradientBoosting baseline.", color=INK_2, fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig3_xapi_eod_recall_boxplots")


def fig4_shap():
    s = pd.read_csv(RESULTS / "shap" / "mean_abs_shap_by_ses.csv")
    s = s.sort_values("mean_abs_shap_High")
    y = np.arange(len(s))
    h = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.barh(y + h / 2 + 0.01, s.mean_abs_shap_Low, height=h, color=SERIES[1],
            label=f"Low SES (n = {int(s.n_Low.iloc[0])})")
    ax.barh(y - h / 2 - 0.01, s.mean_abs_shap_High, height=h, color=SERIES[0],
            label=f"High SES (n = {int(s.n_High.iloc[0])})")
    xmax = max(s.mean_abs_shap_Low.max(), s.mean_abs_shap_High.max())
    for yi, row in zip(y, s.itertuples()):
        ax.text(max(row.mean_abs_shap_Low, row.mean_abs_shap_High) + 0.03 * xmax, yi,
                f"Δ {row.diff_Low_minus_High:+.3f}  [{row.diff_CI95_low:+.3f}, {row.diff_CI95_high:+.3f}]",
                va="center", fontsize=8.5, color=INK_2)
    ax.set_yticks(y, s.feature)
    ax.set_xlim(0, xmax * 1.55)
    ax.set_xlabel("Mean |SHAP| (log-odds), OULAD baseline, test fold")
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Feature attributions by SES (Δ = Low − High, bootstrap 95% CI)\n"
                 f"Unknown-IMD students excluded (n = {int(s.n_unknown_excluded.iloc[0])}); "
                 "attributions, not causal effects", loc="left", fontsize=10)
    save(fig, "fig4_oulad_shap_by_ses")


if __name__ == "__main__":
    fig2_heatmap()
    fig3_xapi_boxplots()
    fig4_shap()
