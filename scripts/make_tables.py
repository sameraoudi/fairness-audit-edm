#!/usr/bin/env python3
"""Generate manuscript tables from v2 experiment outputs.

  results/tables/table2_descriptives.{csv,md}
  results/tables/table4_interaction.{csv,md}
  results/tables/table5_mitigation.{csv,md}
  results/tables/uci_sweep_summary.{csv,md}

Every number is read from data/processed_v2/ or results/; nothing is typed in.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Print tables containing non-ASCII characters (e.g. "≥", "×") on consoles that
# default to cp1252 (Windows). No-op where stdout is already UTF-8.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.provenance import DATA_V2, RESULTS  # noqa: E402

OUT = RESULTS / "tables"
METHODS = ["Baseline", "Reweighing", "Thresholding", "Adversarial"]


def fmt(mean, sd=None, nd=3):
    if pd.isna(mean):
        return "—"
    return f"{mean:.{nd}f}" if sd is None or pd.isna(sd) else f"{mean:.{nd}f} ± {sd:.{nd}f}"


def write(df: pd.DataFrame, name: str, note: str = "") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    md = df.to_markdown(index=False)
    (OUT / f"{name}.md").write_text(md + (f"\n\n{note}\n" if note else "\n"), encoding="utf-8")
    print(f"\n## {name}\n{md}")


def table2() -> None:
    rows = []
    # OULAD
    d = DATA_V2 / "oulad"
    y = pd.read_csv(d / "y.csv")["y"]; s = pd.read_csv(d / "sensitive.csv", dtype={"gender": str})
    ids = pd.read_csv(d / "ids.csv"); X = pd.read_csv(d / "X.csv")
    rows.append({"Dataset": "OULAD", "Records": len(y), "Unique students": ids.id_student.nunique(),
                 "Pass (Y=1)": int(y.sum()), "Pass %": f"{100 * y.mean():.1f}",
                 "Features": X.shape[1], "Female %": f"{100 * (s.gender == '1').mean():.1f}",
                 "Low SES %": f"{100 * (s.ses_binary == 'Low').mean():.1f}",
                 "Unknown SES": int((s.ses_binary == "Unknown").sum()),
                 "Target": "Pass/Distinction vs Fail/Withdrawn"})
    # UCI (raw; SES shown for the mother-occupation definition)
    sys.path.insert(0, str(ROOT / "scripts"))
    from run_uci_sweep import load_raw, ses_binary  # noqa: E402
    u = load_raw()
    for thr in (10, 11, 12):
        yy = (u.G3 >= thr)
        rows.append({"Dataset": f"UCI (G3 ≥ {thr})", "Records": len(u), "Unique students": len(u),
                     "Pass (Y=1)": int(yy.sum()), "Pass %": f"{100 * yy.mean():.1f}",
                     "Features": "3 (2 without G1/G2)", "Female %": f"{100 * (u.gender == '1').mean():.1f}",
                     "Low SES %": "/".join(f"{100 * (ses_binary(u, k) == 'Low').mean():.1f}"
                                           for k in ("mother", "father", "combined")),
                     "Unknown SES": 0, "Target": f"G3 ≥ {thr}"})
    # xAPI
    d = DATA_V2 / "xapi"
    y = pd.read_csv(d / "y.csv")["y"]; s = pd.read_csv(d / "sensitive.csv", dtype={"gender": str})
    meta = json.loads((d / "feature_metadata.json").read_text(encoding="utf-8"))
    rows.append({"Dataset": "xAPI", "Records": len(y), "Unique students": f"{len(y)} (480 raw − {meta['n_duplicates_removed']} duplicates)",
                 "Pass (Y=1)": int(y.sum()), "Pass %": f"{100 * y.mean():.1f}",
                 "Features": len(meta["features"]), "Female %": f"{100 * (s.gender == '1').mean():.1f}",
                 "Low SES %": "n/a", "Unknown SES": "n/a", "Target": "Medium or High vs Low"})
    write(pd.DataFrame(rows), "table2_descriptives",
          "UCI Low SES % is given for the mother / father / combined occupation definitions.")


def table4() -> None:
    # Student-cluster-robust SEs (scripts/run_oulad_interaction_clustered.py); the
    # coefficients are identical to the independent-rows fit in interaction_test.csv.
    c = pd.read_csv(RESULTS / "oulad" / "interaction_test_clustered.csv")
    t = pd.DataFrame({
        "term": c.term, "beta": c.beta.round(3),
        "SE (clustered)": c.SE_clustered.round(3), "z (clustered)": c.z_clustered.round(2),
        "p (clustered)": c.p_clustered.round(4),
        "95% CI (clustered)": [f"[{a:.3f}, {b:.3f}]" for a, b in zip(c.CI95_low_clustered, c.CI95_high_clustered)],
        "SE (unclustered)": c.SE.round(3), "p (unclustered)": c.p.round(4),
    })
    txt = (RESULTS / "oulad" / "interaction_test.txt").read_text(encoding="utf-8").splitlines()[1]
    clus = (RESULTS / "oulad" / "interaction_test_clustered.txt").read_text(encoding="utf-8").splitlines()[2]
    write(t, "table4_interaction",
          f"OULAD baseline, student-disjoint test fold. {txt}. {clus}. Standard errors, z, p and CIs are "
          "cluster-robust by student (a student can contribute several registrations to the test fold); "
          "unclustered SE and p are shown for comparison.")


def table5() -> None:
    rows = []
    o = pd.read_csv(RESULTS / "oulad" / "metrics_runs.csv")
    for m in METHODS:
        r = o[o.method == m]
        sd = (lambda c: r[c].std()) if len(r) > 1 else (lambda c: None)
        rows.append({"Dataset": "OULAD", "Method": m, "Runs": len(r),
                     "Accuracy": fmt(r.accuracy.mean(), sd("accuracy")),
                     "Recall": fmt(r.recall.mean(), sd("recall")),
                     "EOD (gender)": fmt(r.EOD_gender.mean(), sd("EOD_gender")),
                     "IEOD (gender × SES)": fmt(r.IEOD.mean(), sd("IEOD")), "p vs baseline (EOD)": ""})
    x = pd.read_csv(RESULTS / "xapi" / "metrics_runs.csv")
    w = pd.read_csv(RESULTS / "xapi" / "wilcoxon_vs_baseline.csv")
    w = w[w.metric == "EOD_gender"].set_index("method")
    for m in METHODS:
        r = x[x.method == m]
        p = "—" if m == "Baseline" else f"p = {w.loc[m, 'p']:.3f} (Holm {w.loc[m, 'p_holm']:.3f})"
        rows.append({"Dataset": "xAPI", "Method": m, "Runs": len(r),
                     "Accuracy": fmt(r.accuracy.mean(), r.accuracy.std()),
                     "Recall": fmt(r.recall.mean(), r.recall.std()),
                     "EOD (gender)": fmt(r.EOD_gender.mean(), r.EOD_gender.std()),
                     "IEOD (gender × SES)": "n/a (no SES)", "p vs baseline (EOD)": p})
    u = pd.read_csv(RESULTS / "uci_sweep" / "runs.csv")
    for m in METHODS:
        r = u[u.method == m]
        rows.append({"Dataset": "UCI: 18 design conditions × 20 splits (360 evaluations per method)", "Method": m, "Runs": len(r),
                     "Accuracy": fmt(r.accuracy.mean(), r.accuracy.std()),
                     "Recall": fmt(r.recall.mean(), r.recall.std()),
                     "EOD (gender)": fmt(r.EOD_gender.mean(), r.EOD_gender.std()),
                     "IEOD (gender × SES)": fmt(r.IEOD.mean(), r.IEOD.std()), "p vs baseline (EOD)": ""})
    write(pd.DataFrame(rows), "table5_mitigation",
          "OULAD: student-disjoint split (seed 42); Baseline and Reweighing are single runs, "
          "Thresholding = 20 randomised-predict seeds, Adversarial = 20 retraining seeds (mean ± SD). "
          "xAPI: mean ± SD over 20 independent splits; paired Wilcoxon vs Baseline. "
          "UCI: mean ± SD over 20 splits × 18 design conditions.")


def uci_summary() -> None:
    r = pd.read_csv(RESULTS / "uci_sweep" / "runs.csv")
    rows = []
    for (thr, fs), g in r.groupby(["threshold", "features"], sort=True):
        row = {"Threshold": thr, "Features": fs}
        for m in METHODS:
            gm = g[g.method == m]
            row[f"{m} IEOD"] = fmt(gm.IEOD.mean(), gm.IEOD.std())
            row[f"{m} recall"] = fmt(gm.recall.mean(), gm.recall.std())
        rows.append(row)
    write(pd.DataFrame(rows), "uci_sweep_summary",
          "Mean ± SD over 20 splits × 3 SES definitions (60 runs per cell). "
          "Per-SES-definition values: results/uci_sweep/summary_by_condition.csv.")
    c = pd.read_csv(RESULTS / "uci_sweep" / "collapse_and_worst_recall.csv")
    zero = r[r.recall == 0].groupby("method").size().reindex(METHODS, fill_value=0)
    c["runs_with_recall_0"] = zero.values
    write(c.round(4), "uci_sweep_collapse",
          "collapses_ieod_ge_0_9 = runs with IEOD ≥ 0.9; runs_with_recall_0 = runs predicting no passes "
          "(IEOD = 0 by construction).")


if __name__ == "__main__":
    table2()
    table4()
    table5()
    uci_summary()
