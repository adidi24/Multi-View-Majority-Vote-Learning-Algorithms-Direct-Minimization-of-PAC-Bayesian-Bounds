#!/usr/bin/env python3
"""
Compare the historical results (results/) with the re-run of branch `fix` (results-fix/).

For every new CSV, the historical CSV with the same path is loaded and both are aggregated over the
runs (mean) per (dataset, configuration, labeled fraction, alpha, bound, view). Writes in <out>/:
    summary.csv       one line per (file, bound, view): old/new mean bound, risk, Gibbs, violations
    report.md         tables used in the review (validity, bound levels, conclusions of the paper)

Usage:
    python experiments/compare_results.py --old results --new results-fix --out results-fix/comparison
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

FIRST_ORDER = {"Uniform", "PBkl", "PBkl_inv"}          # bound = 2 x (upper bound of the Gibbs risk)
SECOND_ORDER_TND = {"TND", "TND_inv"}                  # bound = 4 x (upper bound of the joint error)


def load(path):
    df = pd.read_csv(path, sep=" ")
    for c in ["Risk", "Bound", "Gibbs_Risk", "Join_Error", "Disagreement", "Bound_raw", "Test_Gibbs", "Test_Joint_Error"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="results")
    ap.add_argument("--new", default="results-fix")
    ap.add_argument("--out", default="results-fix/comparison")
    ap.add_argument("--min-runs", type=int, default=10, help="ignore (task, config, fraction, alpha) cells with fewer new runs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for new_path in sorted(glob.glob(os.path.join(args.new, "s_labeled-*", "alpha-*", "*", "*.csv"))):
        rel = os.path.relpath(new_path, args.new)
        s, a, cfg, fname = rel.split(os.sep)
        old_path = os.path.join(args.old, rel)
        new = load(new_path)
        old = load(old_path) if os.path.exists(old_path) else None
        for (b, v), g in new.groupby(["Bound_name", "View"]):
            r = {"file": fname.replace("_10runs.csv", ""), "config": cfg, "s_labeled": int(s.split("-")[1]),
                 "alpha": float(a.split("-")[1]), "bound": b, "view": v, "runs_new": g["Run"].nunique(),
                 "new_bound": g["Bound"].mean(), "new_risk": g["Risk"].mean(), "new_gibbs_oob": g["Gibbs_Risk"].mean(),
                 "new_test_gibbs": g["Test_Gibbs"].mean(), "new_test_joint": g["Test_Joint_Error"].mean(),
                 "new_risk_gt_bound": float((g["Risk"] > g["Bound"] + 1e-12).mean()),
                 "new_n_g": g["n_g"].mean(), "new_n_e": g["n_e"].mean(), "new_n_d": g["n_d"].mean(),
                 "new_trivial": float((g["Bound"] >= 1.0 - 1e-12).mean())}
            # violation of the bounded quantity itself (before the factors 2 / 4)
            if b in FIRST_ORDER:
                r["new_gibbs_violation"] = float((g["Test_Gibbs"] > g["Bound_raw"] / 2 + 1e-12).mean())
            elif b in SECOND_ORDER_TND:
                r["new_gibbs_violation"] = float((g["Test_Joint_Error"] > g["Bound_raw"] / 4 + 1e-12).mean())
            else:
                r["new_gibbs_violation"] = np.nan
            if old is not None:
                go = old[(old["Bound_name"] == b) & (old["View"] == v)]
                if len(go):
                    r.update({"runs_old": go["Run"].nunique(), "old_bound": go["Bound"].mean(), "old_risk": go["Risk"].mean(),
                              "old_gibbs_train": go["Gibbs_Risk"].mean(),
                              "old_risk_gt_bound": float((go["Risk"] > go["Bound"] + 1e-12).mean()),
                              "old_bound_gt1": float((go["Bound"] > 1 + 1e-12).mean())})
            rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    if summ.empty:
        print("no new results yet")
        return
    n_cells_all = len(summ.groupby(["file", "config", "s_labeled", "alpha"]))
    summ = summ[summ["runs_new"] >= args.min_runs].copy()
    if summ.empty:
        print("no complete cell yet")
        return

    lines = ["# Historical results vs branch `fix` (out-of-bag protocol)", ""]
    lines.append(f"{summ['file'].nunique()} tasks, {len(summ.groupby(['file','config','s_labeled','alpha']))} (task, config, labeled fraction, alpha) cells, "
                 f"runs per cell: {int(summ['runs_new'].min())}-{int(summ['runs_new'].max())} "
                 f"({n_cells_all} cells written, incomplete ones ignored).")
    lines.append("")

    # 1. validity
    lines += ["## 1. Validity", "",
              "Share of runs where the test risk of the majority vote exceeds the published bound "
              "(`old` = historical protocol, bounds computed on the training sample of the trees; "
              "`new` = out-of-bag). `Gibbs/joint viol.` (new only): the test Gibbs risk (resp. joint error) exceeds "
              "the raw upper bound it certifies (bound/2 for PB-kl, bound/4 for TND), a sharper check than `Risk > Bound`.", ""]
    v = summ.groupby("bound").agg(old_risk_gt_bound=("old_risk_gt_bound", "mean"), new_risk_gt_bound=("new_risk_gt_bound", "mean"),
                                  new_gibbs_violation=("new_gibbs_violation", "mean"), new_trivial=("new_trivial", "mean")).round(4)
    lines += [v.to_markdown(), ""]

    # 2. bound levels, by view type
    summ["view_type"] = np.where(summ["view"].str.startswith("View"), "single view (mean)", summ["view"])
    lines += ["## 2. Bound levels (mean over the cells present in both runs)", ""]
    lv = summ.dropna(subset=["old_bound"]).groupby(["bound", "view_type"]).agg(old_bound=("old_bound", "mean"), new_bound=("new_bound", "mean"),
                                                  old_risk=("old_risk", "mean"), new_risk=("new_risk", "mean")).round(3)
    lines += [lv.to_markdown(), ""]

    # 3. conclusions of the paper: multi-view vs concatenated
    lines += ["## 3. Multi-view vs concatenated view", "",
              "Share of (task, config, labeled fraction, alpha) cells where the multi-view classifier has a lower "
              "bound / lower test risk than the concatenated view.", ""]
    piv = summ.pivot_table(index=["file", "config", "s_labeled", "alpha", "bound"], columns="view",
                           values=["old_bound", "new_bound", "old_risk", "new_risk"])
    out = []
    for b in sorted(summ["bound"].unique()):
        sub = piv.xs(b, level="bound")
        def share(col):
            try:
                x = sub[(col, "Multiview")] < sub[(col, "Concatenated")]
                return round(float(x.dropna().mean()), 3)
            except KeyError:
                return np.nan
        out.append({"bound": b, "old: MV bound < concat": share("old_bound"), "new: MV bound < concat": share("new_bound"),
                    "old: MV risk < concat": share("old_risk"), "new: MV risk < concat": share("new_risk")})
    lines += [pd.DataFrame(out).set_index("bound").to_markdown(), ""]

    # 4. alpha
    if summ["alpha"].nunique() > 1:
        lines += ["## 4. KL (alpha=1) vs Renyi alpha=1.1, multi-view, new runs", "",
                  "With the correct Renyi divergence, D_1.1 >= KL: at a fixed posterior alpha=1.1 can only loosen the bound.", ""]
        lines += ["Bound(alpha=1.1) - bound(alpha=1), multi-view, mean (min, max) over cells. The two alphas use "
                  "different seeds in the historical protocol (seed = run*(i+1)*(j+1)*(k+1)), so the difference also "
                  "contains split noise.", ""]
        out = {}
        for col in ["old_bound", "new_bound"]:
            mv = summ[summ["view"] == "Multiview"].pivot_table(index=["file", "config", "s_labeled", "bound"], columns="alpha", values=col)
            if 1.0 in mv and 1.1 in mv:
                d = (mv[1.1] - mv[1.0]).groupby(level="bound")
                out[col.split("_")[0]] = d.mean().round(4).astype(str) + " (" + d.min().round(3).astype(str) + ", " + d.max().round(3).astype(str) + ")"
        if out:
            lines += [pd.DataFrame(out).to_markdown(), ""]

    # 5. sample sizes
    lines += ["## 5. Out-of-bag sample sizes (new runs, multi-view, mean)", "",
              "n_g: min over voters of the out-of-bag size (PB-kl rows); n_e: min over pairs of the intersection of the "
              "out-of-bag samples (TND rows); n_d: same intersection plus the unlabeled sample (TND_DIS rows).", ""]
    mvv = summ[summ["view"] == "Multiview"]
    parts = []
    for b, c in [("PBkl", "new_n_g"), ("TND", "new_n_e"), ("TND_DIS", "new_n_d")]:
        sub = mvv[mvv["bound"] == b]
        if len(sub):
            parts.append(sub.groupby(["file", "s_labeled"])[c].mean().round(0))
    if parts:
        lines += [pd.concat(parts, axis=1).to_markdown(), ""]

    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
