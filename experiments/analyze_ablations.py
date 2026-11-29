#!/usr/bin/env python3
"""
Summarize the ablation experiments for the paper protocol.
Every comparison is paired (same task, tree configuration, labeled fraction, seed, bound and learner) unless
stated; differences are 'variant - reference'. Reads the result folders under --root, writes <out>/report.md
and the paired tables as CSV.

    python experiments/analyze_ablations.py --root <repo with results-paper-*> --out <dir>
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

KEY = ["File", "Config", "s_labeled", "alpha", "Run", "Bound_name", "View"]
MAIN = "results-paper-main/paper"


def load_variant(root, method, sub, iters=1000, protocol="split"):
    """All CSVs of one run_experiments variant folder (paper protocol)."""
    base = os.path.join(root, MAIN, method, f"cert-0.5_iter-{iters}_paired" if protocol == "split" else f"oob_iter-{iters}_paired")
    dirs = [os.path.join(base, s) for s in ([sub] if isinstance(sub, str) else sub)]
    frames = []
    for d in dirs:
        for f in glob.glob(os.path.join(d, "s_labeled-*", "alpha-*", "*", "*.csv")):
            rel = os.path.relpath(f, d).split(os.sep)
            df = pd.read_csv(f, sep=" ")
            df["File"] = rel[3].replace("_10runs.csv", "")
            df["Config"] = rel[2]
            df["s_labeled"] = int(rel[0].split("-")[1])
            df["alpha_dir"] = float(rel[1].split("-")[1])
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["alpha"] = df["alpha_dir"]
    return df


def main_grid(root):
    """Load the fixed-barrier grid and the earlier ECG-level PTB runs.

    The main grid keeps only patient-level PTB splits. The historical ECG-level
    runs are returned separately for the split ablation.
    """
    base = os.path.join(root, MAIN, "barrier", "cert-0.5_iter-1000_paired")
    long = [os.path.basename(p) for p in glob.glob(os.path.join(base, "Uniform_*"))]
    df = load_variant(root, "barrier", long + ["all"])
    if df.empty:
        return df, df
    ptb = df["File"].str.startswith("PTB-XL+_13vsrest") & ~df["File"].str.contains("balanced")
    split_unit = df["Split_unit"] if "Split_unit" in df else pd.Series(np.nan, index=df.index)
    ecg = df[ptb & split_unit.isna()]
    main = pd.concat([df[~ptb], df[ptb & split_unit.eq("group")]], ignore_index=True)
    main = main.drop_duplicates(KEY, keep="last")
    return main, ecg


def paired(ref, var, cols=("Bound", "Risk"), on=KEY):
    m = ref.merge(var, on=list(on), suffixes=("_ref", "_var"))
    for c in cols:
        m[f"d_{c}"] = m[f"{c}_var"] - m[f"{c}_ref"]
    return m


def summary(m, by, cols=("Bound", "Risk")):
    agg = {}
    for c in cols:
        agg[f"ref_{c}"] = (f"{c}_ref", "mean")
        agg[f"var_{c}"] = (f"{c}_var", "mean")
        agg[f"d_{c}"] = (f"d_{c}", "mean")
    agg["better"] = ("d_Bound", lambda x: float((x < -1e-4).mean()))
    agg["worse"] = ("d_Bound", lambda x: float((x > 1e-4).mean()))
    agg["n"] = ("d_Bound", "size")
    return m.groupby(by).agg(**agg).round(4)


def md(df):
    return df.to_markdown() if len(df) else "_no results yet_"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    R = args.root
    L = ["# Ablations of the paper protocol (one section per item of the review)", "",
         "Paired comparisons: same task, tree configuration, labeled fraction, seed, bound and learner; "
         "`d_*` = variant - reference; `better`/`worse` = share of pairs whose certificate changes by more than 1e-4. "
         "Certificates are capped at 1.", ""]
    main, ecg = main_grid(R)
    mv = main[main["View"] == "Multiview"] if len(main) else main
    L += [f"Main grid (fixed barrier): {len(main)} rows, {main['File'].nunique() if len(main) else 0} tasks.", ""]

    # 0. paper protocol vs out-of-bag re-run vs historical results (different splits and trees: means per cell)
    def legacy_results(folder):
        frames = []
        for f in glob.glob(os.path.join(R, folder, "s_labeled-*", "alpha-*", "*", "*_10runs.csv")):
            rel = os.path.relpath(f, os.path.join(R, folder)).split(os.sep)
            d = pd.read_csv(f, sep=" ")
            d["File"], d["Config"] = rel[3].replace("_10runs.csv", ""), rel[2]
            d["s_labeled"], d["alpha"] = int(rel[0].split("-")[1]), float(rel[1].split("-")[1])
            frames.append(d)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(main):
        cell = ["File", "Config", "s_labeled", "alpha", "Bound_name", "View"]
        new_ = main.groupby(cell)[["Bound", "Risk"]].mean()
        tabs = {"paper": new_}
        for name, folder in [("OOB", "results-fix"), ("historical", "results")]:
            d = legacy_results(folder)
            if len(d):
                d["Bound"] = pd.to_numeric(d["Bound"], errors="coerce")
                d["Risk"] = pd.to_numeric(d["Risk"], errors="coerce")
                tabs[name] = d.groupby(cell)[["Bound", "Risk"]].mean()
        joined = pd.concat(tabs, axis=1, join="inner")
        joined.columns = [f"{a}_{b}" for a, b in joined.columns]
        mvj = joined.xs("Multiview", level="View")
        cols = [c for c in ["historical_Bound", "OOB_Bound", "paper_Bound", "historical_Risk", "OOB_Risk", "paper_Risk"] if c in mvj]
        L += ["## 0. Paper certificates vs the out-of-bag re-run vs the historical results", "",
              "Multi-view, mean over the cells present in the three runs (task, configuration, labeled fraction, alpha). "
              "Splits and voters differ between the protocols, so these are levels, not paired differences.", "",
              md(mvj.groupby(level="Bound_name")[cols].mean().round(4)), "",
              "By labeled fraction:", "", md(mvj.groupby(level="s_labeled")[cols].mean().round(4)), "",
              f"Paper protocol: share of runs with the test risk of the vote above its certificate: "
              f"{float((main['Risk'] > main['Bound'] + 1e-12).mean()):.4f}; share of trivial certificates (= 1): "
              f"{float((main['Bound'] >= 1 - 1e-12).mean()):.4f}.", ""]

    # two protocols with the paper certificates
    oobp = load_variant(R, "barrier", "all", protocol="oob")
    if len(oobp) and len(main):
        m = paired(main, oobp)
        L += ["## Two protocols, same paper certificates: certification split (reference) vs out-of-bag (variant)", "",
              "Same seeds, test, labeled and unlabeled sets; voters fitted on half of the labeled data (split) or on all of "
              "it (out-of-bag); certificates on the other half or on the out-of-bag samples.", "",
              md(summary(m[m["View"] == "Multiview"], "Bound_name")), "",
              "By labeled fraction (multi-view, all bounds):", "",
              md(summary(m[m["View"] == "Multiview"], "s_labeled")), "",
              "Sample sizes (multi-view, mean): split n_g / n_e vs out-of-bag n_g / n_e:", "",
              md(m[m["View"] == "Multiview"].groupby(["File", "s_labeled"])[["n_g_ref", "n_e_ref", "n_g_var", "n_e_var"]].mean().round(0)), ""]

    # C1 Renyi vs KL
    L += ["## C1. Renyi orders never beat KL", "",
          "Learning with alpha = 1.1 vs alpha = 1 (multi-view, same forests and seeds):", ""]
    if len(mv):
        a1 = mv[mv["alpha"] == 1.0].drop(columns="alpha")
        a11 = mv[mv["alpha"] == 1.1].drop(columns="alpha")
        m = paired(a1, a11, on=[k for k in KEY if k != "alpha"])
        L += [md(summary(m, "Bound_name")), ""]
    ext = load_variant(R, "barrier_growing", "all")
    if len(ext) and "Bound_alpha_1" in ext:
        e = ext[ext["View"] == "Multiview"]
        t = e.groupby("Bound_name")[["Bound_alpha_1", "Bound_alpha_1.1", "Bound_alpha_2"]].mean().round(4)
        t["share alpha=1.1 < KL"] = e.groupby("Bound_name").apply(lambda g: float((g["Bound_alpha_1.1"] < g["Bound_alpha_1"] - 1e-12).mean()))
        L += ["Same posterior certified with the three orders (growing-barrier runs):", "", md(t), ""]

    # C2 attribution
    L += ["## C2. Where do the differences with the historical results come from?", ""]
    att = []
    for f in glob.glob(os.path.join(R, "results-paper-attribution", "trees-*", "*.csv")):
        att.append(pd.read_csv(f))
    if att:
        a = pd.concat(att, ignore_index=True)
        k = ["Dataset", "Task", "Config", "Labeled_fraction", "Tree_features", "Seed", "Bound_name"]
        p = a.pivot_table(index=k, columns=["Posterior", "Formula"], values="Bound")
        r = a.groupby(k + ["Posterior"]).Risk.first().unstack()
        t = pd.DataFrame({
            "legacy code (L,legacy)": p[("legacy", "legacy")], "paper code (P,paper)": p[("paper", "paper")],
            "formula effect P: paper-legacy": p[("paper", "paper")] - p[("paper", "legacy")],
            "optimiser effect (paper formula) P-L": p[("paper", "paper")] - p[("legacy", "paper")],
            "optimiser effect (legacy formula) P-L": p[("paper", "legacy")] - p[("legacy", "legacy")],
            "total P,paper - L,legacy": p[("paper", "paper")] - p[("legacy", "legacy")],
            "test risk P-L": r["paper"] - r["legacy"]})
        L += ["Same protocol and forest; the bound code changes (L = posterior learned by the historical optimiser, "
              "P = by the paper optimiser; each certified with both formulas). Means over tasks, configurations, "
              "fractions and seeds:", "",
              md(t.groupby(level=["Tree_features", "Bound_name"]).mean().round(4)), ""]
    if len(main):
        sq = load_variant(R, "barrier", "all_trees-sqrt")
        if len(sq):
            m = paired(main[main["alpha"] == 1.0], sq)
            L += ["Trees: sqrt(d) features per split vs the configured fraction (fixed barrier, alpha = 1; the forests differ):", "",
                  md(summary(m[m["View"] == "Multiview"], "Bound_name")), ""]
    for name, sub, label in [("no-unlabeled", "TND_DIS-TND_DIS_inv-DIS-DIS_inv-Cbound_no_unlabeled", "without the unlabeled sample"),
                             ("ctnd-quarter", "C_TND_ctnd-e-quarter", "C_TND with the historical training constraint U_e <= 1/4")]:
        v = load_variant(R, "barrier", sub)
        if len(v) and len(main):
            m = paired(main, v)
            L += [f"{label} (multi-view):", "", md(summary(m[m["View"] == "Multiview"], "Bound_name")), ""]

    # C3 PTB patients
    L += ["## C3. PTB: ECG-level vs patient-level splits", ""]
    if len(ecg) and len(main):
        pat = main[main["File"] == "PTB-XL+_13vsrest"]
        m = paired(ecg, pat)
        L += ["Reference: ECG-level split. Variant: patient-level split. Both runs use the same seeds.", "",
              md(summary(m[m["View"] == "Multiview"], ["Bound_name"])), ""]
    for sub, file, label in [("all", "PTB-XL+_13vsrest-balanced", "classes balanced"), ("all_impute-all", "PTB-XL+_13vsrest", "imputation on all rows")]:
        v = load_variant(R, "barrier", sub)
        v = v[v["File"] == file] if len(v) else v
        if len(v) and len(main):
            ref = main[main["File"] == "PTB-XL+_13vsrest"].copy()
            v = v.assign(File="PTB-XL+_13vsrest")
            m = paired(ref, v)
            L += [f"PTB, {label} vs main (patient split):", "", md(summary(m[m["View"] == "Multiview"], "Bound_name")), ""]

    # point 1 budget
    L += ["## 1. Confidence budget", ""]
    if len(ext) and "Bound_union_learners" in ext:
        e = ext[ext["View"] == "Multiview"]
        L += ["Same posterior: delta/3 per statistic (published), per-bound budget, union over the V+2 learners:", "",
              md(e.groupby("Bound_name")[["Bound", "Bound_per_bound_budget", "Bound_union_learners"]].mean().round(4)), ""]

    # point 2 barrier
    L += ["## 2. Fixed vs increasing barrier", ""]
    if len(ext) and len(main):
        m = paired(main[main["alpha"] == 1.0], ext)
        L += [md(summary(m[m["View"] == "Multiview"], "Bound_name")), "",
              "C_TND by configuration and fraction:", "",
              md(summary(m[(m["View"] == "Multiview") & (m["Bound_name"] == "C_TND")], ["Config", "s_labeled"])), ""]

    # point 3 NUS
    L += ["## 3. NUS-WIDE concepts (degenerate 'birds' task?)", ""]
    nus = main[main["File"].str.startswith("NUS-WIDE-OBJECT")] if len(main) else main
    if len(nus):
        rows = []
        for f, g in nus[(nus["View"] == "Multiview")].groupby("File"):
            rows.append(dict(task=f, bound_PBkl_inv=g[g.Bound_name == "PBkl_inv"].Bound.mean(),
                             bound_TND_DIS_inv=g[g.Bound_name == "TND_DIS_inv"].Bound.mean(),
                             risk_uniform=g[g.Bound_name == "Uniform"].Risk.mean(),
                             risk_best=g.groupby("Bound_name").Risk.mean().min()))
        L += ["Multi-view test risk compared with the constant classifier (risk = prevalence of the minority class; "
              "balanced tasks: 0.5):", "", md(pd.DataFrame(rows).set_index("task").round(4)), ""]

    # point 4 multiclass + relation ablation
    L += ["## 4. Multiclass and the disagreement-relation penalty", ""]
    mc = main[main["File"].str.endswith("_mult") & ~main["File"].str.startswith("NUS")] if len(main) else main
    if len(mc):
        g = mc[mc["View"] == "Multiview"]
        t = g.groupby(["File", "Config", "s_labeled"]).agg(trivial=("Bound", lambda x: float((x >= 1 - 1e-12).mean())),
                                                           best_bound=("Bound", "min"), risk=("Risk", "mean")).round(4)
        L += ["Multiclass tasks (multi-view):", "", md(t), ""]
    rel = []
    for f in glob.glob(os.path.join(R, "results-paper-pairs*", "**", "TND_DIS-TND_DIS_inv_a1.0-1.1", "seed-*.csv"), recursive=True):
        d = pd.read_csv(f)
        d["Split"] = "patient" if "pairs-patient" in f else "row"
        rel.append(d)
    if rel:
        d = pd.concat(rel, ignore_index=True)
        k = ["Dataset", "Task", "Config", "Labeled_fraction", "Seed", "Bound_name", "alpha", "Split"]
        w = d[d.Disagreement_relation == True].set_index(k)
        wo = d[d.Disagreement_relation == False].set_index(k)
        diff = pd.DataFrame({"d_Bound": wo.Bound - w.Bound, "d_Risk": wo.Risk - w.Risk, "with_bound": w.Bound}).dropna()
        diff["binary"] = ~diff.index.get_level_values("Dataset").isin(["corel"])
        L += ["TND_DIS(_inv) without - with the penalty d <= 2(sqrt(e) - e) (same forest and samples):", "",
              md(diff.groupby(["binary", "Bound_name"]).agg(d_Bound=("d_Bound", "mean"), d_Risk=("d_Risk", "mean"),
                                                           better_bound=("d_Bound", lambda x: float((x < -1e-4).mean())),
                                                           n=("d_Bound", "size")).round(4)), ""]

    # point 5 multiview vs baselines
    L += ["## 5. Multi-view vs single views and concatenation", ""]
    if len(main):
        b = main[main["alpha"] == 1.0]
        piv = b.pivot_table(index=["File", "Config", "s_labeled", "Run", "Bound_name"], columns="View", values="Bound")
        views = [c for c in piv.columns if c.startswith("View")]
        t = pd.DataFrame({"multiview": piv["Multiview"], "concatenated": piv["Concatenated"],
                          "best single view": piv[views].min(axis=1)})
        t["MV <= concat"] = (t["multiview"] <= t["concatenated"] + 1e-12)
        t["MV <= best view"] = (t["multiview"] <= t["best single view"] + 1e-12)
        L += [md(t.groupby(level="Bound_name").mean().round(4)), ""]

    # point 8 optimiser
    L += ["## 8. Optimiser: iterations, weight decay, last vs best iterate", ""]
    for method, sub, iters, label in [("barrier", "all", 3000, "3000 instead of 1000 updates"),
                                      ("barrier", "all_wd-0", 1000, "no weight decay")]:
        v = load_variant(R, method, sub, iters)
        if len(v) and len(main):
            m = paired(main[main["alpha"] == 1.0], v)
            L += [f"{label} (multi-view):", "", md(summary(m[m["View"] == "Multiview"], "Bound_name")), ""]
    if len(ext) and "Bound_best_iterate" in ext:
        e = ext[ext["View"] == "Multiview"]
        L += ["Best iterate vs reported last iterate (growing-barrier runs, multi-view):", "",
              md((e.groupby("Bound_name")["Bound_best_iterate"].mean() - e.groupby("Bound_name")["Bound"].mean()).round(5).to_frame("best - last")), ""]

    # Renyi order 2 learning
    a2 = load_variant(R, "barrier", "all")
    a2 = a2[a2["alpha"] == 2.0] if len(a2) else a2
    if len(a2) and len(main):
        m = paired(main[main["alpha"] == 1.0].drop(columns="alpha"), a2.drop(columns="alpha"), on=[k for k in KEY if k != "alpha"])
        L += ["## Renyi order 2 used for learning vs KL", "", md(summary(m[m["View"] == "Multiview"], "Bound_name")), ""]

    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
