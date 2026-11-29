#!/usr/bin/env python3
"""
Aggregate the experiments reported in the manuscript. The main table compares KL with Renyi (alpha = 1.1)
for the multi-view and concatenated votes under the held-out certification protocol.

Sources: multi-view KL / Renyi and concatenation KL from the main grid (results-paper-main, PTB split by patient);
concatenation Renyi only from the new runs learned with the Renyi penalty (results-plan-xp/concat), never from the
alpha-1.1 folders of the main grid (their concatenation rows are KL copies).

Aggregation: complete cells only (the four learners present for the cell and the bound); per seed, mean over
configurations within a task, then the same weight for every task; mean and standard deviation over the ten seeds.

    python experiments/analyze_plan_xp.py --root <main repo> main
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_ablations as A  # noqa: E402

TASKS10 = ['Multiple-Features_4vs9', 'Multiple-Features_1vs7', 'Multiple-Features_5vs6', 'Fashion-MNIST-MV_4vs6',
           'Fashion-MNIST-MV_5vs9', 'Fashion-MNIST-MV_0vs2', 'EMNIST-Letters-MV_13vs14', 'Mushrooms_evsp',
           'PTB-XL+_13vsrest', 'NUS-WIDE-OBJECT_mult']
FLOWERS = 'NUS-WIDE-OBJECT_flowers'
MAIN_BOUNDS = ["PBkl_inv", "TND_inv", "Cbound", "C_TND"]
BOUND_LABEL = {"PBkl_inv": "PBkl_inv", "TND_inv": "TND_inv", "Cbound": "C-bound", "C_TND": "C_TND"}
KEY = ["File", "Config", "s", "Seed", "Bound_name"]


def fr(x, d=3):
    if pd.isna(x):
        return "–"
    x = 0. if round(x, d) == 0 else x          # no "-0,000"
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


def load_plan(root, exp):
    """Rows of one plan experiment; results-plan-xp-early holds re-certifications run ahead of the queue."""
    frames = []
    files = [f for sub in ("results-plan-xp", "results-plan-xp-early")
             for f in glob.glob(os.path.join(root, sub, exp, "s_labeled-*", "*", "*.csv"))]
    for f in files:
        d = pd.read_csv(f)
        d["s"] = (d.Labeled_fraction * 100).round().astype(int)
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    d = pd.concat(frames, ignore_index=True)
    dedup = [c for c in ("File", "Config", "s", "Seed", "View", "Bound_name", "alpha", "alpha_learn", "Variant", "Strategy",
                         "View_perturbed", "sigma", "n_trees", "delta_learn", "delta_eval") if c in d]
    return d.drop_duplicates(dedup, keep="last")


def learners(root, tasks):
    main, _ = A.main_grid(root)
    main = main[main.File.isin(tasks)].rename(columns={"s_labeled": "s"})
    mv = main[(main.View == "Multiview") & main.alpha.isin([1.0, 1.1])]
    out = {("Multiview", "KL"): mv[mv.alpha == 1.0], ("Multiview", "Rényi"): mv[mv.alpha == 1.1],
           ("Concatenated", "KL"): main[(main.View == "Concatenated") & (main.alpha == 1.0)]}
    concat = load_plan(root, "concat")
    concat = concat[concat.File.isin(tasks)] if len(concat) else concat
    out[("Concatenated", "Rényi")] = concat[np.isclose(concat.alpha, 1.1)] if len(concat) else concat
    parts = {}
    for k, v in out.items():
        if len(v):
            cols = KEY + ["Bound", "Risk"] + (["Bound_alpha_1"] if "Bound_alpha_1" in v else [])
            parts[k] = v[cols].drop_duplicates(KEY, keep="last").set_index(KEY)
    # KL certificate of the Renyi-learned multi-view weights: stored by the current runner (Bound_alpha_1), or
    # recomputed by the re-certification of the stored posteriors (runs of the earlier runner)
    if ("Multiview", "Rényi") in parts:
        rv = load_plan(root, "reeval")
        mvr = parts[("Multiview", "Rényi")]
        if "Bound_alpha_1" not in mvr:
            mvr["Bound_alpha_1"] = np.nan
        if len(rv):
            rv = rv[(rv.View == "Multiview") & np.isclose(rv.alpha_learn, 1.1)].drop_duplicates(KEY, keep="last").set_index(KEY)
            fill = rv["Bound_a1_d0.05"].reindex(mvr.index)
            mvr["Bound_alpha_1"] = mvr["Bound_alpha_1"].fillna(fill)
    return parts, concat, main


def decomposition(parts, cells):
    """Renyi - KL = [B_Renyi(w_R) - B_KL(w_R)] (penalty at fixed weights, >= 0) + [B_KL(w_R) - B_KL(w_KL)] (other solution)."""
    rows = []
    for s in (10, 50):
        for b in MAIN_BOUNDS:
            k = cells[(cells.get_level_values("s") == s) & (cells.get_level_values("Bound_name") == b)]
            for lr in ("Multiview", "Concatenated"):
                re, kl = parts[(lr, "Rényi")].loc[k], parts[(lr, "KL")].loc[k]
                ok = re["Bound_alpha_1"].notna() if "Bound_alpha_1" in re else pd.Series(False, index=re.index)
                re, kl = re[ok], kl[ok.values]
                if not len(re):
                    continue
                # same pairs and the same task weighting for the three means (total = penalty + re-learning, pair by pair)
                tot, pen, sol = re.Bound - kl.Bound, re.Bound - re.Bound_alpha_1, re.Bound_alpha_1 - kl.Bound
                (mt, st, _), (mp, sp, _), (ms, ss, _) = (seed_task_mean(x.droplevel(["s", "Bound_name"])) for x in (tot, pen, sol))
                rows.append({"Étiquetées": f"{s} %", "Méthode": BOUND_LABEL[b], "Vote": "multi-vue" if lr == "Multiview" else "concaténation",
                             "B_R(w_R) − B_K(w_K)": f"{fr(mt, 4)} ± {fr(st, 4)}",
                             "B_R(w_R) − B_K(w_R)": f"{fr(mp, 4)} ± {fr(sp, 4)}",
                             "B_K(w_R) − B_K(w_K)": f"{fr(ms, 4)} ± {fr(ss, 4)}",
                             "B_K(w_R) < B_K(w_K)": f"{(sol < -1e-4).mean():.0%}",
                             "Paires": f"{len(re)} sur {len(k)}"})
    return rows


def complete_cells(parts, bounds):
    keys = None
    for v in parts.values():
        idx = v.index[v.index.get_level_values("Bound_name").isin(bounds)]
        keys = idx if keys is None else keys.intersection(idx)
    return keys


def seed_task_mean(series):
    """mean over configurations within (task, seed), then equal task weight per seed; mean and sd over seeds."""
    per_seed = series.groupby(level=["File", "Seed"]).mean().groupby(level="Seed").mean()
    return per_seed.mean(), per_seed.std(ddof=1), len(per_seed)


def main_table(root, tasks, title):
    parts, concat, main = learners(root, tasks)
    lines = [f"### {title}", ""]
    if len(parts) < 4:
        return lines + ["_Concaténation Rényi pas encore disponible._", ""], None
    cells = complete_cells(parts, MAIN_BOUNDS)
    rows, diffs = [], []
    for s in (10, 50):
        for b in MAIN_BOUNDS:
            k = cells[(cells.get_level_values("s") == s) & (cells.get_level_values("Bound_name") == b)]
            n_tasks = k.get_level_values("File").nunique()
            for div in ("KL", "Rényi"):
                vals = {}
                for lr in ("Multiview", "Concatenated"):
                    d = parts[(lr, div)].loc[k]
                    for c in ("Risk", "Bound"):
                        m, sd, _ = seed_task_mean(d[c].droplevel(["s", "Bound_name"]))
                        vals[(lr, c)] = (m, sd)
                rows.append({"Étiquetées": f"{s} %", "Méthode": BOUND_LABEL[b], "Divergence": div,
                             "Multi-vue risque": f"{fr(vals[('Multiview', 'Risk')][0])} ± {fr(vals[('Multiview', 'Risk')][1])}",
                             "Multi-vue borne": f"{fr(vals[('Multiview', 'Bound')][0])} ± {fr(vals[('Multiview', 'Bound')][1])}",
                             "Concaténation risque": f"{fr(vals[('Concatenated', 'Risk')][0])} ± {fr(vals[('Concatenated', 'Risk')][1])}",
                             "Concaténation borne": f"{fr(vals[('Concatenated', 'Bound')][0])} ± {fr(vals[('Concatenated', 'Bound')][1])}",
                             "Paires complètes": f"{len(k)} ({n_tasks} tâches)"})
            for lr in ("Multiview", "Concatenated"):
                kl, re = parts[(lr, "KL")].loc[k], parts[(lr, "Rényi")].loc[k]
                dB, dR = re.Bound - kl.Bound, re.Risk - kl.Risk
                mB, sdB, _ = seed_task_mean(dB.droplevel(["s", "Bound_name"]))
                mR, sdR, _ = seed_task_mean(dR.droplevel(["s", "Bound_name"]))
                diffs.append({"Étiquetées": f"{s} %", "Méthode": BOUND_LABEL[b], "Vote": "multi-vue" if lr == "Multiview" else "concaténation",
                              "Δ borne (Rényi − KL)": f"{fr(mB, 4)} ± {fr(sdB, 4)}",
                              "Rényi plus lâche": f"{(dB > 1e-4).mean():.0%}", "Rényi plus serrée": f"{(dB < -1e-4).mean():.0%}",
                              "Δ risque (Rényi − KL)": f"{fr(mR, 4)} ± {fr(sdR, 4)}",
                              "risque plus haut": f"{(dR > 1e-9).mean():.0%}", "risque plus bas": f"{(dR < -1e-9).mean():.0%}",
                              "Paires": len(k)})
    lines += [pd.DataFrame(rows).to_markdown(index=False), "",
              "Écarts appariés Rényi − KL, sur les mêmes cellules :", "",
              pd.DataFrame(diffs).to_markdown(index=False), ""]
    dec = decomposition(parts, cells)
    return lines, (parts, concat, main, cells, dec)


DECOMPOSITION_TEXT = [
    "On note w_K et w_R les poids appris avec la pénalité KL et avec la pénalité de Rényi (α = 1,1), et B_K, B_R la même "
    "borne évaluée avec chacune des deux pénalités. Pour chaque paire :", "",
    "B_R(w_R) − B_K(w_K) = [B_R(w_R) − B_K(w_R)] + [B_K(w_R) − B_K(w_K)]", "",
    "- Le premier terme est l'effet de la pénalité à poids fixés. Il est positif par la théorie, car la pénalité de Rényi "
    "majore la pénalité KL.",
    "- Le second terme est l'effet du réapprentissage, évalué en KL. Il est proche de zéro quand les deux votes appris obtiennent "
    "presque la même borne lorsqu'ils sont évalués en KL. Des poids différents peuvent donner des valeurs de borne très proches.",
    "- Les trois moyennes portent sur exactement les mêmes paires, avec la même pondération par tâche. La colonne "
    "« B_K(w_R) < B_K(w_K) » donne la part des paires où les poids appris avec Rényi obtiennent une borne KL plus basse, de plus "
    "de 1e-4, que les poids issus de l'optimisation KL : une meilleure valeur KL était alors accessible.", ""]


def checks(root, ctx):
    parts, concat, main, cells, _ = ctx
    lines = ["### Contrôles", ""]
    # concatenation KL: new runs (alpha = 1) vs main grid
    c1 = concat[np.isclose(concat.alpha, 1.0)].drop_duplicates(KEY, keep="last").set_index(KEY)
    ref = parts[("Concatenated", "KL")]
    j = c1[["Bound", "Risk"]].join(ref, rsuffix="_ref", how="inner")
    jm = j[j.index.get_level_values("Bound_name").isin(MAIN_BOUNDS)]
    lines.append(f"- **Concaténation KL** : les nouveaux runs à α = 1 et la grille principale coïncident sur {len(jm)} cellules des quatre bornes "
                 f"(écart maximal {np.abs(jm.Bound - jm.Bound_ref).max():.1e} sur la borne, {np.abs(jm.Risk - jm.Risk_ref).max():.1e} sur le risque ; "
                 f"{len(j)} cellules toutes bornes confondues, écart maximal {np.abs(j.Bound - j.Bound_ref).max():.1e}).")
    # multi-view: stored posteriors re-certified
    rv = load_plan(root, "reeval")
    if len(rv):
        rv = rv[(rv.View == "Multiview") & rv.alpha_learn.isin([1.0, 1.1]) & rv.Bound_name.isin(MAIN_BOUNDS)]
        # cells of the earlier runner (no Bound_alpha_* columns); the current runner wrote the others
        kl = parts[("Multiview", "KL")].loc[cells]
        old = kl.index[kl["Bound_alpha_1"].isna()] if "Bound_alpha_1" in kl else kl.index
        mv_cells = old.droplevel("Bound_name").unique()
        done = rv.set_index(["File", "Config", "s", "Seed"]).index.unique()
        covered = mv_cells.isin(done).sum()
        rvc = rv[rv.set_index(["File", "Config", "s", "Seed"]).index.isin(mv_cells)]
        lines.append(f"- **Multi-vue, KL et Rényi, cellules de l'ancien runner** : postérieurs sauvegardés recertifiés par le code actuel "
                     f"pour {covered} cellules sur {len(mv_cells)} ({len(rvc)} certificats des quatre bornes) ; écart maximal avec le "
                     f"certificat sauvegardé {rvc.Repro_abs_diff.max():.1e}. Les autres cellules (PTB par patient, « flowers ») "
                     f"viennent du runner actuel.")
        missing = sorted(set(mv_cells[~mv_cells.isin(done)].get_level_values("File")))
        if missing:
            lines.append(f"  Pas encore recertifiées : {', '.join(missing)}.")
    else:
        lines.append("- **Multi-vue** : recertification en cours.")
    # learning penalty of the new Renyi concatenation
    c11 = concat[np.isclose(concat.alpha, 1.1) & concat.Bound_name.isin(MAIN_BOUNDS)]
    lines.append(f"- **Concaténation Rényi** : {len(c11)} runs appris avec la pénalité de Rényi (α = 1,1), certifiés avec la même pénalité.")
    return lines + [""]


WEIGHT_BOUNDS = ["PBkl_inv", "TND_inv", "C_TND"]
VARIANT_LABEL = {"A": ("non", "non"), "B": ("oui", "non"), "C": ("non", "oui"), "D": ("oui", "oui")}
COMPARISONS = [("B", "A", "ρ seul (B − A)"), ("C", "A", "Q_v seul (C − A)"), ("D", "C", "ρ en plus de Q_v (D − C)"),
               ("D", "B", "Q_v en plus de ρ (D − B)"), ("D", "A", "ρ et Q_v (D − A)")]


def pm(series, d):
    m, sd, _ = seed_task_mean(series)
    return f"{fr(m, d)} ± {fr(sd, d)}"


def weights_section(root, tasks, title, diffs=True):
    """Ablation A/B/C/D: rho and Q_v frozen at uniform or learned; every solution certified by the same formula."""
    w = load_plan(root, "weights")
    w = w[w.File.isin(tasks)]
    lines = [f"### {title}", ""]
    levels, comps = [], []
    for s in (10, 50):
        for b in WEIGHT_BOUNDS:
            k = w[(w.s == s) & (w.Bound_name == b)].set_index(["File", "Config", "Seed", "Variant"])[["Bound", "Risk"]].unstack("Variant")
            k = k.dropna()                                           # complete cells: the four variants present
            n_tasks = k.index.get_level_values("File").nunique()
            for v in "ABCD":
                levels.append({"Étiquetées": f"{s} %", "Méthode": BOUND_LABEL[b], "Variante": v,
                               "ρ appris": VARIANT_LABEL[v][0], "Q_v appris": VARIANT_LABEL[v][1],
                               "Risque": pm(k[("Risk", v)], 3), "Borne": pm(k[("Bound", v)], 3),
                               "Paires complètes": f"{len(k)} ({n_tasks} tâches)"})
            for a, ref, label in COMPARISONS:
                dB, dR = k[("Bound", a)] - k[("Bound", ref)], k[("Risk", a)] - k[("Risk", ref)]
                comps.append({"Étiquetées": f"{s} %", "Méthode": BOUND_LABEL[b], "Comparaison": label,
                              "Δ borne": pm(dB, 4), "borne plus basse": f"{(dB < -1e-4).mean():.0%}",
                              "borne plus haute": f"{(dB > 1e-4).mean():.0%}",
                              "Δ risque": pm(dR, 4), "risque plus bas": f"{(dR < -1e-9).mean():.0%}",
                              "risque plus haut": f"{(dR > 1e-9).mean():.0%}", "Paires": len(k)})
    lines += [pd.DataFrame(levels).to_markdown(index=False), ""]
    if diffs:
        lines += ["Écarts appariés entre variantes, sur les mêmes cellules :", "", pd.DataFrame(comps).to_markdown(index=False), ""]
    return lines


def weights_checks(root):
    w = load_plan(root, "weights")
    main, _ = A.main_grid(root)
    main = main.rename(columns={"s_labeled": "s"})
    mv = main[(main.View == "Multiview") & (main.alpha == 1.0)].drop_duplicates(KEY, keep="last").set_index(KEY)
    d = w[w.Variant == "D"].set_index(KEY)
    j = d[["Bound", "Risk"]].join(mv[["Bound", "Risk"]], rsuffix="_m", how="inner")
    a = w[w.Variant == "A"].groupby(["File", "Config", "s", "Seed"]).Risk.nunique()
    return [f"- **Variante D** : recalculée dans le même job, elle reproduit la grille principale (multi-vue, KL) sur {len(j)} cellules "
            f"(écart maximal {(j.Bound - j.Bound_m).abs().max():.1e} sur la borne, {(j.Risk - j.Risk_m).abs().max():.1e} sur le risque).",
            f"- **Variante A** : les poids uniformes donnent le même vote pour les trois bornes ; le risque est identique dans "
            f"{(a == 1).mean():.0%} des {len(a)} cellules. Seul le certificat change d'une borne à l'autre.", ""]


VIEW_NAME = {1: "1 (fou)", 2: "2 (fac)", 3: "3 (kar)", 4: "4 (pix)", 5: "5 (zer)", 6: "6 (mor)"}


def noise_section(root):
    """Degraded view (MFeat 4 vs 9, depth 3, TND_inv): frozen clean weights vs rho re-learned vs rho and Q_v re-learned."""
    n = load_plan(root, "noise")
    lines = []
    idx = ["s", "Seed"]
    clean = n[n.Strategy == "clean"].set_index(idx)
    pert = n[n.View_perturbed > 0]

    def wide(col):
        return pert.pivot_table(index=idx + ["View_perturbed", "sigma"], columns="Strategy", values=col)

    risk, bound, rho = wide("Risk"), wide("Bound"), wide("rho_v")
    rho0 = pert[pert.Strategy == "frozen"].set_index(idx + ["View_perturbed", "sigma"]).rho0_v
    alone = pert[pert.Strategy == "frozen"].set_index(idx + ["View_perturbed", "sigma"]).View_alone_risk
    base = clean.Risk.reindex(risk.index.droplevel(["View_perturbed", "sigma"])).values

    def ms(x):
        return f"{fr(x.mean(), 4)} ± {fr(x.std(ddof=1), 4)}"

    def row(s, v, sig):
        sel = (risk.index.get_level_values("s") == s) & (risk.index.get_level_values("View_perturbed") == v) & \
              (risk.index.get_level_values("sigma") == sig)
        r, b, c = risk[sel], bound[sel], base[sel]
        deg = r.frozen - c
        gr, gb = r.frozen - r.adapt_rho, r.frozen - r.adapt_both
        share = (lambda g: f"{g.mean() / deg.mean():.0%}".replace("-", "−") if deg.mean() > 0.002 else "–")
        return {"Étiquetées": f"{s} %", "Vue perturbée": VIEW_NAME[v], "σ": fr(sig, 2),
                "Risque propre": fr(c.mean()), "Figé − propre": ms(deg),
                "ρ réappris − figé": ms(r.adapt_rho - r.frozen), "ρ et Q_v réappris − figé": ms(r.adapt_both - r.frozen),
                "Récupéré par ρ seul": share(gr), "Récupéré par ρ et Q_v": share(gb),
                "ρ_v propre → réappris": f"{fr(rho0[sel].mean())} → {fr(rho[sel].adapt_rho.mean())}",
                "Risque de la vue seule": fr(alone[sel].mean()),
                "Borne figée": fr(b.frozen.mean()), "Borne ρ et Q_v": fr(b.adapt_both.mean()), "Graines": len(r)}

    views = sorted(pert.View_perturbed.unique())
    top = [row(s, v, 2.0) for s in (10, 50) for v in views]
    lines += ["#### Chaque vue perturbée à σ = 2", "", pd.DataFrame(top).to_markdown(index=False), ""]
    # views whose frozen degradation at sigma = 2 exceeds 0.005 in at least one fraction
    hit = [v for v in views if any(float(r["Figé − propre"].split(" ± ")[0].replace(",", ".").replace("−", "-")) > 0.005
                                   for r in top if r["Vue perturbée"] == VIEW_NAME[v])]
    sig = [x for x in sorted(pert.sigma.unique()) if x > 0]
    by_sigma = [row(s, v, x) for v in hit for s in (10, 50) for x in sig]
    lines += [f"#### Intensité du bruit, vues dont le vote figé perd plus de 0,005 à σ = 2 ({', '.join(VIEW_NAME[v] for v in hit)})", "",
              pd.DataFrame(by_sigma).drop(columns=["Risque propre"]).to_markdown(index=False), ""]
    # clean controls: the same extra budget without noise
    ctl = []
    for s in (10, 50):
        c = n[n.s == s].pivot_table(index="Seed", columns="Strategy", values=["Risk", "Bound"])
        for strat, label in (("adapt_rho_clean_control", "ρ réappris"), ("adapt_both_clean_control", "ρ et Q_v réappris")):
            ctl.append({"Étiquetées": f"{s} %", "Contrôle sans bruit": label,
                        "Δ risque (contrôle − propre)": ms(c[("Risk", strat)] - c[("Risk", "clean")]),
                        "Δ borne (contrôle − propre)": ms(c[("Bound", strat)] - c[("Bound", "clean")]), "Graines": len(c)})
    lines += ["#### Contrôle propre : le même budget de mises à jour, sans bruit", "", pd.DataFrame(ctl).to_markdown(index=False), ""]
    full = [row(s, v, x) for s in (10, 50) for v in views for x in sig]
    return lines, pd.DataFrame(full)


TASKS9 = [t for t in TASKS10 if not t.startswith("PTB")]
PARAM_FILES = ['Multiple-Features_4vs9', 'Fashion-MNIST-MV_4vs6', 'Mushrooms_evsp']     # reduced scope (weak_learner)
FRACTIONS = (5, 10, 20, 30, 40, 50)
VOTES = (("Multiview", "multi-vue"), ("Concatenated", "concaténation"))
CELL = ["File", "Config", "Seed"]


def mean_st(series):
    return seed_task_mean(series)[0]


def br(d):
    """'bound / risk' of one set of cells (seed and task weighting as everywhere)."""
    return f"{fr(mean_st(d.Bound))} / {fr(mean_st(d.Risk))}"


def split_grid(root):
    main, _ = A.main_grid(root)
    return main.rename(columns={"s_labeled": "s"})


def oob_table(root, tasks, main):
    """Multi-view, alpha = 1: certification split (main grid) vs out-of-bag, same task / configuration / fraction / seed."""
    oob = A.load_variant(root, "barrier", "all", protocol="oob").rename(columns={"s_labeled": "s"})
    k = ["File", "Config", "s", "Seed", "Bound_name"]

    def mv(d):
        d = d[(d.alpha == 1.0) & d.File.isin(tasks) & (d.View == "Multiview") & d.Bound_name.isin(MAIN_BOUNDS)]
        return d.drop_duplicates(k, keep="last").set_index(k)[["Bound", "Risk", "n_g", "n_e"]]
    j = mv(main).join(mv(oob), rsuffix="_oob", how="inner")
    rows = []
    for s in (10, 50):
        for b in MAIN_BOUNDS:
            x = j[(j.index.get_level_values("s") == s) & (j.index.get_level_values("Bound_name") == b)].droplevel(["s", "Bound_name"])
            if not len(x):
                continue
            d = x.Bound_oob - x.Bound
            nt = x.index.get_level_values('File').nunique()
            rows.append({"Étiquetées": f"{s} %", "Méthode": BOUND_LABEL[b],
                         "Borne, éch. séparé": pm(x.Bound, 3), "Borne, OOB": pm(x.Bound_oob, 3),
                         "Δ borne (OOB − séparé)": pm(d, 4), "OOB plus basse": f"{(d < -1e-4).mean():.0%}",
                         "OOB plus haute": f"{(d > 1e-4).mean():.0%}",
                         "Risque, éch. séparé": pm(x.Risk, 3), "Risque, OOB": pm(x.Risk_oob, 3),
                         "n_g séparé / OOB": f"{x.n_g.mean():.0f} / {x.n_g_oob.mean():.0f}",
                         "n_e séparé / OOB": f"{x.n_e.mean():.0f} / {x.n_e_oob.mean():.0f}",
                         "Paires": f"{len(x)} ({nt} tâche{'s' if nt > 1 else ''})"})
    return pd.DataFrame(rows)


def oob_section(root):
    main = split_grid(root)
    flowers9 = [t for t in TASKS9 if not t.startswith("NUS")] + [FLOWERS]
    return ["### Neuf tâches binaires, sans PTB (NUS « birds »)", "", oob_table(root, TASKS9, main).to_markdown(index=False), "",
            "### Sensibilité : NUS « flowers » à la place de « birds »", "", oob_table(root, flowers9, main).to_markdown(index=False), "",
            "### PTB, à titre descriptif (hors synthèse)", "", oob_table(root, ["PTB-XL+_13vsrest"], main).to_markdown(index=False), ""]


def fraction_tables(main, tasks):
    m = main[(main.alpha == 1.0) & main.File.isin(tasks) & main.Bound_name.isin(MAIN_BOUNDS)]
    levels, gaps, npairs = [], [], set()
    for b in MAIN_BOUNDS:
        rows = {v: {"Méthode": BOUND_LABEL[b], "Vote": lab} for v, lab in VOTES}
        gb, gr = {"Méthode": BOUND_LABEL[b], "Écart": "borne"}, {"Méthode": BOUND_LABEL[b], "Écart": "risque"}
        for s in FRACTIONS:
            parts = {v: m[(m.View == v) & (m.Bound_name == b) & (m.s == s)].drop_duplicates(CELL, keep="last").set_index(CELL)
                     for v, _ in VOTES}
            idx = parts["Multiview"].index.intersection(parts["Concatenated"].index)
            npairs.add(len(idx))
            for v, _ in VOTES:
                rows[v][f"{s} %"] = br(parts[v].loc[idx])
            mv, cc = parts["Multiview"].loc[idx], parts["Concatenated"].loc[idx]
            dB, dR = mv.Bound - cc.Bound, mv.Risk - cc.Risk
            gb[f"{s} %"] = f"{fr(mean_st(dB), 4)} ({(dB < -1e-4).mean():.0%})"
            gr[f"{s} %"] = f"{fr(mean_st(dR), 4)} ({(dR < -1e-9).mean():.0%})"
        levels += [rows["Multiview"], rows["Concatenated"]]
        gaps += [gb, gr]
    return pd.DataFrame(levels), pd.DataFrame(gaps), npairs


def trees_table(root):
    t = load_plan(root, "trees")
    rows = []
    for s in (10, 50):
        for b in WEIGHT_BOUNDS:
            for v, lab in VOTES:
                row = {"Étiquetées": f"{s} %", "Méthode": BOUND_LABEL[b], "Vote": lab}
                for n in (25, 50, 100, 200):
                    d = t[(t.View == v) & (t.Bound_name == b) & (t.s == s) & (t.n_trees == n)].set_index(CELL)
                    row[f"{n} arbres"] = br(d)
                tm = t[(t.View == v) & (t.Bound_name == b) & (t.s == s)].groupby("n_trees").Optim_seconds.mean()
                row["Temps d'optimisation, 25 → 200 arbres"] = f"{fr(tm[25], 1)} s → {fr(tm[200], 1)} s"
                row["Paires"] = len(d)
                rows.append(row)
    return pd.DataFrame(rows)


def cert_share_table(root, main):
    frames = []
    for cf in ("0.25", "0.75"):
        base = os.path.join(root, A.MAIN, "barrier", f"cert-{cf}_iter-1000_paired", "PBkl_inv-TND_inv-C_TND")
        for f in glob.glob(os.path.join(base, "s_labeled-*", "alpha-*", "*", "*.csv")):
            rel = os.path.relpath(f, base).split(os.sep)
            d = pd.read_csv(f, sep=" ")
            d["File"], d["Config"], d["s"], d["cf"] = rel[3].replace("_10runs.csv", ""), rel[2], int(rel[0].split("-")[1]), float(cf)
            frames.append(d)
    ref = main[(main.alpha == 1.0) & main.File.isin(PARAM_FILES) & (main.Config == "weak_learner")].assign(cf=.5)
    c = pd.concat([ref] + frames, ignore_index=True)
    rows = []
    for s in (10, 50):
        for b in WEIGHT_BOUNDS:
            for v, lab in VOTES:
                row = {"Étiquetées": f"{s} %", "Méthode": BOUND_LABEL[b], "Vote": lab}
                ng = []
                for cf in (.25, .5, .75):
                    d = c[(c.View == v) & (c.Bound_name == b) & (c.s == s) & (c.cf == cf)].drop_duplicates(CELL, keep="last").set_index(CELL)
                    row[f"Certification {cf * 100:.0f} %"] = br(d)
                    ng.append(f"{d.n_g.mean():.0f}")
                row["n_g (25 / 50 / 75 %)"] = " / ".join(ng)
                row["Paires"] = len(d)
                rows.append(row)
    return pd.DataFrame(rows)


def delta_table(root):
    d = load_plan(root, "delta")
    rows = []
    for s in (10, 50):
        for b in WEIGHT_BOUNDS:
            x = d[(d.s == s) & (d.Bound_name == b)]

            def get(dl, de):
                return x[np.isclose(x.delta_learn, dl) & np.isclose(x.delta_eval, de)].set_index(CELL)
            r05 = get(.05, .05)
            row = {"Étiquetées": f"{s} %", "Méthode": BOUND_LABEL[b], "δ = 0,05 (référence)": fr(mean_st(r05.Bound), 4)}
            for dl in (.01, .1):
                fixed, relearned = get(.05, dl), get(dl, dl)
                gain = relearned.Bound - fixed.Bound.reindex(relearned.index)
                row[f"δ = {fr(dl, 2)}, poids de référence"] = fr(mean_st(fixed.Bound), 4)
                row[f"δ = {fr(dl, 2)}, poids réappris"] = fr(mean_st(relearned.Bound), 4)
                row[f"réappris − référence (δ = {fr(dl, 2)})"] = f"{fr(mean_st(gain), 4)} (max {fr(gain.abs().max(), 4)})"
                row[f"Δ risque (δ = {fr(dl, 2)})"] = fr(mean_st(relearned.Risk - r05.Risk.reindex(relearned.index)), 4)
            row["Paires"] = len(r05)
            rows.append(row)
    return pd.DataFrame(rows)


ORDERS = [("1", "KL"), ("1.1", "α = 1,1"), ("2", "α = 2")]


def recert_tables(root, tasks):
    """Stored posteriors re-certified with alpha 1 / 1.1 / 2 and delta 0.01 / 0.05 / 0.10 (no re-optimisation)."""
    r = load_plan(root, "reeval")
    cols = [f"Bound_a{a}_d{d}" for a, _ in ORDERS for d in ("0.01", "0.05", "0.1")]
    for c in cols:
        r[c] = pd.to_numeric(r[c], errors="coerce")
    a_ok = (r["Bound_a1_d0.05"] <= r["Bound_a1.1_d0.05"] + 1e-9) & (r["Bound_a1.1_d0.05"] <= r["Bound_a2_d0.05"] + 1e-9)
    d_ok = pd.concat([(r[f"Bound_a{a}_d0.1"] <= r[f"Bound_a{a}_d0.05"] + 1e-9) & (r[f"Bound_a{a}_d0.05"] <= r[f"Bound_a{a}_d0.01"] + 1e-9)
                      for a, _ in ORDERS], axis=1).all(axis=1)
    facts = {"n": len(r), "alpha_monotone": a_ok.mean(), "delta_monotone": d_ok.mean(), "repro": r.Repro_abs_diff.max(),
             "tasks": r.File.nunique()}
    x = r[r.File.isin(tasks) & r.Bound_name.isin(MAIN_BOUNDS)]
    fixed, learned = [], []
    for s in (10, 50):
        for b in MAIN_BOUNDS:
            for v, lab in VOTES:
                k = x[(x.View == v) & (x.s == s) & (x.Bound_name == b) & np.isclose(x.alpha_learn, 1.0)].drop_duplicates(CELL, keep="last").set_index(CELL)
                if not len(k):
                    continue
                row = {"Étiquetées": f"{s} %", "Méthode": BOUND_LABEL[b], "Vote": lab}
                for a, name in ORDERS:
                    row[f"{name}, δ = 0,05"] = fr(mean_st(k[f"Bound_a{a}_d0.05"]), 4)
                for dl, name in (("0.01", "0,01"), ("0.1", "0,10")):
                    row[f"KL, δ = {name}"] = fr(mean_st(k[f"Bound_a1_d{dl}"]), 4)
                row["Paires"] = len(k)
                fixed.append(row)
            # multi-view weights learned with each order, each certified with its own order (delta = 0.05)
            k = x[(x.View == "Multiview") & (x.s == s) & (x.Bound_name == b)]
            w = {a: k[np.isclose(k.alpha_learn, float(a))].drop_duplicates(CELL, keep="last").set_index(CELL)[f"Bound_a{a}_d0.05"]
                 for a, _ in ORDERS}
            idx = w["1"].index.intersection(w["1.1"].index).intersection(w["2"].index)
            row = {"Étiquetées": f"{s} %", "Méthode": BOUND_LABEL[b]}
            for a, name in ORDERS:
                row[f"appris et certifié avec {name}"] = fr(mean_st(w[a].loc[idx]), 4)
            d2 = w["2"].loc[idx] - w["1"].loc[idx]
            row["α = 2 − KL"] = f"{fr(mean_st(d2), 4)} ({(d2 > 1e-4).mean():.0%} plus haute)"
            row["Paires"] = len(idx)
            learned.append(row)
    return pd.DataFrame(fixed), pd.DataFrame(learned), facts


def params_section(root):
    main = split_grid(root)
    lv, gaps, npairs = fraction_tables(main, TASKS10)
    fixed, learned, facts = recert_tables(root, TASKS10)
    return ["### Fraction étiquetée", "",
            f"Borne / risque de test ; dix tâches (NUS « birds »), trois configurations d'arbres, dix graines, α = 1 ; "
            f"{', '.join(str(n) for n in sorted(npairs))} paires multi-vue / concaténation par fraction et par méthode.", "",
            lv.to_markdown(index=False), "",
            "Écart apparié multi-vue − concaténation (part des paires où le multi-vue est plus bas) :", "",
            gaps.to_markdown(index=False), "",
            "### Nombre d'arbres", "",
            "Forêts de 200 arbres par vue, préfixes emboîtés de 25, 50, 100 et 200 arbres (prior uniforme sur le préfixe) ; "
            "MFeat 4 contre 9, Fashion 4 contre 6 et Mushrooms, profondeur 3 (weak_learner), dix graines. Borne / risque :", "",
            trees_table(root).to_markdown(index=False), "",
            "### Part de la certification", "",
            "Part des données étiquetées réservée à la certification (le reste entraîne les arbres) ; mêmes trois tâches, "
            "weak_learner, dix graines ; 50 % = grille principale. Borne / risque :", "",
            cert_share_table(root, main).to_markdown(index=False), "",
            "### Niveau de confiance δ", "",
            "Poids appris à δ = 0,05 puis certifiés à δ = 0,01 et 0,10, et poids réappris au δ de la certification "
            "(δ/3 par statistique dans tous les cas) ; multi-vue, mêmes trois tâches :", "",
            delta_table(root).to_markdown(index=False), "",
            "### Ordre de la divergence et δ à poids fixés", "",
            f"Postérieurs de la grille principale recertifiés sans réoptimisation avec α = 1, 1,1 et 2 et δ = 0,01, 0,05 et 0,10 "
            "(" + f"{facts['n']:,}".replace(",", " ") + f" postérieurs, {facts['tasks']} tâches). " +
            f"La borne croît avec α dans {facts['alpha_monotone'] * 100:.0f} % des cas et "
            f"décroît quand δ augmente dans {facts['delta_monotone'] * 100:.0f} % des cas ; le certificat recalculé reproduit le certificat "
            f"sauvegardé à {facts['repro']:.0e} près. Poids appris avec KL, dix tâches :".replace("e-0", "e-"), "",
            fixed.to_markdown(index=False), "",
            "Poids multi-vue appris avec chaque ordre et certifiés avec le même ordre (δ = 0,05) :", "",
            learned.to_markdown(index=False), ""]


COMPLEMENTS = [("Sans l'échantillon non étiqueté", "TND_DIS-TND_DIS_inv-DIS-DIS_inv-Cbound_no_unlabeled", 1000),
               ("C_TND avec la contrainte e ≤ 1/4 pendant l'apprentissage", "C_TND_ctnd-e-quarter", 1000),
               ("3 000 mises à jour au lieu de 1 000", "all", 3000),
               ("Sans weight decay", "all_wd-0", 1000)]


def complements_section(root):
    """Variants of the previous campaign (multi-view, alpha = 1), paired with the main grid; variant - reference."""
    main = split_grid(root)
    k = ["File", "Config", "s", "Seed", "Bound_name"]
    ref = main[(main.alpha == 1.0) & (main.View == "Multiview")].drop_duplicates(k, keep="last").set_index(k)[["Bound", "Risk"]]
    rows = []
    for label, sub, iters in COMPLEMENTS:
        v = A.load_variant(root, "barrier", sub, iters).rename(columns={"s_labeled": "s"})
        v = v[(v.alpha == 1.0) & (v.View == "Multiview") & v.File.isin(TASKS10)].drop_duplicates(k, keep="last").set_index(k)[["Bound", "Risk"]]
        j = v.join(ref, rsuffix="_ref", how="inner")
        for (s, b), x in j.groupby(level=["s", "Bound_name"]):
            if label.startswith("3 000") or label.startswith("Sans weight"):
                if b not in MAIN_BOUNDS:
                    continue
            x = x.droplevel(["s", "Bound_name"])
            dB, dR = x.Bound - x.Bound_ref, x.Risk - x.Risk_ref
            rows.append({"Variante": label, "Étiquetées": f"{s} %", "Méthode": BOUND_LABEL.get(b, b),
                         "Δ borne (variante − référence)": pm(dB, 4), "borne plus basse": f"{(dB < -1e-4).mean():.0%}",
                         "borne plus haute": f"{(dB > 1e-4).mean():.0%}", "Δ risque": pm(dR, 4),
                         "Paires": f"{len(x)} ({x.index.get_level_values('File').nunique()} tâches)"})
    # disagreement relation d <= 2(sqrt(e) - e) in TND_DIS(_inv): without - with, same forest and samples (binary tasks)
    rel = []
    for f in glob.glob(os.path.join(root, "results-paper-pairs*", "**", "TND_DIS-TND_DIS_inv_a1.0-1.1", "seed-*.csv"), recursive=True):
        d = pd.read_csv(f)
        d["Split"] = "patient" if "pairs-patient" in f else "row"
        rel.append(d)
    if rel:
        d = pd.concat(rel, ignore_index=True)
        d = d[(d.Dataset != "corel") & np.isclose(d.alpha, 1.0)]
        d["File"] = d.Dataset + "_" + d.Task.astype(str)
        d["s"] = (d.Labeled_fraction * 100).round().astype(int)
        # PTB: keep the patient split, as in the main grid
        d = d[~(d.Dataset.eq("ptb") & d.Split.eq("row"))]
        kk = ["File", "Config", "s", "Seed", "Bound_name"]
        w = d[d.Disagreement_relation == True].drop_duplicates(kk, keep="last").set_index(kk)   # noqa: E712
        wo = d[d.Disagreement_relation == False].drop_duplicates(kk, keep="last").set_index(kk)  # noqa: E712
        j = wo[["Bound", "Risk"]].join(w[["Bound", "Risk"]], rsuffix="_ref", how="inner")
        for (s, b), x in j.groupby(level=["s", "Bound_name"]):
            x = x.droplevel(["s", "Bound_name"])
            dB, dR = x.Bound - x.Bound_ref, x.Risk - x.Risk_ref
            rows.append({"Variante": "TND_DIS sans la pénalité de relation d ≤ 2(√e − e)", "Étiquetées": f"{s} %", "Méthode": b,
                         "Δ borne (variante − référence)": pm(dB, 4), "borne plus basse": f"{(dB < -1e-4).mean():.0%}",
                         "borne plus haute": f"{(dB > 1e-4).mean():.0%}", "Δ risque": pm(dR, 4),
                         "Paires": f"{len(x)} ({x.index.get_level_values('File').nunique()} tâches)"})
    return ["Référence : grille principale (multi-vue, α = 1, 1 000 mises à jour, weight decay, échantillon non étiqueté, "
            "C_TND sans contrainte, pénalité de relation pour TND_DIS). Écarts appariés variante − référence, même pondération "
            "par tâche et par graine que les autres tableaux :", "", pd.DataFrame(rows).to_markdown(index=False), ""]


def emit(lines, out):
    text = "\n".join(lines)
    if out:
        open(out, "w", encoding="utf-8").write(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("section", choices=["main", "weights", "noise", "oob", "params", "complements"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.section == "oob":
        return emit(oob_section(args.root), args.out)
    if args.section == "params":
        return emit(params_section(args.root), args.out)
    if args.section == "complements":
        return emit(complements_section(args.root), args.out)
    if args.section == "weights":
        lines = weights_section(args.root, TASKS10, "Dix tâches binaires du rapport (NUS « birds »)")
        lines += ["### Contrôles de l'ablation", ""] + weights_checks(args.root)
        flowers = [t for t in TASKS10 if not t.startswith("NUS")] + [FLOWERS]
        lines += weights_section(args.root, flowers, "Sensibilité : NUS « flowers » à la place de « birds »", diffs=False)
        return emit(lines, args.out)
    if args.section == "noise":
        lines, full = noise_section(args.root)
        lines += ["#### Toutes les vues et toutes les intensités", "", full.drop(columns=["Risque propre"]).to_markdown(index=False), ""]
        return emit(lines, args.out)
    lines, ctx = main_table(args.root, TASKS10, "Dix tâches binaires du rapport (NUS « birds »)")
    if ctx is not None:
        lines += ["## Annexe", "", "### Décomposition de l'écart de borne Rényi − KL", ""] + DECOMPOSITION_TEXT
        if ctx[4]:
            lines += [pd.DataFrame(ctx[4]).to_markdown(index=False), ""]
        lines += checks(args.root, ctx)
    flowers = [t for t in TASKS10 if not t.startswith("NUS")] + [FLOWERS]
    fl, _ = main_table(args.root, flowers, "Sensibilité : NUS « flowers » à la place de « birds »")
    lines += fl
    text = "\n".join(lines)
    if args.out:
        open(args.out, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
