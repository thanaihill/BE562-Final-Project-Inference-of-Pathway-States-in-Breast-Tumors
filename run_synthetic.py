"""Validate the whole pipeline on synthetic data with known truth.

    python run_synthetic.py            # full run (a few minutes)
    python run_synthetic.py --quick    # fewer permutations / replicates

No downloads needed. Results also saved to results/synthetic_*.csv
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pathway_bn.model import PathwayStateModel, make_model, zscore_calls, NORMAL, TUMOR
from pathway_bn.synthetic import simulate_pathway, simulate_joint, joint_from_dag
from pathway_bn.metrics import calibration, uncertain_split, cohen_kappa
from pathway_bn import structure as st

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)


def section(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def aim1_aim2(out):
    section("AIM 1/2 (synthetic): parameter recovery, state accuracy, calibration")
    # (name, simulation kwargs, model covariate?, tempering, data seed)
    scenarios = [
        ("well-specified, 25 genes", dict(n_genes=25), False, None, 100),
        ("  same, temper=auto", dict(n_genes=25), False, "auto", 100),
        ("correlated genes (r=0.3)", dict(n_genes=25, corr=0.3), False, None, 101),
        ("  same, temper=auto", dict(n_genes=25, corr=0.3), False, "auto", 101),
        ("100 genes, r=0.3", dict(n_genes=100, corr=0.3), False, None, 102),
        ("  same, temper=auto", dict(n_genes=100, corr=0.3), False, "auto", 102),
        ("heavy tails (t, df=4)", dict(n_genes=25, df=4), False, None, 103),
        ("purity effect, NOT modeled", dict(n_genes=25, cov_effect=0.5), False, None, 104),
        ("purity effect, modeled", dict(n_genes=25, cov_effect=0.5), True, None, 104),
        ("10 genes, independent", dict(n_genes=10), False, None, 105),
    ]
    # same data, DISCRETE gene model (genes binned at +/-0.75)
    scenarios += [
        ("[discrete] well-specified, 25 genes", dict(n_genes=25), False, None, 100),
        ("[discrete] correlated genes (r=0.3)", dict(n_genes=25, corr=0.3), False, None, 101),
        ("[discrete] 100 genes, r=0.3", dict(n_genes=100, corr=0.3), False, None, 102),
        ("[discrete] heavy tails (t, df=4)", dict(n_genes=25, df=4), False, None, 103),
        ("[discrete] purity effect, modeled", dict(n_genes=25, cov_effect=0.5), True, None, 104),
        ("[discrete] 10 genes, independent", dict(n_genes=10), False, None, 105),
    ]
    rows = []
    for i, (name, kw, use_cov, temper, dseed) in enumerate(scenarios):
        d = simulate_pathway(seed=dseed, **kw)
        kind = "discrete" if name.startswith("[discrete]") else "gauss"
        m = make_model(kind, use_covariate=use_cov, temper=temper).fit(
            d["Z"], d["tissue"], signs=d["signs"],
            cov=d["cov"] if use_cov else None, n_restarts=5, seed=i)
        post = m.posterior(d["Z"], d["tissue"], d["cov"] if use_cov else None)
        zc, _ = zscore_calls(d["Z"], d["signs"], d["tissue"])
        cal = calibration(post, d["states"])
        unc = uncertain_split(post, d["states"])
        rows.append({
            "scenario": name,
            "effect_r": np.corrcoef(m.effect_, d["beta"])[0, 1],
            "pi_maxerr": np.abs(m.pi_ - d["pi"]).max(),
            "acc_BN": cal["acc"],
            "acc_Z": (zc == d["states"]).mean(),
            "kappa_BN_Z": cohen_kappa(post.argmax(1), zc),
            "ECE": cal["ece"],
            "mean_conf": cal["mean_conf"],
            "frac_unc": unc["frac_uncertain"],
            "acc_unc": unc["acc_uncertain"],
            "acc_conf": unc["acc_confident"],
            "lambda": m.lambda_,
        })
    df = pd.DataFrame(rows).set_index("scenario")
    print(df.round(3).to_string())
    print("\neffect_r = correlation of each gene's learned effect with its true effect.\n"
          "[discrete] rows fit the discrete-gene model to the same simulated data.")
    print("How to read: acc_BN vs acc_Z = probabilistic vs threshold calls (truth known).\n"
          "ECE near 0 = posteriors are calibrated; mean_conf >> acc_BN = overconfident.\n"
          "frac_unc = share of samples with max posterior < 0.9; acc_unc should be lower.")
    df.to_csv(out / "synthetic_aim1_aim2.csv")

    # example fitted vs true P(State | Tissue)
    d = simulate_pathway(seed=7)
    m = PathwayStateModel().fit(d["Z"], d["tissue"], signs=d["signs"], seed=0)
    print("\nExample P(State | Tissue), well-specified (true vs fitted):")
    tab = pd.DataFrame(np.c_[d["pi"], m.pi_], index=["normal", "tumor"],
                       columns=[f"true_{s}" for s in ("down", "base", "up")]
                       + [f"fit_{s}" for s in ("down", "base", "up")])
    print(tab.round(3).to_string())


def fit_three(sim, seed=0, kind="gauss"):
    emis, models = [], []
    for k, p in enumerate(sim["pathways"]):
        m = make_model(kind, name=st.NODE_NAMES[k]).fit(
            p["Z"], sim["tissue"], signs=p["signs"], n_restarts=3, seed=seed + k)
        models.append(m)
        emis.append(m.emission_loglik(p["Z"]))
    return models, st.joint_emission(emis)



def aim3(out, n_perm, n_rep):
    section("AIM 3 (synthetic): structure recovery and rewiring test")
    dep = [[0.10, 0.30, 0.60],   # E2F | p53 down  -> mostly up
           [0.15, 0.70, 0.15],   # E2F | p53 base
           [0.50, 0.40, 0.10]]   # E2F | p53 up    -> mostly down
    ind = [[0.2, 0.6, 0.2]] * 3
    tum_m = [0.35, 0.45, 0.20]
    tum_i = [0.25, 0.45, 0.30]
    narrow, wide = [0.05, 0.90, 0.05], [0.15, 0.70, 0.15]
    scen = {
        "A rewired, normals ~all baseline":
            (joint_from_dag(narrow, [narrow] * 3, narrow), joint_from_dag(tum_m, dep, tum_i)),
        "B rewired, normals more variable":
            (joint_from_dag(wide, [wide] * 3, wide), joint_from_dag(tum_m, dep, tum_i)),
        "C null: same p53->E2F in both":
            (joint_from_dag(wide, dep, wide), joint_from_dag(tum_m, dep, tum_i)),
        "D null: independent in both":
            (joint_from_dag(wide, [wide] * 3, wide), joint_from_dag(tum_m, ind, tum_i)),
        "E null, extreme tissue shift (like real)":
            (joint_from_dag([0.02, 0.96, 0.02], [[0.02, 0.96, 0.02]] * 3, [0.02, 0.96, 0.02]),
             joint_from_dag([0.97, 0.02, 0.01], [[0.01, 0.02, 0.97]] * 3, [0.05, 0.6, 0.35])),
    }
    runs = [(i, name, Pn, Pt, "gauss") for i, (name, (Pn, Pt)) in enumerate(scen.items())]
    runs += [(i, name, Pn, Pt, "discrete") for i, (name, (Pn, Pt)) in enumerate(scen.items())
             if name[0] in "BCE"]
    rows = []
    for i, name, Pn, Pt, kind in runs:
        t0 = time.time()
        sim = simulate_joint(Pn, Pt, seed=200 + i)
        models, E = fit_three(sim, seed=10 * i, kind=kind)
        tis = sim["tissue"]
        best_t = st.search_all(E[tis == TUMOR])[0]
        best_n = st.search_all(E[tis == NORMAL])[0]
        dp_t = st.dp_search(E[tis == TUMOR])
        test = st.rewiring_test(E, tis, st.make_simulator(models), n_boot=n_perm, seed=i)
        r = {"scenario": name, "model": kind,
             "tumor_best": st.describe(best_t["parents"]),
             "tumor_w": best_t["weight"],
             "DP_agrees": st.equivalence_key(dp_t) == st.equivalence_key(best_t["parents"]),
             "normal_best": st.describe(best_n["parents"]),
             "normal_w": best_n["weight"]}
        for row in test:
            r[f"p_{row['pair']}"] = row["p_boot"]
        r["p53-E2F MI t/n"] = f"{test[0]['MI_g1']:.3f}/{test[0]['MI_g0']:.3f}"
        r["sec"] = round(time.time() - t0, 1)
        rows.append(r)
        if name.startswith("A") and kind == "gauss":
            freqA = st.edge_frequencies(E[tis == TUMOR], E[tis == NORMAL], n_rep=n_rep)
    df = pd.DataFrame(rows).set_index(["scenario", "model"])
    print(df.round(3).to_string())
    print("\nExpected: tumor_best contains p53--E2F in A-C; p_p53-E2F small in B "
          "(A has low power); p-values NOT small in C, D, E or for other pairs.")
    print(f"\nScenario A edge-selection frequencies (n_rep={n_rep}):")
    print(pd.DataFrame(freqA).round(2).to_string())
    df.to_csv(out / "synthetic_aim3.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    t0 = time.time()
    aim1_aim2(out)
    aim3(out, n_perm=30 if a.quick else 100, n_rep=10 if a.quick else 50)
    print(f"\nDone in {time.time() - t0:.0f}s. CSVs in {out}/")


if __name__ == "__main__":
    main()
