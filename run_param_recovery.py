"""Aim 1: parameter recovery for the Gaussian pathway-state model.

Forward-samples data from known parameters (pi, beta, alpha, sigma), fits the
model with EM, and compares fitted values with the truth.

    python run_param_recovery.py            # 20 replicates (a few seconds)
    python run_param_recovery.py --reps 50  # more replicates

Results are printed and saved to results/aim1_param_recovery_*.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pathway_bn.model import PathwayStateModel

S_VALS = np.array([-1.0, 0.0, 1.0])
STATES = ["down", "baseline", "up"]
TISSUES = ["non-tumor", "tumor"]


def simulate(rng, n_tumor=1100, n_normal=113, n_genes=25,
             pi_normal=(0.05, 0.90, 0.05), pi_tumor=(0.30, 0.40, 0.30),
             beta_range=(0.15, 0.60), alpha_range=(0.25, 0.75),
             sigma_range=(0.8, 1.2)):
    """Forward sampling: T -> Z -> x, with x = s_k*beta + c*alpha + noise."""
    tissue = np.r_[np.zeros(n_normal, int), np.ones(n_tumor, int)]
    pi = np.array([pi_normal, pi_tumor])
    states = np.array([rng.choice(3, p=pi[t]) for t in tissue])
    c = np.r_[np.zeros(n_normal), rng.standard_normal(n_tumor)]   # centered purity
    beta = rng.uniform(*beta_range, n_genes)
    alpha = rng.uniform(*alpha_range, n_genes)
    sigma = rng.uniform(*sigma_range, n_genes)
    X = (S_VALS[states][:, None] * beta + np.outer(c, alpha)
         + rng.standard_normal((len(tissue), n_genes)) * sigma)
    return dict(X=X, tissue=tissue, states=states, c=c,
                pi=pi, beta=beta, alpha=alpha, sigma=sigma)


def summarize(true, fit):
    true, fit = np.asarray(true), np.asarray(fit)
    return dict(r=np.corrcoef(true, fit)[0, 1],
                mean_abs_err=np.mean(np.abs(fit - true)),
                mean_true=true.mean(), mean_fit=fit.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    gene_rows, pi_rows = [], []
    for rep in range(a.reps):
        rng = np.random.default_rng(a.seed + rep)
        d = simulate(rng)
        m = PathwayStateModel(use_covariate=True).fit(
            d["X"], d["tissue"], signs=np.ones(d["X"].shape[1]), cov=d["c"],
            n_restarts=5, seed=rep)
        acc = (m.posterior(d["X"], d["tissue"], d["c"]).argmax(1) == d["states"]).mean()
        for name, true, fit in (("beta", d["beta"], m.beta_),
                                ("alpha", d["alpha"], m.alpha_),
                                ("sigma", d["sigma"], m.sigma_)):
            gene_rows.append(dict(rep=rep, parameter=name, state_accuracy=acc,
                                  **summarize(true, fit)))
        for t, tname in enumerate(TISSUES):
            for k, s in enumerate(STATES):
                pi_rows.append(dict(rep=rep, tissue=tname, state=s,
                                    true=d["pi"][t, k], fitted=m.pi_[t, k]))

    g = pd.DataFrame(gene_rows)
    p = pd.DataFrame(pi_rows)
    g.to_csv(out / "aim1_param_recovery_genes.csv", index=False)
    p.to_csv(out / "aim1_param_recovery_pi.csv", index=False)

    print(f"Parameter recovery over {a.reps} replicates "
          "(1,100 tumors, 113 non-tumor, 25 genes; mean +/- SD across replicates)\n")
    gs = g.groupby("parameter", sort=False)[["r", "mean_abs_err", "mean_true", "mean_fit"]]
    print((gs.mean().round(3).astype(str) + " +/- " + gs.std().round(3).astype(str)).to_string())
    print(f"\nState accuracy: {g.state_accuracy.mean():.3f}")
    print("\nState priors pi (true vs fitted, mean across replicates)")
    ps = p.groupby(["tissue", "state"], sort=False)[["true", "fitted"]].mean().round(3)
    ps["abs_err"] = (ps.fitted - ps.true).abs().round(3)
    print(ps.to_string())
    print(f"\nSaved {out/'aim1_param_recovery_genes.csv'} and {out/'aim1_param_recovery_pi.csv'}")


if __name__ == "__main__":
    main()
