"""P(State | Tumor) and P(State | Non-tumor) for each pathway.

Reads aim2_sample_posteriors.csv from a results folder made by run_real.py and
rebuilds the fitted tissue priors exactly as the EM M-step does:
    pi[t, k] = (sum of P(state k) over samples of tissue t + 1) / (n_t + 3)
(pseudocount = 1, the model default). At convergence this equals model.pi_.

    python state_given_tissue.py                    # reads results_primary/
    python state_given_tissue.py results_starter    # any results folder

Prints the table and saves state_given_tissue.csv in the same folder.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results_primary"
path = folder / "aim2_sample_posteriors.csv"
if not path.exists():
    raise SystemExit(f"{path} not found. Run run_real.py first, or pass the results folder.")
df = pd.read_csv(path)

PATHWAYS = ["p53", "E2F", "IFNG"]
STATES = ["down", "baseline", "up"]
TISSUE = {0: "Non-tumor", 1: "Tumor"}          # tissue codes used by run_real.py
FITS = {                                        # column tag -> description
    "nref": "Gaussian, normal reference",
    "tref": "Gaussian, tumor reference",
    "dnref": "Discrete, normal reference",
    "dtref": "Discrete, tumor reference",
}
PSEUDO = 1.0

rows = []
for tag, label in FITS.items():
    if f"p53_{tag}_P_down" not in df.columns:
        continue                                # this model was not run
    for pw in PATHWAYS:
        cols = [f"{pw}_{tag}_P_{s}" for s in STATES]
        for code, tname in TISSUE.items():
            sub = df.loc[df.tissue == code, cols]
            pi = (sub.sum() + PSEUDO) / (len(sub) + 3 * PSEUDO)
            rows.append({"Fit": label, "Pathway": pw, "Tissue": tname, "n": len(sub),
                         **{f"P({s} | tissue)": round(v, 3) for s, v in zip(STATES, pi.values)}})

table = pd.DataFrame(rows)
print(table.to_string(index=False))
table.to_csv(folder / "state_given_tissue.csv", index=False)
print(f"\nSaved {folder / 'state_given_tissue.csv'}")
