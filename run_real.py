"""Run Aims 1-3 on TCGA-BRCA.

With no arguments, input files are found automatically in a "data" folder
next to the project folder (e.g. "Comp bio project/data") or inside it.

Explicit paths:
    python run_real.py --counts TCGA-BRCA.star_counts.tsv.gz \
                       --probemap gencode.v36.annotation.gtf.gene.probemap

With validation data:
    python run_real.py --counts ... --probemap ... \
                       --mc3 mc3.v0.2.8.PUBLIC.maf.gz --labels BRCA_clinicalMatrix

Every analysis runs for two gene models of the same Bayesian network:
  gauss    - genes kept as continuous z-scores (main analysis)
  discrete - genes binned into down/baseline/up at +/- tau (robustness check)
Choose with --models gauss,discrete (default: both).

Outputs printed to the console and saved in results/.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import kruskal, spearmanr

from pathway_bn.gene_sets import load_gene_sets, remove_overlaps, PATHWAYS
from pathway_bn.preprocess import preprocess, select_core, load_covariate, read_keyed_table, lookup
from pathway_bn.model import make_model, zscore_calls, NORMAL, TUMOR, STATE_NAMES
from pathway_bn.metrics import cohen_kappa, auc_test, read_mc3
from pathway_bn import structure as st

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)

HERE = Path(__file__).resolve().parent
DATA_DIRS = [HERE / "data", HERE.parent / "data"]
DEFAULT_FILES = {
    "counts": ["TCGA-BRCA.star_counts.tsv.gz", "TCGA-BRCA.star_counts.tsv"],
    "probemap": ["gencode.v36.annotation.gtf.gene.probemap"],
    "mc3": ["mc3.v0.2.8.PUBLIC.maf.gz", "mc3.v0.2.8.PUBLIC.maf"],
    "labels": ["BRCA_clinicalMatrix", "BRCA_clinicalMatrix.tsv", "BRCA_clinicalMatrix.txt"],
    "covariate": ["TCGA_mastercalls.abs_tables_JSedit.fixed.txt"],
}


def find_data(key):
    for d in DATA_DIRS:
        for name in DEFAULT_FILES[key]:
            if (d / name).exists():
                return str(d / name)
    return None


def section(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


MODEL_LABEL = {"gauss": "GAUSSIAN genes (main)", "discrete": "DISCRETE genes (robustness)"}
SUFFIX = {"gauss": "", "discrete": "_discrete"}

# out-of-set marker panels for consistency checks (only genes NOT used by the
# model are kept, so the check is never circular). Same RNA, so these are
# consistency checks, not independent validation.
MARKERS = {
    "E2F": ("proliferation", ["MKI67", "TOP2A", "BIRC5", "AURKA", "CCNB1", "CENPF"]),
    "IFNG": ("T-cell infiltration", ["CD3E", "CD3D", "CD2", "CD247", "CD8B", "GZMK"]),
}


def fit_pathways(Zdf, use, tissue, cov, temper, seed, kind="gauss", tau=0.75):
    models, posts, emis, data = {}, {}, [], {}
    for k, pw in enumerate(PATHWAYS):
        genes, signs = use[pw]
        Zp = Zdf[genes].values
        m = make_model(kind, name=pw, use_covariate=cov is not None, temper=temper, tau=tau)
        m.fit(Zp, tissue, signs=signs, cov=cov, n_restarts=5, seed=seed + k)
        models[pw], data[pw] = m, Zp
        posts[pw] = m.posterior(Zp, tissue, cov)
        emis.append(m.emission_loglik(Zp, cov))
    return models, posts, emis, data


def summarize_models(models, posts, tissue, use, out, tag, kind):
    rows = []
    for pw in PATHWAYS:
        m, post = models[pw], posts[pw]
        conf = post.max(1)
        rows.append({
            "pathway": pw, "n_genes": len(use[pw][0]),
            "lambda": m.lambda_, "r_within": m.rbar_,
            "effect_median": np.median(m.effect_), "n_uninformative": m.n_uninformative(),
            "tumor_uncertain": (conf[tissue == TUMOR] < 0.9).mean(),
            **{f"T_{s}": m.pi_[TUMOR, i] for i, s in enumerate(STATE_NAMES)},
            **{f"N_{s}": m.pi_[NORMAL, i] for i, s in enumerate(STATE_NAMES)},
        })
        m.gene_table(use[pw][0]).to_csv(out / f"aim1_genes_{pw}_{tag}{SUFFIX[kind]}.csv",
                                        index=False)
    df = pd.DataFrame(rows).set_index("pathway")
    print(df.round(3).to_string())
    eff = "beta (gene shift)" if kind == "gauss" else "directional contrast (0-1)"
    print(f"T_*/N_* = P(State | Tumor) / P(State | Normal). effect = {eff}.\n"
          "tumor_uncertain = share of tumors with max posterior < 0.9.")
    return df


def rewiring_block(title, E, group, models, cov, n_boot, seed, names, out, tag, sim=None):
    print(f"\n{title}")
    if sim is None:
        sim = st.make_simulator([models[p] for p in PATHWAYS], cov)
    rw = st.rewiring_test(E, group, sim, n_boot=n_boot, seed=seed)
    df = pd.DataFrame([{"pair": r["pair"], "G2": r["G2"], "G2_null_median": r["G2_null_median"],
                        f"MI_{names[1]}": r["MI_g1"], f"MI_{names[0]}": r["MI_g0"],
                        "p_boot": r["p_boot"]} for r in rw]).set_index("pair")
    print(df.round(4).to_string())
    df.to_csv(out / f"aim3_rewiring_{tag}.csv")
    for r in rw:
        for gi in (0, 1):
            pd.DataFrame(r[f"table_g{gi}"], index=STATE_NAMES, columns=STATE_NAMES).to_csv(
                out / f"aim3_{tag}_{r['pair']}_{names[gi]}.csv")
    return rw


def print_conditional(rw, names):
    r0 = rw[0]
    print(f"\nP(E2F state | p53 state) from expected counts:")
    for gi in (1, 0):
        tab = r0[f"table_g{gi}"]
        cond = tab / np.maximum(tab.sum(1, keepdims=True), 1e-12)
        df = pd.DataFrame(cond, index=[f"p53 {s}" for s in STATE_NAMES],
                          columns=[f"E2F {s}" for s in STATE_NAMES])
        df["n"] = tab.sum(1)
        print(f"  {names[gi]}:\n" + df.round(3).to_string())


def structure_block(E, tissue, label):
    for t, tn in ((TUMOR, "TUMOR"), (NORMAL, "NORMAL")):
        Et = E[tissue == t]
        cls = st.search_all(Et)
        dp = st.dp_search(Et)
        print(f"\n{tn} ({label}, n={Et.shape[0]}): top equivalence classes by BIC")
        for f in cls[:3]:
            print(f"   {st.describe(f['parents']):32s} BIC={f['bic']:.1f}  weight={f['weight']:.3f}")
        same = st.equivalence_key(dp) == st.equivalence_key(cls[0]["parents"])
        print(f"   DP / structural EM: {st.describe(dp)} "
              f"({'matches' if same else 'DIFFERS FROM'} enumeration)")


def edge_block(E_t, E_n, n_rep, seed, out, tag, label):
    print(f"\nEdge selection and graph complexity, {label} ({n_rep} reps per arm):")
    es = st.edge_summary(E_t, E_n, n_rep=n_rep, seed=seed)
    print(es.round(2).to_string())
    es.to_csv(out / f"aim3_edges_{tag}.csv")
    return es


def run_within(a, kinds, Z, ZW, samples, use, cov, temper, out, fat_adjust=False):
    """Aim 3B: within-tissue states. With fat_adjust, the adipose score is a
    covariate for NORMAL samples (as purity is for tumors), so normal-tissue
    states describe variation not explained by fat content."""
    tissue = samples.tissue.values
    names_tn = ("normal", "tumor")
    log_lib = np.log2(samples.lib_size.values)
    adipo = [g for g in ("ADIPOQ", "PLIN1", "LEP", "FABP4", "CIDEA") if g in Z.columns]
    fat = Z[adipo].values.mean(1) if adipo else np.full(len(samples), np.nan)
    if fat_adjust and not adipo:
        print("\nFat adjustment requested but no adipose genes found; skipping.")
        return
    nm = tissue == NORMAL
    fat_c = np.where(nm, fat - np.nanmean(fat[nm]), 0.0) if adipo else None
    tag0 = "within_fat" if fat_adjust else "within"
    label = "within-tissue states" + (", normals adjusted for fat" if fat_adjust else "")
    for kind in kinds:
        sfx = SUFFIX[kind]
        section(f"AIM 3B [{MODEL_LABEL[kind]}]: {label}")
        print("States describe variation INSIDE each tissue, so normals can vary.\n"
              "Separate models are fit to normals and to tumors; same network, EM and tests.")
        if fat_adjust:
            print(f"Normals: adipose score ({', '.join(adipo)}) used as a covariate, like purity\n"
                  "for tumors, so normal-tissue states exclude variation explained by fat content.")
        modelsW, postW, emisW, covs = {}, {}, {}, {}
        for t in (NORMAL, TUMOR):
            m_t = tissue == t
            if t == NORMAL:
                c_t = fat_c[m_t] if fat_adjust else None
            else:
                c_t = None if cov is None else cov[m_t]
            covs[t] = c_t
            mods, posts, emis, _ = fit_pathways(ZW[m_t], use, np.zeros(m_t.sum(), int), c_t,
                                                temper, a.seed + 20 + t, kind, a.tau)
            modelsW[t], postW[t] = mods, posts
            emisW[t] = st.joint_emission(emis)
        rows = []
        for t, tn in ((NORMAL, "normal"), (TUMOR, "tumor")):
            m_t = tissue == t
            for pw in PATHWAYS:
                p = postW[t][pw]
                act = p[:, 2] - p[:, 0]
                rows.append({"tissue": tn, "pathway": pw,
                             **{f"P_{s_}": modelsW[t][pw].pi_[0, i] for i, s_ in enumerate(STATE_NAMES)},
                             "rho_vs_depth": spearmanr(act, log_lib[m_t])[0],
                             "rho_vs_fat": spearmanr(act, fat[m_t])[0] if adipo else np.nan})
        print(pd.DataFrame(rows).set_index(["tissue", "pathway"]).round(3).to_string())
        print(f"rho_vs_depth / rho_vs_fat = Spearman of pathway activity with log2 library size\n"
              f"and with an adipose score ({', '.join(adipo) or 'none found'}). Large values in\n"
              "normals mean normal-tissue dependencies may be technical or compositional.")
        for t, tn in ((NORMAL, "normal"), (TUMOR, "tumor")):
            pw_act = pd.DataFrame({pw: postW[t][pw][:, 2] - postW[t][pw][:, 0] for pw in PATHWAYS})
            c = pw_act.corr(method="spearman")
            print(f"  {tn:6s} activity correlations: p53-E2F {c.loc['p53', 'E2F']:+.3f}  "
                  f"p53-IFNG {c.loc['p53', 'IFNG']:+.3f}  E2F-IFNG {c.loc['E2F', 'IFNG']:+.3f}")

        for t, tn in ((TUMOR, "TUMOR"), (NORMAL, "NORMAL")):
            cls = st.search_all(emisW[t])
            print(f"\n{tn} ({label}, n={emisW[t].shape[0]}): top classes by BIC")
            for f in cls[:3]:
                print(f"   {st.describe(f['parents']):32s} BIC={f['bic']:.1f}  weight={f['weight']:.3f}")

        order = np.r_[np.where(tissue == NORMAL)[0], np.where(tissue == TUMOR)[0]]
        EW = np.vstack([emisW[NORMAL], emisW[TUMOR]])
        gW = tissue[order]
        covW = None
        if covs[NORMAL] is not None or covs[TUMOR] is not None:
            covW = np.r_[covs[NORMAL] if covs[NORMAL] is not None else np.zeros(nm.sum()),
                         covs[TUMOR] if covs[TUMOR] is not None else np.zeros((~nm).sum())]
        simW = st.make_group_simulator({NORMAL: [modelsW[NORMAL][p] for p in PATHWAYS],
                                        TUMOR: [modelsW[TUMOR][p] for p in PATHWAYS]}, gW, covW)
        rwW = rewiring_block(f"Rewiring test, {label} ({a.n_boot} bootstrap reps):",
                             EW, gW, None, None, a.n_boot, a.seed, names_tn, out,
                             f"{tag0}{sfx}", sim=simW)
        print_conditional(rwW, names_tn)
        edge_block(emisW[TUMOR], emisW[NORMAL], a.n_rep, a.seed, out, f"{tag0}{sfx}", label)


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", default=None)
    ap.add_argument("--probemap", default=None)
    ap.add_argument("--mc3", default=None, help="MC3 MAF (.maf or .maf.gz)")
    ap.add_argument("--labels", default=None,
                    help="CSV/TSV with a sample-or-patient id and a label (e.g. PAM50)")
    ap.add_argument("--label-id-col", default=None, help="default: first column")
    ap.add_argument("--label-col", default=None, help="default: second column")
    ap.add_argument("--subtypes", nargs=2, default=["LumA", "Basal"],
                    help="two label values to compare in the subtype rewiring test")
    ap.add_argument("--covariate", default=None,
                    help="CSV/TSV with a sample-or-patient id and a value (e.g. purity)")
    ap.add_argument("--cov-id-col", default=None, help="default: first column")
    ap.add_argument("--cov-col", default=None, help="default: second column")
    ap.add_argument("--geneset-dir", default=None,
                    help='folder of gene lists; "builtin" forces the curated starter lists')
    ap.add_argument("--max-genes", type=int, default=40)
    ap.add_argument("--r-min", type=float, default=0.3, help="min r(gene, set score)")
    ap.add_argument("--r-max", type=float, default=0.6, help="max |r| between core genes")
    ap.add_argument("--min-genes", type=int, default=15)
    ap.add_argument("--models", default="gauss,discrete",
                    help="gene models to run: gauss, discrete, or both (comma-separated)")
    ap.add_argument("--tau", type=float, default=0.75, help="bin cutoff for the discrete model")
    ap.add_argument("--temper", default="auto", help='"auto", "none", or a number in (0,1]')
    ap.add_argument("--zk", type=float, default=2.0, help="Z-score method threshold (SDs)")
    ap.add_argument("--n-boot", type=int, default=100, help="bootstrap reps per test")
    ap.add_argument("--fat-adjust", action="store_true",
                    help="also run Aim 3B with the adipose (fat) score as a covariate for normals")
    ap.add_argument("--within-only", action="store_true",
                    help="run only preprocessing, gene sets and Aim 3B (with --fat-adjust: "
                         "only the fat-adjusted Aim 3B)")
    ap.add_argument("--n-rep", type=int, default=30, help="subsampling reps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results"))
    a, _unknown = ap.parse_known_args(argv)        # tolerant of Jupyter's extra flags
    return a


def main(argv=None):
    a = parse_args(argv)
    kinds = [k.strip() for k in a.models.split(",") if k.strip() in ("gauss", "discrete")]
    if not kinds:
        raise SystemExit("--models must include gauss and/or discrete")

    for key in ("counts", "probemap", "mc3", "labels", "covariate"):
        if getattr(a, key) is None:
            found = find_data(key)
            setattr(a, key, found)
            if found and key == "labels":
                a.label_id_col = a.label_id_col or "sampleID"
                a.label_col = a.label_col or "PAM50Call_RNAseq"
            if found and key == "covariate":   # ABSOLUTE purity table
                a.cov_id_col = a.cov_id_col or "array"
                a.cov_col = a.cov_col or "purity"
    if a.geneset_dir == "builtin":      # sensitivity analysis: curated starter lists
        a.geneset_dir = None
    elif a.geneset_dir is None:
        for d in (HERE / "genesets", HERE.parent / "genesets"):
            if d.is_dir():
                a.geneset_dir = str(d)
                break
    if a.counts is None:
        raise SystemExit("Counts file not found. Looked for "
                         f"{DEFAULT_FILES['counts']} in: " + ", ".join(map(str, DATA_DIRS)))
    print("Input files:")
    for key in ("counts", "probemap", "mc3", "labels", "covariate"):
        print(f"  {key:9s}: {getattr(a, key) or '(not found / not used)'}")
    print(f"  genesets : {a.geneset_dir or '(not found; using built-in starter lists)'}")
    print(f"Gene models: {', '.join(MODEL_LABEL[k] for k in kinds)}"
          + (f"; discrete bins at +/-{a.tau}" if "discrete" in kinds else ""))
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    temper = None if a.temper == "none" else ("auto" if a.temper == "auto" else float(a.temper))
    t0 = time.time()

    # ---------------------------------------------------------- preprocess
    section("PREPROCESSING")
    Z, ZT, ZW, samples = preprocess(a.counts, a.probemap)
    tissue = samples.tissue.values
    tm = tissue == TUMOR
    cov = None
    if a.covariate:
        cov, nmiss = load_covariate(a.covariate, samples, a.cov_id_col, a.cov_col)
        raw_t = cov[tm]
        print(f"Purity/covariate: {tm.sum() - nmiss} of {tm.sum()} tumors matched, "
              f"{nmiss} missing (set to tumor mean); centered values range "
              f"{raw_t.min():+.2f} to {raw_t.max():+.2f}; normals set to 0")

    # ---------------------------------------------------------- gene sets
    section("GENE SETS")
    raw, sources = load_gene_sets(a.geneset_dir)
    for pw in PATHWAYS:
        print(f"{pw:5s} list: {sources[pw]} ({len(raw[pw])} genes)")
    if a.geneset_dir:
        files = [f.name for f in Path(a.geneset_dir).iterdir() if f.is_file()]
        print(f"Files in genesets folder: {files}")
    sets, moved, excluded = remove_overlaps(raw)
    print("Shared genes (kept in -> removed from): " + (", ".join(
        f"{g}({k}->{'/'.join(d)})" for g, (k, d) in sorted(moved.items())) if moved else "none"))
    if excluded:
        print(f"Excluded from all sets: {', '.join(excluded)}")
    print(f"Core selection: lists of <= {a.max_genes} genes used whole; longer lists: "
          f"r(gene, set score) >= {a.r_min}, |r| with chosen genes < {a.r_max}, "
          f"{a.min_genes}-{a.max_genes} genes, within tumors"
          + (", purity regressed out" if cov is not None else ""))
    cols = set(Z.columns)
    use = {}
    for pw in PATHWAYS:
        genes = [g for g in sets[pw] if g in cols]
        missing = [g for g in sets[pw] if g not in cols]
        if len(genes) < 3:
            raise SystemExit(f"Only {len(genes)} {pw} genes matched. Are gene IDs symbols? "
                             f"Example IDs in data: {list(Z.columns[:5])}. "
                             "Pass --probemap to map Ensembl IDs to symbols.")
        signs = np.array([sets[pw][g] for g in genes], float)
        idx, info = select_core(Z[genes].values, signs, tissue, a.max_genes, a.r_min,
                                a.r_max, a.min_genes, cov)
        if len(idx) < 3:
            raise SystemExit(f"Only {len(idx)} {pw} genes passed core selection; "
                             "try a lower --r-min or higher --r-max.")
        use[pw] = ([genes[i] for i in idx], signs[idx])
        print(f"{pw:5s}: {len(sets[pw])} listed, {len(genes)} found, "
              f"{info['n_pass_rmin']} pass r_min, {len(idx)} used [{info['rule']}] "
              f"(mean pairwise r {info['mean_pairwise_r']:.2f})"
              + (f"; not in data ({len(missing)}): {', '.join(missing[:10])}"
                 + (" ..." if len(missing) > 10 else "") if missing else ""))
        print(f"       core: {', '.join(use[pw][0])}")

    if a.within_only:
        run_within(a, kinds, Z, ZW, samples, use, cov, temper, out, fat_adjust=a.fat_adjust)
        print(f"\nDone in {time.time() - t0:.0f}s. Results in {out}/")
        return

    # external labels, loaded once
    tpat = samples.patient.values[tm]
    mut = read_mc3(a.mc3, set(tpat)).reindex(tpat) if a.mc3 else None
    L = None
    if a.labels:
        by_bc, by_pt = read_keyed_table(a.labels, a.label_id_col, a.label_col)
        L = np.array([lookup(by_bc, by_pt, b, p) for b, p in
                      zip(samples.barcode, samples.patient)], dtype=object)

    # ---------------------------------------------------------- Aim 1
    R = {}
    for kind in kinds:
        section(f"AIM 1A [{MODEL_LABEL[kind]}]: states relative to NORMAL tissue")
        mN, pN, eN, dN = fit_pathways(Z, use, tissue, cov, temper, a.seed, kind, a.tau)
        summarize_models(mN, pN, tissue, use, out, "normalref", kind)
        if kind == kinds[0]:
            print("\nMean shift of tumors from normal (signed z, in normal-tissue SDs):")
            for pw in PATHWAYS:
                sc = (dN[pw] * use[pw][1]).mean(1)
                print(f"  {pw:5s} tumor {sc[tm].mean():+.2f} (SD {sc[tm].std():.2f})   "
                      f"normal {sc[~tm].mean():+.2f} (SD {sc[~tm].std():.2f})")
        section(f"AIM 1B [{MODEL_LABEL[kind]}]: states relative to the TYPICAL TUMOR")
        mT, pT, eT, dT = fit_pathways(ZT, use, tissue, cov, temper, a.seed + 10, kind, a.tau)
        summarize_models(mT, pT, tissue, use, out, "tumorref", kind)
        pNb = {pw: mN[pw].posterior_blind(dN[pw], cov) for pw in PATHWAYS}
        R[kind] = dict(mN=mN, pN=pN, eN=eN, dN=dN, mT=mT, pT=pT, eT=eT, dT=dT, pNb=pNb)

    # ---------------------------------------------------------- Aim 2
    for kind in kinds:
        r = R[kind]
        section(f"AIM 2 [{MODEL_LABEL[kind]}]: normal-referenced BN vs Z-score thresholds")
        rows = []
        for pw in PATHWAYS:
            zc, _ = zscore_calls(r["dN"][pw], use[pw][1], tissue, a.zk)
            for t, tn in ((NORMAL, "normal"), (TUMOR, "tumor")):
                mt = tissue == t
                rows.append({"pathway": pw, "tissue": tn,
                             **{f"BN_{s}": r["mN"][pw].pi_[t, i] for i, s in enumerate(STATE_NAMES)},
                             **{f"blind_{s}": (r["pNb"][pw][mt].argmax(1) == i).mean()
                                for i, s in enumerate(STATE_NAMES)},
                             **{f"Z_{s}": (zc[mt] == i).mean() for i, s in enumerate(STATE_NAMES)}})
            bn = r["pN"][pw][tm].argmax(1)
            conf = r["pN"][pw][tm].max(1)
            dis = bn != zc[tm]
            rows[-1]["kappa"] = cohen_kappa(bn, zc[tm])
            rows[-1]["conf_agree"] = conf[~dis].mean() if (~dis).any() else np.nan
            rows[-1]["conf_disagree"] = conf[dis].mean() if dis.any() else np.nan
        print(pd.DataFrame(rows).set_index(["pathway", "tissue"]).round(3).to_string())
        print(f"BN_* = P(State | Tissue); blind_* = share of samples whose TISSUE-BLIND most\n"
              f"likely state is each state; Z_* = Z-score calls (+/-{a.zk} SD of normals).\n"
              "kappa / conf_* are for tumors (conf = mean max posterior where methods agree/disagree).")

    section("AIM 2: Z-score threshold sensitivity (tumors; normal-referenced)")
    rows = []
    for kind in kinds:
        r = R[kind]
        for pw in PATHWAYS:
            bn = r["pN"][pw][tm].argmax(1)
            for k in (1.0, 2.0, 3.0):
                zc, _ = zscore_calls(r["dN"][pw], use[pw][1], tissue, k)
                rows.append({"model": kind, "pathway": pw, "k_SD": k,
                             "agreement": (bn == zc[tm]).mean(),
                             "kappa": cohen_kappa(bn, zc[tm]),
                             "BN_baseline": (bn == 1).mean(),
                             "Z_baseline": (zc[tm] == 1).mean()})
    sens = pd.DataFrame(rows)
    print(sens.pivot_table(index=["model", "pathway"], columns="k_SD",
                           values=["agreement", "Z_baseline"]).round(3).to_string())
    sens.to_csv(out / "aim2_threshold_sensitivity.csv", index=False)
    print("Z-score cutoffs at +/-1, 2, 3 SD of normals. BN tumor-baseline share for reference: "
          + ", ".join(f"{k}/{pw} {sens[(sens.model == k) & (sens.pathway == pw)].BN_baseline.iloc[0]:.3f}"
                      for k in kinds for pw in PATHWAYS))

    if mut is not None:
        section("AIM 2: external validation, MC3 mutations (tumors; tumor-referenced states)")
        rows = []
        for kind in kinds:
            r = R[kind]
            for gene, pw, si in (("TP53", "p53", 0), ("RB1", "E2F", 2)):
                y = mut[gene].values
                r_bn = auc_test(r["pT"][pw][tm][:, si], y)
                sgn = -1 if si == 0 else 1
                r_z = auc_test(sgn * (r["dT"][pw][tm] * use[pw][1]).mean(1), y)
                rows.append({"model": kind, "check": f"{gene} vs P({pw} {STATE_NAMES[si]})",
                             "n_mut": r_bn["n_pos"], "n_wt": r_bn["n_neg"],
                             "AUC_BN": r_bn["auc"], "p_BN": r_bn["p"],
                             "AUC_zscore": r_z["auc"], "p_zscore": r_z["p"]})
        if "discrete" in kinds:
            for tau in (0.5, 1.0):
                mods, posts, _, _ = fit_pathways(ZT, {k: use[k] for k in PATHWAYS}, tissue, cov,
                                                 temper, a.seed + 10, "discrete", tau)
                for gene, pw, si in (("TP53", "p53", 0), ("RB1", "E2F", 2)):
                    r_bn = auc_test(posts[pw][tm][:, si], mut[gene].values)
                    rows.append({"model": f"discrete tau={tau}",
                                 "check": f"{gene} vs P({pw} {STATE_NAMES[si]})",
                                 "n_mut": r_bn["n_pos"], "n_wt": r_bn["n_neg"],
                                 "AUC_BN": r_bn["auc"], "p_BN": r_bn["p"]})
        vdf = pd.DataFrame(rows)
        print(vdf.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
        vdf.to_csv(out / "aim2_mutation_validation.csv", index=False)
        print("AUC > 0.5 = mutants more often in the expected state. "
              "'discrete tau=' rows = bin-cutoff sensitivity (main discrete run uses "
              f"tau={a.tau}).")

    if L is not None:
        section("AIM 2: activity by PAM50 subtype (tumors; tumor-referenced; P(up) - P(down))")
        ok = tm & pd.notna(L)
        for kind in kinds:
            tab = {}
            for pw in PATHWAYS:
                act = R[kind]["pT"][pw][:, 2] - R[kind]["pT"][pw][:, 0]
                s_ = pd.Series(act[ok]).groupby(L[ok]).mean()
                groups = [act[ok][L[ok] == g] for g in s_.index if (L[ok] == g).sum() >= 3]
                p = kruskal(*groups).pvalue if len(groups) > 1 else np.nan
                tab[pw] = pd.concat([s_, pd.Series({"Kruskal p": p})])
            df = pd.DataFrame(tab)
            df["n"] = pd.Series(L[ok]).value_counts()
            print(f"[{MODEL_LABEL[kind]}]")
            print(df.round(3).to_string())

    section("AIM 2: marker consistency checks (out-of-set genes only; tumors)")
    rows = []
    for pw, (what, genes) in MARKERS.items():
        avail = [g for g in genes if g in Z.columns and g not in set(use[pw][0])]
        dropped = [g for g in genes if g in set(use[pw][0])]
        if not avail:
            print(f"  {pw}: no out-of-set markers available")
            continue
        score = Z[avail].values[tm].mean(1)
        for kind in kinds:
            act = R[kind]["pT"][pw][tm][:, 2] - R[kind]["pT"][pw][tm][:, 0]
            rho, p = spearmanr(act, score)
            rows.append({"pathway": pw, "marker": what, "genes": ",".join(avail),
                         "excluded_in_model": ",".join(dropped) or "-",
                         "model": kind, "spearman": rho, "p": p})
    if rows:
        mdf = pd.DataFrame(rows)
        print(mdf.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
        mdf.to_csv(out / "aim2_marker_checks.csv", index=False)
        print("Marker genes used by the model are excluded, so the check is not circular.\n"
              "Same RNA, so this shows consistency, not independent validation.")

    # sample-level output
    post_df = samples[["barcode", "patient", "tissue"]].copy()
    for kind in kinds:
        r, pre = R[kind], ("" if kind == "gauss" else "d")
        for tag, posts in ((f"{pre}nref", r["pN"]), (f"{pre}tref", r["pT"]),
                           (f"{pre}nrefblind", r["pNb"])):
            for pw in PATHWAYS:
                for i, s_ in enumerate(STATE_NAMES):
                    post_df[f"{pw}_{tag}_P_{s_}"] = posts[pw][:, i]
    r0 = R[kinds[0]]
    for pw in PATHWAYS:
        post_df[f"{pw}_zscore_nref"] = (r0["dN"][pw] * use[pw][1]).mean(1)
    post_df.to_csv(out / "aim2_sample_posteriors.csv", index=False)

    E_N = st.joint_emission(r0["eN"])
    N, P, _ = st.fit_saturated_by_tissue(E_N, tissue)
    lpT = np.log(np.bincount(tissue) / len(tissue))
    lz = np.stack([logsumexp(E_N + np.log(P[t]), axis=1) + lpT[t] for t in (0, 1)], 1)
    p_tumor = np.exp(lz[:, 1] - logsumexp(lz, axis=1))
    print(f"\nSanity check: AUC of P(tumor | pathway genes) = "
          f"{auc_test(p_tumor, tissue.astype(float))['auc']:.3f} (in-sample, {kinds[0]})")

    # ---------------------------------------------------------- Aim 3
    names_tn = ("normal", "tumor")
    for kind in kinds:
        r = R[kind]
        sfx = SUFFIX[kind]
        section(f"AIM 3 [{MODEL_LABEL[kind]}]: dependencies (tumor-referenced states)")
        E = st.joint_emission(r["eT"])
        structure_block(E, tissue, "tumor-referenced")
        act = pd.DataFrame({pw: r["pT"][pw][tm][:, 2] - r["pT"][pw][tm][:, 0] for pw in PATHWAYS})
        print("\nSpearman correlation of pathway activity across tumors:")
        print(act.corr(method="spearman").round(3).to_string())

        rw = rewiring_block(f"Rewiring test, tumor vs normal, all samples ({a.n_boot} bootstrap reps):",
                            E, tissue, r["mT"], cov, a.n_boot, a.seed, names_tn, out, f"tissue{sfx}")
        print_conditional(rw, names_tn)

        if kind == "gauss":
            pats = samples.groupby("patient").tissue.nunique()
            mm = samples.patient.isin(set(pats[pats == 2].index)).values
            if mm.sum() > 20:
                rewiring_block(f"Rewiring test, matched pairs only ({mm.sum() // 2} patients):",
                               E[mm], tissue[mm], r["mT"], None if cov is None else cov[mm],
                               a.n_boot, a.seed, names_tn, out, "matched")
            if L is not None:
                g0, g1 = a.subtypes
                sel = tm & np.isin(L.astype(str), [g0, g1])
                if (L[sel] == g0).sum() >= 20 and (L[sel] == g1).sum() >= 20:
                    grp = (L[sel] == g1).astype(int)
                    rws = rewiring_block(
                        f"Rewiring test, {g0} (n={(grp == 0).sum()}) vs {g1} (n={(grp == 1).sum()}) "
                        f"tumors ({a.n_boot} bootstrap reps):",
                        E[sel], grp, r["mT"], None if cov is None else cov[sel],
                        a.n_boot, a.seed, (g0, g1), out, "subtype")
                    print_conditional(rws, (g0, g1))
                else:
                    print(f"\nSubtype test skipped: need >=20 tumors labeled {g0} and {g1}. "
                          f"Labels seen: {sorted(set(map(str, L[tm & pd.notna(L)])))[:10]}")
        edge_block(E[tm], E[~tm], a.n_rep, a.seed, out, f"tumorref{sfx}", "tumor-referenced")

    run_within(a, kinds, Z, ZW, samples, use, cov, temper, out, fat_adjust=False)
    if a.fat_adjust:
        run_within(a, kinds, Z, ZW, samples, use, cov, temper, out, fat_adjust=True)

    print(f"\nDone in {time.time() - t0:.0f}s. Results in {out}/")


if __name__ == "__main__":
    main()
