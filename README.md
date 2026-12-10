# Probabilistic inference of p53, E2F and IFN-γ pathway states in breast tumors

BE562 final project — Nathan Cox, Thanaisawan Hill

This repository contains the code for our project on inferring the regulatory
state (down, baseline or up) of the p53, E2F and IFN-γ signaling pathways in
breast tumors from bulk RNA-seq, and on testing whether the dependencies between
those pathway states differ between tumor and normal tissue.

* **Aim 1.** Each pathway is a latent-state Bayesian network
  (tissue type → hidden pathway state → target-gene expression), with a
  gene-specific shift size, noise level and tumor-purity effect, fit by
  expectation–maximization (EM). The fitting is validated on forward-sampled
  data with known parameters.
* **Aim 2.** The network's state calls are compared with a ±2 SD Z-score
  threshold method and validated against TP53 / RB1 mutations, PAM50 subtypes
  and out-of-set marker genes.
* **Aim 3.** The three pathway states are combined, all 25 possible network
  structures are scored with BIC, and tumor-versus-normal rewiring is tested
  with a G² statistic whose null distribution comes from a forward-sampling
  parametric bootstrap.

Everything runs on a laptop with Python 3.9+; no GPU is needed.

---

## Repository layout

```
pathway-bn-tcga/
├── README.md
├── requirements.txt
├── run_synthetic.py          # Aims 1–3 on simulated data (no downloads)
├── run_param_recovery.py     # Aim 1 parameter recovery (beta, alpha, sigma, pi)
├── run_real.py               # full analysis on TCGA-BRCA
├── state_given_tissue.py     # P(State | Tumor) and P(State | Non-tumor) table
├── make_figures.py           # report figures from the saved results
├── pathway_bn/               # the model and analysis code
│   ├── preprocess.py         #   counts → TMM log-CPM → z-scores; gene core selection; purity
│   ├── gene_sets.py          #   built-in canonical gene lists; overlap rules
│   ├── model.py              #   latent-state model, EM, Z-score threshold method
│   ├── synthetic.py          #   forward sampling of simulated data
│   ├── structure.py          #   joint states, BIC structure search, G² rewiring test
│   └── metrics.py            #   AUC, calibration, mutation-file reader
├── data/                     # put downloaded data here (see data/README.md)
└── genesets/                 # put published gene lists here (see genesets/README.md)
```

Outputs are written to `results/`, `results_primary/`, `results_starter/` and
`figures/`. These folders, and the downloaded data, are ignored by git.

---

## 1. Set up

```bash
git clone <this-repo-url>
cd pathway-bn-tcga
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # numpy, scipy, pandas, matplotlib
```

## 2. Check the code on simulated data (no downloads)

```bash
python run_synthetic.py --quick    # about 2 minutes; drop --quick for the full run
python run_param_recovery.py       # a few seconds
```

`run_synthetic.py` simulates data with known states and parameters, including
deliberately misspecified data (correlated genes, heavy-tailed noise, an
unmodeled purity effect), and checks state accuracy, calibration, the
comparison with the Z-score method, structure recovery and the rewiring test.
`run_param_recovery.py` checks that EM recovers β, α, σ and π. Both save CSVs
to `results/`.

## 3. Download the data

Download these five files and put them in `data/` with exactly these names
(rename if your browser adds a suffix):

| File | What it is | Where to get it |
|---|---|---|
| `TCGA-BRCA.star_counts.tsv.gz` | STAR gene-level read counts | UCSC Xena, GDC hub: [TCGA-BRCA STAR – Counts](https://xenabrowser.net/datapages/?dataset=TCGA-BRCA.star_counts.tsv&host=https%3A%2F%2Fgdc.xenahubs.net) → "download" |
| `gencode.v36.annotation.gtf.gene.probemap` | Ensembl ID → gene symbol | Same page → "ID/Gene Mapping" link |
| `TCGA_mastercalls.abs_tables_JSedit.fixed.txt` | ABSOLUTE tumor purity | GDC PanCanAtlas publication page: https://gdc.cancer.gov/about-data/publications/PanCan-CellOfOrigin → Supplemental Data → "ABSOLUTE purity/ploidy file" |
| `mc3.v0.2.8.PUBLIC.maf.gz` | MC3 somatic mutations | https://gdc.cancer.gov/about-data/publications/mc3-2017 |
| `BRCA_clinicalMatrix` | Phenotypes incl. PAM50 (`PAM50Call_RNAseq`) | UCSC Xena, TCGA hub: [TCGA Breast Cancer phenotype](https://xenabrowser.net/datapages/?dataset=TCGA.BRCA.sampleMap%2FBRCA_clinicalMatrix&host=https%3A%2F%2Ftcga.xenahubs.net) → "download" |

Only the first two are strictly required. Without the purity file the model
runs without a purity term; without the mutation or PAM50 file the
corresponding Aim 2 validation is skipped.

### Gene lists

The analysis runs twice, with two versions of the pathway gene lists:

* **Canonical lists** are built into `pathway_bn/gene_sets.py`: 32 direct
  p53-activated targets, 31 classic E2F targets and the 21-gene IFN-γ signature
  of Ayers et al. (2017). No download is needed.
* **Published lists** go in `genesets/`: the Fischer (2017) p53 target census
  (from https://tp53.cancer.gov/target_genes) as `p53.txt`, and the MSigDB
  HALLMARK_E2F_TARGETS set as a `.grp` file. See `genesets/README.md` for the
  format. The IFN-γ list is the same in both versions.

When everything is in place, the folder looks like this:

```
data/
  TCGA-BRCA.star_counts.tsv.gz
  gencode.v36.annotation.gtf.gene.probemap
  TCGA_mastercalls.abs_tables_JSedit.fixed.txt
  mc3.v0.2.8.PUBLIC.maf.gz
  BRCA_clinicalMatrix
genesets/
  p53.txt
  HALLMARK_E2F_TARGETS.v2024.1.Hs.grp
```

## 4. Reproduce the report

Files in `data/` and `genesets/` are found automatically.

```bash
# Published gene lists (primary analysis)
python run_real.py --n-boot 1000 --out results_primary

# Canonical gene lists (sensitivity analysis)
python run_real.py --geneset-dir builtin --n-boot 1000 --out results_starter

# P(State | Tissue) table and the report figures
python state_given_tissue.py results_primary
python state_given_tissue.py results_starter
python make_figures.py
```

Each `run_real.py` call takes about 25–35 minutes and about 3.5 GB of RAM at
1,000 bootstrap replicates. For a quick first pass, use `--n-boot 20 --n-rep 5`
(a few minutes). The random seed is fixed (`--seed 0`), so reruns give the
same numbers.

The run prints every step, including which files were found, how many genes
were used per pathway, the fitted parameters, and each test. If you are
reviewing the results, the most useful sections of the printed log are
"GENE SETS", "AIM 2: external validation, MC3 mutations" and "AIM 3B".

### Useful options for `run_real.py`

| Option | Default | What it does |
|---|---|---|
| `--geneset-dir DIR` / `builtin` | `genesets/` if present | Gene lists to use; `builtin` uses the canonical lists |
| `--models gauss,discrete` | both | Gaussian gene model (main) and discrete gene model (robustness check) |
| `--max-genes`, `--min-genes` | 40, 15 | Size limits for the core gene set of long lists |
| `--r-min`, `--r-max` | 0.3, 0.6 | Core selection thresholds (see below) |
| `--temper auto\|none\|0.5` | auto | Correction for correlated genes |
| `--zk` | 2 | Z-score method threshold, in SDs |
| `--tau` | 0.75 | Bin cutoff for the discrete gene model |
| `--n-boot` | 100 | Bootstrap replicates per rewiring test (the report uses 1,000) |
| `--n-rep` | 30 | Resampling replicates for edge frequencies |
| `--seed` | 0 | Random seed |

---

## What the code does

### Preprocessing (`pathway_bn/preprocess.py`)

1. Keep primary tumors (`-01`) and adjacent normals (`-11`), one sample per
   patient, and map Ensembl IDs to gene symbols.
2. Keep genes with CPM ≥ 1 in at least 10% of samples.
3. Normalize library sizes with TMM and transform to log₂-CPM (offset 0.5).
4. Convert each gene to a z-score against a reference group. Genes the pathway
   represses are multiplied by −1, so a positive z-score always means more
   pathway activity than the reference.
   * **Normal reference:** mean and SD of the normal samples. Used to compare
     tumors with normal tissue.
   * **Tumor reference:** median and 1.4826 × MAD of the tumors. Used for the
     mutation, subtype and marker validation and the tumor pathway network.
   * **Within-tissue reference:** median and 1.4826 × MAD of each sample's own
     tissue. Used for the tumor-versus-normal rewiring test.
5. Center ABSOLUTE tumor purity across tumors (normals and tumors without an
   estimate get 0).

### Gene lists (`pathway_bn/gene_sets.py`, `preprocess.select_core`)

* TP53 itself is excluded, so the TP53 mutation validation stays independent.
* A gene on more than one list is kept only in the highest-priority pathway
  (p53 > E2F > IFN-γ).
* Lists of 40 genes or fewer are used whole. Longer lists are reduced to a core
  of 15–40 genes within tumors: purity is regressed out of each gene, genes are
  ranked by their Pearson correlation with the pathway's mean score, and a gene
  is added if r ≥ 0.3 with that score and |r| < 0.6 with every gene already
  chosen.

### Aim 1: latent-state model (`pathway_bn/model.py`)

For sample *i*, gene *g* and state *k* with *s_k* ∈ {−1, 0, +1}:

```
P(Z_i = k | T_i) = π_{T_i k}
x_ig | Z_i = k, c_i ~ N(s_k β_g + c_i α_g, σ_g²),   β_g ≥ 0
```

EM alternates between posterior state probabilities (E-step) and closed-form
updates for π, β, α and σ² (M-step), from 5 random starts, until the relative
change in log-likelihood is below 10⁻⁸. A pseudocount of 1 keeps π above zero,
and σ is floored at 0.05. With `--temper auto`, gene log-likelihoods are scaled
down to correct for correlated genes. A discrete version of the model (genes
binned into low / mid / high at ±τ) is fit as a robustness check.

### Aim 2: comparison and validation

* **Z-score method** (`model.zscore_calls`): average the signed gene z-scores
  and call a sample down or up beyond ±2 SD of the normal samples' scores.
* **Mutations:** AUC (Mann–Whitney) of P(p53 down) for TP53-mutant vs.
  wild-type tumors and of P(E2F up) for RB1-mutant vs. wild-type tumors.
* **Subtypes:** mean activity, P(up) − P(down), per PAM50 subtype, with a
  Kruskal–Wallis test.
* **Marker genes:** Spearman correlation of E2F activity with proliferation
  genes and of IFN-γ activity with T-cell genes, using only genes the model
  does not use.

### Aim 3: pathway dependencies (`pathway_bn/structure.py`)

* The three pathway states give 3³ = 27 joint states. Each sample's joint
  likelihood is the sum of its per-pathway state log-likelihoods.
* All 25 possible DAGs over the three state nodes are scored with BIC, with the
  joint state prior for each DAG fit by EM. A dynamic-programming search is
  also included and gives the same answer; the report uses the exhaustive
  enumeration.
* **Rewiring test:** for each pathway pair, the tissue × A × B table of
  expected counts is compared with its fit under no three-way interaction
  (iterative proportional fitting), using G² = 2 Σ N ln(N / M). The p-value comes
  from a parametric bootstrap: states and genes are forward-sampled from the
  fitted no-rewiring model and the whole analysis is rerun.

---

## Outputs

| File | Contents |
|---|---|
| `aim1_genes_<pathway>_<reference>[_discrete].csv` | Fitted parameters for each gene |
| `aim2_sample_posteriors.csv` | Each sample's P(down / baseline / up) per pathway and fit, and its Z-score |
| `aim2_mutation_validation.csv` | Mutation AUCs and p-values |
| `aim2_threshold_sensitivity.csv` | Z-score method at ±1, 2 and 3 SD |
| `aim2_marker_checks.csv` | Marker-gene correlations |
| `aim3_edges_*.csv` | How often each edge is chosen across resamples |
| `aim3_rewiring_*.csv` | G², bootstrap null median and p-value for each pathway pair |
| `state_given_tissue.csv` | P(State \| Tumor) and P(State \| Non-tumor) |
| `results/synthetic_*.csv`, `results/aim1_param_recovery_*.csv` | Simulation results |
| `figures/*.png`, `figures/figure_numbers.csv` | Report figures and every number they show |

## Main results to check against

With the canonical lists and the Gaussian model, a full run should give,
for example, a TP53-mutation AUC of about 0.87 for P(p53 down), an RB1-mutation
AUC of about 0.76 for P(E2F up), basal-like mean activity of about −0.62 (p53)
and +0.72 (E2F), and a p53–E2F rewiring p-value of about 0.001 with
within-tissue states. Small differences can come from package versions.

## Known limitations

* **Correlated genes.** The model assumes genes are independent given the
  state, so posteriors are overconfident when genes are correlated. Tempering
  reduces but does not remove this.
* **Normal-tissue composition.** Purity is modeled for tumors only. Normal
  breast tissue varies mainly in fat content, which may affect the normal side
  of the rewiring test.
* **Fixed emissions in Aim 3.** The structure search reuses the Aim 1 gene
  models and relearns only the joint state prior.
* **Single cohort.** All results come from TCGA-BRCA bulk RNA-seq.

## Data sources and key references

* Goldman MJ, et al. Visualizing and interpreting cancer genomics data via the
  Xena platform. *Nature Biotechnology* 38:675–678 (2020).
* Carter SL, et al. Absolute quantification of somatic DNA alterations in human
  cancer. *Nature Biotechnology* 30(5):413–421 (2012).
* Ellrott K, et al. Scalable open science approach for mutation calling of
  tumor exomes using multiple genomic pipelines. *Cell Systems* 6(3):271–281.e7
  (2018).
* Parker JS, et al. Supervised risk predictor of breast cancer based on
  intrinsic subtypes. *Journal of Clinical Oncology* 27(8):1160–1167 (2009).
* Fischer M. Census and evaluation of p53 target genes. *Oncogene*
  36(28):3943–3956 (2017).
* Liberzon A, et al. The Molecular Signatures Database hallmark gene set
  collection. *Cell Systems* 1(6):417–425 (2015).
* Ayers M, et al. IFN-γ–related mRNA profile predicts clinical response to PD-1
  blockade. *Journal of Clinical Investigation* 127(8):2930–2940 (2017).
* Robinson MD, Oshlack A. A scaling normalization method for differential
  expression analysis of RNA-seq data. *Genome Biology* 11(3):R25 (2010).
* Dempster AP, Laird NM, Rubin DB. Maximum likelihood from incomplete data via
  the EM algorithm. *Journal of the Royal Statistical Society: Series B*
  39(1):1–38 (1977).
* Schwarz G. Estimating the dimension of a model. *Annals of Statistics*
  6(2):461–464 (1978).
* Friedman N. The Bayesian structural EM algorithm. *Proceedings of UAI*
  (1998).
* Agresti A. *Categorical Data Analysis*, 3rd ed. Wiley (2013).

The TCGA data are used under the terms of the Genomic Data Commons and UCSC
Xena; MSigDB gene sets are subject to the MSigDB license.
