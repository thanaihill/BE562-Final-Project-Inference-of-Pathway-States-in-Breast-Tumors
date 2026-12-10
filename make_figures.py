"""Report figures from the two final runs (no model refitting).

    python make_figures.py

Reads  results_primary/  and  results_starter/  (made by run_real.py), the
MC3 and PAM50 files from the data folder, and (if present) the synthetic
validation table from run_synthetic.py. Writes PNGs and a summary CSV to
figures/.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from run_real import find_data, HERE
from pathway_bn.metrics import read_mc3, auc_test
from pathway_bn.preprocess import read_keyed_table, lookup

# validated categorical palette (fixed order) + neutral inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
PATH_COLORS = {"p53": BLUE, "E2F": ORANGE, "IFNG": AQUA}
PATH_LABELS = {"p53": "p53", "E2F": "E2F", "IFNG": "IFN-γ"}
VERSION_COLORS = {"primary": BLUE, "sensitivity": ORANGE}
VERSION_LABELS = {"primary": "Primary (published lists)",
                  "sensitivity": "Sensitivity (canonical targets)"}
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]
STATES = ["down", "baseline", "up"]

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def roc_curve(score, label):
    m = ~np.isnan(label)
    s, y = np.asarray(score)[m], np.asarray(label)[m]
    order = np.argsort(-s)
    y = y[order]
    tpr = np.r_[0, np.cumsum(y) / y.sum()]
    fpr = np.r_[0, np.cumsum(1 - y) / (1 - y).sum()]
    return fpr, tpr


def activity(df, pw, ref="tref"):
    return df[f"{pw}_{ref}_P_up"].values - df[f"{pw}_{ref}_P_down"].values


def fig_roc(runs, mut, out, summary):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    checks = [("TP53", "p53", "down", "TP53 mutation vs P(p53 down)"),
              ("RB1", "E2F", "up", "RB1 mutation vs P(E2F up)")]
    for ax, (gene, pw, st, title) in zip(axes, checks):
        ax.plot([0, 1], [0, 1], ls="--", lw=1, color=INK2)
        for v, df in runs.items():
            t = df[df.tissue == 1]
            y = mut.reindex(t.patient)[gene].values
            for model, pre, ls in (("Gaussian", "", "-"), ("discrete", "d", (0, (4, 2)))):
                col = f"{pw}_{pre}tref_P_{st}"
                if col not in t.columns:
                    continue
                score = t[col].values
                r = auc_test(score, y)
                fpr, tpr = roc_curve(score, y)
                short = "Primary" if v == "primary" else "Sensitivity"
                ax.plot(fpr, tpr, lw=2 if ls == "-" else 1.6, ls=ls, color=VERSION_COLORS[v],
                        label=f"{short}, {model}  AUC {r['auc']:.2f}")
                summary.append(dict(figure="roc", version=v, model=model, check=gene,
                                    auc=r["auc"], p=r["p"], n_mut=r["n_pos"], n_wt=r["n_neg"]))
        n_pos = int(np.nansum(mut.reindex(runs["primary"].query("tissue == 1").patient)[gene]))
        ax.set(title=f"{title}\n({n_pos} mutant tumors)", xlabel="False positive rate",
               ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01), aspect="equal")
        ax.legend(loc="lower right", fontsize=8.5, frameon=True, facecolor="#ffffff",
                  edgecolor="none", framealpha=0.95)
    fig.suptitle("Validation against DNA mutation calls (MC3), tumors only\n"
                 "(solid = Gaussian genes, dashed = discrete genes)", y=1.13)
    fig.savefig(out / "fig1_mutation_validation_roc.png")
    plt.close(fig)


def fig_subtype(runs, labels, out, summary):
    order = ["LumA", "LumB", "Her2", "Basal", "Normal"]
    names = {"LumA": "Luminal A", "LumB": "Luminal B", "Her2": "HER2-enriched",
             "Basal": "Basal-like", "Normal": "Normal-like"}
    present = set(labels.dropna().values)
    order = [g for g in order if g in present]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    w = 0.26
    for ax, (v, df) in zip(axes, runs.items()):
        t = df[df.tissue == 1].copy()
        t["label"] = labels.reindex(t.barcode).values
        x = np.arange(len(order))
        for k, pw in enumerate(PATH_COLORS):
            a = activity(t, pw)
            means, cis = [], []
            for g in order:
                vals = a[t.label.values == g]
                means.append(vals.mean() if len(vals) else np.nan)
                cis.append(1.96 * vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0)
                summary.append(dict(figure="subtype", version=v, pathway=pw, subtype=g,
                                    mean_activity=means[-1], n=len(vals)))
            ax.bar(x + (k - 1) * w, means, w * 0.92, yerr=cis, color=PATH_COLORS[pw],
                   label=PATH_LABELS[pw], error_kw=dict(ecolor=INK2, lw=1, capsize=2))
        counts = [(t.label == g).sum() for g in order]
        ax.set_xticks(x, [f"{names[g]}\n(n={c})" for g, c in zip(order, counts)], fontsize=8.5)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(VERSION_LABELS[v])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Pathway activity, P(up) − P(down)\n(tumor-referenced; mean ± 95% CI)")
    axes[0].legend(loc="upper left", ncol=3)
    fig.suptitle("Pathway activity by PAM50 subtype", y=1.01)
    fig.savefig(out / "fig2_activity_by_subtype.png")
    plt.close(fig)


def fig_shift(runs, out, summary):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, pw in zip(axes, PATH_COLORS):
        data, pos, cols = [], [], []
        for j, (v, df) in enumerate(runs.items()):
            for i, (t, tn) in enumerate(((0, "normal"), (1, "tumor"))):
                vals = df.loc[df.tissue == t, f"{pw}_zscore_nref"].values
                data.append(vals)
                pos.append(j * 2.6 + i)
                cols.append(VERSION_COLORS[v])
                summary.append(dict(figure="shift", version=v, pathway=pw, tissue=tn,
                                    mean=vals.mean(), sd=vals.std(ddof=1)))
        bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True,
                        showfliers=False, medianprops=dict(color=INK, lw=1.5))
        for patch, c, i in zip(bp["boxes"], cols, range(len(cols))):
            patch.set_facecolor(c if i % 2 else "#ffffff")
            patch.set_edgecolor(c)
            patch.set_linewidth(1.5)
        ax.set_xticks(pos, ["normal", "tumor"] * 2, fontsize=8.5)
        for j, v in enumerate(runs):
            ax.text(j * 2.6 + 0.5, -0.13, ["Primary", "Sensitivity"][j], ha="center",
                    transform=ax.get_xaxis_transform(), color=VERSION_COLORS[v], fontsize=9)
        ax.axhline(0, color=INK2, lw=1, ls="--")
        ax.set_title(PATH_LABELS[pw])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Mean signed z-score of core genes\n(normal-tissue SDs)")
    fig.suptitle("Tumor vs adjacent normal: shift in pathway target expression "
                 "(hollow = normal, filled = tumor)", y=1.02)
    fig.savefig(out / "fig3_tumor_vs_normal_shift.png")
    plt.close(fig)


def fig_heatmap(dirs, out):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw=dict(wspace=0.5))
    for ax, (v, d) in zip(axes, dirs.items()):
        tab = pd.read_csv(d / "aim3_tissue_p53-E2F_tumor.csv", index_col=0).values
        n = tab.sum(1)
        cond = tab / np.maximum(n[:, None], 1e-12)
        im = ax.imshow(cond, cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cond[i, j]:.2f}", ha="center", va="center", fontsize=10,
                        color="#ffffff" if cond[i, j] > 0.55 else INK)
        ax.set_xticks(range(3), [f"E2F {s}" for s in STATES])
        ax.set_yticks(range(3), [f"p53 {s}\n(n≈{x:.0f})" for s, x in zip(STATES, n)])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(VERSION_LABELS[v], fontsize=10)
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("P(E2F state | p53 state)")
    cb.outline.set_visible(False)
    fig.suptitle("E2F state given p53 state in tumors (expected counts, tumor-referenced)")
    fig.savefig(out / "fig4_e2f_given_p53_heatmap.png")
    plt.close(fig)


def fig_network(runs, out, summary):
    pos = {"p53": (0.0, 0.0), "E2F": (1.0, 0.0), "IFNG": (0.5, 0.85)}
    pairs = [("p53", "E2F"), ("p53", "IFNG"), ("E2F", "IFNG")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (v, df) in zip(axes, runs.items()):
        t = df[df.tissue == 1]
        act = pd.DataFrame({pw: activity(t, pw) for pw in pos})
        rho = act.corr(method="spearman")
        for a, b in pairs:
            r = rho.loc[a, b]
            summary.append(dict(figure="network", version=v, pair=f"{a}-{b}", spearman=r))
            (x1, y1), (x2, y2) = pos[a], pos[b]
            ax.plot([x1, x2], [y1, y2], color=INK2, lw=1 + 14 * abs(r),
                    ls="-" if r < 0 else (0, (4, 2)), solid_capstyle="round", zorder=1)
            ax.text((x1 + x2) / 2 + (0.09 if b == "IFNG" and a == "E2F" else -0.09 if b == "IFNG" else 0),
                    (y1 + y2) / 2 + (0 if b == "IFNG" else -0.12), f"ρ = {r:+.2f}",
                    ha="center", va="center", fontsize=9.5,
                    bbox=dict(boxstyle="round,pad=0.2", fc="#ffffff", ec="none"))
        for pw, (x, y) in pos.items():
            ax.scatter(x, y, s=1900, color=PATH_COLORS[pw], zorder=2,
                       edgecolors="#ffffff", linewidths=2)
            ax.text(x, y, PATH_LABELS[pw], ha="center", va="center", color="#ffffff",
                    fontsize=11, fontweight="bold", zorder=3)
        ax.set(xlim=(-0.3, 1.3), ylim=(-0.35, 1.15), aspect="equal")
        ax.axis("off")
        ax.set_title(VERSION_LABELS[v], fontsize=10)
    fig.suptitle("Association of pathway activity across 1,095 tumors\n"
                 "(edge width = |Spearman ρ|; solid = negative, dashed = positive)", y=1.02)
    fig.savefig(out / "fig5_pathway_associations.png")
    plt.close(fig)


def fig_synthetic(path, out):
    df = pd.read_csv(path, index_col=0)
    df.index = ["    + tempering correction" if i.strip().startswith("same") else i.strip()
                for i in df.index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True,
                             gridspec_kw=dict(width_ratios=[1.6, 1]))
    y = np.arange(len(df))[::-1]
    h = 0.38
    axes[0].barh(y + h / 2, df.acc_BN, h * 0.92, color=BLUE, label="Bayesian network")
    axes[0].barh(y - h / 2, df.acc_Z, h * 0.92, color=ORANGE, label="Z-score threshold")
    axes[0].set(xlim=(0, 1), xlabel="Accuracy of state calls (truth known)")
    axes[0].set_yticks(y, df.index, fontsize=8.5)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    axes[0].grid(axis="y", visible=False)
    axes[1].barh(y, df.ECE, 0.6, color=BLUE)
    axes[1].set(xlabel="Calibration error (ECE; 0 = honest probabilities)")
    axes[1].grid(axis="y", visible=False)
    for yi, e in zip(y, df.ECE):
        axes[1].text(e + 0.01, yi, f"{e:.2f}", va="center", fontsize=8, color=INK2)
    fig.suptitle("Synthetic validation: data simulated from known parameters", y=1.06)
    fig.savefig(out / "fig6_synthetic_validation.png")
    plt.close(fig)


STATE_COLORS = {"down": "#257de0", "baseline": "#cfcfcf", "up": "#ec4647"}


def calls_both(df, pw, zk):
    """Normal-referenced state calls (0/1/2) from the BN and the Z-score method,
    exactly as in run_real: Z = mean signed z outside mean +/- zk SD of normals."""
    bn = df[[f"{pw}_nref_P_{s}" for s in STATES]].values.argmax(1)
    sc = df[f"{pw}_zscore_nref"].values
    ref = sc[df.tissue.values == 0]
    mu, sd = ref.mean(), ref.std(ddof=1)
    z = np.where(sc < mu - zk * sd, 0, np.where(sc > mu + zk * sd, 2, 1))
    return bn, z


def fig_call_shares(runs, out, zk, summary):
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), sharex=True)
    rows = [("BN", 1), ("Z-score", 1), ("BN", 0), ("Z-score", 0)]
    ylabels = ["Network, tumors", "Z-score, tumors", "Network, normals", "Z-score, normals"]
    for r, (v, df) in enumerate(runs.items()):
        for c, pw in enumerate(PATH_COLORS):
            ax = axes[r, c]
            bn, z = calls_both(df, pw, zk)
            t = df.tissue.values
            for i, (meth, tis) in enumerate(rows):
                calls = (bn if meth == "BN" else z)[t == tis]
                left = 0
                for k, s in enumerate(STATES):
                    frac = (calls == k).mean()
                    ax.barh(i, frac, left=left, height=0.72, color=STATE_COLORS[s],
                            edgecolor="#ffffff", linewidth=1.5,
                            label=s if (r, c, i) == (0, 0, 0) else None)
                    if frac >= 0.07:
                        ax.text(left + frac / 2, i, f"{frac:.0%}", ha="center", va="center",
                                fontsize=8, color=INK if s == "baseline" else "#ffffff")
                    summary.append(dict(figure="call_shares", version=v, pathway=pw,
                                        method=meth, tissue=["normal", "tumor"][tis],
                                        state=s, fraction=frac))
                    left += frac
            ax.set_yticks(range(4), ylabels if c == 0 else [""] * 4, fontsize=8.5)
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            ax.grid(False)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
            if r == 0:
                ax.set_title(PATH_LABELS[pw])
            if r == 1:
                ax.set_xlabel("Share of samples")
                ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        axes[r, 0].annotate(VERSION_LABELS[v], xy=(-0.55, 1.08), xycoords="axes fraction",
                            fontsize=10, fontweight="bold", color=VERSION_COLORS[v])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.55, 1.03), title="State called")
    fig.suptitle(f"What each method calls, relative to normal tissue "
                 f"(Z-score thresholds: ±{zk:g} SD of normals)", y=1.1)
    fig.subplots_adjust(hspace=0.5)
    fig.savefig(out / "fig7_state_calls_bn_vs_zscore.png")
    plt.close(fig)


def fig_crosstab(runs, out, zk, summary):
    from matplotlib.colors import LinearSegmentedColormap
    from pathway_bn.metrics import cohen_kappa
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), gridspec_kw=dict(wspace=0.45, hspace=0.6))
    for r, (v, df) in enumerate(runs.items()):
        tm = df.tissue.values == 1
        for c, pw in enumerate(PATH_COLORS):
            ax = axes[r, c]
            bn, z = calls_both(df, pw, zk)
            C = np.zeros((3, 3), int)
            np.add.at(C, (bn[tm], z[tm]), 1)
            share = C / C.sum()
            ax.imshow(share, cmap=cmap, vmin=0, vmax=max(share.max(), 0.01))
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, f"{C[i, j]}", ha="center", va="center", fontsize=10,
                            color="#ffffff" if share[i, j] > 0.55 * share.max() else INK)
            agree = np.trace(C) / C.sum()
            kap = cohen_kappa(bn[tm], z[tm])
            summary.append(dict(figure="crosstab", version=v, pathway=pw,
                                agreement=agree, kappa=kap))
            ax.set_xticks(range(3), STATES, fontsize=8.5)
            ax.set_yticks(range(3), STATES, fontsize=8.5)
            ax.set_xlabel("Z-score call")
            ax.set_ylabel("Network call")
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"{PATH_LABELS[pw]}: agree {agree:.0%}, κ = {kap:.2f}", fontsize=10)
        axes[r, 0].annotate(VERSION_LABELS[v], xy=(-0.6, 1.22), xycoords="axes fraction",
                            fontsize=10, fontweight="bold", color=VERSION_COLORS[v])
    fig.suptitle(f"Tumors (n={int(tm.sum())}): network call vs Z-score call, "
                 "normal-referenced (numbers = tumors; diagonal = agreement)", y=1.04)
    fig.savefig(out / "fig8_bn_vs_zscore_crosstab.png")
    plt.close(fig)


def fig_emissions(d, version, out):
    """Per-gene response strength: Gaussian effect size (beta/sigma) and the
    discrete model's P(gene bin | pathway state) table, tumor-referenced."""
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    paths = [pw for pw in PATH_COLORS if (d / f"aim1_genes_{pw}_tumorref.csv").exists()]
    if not paths:
        return False
    has_disc = all((d / f"aim1_genes_{pw}_tumorref_discrete.csv").exists() for pw in paths)
    heights = [len(pd.read_csv(d / f"aim1_genes_{pw}_tumorref.csv")) for pw in paths]
    fig_h = 0.2 * sum(heights) + 2.5
    fig, axes = plt.subplots(len(paths), 2 if has_disc else 1,
                             figsize=(12 if has_disc else 6, fig_h),
                             gridspec_kw=dict(height_ratios=heights, hspace=0.35, wspace=0.55),
                             squeeze=False)
    for r, pw in enumerate(paths):
        g = pd.read_csv(d / f"aim1_genes_{pw}_tumorref.csv")
        eff = g["beta"] / g["sigma"]
        order = np.argsort(eff.values)
        ax = axes[r, 0]
        ax.barh(np.arange(len(g)), eff.values[order], color=PATH_COLORS[pw], height=0.75)
        ax.set_yticks(np.arange(len(g)), g["gene"].values[order], fontsize=6.5)
        ax.set_xlabel("Gaussian effect size (β / σ)" if r == len(paths) - 1 else "")
        ax.set_title(f"{PATH_LABELS[pw]}: Gaussian genes", fontsize=10, loc="left")
        ax.grid(axis="y", visible=False)
        if has_disc:
            gd = pd.read_csv(d / f"aim1_genes_{pw}_tumorref_discrete.csv").set_index("gene")
            gd = gd.loc[g["gene"].values[order]]
            cols = [f"P(gene {b}|{s})" for s in STATES for b in STATES]
            M = gd[cols].values
            ax2 = axes[r, 1]
            im = ax2.imshow(M, aspect="auto", cmap=cmap, vmin=0, vmax=1)
            ax2.set_yticks(np.arange(len(gd)), gd.index, fontsize=6.5)
            ax2.set_xticks(range(9), [f"{b[0].upper()}|{s[:4]}" for s in STATES for b in STATES],
                           fontsize=7)
            for x in (2.5, 5.5):
                ax2.axvline(x, color="#ffffff", lw=2)
            ax2.grid(False)
            for sp in ax2.spines.values():
                sp.set_visible(False)
            ax2.set_title(f"{PATH_LABELS[pw]}: discrete genes, P(gene bin | pathway state)",
                          fontsize=10, loc="left")
    if has_disc:
        axes[-1, 1].set_xlabel("gene bin (D/B/U) | pathway state (down, baseline, up)")
    fig.subplots_adjust(top=1 - 0.9 / fig_h, bottom=0.7 / fig_h, right=0.88 if has_disc else 0.95)
    if has_disc:
        cax = fig.add_axes([0.91, 0.42, 0.012, 0.16])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("probability")
        cb.outline.set_visible(False)
    fig.suptitle(f"How strongly each gene responds to its pathway state ({VERSION_LABELS[version]}, "
                 "tumor-referenced)", y=1 - 0.3 / fig_h)
    fig.savefig(out / f"fig9_gene_emissions_{version}.png")
    plt.close(fig)
    return True


def fig_complexity(dirs, out):
    """Distribution of the number of edges in the best network across resamples."""
    sets = [("tumorref", "Tumor-referenced states"), ("within", "Within-tissue states")]
    arms = [("tumor_full_bootstrap", "Tumors, all (bootstrap)", BLUE),
            ("tumor_subsample_n_normal", "Tumors, subsampled to normal n", AQUA),
            ("normal_bootstrap", "Normals (bootstrap)", ORANGE)]
    panels = [(v, d, tag, lab, sfx) for v, d in dirs.items() for tag, lab in sets
              for sfx in ("", "_discrete") if (d / f"aim3_edges_{tag}{sfx}.csv").exists()]
    if not panels:
        return False
    ncol = 4
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.4 * nrow), sharey=True, squeeze=False)
    for ax, (v, d, tag, lab, sfx) in zip(axes.flat, panels):
        es = pd.read_csv(d / f"aim3_edges_{tag}{sfx}.csv", index_col=0)
        x = np.arange(4)
        w = 0.27
        for k, (arm, name, col) in enumerate(arms):
            if arm in es.index:
                ax.bar(x + (k - 1) * w, [es.loc[arm, f"{e}_edges"] for e in range(4)], w * 0.92,
                       color=col, label=name)
        ax.set_xticks(x, ["0", "1", "2", "3"])
        ax.set_xlabel("edges in best network")
        ax.set_title(f"{'Primary' if v == 'primary' else 'Sensitivity'}: {lab}\n"
                     f"({'discrete' if sfx else 'Gaussian'} genes)", fontsize=9)
        ax.grid(axis="x", visible=False)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    axes[0, 0].set_ylabel("share of resamples")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Graph complexity across resamples", y=1.09)
    fig.tight_layout()
    fig.savefig(out / "fig10_graph_complexity.png")
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--primary", default=str(HERE / "results_primary"))
    ap.add_argument("--sensitivity", default=str(HERE / "results_starter"))
    ap.add_argument("--synthetic", default=None)
    ap.add_argument("--out", default=str(HERE / "figures"))
    ap.add_argument("--zk", type=float, default=2.0, help="Z-score threshold used in run_real")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    dirs = {"primary": Path(a.primary), "sensitivity": Path(a.sensitivity)}
    for v, d in dirs.items():
        if not (d / "aim2_sample_posteriors.csv").exists():
            raise SystemExit(f"{v} results not found in {d}. Run run_real.py with --out {d}")
    runs = {v: pd.read_csv(d / "aim2_sample_posteriors.csv") for v, d in dirs.items()}
    summary = []

    mc3 = find_data("mc3")
    if mc3:
        print("Reading MC3 mutations (about a minute)...")
        pats = set(runs["primary"].query("tissue == 1").patient)
        fig_roc(runs, read_mc3(mc3, pats), out, summary)
    else:
        print("MC3 file not found: skipping figure 1")

    lab = find_data("labels")
    if lab:
        by_bc, by_pt = read_keyed_table(lab, "sampleID", "PAM50Call_RNAseq")
        bcs = runs["primary"].barcode
        labels = pd.Series([lookup(by_bc, by_pt, b, b[:12]) for b in bcs], index=bcs)
        fig_subtype(runs, labels, out, summary)
    else:
        print("PAM50 file not found: skipping figure 2")

    fig_shift(runs, out, summary)
    fig_heatmap(dirs, out)
    fig_network(runs, out, summary)
    fig_call_shares(runs, out, a.zk, summary)
    fig_crosstab(runs, out, a.zk, summary)
    for v, d in dirs.items():
        fig_emissions(d, v, out)
    if not fig_complexity(dirs, out):
        print("Edge summaries not found (rerun run_real.py): skipping figure 10")

    syn = a.synthetic or next((str(p) for p in (HERE / "results" / "synthetic_aim1_aim2.csv",
                                                 Path.cwd() / "results" / "synthetic_aim1_aim2.csv")
                               if p.exists()), None)
    if syn:
        fig_synthetic(syn, out)
    else:
        print("Synthetic table not found: run run_synthetic.py first for figure 6")

    pd.DataFrame(summary).to_csv(out / "figure_numbers.csv", index=False)
    print(f"Figures written to {out}:")
    for f in sorted(out.glob("*.png")):
        print("  ", f.name)


if __name__ == "__main__":
    main()
