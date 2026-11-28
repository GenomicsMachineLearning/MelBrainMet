"""Call reactive and proliferating astrocyte states and collect wild-type microglial states for the reference.

Astrocytes (manuscript Methods, "Single-cell reference"):
  GSE226207 cortical stab-wound injury (Intact, 3 dpi and 5 dpi controls; inhibitor-treated samples excluded) and
  GSE148611 Aldh1l1-eGFP astrocytes after saline or LPS. Astrocyte clusters are found per dataset, pooled, and two
  programmes are derived from within-dataset pseudobulk DE with the sample as replicate:
    reactive_shared : genes up in BOTH injury and LPS (top 40 by the weaker log2FC)
    proliferating   : Mki67, Top2a, Cdk1, Ccnb1 ... (kept only where cycling cells are enriched over controls)
  A treated cell is assigned a state when its score exceeds the 99th percentile of that dataset's control cells.
Microglia: GSE285670 CD45+ CX3CR1+ cells, wild-type samples only (RelA-cKO excluded), published population labels.

Input : data/external/GSE226207/*, data/external/GSE148611/*  10x matrices (raw UMI)
        data/processed/GSE285670_myeloid_{counts.mtx,genes.txt,meta.csv}  (script 02; raw UMI)
Output: data/processed/astrocyte_states.h5ad  (.X raw UMI; obs astro_state, dataset, sample, condition)
        data/processed/microglia_wt.h5ad      (.X raw UMI; obs published_population, sample, doublet_score)
        results/03_glial_states/<run_id>/tables/{qc_per_sample, cluster_lineage_scores, pseudobulk_de_*, shared_vs_specific_genes,
                                                 astrocyte_state_counts, microglia_population_counts}.csv
        results/03_glial_states/<run_id>/figures/{lineage_dotplot_<dataset>, astrocyte_states_umap}.png
Run   : RUN_ID=03_glial_states_$(date +%Y%m%d-%H%M)
        python scripts/03_glial_states.py $RUN_ID 2>&1 | tee logs/$RUN_ID.log   (from the repository root)
"""

import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display on the server
import anndata as ad
import harmonypy
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sp
from scipy import stats
from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
min_genes_per_cell = 500  # removes empty droplets and debris in whole-cortex data
max_percent_mt = 10
number_of_variable_genes = 3000
number_of_pcs = 30
lineage_leiden_resolution = 0.6  # per-dataset clusters, used only to locate the astrocyte lineage
max_doublet_score = 0.25
min_cells_per_pseudobulk = 30
n_reactive_signature_genes = 40
control_percentile = 99  # about 1% of control cells pass by chance
min_detection_in_cells = 0.05  # signature genes must be detectable per cell
min_proliferating_rate_ratio = 3  # cycling cells in treated vs control, to call a real proliferating population
random_seed = 0

# Astrocyte clusters chosen from the lineage scores of the per-dataset clustering (table cluster_lineage_scores.csv).
# GSE226207 cluster 8 = astrocyte/microglia doublets and cluster 29 has neuronal signal; both are left out.
astrocyte_clusters = {"GSE226207": [0, 1, 9, 12], "GSE148611": [0, 1, 2, 3, 4, 5, 6, 7]}
control_condition = {"GSE226207": "Intact", "GSE148611": "saline"}
sex_genes = ["Xist", "Tsix", "Ddx3y", "Eif2s3y", "Uty", "Kdm5d"]  # GSE148611 has a sex split within LPS

lineage_markers = {
    "astrocyte": ["Aldh1l1", "Slc1a3", "Slc1a2", "Aqp4", "Gja1", "Sparcl1", "Fabp7"],
    "neuron": ["Snap25", "Rbfox3", "Syt1", "Slc17a7", "Gad1"],
    "oligodendrocyte": ["Plp1", "Mbp", "Mog", "Mobp"],
    "opc": ["Pdgfra", "Cspg4"],
    "microglia_macrophage": ["Cx3cr1", "P2ry12", "Hexb", "Ptprc", "Lyz2"],
    "endothelial_mural": ["Cldn5", "Pecam1", "Pdgfrb", "Acta2"],
    "fibroblast_meningeal": ["Col1a1", "Dcn", "Lum"],
    "ependymal": ["Foxj1", "Ccdc153"],
    "t_cell_other": ["Cd3e", "Cd79a", "S100a8"],
}
proliferating_genes = ["Mki67", "Top2a", "Cdk1", "Ccnb1", "Ube2c", "Pbk", "Cenpf", "Birc5", "Tpx2", "Hmmr", "Prc1", "Cdca8"]

# GEO sample records (title / treatment fields)
astrocyte_samples = pd.DataFrame(
    [
        ("GSE226207", "GSM7068147_MUC13721", "Intact_1", "Intact"),
        ("GSE226207", "GSM7068148_MUC13722", "3dpi_CTRL_1", "3dpi"),
        ("GSE226207", "GSM7068149_MUC13723", "3dpi_CTRL_2", "3dpi"),
        ("GSE226207", "GSM7068152_MUC13726", "Intact_2", "Intact"),
        ("GSE226207", "GSM7068153_MUC13727", "5dpi_CTRL_1", "5dpi"),
        ("GSE226207", "GSM7068156_MUC13731", "Intact_3", "Intact"),
        ("GSE226207", "GSM7068157_MUC13732", "Intact_4", "Intact"),
        ("GSE226207", "GSM7068158_MUC18415", "5dpi_CTRL_2", "5dpi"),
        ("GSE226207", "GSM7068159_MUC29190", "Intact_5", "Intact"),
        ("GSE226207", "GSM7068160_21L008532", "5dpi_CTRL_3", "5dpi"),
    ]
    + [
        ("GSE148611", f"GSM44751{27 + i}_{name}", name, name.split("_")[1])
        for i, name in enumerate(
            ["Female_saline_1", "Male_saline_1", "Female_saline_2", "Male_saline_2", "Female_saline_3", "Male_saline_3",
             "Female_LPS_1", "Male_LPS_1", "Female_LPS_2", "Male_LPS_2", "Female_LPS_3", "Male_LPS_3"]
        )
    ],
    columns=["dataset", "file_prefix", "sample", "condition"],
)

task_id = "03_glial_states"
run_id = sys.argv[1] if len(sys.argv) > 1 else f"{task_id}_{datetime.now():%Y%m%d-%H%M}"
print(f"task_id={task_id} run_id={run_id}")
run_dir = Path("results") / task_id / run_id
figure_dir = run_dir / "figures"
table_dir = run_dir / "tables"
figure_dir.mkdir(parents=True, exist_ok=True)
table_dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Astrocyte sources: load, QC, doublet scores (Scrublet is per sample by design)
# ---------------------------------------------------------------------------
sample_adatas = []
qc_rows = []
for row in astrocyte_samples.itertuples():
    prefix = Path("data/external") / row.dataset / row.file_prefix
    features = pd.read_csv(f"{prefix}_features.tsv.gz", sep="\t", header=None)
    barcodes = pd.read_csv(f"{prefix}_barcodes.tsv.gz", sep="\t", header=None)[0]
    counts = scipy.io.mmread(f"{prefix}_matrix.mtx.gz").T.tocsr()  # cells x genes
    adata = ad.AnnData(
        counts,
        obs=pd.DataFrame(index=f"{row.sample}_" + barcodes.astype(str)),
        var=pd.DataFrame({"gene_symbol": features[1].values}, index=features[0].values),
    )
    adata.var_names_make_unique()
    adata.obs_names.name = None
    adata.var["mt"] = adata.var["gene_symbol"].str.startswith("mt-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True)
    n_cells_raw = adata.n_obs
    passes_qc = (adata.obs["n_genes_by_counts"] >= min_genes_per_cell) & (adata.obs["pct_counts_mt"] < max_percent_mt)
    adata = adata[passes_qc].copy()
    sc.pp.scrublet(adata, random_state=random_seed)
    adata.obs[["dataset", "sample", "condition"]] = [row.dataset, row.sample, row.condition]
    qc_rows.append((row.dataset, row.sample, n_cells_raw, adata.n_obs, int(adata.obs["predicted_doublet"].sum())))
    sample_adatas.append(adata)

qc_per_sample = pd.DataFrame(qc_rows, columns=["dataset", "sample", "cells_raw", "cells_after_qc", "predicted_doublets"])
qc_per_sample.to_csv(table_dir / "qc_per_sample.csv", index=False)
print(qc_per_sample.to_string())

# Ensembl versions differ between the two datasets: join on gene symbols
for adata in sample_adatas:
    adata.var_names = adata.var["gene_symbol"].values
    adata.var_names_make_unique()
astro_sources = ad.concat(sample_adatas, join="outer", fill_value=0)
astro_sources.X = sp.csr_matrix(astro_sources.X)
astro_sources.layers["counts"] = astro_sources.X.copy()
sc.pp.normalize_total(astro_sources, target_sum=1e4)
sc.pp.log1p(astro_sources)

# ---------------------------------------------------------------------------
# Locate astrocytes: cluster each dataset on its own (injury and LPS differ in composition)
# ---------------------------------------------------------------------------
astro_sources.obs["leiden"] = ""
lineage_score_tables = []
for dataset in astro_sources.obs["dataset"].unique():
    adata_dataset = astro_sources[astro_sources.obs["dataset"] == dataset].copy()
    sc.pp.highly_variable_genes(adata_dataset, n_top_genes=number_of_variable_genes, batch_key="sample")
    sc.pp.pca(adata_dataset, n_comps=number_of_pcs, random_state=random_seed, mask_var="highly_variable")
    sc.pp.neighbors(adata_dataset, n_pcs=number_of_pcs, random_state=random_seed)
    sc.tl.leiden(adata_dataset, resolution=lineage_leiden_resolution, flavor="igraph", n_iterations=2, random_state=random_seed)
    for lineage, genes in lineage_markers.items():
        sc.tl.score_genes(adata_dataset, [g for g in genes if g in adata_dataset.var_names], score_name=f"score_{lineage}")
    score_columns = [f"score_{lineage}" for lineage in lineage_markers]
    cluster_scores = adata_dataset.obs.groupby("leiden", observed=True)[score_columns].mean()
    cluster_scores["n_cells"] = adata_dataset.obs["leiden"].value_counts()
    cluster_scores["mean_doublet_score"] = adata_dataset.obs.groupby("leiden", observed=True)["doublet_score"].mean()
    cluster_scores["top_lineage"] = cluster_scores[score_columns].idxmax(axis=1).str.replace("score_", "")
    cluster_scores.insert(0, "dataset", dataset)
    lineage_score_tables.append(cluster_scores.reset_index())
    astro_sources.obs.loc[adata_dataset.obs_names, "leiden"] = (dataset + "_" + adata_dataset.obs["leiden"].astype(str)).values

    marker_genes = [g for genes in lineage_markers.values() for g in genes if g in adata_dataset.var_names]
    sc.pl.dotplot(adata_dataset, marker_genes, groupby="leiden", show=False)
    plt.savefig(figure_dir / f"lineage_dotplot_{dataset}.png", dpi=150, bbox_inches="tight")
    plt.close()

cluster_lineage_scores = pd.concat(lineage_score_tables)
cluster_lineage_scores.to_csv(table_dir / "cluster_lineage_scores.csv", index=False)
print(cluster_lineage_scores[["dataset", "leiden", "n_cells", "top_lineage", "mean_doublet_score"]].to_string())

# ---------------------------------------------------------------------------
# Pool astrocytes; Harmony over dataset is used for the embedding only (states come from programme scores)
# ---------------------------------------------------------------------------
astrocyte_cluster_ids = [f"{dataset}_{cluster}" for dataset, clusters in astrocyte_clusters.items() for cluster in clusters]
is_astrocyte = astro_sources.obs["leiden"].isin(astrocyte_cluster_ids) & (astro_sources.obs["doublet_score"] < max_doublet_score)
adata_astro = astro_sources[is_astrocyte].copy()
print("astrocytes kept:", adata_astro.n_obs)

sc.pp.highly_variable_genes(adata_astro, n_top_genes=number_of_variable_genes, batch_key="dataset")
sc.pp.pca(adata_astro, n_comps=number_of_pcs, random_state=random_seed, mask_var="highly_variable")
harmony_result = harmonypy.run_harmony(adata_astro.obsm["X_pca"], adata_astro.obs, "dataset", random_state=random_seed)
corrected_pcs = np.asarray(harmony_result.Z_corr)
adata_astro.obsm["X_pca_harmony"] = corrected_pcs if corrected_pcs.shape[0] == adata_astro.n_obs else corrected_pcs.T
sc.pp.neighbors(adata_astro, use_rep="X_pca_harmony", random_state=random_seed)
sc.tl.umap(adata_astro, random_state=random_seed)

# ---------------------------------------------------------------------------
# Reactive programme: within-dataset pseudobulk (sum of raw counts per sample), Welch t-test on log2 CPM
# The sample is the replicate; a gene enters the programme only if it is up in both injury and LPS.
# ---------------------------------------------------------------------------
sample_table = adata_astro.obs.groupby("sample", observed=True).agg(
    dataset=("dataset", "first"), condition=("condition", "first"), n_cells=("sample", "size")
)
sample_table = sample_table[sample_table["n_cells"] >= min_cells_per_pseudobulk]
pseudobulk_counts = np.vstack(
    [np.asarray(adata_astro.layers["counts"][(adata_astro.obs["sample"] == sample).values].sum(axis=0)).ravel() for sample in sample_table.index]
)
log2_cpm = pd.DataFrame(
    np.log2(pseudobulk_counts / pseudobulk_counts.sum(axis=1, keepdims=True) * 1e6 + 1),
    index=sample_table.index,
    columns=adata_astro.var_names,
)
is_expressed = (pseudobulk_counts.sum(axis=0) > 0) & ~adata_astro.var_names.isin(sex_genes)
log2_cpm = log2_cpm.loc[:, is_expressed]

contrasts = {"injury_vs_intact": ("GSE226207", ["3dpi", "5dpi"], ["Intact"]), "lps_vs_saline": ("GSE148611", ["LPS"], ["saline"])}
pseudobulk_de = {}
for contrast_name, (dataset, case_conditions, control_conditions) in contrasts.items():
    in_dataset = sample_table["dataset"] == dataset
    case = log2_cpm[in_dataset & sample_table["condition"].isin(case_conditions)]
    control = log2_cpm[in_dataset & sample_table["condition"].isin(control_conditions)]
    welch = stats.ttest_ind(case, control, equal_var=False)
    de_table = pd.DataFrame({"log2FC": case.mean() - control.mean(), "p": welch.pvalue, "mean_log_cpm": log2_cpm.mean()}).dropna()
    de_table["padj_BH"] = multipletests(de_table["p"], method="fdr_bh")[1]
    de_table.sort_values("p").to_csv(table_dir / f"pseudobulk_de_{contrast_name}.csv")
    pseudobulk_de[contrast_name] = de_table
    print(contrast_name, f"case samples={len(case)} control samples={len(control)}")

shared_vs_specific = pseudobulk_de["injury_vs_intact"].join(pseudobulk_de["lps_vs_saline"], lsuffix="_injury", rsuffix="_lps", how="inner")
up_after_injury = (shared_vs_specific["log2FC_injury"] > 0.5) & (shared_vs_specific["p_injury"] < 0.05)
up_after_lps = (shared_vs_specific["log2FC_lps"] > 0.5) & (shared_vs_specific["p_lps"] < 0.05)
shared_vs_specific["class"] = "none"
shared_vs_specific.loc[up_after_injury & up_after_lps, "class"] = "shared_up"
shared_vs_specific.loc[up_after_injury & ~up_after_lps, "class"] = "injury_specific_up"
shared_vs_specific.loc[~up_after_injury & up_after_lps, "class"] = "lps_specific_up"
shared_vs_specific.sort_values("log2FC_injury", ascending=False).to_csv(table_dir / "shared_vs_specific_genes.csv")

detection_rate = pd.Series(np.asarray((adata_astro.layers["counts"] > 0).mean(axis=0)).ravel(), index=adata_astro.var_names)
shared_up = shared_vs_specific[
    (shared_vs_specific["class"] == "shared_up") & (detection_rate.reindex(shared_vs_specific.index) > min_detection_in_cells)
].copy()
shared_up["weaker_log2FC"] = shared_up[["log2FC_injury", "log2FC_lps"]].min(axis=1)
reactive_shared_genes = shared_up.sort_values("weaker_log2FC", ascending=False).head(n_reactive_signature_genes).index.tolist()
print("reactive_shared programme:", reactive_shared_genes)

# ---------------------------------------------------------------------------
# State calls: thresholds from each dataset's own control cells
# ---------------------------------------------------------------------------
sc.tl.score_genes(adata_astro, reactive_shared_genes, score_name="score_reactive_shared")
sc.tl.score_genes(adata_astro, proliferating_genes, score_name="score_proliferating")
adata_astro.obs["astro_state"] = "unassigned"
for dataset, control in control_condition.items():
    in_dataset = adata_astro.obs["dataset"] == dataset
    is_control = in_dataset & (adata_astro.obs["condition"] == control)
    is_treated = in_dataset & ~is_control
    reactive_threshold = np.percentile(adata_astro.obs.loc[is_control, "score_reactive_shared"], control_percentile)
    proliferating_threshold = np.percentile(adata_astro.obs.loc[is_control, "score_proliferating"], control_percentile)
    above_reactive = in_dataset & (adata_astro.obs["score_reactive_shared"] > reactive_threshold)
    above_proliferating = in_dataset & (adata_astro.obs["score_proliferating"] > proliferating_threshold)

    # Control cells above a threshold are the expected ~1% false positives and stay 'unassigned'
    adata_astro.obs.loc[is_control & ~above_reactive & ~above_proliferating, "astro_state"] = "Astro_homeostatic"
    proliferating_rate_ratio = above_proliferating[is_treated].mean() / max(above_proliferating[is_control].mean(), 1e-6)
    print(dataset, "proliferating rate treated / control:", round(proliferating_rate_ratio, 2))
    if proliferating_rate_ratio > min_proliferating_rate_ratio:
        adata_astro.obs.loc[is_treated & above_proliferating, "astro_state"] = "Astro_proliferating"
    still_unassigned = adata_astro.obs["astro_state"] == "unassigned"
    adata_astro.obs.loc[is_treated & above_reactive & still_unassigned, "astro_state"] = "Astro_reactive_shared"

astrocyte_state_counts = pd.crosstab([adata_astro.obs["dataset"], adata_astro.obs["condition"]], adata_astro.obs["astro_state"])
astrocyte_state_counts.to_csv(table_dir / "astrocyte_state_counts.csv")
print(astrocyte_state_counts.to_string())

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), layout="constrained")
sc.pl.umap(adata_astro, color="astro_state", ax=axes[0], show=False, size=3)
sc.pl.umap(adata_astro, color="score_reactive_shared", ax=axes[1], show=False, size=3, cmap="viridis")
sc.pl.umap(adata_astro, color="score_proliferating", ax=axes[2], show=False, size=3, cmap="viridis")
plt.savefig(figure_dir / "astrocyte_states_umap.png", dpi=200)
plt.close()
captions = {f"lineage_dotplot_{dataset}.png": f"{dataset}: lineage marker genes per Leiden cluster (resolution {lineage_leiden_resolution}); "
            "dot size = fraction of cells detecting the gene, colour = mean log-normalised expression. Astrocyte clusters are chosen from this plot."
            for dataset in astrocyte_clusters}
captions["astrocyte_states_umap.png"] = (f"Pooled astrocytes ({adata_astro.n_obs:,} cells, Harmony over datasets): assigned state, reactive_shared "
                                         f"score and proliferating score. A treated cell gets a state when its score exceeds the {control_percentile}th "
                                         "percentile of its dataset's control cells.")
pd.Series(captions).to_csv(figure_dir / "captions.tsv", sep="\t", header=False)

adata_astro.X = adata_astro.layers["counts"]  # store raw UMI in .X for the reference
del adata_astro.layers["counts"]
adata_astro.uns["run_id"] = run_id
adata_astro.write_h5ad("data/processed/astrocyte_states.h5ad")

# ---------------------------------------------------------------------------
# Microglia: GSE285670 wild-type samples, published populations, doublet scores per sample
# RelA-cKO changes NF-kB signalling, so it would imprint a genotype effect on the states.
# ---------------------------------------------------------------------------
myeloid_counts = scipy.io.mmread("data/processed/GSE285670_myeloid_counts.mtx").T.tocsr()
myeloid_genes = pd.read_csv("data/processed/GSE285670_myeloid_genes.txt", header=None)[0].values
myeloid_meta = pd.read_csv("data/processed/GSE285670_myeloid_meta.csv", index_col="cell")
adata_myeloid = ad.AnnData(myeloid_counts, obs=myeloid_meta, var=pd.DataFrame(index=myeloid_genes))
adata_microglia = adata_myeloid[adata_myeloid.obs["condition"] == "WT"].copy()
adata_microglia.obs["sample"] = adata_microglia.obs["orig.ident"].astype(str)
adata_microglia.obs["published_population"] = adata_microglia.obs["populations"].astype(str)

adata_microglia.obs["doublet_score"] = 0.0
for sample in adata_microglia.obs["sample"].unique():
    sample_cells = adata_microglia[adata_microglia.obs["sample"] == sample].copy()
    sc.pp.scrublet(sample_cells, random_state=random_seed)
    adata_microglia.obs.loc[sample_cells.obs_names, "doublet_score"] = sample_cells.obs["doublet_score"]

microglia_population_counts = pd.crosstab(adata_microglia.obs["sample"], adata_microglia.obs["published_population"])
microglia_population_counts.to_csv(table_dir / "microglia_population_counts.csv")
print(microglia_population_counts.to_string())

adata_microglia.uns["run_id"] = run_id
adata_microglia.write_h5ad("data/processed/microglia_wt.h5ad")
