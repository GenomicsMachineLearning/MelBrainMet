"""Manuscript Figure 3: cell composition and DE genes of the striatal peritumour (GLV2 vs controls C1, C2).

Panels
  a  estimated cells per spot in the striatal peritumour (cell2location proportion x StarDist nuclei; summed cells / spots), by lineage
  b  share of non-tumour cells per lineage (melanoma excluded), peritumour and distant striatum (>= 3 spot steps), stacked to 100%
  c  non-tumour share per lineage with 95% tile block-bootstrap CI (ratio of sums); distant striatum as open marker
  d  peritumour DE genes (script 08 edgeR QL; FDR < 0.05, |log2FC| >= 1) in manual functional groups, with their expression per lineage in
     the integrated scRNA-seq reference (mean log1p CP10k of the reference cells, z-scored per gene). This only hints at the expressing cell
     type. Grey = replication-dependent histones whose observed peritumour Visium expression is > 8x the reference prediction (signature x
     estimated cells): the cultured, 3'-captured reference does not represent these non-polyadenylated transcripts.
  e  pre-specified neural-function and innate-immune gene modules: pseudobulk log2 CPM of the summed module, relative to the control mean
  f  lineage marker genes screened against the reference signatures: pseudobulk log2 CPM relative to the control mean, tumour and peritumour
Lineages sum cell2location cell types. Descriptive: one section per animal; the CI in c is spatial variability within a section.

Input : data/processed/cell2location_spots.h5ad (script 05; obsm means_cell_abundance_w_sf; .X raw Visium UMI), reference_signatures.csv
        data/processed/reference_pool.h5ad (script 04; .X raw UMI; obs label)
        data/processed/nuclei_per_spot.csv (script 06), spot_regions.csv (script 07), edgeR_peritumour.csv (script 08)
        data/raw/VLP156_{A1,D1}/outs/spatial/tissue_positions.csv (array row / col for the bootstrap tiles)
Output: results/09_peritumour_composition_de/<run_id>/figures/{figure3.pdf, figure3.png, captions.tsv}
        results/09_peritumour_composition_de/<run_id>/tables/{lineage_cells, lineage_share_bootstrap, de_genes_annotated,
        de_gene_reference_expression, gene_modules, marker_screen, lineage_markers}.csv
Run   : RUN_ID=09_peritumour_composition_de_$(date +%Y%m%d-%H%M)
        python -u scripts/09_peritumour_composition_de.py $RUN_ID 2>&1 | tee logs/$RUN_ID.log
"""

import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.lines import Line2D

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
samples = ["C1", "C2", "GLV2"]
control_samples = ["C1", "C2"]
sample_colours = {"C1": "#9ecae1", "C2": "#3182bd", "GLV2": "#d94801"}  # project colours
sample_markers = {"C1": "o", "C2": "s", "GLV2": "D"}
slide_of_sample = {"C1": "VLP156_A1", "C2": "VLP156_A1", "GLV2": "VLP156_D1"}
lineages = {  # cell2location cell types summed per lineage
    "Neurons": ["Excitatory neuron", "Inhibitory neuron"],
    "Astrocytes": ["Astro_Allen", "Astro_proliferating", "Astro_reactive_shared"],
    "Microglia": ["Micro_Allen", "Micro_DAM", "Micro_inflammatory", "Micro_proliferating"],
    "Other immune": ["Other immune"],
    "OPC + oligodendrocytes": ["OPC", "Oligodendrocyte"],
    "Vascular": ["Vascular"],
    "Other glia": ["Other glia"],
    "Melanoma": ["Melanoma_F10"],
}
non_tumour_lineages = [lineage for lineage in lineages if lineage != "Melanoma"]
lineage_colours = {"Neurons": "#56B4E9", "Astrocytes": "#009E73", "Microglia": "#5E3C99", "Other immune": "#CC79A7",
                   "OPC + oligodendrocytes": "#F0E442", "Vascular": "#E69F00", "Other glia": "#BBBBBB", "Melanoma": "#000000"}  # Okabe-Ito
lineage_short = {"Astrocytes": "Astro-\ncytes", "Microglia": "Micro-\nglia", "Other immune": "Other\nimmune", "OPC + oligodendrocytes": "OPC +\noligo.",
                 "Other glia": "Other\nglia"}
distant_min_steps = 3  # distant striatum = striatal supercluster spots >= 3 steps from the tumour
number_of_bootstraps = 1000
tile_rows, tile_cols = 5, 10  # array tiles for the block bootstrap
random_seed = 0
de_fdr = 0.05
de_min_abs_log2fc = 1.0
# Panel d: reference cells normalised to log1p CP10k; each gene z-scored across the 8 lineages, clipped for the colour scale.
reference_target_sum = 1e4
# Grey mask: observed Visium / reference-predicted expression (per 10k, pooled peritumour) above this fold = the reference under-captures the
# gene, so its lineage pattern is not informative. 8x sits just below Hist1h1c (9.1x), so all four histones are flagged; the
# genome-wide 99th percentile (15x) would miss Hist1h1c. The genome-wide percentile of the cut is printed and given in the caption.
capture_max_fold = 8
capture_min_observed_per_10k = 1.0  # genes counted for the genome-wide percentile
reference_z_limit = 2
# Manual functional annotation of the DE genes; every DE gene must appear exactly once
functional_groups = {
    "Antigen presentation": ["Cd74", "H2-D1", "B2m"],
    "Complement / lipid / lysosome": ["Apoe", "C1qc", "Psap", "Laptm4a"],
    "p53 response": ["Cdkn1a", "Mdm2"],
    "Neuronal": ["Hpca", "Nrgn", "Rgs4", "Basp1"],
    "Astrocyte": ["Fam107a", "Mt2"],
    "Melanocyte / pigment": ["Dct", "Tyrp1", "Pmel", "Tyr"],
    "Histones": ["Hist1h1d", "Hist1h1c", "Hist1h2bb", "Hist2h2bb"],
    "Other": ["Spock2", "Marcks", "Clta", "Efhd2", "Fis1", "Cyc1", "Eif4g2", "Lgals1"],
}
# Panel e modules: pre-specified canonical genes for the processes named in the text (not selected from the DE results)
gene_modules = {
    "Synaptic vesicle release": ["Snap25", "Syt1", "Syp", "Cplx1", "Stxbp1", "Syn1"],
    "Glutamatergic postsynapse": ["Camk2a", "Dlg4", "Gria2", "Grin1"],
    "Axonal / cytoskeleton": ["Gap43", "Nefl", "Nefm", "Stmn2", "Mapt"],
    "Striatal neurotransmission": ["Ppp1r1b", "Penk", "Tac1", "Nrgn", "Gad1", "Gad2"],
    "MHC / antigen presentation": ["Cd74", "H2-D1", "H2-K1", "H2-Aa", "H2-Ab1", "B2m"],
    "Complement C1q": ["C1qa", "C1qb", "C1qc"],
    "Apoe": ["Apoe"],
}
neural_modules = ["Synaptic vesicle release", "Glutamatergic postsynapse", "Axonal / cytoskeleton", "Striatal neurotransmission"]
# Panel f candidates per lineage (canonical markers). Kept if the own-lineage signature (max over the lineage's types) is >= 2x every
# other lineage, melanoma included, and the gene has >= 10 UMI summed over the six section x region groups; at most 5 per lineage (highest UMI).
marker_candidates = {
    "Neurons": ["Snap25", "Syt1", "Rbfox3", "Camk2a", "Dlg4", "Gap43", "Nefl", "Stmn2", "Ppp1r1b", "Penk", "Nrgn", "Gad1", "Slc17a7"],
    "Astrocytes": ["Slc1a2", "Slc1a3", "Aldoc", "Fam107a", "Gja1", "Gfap", "Clu", "Aqp4", "Fabp7"],
    "Microglia": ["Hexb", "Csf1r", "Cx3cr1", "P2ry12", "Tmem119", "Tyrobp", "Trem2", "C1qa", "C1qb", "C1qc", "Cxcl10", "Ccl5"],
    "Other immune": ["Cd74", "H2-Aa", "H2-Ab1", "Ptprc", "Cd3e", "Ms4a7", "Lyz2", "Ccr2", "Mrc1"],
    "OPC + oligodendrocytes": ["Pdgfra", "Cspg4", "C1ql1", "Plp1", "Mobp", "Mog", "Cldn11", "Mag", "Mbp"],
    "Vascular": ["Cldn5", "Flt1", "Pecam1", "Rgs5", "Pdgfrb", "Vtn", "Col1a2", "Dcn"],
    "Other glia": [],
}
marker_specificity_ratio = 2.0
marker_min_umi = 10
markers_per_lineage = 5
marker_regions = {"Tumour": "expanded_tumour", "Peritumour": "SC3_within_2_spots"}
pseudocount = 1  # UMI added to each pseudobulk group before CPM
low_count_flag = 5  # groups with fewer UMI for a gene are dotted in the heatmap
heatmap_log2_limit = 3  # colour scale clipped at +/- this
figure_width, figure_height = 7.2, 9.0  # inches, double column

task_id = "09_peritumour_composition_de"
run_id = sys.argv[1] if len(sys.argv) > 1 else f"{task_id}_{datetime.now():%Y%m%d-%H%M}"
run_dir = Path("results") / task_id / run_id
figure_dir, table_dir = run_dir / "figures", run_dir / "tables"
figure_dir.mkdir(parents=True, exist_ok=True)
table_dir.mkdir(parents=True, exist_ok=True)
print(f"task_id={task_id} run_id={run_id}")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6, "axes.titlesize": 6.5, "axes.labelsize": 6, "xtick.labelsize": 5.5,
                     "ytick.labelsize": 5.5, "legend.fontsize": 5.5, "axes.linewidth": 0.5, "pdf.fonttype": 42, "savefig.dpi": 300})

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
adata_all = sc.read_h5ad("data/processed/cell2location_spots.h5ad", backed="r")
abundance = adata_all.obsm["means_cell_abundance_w_sf"].copy()
abundance.columns = [name.replace("meanscell_abundance_w_sf_", "") for name in abundance.columns]
proportion = abundance.div(abundance.sum(axis=1), axis=0)
nuclei = pd.read_csv("data/processed/nuclei_per_spot.csv", index_col="spot")["nuclei_in_spot"]
# Estimated cells = cell2location proportion x StarDist nuclei in the spot
lineage_proportion = pd.DataFrame({lineage: proportion[types].sum(axis=1) for lineage, types in lineages.items()})
lineage_cells = lineage_proportion.mul(nuclei.loc[lineage_proportion.index], axis=0)

regions = pd.read_csv("data/processed/spot_regions.csv", index_col="spot")
signatures = pd.read_csv("data/processed/reference_signatures.csv", index_col=0)
edger_results = pd.read_csv("data/processed/edgeR_peritumour.csv", index_col="gene")

# ---------------------------------------------------------------------------
# Compartments: striatal peritumour (script 07) and distant striatum of the same section
# ---------------------------------------------------------------------------
spot_tables = []
for sample in samples:
    section = regions[regions["sample"] == sample]
    is_peritumour = section["SC3_within_2_spots"].astype(bool)
    is_distant = (section["supercluster"] == "Supercluster_2_Striatum") & (section["steps_from_tumour_any"] >= distant_min_steps)
    compartment = np.select([is_peritumour, is_distant], ["Peritumour", "Distant striatum"], default="other")
    positions = pd.read_csv(Path("data/raw") / slide_of_sample[sample] / "outs" / "spatial" / "tissue_positions.csv", index_col="barcode")
    array_row = positions.loc[section["barcode"], "array_row"].to_numpy()
    array_col = positions.loc[section["barcode"], "array_col"].to_numpy()
    spot_table = pd.DataFrame({"sample": sample, "compartment": compartment,
                               "tile": [f"{r // tile_rows}_{c // tile_cols}" for r, c in zip(array_row, array_col)]}, index=section.index)
    spot_table = spot_table.join(lineage_cells)
    spot_tables.append(spot_table[spot_table["compartment"] != "other"])
spot_table = pd.concat(spot_tables)

# Totals per section x compartment: number of cells (a) and share of non-tumour cells (b, c; ratio of sums = ratio of means)
lineage_totals = spot_table.groupby(["sample", "compartment"])[list(lineages)].sum()
non_tumour_share = lineage_totals[non_tumour_lineages].div(lineage_totals[non_tumour_lineages].sum(axis=1), axis=0)
lineage_cells_table = lineage_totals.add_suffix("_cells").join(non_tumour_share.add_suffix("_non_tumour_share"))
lineage_cells_table.insert(0, "spots", spot_table.groupby(["sample", "compartment"]).size())
lineage_cells_table.to_csv(table_dir / "lineage_cells.csv")
print(lineage_cells_table[["spots"] + [f"{lineage}_cells" for lineage in lineages]].round(0).to_string())
print((non_tumour_share * 100).round(1).to_string())

# 95% block-bootstrap CI of the non-tumour share over array tiles (spatial variability within one section, not between animals)
rng = np.random.default_rng(random_seed)
bootstrap_rows = []
for (sample, compartment_name), group_spots in spot_table.groupby(["sample", "compartment"]):
    tiles = pd.factorize(group_spots["tile"])[0]
    number_of_tiles = tiles.max() + 1
    tile_lineage_cells = np.stack([np.bincount(tiles, weights=group_spots[lineage].to_numpy(), minlength=number_of_tiles)
                                   for lineage in non_tumour_lineages], axis=1)  # tiles x lineages
    picks = rng.integers(0, number_of_tiles, size=(number_of_bootstraps, number_of_tiles))
    boot_cells = tile_lineage_cells[picks].sum(axis=1)  # bootstraps x lineages
    boot_share = boot_cells / boot_cells.sum(axis=1, keepdims=True)
    for lineage_index, lineage in enumerate(non_tumour_lineages):
        bootstrap_rows.append({"sample": sample, "compartment": compartment_name, "lineage": lineage, "spots": len(group_spots),
                               "tiles": number_of_tiles, "share": non_tumour_share.loc[(sample, compartment_name), lineage],
                               "ci_low": np.percentile(boot_share[:, lineage_index], 2.5),
                               "ci_high": np.percentile(boot_share[:, lineage_index], 97.5)})
lineage_share_bootstrap = pd.DataFrame(bootstrap_rows)
lineage_share_bootstrap.to_csv(table_dir / "lineage_share_bootstrap.csv", index=False)

# ---------------------------------------------------------------------------
# DE genes: functional group and expressing lineage in the reference signatures
# ---------------------------------------------------------------------------
is_de = (edger_results["FDR"] < de_fdr) & (edger_results["logFC"].abs() >= de_min_abs_log2fc)
de_genes = edger_results[is_de].copy()
group_of_gene = {gene: group for group, genes in functional_groups.items() for gene in genes}
missing = sorted(set(de_genes.index) - set(group_of_gene))
if missing:  # a silent drop would hide a DE gene from panel d
    raise ValueError(f"DE genes without a functional group: {missing}")
de_genes["functional_group"] = de_genes.index.map(group_of_gene)
# Reference expression per lineage = highest signature within the lineage; used for the panel f marker screen only
lineage_signature_all = pd.DataFrame({lineage: signatures[types].max(axis=1) for lineage, types in lineages.items()})

# ---- Panel d: expression of each DE gene per lineage in the integrated scRNA-seq reference ----
# The cell2location training cells (reference_pool, the 15 labels). Each cell is normalised to CP10k over all reference genes and log1p-transformed; the
# lineage value is the mean over all its cells (pooled labels, so larger labels weigh more). Purely descriptive: no Visium weighting.
reference_pool = sc.read_h5ad("data/processed/reference_pool.h5ad")
s3_labels = [label for types in lineages.values() for label in types]
adata_reference = reference_pool[reference_pool.obs["label"].isin(s3_labels)].copy()
del reference_pool
print(f"reference cells: {adata_reference.n_obs} (cell2location labels), genes: {adata_reference.n_vars}")
sc.pp.normalize_total(adata_reference, target_sum=reference_target_sum)
sc.pp.log1p(adata_reference)
lineage_of_label = {label: lineage for lineage, types in lineages.items() for label in types}
adata_reference.obs["fig_lineage"] = pd.Categorical(adata_reference.obs["label"].astype(str).map(lineage_of_label), categories=list(lineages))
reference_cells_per_lineage = adata_reference.obs["fig_lineage"].value_counts().reindex(list(lineages))
print(reference_cells_per_lineage.to_string())
reference_de = adata_reference[:, de_genes.index]
reference_mean = sc.get.aggregate(reference_de, by="fig_lineage", func="mean")
de_lineage_mean = pd.DataFrame(reference_mean.layers["mean"], index=reference_mean.obs_names, columns=reference_mean.var_names).T[list(lineages)]
de_lineage_z = de_lineage_mean.sub(de_lineage_mean.mean(axis=1), axis=0).div(de_lineage_mean.std(axis=1, ddof=0), axis=0)

# Visium vs reference consistency: observed raw Visium UMI pooled over the peritumour spots of the three sections, against the
# reference prediction sum over spots of cells_t x signature_t,g (the cell2location spot model); both per 10k over the signature genes.
peritumour_spot_ids = spot_table.index[spot_table["compartment"] == "Peritumour"]
type_cells_peritumour = proportion.loc[peritumour_spot_ids].mul(nuclei.loc[peritumour_spot_ids], axis=0).sum(axis=0)
predicted_umi = signatures.mul(type_cells_peritumour[signatures.columns], axis=1).sum(axis=1)
peritumour_counts = adata_all[peritumour_spot_ids, signatures.index].to_memory().X  # raw Visium UMI (sparse)
observed_umi = pd.Series(np.asarray(peritumour_counts.sum(axis=0)).ravel(), index=signatures.index)
reference_capture = pd.DataFrame({"observed_per_10k": observed_umi / observed_umi.sum() * 1e4,
                                  "predicted_per_10k": predicted_umi / predicted_umi.sum() * 1e4})
reference_capture["fold_observed_vs_predicted"] = reference_capture["observed_per_10k"] / reference_capture["predicted_per_10k"]
is_expressed = reference_capture["observed_per_10k"] >= capture_min_observed_per_10k
capture_cut_percentile = (reference_capture.loc[is_expressed, "fold_observed_vs_predicted"] <= capture_max_fold).mean() * 100
print(f"capture: {is_expressed.sum()} genes >= {capture_min_observed_per_10k} per 10k; {capture_max_fold}x cut = "
      f"genome-wide {capture_cut_percentile:.1f}th percentile")
fold_observed_vs_predicted = reference_capture.loc[de_lineage_mean.index, "fold_observed_vs_predicted"]
# Grey only histones above the cut: a known capture artefact. Other under-captured genes keep their (lineage-specific) reference pattern.
is_histone = fold_observed_vs_predicted.index.isin(functional_groups["Histones"])
low_in_reference = (fold_observed_vs_predicted > capture_max_fold) & is_histone
print(f"> {capture_max_fold}x but not greyed (non-histone): {fold_observed_vs_predicted[~is_histone & (fold_observed_vs_predicted > capture_max_fold)].round(1).to_dict()}")
pd.concat([de_lineage_mean.add_prefix("mean_log1p_"), de_lineage_z.add_prefix("z_")], axis=1).assign(
    fold_visium_vs_reference=fold_observed_vs_predicted, low_in_reference=low_in_reference).to_csv(table_dir / "de_gene_reference_expression.csv")

de_genes["reference_top_lineage"] = de_lineage_mean.idxmax(axis=1).where(~low_in_reference, "low in reference")
de_genes["reference_max_mean_log1p"] = de_lineage_mean.max(axis=1)
de_genes["fold_visium_vs_reference"] = fold_observed_vs_predicted
de_genes["low_in_reference"] = low_in_reference
group_order = list(functional_groups)
de_genes["group_rank"] = de_genes["functional_group"].map(group_order.index)
de_genes = de_genes.sort_values(["group_rank", "logFC"], ascending=[True, False]).drop(columns="group_rank")
de_genes.to_csv(table_dir / "de_genes_annotated.csv")
print(de_genes[["functional_group", "logFC", "reference_top_lineage", "reference_max_mean_log1p"]].round(2).to_string())
print(de_lineage_mean.loc[de_genes.index].round(2).to_string())
print(f"tested {len(edger_results)}; FDR < {de_fdr}: {(edger_results['FDR'] < de_fdr).sum()}; DE: {len(de_genes)} (up {(de_genes['logFC'] > 0).sum()})")

# ---------------------------------------------------------------------------
# Pseudobulk per section x region (raw UMI) for panels e and f
# ---------------------------------------------------------------------------
pseudobulk_genes = sorted({gene for genes in gene_modules.values() for gene in genes} |
                          {gene for genes in marker_candidates.values() for gene in genes})
missing_genes = [gene for gene in pseudobulk_genes if gene not in adata_all.var_names]
print(f"genes not in the Visium matrix (dropped): {missing_genes}")
pseudobulk_genes = [gene for gene in pseudobulk_genes if gene in adata_all.var_names]
gene_counts_all = adata_all[:, pseudobulk_genes].to_memory().X  # raw Visium UMI (sparse), spots x genes
spot_regions = regions.loc[adata_all.obs_names]
pseudobulk_rows = []
for region_name, region_column in marker_regions.items():
    for sample in samples:
        in_group = ((spot_regions["sample"] == sample) & spot_regions[region_column].astype(bool)).to_numpy()
        pseudobulk_rows.append(pd.DataFrame({"region": region_name, "sample": sample, "spots": int(in_group.sum()),
                                             "library_size": adata_all.obs.loc[in_group, "nCount_Spatial"].sum(),
                                             "gene": pseudobulk_genes, "counts": np.asarray(gene_counts_all[in_group].sum(axis=0)).ravel()}))
pseudobulk = pd.concat(pseudobulk_rows, ignore_index=True)


def relative_to_controls(table, feature_column):
    """log2 CPM (pseudocount UMI) of each section x region, minus the mean of the two controls in the same region."""
    table = table.copy()
    table["log2_cpm"] = np.log2((table["counts"] + pseudocount) / table["library_size"] * 1e6)
    control_mean = table[table["sample"].isin(control_samples)].groupby(["region", feature_column])["log2_cpm"].mean()
    table = table.join(control_mean.rename("control_log2_cpm"), on=["region", feature_column])
    table["log2_vs_control"] = table["log2_cpm"] - table["control_log2_cpm"]
    return table


# ---- e: modules = summed UMI of the module genes ----
module_of_gene = [(module, gene) for module, genes in gene_modules.items() for gene in genes if gene in pseudobulk_genes]
module_counts = pseudobulk.merge(pd.DataFrame(module_of_gene, columns=["module", "gene"]), on="gene")
module_table = module_counts.groupby(["region", "sample", "spots", "library_size", "module"], as_index=False)["counts"].sum()
module_table = relative_to_controls(module_table, "module")
module_table["genes"] = module_table["module"].map({module: ", ".join(g for m, g in module_of_gene if m == module) for module in gene_modules})
module_table.to_csv(table_dir / "gene_modules.csv", index=False)
print(module_table[module_table["region"] == "Peritumour"].pivot_table(index="module", columns="sample", values="log2_vs_control").round(2))

# ---- f: lineage markers screened against the reference signatures ----
umi_over_groups = pseudobulk.groupby("gene")["counts"].sum()
marker_rows = []
for lineage, candidates in marker_candidates.items():
    for gene in [gene for gene in candidates if gene in pseudobulk_genes and gene in signatures.index]:
        own = lineage_signature_all.loc[gene, lineage]
        best_other = lineage_signature_all.loc[gene].drop(lineage).max()
        marker_rows.append({"lineage": lineage, "gene": gene, "specificity_ratio": own / best_other, "umi_six_groups": umi_over_groups[gene]})
marker_screen = pd.DataFrame(marker_rows)
marker_screen["kept"] = (marker_screen["specificity_ratio"] >= marker_specificity_ratio) & (marker_screen["umi_six_groups"] >= marker_min_umi)
marker_screen.to_csv(table_dir / "marker_screen.csv", index=False)
kept_markers = (marker_screen[marker_screen["kept"]].sort_values("umi_six_groups", ascending=False)
                .groupby("lineage", sort=False).head(markers_per_lineage))
marker_sets = {lineage: kept_markers.loc[kept_markers["lineage"] == lineage, "gene"].tolist() for lineage in non_tumour_lineages}
marker_sets = {lineage: genes for lineage, genes in marker_sets.items() if genes}
print(marker_screen.round(2).to_string())
print(marker_sets)
marker_table = pseudobulk.merge(pd.DataFrame([(l, g) for l, genes in marker_sets.items() for g in genes], columns=["lineage", "gene"]), on="gene")
set_totals = marker_table.groupby(["region", "sample", "spots", "library_size", "lineage"], as_index=False)["counts"].sum()
set_totals["gene"] = "all " + set_totals["lineage"]
lineage_markers = relative_to_controls(pd.concat([marker_table, set_totals], ignore_index=True), "gene")
lineage_markers.to_csv(table_dir / "lineage_markers.csv", index=False)

# ---------------------------------------------------------------------------
# Figure 3
# ---------------------------------------------------------------------------
figure = plt.figure(figsize=(figure_width, figure_height), layout="constrained")
row_top, row_middle, row_bottom = figure.subfigures(3, 1, height_ratios=[1, 1.5, 0.78])
axes_top = row_top.subplots(1, 3, width_ratios=[0.62, 1.0, 1.25])
axes_middle = row_middle.subplots(1, 3, width_ratios=[0.55, 0.95, 0.9])

# ---- a: cells per spot in the peritumour (summed cells / spots, so sections with different peritumour sizes are comparable) ----
ax = axes_top[0]
peritumour_cells_per_spot = lineage_totals.xs("Peritumour", level="compartment").div(
    lineage_cells_table.xs("Peritumour", level="compartment")["spots"], axis=0)
for sample_index, sample in enumerate(samples):
    bottom = 0.0
    for lineage in lineages:
        height = peritumour_cells_per_spot.loc[sample, lineage]
        ax.bar(sample_index, height, bottom=bottom, color=lineage_colours[lineage], width=0.75, edgecolor="white", linewidth=0.3)
        bottom += height
    spots = lineage_cells_table.loc[(sample, "Peritumour"), "spots"]
    ax.text(sample_index, bottom * 1.01, f"{bottom:.1f}\n({spots} spots)", ha="center", va="bottom", fontsize=5)
ax.set_xticks(range(len(samples)), samples)
ax.set_ylabel("Estimated cells per spot (peritumour)")
ax.set_ylim(0, peritumour_cells_per_spot.sum(axis=1).max() * 1.2)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("a  Peritumour cells per spot", loc="left", fontweight="bold")

# ---- b: share of non-tumour cells, stacked to 100% ----
ax = axes_top[1]
compartment_names = ["Peritumour", "Distant striatum"]
bar_positions = []
for compartment_index, compartment_name in enumerate(compartment_names):
    for sample_index, sample in enumerate(samples):
        x = compartment_index * 3.6 + sample_index
        bar_positions.append(x)
        bottom = 0.0
        for lineage in non_tumour_lineages:
            height = 100 * non_tumour_share.loc[(sample, compartment_name), lineage]
            ax.bar(x, height, bottom=bottom, color=lineage_colours[lineage], width=0.8, edgecolor="white", linewidth=0.3)
            if lineage in ("Neurons", "Astrocytes", "Microglia"):  # the three lineages discussed in the text
                ax.text(x, bottom + height / 2, f"{height:.0f}", ha="center", va="center", fontsize=4.8,
                        color="white" if lineage == "Microglia" else "black")
            bottom += height
    ax.text(compartment_index * 3.6 + 1, -0.13, compartment_name, ha="center", va="top", transform=ax.get_xaxis_transform())
ax.set_xticks(bar_positions, samples * 2)
ax.set_ylabel("Share of non-tumour cells (%)")
ax.set_ylim(0, 100)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("b  Non-tumour composition", loc="left", fontweight="bold")

# ---- c: non-tumour share per lineage with CI ----
ax = axes_top[2]
sample_offsets = {"C1": -0.22, "C2": 0.0, "GLV2": 0.22}
share_lookup = lineage_share_bootstrap.set_index(["sample", "compartment", "lineage"])
for lineage_index, lineage in enumerate(non_tumour_lineages):
    for sample in samples:
        row = share_lookup.loc[(sample, "Peritumour", lineage)]
        distant = share_lookup.loc[(sample, "Distant striatum", lineage)]
        x = lineage_index + sample_offsets[sample]
        ax.errorbar(x, 100 * row["share"], yerr=[[100 * (row["share"] - row["ci_low"])], [100 * (row["ci_high"] - row["share"])]],
                    fmt=sample_markers[sample], color=sample_colours[sample], markersize=3, elinewidth=0.7, capsize=0)
        ax.plot(x, 100 * distant["share"], sample_markers[sample], markerfacecolor="none", markeredgecolor=sample_colours[sample],
                markersize=3, markeredgewidth=0.6)
ax.set_xticks(range(len(non_tumour_lineages)), [lineage_short.get(name, name) for name in non_tumour_lineages])
ax.set_ylabel("Share of non-tumour cells (%)")
ax.set_xlim(-0.6, len(non_tumour_lineages) - 0.4)
ax.set_ylim(0, None)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("c  Lineage share, 95% CI", loc="left", fontweight="bold")
legend_handles = [Line2D([], [], marker=sample_markers[s], color=sample_colours[s], linestyle="none", markersize=3, label=s) for s in samples]
legend_handles += [Line2D([], [], marker="o", color="0.3", linestyle="none", markersize=3, label="peritumour"),
                   Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor="0.3", linestyle="none", markersize=3, label="distant")]
ax.legend(handles=legend_handles, loc="upper right", frameon=False, ncol=2, handletextpad=0.2, columnspacing=0.6)

lineage_handles = [plt.Rectangle((0, 0), 1, 1, color=lineage_colours[lineage]) for lineage in lineages]
row_top.legend(lineage_handles, list(lineages), loc="outside lower center", ncol=8, frameon=False, handlelength=1, columnspacing=1.0)

# ---- d: DE genes by function + reference lineage expression ----
ax_bar, ax_heat = axes_middle[0], axes_middle[1]
y_positions = np.arange(len(de_genes))[::-1]
ax_bar.barh(y_positions, de_genes["logFC"], color=np.where(de_genes["logFC"] > 0, "#B2182B", "#2166AC"), height=0.75)
ax_bar.axvline(0, color="black", linewidth=0.4)
ax_bar.set_yticks(y_positions, de_genes.index, fontstyle="italic", fontsize=5)
ax_bar.set_ylim(-0.6, len(de_genes) - 0.4)
ax_bar.set_xlabel("log2 fold change\nGLV2 vs C1 + C2")
ax_bar.spines[["top", "right"]].set_visible(False)
ax_bar.set_title("d  Peritumour DE genes by function", loc="left", fontweight="bold")
group_sizes = de_genes["functional_group"].value_counts().reindex(group_order).dropna().astype(int)
# Genes too low in the reference are masked (grey) and labelled
z_values = de_lineage_z.loc[de_genes.index].mask(de_genes["low_in_reference"], axis=0)
z_colourmap = plt.get_cmap("RdBu_r").copy()
z_colourmap.set_bad("0.88")
heat = ax_heat.imshow(z_values.to_numpy(), aspect="auto", cmap=z_colourmap, vmin=-reference_z_limit, vmax=reference_z_limit,
                      extent=(-0.5, len(lineages) - 0.5, -0.5, len(de_genes) - 0.5))
for row_index, gene in enumerate(de_genes.index):
    if de_genes.loc[gene, "low_in_reference"]:
        fold_under = de_genes.loc[gene, "fold_visium_vs_reference"]
        ax_heat.text((len(lineages) - 1) / 2, len(de_genes) - 1 - row_index, f"low in reference (Visium {fold_under:.0f}x)", ha="center",
                     va="center", fontsize=4.8, color="0.25")
ax_heat.axvline(len(lineages) - 1.5, color="black", linewidth=0.6)  # melanoma separated from the brain lineages
boundary = len(de_genes)
for group, size in group_sizes.items():
    top = boundary - 0.5
    boundary -= size
    ax_bar.axhline(boundary - 0.5, color="0.6", linewidth=0.3)
    ax_heat.axhline(boundary - 0.5, color="white", linewidth=0.6)
    ax_heat.text(len(lineages) - 0.3, (top + boundary - 0.5) / 2, group.replace(" / lysosome", "\n/ lysosome"), va="center", ha="left", fontsize=5)
ax_heat.set_xticks(range(len(lineages)), [lineage_short.get(name, name).replace("-\n", "").replace("\n", " ") for name in lineages], rotation=45, ha="right")
ax_heat.set_yticks([])
colourbar = row_middle.colorbar(heat, ax=ax_heat, location="bottom", shrink=0.5, aspect=15, pad=0.02)
colourbar.set_label("Reference expression, z-score per gene\n(mean log1p CP10k per lineage)", fontsize=5)
colourbar.ax.tick_params(labelsize=5)

# ---- e: neural-function and immune modules, peritumour ----
ax = axes_middle[2]
module_names = list(gene_modules)
peritumour_modules = module_table[module_table["region"] == "Peritumour"].set_index(["module", "sample"])
y_of_module = {module: len(module_names) - 1 - index for index, module in enumerate(module_names)}
ax.axvline(0, color="black", linewidth=0.4)
ax.axhspan(y_of_module[neural_modules[-1]] - 0.5, len(module_names) - 0.5, color="#56B4E9", alpha=0.12, linewidth=0)
for module in module_names:
    for sample in samples:
        value = peritumour_modules.loc[(module, sample), "log2_vs_control"]
        ax.plot(value, y_of_module[module] + sample_offsets[sample] * 0.9, sample_markers[sample], color=sample_colours[sample],
                markersize=3.5 if sample == "GLV2" else 3)
ax.set_yticks(list(y_of_module.values()), [module.replace(" / ", " /\n") if len(module) > 22 else module for module in module_names])
ax.set_ylim(-0.6, len(module_names) - 0.4)
ax.set_xlabel("log2 CPM relative to control mean\n(summed module, peritumour)")
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("e  Gene modules, peritumour", loc="left", fontweight="bold")
ax.text(0.98, y_of_module[neural_modules[0]] + 0.3, "neural", transform=ax.get_yaxis_transform(), ha="right", va="center",
        fontsize=5, color="#1f6f9f")
ax.text(0.98, y_of_module["MHC / antigen presentation"] + 0.3, "immune", transform=ax.get_yaxis_transform(), ha="right", va="center",
        fontsize=5, color="0.3")

# ---- f: lineage marker heatmap (same lineages as d; columns = marker-set total, then its genes) ----
ax = row_bottom.subplots()
column_genes, group_spans = [], []
for lineage, genes in marker_sets.items():
    group_spans.append((lineage, len(column_genes), len(column_genes) + len(genes) + 1))
    column_genes += ["all " + lineage] + genes
row_keys = [(region_name, sample) for region_name in marker_regions for sample in samples]
heat_values = lineage_markers.pivot_table(index=["region", "sample"], columns="gene", values="log2_vs_control").loc[row_keys, column_genes]
heat_counts = lineage_markers.pivot_table(index=["region", "sample"], columns="gene", values="counts").loc[row_keys, column_genes]
marker_heat = ax.imshow(heat_values.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-heatmap_log2_limit, vmax=heatmap_log2_limit)
low_rows, low_cols = np.nonzero(heat_counts.to_numpy() < low_count_flag)
ax.scatter(low_cols, low_rows, s=1.5, color="0.15", linewidths=0)
ax.set_xticks(range(len(column_genes)), ["all" if gene.startswith("all ") else gene for gene in column_genes], rotation=90, fontsize=5)
for tick, gene in zip(ax.get_xticklabels(), column_genes):
    tick.set_fontweight("bold" if gene.startswith("all ") else "normal")
    tick.set_fontstyle("normal" if gene.startswith("all ") else "italic")
ax.set_yticks(range(len(row_keys)), [f"{sample}  {region_name}" for region_name, sample in row_keys])
ax.axhline(len(samples) - 0.5, color="black", linewidth=0.8)
for lineage, start, stop in group_spans:
    ax.axvline(start - 0.5, color="white", linewidth=1.2)
    ax.text((start + stop - 1) / 2, -0.7, lineage_short.get(lineage, lineage).replace("-\n", "").replace("\n", " "), ha="center", va="bottom", fontsize=5.5,
            color="black")
ax.set_title("f  Lineage marker genes, GLV2 vs controls", loc="left", fontweight="bold", pad=10)
marker_colourbar = row_bottom.colorbar(marker_heat, ax=ax, location="right", shrink=0.8, aspect=12, pad=0.01)
marker_colourbar.set_label("log2 CPM relative to\ncontrol mean (same region)", fontsize=5)
marker_colourbar.ax.tick_params(labelsize=5)

figure.savefig(figure_dir / "figure3.pdf")
figure.savefig(figure_dir / "figure3.png", dpi=200)
plt.close(figure)

peritumour_spots = lineage_cells_table.xs("Peritumour", level="compartment")["spots"]
distant_spots = lineage_cells_table.xs("Distant striatum", level="compartment")["spots"]
(figure_dir / "captions.tsv").write_text(
    "figure3.png\t"
    f"Figure 3. (a) Estimated cells per spot (cell2location proportion x StarDist nuclei; summed cells / spots) in the striatal peritumour "
    f"(1-2 spot steps from the tumour; {'/'.join(map(str, peritumour_spots))} spots in C1/C2/GLV2), stacked by lineage. (b) Share of non-tumour "
    f"cells (melanoma excluded) per lineage in the peritumour and in distant striatum of the same section (>= {distant_min_steps} steps; "
    f"{'/'.join(map(str, distant_spots))} spots); numbers = % neurons, astrocytes, microglia. (c) Non-tumour share per lineage, filled = peritumour "
    f"with 95% CI from {number_of_bootstraps} block bootstraps of {tile_rows} x {tile_cols} array tiles (ratio of sums; spatial variability within "
    f"one section, n = 1 animal per section); open = distant striatum. (d) The {len(de_genes)} peritumour DE genes (edgeR QL, 3 spot pools "
    f"per section, {len(edger_results)} genes tested; FDR < {de_fdr} BH, |log2FC| >= {de_min_abs_log2fc:g}), manual functional groups; heatmap = "
    f"expression of the DE genes in the integrated scRNA-seq reference, by lineage (mean log1p CP10k of pooled reference cells, "
    f"{adata_reference.n_obs:,} cells; z-scored per gene, clipped at +/-{reference_z_limit}; grey = replication-dependent histones low in the reference: observed peritumour Visium "
    f"expression > {capture_max_fold:g}x the reference prediction (signature x estimated cells, pooled peritumour; genome-wide "
    f"{capture_cut_percentile:.0f}th percentile), so the reference does not represent these transcripts in the tissue; label = fold). This indicates which cell types likely express each gene. (e) Pre-specified gene modules, peritumour pseudobulk: log2 CPM "
    f"(pseudocount {pseudocount} UMI) of the summed module relative to the mean of C1 and C2; one point per section. (f) Lineage marker genes "
    f"(same lineages as d; own-lineage signature >= {marker_specificity_ratio:g}x every other lineage incl. melanoma, >= {marker_min_umi} UMI, "
    f"top {markers_per_lineage} by UMI) in tumour and peritumour, log2 CPM relative to the control mean in the same region; 'all' = summed set; "
    f"dots = < {low_count_flag} UMI; scale clipped at +/-{heatmap_log2_limit}. Descriptive; one section per animal.\n")
print(f"Wrote {figure_dir / 'figure3.pdf'}")
