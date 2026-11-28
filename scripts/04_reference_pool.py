"""Assemble the single-cell reference (raw UMI) used for cell2location, and choose its gene set.

Sources (manuscript Methods, "Single-cell reference"):
  Allen whole-mouse-brain atlas, 10x v3, hippocampal formation, isocortex and striatum: neurons, oligodendrocytes, OPC,
    vascular, other immune, other glia, plus normal-brain astrocytes (Astro_Allen) and microglia (Micro_Allen)
  GSE156444 B16-F10 melanoma cells (Melanoma_F10)
  astrocyte states from script 03 (Astro_reactive_shared, Astro_proliferating; Astro_homeostatic kept for the gene filter)
  GSE285670 wild-type microglial populations from script 03 (Micro_inflammatory = PIM, Micro_DAM, Micro_proliferating = PM;
    Micro_HM and Macrophage_nonMG kept for the gene filter)
Every label is capped at 3,000 cells spread evenly over samples (astrocyte states first balanced across datasets).
The gene set = cell2location's filter_genes on the whole pool (all candidate labels, so state markers are not lost),
intersected with Visium and without mitochondrial genes. The labels used for deconvolution are chosen in script 05.

Input : data/external/allen_wmb_10xv3/{cell_metadata_with_cluster_annotation.csv, WMB-10Xv3-{HPF,Isocortex-1,Isocortex-2,STR}-raw.h5ad}
        data/external/GSE156444/{GSE156444_cell_annotation.txt.gz, GSE156444_scRNA-seq_UMI_raw_counts.txt.gz}
        data/processed/{astrocyte_states,microglia_wt}.h5ad (script 03; .X raw UMI) ; data/processed/visium_genes.txt (script 01)
Output: data/processed/reference_pool.h5ad (.X raw UMI; obs label, source_dataset, sample, lineage)
        data/processed/reference_genes.txt (genes used by cell2location)
        results/04_reference_pool/<run_id>/tables/{allen_qc, cells_per_label_dataset}.csv
Run   : RUN_ID=04_reference_pool_$(date +%Y%m%d-%H%M)
        python scripts/04_reference_pool.py $RUN_ID 2>&1 | tee logs/$RUN_ID.log   (from the repository root)
"""

import sys
from datetime import datetime
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from cell2location.utils.filtering import filter_genes

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
atlas_divisions = ["HPF", "Isocortex", "STR"]  # regions downloaded from the Allen atlas
atlas_cap_per_type = 8000  # first pass: atlas cells per type, stratified over regions of interest
max_percent_mt = {"atlas": 5.0, "tumour": 10.0}
qc_percentiles = (1, 99)  # trim extreme total counts / genes per cell
max_cells_per_label = 3000
max_microglia_doublet_score = 0.25
gene_filter = {"cell_count_cutoff": 5, "cell_percentage_cutoff2": 0.03, "nonz_mean_cutoff": 1.12}  # cell2location defaults
random_seed = 0

task_id = "04_reference_pool"
run_id = sys.argv[1] if len(sys.argv) > 1 else f"{task_id}_{datetime.now():%Y%m%d-%H%M}"
print(f"task_id={task_id} run_id={run_id}")
table_dir = Path("results") / task_id / run_id / "tables"
table_dir.mkdir(parents=True, exist_ok=True)
atlas_dir = Path("data/external/allen_wmb_10xv3")
tumour_dir = Path("data/external/GSE156444")

# ---------------------------------------------------------------------------
# Allen atlas: simplified cell types, stratified subsample per type
# ---------------------------------------------------------------------------
atlas_meta = pd.read_csv(
    atlas_dir / "cell_metadata_with_cluster_annotation.csv",
    low_memory=False,
    dtype=str,
    usecols=["cell_label", "anatomical_division_label", "region_of_interest_acronym", "neurotransmitter", "class", "subclass", "dataset_label"],
)
in_divisions = (atlas_meta["dataset_label"] == "WMB-10Xv3") & atlas_meta["anatomical_division_label"].isin(atlas_divisions)
atlas_meta = atlas_meta[in_divisions].set_index("cell_label")

simple_type_of_subclass = {
    **dict.fromkeys(["Astro-TE NN", "Astro-NT NN", "Astro-OLF NN", "Astro-CB NN", "Bergmann NN"], "Astrocyte"),
    "Oligo NN": "Oligodendrocyte",
    "OPC NN": "OPC",
    "Microglia NN": "Microglia",
    **dict.fromkeys(["BAM NN", "Monocytes NN", "DC NN", "Lymphoid NN"], "Other immune"),
    **dict.fromkeys(["Endo NN", "Peri NN", "SMC NN", "VLMC NN", "ABC NN"], "Vascular"),
    **dict.fromkeys(["Astroependymal NN", "Tanycyte NN", "Ependymal NN", "Hypendymal NN", "CHOR NN", "OEG NN"], "Other glia"),
}
neuron_type_of_transmitter = {"Glut": "Excitatory neuron", "GABA": "Inhibitory neuron", "GABA-Glyc": "Inhibitory neuron"}


def simple_cell_type(row):
    subclass = row["subclass"].split(" ", 1)[1] if isinstance(row["subclass"], str) else None
    if subclass in simple_type_of_subclass:
        return simple_type_of_subclass[subclass]
    if int(row["class"][:2]) < 28:  # classes 01-27 are neurons
        return neuron_type_of_transmitter.get(row["neurotransmitter"], "Other neuron")
    return "Unmapped"


atlas_meta["cell_type_simple"] = atlas_meta.apply(simple_cell_type, axis=1)
# 'Other neuron' (dopaminergic, serotonergic, cholinergic ...) is not in the reference
atlas_meta = atlas_meta[~atlas_meta["cell_type_simple"].isin(["Other neuron", "Unmapped"])]

rng = np.random.default_rng(random_seed)
picked_cells = []
for cell_type, type_meta in atlas_meta.groupby("cell_type_simple"):
    if len(type_meta) <= atlas_cap_per_type:
        picked_cells.append(type_meta.index.to_numpy())
        continue
    fraction = atlas_cap_per_type / len(type_meta)
    for roi, roi_meta in type_meta.groupby("region_of_interest_acronym"):
        n_take = max(1, int(round(len(roi_meta) * fraction)))
        picked_cells.append(rng.choice(roi_meta.index.to_numpy(), size=min(n_take, len(roi_meta)), replace=False))
atlas_selected_meta = atlas_meta.loc[np.concatenate(picked_cells)]

# Read the selected cells from each raw atlas file (all four share the same 32,285 genes); file order is kept
atlas_files = sorted(atlas_dir.glob("WMB-10Xv3-*-raw.h5ad"))
atlas_pieces = []
for atlas_file in atlas_files:
    atlas_backed = ad.read_h5ad(atlas_file, backed="r")
    wanted_rows = np.flatnonzero(atlas_backed.obs_names.isin(atlas_selected_meta.index))
    atlas_piece = atlas_backed[wanted_rows].to_memory()
    atlas_piece.X = sp.csr_matrix(atlas_piece.X)
    atlas_pieces.append(atlas_piece)
    print(atlas_file.name, atlas_backed.n_obs, "->", len(wanted_rows))
atlas = ad.concat(atlas_pieces, join="inner")
atlas.var["gene_symbol"] = atlas_pieces[0].var["gene_symbol"]
atlas.var_names = atlas.var["gene_symbol"].astype(str).values
atlas.var_names_make_unique()
atlas.obs["cell_type_simple"] = atlas_selected_meta.loc[atlas.obs_names, "cell_type_simple"].values
atlas.obs["sample"] = atlas_selected_meta.loc[atlas.obs_names, "anatomical_division_label"].values
atlas.obs["source_dataset"] = "atlas_WMB10Xv3"

# ---------------------------------------------------------------------------
# B16-F10 melanoma cells (GSE156444); genes absent from that matrix were not detected and are set to 0
# ---------------------------------------------------------------------------
tumour_annotation = pd.read_csv(tumour_dir / "GSE156444_cell_annotation.txt.gz", sep="\t", index_col=0)
f10_cells = tumour_annotation.index[tumour_annotation["cell_type"] == "B16F10"]
tumour_umi = pd.read_csv(tumour_dir / "GSE156444_scRNA-seq_UMI_raw_counts.txt.gz", sep="\t", index_col=0)[f10_cells].T
# QC uses every row of the matrix (duplicated symbols made unique); expression keeps the first row of a duplicated symbol
tumour = ad.AnnData(sp.csr_matrix(tumour_umi.to_numpy().astype(np.float32)), obs=pd.DataFrame(index=tumour_umi.index), var=pd.DataFrame(index=tumour_umi.columns))
tumour.var_names_make_unique()
tumour_umi = tumour_umi.loc[:, ~tumour_umi.columns.duplicated()]
tumour.obs["cell_type_simple"] = "Melanoma_F10"
tumour.obs["sample"] = "tumour_GSE156444"
tumour.obs["source_dataset"] = "tumour_GSE156444"

# ---------------------------------------------------------------------------
# Cell QC on the full gene space: mitochondrial fraction, then 1st-99th percentile of counts and genes
# ---------------------------------------------------------------------------
qc_rows = []
for name, adata in [("atlas", atlas), ("tumour", tumour)]:
    adata.var["mt"] = adata.var_names.str.lower().str.startswith("mt-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], inplace=True, percent_top=None)
    passes_mt = adata.obs["pct_counts_mt"] <= max_percent_mt[name]
    counts_range = np.percentile(adata.obs.loc[passes_mt, "total_counts"], qc_percentiles)
    genes_range = np.percentile(adata.obs.loc[passes_mt, "n_genes_by_counts"], qc_percentiles)
    passes_depth = adata.obs["total_counts"].between(*counts_range) & adata.obs["n_genes_by_counts"].between(*genes_range)
    adata.obs["passes_qc"] = passes_mt & passes_depth
    qc_rows.append((name, adata.n_obs, int(adata.obs["passes_qc"].sum()), *counts_range, *genes_range))
allen_qc = pd.DataFrame(qc_rows, columns=["source", "cells", "cells_after_qc", "min_counts", "max_counts", "min_genes", "max_genes"])
allen_qc.to_csv(table_dir / "allen_qc.csv", index=False)
print(allen_qc.to_string())
atlas = atlas[atlas.obs["passes_qc"]].copy()
tumour = tumour[tumour.obs["passes_qc"]].copy()

# Melanoma cells on the atlas gene space
tumour_umi = tumour_umi.loc[tumour.obs_names]
tumour_on_atlas_genes = sp.lil_matrix((tumour.n_obs, atlas.n_vars), dtype=np.float32)
shared_with_atlas = [g for g in tumour_umi.columns if g in atlas.var_names]
tumour_on_atlas_genes[:, atlas.var_names.get_indexer(shared_with_atlas)] = tumour_umi[shared_with_atlas].to_numpy()
tumour = ad.AnnData(tumour_on_atlas_genes.tocsr(), obs=tumour.obs, var=pd.DataFrame(index=atlas.var_names))
allen_and_tumour = ad.concat([atlas, tumour], join="inner")
allen_and_tumour.obs["label"] = allen_and_tumour.obs["cell_type_simple"].astype(str).replace({"Astrocyte": "Astro_Allen", "Microglia": "Micro_Allen"})
allen_and_tumour.obs["lineage"] = allen_and_tumour.obs["cell_type_simple"].astype(str)

# ---------------------------------------------------------------------------
# Glial states from script 03
# ---------------------------------------------------------------------------
astrocytes = sc.read_h5ad("data/processed/astrocyte_states.h5ad")
astrocytes = astrocytes[astrocytes.obs["astro_state"] != "unassigned"].copy()
astrocytes.obs["label"] = astrocytes.obs["astro_state"].astype(str)
astrocytes.obs["source_dataset"] = astrocytes.obs["dataset"].astype(str)
astrocytes.obs["sample"] = astrocytes.obs["dataset"].astype(str) + ":" + astrocytes.obs["sample"].astype(str)
astrocytes.obs["lineage"] = "Astrocyte"

label_of_population = {"HM-like": "Micro_HM", "DAM-like": "Micro_DAM", "PIM": "Micro_inflammatory", "PM": "Micro_proliferating", "Non-MG Myeloid": "Macrophage_nonMG"}
microglia = sc.read_h5ad("data/processed/microglia_wt.h5ad")
microglia = microglia[microglia.obs["doublet_score"] < max_microglia_doublet_score].copy()
microglia.obs["label"] = microglia.obs["published_population"].astype(str).map(label_of_population)
microglia.obs["source_dataset"] = "GSE285670_WT"
microglia.obs["sample"] = "GSE285670:" + microglia.obs["sample"].astype(str)
microglia.obs["lineage"] = np.where(microglia.obs["label"] == "Macrophage_nonMG", "Macrophage", "Microglia")

# ---------------------------------------------------------------------------
# Pool: genes shared by all sources and Visium; <= 3,000 cells per label spread evenly over samples
# ---------------------------------------------------------------------------
visium_genes = set(Path("data/processed/visium_genes.txt").read_text().split())
pool_genes = [g for g in allen_and_tumour.var_names if g in astrocytes.var_names and g in microglia.var_names and g in visium_genes]
print("genes: allen", allen_and_tumour.n_vars, "astrocytes", astrocytes.n_vars, "microglia", microglia.n_vars, "-> shared with Visium", len(pool_genes))

rng = np.random.default_rng(random_seed)


def even_subsample(obs, group_columns, n_total):
    """Pick up to n_total cells spread as evenly as possible over the groups (water-filling)."""
    groups = obs.groupby(group_columns, observed=True).indices
    group_sizes = {group: len(indices) for group, indices in groups.items()}
    quota = dict.fromkeys(group_sizes, 0)
    remaining = min(n_total, sum(group_sizes.values()))
    while remaining > 0:
        open_groups = [group for group in group_sizes if quota[group] < group_sizes[group]]
        share = max(remaining // len(open_groups), 1)
        for group in open_groups:
            take = min(share, group_sizes[group] - quota[group], remaining)
            quota[group] += take
            remaining -= take
            if remaining == 0:
                break
    return np.concatenate([rng.choice(groups[group], size=n, replace=False) for group, n in quota.items() if n > 0])


pool_pieces = []
for source in [allen_and_tumour, astrocytes, microglia]:
    source = source[:, pool_genes]
    source_obs = source.obs[["label", "source_dataset", "sample", "lineage"]].copy()
    for label in source_obs["label"].unique():
        label_obs = source_obs[source_obs["label"] == label]
        # Astrocyte states: balance the two datasets first, then samples within each dataset
        is_astrocyte_state = label.startswith("Astro_") and label != "Astro_Allen"
        group_columns = ["source_dataset", "sample"] if is_astrocyte_state else "sample"
        chosen = even_subsample(label_obs, group_columns, max_cells_per_label)
        pool_pieces.append(
            ad.AnnData(sp.csr_matrix(source[label_obs.index[chosen]].X), obs=label_obs.iloc[chosen], var=pd.DataFrame(index=pool_genes))
        )
reference_pool = ad.concat(pool_pieces)
reference_pool.obs["label"] = reference_pool.obs["label"].astype("category")
reference_pool.obs_names_make_unique()

# cell2location's regression model needs raw counts
values = reference_pool.X.data
assert np.allclose(values, np.round(values)), "the reference must hold raw integer counts"

cells_per_label_dataset = reference_pool.obs.groupby(["label", "source_dataset"], observed=True).agg(
    n_cells=("sample", "size"), n_samples=("sample", "nunique")
)
cells_per_label_dataset.to_csv(table_dir / "cells_per_label_dataset.csv")
print(cells_per_label_dataset.to_string())

# ---------------------------------------------------------------------------
# Gene set for cell2location (one set for every run)
# ---------------------------------------------------------------------------
pool_without_mt = reference_pool[:, ~reference_pool.var_names.str.startswith("mt-")].copy()
reference_genes = [str(gene) for gene in filter_genes(pool_without_mt, **gene_filter)]
print("genes after filter_genes:", len(reference_genes))
Path("data/processed/reference_genes.txt").write_text("\n".join(reference_genes))

reference_pool.uns["run_id"] = run_id
reference_pool.write_h5ad("data/processed/reference_pool.h5ad")
