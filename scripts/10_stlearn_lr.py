"""stLearn ligand-receptor (LR) analysis per tumour-bearing section (C1, C2 = controls; GLV2 = TARA-depleted).

stLearn has two steps that are kept apart:
  Step 1  LR hotspots (st.tl.cci.run): spots whose LR score beats 500 expression-matched background gene pairs (BH). These depend on
          expression and spot neighbourhoods only, not on the deconvolution. This is the evidence for an interaction.
  Step 2  cell-type linking (st.tl.cci.run_cci): counts hotspot spot pairs where type A is in the hotspot and type B in a neighbour,
          tested against a permutation null. It only links an LR to a pair of cell types; stLearn cannot tell direction.
Step 2 is repeated with 1000 permutations x 3 seeds at a fixed thread count (stLearn's numba permutations are not reproducible across
thread layouts); a test is significant when the BH-adjusted median p (within condition x section) is <= 0.05.

Cell-type presence is "proportion > cutoff" over all 15 cell2location labels (never renormalised). Cutoff 0.15 for every label except
Astro_proliferating (rare state), tested at 0.05 and 0.08. stLearn has one global cutoff, so the Astro_proliferating column is multiplied
by 0.15 / cutoff, which makes stLearn's 0.15 test equal "proportion > cutoff" with the same column-wise permutation null. A global 0.05
cutoff is not used because melanoma would then be "present" in most of GLV1, a section without tumour (table presence_spots.csv).

Families used for Figure 6 (melanoma with each glial state; either orientation):
  Melanoma–Astro_proliferating  union of the 0.05 and 0.08 Astro_proliferating cutoffs (0.05 kept when significant there)
  Melanoma–Micro_inflammatory   every label 0.15

Input : data/processed/cell2location_spots.h5ad (script 05; .X raw Visium UMI; obsm means_cell_abundance_w_sf)
        data/raw/VLP156_{A1,D1}/outs/spatial/{tissue_positions.csv, scalefactors_json.json}
Output: data/processed/stlearn_hotspots_<sample>.csv (spot x LR, 1 = Step 1 hotspot)
        data/processed/stlearn_interactions.csv (Step-2-linked LRs per family, per section: significant, min q, spot pairs)
        results/10_stlearn_lr/<run_id>/tables/{lr_summary_<sample>, celltype_cci_replicates, celltype_cci_consensus, seed_agreement,
        presence_spots}.csv
Run   : about 45 min with 8 threads
        RUN_ID=10_stlearn_lr_$(date +%Y%m%d-%H%M)
        NUMBA_NUM_THREADS=8 python -u scripts/10_stlearn_lr.py $RUN_ID 2>&1 | tee logs/$RUN_ID.log
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import stlearn as st
from scipy.stats import false_discovery_control

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
lr_database = "connectomeDB2020_lit"  # literature-supported pairs only
minimum_spots_per_lr = 20
number_of_background_pairs = 500
stlearn_cutoff = 0.15
number_of_permutations = 1000
permutation_seeds = [0, 1, 2]
hotspot_seed = 0
q_cutoff = 0.05
minimum_hotspots_for_cci = 3
number_of_cpus = 8  # fixed thread count (also NUMBA_NUM_THREADS=8)
samples = ["C1", "C2", "GLV2"]  # GLV1 has no tumour
slide_of_sample = {"C1": "VLP156_A1", "C2": "VLP156_A1", "GLV1": "VLP156_D1", "GLV2": "VLP156_D1"}
melanoma = "Melanoma_F10"
astro_prolif = "Astro_proliferating"
# condition -> per-label cutoffs overriding 0.15
conditions = {"state_astro_0.05": {astro_prolif: 0.05}, "state_astro_0.08": {astro_prolif: 0.08}, "state_0.15": {}}
families = {"Melanoma–Astro_proliferating": (astro_prolif, ["state_astro_0.05", "state_astro_0.08"]),
            "Melanoma–Micro_inflammatory": ("Micro_inflammatory", ["state_0.15"])}

task_id = "10_stlearn_lr"
run_id = sys.argv[1] if len(sys.argv) > 1 else f"{task_id}_{datetime.now():%Y%m%d-%H%M}"
print(f"task_id={task_id} run_id={run_id}")
table_dir = Path("results") / task_id / run_id / "tables"
table_dir.mkdir(parents=True, exist_ok=True)

adata_all = sc.read_h5ad("data/processed/cell2location_spots.h5ad")  # .X = raw Visium UMI
abundance = adata_all.obsm["means_cell_abundance_w_sf"].copy()
abundance.columns = [name.replace("meanscell_abundance_w_sf_", "") for name in abundance.columns]
proportions = abundance.div(abundance.sum(axis=1), axis=0)  # over all 15 labels

# Spots called "present" per section at each cutoff (GLV1 = tumour-free negative control)
presence_spots = pd.DataFrame({
    f"{label} > {cutoff}": (proportions[label] > cutoff).groupby(adata_all.obs["sample"]).sum()
    for label, cutoff in [(melanoma, 0.15), (melanoma, 0.05), (astro_prolif, 0.15), (astro_prolif, 0.08), (astro_prolif, 0.05)]
})
presence_spots.insert(0, "spots", adata_all.obs["sample"].value_counts())
presence_spots.to_csv(table_dir / "presence_spots.csv")
print(presence_spots.to_string())

# stLearn splits LR names on "_", so genes containing "_" must go; database in mouse capitalisation
adata_all = adata_all[:, [gene for gene in adata_all.var_names if "_" not in gene]].copy()
ligand_receptor_pairs = st.tl.cci.load_lrs([lr_database], species="mouse")
ligand_receptor_pairs = np.array([pair for pair in ligand_receptor_pairs if all(gene in adata_all.var_names for gene in pair.split("_"))])
print(f"{len(ligand_receptor_pairs)} database LR pairs have both genes in the Visium gene set")

replicate_rows = []
for sample in samples:
    adata = adata_all[adata_all.obs["sample"] == sample].copy()

    # ---- stLearn input: log-normalised expression, spot coordinates in hires-image pixels ----
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    spatial_dir = Path("data/raw") / slide_of_sample[sample] / "outs" / "spatial"
    positions = pd.read_csv(spatial_dir / "tissue_positions.csv").set_index("barcode")
    scalefactors = json.loads((spatial_dir / "scalefactors_json.json").read_text())
    barcodes = adata.obs_names.str.split("_", n=2).str[2]
    adata.obs["imagerow"] = positions.loc[barcodes, "pxl_row_in_fullres"].values * scalefactors["tissue_hires_scalef"]
    adata.obs["imagecol"] = positions.loc[barcodes, "pxl_col_in_fullres"].values * scalefactors["tissue_hires_scalef"]
    adata.uns["spatial"] = {sample: {"scalefactors": scalefactors, "use_quality": "hires"}}

    # ---- Step 1: LR hotspots ----
    st.tl.cci.run(adata, ligand_receptor_pairs, min_spots=minimum_spots_per_lr, distance=None, n_pairs=number_of_background_pairs,
                  n_cpus=number_of_cpus, random_state=hotspot_seed, verbose=False)
    lr_summary = adata.uns["lr_summary"]
    lr_summary.to_csv(table_dir / f"lr_summary_{sample}.csv")
    hotspots = pd.DataFrame((adata.obsm["lr_sig_scores"] > 0).astype(np.int8), index=adata.obs_names, columns=lr_summary.index)
    hotspots.index.name = "spot"
    hotspots.to_csv(f"data/processed/stlearn_hotspots_{sample}.csv")
    print(f"{sample}: {adata.n_obs} spots, {len(lr_summary)} LRs scored, {int(hotspots.values.sum())} hotspot spot x LR entries", flush=True)

    # ---- Step 2: cell-type linking, per condition and seed ----
    for condition_name, overrides in conditions.items():
        spot_props = proportions.loc[adata.obs_names]
        cutoffs = pd.Series({label: overrides.get(label, stlearn_cutoff) for label in spot_props.columns})
        adata.obs["cell_type"] = spot_props.idxmax(axis=1).values  # dominant label, required even in mixture mode
        # Column scaling = per-label cutoff; a never-dominant placeholder column forces stLearn's mixture path (its numba code cannot
        # type pandas Arrow-string arrays otherwise). The placeholder is dropped from the outputs.
        adata.uns["cell_type"] = (spot_props * (stlearn_cutoff / cutoffs)).assign(placeholder_never_dominant=0.0)
        adata.uns["cell_type"].columns = pd.Index(list(adata.uns["cell_type"].columns), dtype=object)
        for seed in permutation_seeds:
            st.tl.cci.run_cci(adata, "cell_type", spot_mixtures=True, min_spots=minimum_hotspots_for_cci, sig_spots=True,
                              cell_prop_cutoff=stlearn_cutoff, p_cutoff=q_cutoff, n_perms=number_of_permutations,
                              n_cpus=number_of_cpus, random_state=seed, verbose=False)
            index_names = ["lr", "type_in_hotspot", "type_in_neighbour"]
            spot_pair_counts = pd.concat({lr: m.stack() for lr, m in adata.uns["per_lr_cci_raw_cell_type"].items()}, names=index_names)
            p_values = pd.concat({lr: m.stack() for lr, m in adata.uns["per_lr_cci_pvals_cell_type"].items()}, names=index_names)
            tests = pd.DataFrame({"n_spot_pairs": spot_pair_counts, "p_value": p_values}).reset_index()
            is_placeholder = (tests["type_in_hotspot"] == "placeholder_never_dominant") | (tests["type_in_neighbour"] == "placeholder_never_dominant")
            tests = tests[(tests["n_spot_pairs"] > 0) & ~is_placeholder]
            replicate_rows.append(tests.assign(condition=condition_name, sample=sample, seed=seed))
            print(f"{sample} {condition_name} seed {seed}: {len(tests)} LR x type pairs with counts", flush=True)

# ---------------------------------------------------------------------------
# Consensus over seeds: median p, BH within condition x section (stLearn itself does not correct)
# ---------------------------------------------------------------------------
replicates = pd.concat(replicate_rows, ignore_index=True)
replicates.to_csv(table_dir / "celltype_cci_replicates.csv", index=False)
keys = ["condition", "sample", "lr", "type_in_hotspot", "type_in_neighbour"]
consensus = replicates.pivot_table(index=keys + ["n_spot_pairs"], columns="seed", values="p_value").add_prefix("p_seed").reset_index()
seed_columns = [f"p_seed{seed}" for seed in permutation_seeds]
consensus["p_median"] = consensus[seed_columns].median(axis=1)
consensus["seeds_agree"] = (consensus[seed_columns] <= q_cutoff).nunique(axis=1) == 1
consensus["p_bh"] = consensus.groupby(["condition", "sample"])["p_median"].transform(
    lambda p: false_discovery_control(p.clip(lower=1 / number_of_permutations)))
consensus.to_csv(table_dir / "celltype_cci_consensus.csv", index=False)
seed_agreement = consensus.groupby(["condition", "sample"]).agg(
    n_tests=("seeds_agree", "size"), share_seeds_agree=("seeds_agree", "mean"), n_significant=("p_bh", lambda q: int((q <= q_cutoff).sum())))
seed_agreement.to_csv(table_dir / "seed_agreement.csv")
print(seed_agreement.to_string())

# ---------------------------------------------------------------------------
# Melanoma–glial state families: per LR x cutoff x section, both orientations pooled
# ---------------------------------------------------------------------------
family_rows = []
for family, (glial_state, family_conditions) in families.items():
    for condition_name in family_conditions:
        is_family = (consensus["condition"] == condition_name) & (
            ((consensus["type_in_hotspot"] == melanoma) & (consensus["type_in_neighbour"] == glial_state))
            | ((consensus["type_in_hotspot"] == glial_state) & (consensus["type_in_neighbour"] == melanoma)))
        for lr, lr_tests in consensus[is_family].groupby("lr"):
            row = {"family": family, "type_a": melanoma, "type_b": glial_state, "lr": lr, "condition": condition_name,
                   "prolif_cutoff": condition_name.removeprefix("state_astro_") if glial_state == astro_prolif else ""}
            for sample in samples:
                section_tests = lr_tests[lr_tests["sample"] == sample]
                is_significant = section_tests["p_bh"] <= q_cutoff
                row[f"{sample}_significant"] = bool(is_significant.any())
                row[f"{sample}_min_q"] = section_tests["p_bh"].min()
                row[f"{sample}_eligible_spot_pairs"] = section_tests["n_spot_pairs"].sum(min_count=1)
                row[f"{sample}_significant_spot_pairs"] = section_tests.loc[is_significant, "n_spot_pairs"].sum()
            family_rows.append(row)
per_cutoff = pd.DataFrame(family_rows)
per_cutoff = per_cutoff[per_cutoff[[f"{sample}_significant" for sample in samples]].any(axis=1)]
# One row per LR: the 0.05 cutoff when significant there, otherwise 0.08
interactions = per_cutoff.sort_values("prolif_cutoff").drop_duplicates(["family", "lr"], keep="first").copy()
significant_at_008 = per_cutoff.loc[per_cutoff["prolif_cutoff"] == "0.08", ["family", "lr"]].apply(tuple, axis=1)
interactions["also_significant_at_0.08"] = interactions[["family", "lr"]].apply(tuple, axis=1).isin(significant_at_008).astype(object)
interactions.loc[interactions["type_b"] != astro_prolif, "also_significant_at_0.08"] = np.nan
interactions.to_csv("data/processed/stlearn_interactions.csv", index=False)
print(interactions.groupby("family").size().to_string())
