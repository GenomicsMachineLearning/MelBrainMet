"""Estimate cell-type abundance per Visium spot with cell2location (manuscript Methods, "Cell-type estimation").

Labels (15): Allen excitatory / inhibitory neurons, oligodendrocytes, OPC, vascular, other immune, other glia, Astro_Allen,
Micro_Allen; Melanoma_F10; Astro_reactive_shared, Astro_proliferating; Micro_DAM, Micro_inflammatory, Micro_proliferating.
Reference signatures: negative-binomial regression on raw counts, reference sample as batch (250 epochs).
Spatial mapping: raw Visium UMI, section (C1, C2, GLV1, GLV2) as batch, 5 expected cells per spot, detection alpha 20,
10,000 full-batch epochs, 1,000 posterior samples, seed 0.

Input : data/processed/reference_pool.h5ad, reference_genes.txt (script 04; raw UMI)
        data/processed/visium_counts.mtx, visium_genes.txt, visium_spots.csv (script 01; raw UMI, genes x spots)
Output: data/processed/cell2location_spots.h5ad (.X raw UMI; obsm means/q05/q95/stds_cell_abundance_w_sf)
        results/05_cell2location/<run_id>/tables/{reference_signatures, cells_per_label, run_summary}.csv
        results/05_cell2location/<run_id>/figures/elbo_history.png
Run   : needs a GPU (about 95 min on an A100); see scripts/05_cell2location.sbatch
        RUN_ID=05_cell2location_$(date +%Y%m%d-%H%M); python scripts/05_cell2location.py $RUN_ID
"""

import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scvi
import torch
from cell2location.models import Cell2location, RegressionModel

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
deconvolution_labels = [
    "Excitatory neuron", "Inhibitory neuron", "Oligodendrocyte", "OPC", "Other glia", "Vascular", "Other immune", "Melanoma_F10",
    "Astro_Allen", "Micro_Allen",
    "Astro_reactive_shared", "Astro_proliferating",
    "Micro_DAM", "Micro_inflammatory", "Micro_proliferating",
]
reference_epochs = 250
spatial_epochs = 10000  # ELBO change over the last 2,000 epochs is reported to show convergence
n_cells_per_location = 5
detection_alpha = 20
n_posterior_samples = 1000
random_seed = 0

task_id = "05_cell2location"
run_id = sys.argv[1] if len(sys.argv) > 1 else f"{task_id}_{datetime.now():%Y%m%d-%H%M}"
print(f"task_id={task_id} run_id={run_id}")
run_dir = Path("results") / task_id / run_id
figure_dir = run_dir / "figures"
table_dir = run_dir / "tables"
model_dir = run_dir / "models"
for directory in [figure_dir, table_dir, model_dir]:
    directory.mkdir(parents=True, exist_ok=True)
scvi.settings.seed = random_seed
torch.set_float32_matmul_precision("high")
reference_genes = Path("data/processed/reference_genes.txt").read_text().split("\n")

# ---------------------------------------------------------------------------
# Reference signatures
# ---------------------------------------------------------------------------
reference_pool = sc.read_h5ad("data/processed/reference_pool.h5ad")
adata_ref = reference_pool[reference_pool.obs["label"].astype(str).isin(deconvolution_labels), reference_genes].copy()
adata_ref.obs["label"] = adata_ref.obs["label"].astype(str).astype("category")
cells_per_label = adata_ref.obs["label"].value_counts()
cells_per_label.to_csv(table_dir / "cells_per_label.csv")
print(cells_per_label.to_string())

start_time = time.time()
RegressionModel.setup_anndata(adata_ref, batch_key="sample", labels_key="label")
reference_model = RegressionModel(adata_ref)
reference_model.train(max_epochs=reference_epochs, batch_size=2500, train_size=1, lr=0.002, accelerator="gpu")
adata_ref = reference_model.export_posterior(adata_ref, sample_kwargs={"num_samples": n_posterior_samples, "batch_size": 2500})
reference_model.save(str(model_dir / "reference"), overwrite=True, save_anndata=False)
factor_names = adata_ref.uns["mod"]["factor_names"]
reference_signatures = adata_ref.varm["means_per_cluster_mu_fg"][[f"means_per_cluster_mu_fg_{label}" for label in factor_names]].copy()
reference_signatures.columns = factor_names
reference_signatures.to_csv(table_dir / "reference_signatures.csv")
reference_signatures.to_csv("data/processed/reference_signatures.csv")  # read by scripts 09 and 11

# ---------------------------------------------------------------------------
# Spatial mapping on raw Visium UMI (all spots, same genes)
# ---------------------------------------------------------------------------
visium_counts = scipy.io.mmread("data/processed/visium_counts.mtx").T.tocsr()  # spots x genes
visium_genes = Path("data/processed/visium_genes.txt").read_text().split()
visium_spots = pd.read_csv("data/processed/visium_spots.csv", index_col="spot")
adata_vis = ad.AnnData(visium_counts, obs=visium_spots, var=pd.DataFrame(index=visium_genes))
adata_vis = adata_vis[:, reference_genes].copy()
genes_in_both = adata_vis.var_names.intersection(reference_signatures.index)
adata_vis = adata_vis[:, genes_in_both].copy()
reference_signatures = reference_signatures.loc[genes_in_both]
adata_vis.obs["sample"] = adata_vis.obs["sample"].astype(str)
print("spots", adata_vis.n_obs, "genes", adata_vis.n_vars)

Cell2location.setup_anndata(adata_vis, batch_key="sample")
spatial_model = Cell2location(
    adata_vis, cell_state_df=reference_signatures, N_cells_per_location=n_cells_per_location, detection_alpha=detection_alpha
)
spatial_model.train(max_epochs=spatial_epochs, batch_size=None, train_size=1, accelerator="gpu")
adata_vis = spatial_model.export_posterior(adata_vis, sample_kwargs={"num_samples": n_posterior_samples, "batch_size": adata_vis.n_obs})
spatial_model.save(str(model_dir / "spatial"), overwrite=True, save_anndata=False)

# ---------------------------------------------------------------------------
# Convergence and outputs
# ---------------------------------------------------------------------------
reference_elbo = reference_model.history["elbo_train"].to_numpy().ravel()
spatial_elbo = spatial_model.history["elbo_train"].to_numpy().ravel()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), layout="constrained")
axes[0].plot(reference_elbo[20:], linewidth=0.75)
axes[0].set(title="Reference regression", xlabel="Epoch", ylabel="ELBO loss")
axes[1].plot(spatial_elbo[1000:], linewidth=0.75)
axes[1].set(title="Spatial mapping (from epoch 1,000)", xlabel="Epoch", ylabel="ELBO loss")
plt.savefig(figure_dir / "elbo_history.png", dpi=200)
plt.close()
(figure_dir / "captions.tsv").write_text(
    f"elbo_history.png\tcell2location training loss (negative ELBO). Left: reference regression, {reference_epochs} epochs from epoch 20. "
    f"Right: spatial mapping, {spatial_epochs:,} full-batch epochs from epoch 1,000; a flat tail indicates convergence.\n")

elbo_tail = spatial_elbo[-2000:]
run_summary = pd.Series({
    "reference_cells": adata_ref.n_obs,
    "genes": adata_vis.n_vars,
    "spots": adata_vis.n_obs,
    "final_spatial_elbo": spatial_elbo[-1],
    "elbo_change_last_2000_epochs_pct": (elbo_tail[-1] - elbo_tail[0]) / abs(elbo_tail[0]) * 100,
    "minutes": round((time.time() - start_time) / 60, 1),
})
run_summary.to_csv(table_dir / "run_summary.csv", header=["value"])
print(run_summary.to_string())

adata_vis.uns["run_id"] = run_id
adata_vis.write_h5ad("data/processed/cell2location_spots.h5ad")
