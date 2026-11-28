"""Define the tumour, its 1-2 spot ring and the striatal peritumour in each section (manuscript Methods, "Tissue compartments").

Tumour: a section-relative half-maximum of the cell2location melanoma proportion, as a fixed-point loop starting from 0.15:
  background = median melanoma proportion of spots >= 5 neighbour steps from the current tumour
  plateau    = 75th percentile inside the current tumour
  cutoff     = background + 0.5 x (plateau - background); tumour = spots >= cutoff with >= 1 tumour neighbour
until no spot changes. A section has a tumour only if >= 10 connected spots exceed the 99th percentile of tumour-free GLV1.
Enclosed non-tumour spots are flagged (tumour_hole) but not filled.
Ring: spots 1-2 neighbour steps outside the tumour, each classified as striatal grey matter, cortical grey matter or white
matter by Pearson correlation with same-section supercluster centroids. The centroids use the top 50 Wilcoxon markers per
supercluster, excluding genes with a higher mean in the tumour. Striatal peritumour = striatal ring spots
(GLV2 has no cortical tumour border, so cortex is not comparable between conditions).
Spots are neighbours when their centres lie within 1.1 x the median nearest-spot spacing (the hexagonal Visium grid).

Input : data/processed/visium_spots.csv (script 01: sample, barcode, Seurat supercluster)
        data/processed/cell2location_spots.h5ad (script 05: .X raw UMI; obsm means_cell_abundance_w_sf)
        data/raw/VLP156_{A1,D1}/outs/spatial (tissue_positions.csv in full-resolution pixels, hires H&E, scalefactors)
Output: data/processed/spot_regions.csv (per spot: melanoma_proportion, expanded_tumour, tumour_hole, steps_from_tumour_any,
        signed_steps, ring_supercluster, peritumour_class, SC3_within_2_spots = striatal peritumour, region)
        results/07_tumour_regions/<run_id>/tables/{tumour_summary, region_counts, classifier_markers}.csv
        results/07_tumour_regions/<run_id>/figures/regions_on_he.png
Run   : RUN_ID=07_tumour_regions_$(date +%Y%m%d-%H%M)
        python scripts/07_tumour_regions.py $RUN_ID 2>&1 | tee logs/$RUN_ID.log   (from the repository root)
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
halfmax_fraction = 0.5
start_cutoff = 0.15
background_min_steps = 5
plateau_quantile = 0.75  # works for the small GLV2 tumour, which has few interior spots
max_iterations = 50
presence_quantile = 0.99  # of melanoma proportion in tumour-free GLV1
presence_min_spots = 10
ring_steps = 2
neighbour_radius = 1.1  # x median spot spacing
markers_per_class = 50
marker_min_log2fc = 0.5
marker_max_padj = 0.01
tissue_class_of_supercluster = {
    "Supercluster_2_Striatum": "grey matter (striatal)",
    "Supercluster_1_Neurons": "grey matter (cortical)",
    "Supercluster_4_Oligodendrocytes": "white matter",
}
tumour_samples = ["C1", "C2", "GLV2"]
all_samples = ["C1", "C2", "GLV2", "GLV1"]

task_id = "07_tumour_regions"
run_id = sys.argv[1] if len(sys.argv) > 1 else f"{task_id}_{datetime.now():%Y%m%d-%H%M}"
print(f"task_id={task_id} run_id={run_id}")
run_dir = Path("results") / task_id / run_id
figure_dir = run_dir / "figures"
table_dir = run_dir / "tables"
figure_dir.mkdir(parents=True, exist_ok=True)
table_dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Inputs: melanoma proportion, log-normalised expression, full-resolution spot centres
# ---------------------------------------------------------------------------
regions = pd.read_csv("data/processed/visium_spots.csv", index_col="spot")
adata = sc.read_h5ad("data/processed/cell2location_spots.h5ad")  # .X = raw Visium UMI
adata = adata[regions.index].copy()
abundance = adata.obsm["means_cell_abundance_w_sf"].copy()
abundance.columns = [name.replace("meanscell_abundance_w_sf_", "") for name in abundance.columns]
regions["melanoma_proportion"] = (abundance["Melanoma_F10"] / abundance.sum(axis=1)).to_numpy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

regions[["x", "y"]] = np.nan
for slide in regions["slide"].unique():
    positions = pd.read_csv(Path("data/raw") / slide / "outs" / "spatial" / "tissue_positions.csv").set_index("barcode")
    in_slide = regions["slide"] == slide
    regions.loc[in_slide, ["x", "y"]] = positions.loc[regions.loc[in_slide, "barcode"], ["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy()


def bfs_steps(start_mask, neighbours):
    """Graph distance (in spots) from start_mask through any spot."""
    steps = np.full(len(neighbours), np.inf)
    steps[start_mask] = 0
    frontier = np.where(start_mask)[0]
    step = 0
    while len(frontier):
        step += 1
        reached = {j for i in frontier for j in neighbours[i] if np.isinf(steps[j])}
        frontier = np.array(sorted(reached), dtype=int)
        steps[frontier] = step
    return steps


def halfmax_tumour(signal, neighbours):
    """Fixed-point half-maximum tumour; returns the tumour mask, cutoff, background, plateau and iterations used."""
    cutoff, background, plateau = start_cutoff, np.nan, np.nan
    tumour = np.zeros(len(signal), dtype=bool)
    for iteration in range(1, max_iterations + 1):
        above = signal >= cutoff
        new_tumour = above & np.array([above[n].any() for n in neighbours])  # isolated spots are dropped
        if not new_tumour.any() or (new_tumour == tumour).all():
            return new_tumour, cutoff, background, plateau, iteration
        tumour = new_tumour
        background = np.median(signal[bfs_steps(tumour, neighbours) >= background_min_steps])
        plateau = np.quantile(signal[tumour], plateau_quantile)
        cutoff = background + halfmax_fraction * (plateau - background)
    return tumour, cutoff, background, plateau, max_iterations


# ---------------------------------------------------------------------------
# Neighbour graph per section; presence threshold from tumour-free GLV1
# ---------------------------------------------------------------------------
neighbours_of_sample = {}
for sample in all_samples:
    xy = regions.loc[regions["sample"] == sample, ["x", "y"]].to_numpy()
    tree = cKDTree(xy)
    spacing = np.median(tree.query(xy, k=2)[0][:, 1])
    neighbours_of_sample[sample] = [[j for j in tree.query_ball_point(point, spacing * neighbour_radius) if j != i] for i, point in enumerate(xy)]
presence_cutoff = regions.loc[regions["sample"] == "GLV1", "melanoma_proportion"].quantile(presence_quantile)
print(f"presence cutoff (GLV1 {presence_quantile:.0%} quantile of melanoma proportion): {presence_cutoff:.3f}")

# ---------------------------------------------------------------------------
# Tumour per section
# ---------------------------------------------------------------------------
regions["expanded_tumour"] = False  # historical column name used by the downstream scripts
regions["tumour_hole"] = False
regions["steps_from_tumour_any"] = np.inf
regions["signed_steps"] = np.inf
summary_rows = []
for sample in all_samples:
    section = regions[regions["sample"] == sample]
    neighbours = neighbours_of_sample[sample]
    melanoma = section["melanoma_proportion"].to_numpy()
    edge_counts = list(map(len, neighbours))
    adjacency = csr_matrix(
        (np.ones(sum(edge_counts)), (np.repeat(np.arange(len(neighbours)), edge_counts), np.concatenate(neighbours))),
        shape=(len(neighbours), len(neighbours)),
    )

    above_presence = np.where(melanoma > presence_cutoff)[0]
    _, cluster_labels = connected_components(adjacency[above_presence][:, above_presence], directed=False)
    largest_cluster = np.bincount(cluster_labels).max() if len(above_presence) else 0
    has_tumour = largest_cluster >= presence_min_spots

    tumour, cutoff, background, plateau, iterations = halfmax_tumour(melanoma, neighbours)
    if not has_tumour:
        tumour = np.zeros(len(melanoma), dtype=bool)

    # Holes: non-tumour components that do not reach the tissue edge (edge spots have < 6 neighbours)
    non_tumour = np.where(~tumour)[0]
    _, component_labels = connected_components(adjacency[non_tumour][:, non_tumour], directed=False)
    at_tissue_edge = np.array([n < 6 for n in edge_counts])[non_tumour]
    hole = np.zeros(len(melanoma), dtype=bool)
    hole[non_tumour] = ~np.isin(component_labels, list(set(component_labels[at_tissue_edge])))
    if not tumour.any():
        hole[:] = False

    regions.loc[section.index, "expanded_tumour"] = tumour
    regions.loc[section.index, "tumour_hole"] = hole
    if tumour.any():
        steps_outside = bfs_steps(tumour, neighbours)
        steps_inside = -(bfs_steps(~tumour, neighbours) - 1)  # 0 = tumour edge layer, -1, -2 ... deeper
        regions.loc[section.index, "steps_from_tumour_any"] = steps_outside
        regions.loc[section.index, "signed_steps"] = np.where(tumour, steps_inside, steps_outside)
    summary_rows.append({
        "sample": sample, "largest_cluster_above_presence": largest_cluster, "has_tumour": has_tumour,
        "background": background, "plateau": plateau, "cutoff": cutoff, "iterations": iterations,
        "tumour_spots": int(tumour.sum()), "hole_spots": int(hole.sum()),
    })
tumour_summary = pd.DataFrame(summary_rows).set_index("sample")

# ---------------------------------------------------------------------------
# Ring classification by correlation with same-section supercluster centroids
# ---------------------------------------------------------------------------
regions["ring_supercluster"] = ""
regions["ring_correlation"] = np.nan
classifier_rows = []
for sample in tumour_samples:
    section = regions[regions["sample"] == sample]
    tumour = section["expanded_tumour"].to_numpy(dtype=bool)
    steps = section["steps_from_tumour_any"].to_numpy()
    is_ring = (steps >= 1) & (steps <= ring_steps)
    is_reference = ~tumour & section["supercluster"].isin(tissue_class_of_supercluster).to_numpy()
    adata_reference = adata[section.index[is_reference]].copy()
    adata_reference.obs["tissue"] = section.loc[is_reference, "supercluster"].to_numpy()
    sc.tl.rank_genes_groups(adata_reference, groupby="tissue", method="wilcoxon")

    # Genes higher in the tumour than in brain would make melanoma spill-over look like one tissue class
    tumour_mean = np.asarray(adata[section.index[tumour]].X.mean(axis=0)).ravel()
    reference_mean = np.asarray(adata_reference.X.mean(axis=0)).ravel()
    tumour_driven_genes = set(adata.var_names[tumour_mean > reference_mean])
    marker_genes = []
    for supercluster in tissue_class_of_supercluster:
        ranked = sc.get.rank_genes_groups_df(adata_reference, group=supercluster)
        is_marker = (ranked["logfoldchanges"] > marker_min_log2fc) & (ranked["pvals_adj"] < marker_max_padj) & ~ranked["names"].isin(tumour_driven_genes)
        marker_genes += ranked.loc[is_marker, "names"].head(markers_per_class).tolist()
    marker_genes = list(dict.fromkeys(marker_genes))

    reference_expression = pd.DataFrame(adata_reference[:, marker_genes].X.toarray(), index=adata_reference.obs_names, columns=marker_genes)
    marker_mean = reference_expression.mean()
    marker_sd = reference_expression.std() + 1e-6
    centroids = ((reference_expression - marker_mean) / marker_sd).groupby(adata_reference.obs["tissue"].to_numpy()).mean()
    ring_expression = (pd.DataFrame(adata[section.index[is_ring], marker_genes].X.toarray(), columns=marker_genes) - marker_mean) / marker_sd
    n_ring = is_ring.sum()
    correlation = np.corrcoef(np.vstack([ring_expression.to_numpy(), centroids.to_numpy()]))[:n_ring, n_ring:]
    regions.loc[section.index[is_ring], "ring_supercluster"] = centroids.index[correlation.argmax(axis=1)]
    regions.loc[section.index[is_ring], "ring_correlation"] = correlation.max(axis=1)
    classifier_rows.append({"sample": sample, "marker_genes": len(marker_genes), "tumour_driven_genes_excluded": len(tumour_driven_genes)})

regions["peritumour_class"] = regions["ring_supercluster"].map(tissue_class_of_supercluster).fillna("")
regions["SC3_within_2_spots"] = regions["peritumour_class"] == "grey matter (striatal)"  # historical name: striatal peritumour
regions["region"] = np.select(
    [regions["expanded_tumour"], regions["steps_from_tumour_any"] == 1, regions["steps_from_tumour_any"] == 2],
    ["tumour_interior", "boundary_rim1", "boundary_rim2"],
    default="distant_brain",
)
regions.loc[~regions["sample"].isin(tumour_samples), "region"] = "no_tumour_in_section"
regions.to_csv("data/processed/spot_regions.csv")

ring_spots = regions[regions["peritumour_class"] != ""]
tumour_summary = tumour_summary.join(pd.crosstab(ring_spots["sample"], ring_spots["peritumour_class"]))
tumour_summary.round(4).to_csv(table_dir / "tumour_summary.csv")
pd.crosstab(regions["sample"], regions["region"]).to_csv(table_dir / "region_counts.csv")
pd.DataFrame(classifier_rows).to_csv(table_dir / "classifier_markers.csv", index=False)
print(tumour_summary.round(3).to_string())

# ---------------------------------------------------------------------------
# Figure: regions on the H&E (one panel per tumour-bearing section)
# ---------------------------------------------------------------------------
label_colors = {"tumour": "#3d3d3d", "grey matter (striatal)": "#009E73", "grey matter (cortical)": "#E69F00", "white matter": "#0072B2"}
legend_labels = {
    "tumour": "Tumour (half-maximum)",
    "grey matter (striatal)": "Striatal peritumour",
    "grey matter (cortical)": "Cortical ring (excluded)",
    "white matter": "White-matter ring (excluded)",
}
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), width_ratios=[1, 1, 1.4], layout="constrained")
for ax, sample in zip(axes, tumour_samples):
    section = regions[regions["sample"] == sample]
    spatial_dir = Path("data/raw") / section["slide"].iloc[0] / "outs" / "spatial"
    scalefactors = json.loads((spatial_dir / "scalefactors_json.json").read_text())
    hires_xy = section[["x", "y"]].to_numpy() * scalefactors["tissue_hires_scalef"]
    spot_radius = scalefactors["spot_diameter_fullres"] / 2 * scalefactors["tissue_hires_scalef"]
    labels = np.where(section["expanded_tumour"], "tumour", section["peritumour_class"])
    near_tumour = section["steps_from_tumour_any"].to_numpy() <= 5
    padding = 2 * spot_radius
    ax.imshow(plt.imread(spatial_dir / "tissue_hires_image.png"))
    for label, color in label_colors.items():
        circles = [Circle(point, spot_radius) for point in hires_xy[labels == label]]
        ax.add_collection(PatchCollection(circles, facecolor=color, edgecolor="white", linewidth=0.2, alpha=0.85))
    ax.set_xlim(hires_xy[near_tumour, 0].min() - padding, hires_xy[near_tumour, 0].max() + padding)
    ax.set_ylim(hires_xy[near_tumour, 1].max() + padding, hires_xy[near_tumour, 1].min() - padding)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"{sample}: tumour {tumour_summary.loc[sample, 'tumour_spots']} spots, cutoff {tumour_summary.loc[sample, 'cutoff']:.3f}", fontsize=7)
handles = [Line2D([], [], marker="o", linestyle="", markersize=5, color=color, label=legend_labels[label]) for label, color in label_colors.items()]
fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=6)
plt.savefig(figure_dir / "regions_on_he.png", dpi=300)
plt.close()
(figure_dir / "captions.tsv").write_text(
    "regions_on_he.png\tTissue compartments on the H&E of the three tumour-bearing sections: tumour (section-relative half-maximum of the "
    "cell2location melanoma proportion) and the 1-2 spot ring, classified as striatal peritumour, cortical or white-matter ring by correlation "
    "with same-section supercluster centroids. Only the striatal peritumour is compared between conditions. Cropped to spots within 5 steps "
    "of the tumour.\n")
