"""Manuscript Figure 6 and Supplementary Figures 6-7: glial state <-> melanoma interactions, C1 / C2 (controls) and GLV2 (TARA-depleted).

Interaction: a hexagonal-neighbour link between a glial-state spot in its zone and a melanoma spot.
  glial-state spot  >= 1 estimated cell of the state (cell2location proportion x StarDist nuclei)
  melanoma spot     Melanoma_F10 proportion > 0.15 (the stLearn presence cutoff)
  zones             proliferating astrocytes: border = striatal peritumour + the tumour's outer layer facing it
                    inflammatory microglia:   tumour (links are also counted with the striatal peritumour, for the ranking)
For each LR linked to Melanoma_F10–<state> by stLearn Step 2 in >= 1 section (script 10), a link is LR-active when either spot is an
stLearn Step 1 hotspot for that LR and ligand and receptor are detected across the pair in either orientation (raw UMI > 0). stLearn does
not resolve direction, so links are undirected.
Ranking: proliferating astrocytes by the smaller of the C1 and C2 active links (interactions present in both controls); inflammatory
microglia by GLV2 active links in the tumour (the state is GLV2-defined). Ties are broken by C1 links (astrocytes) or by GLV2 and then
C1 links in tumour + peritumour (microglia), then by LR name.

Figure 6: a, b maps of active links (line colour and width = number of active LRs on the pair); c, d active links per section for the
top 15 LRs. Supplementary Figures 6 and 7: maps of the top 4 LRs, with the supporting hotspot spots. Descriptive, one section per animal.

Input : data/processed/cell2location_spots.h5ad (script 05; .X raw Visium UMI), nuclei_per_spot.csv (06), spot_regions.csv (07)
        data/processed/stlearn_hotspots_<sample>.csv, stlearn_interactions.csv (script 10)
        data/raw/VLP156_{A1,D1}/outs/spatial (H&E hires image, positions, scalefactors)
Output: results/11_glia_tumour_interactions/<run_id>/figures/{figure6, supp_figure6, supp_figure7}.{pdf,png}, captions.tsv
        results/11_glia_tumour_interactions/<run_id>/tables/{links_<state>, lr_metrics_<state>, table_values_<state>, state_spots}.csv
        results/11_glia_tumour_interactions/<run_id>/figure_legends.md
Run   : RUN_ID=11_glia_tumour_interactions_$(date +%Y%m%d-%H%M)
        python -u scripts/11_glia_tumour_interactions.py $RUN_ID 2>&1 | tee logs/$RUN_ID.log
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
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from shapely import Point, unary_union

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
state_min_cells = 1.0
melanoma_cutoff = 0.15  # stLearn presence
top_lrs = 4  # LRs mapped in the supplementary figures
ranking_rows = 15  # LRs in the tables of panels c, d
states = {
    "Astro_proliferating": {"label": "proliferating astrocytes", "zone": "border", "link_zone": "border", "colour": "#009E73",
                            "rank_by": ["min_control", "C1_links"],
                            "rank_rule": "the smaller of C1 and C2 active spot pairs", "short_title": "Proliferating astrocytes, border",
                            "map_row_label": "Proliferating astrocytes\n(border)", "supp_figure": 6},
    "Micro_inflammatory": {"label": "inflammatory microglia", "zone": "tumour", "link_zone": "tumour + peritumour", "colour": "#5E3C99",
                           "rank_by": ["GLV2_links", "GLV2_zone_links", "C1_zone_links"],
                           "rank_rule": "GLV2 active spot pairs in the tumour", "short_title": "Inflammatory microglia, tumour",
                           "map_row_label": "Inflammatory microglia\n(tumour)", "supp_figure": 7},
}  # dark purple, not pink: readable on H&E
samples = ["C1", "C2", "GLV2"]
sample_titles = {"C1": "C1 (control)", "C2": "C2 (control)", "GLV2": "GLV2 (treated)"}
slide_of_sample = {"C1": "VLP156_A1", "C2": "VLP156_A1", "GLV2": "VLP156_D1"}
hex_offsets = [(0, -2), (0, 2), (-1, -1), (-1, 1), (1, -1), (1, 1)]  # Visium immediate neighbours in array coordinates
tumour_outline_colour = "black"
outline_radius_spacing = 0.65  # outline = union of discs of 0.65 x spot spacing, so hex neighbours merge without gaps
# Active LRs on a spot pair: yellow (1) -> orange (10) -> red (>= 30), log scale; a dark halo keeps light colours visible on H&E
lr_count_colour_nodes = [(1, "#FFE135"), (10, "#FF8C00"), (30, "#C1121F")]
lr_count_max = 30
lr_halo_colour = "#202020"
lr_halo_extra_width = 0.6
legend_lr_counts = [1, 10, 30]
hotspot_fill = "white"
crop_margin_spots = 2.5
min_view_microns = {"main": 1500, "supp": 800}
scale_bar_microns = 500
main_linewidth = {"Astro_proliferating": 0.5, "Micro_inflammatory": 0.35}  # microglia pairs carry more LRs, so thinner per LR
figure_width = 7.2  # inches, double column

task_id = "11_glia_tumour_interactions"
run_id = sys.argv[1] if len(sys.argv) > 1 else f"{task_id}_{datetime.now():%Y%m%d-%H%M}"
print(f"task_id={task_id} run_id={run_id}")
run_dir = Path("results") / task_id / run_id
figure_dir, table_dir = run_dir / "figures", run_dir / "tables"
figure_dir.mkdir(parents=True, exist_ok=True)
table_dir.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6, "axes.titlesize": 6.5, "axes.labelsize": 6, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.5, "pdf.fonttype": 42, "savefig.dpi": 300})
lr_count_norm = LogNorm(vmin=1, vmax=lr_count_max, clip=True)
lr_count_cmap = LinearSegmentedColormap.from_list("lr_count", [(float(lr_count_norm(count)), colour) for count, colour in lr_count_colour_nodes])

# ---- Inputs ----
adata_all = sc.read_h5ad("data/processed/cell2location_spots.h5ad")  # .X = raw Visium UMI
abundance = adata_all.obsm["means_cell_abundance_w_sf"].copy()
abundance.columns = [name.replace("meanscell_abundance_w_sf_", "") for name in abundance.columns]
proportion = abundance.div(abundance.sum(axis=1), axis=0)
nuclei = pd.read_csv("data/processed/nuclei_per_spot.csv", index_col="spot")["nuclei_in_spot"]
state_cells = proportion[list(states)].mul(nuclei.loc[proportion.index], axis=0)
regions = pd.read_csv("data/processed/spot_regions.csv", index_col="spot")
interactions = pd.read_csv("data/processed/stlearn_interactions.csv")
is_melanoma_family = interactions["type_a"] == "Melanoma_F10"
family = {state: interactions[is_melanoma_family & (interactions["type_b"] == state)].set_index("lr").sort_index() for state in states}
family_genes = sorted({gene for table in family.values() for lr in table.index for gene in lr.split("_")})
for state in states:
    print(f"{state}: {len(family[state])} Step-2-linked LRs with melanoma")

# ---------------------------------------------------------------------------
# Per section: geometry, zones, state spots, LR-active links
# ---------------------------------------------------------------------------
sections, link_rows = {}, []
for sample in samples:
    hotspots = pd.read_csv(f"data/processed/stlearn_hotspots_{sample}.csv", index_col="spot") > 0
    spot_names = hotspots.index
    genes_here = [gene for gene in family_genes if gene in adata_all.var_names]
    detected = pd.DataFrame(adata_all[spot_names, genes_here].X.toarray() > 0, index=spot_names, columns=genes_here)
    spatial_dir = Path("data/raw") / slide_of_sample[sample] / "outs" / "spatial"
    scalefactors = json.loads((spatial_dir / "scalefactors_json.json").read_text())
    positions = pd.read_csv(spatial_dir / "tissue_positions.csv").set_index("barcode").loc[spot_names.str.split("_", n=2).str[2]]
    array_row, array_col = positions["array_row"].to_numpy(), positions["array_col"].to_numpy()
    grid = {(r, c): index for index, (r, c) in enumerate(zip(array_row, array_col))}
    # Directed neighbour edges (i -> j); a spot that is both a state and a melanoma spot can appear at either end
    edge_i, edge_j = map(np.array, zip(*[(i, grid[(array_row[i] + dr, array_col[i] + dc)]) for i in range(len(spot_names))
                                         for dr, dc in hex_offsets if (array_row[i] + dr, array_col[i] + dc) in grid]))
    section_regions = regions.loc[spot_names]
    is_tumour = section_regions["expanded_tumour"].to_numpy()
    is_peritumour = section_regions["SC3_within_2_spots"].to_numpy()  # striatal peritumour (script 07)
    touches_peritumour = np.zeros(len(spot_names), bool)
    np.logical_or.at(touches_peritumour, edge_i, is_peritumour[edge_j])
    zones = {"border": is_peritumour | (is_tumour & touches_peritumour), "tumour": is_tumour, "tumour + peritumour": is_tumour | is_peritumour}
    melanoma_present = proportion.loc[spot_names, "Melanoma_F10"].to_numpy() > melanoma_cutoff

    state_spots = {}
    for state, style in states.items():
        has_state = state_cells.loc[spot_names, state].to_numpy() >= state_min_cells
        state_spots[state] = spot_names[has_state & zones[style["zone"]]]
        is_link = has_state[edge_i] & zones[style["link_zone"]][edge_i] & melanoma_present[edge_j]
        state_spot, tumour_spot = edge_i[is_link], edge_j[is_link]
        for lr in family[state].index:
            ligand, receptor = lr.split("_")
            if lr not in hotspots.columns or ligand not in detected.columns or receptor not in detected.columns:
                continue
            is_hotspot = hotspots[lr].to_numpy()
            ligand_detected, receptor_detected = detected[ligand].to_numpy(), detected[receptor].to_numpy()
            either_orientation = ((ligand_detected[state_spot] & receptor_detected[tumour_spot])
                                  | (ligand_detected[tumour_spot] & receptor_detected[state_spot]))
            active = (is_hotspot[state_spot] | is_hotspot[tumour_spot]) & either_orientation
            for k in np.where(active)[0]:
                link_rows.append({"state": state, "sample": sample, "lr": lr, "state_spot": spot_names[state_spot[k]],
                                  "tumour_spot": spot_names[tumour_spot[k]], "state_spot_in_zone": bool(zones[style["zone"]][state_spot[k]]),
                                  "state_spot_hotspot": bool(is_hotspot[state_spot[k]]), "tumour_spot_hotspot": bool(is_hotspot[tumour_spot[k]])})

    hires_xy = positions[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy() * scalefactors["tissue_hires_scalef"]
    spacing = np.median(np.sort(np.linalg.norm(hires_xy[:200, None] - hires_xy[None], axis=2), axis=1)[:, 1])
    tumour_outline = unary_union([Point(x, y).buffer(outline_radius_spacing * spacing) for x, y in hires_xy[is_tumour]])
    sections[sample] = {"xy": pd.DataFrame(hires_xy, index=spot_names, columns=["x", "y"]), "spacing": spacing,
                        "tumour_outline": tumour_outline, "zones": {name: spot_names[mask] for name, mask in zones.items()},
                        "state_spots": state_spots, "image": plt.imread(spatial_dir / "tissue_hires_image.png"),
                        "microns_per_pixel": 55 / (scalefactors["spot_diameter_fullres"] * scalefactors["tissue_hires_scalef"])}

all_links = pd.DataFrame(link_rows, columns=["state", "sample", "lr", "state_spot", "tumour_spot", "state_spot_in_zone", "state_spot_hotspot",
                                             "tumour_spot_hotspot"])

# ---- LR metrics and ranking ----
links, lr_metrics, spot_count_rows = {}, {}, []
for state, style in states.items():
    zone_links = all_links[all_links["state"] == state].drop(columns="state")
    links[state] = zone_links[zone_links["state_spot_in_zone"]].drop(columns="state_spot_in_zone")  # the links drawn and tabulated
    links[state].to_csv(table_dir / f"links_{state}.csv", index=False)
    link_counts = links[state].groupby(["lr", "sample"]).size().unstack(fill_value=0)
    zone_link_counts = zone_links.groupby(["lr", "sample"]).size().unstack(fill_value=0)
    metrics = link_counts.reindex(index=family[state].index, columns=samples, fill_value=0).add_suffix("_links")
    metrics = metrics.join(zone_link_counts.reindex(index=family[state].index, columns=samples, fill_value=0).add_suffix("_zone_links"))
    for sample in samples:
        metrics[f"{sample}_step2_pairs"] = family[state][f"{sample}_significant_spot_pairs"].fillna(0).astype(int)
        metrics[f"{sample}_step2_q"] = family[state][f"{sample}_min_q"]
    metrics["min_control"] = metrics[["C1_links", "C2_links"]].min(axis=1)
    metrics = metrics.sort_values(style["rank_by"], ascending=False, kind="stable")  # index is sorted by LR name
    metrics["rank"] = np.arange(1, len(metrics) + 1)
    metrics.to_csv(table_dir / f"lr_metrics_{state}.csv")
    lr_metrics[state] = metrics
    print(f"\n{state}\n{metrics.head(ranking_rows).to_string()}")
    for sample in samples:
        sample_links = links[state][links[state]["sample"] == sample]
        spot_count_rows.append({"sample": sample, "state": state, "zone": style["zone"], "zone_spots": len(sections[sample]["zones"][style["zone"]]),
                                "state_spots_in_zone": len(sections[sample]["state_spots"][state]),
                                "active_spot_pairs": len(sample_links.drop_duplicates(["state_spot", "tumour_spot"])),
                                "max_lrs_on_a_pair": int(sample_links.groupby(["state_spot", "tumour_spot"]).size().max()) if len(sample_links) else 0})
state_spot_counts = pd.DataFrame(spot_count_rows)
state_spot_counts.to_csv(table_dir / "state_spots.csv", index=False)
print(state_spot_counts.to_string(index=False))


def draw_map(ax, section, state, sample_links, linewidth_per_root_lr, show_hotspots):
    """H&E, tumour outline, state spots in the zone, LR-active links coloured (and sized) by active LRs on the pair, optional hotspots."""
    xy, spacing = section["xy"], section["spacing"]
    ax.imshow(section["image"], alpha=0.45, rasterized=True)
    outline = section["tumour_outline"]
    for polygon in getattr(outline, "geoms", [outline]):
        ax.plot(*polygon.exterior.xy, color=tumour_outline_colour, linewidth=0.7)
    ax.add_collection(PatchCollection([Circle(point, 0.45 * spacing) for point in xy.loc[section["state_spots"][state]].to_numpy()],
                                      facecolor="none", edgecolor=states[state]["colour"], linewidth=0.8))
    if show_hotspots:
        supporting = sorted(set(sample_links.loc[sample_links["state_spot_hotspot"], "state_spot"])
                            | set(sample_links.loc[sample_links["tumour_spot_hotspot"], "tumour_spot"]))
        ax.add_collection(PatchCollection([Circle(point, 0.22 * spacing) for point in xy.loc[supporting].to_numpy()], facecolor=hotspot_fill,
                                          edgecolor="black", linewidth=0.4, zorder=5))
    if len(sample_links):
        lrs_per_link = sample_links.groupby(["state_spot", "tumour_spot"]).size().sort_values()  # many-LR pairs drawn on top
        segments = [[xy.loc[s].to_numpy(), xy.loc[t].to_numpy()] for s, t in lrs_per_link.index]
        widths = linewidth_per_root_lr * np.sqrt(np.minimum(lrs_per_link.to_numpy(), lr_count_max))
        ax.add_collection(LineCollection(segments, colors=lr_halo_colour, linewidths=widths + lr_halo_extra_width, capstyle="round", zorder=3.9))
        ax.add_collection(LineCollection(segments, colors=lr_count_cmap(lr_count_norm(lrs_per_link.to_numpy())), linewidths=widths,
                                         capstyle="round", zorder=4))


def set_square_view(ax, section, spot_names, min_microns):
    """Square view around all given spots (+ margin), at least min_microns wide; plain black 500 µm bar bottom right."""
    xy, spacing = section["xy"].loc[spot_names], section["spacing"]
    low, high = xy.min().to_numpy(), xy.max().to_numpy()
    centre = (low + high) / 2
    half = max((high - low).max() / 2 + crop_margin_spots * spacing, min_microns / section["microns_per_pixel"] / 2)
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] + half, centre[1] - half)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.add_artist(AnchoredSizeBar(ax.transData, scale_bar_microns / section["microns_per_pixel"], "", loc="lower right", frameon=False,
                                  color="black", size_vertical=half / 60, borderpad=0.6, sep=0))


def map_legend_handles(state, linewidth_per_root_lr, with_hotspots):
    if linewidth_per_root_lr:
        handles = [Line2D([], [], color=lr_count_cmap(lr_count_norm(n)), linewidth=linewidth_per_root_lr * np.sqrt(n) + 0.4,
                          label=f"{n}{'+' if n == lr_count_max else ''} LR{'s' if n > 1 else ''}") for n in legend_lr_counts]
    else:
        handles = [Line2D([], [], color=lr_count_cmap(lr_count_norm(1)), linewidth=1.4, label="LR-active spot pair (1 LR)")]
    handles += [Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor="none", markeredgecolor=states[state]["colour"],
                       markeredgewidth=0.8, label=f"{states[state]['label']} (≥ 1 cell)")]
    if with_hotspots:
        handles += [Line2D([], [], marker="o", linestyle="", markersize=3.5, markerfacecolor=hotspot_fill, markeredgecolor="black",
                           markeredgewidth=0.4, label="stLearn LR hotspot spot")]
    handles += [Line2D([], [], color=tumour_outline_colour, linewidth=1, label="Tumour")]
    return handles


def draw_table(ax, metrics, style, state):
    """LR-active spot pairs per section for the top LRs (one square-root colour scale); returns the image for the colour bar."""
    table_columns = [f"{sample}_links" for sample in samples]
    top_table = metrics.head(ranking_rows)
    values = top_table[table_columns].to_numpy(dtype=float)
    top_table[table_columns].to_csv(table_dir / f"table_values_{state}.csv")
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=values.max())
    image = ax.imshow(values, cmap="Blues", norm=norm, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.0f}", ha="center", va="center", fontsize=6,
                    color="white" if norm(values[i, j]) > 0.6 else "black", fontweight="bold" if i < top_lrs else "normal")
    ax.set_xticks(range(len(table_columns)), samples)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(top_table)), [lr.replace("_", "–") for lr in top_table.index])
    for tick in ax.get_yticklabels()[:top_lrs]:
        tick.set_fontweight("bold")  # the LRs mapped in the supplementary figure
    ax.axhline(top_lrs - 0.5, color=style["colour"], linewidth=1.2)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
    ax.set_title(style["short_title"], loc="center", pad=4)
    return image


# ---------------------------------------------------------------------------
# Figure 6: a astrocyte maps, b microglia maps, c / d LR tables side by side
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(figure_width, 7.9), layout="constrained")
map_rows_fig, key_fig, table_row_fig = fig.subfigures(3, 1, height_ratios=[4.9, 0.25, 2.75])
map_axes = map_rows_fig.subplots(2, 3)
for row, (state, style) in enumerate(states.items()):
    for column, sample in enumerate(samples):
        ax = map_axes[row, column]
        section = sections[sample]
        sample_links = links[state][links[state]["sample"] == sample]
        draw_map(ax, section, state, sample_links, main_linewidth[state], show_hotspots=False)
        in_view = section["zones"][style["zone"]].union(pd.Index(sample_links["state_spot"])).union(pd.Index(sample_links["tumour_spot"]))
        set_square_view(ax, section, in_view, min_view_microns["main"])
        if row == 0:
            ax.set_title(sample_titles[sample], fontsize=7)
    map_axes[row, 0].set_ylabel(style["map_row_label"], fontsize=7)
    map_axes[row, 0].text(-0.2, 1.0, "ab"[row], transform=map_axes[row, 0].transAxes, fontsize=9, fontweight="bold", va="top", ha="right")

key_handles = map_legend_handles("Astro_proliferating", main_linewidth["Astro_proliferating"], with_hotspots=False)[:4]
key_handles += [map_legend_handles("Micro_inflammatory", 0, with_hotspots=False)[1]]
key_handles += [Line2D([], [], color=tumour_outline_colour, linewidth=1, label="Tumour")]
key_fig.legend(handles=key_handles, loc="center", ncol=6, frameon=False, handlelength=2.0, columnspacing=1.2)

table_figs = table_row_fig.subfigures(1, 2)
for table_fig, (state, style), letter in zip(table_figs, states.items(), "cd"):
    ax = table_fig.subplots()
    image = draw_table(ax, lr_metrics[state], style, state)
    table_fig.colorbar(image, ax=ax, location="right", shrink=0.7, aspect=18, pad=0.03, label="LR-active spot pairs")
    table_fig.text(0.01, 0.99, letter, fontsize=9, fontweight="bold", va="top", ha="left")
plt.savefig(figure_dir / "figure6.pdf")
plt.savefig(figure_dir / "figure6.png", dpi=200)
plt.close()

# ---------------------------------------------------------------------------
# Supplementary Figures 6 and 7: one row per mapped LR, with every spot of its active links and every supporting hotspot
# ---------------------------------------------------------------------------
captions, legends = {}, []
for state, style in states.items():
    shown_lrs = lr_metrics[state].index[:top_lrs].tolist()
    fig, axes = plt.subplots(top_lrs, 3, figsize=(figure_width, 2.3 * top_lrs + 0.5), layout="constrained")
    for row, lr in enumerate(shown_lrs):
        for column, sample in enumerate(samples):
            ax = axes[row, column]
            section = sections[sample]
            lr_links = links[state][(links[state]["sample"] == sample) & (links[state]["lr"] == lr)]
            draw_map(ax, section, state, lr_links, 1.0, show_hotspots=True)  # one LR per pair, so one colour and width
            pairs = lr_links.drop_duplicates(["state_spot", "tumour_spot"])
            hotspot_spots = set(lr_links.loc[lr_links["state_spot_hotspot"], "state_spot"]) | set(lr_links.loc[lr_links["tumour_spot_hotspot"], "tumour_spot"])
            if len(pairs):
                in_view = pd.Index(sorted(set(pairs["state_spot"]) | set(pairs["tumour_spot"]) | hotspot_spots))
            else:
                in_view = section["zones"][style["zone"]]
                ax.text(0.5, 0.5, "no LR-active spot pairs", transform=ax.transAxes, ha="center", va="center", fontsize=6,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5})
            set_square_view(ax, section, in_view, min_view_microns["supp"])
            panel_title = sample_titles[sample] if row == 0 else sample
            ax.set_title(f"{panel_title}\n{len(pairs)} active spot pair{'' if len(pairs) == 1 else 's'} · "
                         f"{len(hotspot_spots)} hotspot{'' if len(hotspot_spots) == 1 else 's'}", fontsize=6)
        axes[row, 0].text(-0.05, 0.5, lr.replace("_", "–"), transform=axes[row, 0].transAxes, rotation=90, ha="right", va="center",
                          fontsize=7, fontweight="bold")
    fig.legend(handles=map_legend_handles(state, 0, with_hotspots=True), loc="outside upper center", ncol=4, frameon=False)
    supp_name = f"supp_figure{style['supp_figure']}"
    plt.savefig(figure_dir / f"{supp_name}.pdf")
    plt.savefig(figure_dir / f"{supp_name}.png", dpi=200)
    plt.close()

    region_text = ("at the tumour border (striatal grey matter within two spots of the tumour plus the tumour outer layer facing it)"
                   if style["zone"] == "border" else "inside the tumour")
    common = (f"Spot pairs are hexagonal neighbours of a spot with {style['label']} (≥ {state_min_cells:.0f} estimated cell; cell2location "
              f"proportion × StarDist nuclei) {region_text} and a melanoma spot (Melanoma_F10 proportion > {melanoma_cutoff}). A pair is active "
              f"for an LR when either spot is an stLearn LR hotspot (Step 1) and ligand and receptor raw UMI > 0 across the pair in either "
              f"orientation; stLearn does not resolve direction, so interactions are undirected. LRs: the {len(lr_metrics[state])} LRs linked to "
              f"Melanoma_F10–{state} by stLearn Step 2 in at least one section. Black outline: tumour (section-relative half-maximum of melanoma "
              f"proportion). Scale bar, {scale_bar_microns} µm. One section per condition (C1, C2 control; GLV2 treated); descriptive, no test.")
    supp_legend = (f"{style['label'].capitalize()}–tumour interactions for the {top_lrs} top-ranked LRs ({', '.join(lr.replace('_', '–') for lr in shown_lrs)}). "
                   f"Lines, LR-active spot pairs (one LR each); white dots, stLearn hotspot spots supporting a drawn pair. Each panel is cropped to "
                   f"contain every spot of that LR's active pairs and every supporting hotspot spot, with a minimum view of "
                   f"{min_view_microns['supp'] / 1000:.1f} mm; empty panels show the whole {style['zone']} zone. " + common)
    captions[f"{supp_name}.png"] = supp_legend
    legends.append(f"## Supplementary Figure {style['supp_figure']} ({supp_name}.pdf)\n\n{supp_legend}\n")

count_table = state_spot_counts.set_index(["state", "sample"])
state_counts = {state: "; ".join(f"{sample} {count_table.loc[(state, sample), 'state_spots_in_zone']} spots, "
                                 f"{count_table.loc[(state, sample), 'active_spot_pairs']} pairs" for sample in samples) for state in states}
main_legend = (
    f"Glial state–tumour interactions. (a) Proliferating astrocytes at the tumour border: H&E with every LR-active spot pair between a spot with "
    f"proliferating astrocytes (green circles; ≥ {state_min_cells:.0f} estimated cell) at the border (striatal grey matter within two spots of the "
    f"tumour plus the tumour outer layer facing it) and a neighbouring melanoma spot (Melanoma_F10 proportion > {melanoma_cutoff}); "
    f"{state_counts['Astro_proliferating']}. (b) Inflammatory microglia inside the tumour (purple circles), as in (a); "
    f"{state_counts['Micro_inflammatory']}. In (a, b) line colour and width give the number of LRs active on the pair (yellow, 1; orange, 10; "
    f"red, ≥ {lr_count_max}; log scale). A pair is active for an LR when either spot is an stLearn LR hotspot (Step 1) and ligand and receptor "
    f"raw UMI > 0 across the pair in either orientation; stLearn does not resolve direction, so interactions are undirected. Black outline, tumour "
    f"(section-relative half-maximum of melanoma proportion). Scale bars, {scale_bar_microns} µm. (c) LR-active spot pairs per section for the "
    f"top {ranking_rows} of the {len(lr_metrics['Astro_proliferating'])} LRs linked to Melanoma_F10–Astro_proliferating by stLearn Step 2 in at "
    f"least one section, ranked by {states['Astro_proliferating']['rank_rule']}. (d) As (c) for the {len(lr_metrics['Micro_inflammatory'])} LRs "
    f"linked to Melanoma_F10–Micro_inflammatory, tumour pairs, ranked by {states['Micro_inflammatory']['rank_rule']}. Bold LRs above the line are "
    f"mapped in Supplementary Figures 6 and 7. Tables, square-root colour scale. One section per condition (C1, C2 control; GLV2 treated); "
    f"descriptive, no test.")
captions["figure6.png"] = main_legend
legends.insert(0, f"## Figure 6 (figure6.pdf)\n\n{main_legend}\n")
pd.Series(captions).to_csv(figure_dir / "captions.tsv", sep="\t", header=False)
(run_dir / "figure_legends.md").write_text("\n".join(legends))
print("\n".join(legends))
