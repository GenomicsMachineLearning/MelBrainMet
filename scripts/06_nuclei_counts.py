"""Count nuclei per Visium spot on the full-resolution H&E with StarDist (2D_versatile_he) through Spotiphy.

The nuclei count turns cell2location proportions into estimated cell numbers per spot (script 07 onward).
Nuclei are assigned to a spot when their centre lies inside the spot circle.

Input : data/raw/he_images/3-12-25_Visium_Aitor_Mbrain_H&E_Slide-{1,2}.tif (RGB uint8; Slide-1 = VLP156_A1, Slide-2 = VLP156_D1)
        data/raw/VLP156_{A1,D1}/outs/spatial/{tissue_positions.csv, scalefactors_json.json}; data/processed/visium_spots.csv
Output: data/processed/nuclei_per_spot.csv (spot, nuclei_in_spot, slide, sample)
        results/06_nuclei_counts/<run_id>/tables/nucleus_centres_<slide>.csv
        results/06_nuclei_counts/<run_id>/figures/segmentation_check_<slide>.png
Run   : Spotiphy environment (Python 3.9, spotiphy 0.3.0, stardist), from the repository root:
        RUN_ID=06_nuclei_counts_$(date +%Y%m%d-%H%M)
        PYTHONNOUSERSITE=1 python scripts/06_nuclei_counts.py $RUN_ID 2>&1 | tee logs/$RUN_ID.log
Note  : The scans have ~5 px/um (spot diameter 276 px = 55 um); StarDist's H&E model was trained at ~0.5 um/px, so images are
        downscaled by 0.5 first. Counts depend on this scale (a 3,000 px test crop gave 2,960 / 1,930 / 1,673 nuclei at scale
        1.0 / 0.5 / 0.35), so the count is an estimate of cells per spot, not a ground truth.
"""

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from spotiphy.segmentation import Segmentation

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
image_scale = 0.5  # see Note
stardist_prob_thresh = 0.2  # Spotiphy defaults
stardist_nms_thresh = 0.5
stardist_tiles = (8, 8, 1)
he_image_of_slide = {"VLP156_A1": "3-12-25_Visium_Aitor_Mbrain_H&E_Slide-1.tif", "VLP156_D1": "3-12-25_Visium_Aitor_Mbrain_H&E_Slide-2.tif"}

task_id = "06_nuclei_counts"
run_id = sys.argv[1] if len(sys.argv) > 1 else f"{task_id}_{datetime.now():%Y%m%d-%H%M}"
print(f"task_id={task_id} run_id={run_id}")
run_dir = Path("results") / task_id / run_id
(run_dir / "tables").mkdir(parents=True, exist_ok=True)
(run_dir / "figures").mkdir(parents=True, exist_ok=True)

spots = pd.read_csv("data/processed/visium_spots.csv", index_col="spot")

count_tables = []
for slide, image_file in he_image_of_slide.items():
    spatial_dir = Path("data/raw") / slide / "outs" / "spatial"
    positions = pd.read_csv(spatial_dir / "tissue_positions.csv").set_index("barcode")
    spot_diameter_fullres = json.loads((spatial_dir / "scalefactors_json.json").read_text())["spot_diameter_fullres"]
    slide_spots = spots[spots["slide"] == slide]
    slide_positions = positions.loc[slide_spots["barcode"]]

    image_full = tifffile.imread(Path("data/raw/he_images") / image_file, key=0)
    print(slide, "image", image_full.shape, "spots", len(slide_spots), flush=True)
    image = cv2.resize(image_full, None, fx=image_scale, fy=image_scale, interpolation=cv2.INTER_AREA)
    del image_full

    # Spotiphy expects spot centres as (column, row) pixels of the segmented image
    spot_centres = slide_positions[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy() * image_scale
    segmentation = Segmentation(
        image,
        spot_centres,
        out_dir="",
        prob_thresh=stardist_prob_thresh,
        nms_thresh=stardist_nms_thresh,
        spot_radius=spot_diameter_fullres / 2 * image_scale,
        n_tiles=stardist_tiles,
    )
    segmentation.segment_nucleus(save=False)
    print(slide, "nuclei found", len(segmentation.nucleus_df), flush=True)
    segmentation.nucleus_df[["x", "y"]].to_csv(run_dir / "tables" / f"nucleus_centres_{slide}.csv", index=False)
    count_tables.append(pd.DataFrame({"nuclei_in_spot": segmentation.n_cell_df["cell_count"].to_numpy(), "slide": slide}, index=slide_spots.index))

    # Visual check on a central crop: nucleus centres (green) over the H&E, spot circles (white)
    crop_centre = spot_centres[len(spot_centres) // 2].astype(int)
    crop_half_width = 600
    crop_origin = np.maximum(crop_centre - crop_half_width, 0)
    crop = image[crop_origin[1] : crop_centre[1] + crop_half_width, crop_origin[0] : crop_centre[0] + crop_half_width]
    nuclei_in_crop = segmentation.nucleus_df[["x", "y"]].to_numpy() - crop_origin
    inside = (nuclei_in_crop >= 0).all(axis=1) & (nuclei_in_crop[:, 0] < crop.shape[1]) & (nuclei_in_crop[:, 1] < crop.shape[0])
    fig, ax = plt.subplots(figsize=(3.5, 3.5), layout="constrained")
    ax.imshow(crop)
    ax.scatter(nuclei_in_crop[inside, 0], nuclei_in_crop[inside, 1], s=0.5, c="lime", rasterized=True)
    for centre in spot_centres - crop_origin:
        ax.add_patch(plt.Circle(centre, spot_diameter_fullres / 2 * image_scale, fill=False, color="white", linewidth=0.4))
    ax.set(xlim=(0, crop.shape[1]), ylim=(crop.shape[0], 0), xticks=[], yticks=[])
    ax.set_title(f"{slide}: StarDist nuclei and Visium spots", fontsize=7)
    fig.savefig(run_dir / "figures" / f"segmentation_check_{slide}.png", dpi=300)
    plt.close(fig)

(run_dir / "figures" / "captions.tsv").write_text("".join(
    f"segmentation_check_{slide}.png\t{slide}: StarDist nucleus centres (green) on a central 1,200 x 1,200 px crop of the H&E downscaled "
    f"x{image_scale}, with the Visium spot circles (white). Visual check of segmentation density only.\n" for slide in he_image_of_slide))

nuclei_per_spot = pd.concat(count_tables)
nuclei_per_spot["sample"] = spots.loc[nuclei_per_spot.index, "sample"]
nuclei_per_spot.index.name = "spot"
nuclei_per_spot.to_csv("data/processed/nuclei_per_spot.csv")
print(nuclei_per_spot.groupby("sample")["nuclei_in_spot"].describe().round(2).to_string())
