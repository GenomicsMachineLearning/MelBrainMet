# Spatial transcriptomics of melanoma brain metastasis after TARA depletion

Code for the Visium analyses in the manuscript (FINAL MBM Nov 19): Figures 2C, 3C–F, 4A and 6, and Supplementary Figures 6–7.
It consolidates the exploratory notebooks and the agent runs (`experiments/reactive_glia_c2l`, `experiments/reference_revised_c2l`)
into one linear pipeline. Each step was re-run and checked against the outputs used for the manuscript (see *Verification*).

## Data

| Section | Slide | Condition | Spots |
|---|---|---|---|
| C1 | VLP156_A1 | control | 1,843 |
| C2 | VLP156_A1 | control | 1,972 |
| GLV1 | VLP156_D1 | TARA-depleted, no tumour (negative control only) | 1,902 |
| GLV2 | VLP156_D1 | TARA-depleted | 1,892 |

One section per animal, so every condition comparison is descriptive (n = 1 treated vs 2 control animals).

- `data/raw/VLP156_{A1,D1}/outs/`: Space Ranger output. `data/raw/he_images/3-12-25_Visium_Aitor_Mbrain_H&E_Slide-{1,2}.tif`:
  full-resolution H&E scans (Slide-1 = A1, Slide-2 = D1). Not public yet.
- `data/external/`: public references, fetched by `scripts/00_download_public_data.sh`.
  - GSE226207 and GSE148611: astrocytes.
  - GSE285670: wild-type microglia.
  - GSE156444: B16-F10 melanoma.
  - Allen whole-mouse-brain 10x v3, release 20230630.
  - MSigDB 2026.1 mouse.
- `metadata/spot_sections.csv`: spot → section. The sections were drawn by hand on the H&E in the original notebook, and the
  polygons were not saved, so the labels are shipped as a table.
- `metadata/published_spot_clusters.csv`: superclusters used in the manuscript. Script 01 checks its clustering against them.

In this copy, `data/raw` and `data/external` are symbolic links to the project folders on the server.

### Archived cell2location output (exact reproduction)

cell2location on a GPU is not bit-reproducible: a fresh run of step 05 agrees with the manuscript model to Pearson r ≥ 0.99 per cell type, but
downstream numbers move slightly (see `VERIFICATION.md`). The model output used for the manuscript is therefore archived in
`data/archive/manuscript_cell2location/`:
- `cell2location_spots.h5ad` and `reference_signatures.csv`
- the trained models
- the training-loss history
- `run_summary.json`: final loss 24,021,046; 93.8 min

Checksums are in `data/archive/MD5SUMS.txt`. It is the input of steps 07–11 in `data/processed/`. To reproduce the manuscript
figures, copy it there instead of running step 05:

```bash
cp data/archive/manuscript_cell2location/{cell2location_spots.h5ad,reference_signatures.csv} data/processed/
```

The fresh re-run of 2026-11-28 is kept in `data/archive/rerun_05_cell2location_20261128-1830/` for comparison. `data/archive/` is
not tracked by git (only the checksums are), so deposit it with the data.

## Environments

| Steps | Environment | Key versions |
|---|---|---|
| 01, 02, 08 | R 4.4.2 | Seurat 5.1.0, harmony 1.2.3, edgeR 4.0.16, limma 3.62.1, fgsea 1.32.2 (`env/sessionInfo_01_visium_clustering.txt`) |
| 03–05, 07, 09–11 | Python 3.12 | scanpy 1.12.1, anndata 0.13.1, cell2location 0.1.5, scvi-tools 1.5.1, torch 2.14.0, stlearn 1.4.1 (`env/pip_spatial_env.txt`) |
| 06 | Python 3.9 | spotiphy 0.3.0, stardist 0.9.1, tensorflow 2.16.2 (`env/pip_Spotiphy-env.txt`; run with `PYTHONNOUSERSITE=1`) |

## Run order

Run every step from the repository root. Each script writes `results/<task_id>/<run_id>/` and the shared objects in
`data/processed/`. The run id is passed from the shell:

```bash
RUN_ID=07_tumour_regions_$(date +%Y%m%d-%H%M)
python -u scripts/07_tumour_regions.py $RUN_ID 2>&1 | tee logs/$RUN_ID.log
```

| Step | Script | What it does | Main output |
|---|---|---|---|
| 00 | `00_download_public_data.sh` | public references | `data/external/` |
| 01 | `01_visium_clustering.R` | SCTransform per slide, Harmony, clusters (res 0.5), superclusters | `01_visium_clustering.rds`, `visium_spots.csv`, `visium_counts.mtx` |
| 02 | `02_export_microglia_reference.R` | GSE285670 myeloid counts and labels → mtx | `GSE285670_myeloid_*` |
| 03 | `03_glial_states.py` | reactive / proliferating astrocyte states; wild-type microglia | `astrocyte_states.h5ad`, `microglia_wt.h5ad` |
| 04 | `04_reference_pool.py` | single-cell reference (Allen + melanoma + glial states), gene set | `reference_pool.h5ad`, `reference_genes.txt` (13,682 genes) |
| 05 | `05_cell2location.py` (GPU, `05_cell2location.sbatch`) | 15-label cell2location | `cell2location_spots.h5ad`, `reference_signatures.csv` |
| 06 | `06_nuclei_counts.py` | StarDist nuclei per spot | `nuclei_per_spot.csv` |
| 07 | `07_tumour_regions.py` | half-max tumour, 1–2 spot ring, striatal peritumour | `spot_regions.csv` |
| 08 | `08_region_pseudobulk_gsea.R` | pseudobulk edgeR + fgsea, tumour and peritumour | `edgeR_{tumour,peritumour}.csv`, fgsea tables |
| 09 | `09_peritumour_composition_de.py` | Figure 3 composition, DE genes, modules, markers | `figure3.pdf` |
| 10 | `10_stlearn_lr.py` | stLearn hotspots + cell-type linking (1000 perms × 3 seeds) | `stlearn_hotspots_<sample>.csv`, `stlearn_interactions.csv` |
| 11 | `11_glia_tumour_interactions.py` | Figure 6, Supplementary Figures 6–7 | `figure6.pdf`, `supp_figure{6,7}.pdf` |

Steps 02–05 and step 06 are independent of each other; 07 needs 01 and 05; 09–11 need 05–08.
Step 05 needs a GPU (30–95 min) and is skipped for exact reproduction (see *Archived cell2location output*). Step 10 takes about 45 min with 8 threads.
`scripts/make_report.py <task_id> <run_id>` writes the HTML review report of a run.

## Manuscript panels → scripts

| Panel | Script | Output |
|---|---|---|
| Fig 2C (pathways down in TARA-depleted tumour) | 08 | `tables/fgsea_tumour_*.csv`, `figures/hallmark_nes.pdf` |
| Fig 3C (non-tumour lineage shares, 95% CI) | 09 | `figure3` panels b, c; `tables/lineage_cells.csv`, `lineage_share_bootstrap.csv` |
| Fig 3D (peritumour DE genes + reference expression) | 08 → 09 | `figure3` panel d; `tables/de_genes_annotated.csv` |
| Fig 3E (neural / immune modules) | 09 | `figure3` panel e; `tables/gene_modules.csv` |
| Fig 3F (lineage markers) | 09 | `figure3` panel f; `tables/lineage_markers.csv` |
| Fig 4A (pathways up in TARA-depleted tumour) | 08 | `tables/fgsea_tumour_*.csv`, `figures/hallmark_nes.pdf` |
| Fig 6A–D | 10 → 11 | `figure6.pdf`; `tables/table_values_<state>.csv` |
| Supp Figs 6, 7 | 10 → 11 | `supp_figure6.pdf`, `supp_figure7.pdf` |

Spatial panels with no code in the reviewed material: Figs 2D–F, 4B–F, 5E–H (gene and signature maps, violin and dot plots), and
Supplementary Figs 2 and 5. Figs 3A–B are histology. Panel a of `figure3` (estimated cells per spot) is not in the manuscript figure.

See `VERIFICATION.md` for the checks against the manuscript analysis, the end-to-end re-run and the differences from the manuscript text.


