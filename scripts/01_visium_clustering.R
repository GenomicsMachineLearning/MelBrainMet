# Visium spot clustering and supercluster annotation (manuscript Methods, "Visium data").
#
# Four coronal sections on two Visium slides: VLP156_A1 = control C1 + C2, VLP156_D1 = TARA-depleted GLV1 + GLV2
# (GLV1 has no tumour and is used only as a negative control). All in-tissue spots are kept (no spot filtering),
# and the raw Space Ranger UMI counts stay in the Spatial assay for every count-based step downstream.
#
# Input : data/raw/VLP156_{A1,D1}/outs/            Space Ranger output (filtered_feature_bc_matrix.h5, spatial/)
#         metadata/spot_sections.csv               spot -> section (C1/C2/GLV1/GLV2); drawn by hand on the H&E
#         metadata/published_spot_clusters.csv     superclusters used in the manuscript (agreement check only)
# Output: data/processed/01_visium_clustering.rds  Seurat object; Spatial = raw UMI (joined), SCT, harmony, clusters
#         data/processed/visium_spots.csv          spot table: slide, barcode, sample, QC metrics, cluster, supercluster
#         results/01_visium_clustering/<run_id>/tables/{cluster_markers, supercluster_markers, agreement_with_published}.csv
#         results/01_visium_clustering/<run_id>/figures/superclusters_on_tissue.png
# Run   : RUN_ID=01_visium_clustering_$(date +%Y%m%d-%H%M)
#         Rscript scripts/01_visium_clustering.R $RUN_ID 2>&1 | tee logs/$RUN_ID.log   (from the repository root)

suppressPackageStartupMessages({
  library(Seurat)
  library(harmony)
  library(dplyr)
  library(ggplot2)
})

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
number_of_harmony_dims <- 30
cluster_resolution <- 0.5
random_seed <- 0
options(future.globals.maxSize = 80 * 1024^3)

# Superclusters: the 10 resolution-0.5 clusters grouped by their marker genes (Cck/Slc17a7 neurons,
# Penk/Ppp1r1b striatum, Pmel/Tyrp1 melanoma, Mbp/Plp1 oligodendrocytes, mixed tumour-rim "transitional")
supercluster_of_cluster <- c(
  "0" = "Supercluster_1_Neurons", "4" = "Supercluster_1_Neurons", "6" = "Supercluster_1_Neurons", "7" = "Supercluster_1_Neurons",
  "1" = "Supercluster_2_Striatum",
  "3" = "Supercluster_3_Melanoma", "8" = "Supercluster_3_Melanoma", "9" = "Supercluster_3_Melanoma",
  "5" = "Supercluster_4_Oligodendrocytes",
  "2" = "Supercluster_5_transitional"
)

task_id <- "01_visium_clustering"
args <- commandArgs(trailingOnly = TRUE)
run_id <- if (length(args) >= 1) args[1] else paste0(task_id, "_", format(Sys.time(), "%Y%m%d-%H%M"))
cat("task_id=", task_id, " run_id=", run_id, "\n", sep = "")

run_dir <- file.path("results", task_id, run_id)
figure_dir <- file.path(run_dir, "figures")
table_dir <- file.path(run_dir, "tables")
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)
set.seed(random_seed)

# ---------------------------------------------------------------------------
# Load both slides and assign sections
# Section polygons were drawn on the H&E; the resulting spot -> section table is shipped in metadata/.
# ---------------------------------------------------------------------------
spot_sections <- read.csv("metadata/spot_sections.csv")
published_clusters <- read.csv("metadata/published_spot_clusters.csv", colClasses = "character")

slides <- list()
for (slide in c("VLP156_D1", "VLP156_A1")) {
  slide_obj <- Load10X_Spatial(data.dir = file.path("data/raw", slide, "outs"), assay = "Spatial")
  slide_obj <- RenameCells(slide_obj, add.cell.id = slide)
  slide_sections <- spot_sections[spot_sections$slide == slide, ]
  slide_obj$sample <- slide_sections$sample[match(colnames(slide_obj), slide_sections$spot)]
  slides[[slide]] <- slide_obj
}
merged_obj <- merge(x = slides[["VLP156_D1"]], y = slides[["VLP156_A1"]], project = "Melanoma_Brain")
merged_obj[["percent.mt"]] <- PercentageFeatureSet(merged_obj, pattern = "^mt-")
print(merged_obj)
print(table(merged_obj$sample, useNA = "ifany"))

# ---------------------------------------------------------------------------
# Normalisation, Harmony integration and clustering
# SCTransform is fitted per slide (one Spatial layer per slide); Harmony removes the slide effect before clustering.
# ---------------------------------------------------------------------------
merged_obj <- SCTransform(merged_obj, assay = "Spatial", new.assay.name = "SCT", verbose = FALSE)
merged_obj <- RunPCA(merged_obj, assay = "SCT", verbose = FALSE)
merged_obj <- IntegrateLayers(
  merged_obj,
  method = HarmonyIntegration, orig.reduction = "pca", new.reduction = "harmony", assay = "SCT", verbose = FALSE
)
merged_obj <- FindNeighbors(merged_obj, reduction = "harmony", dims = 1:number_of_harmony_dims, verbose = FALSE)
merged_obj <- FindClusters(merged_obj, resolution = cluster_resolution, random.seed = random_seed, verbose = FALSE)
merged_obj <- RunUMAP(merged_obj, reduction = "harmony", dims = 1:number_of_harmony_dims, seed.use = random_seed, verbose = FALSE)
merged_obj$supercluster <- unname(supercluster_of_cluster[as.character(merged_obj$seurat_clusters)])

# Raw counts of both slides in one layer for pseudobulk edgeR (script 06)
merged_obj[["Spatial"]] <- JoinLayers(merged_obj[["Spatial"]])

# ---------------------------------------------------------------------------
# Agreement with the manuscript superclusters
# Harmony and Louvain can renumber clusters between package versions; if agreement is not ~1, the
# manuscript labels (metadata/published_spot_clusters.csv) are used downstream instead (see README).
# ---------------------------------------------------------------------------
published_supercluster <- published_clusters$supercluster[match(colnames(merged_obj), published_clusters$spot)]
merged_obj$published_supercluster <- published_supercluster
agreement <- as.data.frame.matrix(table(rerun = merged_obj$supercluster, published = published_supercluster))
write.csv(agreement, file.path(table_dir, "agreement_with_published.csv"))
fraction_identical <- mean(merged_obj$supercluster == published_supercluster)
cat("Supercluster agreement with the manuscript labels:", round(fraction_identical, 4), "\n")
print(agreement)

# ---------------------------------------------------------------------------
# Marker genes (SCT, Wilcoxon): describe clusters only, not condition effects
# ---------------------------------------------------------------------------
# The per-slide SCT models record the UMI assay inconsistently after merge(); point them all to "Spatial"
merged_obj@assays$SCT@SCTModel.list <- lapply(merged_obj@assays$SCT@SCTModel.list, function(model) {
  model@umi.assay <- "Spatial"
  model
})
merged_obj <- PrepSCTFindMarkers(merged_obj, assay = "SCT", verbose = FALSE)
cluster_markers <- FindAllMarkers(
  merged_obj, assay = "SCT", only.pos = TRUE, min.pct = 0.25, logfc.threshold = 0.25, random.seed = 42, verbose = FALSE
)
write.csv(cluster_markers, file.path(table_dir, "cluster_markers.csv"), row.names = FALSE)
Idents(merged_obj) <- "supercluster"
supercluster_markers <- FindAllMarkers(
  merged_obj, assay = "SCT", only.pos = TRUE, min.pct = 0.25, logfc.threshold = 0.25, random.seed = 42, verbose = FALSE
)
write.csv(supercluster_markers, file.path(table_dir, "supercluster_markers.csv"), row.names = FALSE)

# ---------------------------------------------------------------------------
# Figure and outputs
# ---------------------------------------------------------------------------
supercluster_colors <- c(
  Supercluster_1_Neurons = "#0072B2", Supercluster_2_Striatum = "#009E73", Supercluster_3_Melanoma = "#000000",
  Supercluster_4_Oligodendrocytes = "#E69F00", Supercluster_5_transitional = "#56B4E9"
)
superclusters_plot <- SpatialDimPlot(merged_obj, group.by = "supercluster", cols = supercluster_colors, pt.size.factor = 1.4)
ggsave(file.path(figure_dir, "superclusters_on_tissue.png"), superclusters_plot, width = 18, height = 9, units = "cm", dpi = 200)
writeLines(paste0(
  "superclusters_on_tissue.png\tSeurat superclusters on the H&E of both Visium slides (left VLP156_A1: C1, C2; right VLP156_D1: GLV1, GLV2); ",
  ncol(merged_obj), " spots, all in-tissue spots kept. Clusters from SCTransform per slide, Harmony over slides, Louvain resolution ",
  cluster_resolution, " on Harmony dimensions 1-", number_of_harmony_dims, "."
), file.path(figure_dir, "captions.tsv"))

spot_table <- merged_obj@meta.data |>
  mutate(spot = colnames(merged_obj)) |>
  left_join(spot_sections[, c("spot", "slide", "barcode")], by = "spot") |>
  select(spot, slide, barcode, sample, nCount_Spatial, nFeature_Spatial, percent.mt, seurat_clusters, supercluster, published_supercluster)
write.csv(spot_table, "data/processed/visium_spots.csv", row.names = FALSE)

# Raw UMI matrix (genes x spots, Seurat gene names) for the Python steps, so every step shares one gene and spot space
Matrix::writeMM(GetAssayData(merged_obj, assay = "Spatial", layer = "counts"), "data/processed/visium_counts.mtx")
writeLines(rownames(merged_obj[["Spatial"]]), "data/processed/visium_genes.txt")

merged_obj@misc$run_id <- run_id
saveRDS(merged_obj, "data/processed/01_visium_clustering.rds")
writeLines(capture.output(sessionInfo()), file.path("env", "sessionInfo_01_visium_clustering.txt"))
cat("Wrote data/processed/01_visium_clustering.rds and data/processed/visium_spots.csv\n")
