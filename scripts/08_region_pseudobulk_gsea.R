# Differential expression and pathway enrichment, TARA-depleted (GLV2) vs controls (C1, C2), in the tumour and the striatal
# peritumour (manuscript Figs 2C, 3D, 4A).
#
# Each section's spots in a region are split at random into 3 pools (seed 123) and summed to pseudobulk raw counts.
# edgeR: filterByExpr, TMM, quasi-likelihood (robust) for GLV2 vs C1 + C2 -> differential genes (Fig. 3D uses the peritumour).
# limma-voom moderated t on the same normalised object ranks all genes for fgsea (MSigDB 2026.1 mouse: Hallmark;
# GO BP from M5; brain / CNS cell-type sets from M8; set sizes 15-500).
# Caveat: the pools are pseudo-replicates of ONE section per animal (1 treated vs 2 control animals), so P values describe
# consistency within sections, not variation between animals.
#
# Input : data/processed/01_visium_clustering.rds (script 01; Spatial assay = raw Visium UMI, one joined layer)
#         data/processed/spot_regions.csv (script 07: sample, expanded_tumour, SC3_within_2_spots = striatal peritumour)
#         data/external/msigdb/msigdb.2026.1.Mm.{MH,M5,M8}.rds (MSigDB mouse collections as data frames, msigdbr layout)
# Output: data/processed/edgeR_{tumour,peritumour}.csv (copies of the tables below, read by script 09)
#         results/08_region_pseudobulk_gsea/<run_id>/tables/{edgeR,limma}_<region>.csv, fgsea_<region>_<collection>.csv,
#                                                           spots_per_pool_<region>.csv
#         results/08_region_pseudobulk_gsea/<run_id>/figures/hallmark_nes.{png,pdf}
# Run   : RUN_ID=08_region_pseudobulk_gsea_$(date +%Y%m%d-%H%M)
#         Rscript scripts/08_region_pseudobulk_gsea.R $RUN_ID 2>&1 | tee logs/$RUN_ID.log   (from the repository root)

suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
  library(edgeR)
  library(limma)
  library(fgsea)
  library(dplyr)
  library(ggplot2)
})

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
case_samples <- c("GLV2")
control_samples <- c("C1", "C2")
n_pools_per_section <- 3
random_seed <- 123
gene_set_min_size <- 15
gene_set_max_size <- 500
padj_cutoff <- 0.05
regions_to_test <- c(tumour = "expanded_tumour", peritumour = "SC3_within_2_spots")
brain_cell_type_regex <- paste(
  c("BRAIN", "CNS", "NEURON", "NEURAL", "ASTRO", "GLIA", "MICROGL", "OLIGODEND", "OPC", "EPENDYM", "CORTEX", "CORTICAL",
    "HIPPOCAMP", "STRIAT", "CEREB", "THALAM", "HYPOTHALAM"),
  collapse = "|"
)

task_id <- "08_region_pseudobulk_gsea"
args <- commandArgs(trailingOnly = TRUE)
run_id <- if (length(args) >= 1) args[1] else paste0(task_id, "_", format(Sys.time(), "%Y%m%d-%H%M"))
cat("task_id=", task_id, " run_id=", run_id, "\n", sep = "")
run_dir <- file.path("results", task_id, run_id)
figure_dir <- file.path(run_dir, "figures")
table_dir <- file.path(run_dir, "tables")
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
merged_obj <- readRDS("data/processed/01_visium_clustering.rds")
spot_counts <- GetAssayData(merged_obj, assay = "Spatial", layer = "counts")
regions <- read.csv("data/processed/spot_regions.csv", row.names = "spot")
regions <- regions[colnames(spot_counts), ]

msigdb_dir <- "data/external/msigdb"
gene_sets_of <- function(msig_df) split(msig_df$db_gene_symbol, msig_df$gs_name)
msigdb_m5 <- readRDS(file.path(msigdb_dir, "msigdb.2026.1.Mm.M5.rds"))
msigdb_m8 <- readRDS(file.path(msigdb_dir, "msigdb.2026.1.Mm.M8.rds"))
gene_set_collections <- list(
  Hallmark = gene_sets_of(readRDS(file.path(msigdb_dir, "msigdb.2026.1.Mm.MH.rds"))),
  GOBP = gene_sets_of(msigdb_m5[grepl("^GOBP_", msigdb_m5$gs_name), ]),
  Brain_CellType = gene_sets_of(msigdb_m8[grepl(brain_cell_type_regex, msigdb_m8$gs_name, ignore.case = TRUE), ])
)
print(sapply(gene_set_collections, length))

# ---------------------------------------------------------------------------
# Pseudobulk edgeR, limma-voom ranking and fgsea per region
# ---------------------------------------------------------------------------
fgsea_tables <- list()
for (region_name in names(regions_to_test)) {
  in_region <- regions[[regions_to_test[[region_name]]]] %in% c(TRUE, "True")
  spots_use <- rownames(regions)[in_region & regions$sample %in% c(case_samples, control_samples)]
  sample_of_spot <- regions[spots_use, "sample"]
  print(table(sample_of_spot))

  # Random pools within each section (pseudo-replicates)
  set.seed(random_seed)
  pool_number <- integer(length(spots_use))
  for (sample in unique(sample_of_spot)) {
    spot_index <- which(sample_of_spot == sample)
    pool_number[spot_index] <- sample(rep(seq_len(n_pools_per_section), length.out = length(spot_index)))
  }
  pool_of_spot <- factor(paste0(sample_of_spot, "_pool", pool_number))
  pool_indicator <- sparseMatrix(
    i = seq_along(pool_of_spot), j = as.integer(pool_of_spot), x = 1, dimnames = list(spots_use, levels(pool_of_spot))
  )
  pseudobulk_counts <- spot_counts[, spots_use] %*% pool_indicator
  pool_table <- data.frame(
    pool_id = levels(pool_of_spot), sample = sub("_pool.*", "", levels(pool_of_spot)), spots = as.vector(table(pool_of_spot))
  )
  pool_table$condition <- factor(ifelse(pool_table$sample %in% case_samples, "case", "control"), levels = c("control", "case"))
  write.csv(pool_table, file.path(table_dir, paste0("spots_per_pool_", region_name, ".csv")), row.names = FALSE)

  # edgeR quasi-likelihood
  dge <- DGEList(counts = as.matrix(pseudobulk_counts))
  design <- model.matrix(~ 0 + condition, data = pool_table)
  colnames(design) <- c("Control", "Case")
  case_vs_control <- makeContrasts(Case - Control, levels = design)
  keep_gene <- filterByExpr(dge, design = design)
  cat(region_name, ": genes before / after filterByExpr", nrow(dge), "/", sum(keep_gene), "\n")
  dge <- calcNormFactors(dge[keep_gene, , keep.lib.sizes = FALSE], method = "TMM")
  dge <- estimateDisp(dge, design, robust = TRUE)
  ql_test <- glmQLFTest(glmQLFit(dge, design, robust = TRUE), contrast = case_vs_control)
  edger_results <- topTags(ql_test, n = Inf, sort.by = "PValue")$table
  edger_results <- cbind(gene = rownames(edger_results), edger_results)
  write.csv(edger_results, file.path(table_dir, paste0("edgeR_", region_name, ".csv")), row.names = FALSE)
  write.csv(edger_results, file.path("data/processed", paste0("edgeR_", region_name, ".csv")), row.names = FALSE)
  cat(region_name, ": edgeR FDR < 0.05 genes =", sum(edger_results$FDR < 0.05), "(up", sum(edger_results$FDR < 0.05 & edger_results$logFC > 0), ")\n")

  # limma-voom moderated t ranks the genes for GSEA
  limma_fit <- eBayes(contrasts.fit(lmFit(voom(dge, design), design), case_vs_control), robust = TRUE)
  limma_results <- topTable(limma_fit, number = Inf, sort.by = "P")
  limma_results <- cbind(gene = rownames(limma_results), limma_results)
  write.csv(limma_results, file.path(table_dir, paste0("limma_", region_name, ".csv")), row.names = FALSE)
  ranked_genes <- sort(setNames(limma_results$t, limma_results$gene), decreasing = TRUE)

  for (collection_name in names(gene_set_collections)) {
    set.seed(random_seed)  # fgsea permutations
    fgsea_result <- fgsea(
      pathways = gene_set_collections[[collection_name]], stats = ranked_genes, minSize = gene_set_min_size, maxSize = gene_set_max_size
    )
    fgsea_result <- fgsea_result[order(fgsea_result$pval), ]
    fgsea_result$leadingEdge <- vapply(fgsea_result$leadingEdge, paste, character(1), collapse = ";")
    fgsea_result$collection <- collection_name
    fgsea_result$region <- region_name
    write.csv(fgsea_result, file.path(table_dir, paste0("fgsea_", region_name, "_", collection_name, ".csv")), row.names = FALSE)
    fgsea_tables[[paste(region_name, collection_name)]] <- as.data.frame(fgsea_result)
    cat(region_name, collection_name, ": padj <", padj_cutoff, "=", sum(fgsea_result$padj < padj_cutoff, na.rm = TRUE), "\n")
  }
}
fgsea_all <- bind_rows(fgsea_tables)

# ---------------------------------------------------------------------------
# Figure: Hallmark NES in tumour and striatal peritumour
# ---------------------------------------------------------------------------
region_labels <- c(tumour = "Tumour", peritumour = "Striatal peritumour")
pathway_label <- function(x) gsub("_", " ", sub("^(HALLMARK|GOBP)_", "", x))
theme_set(theme_classic(base_size = 7) + theme(strip.background = element_blank(), strip.text = element_text(face = "bold")))
hallmark_shown <- fgsea_all |>
  filter(collection == "Hallmark") |>
  group_by(pathway) |>
  filter(any(padj < padj_cutoff)) |>
  ungroup() |>
  mutate(region = factor(region_labels[region], levels = region_labels), significant = padj < padj_cutoff, label = pathway_label(pathway))
hallmark_order <- hallmark_shown |> filter(region == "Tumour") |> arrange(NES) |> pull(label)
hallmark_shown$label <- factor(hallmark_shown$label, levels = unique(c(hallmark_order, as.character(hallmark_shown$label))))
hallmark_plot <- ggplot(hallmark_shown, aes(x = NES, y = label, fill = NES > 0, alpha = significant)) +
  geom_col(width = 0.75) +
  geom_vline(xintercept = 0, linewidth = 0.3) +
  facet_wrap(~region, nrow = 1) +
  scale_fill_manual(values = c(`TRUE` = "#B2182B", `FALSE` = "#2166AC"), labels = c(`TRUE` = "Higher in GLV2", `FALSE` = "Lower in GLV2"), name = NULL) +
  scale_alpha_manual(values = c(`TRUE` = 1, `FALSE` = 0.3), labels = c(`TRUE` = paste0("padj < ", padj_cutoff), `FALSE` = "n.s."), name = NULL) +
  labs(x = "Normalised enrichment score (GLV2 vs C1 + C2)", y = NULL)
figure_height <- 0.13 * length(unique(hallmark_shown$label)) + 1.2
ggsave(file.path(figure_dir, "hallmark_nes.png"), hallmark_plot, width = 7.2, height = figure_height, dpi = 300)
ggsave(file.path(figure_dir, "hallmark_nes.pdf"), hallmark_plot, width = 7.2, height = figure_height)
writeLines(
  paste0(
    "hallmark_nes.png\tHallmark gene sets with fgsea padj < ", padj_cutoff, " (BH) in either region: NES for GLV2 vs C1 + C2 in tumour ",
    "and striatal peritumour spots. Genes ranked by limma-voom moderated t on pseudobulk of 3 random spot pools per section ",
    "(pseudo-replicates of one section per animal: 3 GLV2 vs 6 control pools); faded bars, n.s. in that region."
  ),
  file.path(figure_dir, "captions.tsv")
)
writeLines(capture.output(sessionInfo()), file.path("env", "sessionInfo_08_region_pseudobulk_gsea.txt"))
