# Export raw RNA counts and published labels of the GSE285670 myeloid Seurat object, so Python can read them.
#
# Input : data/external/GSE285670/GSE285670_RelA-cKO_Nras-MBM_CD45+_CX3CR1+_myeloid_immune_populations.rds
#         (CD45+ CX3CR1+ cells from Nras melanoma brain metastases; RNA assay counts = raw UMI; meta 'populations')
# Output: data/processed/GSE285670_myeloid_{counts.mtx (genes x cells), genes.txt, meta.csv}
# Run   : Rscript scripts/02_export_microglia_reference.R   (from the repository root)

suppressPackageStartupMessages({
  library(Seurat)
  library(Matrix)
})

myeloid_obj <- readRDS("data/external/GSE285670/GSE285670_RelA-cKO_Nras-MBM_CD45+_CX3CR1+_myeloid_immune_populations.rds")
myeloid_counts <- GetAssayData(myeloid_obj, assay = "RNA", layer = "counts")
cat("genes x cells:", dim(myeloid_counts), " integer counts:", all(myeloid_counts@x == round(myeloid_counts@x)), "\n")

writeMM(myeloid_counts, "data/processed/GSE285670_myeloid_counts.mtx")
writeLines(rownames(myeloid_counts), "data/processed/GSE285670_myeloid_genes.txt")
myeloid_meta <- myeloid_obj@meta.data
myeloid_meta$cell <- rownames(myeloid_meta)
write.csv(myeloid_meta, "data/processed/GSE285670_myeloid_meta.csv", row.names = FALSE)
print(table(myeloid_meta$condition, myeloid_meta$populations))
