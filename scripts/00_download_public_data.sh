#!/bin/bash
# Download the public reference data into data/external/ (about 45 GB). Run from the repository root:
#   bash scripts/00_download_public_data.sh
#
# GEO (per-sample supplementary files, not the duplicate RAW.tar):
#   GSE226207  astrocytes, cortical stab wound (Intact / 3 dpi / 5 dpi)               -> script 03
#   GSE148611  astrocytes, LPS vs saline                                              -> script 03
#   GSE285670  CD45+ CX3CR1+ myeloid cells (wild-type microglia, published labels)    -> script 02 (myeloid rds only)
#   GSE156444  B16F10 melanoma scRNA-seq (raw UMI + cell annotation)                  -> script 04
# Allen Brain Cell Atlas, whole mouse brain 10x v3, release 20230630 (file sizes checked against the copies used in the manuscript):
#   expression_matrices/WMB-10Xv3/20230630/WMB-10Xv3-{HPF,Isocortex-1,Isocortex-2,STR}-raw.h5ad
#   metadata/WMB-10X/20230630/views/cell_metadata_with_cluster_annotation.csv              -> script 04
# The Visium data (VLP156_A1, VLP156_D1: Space Ranger outs/) and the H&E scans are not public yet; place them as described in README.md.

set -euo pipefail

geo_supplement() {  # $1 = GEO series; downloads every per-sample file listed in the series filelist
  local series=$1
  local base=https://ftp.ncbi.nlm.nih.gov/geo/series/${series:0:6}nnn/$series/suppl
  mkdir -p data/external/$series
  curl -s $base/filelist.txt | awk -F'\t' '$1=="File"{print $2}' | while read -r file; do
    wget -q -c -P data/external/$series "$base/$(python3 -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1]))' "$file")"
  done
}

geo_supplement GSE226207
geo_supplement GSE148611

mkdir -p data/external/GSE285670
myeloid_rds=GSE285670_RelA-cKO_Nras-MBM_CD45+_CX3CR1+_myeloid_immune_populations.rds.gz
wget -q -c -P data/external/GSE285670 "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE285nnn/GSE285670/suppl/$(python3 -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1]))' "$myeloid_rds")"
gunzip -k data/external/GSE285670/$myeloid_rds

mkdir -p data/external/GSE156444
for file in GSE156444_cell_annotation.txt.gz GSE156444_scRNA-seq_UMI_raw_counts.txt.gz; do
  wget -q -c -P data/external/GSE156444 "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE156nnn/GSE156444/suppl/$file"
done

allen=https://allen-brain-cell-atlas.s3.us-west-2.amazonaws.com
mkdir -p data/external/allen_wmb_10xv3
for region in HPF Isocortex-1 Isocortex-2 STR; do
  wget -q -c -P data/external/allen_wmb_10xv3 $allen/expression_matrices/WMB-10Xv3/20230630/WMB-10Xv3-$region-raw.h5ad
done
wget -q -c -P data/external/allen_wmb_10xv3 $allen/metadata/WMB-10X/20230630/views/cell_metadata_with_cluster_annotation.csv

# MSigDB mouse collections 2026.1.Mm (MH hallmark, M5 ontology, M8 cell type), used by script 08: the long data frames returned by the
# R package msigdbr 26.1.1 (columns gs_name, db_gene_symbol, ...), each saved as data/external/msigdb/msigdb.2026.1.Mm.<collection>.rds.
# msigdbr fetches the release from zenodo.org on first use; this line was not re-tested on the analysis server (no zenodo access).
mkdir -p data/external/msigdb
Rscript -e 'for (collection in c("MH", "M5", "M8")) saveRDS(msigdbr::msigdbr(db_species = "MM", species = "Mus musculus", collection = collection), file.path("data/external/msigdb", paste0("msigdb.2026.1.Mm.", collection, ".rds")))'
echo "done"
