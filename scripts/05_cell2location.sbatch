#!/bin/bash
# GPU job for scripts/05_cell2location.py. Submit from the repository root:
#   sbatch --account=<your_account> scripts/05_cell2location.sbatch   (QoS "gpu" on the UQ Bunya cluster; adjust for yours)
# Set PYTHON to the interpreter of the environment in env/ (cell2location 0.1.5, scvi-tools, PyTorch with CUDA).
#SBATCH --job-name=c2l_mbm
#SBATCH --partition=gpu_cuda
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm_%x_%j.log

PYTHON=${PYTHON:-python}
RUN_ID=05_cell2location_$(date +%Y%m%d-%H%M)
$PYTHON scripts/05_cell2location.py $RUN_ID > logs/$RUN_ID.log 2>&1
