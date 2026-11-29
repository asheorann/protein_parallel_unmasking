#!/bin/bash
#SBATCH -J pfc_smoke
#SBATCH -t 00:20:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/smoke.out
#SBATCH -e logs/smoke.err
# The gate for everything in protein_conditioning/sampling/. Nothing else runs until it passes.
set -e
./venv2/bin/python tests/smoke_test_gpu.py --ckpt ckpt/clustered_cath/dms6.pt
