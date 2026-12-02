#!/bin/bash
#SBATCH -J pfc_e4
#SBATCH -t 04:00:00
#SBATCH --gres=gpu:1
#SBATCH -o logs/e4.out
#SBATCH -e logs/e4.err
# Does conditioning buy speed: entropy-bounded grouping at each fraction.
# The endpoint is forward passes to completion at fixed tolerance.
set -e
./venv2/bin/python -m protein_conditioning.experiments.generate_sequences --experiment experiment4
