#!/bin/bash
#SBATCH -J pfc_esm_f70
#SBATCH -A hpcusers
#SBATCH -p gpuq
#SBATCH -q normal
#SBATCH -t 2:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH -o logs/esm_f70_%j.out
#SBATCH -e logs/esm_f70_%j.err
#
# The 70 % conditioning cell for the frozen-ESM-2 backbone -- the one point
# figure 1 was missing, so its curve drew a bare segment from 50 % to 100 %.
#
# WHY THIS IS NOT PART OF run/esm_figure_panel.sh. The 70 % masks are not in
# results/manifest.json: the v3 rerun path builds them by interpolating
# between the saved 50 % and 100 % masks under a stable per-reference
# permutation (see rerun/common.py:pattern), never discarding a lower mask or
# escaping the upper one. So this cell comes from a different driver than the
# other sixteen, and it is generated with --model esm, which is the ordinary
# MDM code path under a different output tag.
#
# MATCHED TO mdm_f70_confidence EXACTLY: same five seeds, same 100 steps, same
# interpolated masks, same references. Only the checkpoint differs.
set -e
# SUBMIT FROM THE REPO ROOT. sbatch copies the script into its spool directory,
# so "$(dirname "$0")" is NOT the repo here; SLURM_SUBMIT_DIR is where sbatch
# was invoked. Guard on SLURM_JOB_ID: a login shell under an OnDemand session
# already exports SLURM_SUBMIT_DIR pointing elsewhere, so trusting it
# unconditionally sends a direct shell run to the wrong tree.
if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
    cd "$SLURM_SUBMIT_DIR"
fi
test -d protein_conditioning || { echo "run this from the repo root"; exit 2; }
PY=${PY:-./venv2/bin/python}
export PYTHONPATH=.
export HF_HUB_OFFLINE=1
CKPT=${CKPT:-ckpt/esm_hybrid/dms6_esm150m.pt}
# Same tree the other ESM cells live in, so paper_figures finds it beside them.
export RERUN_OUT="$PWD/results_esm150m/rerun_v3_5seed"
SEEDS=${SEEDS:-"0 1 2 3 4"}

test -f "$CKPT" || { echo "missing $CKPT"; exit 2; }

echo "########## generate esm_f70_confidence ##########"
$PY -m protein_conditioning.rerun.generate \
    --model esm --ckpt "$CKPT" --fractions 70 --arms confidence \
    --seeds $SEEDS --steps 100 --device cuda

echo "########## fold it ##########"
$PY -m protein_conditioning.rerun.native_fold \
    --generated --panel final --conditions esm_f70_confidence \
    --seeds $SEEDS --batch 4

echo "########## redraw ##########"
cd paper_figures
../venv2/bin/python make_figures.py --repo .. --esm-results results_esm150m
