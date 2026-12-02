#!/bin/bash
#SBATCH -J pfc_train_esm
#SBATCH -A hpcusers
#SBATCH -p gpuq
#SBATCH -q normal
#SBATCH -t 12:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=64G
# a100 (80 GB) rather than a100-40g: batch 256 x 256 tokens now carries a
# frozen 148 M forward alongside the trainable trunk, and the batch must stay
# at 256 or the run stops being comparable to the from-scratch checkpoint.
#SBATCH --gres=gpu:a100:1
#SBATCH -o logs/train_esm_%j.out
#SBATCH -e logs/train_esm_%j.err
# Train the two-level denoiser over a FROZEN ESM-2-150M identity channel.
#
# WHY. The 38 M from-scratch model removes only ~1.2 of the 4.3 bits per
# masked residue and its designs do not fold below 100 % conditioning
# (pLDDT 33, Ref-TM 0.28, 0 % above TM 0.5). Experiment 1 therefore measured
# every arm against an unconditional floor. The sequence prior is the floor,
# so it is replaced by a pretrained one that is never updated.
#
# WHAT IS FIXED FROM THE OLD RUN, deliberately: corpus, length filter,
# corruption, objective, gamma, binding, steps, batch, lr, warmup, cosine
# schedule, grad clipping, seed. The ONLY change is the identity channel.
# That is what makes ckpt/clustered_cath/dms6.pt a clean no-pretrain
# ablation instead of a differently-trained model.
#
# BEFORE SUBMITTING, on CPU, both must pass:
#   ./venv2/bin/python tests/test_esm_hybrid.py      # leakage guard
#   PYTHONPATH=. ./venv2/bin/python tests/test_compute_budget.py
#
# The first one is not optional. If ESM-2 sees a true residue at a position
# the trunk is predicting, every masked-position number is void and the
# structures will look excellent for the wrong reason.
set -e
PY=./venv2/bin/python
export HF_HUB_OFFLINE=1          # esm2_t30_150M_UR50D is already cached
export PYTHONPATH=.

export OUT=${OUT:-ckpt/esm_hybrid/dms6_esm150m.pt}   # the CE report reads it
STEPS=${STEPS:-20000}
BATCH=${BATCH:-256}

echo "########## leakage guard ##########"
$PY tests/test_esm_hybrid.py

echo "########## train ##########"
# --esm-fp16 halves the frozen forward's cost; its outputs are cast back to
# fp32 before the trainable projection, and the trainable half stays bf16
# autocast exactly as before.
$PY -m protein_conditioning.train_two_level \
    --arm hier --partition dms6 --esm --esm-fp16 \
    --train-file data/clustered_cath/train_purged.txt \
    --dev-file data/swissprot_dev.txt \
    --steps "$STEPS" --batch "$BATCH" --seed 0 \
    --out "$OUT"

echo "########## what to read before generating anything ##########"
# ce_id is the number that decides whether this was worth it. The from-scratch
# model sat at 2.174 nats = 3.14 bits per masked residue against a 4.32-bit
# uniform baseline. If ce_id has not fallen materially, the sequence prior did
# not transfer through a frozen channel and NO generation panel is worth the
# GPU time -- say so and stop here.
$PY - <<'EOF'
import json, os
p = os.environ.get("OUT", "ckpt/esm_hybrid/dms6_esm150m.pt").replace(".pt", ".json")
d = json.load(open(p))
ce = d["history"][-1]["ce_id"]
print("trainable params %.2fM, frozen %s" % (d["params"]/1e6, d["esm"]["name"]))
print("final masked-identity CE  %.4f nats = %.3f bits/residue" % (ce, ce/0.6931))
print("from-scratch baseline     2.1743 nats = 3.137 bits/residue")
print("uniform                   2.9957 nats = 4.322 bits/residue")
print("frozen encoder wall clock %.0f s over %d calls"
      % (d["esm_stats"]["seconds"], d["esm_stats"]["calls"]))
EOF
