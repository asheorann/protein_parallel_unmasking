#!/usr/bin/env bash
# Rebuild code_bundle/ -- the self-contained source snapshot handed in with the
# write-up -- and code_bundle/code.zip from it.
#
# ONE README. The snapshot has exactly one file named README.md, code/README.md,
# which is this repository's own and is the single entry point. Everything else
# is a named document (CAPTIONS.md, SETUP.md, docs/01..04, RERUN_V*.md,
# REUSE.md) so nothing has to be opened to discover what it is. tests/README.md
# is excluded deliberately: it predates the test suite it describes, naming
# files that no longer exist. See "Documentation map" in README.md.
#
# READ THIS BEFORE EDITING ANYTHING UNDER code_bundle/. That directory is a
# GENERATED SNAPSHOT, not a second copy to maintain. Every file in it comes
# from the live tree at the repo root. Edit the root, then re-run this script;
# editing the snapshot directly puts two versions of model.py in one
# repository, and the one that runs is not the one you changed.
#
# Usage, from the repo root:
#   bash run/make_code_bundle.sh
#   git add code_bundle && git commit
#
# What goes in: code (.py, .sh), documentation (.md), requirements.txt, the
# small .json provenance records, and the figure .tsv tables.
#
# What stays out, and why: weights (~150 MB each, retrainable, and the .json
# sidecar is enough to verify a retrain), the SwissProt corpora (~44 MB),
# downloaded CATH structures, every stage output under results*/ (~200 MB),
# the virtualenv, logs, and the rendered .pdf/.png figures (the .tsv tables
# they draw from ARE included, so every plotted number is in the snapshot as
# text). README.md lists how to regenerate each one.
set -euo pipefail
# No cd: this is not an sbatch script, and SLURM_SUBMIT_DIR is often already
# set in a login shell by an OnDemand session, pointing somewhere unrelated.
test -d protein_conditioning || { echo "run this from the repo root"; exit 2; }

OUT=${OUT:-code_bundle}
STAGE="$OUT/code"

rm -rf "$STAGE" "$OUT/code.zip"
mkdir -p "$STAGE"

# Source trees: code and documentation only. --prune-empty-dirs keeps the
# snapshot from sprouting empty directories where data used to be.
# Rule ORDER matters: rsync takes the first match, so the exclude has to come
# before the --include='*.md' that would otherwise claim it.
rsync -a --prune-empty-dirs \
      --exclude='tests/README.md' \
      --include='*/' \
      --include='*.py' --include='*.sh' --include='*.md' \
      --exclude='*' \
      protein_conditioning tests run docs "$STAGE/"

# Figure generation: the code, the captions, and the numbers plotted. Not the
# rendered figures.
mkdir -p "$STAGE/paper_figures/figures"
cp paper_figures/make_figures.py paper_figures/pfclib.py \
   paper_figures/CAPTIONS.md "$STAGE/paper_figures/"
cp paper_figures/figures/*.tsv paper_figures/figures/provenance.json \
   "$STAGE/paper_figures/figures/"

# Provenance: training records (NOT weights) and the homology-purge records.
mkdir -p "$STAGE/ckpt/clustered_cath" "$STAGE/ckpt/esm_hybrid" \
         "$STAGE/data/clustered_cath"
cp ckpt/clustered_cath/*.json "$STAGE/ckpt/clustered_cath/"
cp ckpt/esm_hybrid/*.json "$STAGE/ckpt/esm_hybrid/"
cp data/clustered_cath/heldout_patterns.json \
   data/clustered_cath/heldout_sel.json "$STAGE/data/clustered_cath/"

cp README.md SETUP.md RERUN_V2.md RERUN_V3.md REUSE.md requirements.txt \
   "$STAGE/"

find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" -name '*.pyc' -delete

# Verify the snapshot stands on its own rather than trusting the copy. The
# leakage guard is the one that matters: if ESM-2 ever sees a true residue at
# a masked position, every masked-position number in the study is void.
echo "########## verifying the snapshot ##########"
PY=${PY:-$PWD/venv2/bin/python}
( cd "$STAGE" && "$PY" -m compileall -q . )
( cd "$STAGE" && PYTHONPATH=. HF_HUB_OFFLINE=1 "$PY" tests/test_esm_hybrid.py | tail -1 )
( cd "$STAGE" && PYTHONPATH=. "$PY" tests/test_no_undefined_names.py | tail -1 )
find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true

( cd "$OUT" && zip -rq code.zip code -x '*.pyc' '*__pycache__*' )

echo
echo "$STAGE: $(find "$STAGE" -type f | wc -l) files, $(du -sh "$STAGE" | cut -f1)"
echo "$OUT/code.zip: $(du -h "$OUT/code.zip" | cut -f1)"
