"""Fold every generated sequence with ESMFold. GPU.

    python -m protein_conditioning.evaluation.fold_conditions --experiment experiment1

Writes, per sequence: pLDDT, pTM, pAE, the composite foldability flag, and the
per-residue pLDDT, which the local-structure stage needs. CA coordinates are
written to a sidecar .npz rather than into the JSON, because they are large and
only the structural stages read them.

Three things worth knowing about these numbers.

pLDDT is a structure predictor's CONFIDENCE, not a measurement of folding, and
not of stability or function. It is reported because the field reports it.

pTM here is recomputed per sequence from the logits. The HuggingFace port's
`ptm` field is a batch maximum, so every pTM number produced before that fix in
the previous project was wrong, and the fix lives in metrics.py.

Foldability is the composite the decoding-order literature uses: pLDDT > 80 and
pTM > 0.7 and pAE < 10. It matters alongside mean pLDDT because a confidently
predicted single long helix scores a high pLDDT and is not a protein.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from protein_conditioning import paths
from protein_conditioning.evaluation import stage

SCORER = {}


def get_scorer():
    if "esmfold" not in SCORER:
        from protein_conditioning.metrics import ESMFoldScorer
        SCORER["esmfold"] = ESMFoldScorer()
    return SCORER["esmfold"]


def score(gen, cid, batch_size=4, seeds=()):
    cells_in = stage.subset_by_seed(gen["cells"], seeds)
    gen = dict(gen, cells=cells_in)
    seqs = [c["sequence"] for c in gen["cells"]]
    out = get_scorer().fold(seqs, batch_size=batch_size)
    coords = {}
    cells = []
    for i, c in enumerate(gen["cells"]):
        key = "%s|%s" % (c["reference_id"], c["seed"])
        coords[key] = np.asarray(out["ca"][i], dtype=np.float32)
        cells.append(dict(
            reference_id=c["reference_id"], seed=c["seed"],
            domain_id=c.get("domain_id"),
            plddt=float(out["plddt"][i]), ptm=float(out["ptm"][i]),
            pae=float(out["pae"][i]), foldable=float(out["foldable"][i]),
            plddt_per_residue=[round(float(v), 2)
                               for v in out["plddt_res"][i]]))
    np.savez_compressed(
        os.path.join(paths.FOLDED, "%s_ca.npz" % cid), **coords)
    return dict(n=len(cells), mean_plddt=float(np.mean(out["plddt"])),
                mean_ptm=float(np.mean(out["ptm"])),
                foldable_fraction=float(np.mean(out["foldable"])),
                coordinates_file="%s_ca.npz" % cid, cells=cells)


def main():
    ap = stage.parser(__doc__)
    ap.add_argument("--batch-size", type=int, default=4)
    stage.add_seed_argument(ap, help_extra="Two seeds gives 20 structures "
                            "per condition across all ten references.")
    a = ap.parse_args()
    stage.run_stage("folded", a,
                    lambda g, c: score(g, c, a.batch_size, a.seeds),
                    note=("(ESMFold, GPU, seeds %s)" % (a.seeds or "all")))


if __name__ == "__main__":
    main()
