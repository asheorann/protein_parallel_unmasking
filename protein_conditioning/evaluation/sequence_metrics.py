"""Sequence-level endpoints. CPU, except pseudo-perplexity which wants a GPU.

    python -m protein_conditioning.evaluation.sequence_metrics --experiment experiment1
    python -m protein_conditioning.evaluation.sequence_metrics --no-perplexity

Four groups of numbers, and the distinctions between them matter because they
are easy to confuse:

  constraint satisfaction  share of specified positions whose written residue
                           is in the asked family. Hard binding makes this 1.0,
                           so it is a TRIPWIRE: below 1.0 means the binding
                           path is broken and the run is void.

  identity to the reference  split three ways: everywhere, inside the
                           conditioned positions, and outside them. Low
                           identity with high structural similarity is the
                           result worth having, so the two have to be reported
                           together. Identity inside conditioned positions is
                           bounded below by the constraint and says little; the
                           number that matters is identity OUTSIDE them.

  diversity                1 minus mean pairwise identity among the five
                           sequences from the SAME reference and the same mask.
                           Computed within a reference before averaging across
                           references: pooling across references would mix
                           generation diversity with differences in the inputs,
                           which is a different quantity entirely.

  pseudo-perplexity        ESM-2's surprise at the sequence. A secondary
                           plausibility measure, and not the likelihood of the
                           sequence under our sampler. It was retired as a
                           discriminator in the previous project because it
                           favoured opposite arms on two datasets, so it is
                           reported and not leaned on.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from protein_conditioning import paths
from protein_conditioning.evaluation import stage
from protein_conditioning.metrics import pairwise_identity

SCORER = {}


def get_esm2():
    if "esm2" not in SCORER:
        from protein_conditioning.metrics import ESM2Scorer
        SCORER["esm2"] = ESM2Scorer()
    return SCORER["esm2"]


def identity_split(seq, ref_seq, mask):
    """Identity everywhere, inside the conditioned set, and outside it."""
    s = np.array(list(seq[:len(ref_seq)]))
    r = np.array(list(ref_seq[:len(s)]))
    m = np.asarray(mask, dtype=bool)[:len(s)]
    same = s == r
    return dict(identity_global=float(same.mean()),
                identity_conditioned=float(same[m].mean()) if m.any() else None,
                identity_free=float(same[~m].mean()) if (~m).any() else None)


def score(gen, cid, refs, masks, with_perplexity=True):
    mid = gen["mask_id"]
    per_ref_masks = masks["masks"][mid]
    cells, by_ref = [], {}

    for c in gen["cells"]:
        rid = c["reference_id"]
        ref_seq = refs[rid]["sequence"]
        rec = per_ref_masks[rid]
        mask = np.zeros(rec["length"], dtype=bool)
        pos = np.asarray(rec["selected_positions"], dtype=np.int64)
        if pos.size:
            mask[pos] = True
        row = dict(reference_id=rid, seed=c["seed"],
                   # written for BOTH constraint kinds by the driver;
                   # family_compliance is kept only as a legacy alias
                   constraint_satisfaction=c.get(
                       "constraint_satisfaction", c.get("family_compliance")),
                   measured_bits=c.get("measured_bits"))
        row.update(identity_split(c["sequence"], ref_seq, mask))
        cells.append(row)
        by_ref.setdefault(rid, []).append((c["sequence"], mask))

    # diversity WITHIN each reference, then averaged across references
    diversity = {}
    for rid, items in by_ref.items():
        seqs = [s for s, _ in items]
        if len(seqs) < 2:
            continue
        m = items[0][1]
        inside = ["".join(np.array(list(s))[m]) for s in seqs] if m.any() else None
        outside = ["".join(np.array(list(s))[~m]) for s in seqs] if (~m).any() else None
        diversity[rid] = dict(
            diversity_global=float(1.0 - pairwise_identity(seqs)),
            diversity_conditioned=(float(1.0 - pairwise_identity(inside))
                                   if inside else None),
            diversity_free=(float(1.0 - pairwise_identity(outside))
                            if outside else None),
            n_unique=len(set(seqs)))

    if with_perplexity:
        scorer = get_esm2()
        for row, c in zip(cells, gen["cells"]):
            row["pseudo_perplexity"] = float(
                scorer.pseudo_perplexity(c["sequence"]))

    cp = [r["constraint_satisfaction"] for r in cells
          if r["constraint_satisfaction"] is not None]
    out = dict(n=len(cells), mask_id=mid,
               mean_constraint_satisfaction=float(np.mean(cp)) if cp else None,
               binding_intact=bool(not cp or min(cp) >= 1.0 - 1e-9),
               mean_identity_global=float(np.mean(
                   [r["identity_global"] for r in cells])),
               mean_diversity_global=(float(np.mean(
                   [d["diversity_global"] for d in diversity.values()]))
                   if diversity else None),
               per_reference_diversity=diversity, cells=cells)
    if cp and min(cp) < 1.0 - 1e-9:
        out["warning"] = ("constraint satisfaction below 1.0 with hard "
                          "binding: this condition is void")
    return out


def main():
    ap = stage.parser(__doc__)
    ap.add_argument("--references", default=paths.REFERENCES)
    ap.add_argument("--masks", default=paths.MASKS)
    ap.add_argument("--no-perplexity", action="store_true",
                    help="skip ESM-2, so the stage runs with no GPU")
    a = ap.parse_args()
    refs = {r["reference_id"]: r for r in
            json.load(open(a.references))["references"]}
    masks = json.load(open(a.masks))
    stage.run_stage("sequence_metrics", a,
                    lambda g, c: score(g, c, refs, masks,
                                       not a.no_perplexity),
                    note=("(no ESM-2)" if a.no_perplexity
                          else "(with ESM-2 pseudo-perplexity, GPU)"))


if __name__ == "__main__":
    main()
