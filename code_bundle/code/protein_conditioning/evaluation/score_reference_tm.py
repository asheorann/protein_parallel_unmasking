"""TM-score of each generated structure against its reference's crystal. CPU.

    python -m protein_conditioning.evaluation.score_reference_tm --experiment experiment1

Needs the folded stage first, because it aligns ESMFold's predicted
coordinates to the deposited ones.

This is the strongest endpoint in the project: the reference is experimental,
not predicted. 0.5 is the conventional same-fold threshold, and an unrelated
pair from this domain set scores about 0.29, which is the floor every number
here is read against.

THE PERMUTED CONTROL IS NOT OPTIONAL. Aligning each generated structure to a
DIFFERENT reference answers the one alternative a paired mean cannot: that the
sequences fold into some generically domain-like shape that scores well against
anything. If that were true the permuted mean would also be high. In the
previous project it collapsed from 0.596 to 0.303, which is what licensed the
claim that the fold belongs to the source.

Only the reference's own coordinates are experimental. The generated structure
is a prediction from a model whose training set was never purged, so it has
seen these domains. The result says the generated sequence carries enough
signal for a predictor that knows the fold to recover it, which is weaker than
physical evidence and has to be stated that way. The random-partition control
bounds how much of the effect that can explain.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from protein_conditioning import paths
from protein_conditioning.evaluation import stage
from protein_conditioning.evaluation.reference_tm import read_pdb_ca


def load_references(references_file):
    return {r["reference_id"]: r for r in
            json.load(open(references_file))["references"]}


def reference_coordinates(ref, structures):
    """Coordinates in SEQUENCE order, using the mapping preparation stored.

    Taking `ca[:length]` would undo the alignment work: preparation already
    established which coordinate belongs to which residue, and a reference
    whose structure starts five residues in would otherwise be compared
    against the wrong positions here even though the mismatch was detected
    earlier. Row i of what this returns is residue i, or NaN if unmapped.
    """
    p = os.path.join(structures, "%s.pdb" % ref["domain_id"])
    if not os.path.exists(p):
        return None
    ca, _ = read_pdb_ca(p)
    ca = np.asarray(ca, dtype=np.float64)
    if len(ca) < 30:
        return None
    mapping = ref.get("residue_mapping")
    if mapping is None:
        # a reference prepared before mappings existed; fall back, loudly
        print("  (%s has no residue_mapping; assuming coordinates are in "
              "sequence order)" % ref["domain_id"])
        return ca[:ref["length"]]
    m = np.asarray(mapping, dtype=np.int64)
    out = np.full((len(m), 3), np.nan)
    ok = (m >= 0) & (m < len(ca))
    out[ok] = ca[m[ok]]
    return out


def score(gen, cid, refs, structures, permute_seed=1):
    from tmtools import tm_align
    npz = os.path.join(paths.FOLDED, "%s_ca.npz" % cid)
    if not os.path.exists(npz):
        raise SystemExit("missing %s: run fold_conditions first" % npz)
    coords = np.load(npz)

    ref_ca, ref_seq = {}, {}
    for rid, r in refs.items():
        ca = reference_coordinates(r, structures)
        if ca is not None:
            n = min(len(ca), r["length"])
            ref_ca[rid] = ca[:n]
            ref_seq[rid] = r["sequence"][:n]

    ids = sorted(ref_ca)
    rng = np.random.default_rng(permute_seed)
    perm = rng.permutation(len(ids))
    for i in range(len(perm)):
        if perm[i] == i:                 # never a sequence against its own
            perm[i] = (i + 1) % len(perm)
    permuted = {ids[i]: ids[perm[i]] for i in range(len(ids))}

    cells = []
    for c in gen["cells"]:
        rid = c["reference_id"]
        key = "%s|%s" % (rid, c["seed"])
        if rid not in ref_ca or key not in coords:
            continue
        gen_ca = np.asarray(coords[key], dtype=np.float64)

        def paired(ref_id):
            """Positions where BOTH structures have coordinates.

            References are selected to be complete, so this should drop
            nothing. It is here because feeding a NaN row to TM-align returns
            NaN or raises, and a structural number that silently becomes NaN
            is worse than one that is absent.
            """
            r = ref_ca[ref_id]
            n = min(len(gen_ca), len(r))
            ok = (np.isfinite(gen_ca[:n]).all(1)
                  & np.isfinite(r[:n]).all(1))
            idx = np.flatnonzero(ok)
            seq = "".join(c["sequence"][i] for i in idx)
            rseq = "".join(ref_seq[ref_id][i] for i in idx)
            return gen_ca[idx], r[idx], seq, rseq, int(ok.sum()), n

        g, r_, s, rs, n_used, n_tot = paired(rid)
        if n_used < 30:
            continue
        res = tm_align(g, r_, s, rs)
        other = permuted[rid]
        g2, r2, s2, rs2, n_used2, _ = paired(other)
        res_p = (tm_align(g2, r2, s2, rs2) if n_used2 >= 30 else None)
        cells.append(dict(reference_id=rid, seed=c["seed"],
                          positions_used=n_used, positions_total=n_tot,
                          reference_tm=float(res.tm_norm_chain2),
                          reference_rmsd=float(res.rmsd),
                          permuted_reference_id=other,
                          permuted_tm=(float(res_p.tm_norm_chain2)
                                       if res_p is not None else None)))
    tm = np.array([c["reference_tm"] for c in cells]) if cells else np.zeros(0)
    pm = np.array([c["permuted_tm"] for c in cells
                   if c["permuted_tm"] is not None]) if cells else np.zeros(0)
    return dict(n=len(cells),
                mean_reference_tm=float(tm.mean()) if tm.size else None,
                fraction_above_0_5=float((tm >= 0.5).mean()) if tm.size else None,
                fraction_above_0_6=float((tm >= 0.6).mean()) if tm.size else None,
                mean_permuted_tm=float(pm.mean()) if pm.size else None,
                cells=cells)


def main():
    ap = stage.parser(__doc__)
    ap.add_argument("--references", default=paths.REFERENCES)
    ap.add_argument("--structures", default=paths.STRUCTURES)
    a = ap.parse_args()
    refs = load_references(a.references)
    stage.run_stage("reference_tm", a,
                    lambda g, c: score(g, c, refs, a.structures),
                    note="(TM-align against deposited coordinates)")


if __name__ == "__main__":
    main()
