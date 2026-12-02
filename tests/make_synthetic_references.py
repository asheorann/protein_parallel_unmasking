"""Build a synthetic references.json so the Phase 0 pipeline can be tested
before any structure is downloaded.

Sequences are real (the 128 held-out CATH domains that ship in data/), but
burial and secondary structure are synthetic. That is enough to exercise mask
construction, block selection and the bits accounting, which is all pure
combinatorics over the family pattern. It is NOT enough to test the buried
strategy's biology, only its mechanics.

    python tests/make_synthetic_references.py   # -> results/preparation/references.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from protein_conditioning import paths
from protein_conditioning.alphabet import AA_IDX, PARTITIONS, family_table, trace
from protein_conditioning.preparation.burial import burial_score, is_buried

# lengths deliberately differ: references are complete domains now, not
# everything cut to a round 200, so the variable-length budget path is what
# the fixture exercises
LENGTHS = (200, 213, 187, 240)
N_REFS = 10


def main(out=paths.REFERENCES, seed=0):
    names, lut = family_table(PARTITIONS["dms6"])
    seqs = json.load(open(os.path.join(
        paths.DATA, "clustered_cath", "heldout_patterns.json")))["seqs"]
    seqs = [s for s in seqs if len(s) >= min(LENGTHS)][:N_REFS]
    rng = np.random.default_rng(seed)

    refs = []
    for i, s in enumerate(seqs):
        # each reference keeps its own length, as a complete domain would
        L = min(LENGTHS[i % len(LENGTHS)], len(s))
        s = s[:L]
        # a plausible-looking globular fold: points on a jittered spiral, so
        # the coordination proxy produces a real spread rather than noise
        t = np.linspace(0, 6 * np.pi, L)
        ca = np.stack([np.cos(t) * 9, np.sin(t) * 9, t * 1.6], 1)
        ca = ca + rng.normal(0, 1.2, ca.shape)
        bur = burial_score(ca)
        fam = lut[[AA_IDX[c] for c in s]]
        sse = "".join(rng.choice(list("HEC"), L, p=[0.4, 0.3, 0.3]))
        refs.append(dict(
            reference_id="ref%02d" % i, domain_id="fake%02d" % i,
            cath_name="synthetic", cand_index=i, sequence=s, length=L,
            family=fam.tolist(),
            hydrophobicity=np.round(trace(s, "eisenberg"), 4).tolist(),
            sse=sse,
            burial=[round(float(v), 4) for v in bur],
            buried=is_buried(bur).tolist(),
            has_coords=[True] * L, n_missing=0, has_structure=True,
            stratum=["alpha", "beta", "mixed"][i % 3],
            helix_fraction=float(np.mean([c == "H" for c in sse])),
            strand_fraction=float(np.mean([c == "E" for c in sse])),
            coil_fraction=float(np.mean([c == "C" for c in sse])),
        ))

    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(dict(config=dict(synthetic=True, seed=seed),
                   partition="dms6", family_names=names,
                   fam_lut=lut.tolist(),
                   notes=["SYNTHETIC FIXTURE: burial and SSE are fabricated"],
                   references=refs), open(out, "w"))
    print("wrote synthetic fixture: %d references -> %s" % (len(refs), out))
    return out


if __name__ == "__main__":
    main()
