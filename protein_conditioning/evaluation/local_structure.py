"""Did the CONDITIONED region build what was asked of it. CPU.

    python -m protein_conditioning.evaluation.local_structure --experiment experiment2

WHY THIS STAGE IS THE PRIMARY ENDPOINT FOR EXPERIMENT 2. Global TM-score asks
whether the whole chain matches the reference fold. When only a quarter of the
chain is specified, that is the wrong question, and in the previous project a
partial-conditioning sweep measured with a global endpoint read as flat from
10 % through 50 %. Part of that flatness is the endpoint asking for too much.

So this stage asks the local question instead, inside the specified blocks:

  local C-alpha RMSD            deviation after aligning the block on its own,
                                which is shape preservation
  placement RMSD                the same block read out of a single GLOBAL
                                superposition of the whole chain, which is
                                where the block sits rather than what shape it
                                has. A block can have the right shape in the
                                wrong place, and reporting one number would
                                hide exactly that

Every number here is C-ALPHA RMSD. No N, C or O atom is used, so none of it is
backbone RMSD and it must not be written up as such.
  secondary structure agreement share of block positions whose assigned helix,
                                strand or coil matches the reference
  local pLDDT                   confidence inside the block, against outside it

For a block of one residue, local shape is meaningless; those rows get the
secondary-structure and pLDDT columns only, and a local TM-score is never
computed for a short region because it cannot be interpreted.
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
from protein_conditioning.evaluation.secondary_structure import assign_sse

MIN_BLOCK_FOR_GEOMETRY = 4      # below this, superposition is meaningless


def kabsch_fit(a, b):
    """Superpose a onto b. Returns (a_aligned, rmsd).

    Returning the ALIGNED COORDINATES, not only the scalar, is the point.
    Placement RMSD means "align the whole chain, then look at this window",
    which is impossible if the fit is thrown away: ESMFold's frame and the
    crystal's frame are unrelated, so subtracting raw coordinates measures
    the arbitrary offset between two coordinate systems and nothing else.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ca_, cb_ = a.mean(0), b.mean(0)
    a0, b0 = a - ca_, b - cb_
    u, _, vt = np.linalg.svd(a0.T @ b0)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    aligned = (a0 @ r) + cb_
    rmsd = float(np.sqrt(((aligned - b) ** 2).sum(1).mean()))
    return aligned, rmsd


def kabsch_rmsd(a, b):
    """RMSD after optimal superposition. C-alpha only, so this is C-alpha
    RMSD and must be reported as such, not as backbone RMSD: no N, C or O
    atom is used anywhere in this file."""
    return kabsch_fit(a, b)[1]


def score(gen, cid, refs, masks, structures):
    mid = gen["mask_id"]
    per_ref_masks = masks["masks"][mid]
    shared_regions = masks.get("evaluation_regions", {})
    npz = os.path.join(paths.FOLDED, "%s_ca.npz" % cid)
    folded_path = paths.stage_file("folded", cid)
    if not os.path.exists(npz) or not os.path.exists(folded_path):
        raise SystemExit("missing folded output for %s" % cid)
    coords = np.load(npz)
    folded = {("%s|%s" % (c["reference_id"], c["seed"])): c
              for c in json.load(open(folded_path))["cells"]}

    ref_ca, ref_sse = {}, {}
    for rid, r in refs.items():
        p = os.path.join(structures, "%s.pdb" % r["domain_id"])
        if not os.path.exists(p):
            continue
        ca, _ = read_pdb_ca(p)
        ca = np.asarray(ca, dtype=np.float64)
        if len(ca) < 30:
            continue
        # sequence order, via the mapping preparation stored. Indexing
        # straight into the PDB would reintroduce the offset that
        # preparation exists to detect.
        mapping = r.get("residue_mapping")
        if mapping is None:
            ref_ca[rid] = ca[:r["length"]]
        else:
            m = np.asarray(mapping, dtype=np.int64)
            arr = np.full((len(m), 3), np.nan)
            ok = (m >= 0) & (m < len(ca))
            arr[ok] = ca[m[ok]]
            ref_ca[rid] = arr
        ref_sse[rid] = r["sse"][:len(ref_ca[rid])]

    cells = []
    for c in gen["cells"]:
        rid, key = c["reference_id"], "%s|%s" % (c["reference_id"], c["seed"])
        if rid not in ref_ca or key not in coords:
            continue
        gen_ca = np.asarray(coords[key], dtype=np.float64)
        n = min(len(gen_ca), len(ref_ca[rid]))
        # references are selected complete, so this normally drops nothing.
        # Superposing a NaN row returns NaN and poisons every number derived
        # from it, so unmapped positions are excluded explicitly.
        usable = (np.isfinite(gen_ca[:n]).all(1)
                  & np.isfinite(ref_ca[rid][:n]).all(1))
        if usable.sum() < 4:
            continue
        gen_sse = assign_sse(gen_ca[:n]) if n >= 6 else "C" * n
        plddt = np.asarray(folded[key]["plddt_per_residue"], dtype=np.float64)

        rec = per_ref_masks[rid]
        # THE PRIMARY REGIONS ARE SHARED, NOT PER-CONDITION. Section 3.9 of
        # the design forbids comparing RMSD computed on one set of windows
        # against RMSD computed on another, so the block-10 windows frozen in
        # Phase 0 are used for every arm of the primary comparison, including
        # the block-1 arm and the unconditional arm.
        primary_regions = shared_regions.get(rid) or []
        blocks = rec.get("selected_blocks")
        if not blocks:
            pos = np.asarray(rec["selected_positions"], dtype=np.int64)
            blocks = [[int(p), int(p) + 1] for p in pos]
        mask = np.zeros(n, dtype=bool)
        for s, e in blocks:
            mask[s:min(e, n)] = True

        # placement: align the whole chain ONCE, keep the fitted coordinates,
        # then read each window out of that single global superposition
        fit_idx = np.flatnonzero(usable)
        aligned, whole = kabsch_fit(gen_ca[fit_idx], ref_ca[rid][fit_idx])
        gen_fit = np.full((n, 3), np.nan)
        gen_fit[fit_idx] = aligned
        shape, placement, agree = [], [], []
        for s, e in blocks:
            e = min(e, n)
            win = np.flatnonzero(usable[s:e]) + s if e > s else np.empty(0, int)
            if win.size >= MIN_BLOCK_FOR_GEOMETRY:
                shape.append(kabsch_rmsd(gen_ca[win], ref_ca[rid][win]))
                placement.append(float(np.sqrt(
                    ((gen_fit[win] - ref_ca[rid][win]) ** 2).sum(1).mean())))
            agree.append(float(np.mean(
                [gen_sse[i] == ref_sse[rid][i] for i in range(s, e)]))
                if e > s else None)
        agree = [v for v in agree if v is not None]

        # the same geometry read on the SHARED windows: this is the primary
        # endpoint, and it is comparable across every arm by construction
        shape_p, agree_p, plddt_p = [], [], []
        for s, e in primary_regions:
            e = min(int(e), n)
            s = int(s)
            win = np.flatnonzero(usable[s:e]) + s if e > s else np.empty(0, int)
            if win.size >= MIN_BLOCK_FOR_GEOMETRY:
                shape_p.append(kabsch_rmsd(gen_ca[win], ref_ca[rid][win]))
                agree_p.append(float(np.mean(
                    [gen_sse[i] == ref_sse[rid][i] for i in range(s, e)])))
                plddt_p.append(float(plddt[s:e].mean()))

        cells.append(dict(
            reference_id=rid, seed=c["seed"], block_count=len(blocks),
            positions_used=int(usable.sum()), positions_total=int(n),
            local_rmsd_shape=float(np.mean(shape)) if shape else None,
            local_rmsd_placement=float(np.mean(placement)) if placement else None,
            global_rmsd=whole,
            sse_agreement_conditioned=float(np.mean(agree)) if agree else None,
            sse_agreement_free=float(np.mean(
                [gen_sse[i] == ref_sse[rid][i]
                 for i in range(n) if not mask[i]])) if (~mask).any() else None,
            plddt_conditioned=float(plddt[:n][mask].mean()) if mask.any() else None,
            plddt_free=float(plddt[:n][~mask].mean()) if (~mask).any() else None,
            # primary endpoint, on the shared windows
            primary_rmsd=float(np.mean(shape_p)) if shape_p else None,
            primary_sse_agreement=float(np.mean(agree_p)) if agree_p else None,
            primary_plddt=float(np.mean(plddt_p)) if plddt_p else None,
            primary_region_count=len(primary_regions)))

    def avg(k):
        v = [c[k] for c in cells if c.get(k) is not None]
        return float(np.mean(v)) if v else None

    return dict(n=len(cells), mask_id=mid,
                evaluation_regions_source=masks.get(
                    "evaluation_regions_source"),
                mean_primary_rmsd=avg("primary_rmsd"),
                mean_primary_sse_agreement=avg("primary_sse_agreement"),
                mean_primary_plddt=avg("primary_plddt"),
                mean_local_rmsd_shape=avg("local_rmsd_shape"),
                mean_sse_agreement_conditioned=avg("sse_agreement_conditioned"),
                mean_sse_agreement_free=avg("sse_agreement_free"),
                mean_plddt_conditioned=avg("plddt_conditioned"),
                mean_plddt_free=avg("plddt_free"), cells=cells)


def main():
    ap = stage.parser(__doc__)
    ap.add_argument("--references", default=paths.REFERENCES)
    ap.add_argument("--masks", default=paths.MASKS)
    ap.add_argument("--structures", default=paths.STRUCTURES)
    a = ap.parse_args()
    refs = {r["reference_id"]: r for r in
            json.load(open(a.references))["references"]}
    masks = json.load(open(a.masks))
    stage.run_stage("local_structure", a,
                    lambda g, c: score(g, c, refs, masks, a.structures),
                    note="(local RMSD and secondary-structure agreement)")


if __name__ == "__main__":
    main()
