"""Build and freeze every conditioning mask, before any generation.

A mask says which positions the model is told about. It does NOT say how the
model samples, so masks are shared across samplers: Experiment 3 compares six
samplers on the identical 25 % mask, which is only meaningful if that mask was
fixed once and written to disk.

MASK IDS. A mask is identified by what it specifies, not by which experiment
uses it:

    f25_rand_b10_fam
    |   |    |   |
    |   |    |   fam (family labels) | exact (exact residues)
    |   |    block size: b1 | b5 | b10 | b25
    |   selection: rand | chem | buried
    conditioning fraction

Condition ids in protein_conditioning/experiment_plan.py are an experiment prefix plus a mask id
plus a sampler, so you can always see which mask a run used.

TWO RULES BUILT IN HERE.

Nested fractions. The 10 % mask is a subset of the 25 % mask, which is a
subset of the 50 %, by drawing one permutation per reference and taking
prefixes. Without nesting, a difference between fractions could be which
positions were drawn rather than how many.

Mask seeds are separate from generation seeds. A mask is drawn once per
reference and reused across all five sampling seeds, so variation across
seeds is sampling variation and nothing else.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from protein_conditioning import paths
from protein_conditioning.alphabet import AA_IDX
from protein_conditioning.preparation import candidate_windows
from protein_conditioning.sampling import information

FRACTIONS = (0.0, 0.10, 0.25, 0.50, 1.00)
BLOCK_SIZES = (1, 5, 10, 25)
BLOCK_FRACTION = 0.25          # Experiment 2 specifies a quarter of the chain


def block_plan(L, fraction=BLOCK_FRACTION, sizes=BLOCK_SIZES):
    """How many blocks of each size make up `fraction` of a chain of L.

    References are no longer all exactly 200 residues: complete domains are
    preferred over domains truncated to a round number, so L varies. The
    budget is therefore derived from each reference's own length instead of
    assuming 200, and the leftover is placed as one short remainder block so
    that every block size specifies the SAME number of positions. If the
    remainder were dropped, the block-size conditions would differ in how
    much information they supply as well as how it is grouped, and the
    comparison Experiment 2 exists to make would be confounded.

        L=200 -> 50 positions -> {1: (50, 0), 5: (10, 0), 10: (5, 0),
                                  25: (2, 0)}       (the old fixed plan)
        L=213 -> 53 positions -> {1: (53, 0), 5: (10, 3), 10: (5, 3),
                                  25: (2, 3)}
    """
    n = int(round(fraction * L))
    return {int(s): (n // s, n % s) for s in sizes if n >= s}
BLOCK_STRATEGIES = ("random", "homogeneous", "buried")


def mask_id(frac, selection, block_size, kind):
    """A mask's name says exactly what it specifies, in full words.

        fraction25_random_block10_family
        |          |      |       |
        |          |      |       what is supplied: family | exact
        |          |      block size in residues
        |          position selection: random | homogeneous | buried
        conditioning percentage
    """
    return "fraction%d_%s_block%d_%s" % (round(frac * 100), selection,
                                         block_size, kind)


def nested_position_masks(L, fractions, rng):
    """Random individual positions, each fraction a subset of the next."""
    order = rng.permutation(L)
    out = {}
    for f in fractions:
        k = int(round(f * L))
        m = np.zeros(L, dtype=bool)
        m[order[:k]] = True
        out[f] = m
    return out


def _record(ref, mask, p_fam, p_aa, fam_sizes, blocks=None, info=None,
            kind="family"):
    """One reference's entry for one mask, with its information accounting."""
    pattern = np.asarray(ref["family"], dtype=np.int64)
    aa = np.array([AA_IDX[c] for c in ref["sequence"]], dtype=np.int64)
    L = pattern.shape[0]
    pos = np.flatnonzero(mask)
    rec = dict(
        reference_id=ref["reference_id"], domain_id=ref["domain_id"],
        length=int(L), conditioned_count=int(mask.sum()),
        conditioning_fraction=float(mask.sum() / L),
        selected_positions=pos.tolist(),
        supplied_family_labels=pattern[mask].tolist(),
        measured_bits=information.mask_bits(pattern, mask, p_fam),
        nominal_bits=float(mask.sum() * information.marginal_entropy(p_fam)),
        residual=information.residual_entropy_bound(pattern, mask, fam_sizes),
    )
    if kind == "exact":
        rec["supplied_exact_residues"] = aa[mask].tolist()
        rec["measured_bits"] = information.exact_bits(aa, mask, p_aa)
    if blocks is not None:
        rec["selected_blocks"] = [[int(s), int(e)] for s, e in blocks]
    if info is not None:
        rec["selection_info"] = info
    if mask.any():
        bur = np.array([np.nan if v is None else v for v in ref["burial"]],
                       dtype=np.float64)[mask]
        rec["achieved_burial"] = (float(np.nanmean(bur))
                                  if np.isfinite(bur).any() else None)
        cnt = np.bincount(pattern[mask], minlength=len(p_fam))
        rec["family_composition"] = cnt.tolist()
    return rec


def build(refs, p_fam, p_aa, fam_sizes, n_fam, fractions=FRACTIONS,
          sizes=BLOCK_SIZES, seed=0, min_gap=1):
    """All masks for all references. Returns {mask_id: {ref_id: record}}."""
    out = {}

    for ref in refs:
        L = len(ref["family"])
        # NEVER hash() here. Python randomises str hashing per interpreter
        # session, so the same seed produced different masks on different
        # runs, and every sampler is supposed to see the SAME mask. sha256 is
        # stable across sessions, machines and versions.
        ref_seed = int.from_bytes(
            hashlib.sha256(ref["reference_id"].encode()).digest()[:4], "little")
        rng = np.random.default_rng([seed, ref_seed])
        pattern = np.asarray(ref["family"], dtype=np.int64)
        burial = np.array([np.nan if v is None else v for v in ref["burial"]],
                          dtype=np.float64)
        hyd = np.asarray(ref["hydrophobicity"], dtype=np.float64)
        sur = -np.log2(np.asarray(p_fam))
        plan = block_plan(L, sizes=sizes)
        # enumerate the remainder sizes too, or a strategy would have no
        # candidate windows to rank when it comes to place the short block
        want_sizes = sorted({s for s in plan} |
                            {r for _, r in plan.values() if r >= 1})
        wins = candidate_windows.enumerate_windows(pattern, n_fam, burial=burial,
                                   sse=ref["sse"], hydro=hyd, surprisal=sur,
                                   sizes=want_sizes)

        # --- Experiment 1: nested random individual positions
        nested = nested_position_masks(L, fractions, rng)
        for f, m in nested.items():
            for kind in ("family",) + (("exact",) if f == 0.25 else ()):
                mid = mask_id(f, "random", 1, kind)
                out.setdefault(mid, {})[ref["reference_id"]] = _record(
                    ref, m, p_fam, p_aa, fam_sizes, kind=kind)

        # --- Experiment 2: blocks at 25 %, three selection strategies
        for size, (n_blocks, remainder) in plan.items():
            for strat in BLOCK_STRATEGIES:
                if strat == "homogeneous" and size == 1:
                    continue        # a single residue is trivially homogeneous
                if strat == "random" and size == 1:
                    continue        # identical to the f25 cell above; reused
                if strat == "random":
                    blocks = candidate_windows.random_blocks(L, size, n_blocks, rng,
                                             min_gap=min_gap)
                    info = dict(strategy="random", block_size=size,
                                requested=n_blocks, achieved=len(blocks),
                                complete=True, min_gap=min_gap)
                else:
                    blocks, info = candidate_windows.select_blocks(wins, size, n_blocks,
                                                   strat, min_gap=min_gap, L=L)
                if remainder >= 1:
                    # one shorter block carries the leftover positions, so
                    # this condition specifies the same count as every other
                    # block size on this reference
                    if strat == "random":
                        extra = candidate_windows.random_blocks(
                            L, remainder, 1, rng, min_gap=min_gap,
                            preplaced=blocks)
                        einfo = dict(achieved=len(extra), complete=True)
                    else:
                        extra, einfo = candidate_windows.select_blocks(
                            wins, remainder, 1, strat, min_gap=min_gap, L=L,
                            preplaced=blocks)
                    blocks = sorted(list(blocks) + list(extra))
                    info = dict(info)
                    info["remainder_block"] = dict(
                        size=int(remainder), achieved=int(einfo["achieved"]),
                        complete=bool(einfo["complete"]))
                    info["complete"] = bool(info.get("complete", True)
                                            and einfo["complete"])
                info["n_specified"] = int(sum(e - s for s, e in blocks))
                m = candidate_windows.blocks_to_mask(blocks, L)
                kinds = ("family",) + (("exact",) if (size == 1 and
                                                      strat == "buried") else ())
                for kind in kinds:
                    mid = mask_id(0.25, strat, size, kind)
                    out.setdefault(mid, {})[ref["reference_id"]] = _record(
                        ref, m, p_fam, p_aa, fam_sizes, blocks=blocks,
                        info=info, kind=kind)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--references", default=paths.REFERENCES)
    ap.add_argument("--fractions", type=float, nargs="+", default=FRACTIONS)
    ap.add_argument("--seed", type=int, default=0,
                    help="mask seed, deliberately separate from the "
                         "generation seeds")
    ap.add_argument("--min-gap", type=int, default=1,
                    help="free positions required between selected blocks, "
                         "so two adjacent blocks of 10 are not one of 20")
    ap.add_argument("--out", default=paths.MASKS)
    a = ap.parse_args()

    d = json.load(open(a.references))
    refs = d["references"]
    # Section 3.3: record what is known about overlap with the training
    # corpus. Never claim a reference is unseen without having checked.
    homology = {}
    hp = os.path.join(os.path.dirname(a.references), "..", "..", "data",
                      "clustered_cath", "heldout_patterns.json")
    hp = os.path.normpath(hp)
    if os.path.exists(hp):
        h = json.load(open(hp))
        homology = dict(
            source=os.path.relpath(hp),
            purge_evalue=h.get("config", {}).get("evalue"),
            n_patterns=h.get("n_patterns"),
            n_patterns_with_training_relative=h.get(
                "n_patterns_with_relative"),
            training_sequences_purged=h.get("n_purged"),
            note="the checkpoint was retrained after deleting every BLAST "
                 "relative of these pattern sources at this E-value, so the "
                 "references are purged rather than merely held out")
    lut = np.asarray(d["fam_lut"], dtype=np.int64)
    n_fam = int(lut.max()) + 1
    pats = [r["family"] for r in refs]
    p_fam = information.family_marginal(pats, n_fam)
    aas = [[AA_IDX[c] for c in r["sequence"]] for r in refs]
    p_aa = information.family_marginal(aas, 20)
    fam_sizes = information.family_sizes(lut, n_fam)

    masks = build(refs, p_fam, p_aa, fam_sizes, n_fam,
                  fractions=tuple(a.fractions), seed=a.seed,
                  min_gap=a.min_gap)

    # Section 3.9: the PRIMARY block comparison must be read on ONE set of
    # regions, not on each condition's own blocks. Comparing RMSD computed on
    # different windows across arms is the error that section forbids. So the
    # five 10-residue windows of the random block-10 mask become the shared
    # evaluation regions, and the block-1 arm and the unconditional arm are
    # read on those same windows.
    primary = mask_id(0.25, "random", 10, "family")
    regions = {rid: rec.get("selected_blocks", [])
               for rid, rec in masks.get(primary, {}).items()}
    if not regions:
        raise SystemExit("cannot fix evaluation regions: mask %s missing"
                         % primary)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(config=vars(a), partition=d["partition"],
                   training_homology=homology,
                   evaluation_regions=regions,
                   evaluation_regions_source=primary,
                   family_names=d["family_names"], fam_lut=lut.tolist(),
                   family_marginal=p_fam.tolist(),
                   family_entropy_bits=information.marginal_entropy(p_fam),
                   aa_marginal=p_aa.tolist(),
                   n_references=len(refs), masks=masks), open(a.out, "w"))

    print("built %d masks x %d references -> %s"
          % (len(masks), len(refs), a.out))
    print("\n%-22s %6s %8s %8s %8s %6s" % ("mask_id", "n_pos", "bits",
                                           "nominal", "homog", "burial"))
    for mid in sorted(masks):
        rs = list(masks[mid].values())
        hm = [r.get("selection_info", {}).get("mean_homogeneity")
              for r in rs]
        hm = [v for v in hm if v is not None]
        bu = [r.get("achieved_burial") for r in rs]
        bu = [v for v in bu if v is not None]
        print("%-22s %6d %8.1f %8.1f %8s %6s"
              % (mid, int(np.mean([r["conditioned_count"] for r in rs])),
                 float(np.mean([r["measured_bits"] for r in rs])),
                 float(np.mean([r["nominal_bits"] for r in rs])),
                 ("%.2f" % np.mean(hm)) if hm else "-",
                 ("%.2f" % np.mean(bu)) if bu else "-"))
    incomplete = [(mid, r["reference_id"])
                  for mid, d2 in masks.items() for r in d2.values()
                  if not r.get("selection_info", {}).get("complete", True)]
    if incomplete:
        print("\nINCOMPLETE (flagged, not silently resized):")
        for mid, rid in incomplete:
            print("  %s / %s" % (mid, rid))


if __name__ == "__main__":
    main()
