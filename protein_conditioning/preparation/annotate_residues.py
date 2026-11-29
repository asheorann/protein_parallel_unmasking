"""Per-residue annotations for every candidate reference, from its structure.

Runs on CPU. Needs the deposited structures on disk first:

    python -m protein_conditioning.preparation.fetch_structures --out data/cath_domains

For each candidate domain this writes, per position: the residue, its family
label, hydrophobicity, secondary structure from CA geometry, the burial proxy,
and whether coordinates exist at all.

ORDER MATTERS. This runs before reference selection, not after, because the
ten references are chosen to span secondary-structure composition and that
composition is measured here. Choosing first and annotating second would mean
choosing on the domain id alone.

Secondary structure comes from eval/sse.py, which assigns H/E/C from CA-CA
distance patterns. It was validated on 127 of these domains and separates
mainly-alpha from mainly-beta at AUC 1.000, which is what licenses using it in
place of DSSP. Burial is the coordination proxy in preparation/burial.py and is
never reported as solvent accessibility.
"""
import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from protein_conditioning import paths
from protein_conditioning.alphabet import AA_IDX, PARTITIONS, family_table, trace
from protein_conditioning.evaluation.reference_tm import read_pdb_ca
from protein_conditioning.evaluation.secondary_structure import assign_sse
from protein_conditioning.preparation.burial import burial_score, is_buried

ID_RE = re.compile(r"cath\|[\d_]+\|(\w+)/")


def candidate_table(ids_file, patterns_file):
    """(domain_id, sequence) for each held-out pattern source, in order.

    The pattern file holds the 128 sequences and their indices into the
    candidate list; the ids file maps an index to its CATH domain name. This
    is the same mapping preparation/fetch_structures.py uses to download, so the
    two cannot drift apart.
    """
    rows = [l.rstrip("\n").split("\t") for l in open(ids_file)]
    names = [r[1] if len(r) > 1 else r[0] for r in rows]
    pf = json.load(open(patterns_file))
    out = []
    for i, seq in zip(pf["dev_indices"], pf["seqs"]):
        m = ID_RE.search(names[i])
        out.append(dict(cand_index=int(i),
                        domain_id=(m.group(1) if m else None),
                        cath_name=names[i], sequence=seq))
    return out, pf


def map_coordinates(seq, pdb_seq, ca, length, max_offset=50):
    """Line the structure up with the sequence instead of assuming it lines up.

    THE ASSUMPTION THIS REPLACES. Taking the first `length` CA atoms and
    calling them positions 0..length-1 of the sequence is only correct when
    the deposited structure has every residue, in order, starting at the same
    place. A single unresolved residue shifts everything after it, and
    nothing downstream would notice: burial would be attributed to the wrong
    residues, the buried-block selection would pick the wrong windows, and
    local RMSD would compare the wrong regions against each other. Every
    structural number would be quietly wrong.

    So the PDB's own sequence is read and matched against the reference. A
    constant offset is searched for and applied; anything else is reported as
    a mismatch and the reference is dropped by select_references rather than
    silently used.

    Returns (coords, mapping, report). `mapping[i]` is the coordinate index
    for sequence position i, or -1 where there is none.
    """
    s = seq[:length]
    L = len(s)
    coords = np.full((L, 3), np.nan)
    mapping = np.full(L, -1, dtype=np.int64)
    if ca is None or not len(ca):
        return coords, mapping, dict(sequence_coordinate_match=0.0,
                                     offset=None, n_mapped=0,
                                     exact_match=False,
                                     note="no coordinates")
    ca = np.asarray(ca, dtype=np.float64)
    pdb_seq = pdb_seq or ""

    best_off, best_score = 0, -1.0
    if pdb_seq:
        for off in range(-max_offset, max_offset + 1):
            hits = tot = 0
            for i in range(L):
                j = i + off
                if 0 <= j < len(pdb_seq):
                    tot += 1
                    hits += int(pdb_seq[j] == s[i])
            # require at least half the sequence to overlap, so an offset is
            # never chosen on the strength of a handful of matching residues
            if tot >= max(3, L // 2):
                score = hits / tot
                if score > best_score:
                    best_off, best_score = off, score
    else:
        best_off, best_score = 0, float("nan")

    n_mapped = 0
    for i in range(L):
        j = i + best_off
        if 0 <= j < len(ca) and (not pdb_seq or (j < len(pdb_seq)
                                                 and pdb_seq[j] == s[i])):
            coords[i] = ca[j]
            mapping[i] = j
            n_mapped += 1
    return coords, mapping, dict(
        sequence_coordinate_match=float(best_score),
        offset=int(best_off), n_mapped=int(n_mapped),
        exact_match=bool(n_mapped == L),
        note=("aligned at offset %d" % best_off) if pdb_seq
              else "PDB gave no sequence; positions assumed in order")


def annotate_one(seq, ca, lut, length, pdb_seq=None):
    """Per-residue annotations for one domain, truncated to `length`."""
    s = seq[:length]
    L = len(s)
    fam = lut[[AA_IDX[c] for c in s]]
    hyd = trace(s, scale="eisenberg")

    coords, mapping, align = map_coordinates(seq, pdb_seq, ca, length)
    have = np.isfinite(coords).all(1)

    sse = ["C"] * L
    if have.sum() >= 6:
        # assign on the contiguous prefix that has coordinates; gaps inside a
        # deposited domain are rare and are left as coil rather than guessed
        sub = assign_sse(coords[have])
        j = 0
        for i in range(L):
            if have[i]:
                sse[i] = sub[j]
                j += 1
    bur = burial_score(coords)
    return dict(
        sequence=s, length=int(L),
        family=fam.tolist(),
        hydrophobicity=np.round(hyd, 4).tolist(),
        sse="".join(sse),
        burial=[None if not np.isfinite(v) else round(float(v), 4)
                for v in bur],
        buried=is_buried(bur).tolist(),
        has_coords=have.tolist(),
        residue_mapping=mapping.tolist(),
        n_missing=int((~have).sum()),
        truncated_from=int(len(seq)),
        truncated=bool(len(seq) > length),
        alignment=align,
        helix_fraction=float(np.mean([c == "H" for c in sse])),
        strand_fraction=float(np.mean([c == "E" for c in sse])),
        coil_fraction=float(np.mean([c == "C" for c in sse])),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default=os.path.join(
        paths.DATA, "clustered_cath", "devcand_ids.txt"))
    ap.add_argument("--patterns", default=os.path.join(
        paths.DATA, "clustered_cath", "heldout_patterns.json"))
    ap.add_argument("--structures", default=paths.STRUCTURES)
    ap.add_argument("--length", type=int, default=200,
                    help="target domain length")
    ap.add_argument("--tolerance", type=int, default=40,
                    help="a domain whose own length is within this many "
                         "residues of --length is kept COMPLETE rather than "
                         "cut to --length; only longer domains are truncated")
    ap.add_argument("--partition", default="dms6")
    ap.add_argument("--out", default=paths.RESIDUES)
    a = ap.parse_args()

    names, lut = family_table(PARTITIONS[a.partition])
    cands, _ = candidate_table(a.ids, a.patterns)
    # PREFER COMPLETE DOMAINS. Cutting a 240-residue domain down to a round
    # 200 throws away residues that pack against the ones we keep, so the
    # structure we then ask a model to reproduce is not a structure the
    # fragment actually folds into. Anything from length-tolerance upward is
    # therefore kept at its own full length; only domains longer than
    # length+tolerance are truncated, and those are marked so selection can
    # avoid them.
    lo = a.length - a.tolerance
    hi = a.length + a.tolerance
    cands = [c for c in cands if len(c["sequence"]) >= lo]

    recs, n_struct = [], 0
    for c in cands:
        pdb = os.path.join(a.structures, "%s.pdb" % c["domain_id"])
        ca, pdb_seq = None, None
        if c["domain_id"] and os.path.exists(pdb):
            try:
                ca, pdb_seq = read_pdb_ca(pdb)
                n_struct += 1
            except Exception as e:                      # noqa: BLE001
                print("  (%s unreadable: %s)" % (c["domain_id"], e))
        use = len(c["sequence"]) if len(c["sequence"]) <= hi else a.length
        rec = dict(c)
        rec.update(annotate_one(c["sequence"], ca, lut, use,
                                pdb_seq=pdb_seq))
        rec["target_length"] = int(a.length)
        rec["has_structure"] = ca is not None
        recs.append(rec)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(config=vars(a), partition=a.partition,
                   family_names=names, fam_lut=lut.tolist(),
                   n_candidates=len(recs), n_with_structure=n_struct,
                   candidates=recs), open(a.out, "w"))
    exact = [r for r in recs if r.get("alignment", {}).get("exact_match")]
    shifted = [r for r in recs if r.get("has_structure")
               and r.get("alignment", {}).get("offset")]
    print("annotated %d candidates (%d with structures) -> %s"
          % (len(recs), n_struct, a.out))
    print("  sequence matches coordinates exactly : %d" % len(exact))
    print("  needed a non-zero offset             : %d" % len(shifted))
    partial = [r for r in recs if r.get("has_structure")
               and not r.get("alignment", {}).get("exact_match")]
    if partial:
        print("  NOT fully mapped (excluded from the panel by "
              "select_references): %d" % len(partial))
        for r in partial[:5]:
            al = r["alignment"]
            print("    %-10s match %.2f, %d of %d positions mapped"
                  % (r["domain_id"], al["sequence_coordinate_match"],
                     al["n_mapped"], r["length"]))
    if n_struct == 0:
        print("NOTE: no structures found in %s. Run "
              "`python -m protein_conditioning.preparation.fetch_structures` first, or reference "
              "selection will have no structural axis to stratify on."
              % a.structures)


if __name__ == "__main__":
    main()
