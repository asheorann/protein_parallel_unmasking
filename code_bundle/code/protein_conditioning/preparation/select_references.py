"""Choose the ten reference proteins, before anything is generated.

The panel has to span structure, so selection is stratified on measured
secondary-structure composition from the crystal coordinates: three mainly
alpha, three mainly beta, four mixed, which is the split the design asks for.

THE RULE THAT MATTERS: nothing about generated sequence quality enters this
choice. Only the reference's own sequence and structure do. A panel picked
because it generates well is a panel that cannot test anything, and three
findings in the previous project died from selection effects of exactly this
shape.

Within each structural stratum the candidates are ordered by how complete
their coordinates are and then by a fixed seed, so the choice is reproducible
and does not depend on list order.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from protein_conditioning import paths

# a candidate is "mainly" one element if that element dominates by this margin
MARGIN = 0.10


def stratum(rec):
    h, e = rec["helix_fraction"], rec["strand_fraction"]
    if h - e > MARGIN and h >= 0.20:
        return "alpha"
    if e - h > MARGIN and e >= 0.20:
        return "beta"
    return "mixed"


def choose(cands, want=(("alpha", 3), ("beta", 3), ("mixed", 4)), seed=0):
    """Pick the panel. Returns (chosen, report)."""
    # A reference is eligible only if every evaluated position has a
    # coordinate AND that coordinate is the right one. `n_missing == 0` alone
    # is not enough: coordinates can be present but shifted against the
    # sequence, which is worse than missing because nothing downstream can
    # detect it.
    def mapped(c):
        return c.get("alignment", {}).get("exact_match", False)

    pool = [c for c in cands
            if c["has_structure"] and c["n_missing"] == 0 and mapped(c)]
    # Deliberately NOT a fallback pool. A reference with missing or shifted
    # coordinates is excluded outright: downstream alignment would either
    # return NaN or quietly compare the wrong residues, and there is no
    # benefit to carrying that complication when complete references exist.
    excluded = [c for c in cands if c["has_structure"]
                and (c["n_missing"] > 0 or not mapped(c))]
    rng = np.random.default_rng(seed)
    by = {}
    for c in pool:
        by.setdefault(stratum(c), []).append(c)
    for k in by:
        order = rng.permutation(len(by[k]))
        shuffled = [by[k][i] for i in order]
        # COMPLETE DOMAINS FIRST. A truncated domain is missing residues that
        # packed against the ones kept, so the deposited structure is not the
        # structure of the fragment being conditioned; Ref-TM against it is
        # then measuring the wrong target. Truncated candidates stay in the
        # pool, but they are only reached when a stratum has too few complete
        # ones, and the report says so. The shuffle still decides the order
        # inside each group, so selection stays seed-reproducible.
        by[k] = sorted(enumerate(shuffled),
                       key=lambda p: (bool(p[1].get("truncated")), p[0]))
        by[k] = [c for _, c in by[k]]

    chosen, report = [], []
    for name, n in want:
        avail = by.get(name, [])
        take = avail[:n]
        if len(take) < n:
            report.append("stratum %s: wanted %d, found %d"
                          % (name, n, len(take)))
        for c in take:
            c = dict(c)
            c["stratum"] = name
            chosen.append(c)
        n_trunc_here = sum(1 for c in take if c.get("truncated"))
        if n_trunc_here:
            report.append(
                "stratum %s used %d truncated domain(s): too few complete "
                "domains near the target length were available, so these "
                "carry a structure whose remaining contacts were cut"
                % (name, n_trunc_here))
    if excluded:
        report.append("%d candidate(s) excluded for incomplete or unmapped "
                      "coordinates" % len(excluded))
    short = sum(n for _, n in want) - len(chosen)
    if short > 0:
        # top up from whatever strata have spares, then from partial-coordinate
        # candidates, recording every substitution
        # v[n:] are the candidates of a stratum beyond the n it was asked for.
        # This read len(n), which raises TypeError on an int, so the top-up
        # crashed on the one path it exists for: a stratum that is short.
        spare = [c for k, v in by.items() for c in v[
            dict(want).get(k, 0):]]
        for c in spare[:short]:
            c = dict(c)
            c["stratum"] = stratum(c) + "(topup)"
            chosen.append(c)
            report.append("topped up from another stratum with %s"
                          % c["domain_id"])
        if len(chosen) < sum(n for _, n in want):
            report.append(
                "PANEL IS SHORT. %d of %d filled. Candidates whose "
                "coordinates do not map cleanly onto their sequence are NOT "
                "used as a fallback: a shifted structure makes every "
                "structural number wrong in a way nothing downstream can "
                "detect. Download more structures, or lower the panel size "
                "deliberately." % (len(chosen), sum(n for _, n in want)))
    return chosen, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--residues", default=paths.RESIDUES)
    ap.add_argument("--n-alpha", type=int, default=3)
    ap.add_argument("--n-beta", type=int, default=3)
    ap.add_argument("--n-mixed", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-pilot", type=int, default=3,
                    help="validation proteins for the dependency pilot, "
                         "chosen disjoint from the final panel")
    ap.add_argument("--out", default=paths.REFERENCES)
    ap.add_argument("--pilot-out", default=paths.PILOT_REFERENCES)
    ap.add_argument("--allow-short", action="store_true",
                    help="proceed with fewer references than requested. Off "
                         "by default: a panel that silently shrinks changes "
                         "every effect size in the paper without anyone "
                         "noticing.")
    a = ap.parse_args()

    d = json.load(open(a.residues))
    chosen, report = choose(d["candidates"],
                            (("alpha", a.n_alpha), ("beta", a.n_beta),
                             ("mixed", a.n_mixed)), a.seed)
    for i, c in enumerate(chosen):
        c["reference_id"] = "ref%02d" % i

    # THE PILOT PANEL IS DISJOINT BY CONSTRUCTION. Hyperparameters are chosen
    # on these proteins and the final numbers are reported on the others. If
    # the two sets overlapped, the probe count, refresh schedule and
    # threshold would all be tuned on the test set, which is the selection
    # bias this project has already been bitten by three times. Selecting
    # both panels in one pass makes the overlap impossible rather than
    # something to remember to check.
    taken = {c["domain_id"] for c in chosen}
    remaining = [c for c in d["candidates"] if c["domain_id"] not in taken]
    n_each = max(1, a.n_pilot // 3)
    pilot, pilot_report = choose(
        remaining, (("alpha", n_each), ("beta", n_each),
                    ("mixed", a.n_pilot - 2 * n_each)), a.seed + 1000)
    for i, c in enumerate(pilot):
        c["reference_id"] = "pilot%02d" % i
    overlap = taken & {c["domain_id"] for c in pilot}
    if overlap:
        raise SystemExit("pilot and final panels overlap: %s" % overlap)

    base = dict(config=vars(a), partition=d["partition"],
                family_names=d["family_names"], fam_lut=d["fam_lut"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(dict(base, notes=report, references=chosen,
                   panel="final"), open(a.out, "w"))
    json.dump(dict(base, notes=pilot_report, references=pilot,
                   panel="pilot"), open(a.pilot_out, "w"))

    want_total = a.n_alpha + a.n_beta + a.n_mixed
    if len(chosen) < want_total and not a.allow_short:
        raise SystemExit(
            "PANEL SHORT: %d of %d references. Every effect size and every "
            "resolvable-effect calculation in the analysis assumes %d.\n"
            "Candidates whose coordinates do not map cleanly onto their "
            "sequence are deliberately not used to fill the gap.\n"
            "Either download more structures, or re-run with --allow-short "
            "and record the smaller panel size in the paper.\n%s"
            % (len(chosen), want_total, want_total, "\n".join(report)))
    if len(pilot) < a.n_pilot and not a.allow_short:
        raise SystemExit("PILOT PANEL SHORT: %d of %d. Same reasoning."
                         % (len(pilot), a.n_pilot))
    print("chose %d references -> %s" % (len(chosen), a.out))
    print("%-8s %-10s %-8s %6s %6s %6s %5s %5s %13s"
          % ("ref", "domain", "stratum", "helix", "strand", "coil", "miss",
             "len", "domain"))
    for c in chosen:
        full = c.get("truncated_from", c["length"])
        # say the word rather than leaving a bare number to interpret: ten
        # rows reading "complete" is the check, and a CUT row is the one thing
        # to look at before the panel is accepted
        state = ("CUT from %d" % full) if c.get("truncated") else "complete"
        print("%-8s %-10s %-8s %6.2f %6.2f %6.2f %5d %5d %13s"
              % (c["reference_id"], c["domain_id"], c["stratum"],
                 c["helix_fraction"], c["strand_fraction"],
                 c["coil_fraction"], c["n_missing"], c["length"], state))
    n_trunc = sum(1 for c in chosen if c.get("truncated"))
    if n_trunc:
        print("\n%d of %d references are CUT from a longer domain. Complete "
              "domains are preferred and taken first, so this means a "
              "stratum had too few of them. A fragment of a domain may not "
              "fold independently into the conformation its structure shows, "
              "which weakens what a reference TM-score means for it. "
              "Download more structures for that stratum if you can; "
              "otherwise record these in the paper.\n  %s"
              % (n_trunc, len(chosen),
                 ", ".join("%s (%s, %d of %d residues)"
                           % (c["reference_id"], c["stratum"], c["length"],
                              c.get("truncated_from", c["length"]))
                           for c in chosen if c.get("truncated"))))
    print("\npilot panel (%d, disjoint from the final panel) -> %s"
          % (len(pilot), a.pilot_out))
    for c in pilot:
        print("%-8s %-10s %-8s %6.2f %6.2f %6.2f %5d"
              % (c["reference_id"], c["domain_id"], c["stratum"],
                 c["helix_fraction"], c["strand_fraction"],
                 c["coil_fraction"], c["n_missing"]))
    for r in report + pilot_report:
        print("NOTE:", r)


if __name__ == "__main__":
    main()
