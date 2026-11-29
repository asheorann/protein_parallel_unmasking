"""Selector logic, with no model and no GPU.

Each test pins a property the sampler depends on. They are deliberately small
and readable: if one fails, the rule is wrong, not the harness.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from protein_conditioning.sampling import position_selectors


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    return bool(cond)


def main():
    ok = True
    L = 10
    conf = np.array([.9, .8, .7, .6, .5, .4, .3, .2, .1, .05])
    avail = np.ones(L, dtype=bool)

    sel = position_selectors.confidence_topk(conf, avail, 3)
    ok &= check("confidence takes the top 3 in order",
                sel.tolist() == [0, 1, 2])

    a2 = avail.copy(); a2[0] = a2[1] = False
    sel = position_selectors.confidence_topk(conf, a2, 3)
    ok &= check("confidence skips unavailable", sel.tolist() == [2, 3, 4])

    ok &= check("confidence never exceeds what is available",
                position_selectors.confidence_topk(conf, np.zeros(L, bool), 3).size == 0)

    # --- low_dep: position 1 is strongly coupled to 0, so 2 should join first
    dep = np.zeros((L, L)); known = np.zeros((L, L), dtype=bool)
    dep[0, 1] = dep[1, 0] = 0.9
    known[0, 1] = known[1, 0] = True
    for i in range(L):
        for j in range(L):
            if i != j and not known[i, j]:
                known[i, j] = True          # everything else measured, and zero
    sel, info = position_selectors.greedy_low_dependency(conf, dep, known, avail, 3, tau=0.3)
    ok &= check("low_dep anchors on the most confident position",
                info["anchor"] == 0)
    ok &= check("low_dep defers the strongly coupled position",
                1 not in sel.tolist() and sel.tolist() == [0, 2, 3])
    ok &= check("low_dep reports no fallback when all pairs are measured",
                info["fallback"] == 0)

    # --- unknown dependencies must not read as zero
    known2 = np.zeros((L, L), dtype=bool)
    known2[0, 1] = known2[1, 0] = True
    dep2 = np.zeros((L, L)); dep2[0, 1] = dep2[1, 0] = 0.9
    sel2, info2 = position_selectors.greedy_low_dependency(conf, dep2, known2, avail, 4,
                                          tau=0.3)
    ok &= check("unmeasured pairs are filled by confidence and counted",
                info2["fallback"] > 0)
    ok &= check("an unmeasured candidate is never certified as weakly coupled",
                info2["certified"] <= 1)

    # --- same size out as a matched-NFE comparison requires
    for k in (1, 3, 5, 10):
        s, _ = position_selectors.greedy_low_dependency(conf, dep, known, avail, k, tau=0.3)
        ok &= check("low_dep commits exactly k=%d" % k, s.size == k)

    # --- the budget must bind to the positions actually returned
    ent = np.array([1.8, 2.0, 0.2, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    n, sel = position_selectors.entropy_group(ent, avail, tolerance=1.0,
                                              order_by=conf)
    ok &= check("entropy group returns positions, not just a count",
                sel.size == n)
    ok &= check("committed group respects the budget it was given",
                n <= 1 or float(ent[sel].sum()) <= 1.0 + 1e-9)
    # confidence order puts the two high-entropy positions first, so a 1-bit
    # budget must admit at most one of them
    ok &= check("a high-entropy head is not smuggled in by confidence order",
                float(ent[sel].sum()) <= 1.0 + 1e-9 or sel.size == 1)
    n2, sel2 = position_selectors.entropy_group(ent, avail, tolerance=1.0)
    ok &= check("entropy order admits a larger group than confidence order",
                n2 >= n)

    # --- entropy-bounded grouping: the conditioning claim in miniature
    ent_free = np.full(L, 4.32)          # unconstrained position, log2(20)
    ent_bound = np.full(L, 1.00)         # two-member family, log2(2)
    n_free, _ = position_selectors.entropy_group(ent_free, avail, tolerance=5.0)
    n_bound, _ = position_selectors.entropy_group(ent_bound, avail, tolerance=5.0)
    ok &= check("tighter entropy admits a larger group at equal tolerance",
                n_bound > n_free)
    ok &= check("group size tracks the budget (4.32 bits each, 5.0 budget)",
                n_free == 1)
    ok &= check("group size tracks the budget (1.0 bits each, 5.0 budget)",
                n_bound == 5)
    ok &= check("at least one position is always committed, so sampling ends",
                position_selectors.entropy_group(np.full(L, 99.0), avail, 1.0)[0] == 1)

    # --- firing diagnostics
    f = position_selectors.firing(np.array([0, 2, 3]), np.array([0, 1, 2]))
    ok &= check("firing detects a changed set", f["fired"] and f["displaced"] == 1)
    f = position_selectors.firing(np.array([0, 1, 2]), np.array([0, 1, 2]))
    ok &= check("firing is silent when the set is unchanged",
                not f["fired"] and f["displacement_fraction"] == 0.0)

    # --- margin vs sensitivity
    margin = np.full(L, 0.5)
    d = np.zeros((L, L)); kn = np.zeros((L, L), dtype=bool)
    d[0, 5] = 0.9; kn[0, 5] = True        # position 5 is sensitive
    d[0, 6] = 0.1; kn[0, 6] = True        # position 6 is not
    r = position_selectors.margin_vs_sensitivity(margin, d, kn, avail)
    ok &= check("margin/sensitivity finds room only where sensitivity wins",
                r["measured"] == 2 and r["room"] == 1)

    print("\n%s" % ("ALL PASS" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
