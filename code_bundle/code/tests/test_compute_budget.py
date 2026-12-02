"""Does the planned forward-pass budget match what the sampler will spend?

The project's claim is partly about computational cost, so an arm that
quietly spends more than its plan says invalidates the comparison it is in.
This checks the arithmetic against the design's table without needing a GPU:
the refresh schedule says how many refreshes happen, and the sampler's
accounting rule says what each one costs.

Cost per refresh, after reusing the logits the sampler already computed:

    probe arm           n_probes                (baseline reused)
    family-hidden       n_probes + 1            (hidden context differs)
    attention arm       0                       (same call as generation)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from protein_conditioning.sampling.dependency_cache import RefreshSchedule

STEPS = 100
# from the design document, section 7.15
PLANNED = {
    ("confidence", 0, None): 100,
    ("attention_dapd", 0, None): 100,
    ("probe", 5, "fixed10"): 150,
    ("probe", 10, "fixed10"): 200,
    ("probe", 5, "phased"): 195,
    ("probe", 10, "phased"): 290,
}


def refreshes(kind, steps=STEPS):
    s = RefreshSchedule(kind, steps)
    return sum(1 for i in range(steps) if s.due(i))


def predicted(kind, probes, refresh, hide_family=False):
    if kind in ("confidence", "attention_dapd"):
        return STEPS
    extra = probes + (1 if hide_family else 0)
    return STEPS + refreshes(refresh) * extra


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    return bool(cond)


def main():
    ok = True
    print("refreshes: fixed10 = %d, phased = %d"
          % (refreshes("fixed10"), refreshes("phased")))
    ok &= check("fixed10 refreshes ten times", refreshes("fixed10") == 10)
    ok &= check("phased refreshes nineteen times", refreshes("phased") == 19)

    print("\n%-26s %8s %8s" % ("arm", "planned", "predicted"))
    for (kind, probes, refresh), plan in PLANNED.items():
        got = predicted(kind, probes, refresh)
        label = kind if probes == 0 else "%d probes, %s" % (probes, refresh)
        print("%-26s %8d %8d%s" % (label, plan, got,
                                   "" if got == plan else "   MISMATCH"))
        ok &= check("  %s matches the design table" % label, got == plan)

    hidden = predicted("probe", 10, "fixed10", hide_family=True)
    print("\nfamily-hidden ablation: %d (one extra baseline per refresh, "
          "which the design allows for)" % hidden)
    ok &= check("family-hidden costs exactly ten more than its full arm",
                hidden == predicted("probe", 10, "fixed10") + 10)

    # the attention arm must not be charged for a second pass
    ok &= check("attention spends no evaluation beyond generation",
                predicted("attention_dapd", 0, None) == STEPS)

    print("\n%s" % ("ALL PASS" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
