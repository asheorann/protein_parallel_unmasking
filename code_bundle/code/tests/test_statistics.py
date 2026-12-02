"""Statistics, on synthetic data with known answers."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from protein_conditioning.analysis import statistics


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    return bool(cond)


def records(per_ref_mean, n_seeds=5, noise=0.0, condition="c", seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i, m in enumerate(per_ref_mean):
        for s in range(n_seeds):
            out.append(dict(condition_id=condition, reference_id="ref%02d" % i,
                            seed=s, value=float(m + rng.normal(0, noise))))
    return out


def main():
    ok = True
    a = records([1.0] * 10, condition="a")
    b = records([0.5] * 10, condition="b")
    ma = statistics.per_reference_means(a, "value", "a")
    mb = statistics.per_reference_means(b, "value", "b")
    ok &= check("per-reference means collapse seeds", len(ma) == 10
                and abs(ma["ref00"] - 1.0) < 1e-9)

    d = statistics.paired_bootstrap(ma, mb)
    ok &= check("paired difference recovers a known constant offset",
                abs(d["diff"] - 0.5) < 1e-9 and d["n"] == 10)
    ok &= check("a perfectly consistent effect is significant", d["p"] < 0.05)
    ok &= check("all ten references point the same way",
                d["n_positive"] == 10)

    # a null: same distribution, different seeds
    a2 = records([1.0] * 10, noise=0.3, condition="a", seed=1)
    b2 = records([1.0] * 10, noise=0.3, condition="b", seed=2)
    d2 = statistics.paired_bootstrap(statistics.per_reference_means(a2, "value", "a"),
                                     statistics.per_reference_means(b2, "value", "b"))
    ok &= check("a true null is not significant", d2["p"] > 0.05)
    ok &= check("a null interval straddles zero", d2["lo"] < 0 < d2["hi"])

    # resolvable effect: known formula
    r = statistics.resolvable_effect(0.22, 10)
    ok &= check("resolvable effect matches (1.96+0.84)*sd/sqrt(n)",
                abs(r - (1.959963985 + 0.841621234) * 0.22 / np.sqrt(10)) < 1e-9)
    ok &= check("more references resolve smaller effects",
                statistics.resolvable_effect(0.22, 128) < r)

    # variance split: between-reference dominates by construction
    spread = records(np.linspace(0, 1, 10), noise=0.02, seed=3)
    v = statistics.variance_split(spread, "value")
    ok &= check("variance split attributes spread to references",
                v["between_share"] > 0.9)

    # success fraction and the bimodality tripwire
    bim = [dict(condition_id="c", reference_id="r", value=x)
           for x in ([0.29] * 50 + [0.70] * 50)]
    s = statistics.success_fraction(bim, "value", 0.5)
    ok &= check("success fraction counts above threshold",
                abs(s["fraction_above"] - 0.5) < 1e-9)
    ok &= check("bimodality is flagged when the middle band is empty",
                s["bimodal_warning"])
    uni = [dict(condition_id="c", reference_id="r", value=x)
           for x in np.linspace(0.3, 0.7, 100)]
    ok &= check("a spread-out distribution is not flagged",
                not statistics.success_fraction(uni, "value", 0.5)["bimodal_warning"])

    print("\n%s" % ("ALL PASS" if ok else "FAILURES ABOVE"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
