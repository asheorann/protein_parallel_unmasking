"""Paired reference-level statistics, and what this panel can actually resolve.

TWO SOURCES OF VARIATION, kept apart everywhere. Ten reference proteins, five
sampling seeds each. The seeds are not independent observations of the method:
they are repeated draws on the same conditioning input. So every comparison
between methods is made on the ten per-reference means, and the effective
sample size is TEN, not fifty.

Treating fifty sequences as fifty observations would shrink every interval by
about a factor of two and is the single easiest way to manufacture a result
that does not replicate. Three findings in the previous project died from
effects of this shape, so `resolvable_effect` is here to be printed BEFORE any
contrast, not after.

Pairing is what makes ten enough to be useful. Between-reference variance
dominates every endpoint here, and a paired comparison removes it, so the
relevant spread is the spread of the within-reference DIFFERENCE between two
methods, which is much smaller than the spread of either method alone.
"""
import numpy as np


def per_reference_means(records, value_key, condition=None):
    """{reference_id: mean over seeds} for one condition.

    Non-finite values are dropped, and a reference with nothing left is
    omitted rather than being counted as zero.
    """
    by = {}
    for r in records:
        if condition is not None and r.get("condition_id") != condition:
            continue
        v = r.get(value_key)
        if v is None or not np.isfinite(v):
            continue
        by.setdefault(r["reference_id"], []).append(float(v))
    return {k: float(np.mean(v)) for k, v in by.items() if v}


def paired_bootstrap(a_by_ref, b_by_ref, n_boot=10000, seed=0):
    """Paired difference a - b over the references present in both.

    Resamples REFERENCES, not sequences, which is the resampling unit that
    matches the comparison being made. Returns the observed difference, its
    interval, a sign-flip p-value, and the per-reference differences so a
    reader can see whether the effect is consistent or driven by one protein.
    """
    refs = sorted(set(a_by_ref) & set(b_by_ref))
    if len(refs) < 3:
        return dict(n=len(refs), diff=np.nan, lo=np.nan, hi=np.nan, p=np.nan,
                    note="fewer than 3 paired references")
    d = np.array([a_by_ref[r] - b_by_ref[r] for r in refs])
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, (n_boot, d.size), replace=True).mean(1)
    # sign-flip test: under the null the sign of each paired difference is
    # exchangeable, which is the right null for a paired design
    flips = rng.choice([-1.0, 1.0], (n_boot, d.size))
    null = (d[None, :] * flips).mean(1)
    return dict(n=len(refs), diff=float(d.mean()),
                lo=float(np.quantile(boot, 0.025)),
                hi=float(np.quantile(boot, 0.975)),
                p=float((np.abs(null) >= abs(d.mean())).mean()),
                sd_of_difference=float(d.std(ddof=1)),
                per_reference={r: float(v) for r, v in zip(refs, d)},
                n_positive=int((d > 0).sum()))


def resolvable_effect(sd_of_difference, n_refs, power=0.80, alpha=0.05):
    """Smallest paired difference this panel can detect, in the unit measured.

    Normal approximation, two-sided: (z_{1-a/2} + z_{power}) * sd / sqrt(n).
    Print it next to every contrast. A non-significant result is only
    informative once the reader knows what size of effect would have shown up.
    """
    z_a, z_b = 1.959963985, {0.80: 0.841621234, 0.90: 1.281551566,
                             0.95: 1.644853627}.get(power, 0.841621234)
    if not np.isfinite(sd_of_difference) or n_refs < 2:
        return float("nan")
    return float((z_a + z_b) * sd_of_difference / np.sqrt(n_refs))


def variance_split(records, value_key, condition=None):
    """How much spread is between references and how much is between seeds.

    If between-seed variance dominates, more seeds help and more proteins do
    not. If between-reference variance dominates, which is the expectation for
    every structural endpoint here, the opposite is true and the panel size is
    the binding constraint. Worth knowing before asking for more compute.
    """
    by = {}
    for r in records:
        if condition is not None and r.get("condition_id") != condition:
            continue
        v = r.get(value_key)
        if v is None or not np.isfinite(v):
            continue
        by.setdefault(r["reference_id"], []).append(float(v))
    groups = [np.array(v) for v in by.values() if len(v) >= 2]
    if len(groups) < 2:
        return dict(note="need >=2 references with >=2 seeds each")
    within = float(np.mean([g.var(ddof=1) for g in groups]))
    means = np.array([g.mean() for g in groups])
    between = float(means.var(ddof=1))
    tot = within + between
    return dict(n_references=len(groups),
                within_reference_var=within, between_reference_var=between,
                between_share=float(between / tot) if tot > 0 else np.nan,
                sd_within=float(np.sqrt(within)),
                sd_between=float(np.sqrt(between)))


def success_fraction(records, value_key, threshold, condition=None):
    """Share of sequences above a threshold, with the mean beside it.

    Reported because the previous project's conditioned distributions were
    bimodal: an arm either reached the fold or sat at background, and the band
    between held almost nothing, so the mean fell between the modes and
    described no actual sequence. Where that happens the fraction is the
    honest summary and the mean is the misleading one.
    """
    vals = [float(r[value_key]) for r in records
            if (condition is None or r.get("condition_id") == condition)
            and r.get(value_key) is not None
            and np.isfinite(r.get(value_key))]
    if not vals:
        return dict(n=0)
    v = np.array(vals)
    mid = float(((v > threshold - 0.1) & (v < threshold + 0.1)).mean())
    return dict(n=int(v.size), mean=float(v.mean()),
                median=float(np.median(v)),
                fraction_above=float((v >= threshold).mean()),
                threshold=threshold, mass_near_threshold=mid,
                bimodal_warning=bool(mid < 0.12 and 0.1 < (v >= threshold).mean() < 0.9))


def fmt(d, unit=""):
    """One-line rendering of a contrast, with its interval and sign count."""
    if not np.isfinite(d.get("diff", np.nan)):
        return "n/a (%s)" % d.get("note", "insufficient data")
    star = "*" if d["p"] < 0.05 else " "
    return ("%+.3f%s [%+.3f, %+.3f] %s  p=%.3f  n=%d  %d/%d refs positive"
            % (d["diff"], unit, d["lo"], d["hi"], star, d["p"], d["n"],
               d["n_positive"], d["n"]))
