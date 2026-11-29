"""Which masked positions to commit together.

Everything here is numpy over arrays of length L (at most 256), deliberately
kept out of torch. The model stays in torch; selection is pure combinatorics
on its outputs, so it can be unit-tested without a GPU and the rules can be
read without reading a sampler loop.

The rules:

    confidence   top-k by the probability of the token to be written. The
                 MaskGIT/DPLM default and the baseline everything else is
                 measured against.
    random       uniform. A positive control: if the protocol cannot see this
                 arm lose, its nulls are not nulls.
    margin       top-k by top1 minus top2. arXiv 2611.33823 proves that a
                 position whose margin exceeds its sensitivity cannot have its
                 top prediction changed by revealing other positions, so
                 maximum-margin decoding already commits dependency-ready
                 positions. That makes this the baseline their theory says is
                 sufficient, and therefore the one to beat.
    low_dep      ours: anchor on the most confident position, then add
                 candidates that are CERTIFIED weakly dependent on everything
                 already selected. Unknown dependencies are not treated as
                 zero; a candidate whose coupling has not been measured cannot
                 be certified and is only used to fill the group by
                 confidence, which is recorded as a fallback.
    entropy_grp  not a choice of positions but of how MANY: grow the group
                 while the summed entropy of its members stays under a
                 tolerance. Conditioning caps a position's entropy at
                 log2|family|, so a more constrained sequence should admit
                 larger groups at the same tolerance. That is the speed claim.

Every rule returns positions plus a diagnostics dict, because what the rule
DID is as important as the sequences it produced: a rule that never changes
the committed set cannot be responsible for any difference in quality, and
the previous project's clearest diagnostic was exactly this firing fraction.
"""
import numpy as np

RULES = ("confidence", "random", "margin", "low_dep", "entropy_group")


# ---------------------------------------------------------------- baselines
def confidence_topk(conf, avail, k):
    """Indices of the k most confident available positions."""
    c = np.where(avail, conf, -np.inf)
    k = int(min(k, int(avail.sum())))
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    return np.argsort(-c, kind="stable")[:k].astype(np.int64)


def margin_topk(margin, avail, k):
    return confidence_topk(margin, avail, k)


def random_pick(avail, k, rng):
    idx = np.flatnonzero(avail)
    k = int(min(k, idx.size))
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    return np.sort(rng.choice(idx, k, replace=False)).astype(np.int64)


# ------------------------------------------------------- dependency-aware
def greedy_low_dependency(conf, dep, known, avail, k, tau=None, weight=None,
                          symmetrise="max"):
    """Commit k positions, preferring certified weak coupling to the group.

    conf   (L,)    confidence per position
    dep    (L, L)  measured dependency; dep[i, j] is the shift at j caused by
                   revealing i. Only entries flagged in `known` are used.
    known  (L, L)  bool, which entries were actually measured
    avail  (L,)    bool, which positions are still masked
    k              how many to commit this step, matched across samplers
    tau            threshold mode: a candidate is admissible if its coupling
                   to every selected position is certified below tau
    weight         weighted mode: score = conf - weight * coupling, used when
                   a threshold is too brittle. Exactly one of tau/weight.

    Returns (selected, info). `info` carries the fallback accounting, which is
    what tells you afterwards whether the rule did anything at all.
    """
    if (tau is None) == (weight is None):
        raise ValueError("give exactly one of tau= or weight=")
    avail = avail.copy()
    k = int(min(k, int(avail.sum())))
    if k <= 0:
        return np.empty(0, dtype=np.int64), dict(n=0, fallback=0, certified=0)

    def coupling(i, chosen):
        """Symmetrised coupling of i to the chosen set, and whether it is
        fully known. Unknown anywhere means not certifiable."""
        if not chosen:
            return 0.0, True
        vals, ok = [], True
        for j in chosen:
            a, b = dep[i, j], dep[j, i]
            ka, kb = known[i, j], known[j, i]
            if not (ka or kb):
                ok = False
                continue
            if ka and kb:
                vals.append(max(a, b) if symmetrise == "max" else 0.5 * (a + b))
            else:
                vals.append(a if ka else b)      # one-sided approximation
        return (max(vals) if vals else 0.0), ok

    order = np.argsort(-np.where(avail, conf, -np.inf), kind="stable")
    chosen, certified, fallback = [], 0, 0

    # the anchor is always the most confident available position, so the arm
    # differs from confidence only in who JOINS it, never in where it starts
    anchor = int(order[0])
    chosen.append(anchor)
    avail[anchor] = False

    while len(chosen) < k:
        best, best_score, best_ok = None, -np.inf, False
        for i in order:
            i = int(i)
            if not avail[i]:
                continue
            cpl, ok = coupling(i, chosen)
            if tau is not None:
                if ok and cpl < tau:
                    best, best_ok = i, True
                    break                        # first admissible in conf order
            else:
                s = conf[i] - weight * cpl if ok else -np.inf
                if s > best_score:
                    best, best_score, best_ok = i, s, ok
        if best is None or not best_ok:
            # nothing certifiable left: fill by confidence and say so
            rest = [int(i) for i in order if avail[i]]
            take = rest[:k - len(chosen)]
            chosen.extend(take)
            fallback += len(take)
            for i in take:
                avail[i] = False
            break
        chosen.append(best)
        certified += 1
        avail[best] = False

    sel = np.sort(np.array(chosen, dtype=np.int64))
    return sel, dict(n=int(sel.size), certified=int(certified),
                     fallback=int(fallback), anchor=anchor)


# ------------------------------------------------------- entropy-bounded size
def entropy_group(entropy, avail, tolerance, order_by=None, k_max=None,
                  k_min=1):
    """Which positions may be committed at once under an entropy budget.

    RETURNS THE POSITIONS, AND THE CALLER MUST COMMIT THOSE. Returning only a
    COUNT and letting the sampler then pick its own positions by confidence
    was a real bug here: the budget was computed on one set and spent on
    another, so the entropy constraint did not hold on anything that was
    actually written. With a 1-bit budget the rule might admit two positions
    of 0.2 and 0.3 bits, and the sampler would commit two different positions
    carrying 1.8 and 2.0.

    `order_by` is the score the candidates are walked in, highest first; pass
    confidence to follow EB-Sampler, which sorts by an error proxy and then
    accumulates entropy. With `order_by=None` the walk is by ascending
    entropy, which admits the largest group for a given budget but ignores
    how confident the model is about those positions.

    Either way the stopping rule is the same and it is the point: entropy
    bounds the dependence paid by committing a group independently, so a
    budget on summed entropy is a budget on that error.

    Why it is the right instrument for the conditioning claim: binding caps a
    conditioned position's entropy at log2|family|, at most 2.58 bits for the
    six-member aliphatic family and 1 bit for a two-member one, against 4.32
    unconstrained. A more constrained sequence therefore fits more positions
    under the same tolerance and should finish in fewer forward passes. The
    prediction is monotone in conditioning fraction and is what experiment 4
    measures.
    """
    idx = np.flatnonzero(avail)
    if idx.size == 0:
        return 0, np.empty(0, dtype=np.int64)
    if order_by is None:
        order = idx[np.argsort(entropy[idx], kind="stable")]
    else:
        order = idx[np.argsort(-np.asarray(order_by)[idx], kind="stable")]
    run, take = 0.0, []
    for i in order:
        if take and run + entropy[i] > tolerance:
            break
        run += float(entropy[i])
        take.append(int(i))
        if k_max is not None and len(take) >= k_max:
            break
    if len(take) < k_min:
        take = list(order[:k_min])
    sel = np.sort(np.array(take, dtype=np.int64))
    return len(sel), sel


def entropy_group_size(entropy, avail, tolerance, **kw):
    """Deprecated alias. Use entropy_group and COMMIT WHAT IT RETURNS."""
    return entropy_group(entropy, avail, tolerance, **kw)


# ------------------------------------------------------------- diagnostics
def firing(selected, conf_selected):
    """Did the rule change the committed set, and by how much.

    A rule that fires on few steps cannot explain a quality difference. In the
    previous project harm from a gating rule was linear in this number at
    r^2 = 0.991, which is how a schedule that "fixed" a mechanism was shown to
    have merely switched it off.
    """
    a, b = set(int(i) for i in selected), set(int(i) for i in conf_selected)
    n = max(len(b), 1)
    return dict(fired=bool(a != b),
                displaced=len(b - a),
                displacement_fraction=len(b - a) / n)


def margin_vs_sensitivity(margin, dep, known, avail):
    """Fraction of available positions where any reordering rule could matter.

    arXiv 2611.33823: if a position's margin exceeds the sensitivity of its
    prediction to other reveals, nothing revealed elsewhere can change its top
    choice, so it is already dependency-ready and no selection rule can help
    there. The complement is the only place a rule has room to act.

    Reported split by conditioned and unconditioned positions, because binding
    both widens margins and shrinks sensitivity, so the theory predicts
    conditioning shrinks the room. Positions with no measured sensitivity are
    counted separately rather than assumed either way.
    """
    idx = np.flatnonzero(avail)
    if idx.size == 0:
        return dict(n=0)
    sens, has = np.zeros(idx.size), np.zeros(idx.size, dtype=bool)
    for a, j in enumerate(idx):
        col = known[:, j]
        if col.any():
            sens[a] = dep[col, j].max()
            has[a] = True
    room = has & (margin[idx] < sens)
    return dict(n=int(idx.size), measured=int(has.sum()),
                room=int(room.sum()),
                room_fraction=float(room.sum() / max(int(has.sum()), 1)),
                mean_margin=float(margin[idx].mean()),
                mean_sensitivity=float(sens[has].mean()) if has.any() else None)
