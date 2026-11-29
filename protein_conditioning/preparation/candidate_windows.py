"""Candidate conditioning blocks: every contiguous window, annotated once.

Enumerating windows is cheap and doing it once keeps the generation jobs free
of any selection logic, which matters because the selection criteria must be
fixed before anything is generated. Experiment 2 then picks blocks by a
ranking computed here and nowhere else.

Two rankings, kept deliberately separate because they answer different
questions:

  chemical    family homogeneity, the fraction of the window belonging to its
              most common family. A homogeneous window is chemically
              organised but carries LITTLE information, since its labels are
              predictable. See sampling/bits.py.

  structural  mean burial. A window that is buried matters to the fold and
              may contain several different families.

A window can score high on one and low on the other, which is the reason not
to blend them into a single "meaningfulness" number.
"""
import numpy as np

# Size 1 is enumerated too: Experiment 2's block-size-1 arm and the
# "most buried individual residues" selection both need single positions as
# ranked candidates. Homogeneity is trivially 1.0 there, which is why the
# chemical strategy has no block-size-1 condition.
SIZES = (1, 5, 10, 25)


def _entropy(counts):
    p = np.asarray(counts, dtype=np.float64)
    tot = p.sum()
    if tot <= 0:
        return 0.0
    p = p[p > 0] / tot
    return float(-(p * np.log2(p)).sum())


def _longest_run(labels):
    best = run = 1
    for a, b in zip(labels[:-1], labels[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return int(best)


def enumerate_windows(pattern, n_fam, burial=None, sse=None, hydro=None,
                      sizes=SIZES, surprisal=None):
    """All contiguous windows of each size, with their annotations.

    pattern    (L,) int    family label per position
    burial     (L,) float  burial score per position, or None
    sse        (L,) str    'H' / 'E' / 'C' per position, or None
    hydro      (L,) float  hydrophobicity per position, or None
    surprisal  (K,) float  -log2 p(family), to report each window's bits

    Returns a list of dicts, one per window. `valid_structure` is False where
    any position in the window lacks coordinates, and those windows must not
    be chosen by a structural ranking.
    """
    pattern = np.asarray(pattern, dtype=np.int64)
    L = pattern.shape[0]
    out = []
    for size in sizes:
        for start in range(0, L - size + 1):
            end = start + size                      # half-open
            lab = pattern[start:end]
            counts = np.bincount(lab, minlength=n_fam)[:n_fam]
            dom = int(counts.argmax())
            rec = dict(
                start=int(start), end=int(end), block_size=int(size),
                family_sequence=lab.tolist(),
                dominant_family=dom,
                homogeneity=float(counts[dom] / size),
                all_same=bool(counts[dom] == size),
                longest_family_run=_longest_run(lab.tolist()),
                family_entropy=_entropy(counts),
            )
            if surprisal is not None:
                rec["bits"] = float(np.asarray(surprisal)[lab].sum())
            if burial is not None:
                b = np.asarray(burial, dtype=np.float64)[start:end]
                rec["mean_burial"] = (float(np.nanmean(b))
                                      if np.isfinite(b).any() else float("nan"))
                rec["buried_fraction"] = float(np.nanmean(b >= 0.75)) \
                    if np.isfinite(b).any() else float("nan")
                rec["valid_structure"] = bool(np.isfinite(b).all())
            else:
                rec["valid_structure"] = False
            if hydro is not None:
                h = np.asarray(hydro, dtype=np.float64)[start:end]
                rec["mean_hydrophobicity"] = float(np.nanmean(h))
            if sse is not None:
                s = list(sse[start:end])
                rec["helix_fraction"] = float(np.mean([c == "H" for c in s]))
                rec["strand_fraction"] = float(np.mean([c == "E" for c in s]))
                rec["single_element"] = bool(len(set(s)) == 1)
            out.append(rec)
    return out


def rank_key(strategy):
    """Score used to order windows, highest first. Fixed before generation."""
    if strategy == "homogeneous":
        # homogeneity first, then the longer same-family run as a tiebreak
        return lambda w: (w["homogeneity"], w["longest_family_run"])
    if strategy == "buried":
        return lambda w: (w["mean_burial"] if np.isfinite(
            w.get("mean_burial", np.nan)) else -1.0,)
    raise KeyError("rank_key has no strategy %r (random masks are drawn, "
                   "not ranked)" % strategy)


def select_blocks(windows, size, n_blocks, strategy, min_gap=1, L=None,
                  preplaced=()):
    """Greedy non-overlapping block selection by a fixed ranking.

    min_gap keeps selected blocks from touching. Two adjacent blocks of 10
    are one block of 20, which would quietly undo the block-size manipulation
    that Experiment 2 is built on, so the default leaves at least one free
    position between them.

    preplaced holds (start, end) intervals already committed for this
    reference, so a remainder block can be placed after the full-size ones
    without landing on top of them. Only the newly chosen blocks are
    returned.

    Returns (blocks, info). `blocks` is a list of (start, end) half-open
    intervals. If the budget cannot be met at this size, the shortfall is
    reported rather than silently filled with a different size.
    """
    cand = [w for w in windows if w["block_size"] == size]
    if strategy == "buried":
        cand = [w for w in cand if w.get("valid_structure")]
    cand = sorted(cand, key=rank_key(strategy), reverse=True)
    taken, blocks = [tuple(b) for b in preplaced], []
    for w in cand:
        if len(blocks) >= n_blocks:
            break
        s, e = w["start"], w["end"]
        if any(not (e + min_gap <= ts or te + min_gap <= s)
               for ts, te in taken):
            continue
        taken.append((s, e))
        blocks.append((s, e))
    blocks.sort()
    info = dict(strategy=strategy, block_size=int(size),
                requested=int(n_blocks), achieved=len(blocks),
                complete=bool(len(blocks) == n_blocks), min_gap=int(min_gap))
    if blocks:
        chosen = [w for w in windows if w["block_size"] == size
                  and (w["start"], w["end"]) in set(blocks)]
        info["mean_homogeneity"] = float(np.mean(
            [w["homogeneity"] for w in chosen]))
        mb = [w.get("mean_burial", np.nan) for w in chosen]
        info["mean_burial"] = (float(np.nanmean(mb))
                               if np.isfinite(mb).any() else float("nan"))
    return blocks, info


def random_blocks(L, size, n_blocks, rng, min_gap=1, tries=4000,
                  preplaced=()):
    """Non-overlapping blocks at random positions, same spacing rule.

    Rejection sampling rather than a clever construction, because at these
    budgets (50 of 200 positions) it succeeds immediately and a transparent
    method is worth more than a fast one here.
    """
    fixed = [tuple(b) for b in preplaced]
    for _ in range(tries):
        blocks = []
        ok = True
        for _ in range(n_blocks):
            placed = False
            for _ in range(200):
                s = int(rng.integers(0, L - size + 1))
                e = s + size
                if all(e + min_gap <= ts or te + min_gap <= s
                       for ts, te in blocks + fixed):
                    blocks.append((s, e))
                    placed = True
                    break
            if not placed:
                ok = False
                break
        if ok:
            blocks.sort()
            return blocks
    raise RuntimeError("could not place %d non-overlapping blocks of size %d "
                       "in length %d with gap %d" % (n_blocks, size, L, min_gap))


def blocks_to_mask(blocks, L):
    m = np.zeros(L, dtype=bool)
    for s, e in blocks:
        m[s:e] = True
    return m
