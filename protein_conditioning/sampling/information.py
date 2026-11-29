"""How much information a conditioning mask actually hands the model.

WHY THIS EXISTS, and it is not bookkeeping. Two masks that specify the same
NUMBER of positions can carry very different amounts of information, because
revealing a common family label says less than revealing a rare one. In the
previous project a core-first selection that nominally specified 30 % of the
chain turned out to carry 49 bits where a uniformly random 30 % carried 144,
a factor of three. Comparing those two as equals would have been wrong, and
any "meaningful positions beat random positions" claim has to be made at
matched MEASURED bits or it is measuring the budget, not the strategy.

The quantity is the surprisal of the labels actually supplied:

    bits(mask) = sum over specified positions of  -log2 p(family at i)

where p is the family marginal over the reference set. A uniformly random
mask averages the marginal entropy H(family) per position. A mask that
over-selects the most common family averages less.

Selecting blocks for chemical HOMOGENEITY selects for low entropy almost by
definition, so expect the homogeneous arm to come in well below the random
arm at the same position count. That is the reason to match on bits.
"""
import numpy as np


def family_marginal(patterns, n_fam):
    """Family frequencies over a list/array of reference family patterns.

    `patterns` is anything iterable of integer label sequences; lengths may
    differ. Returns probabilities of length n_fam, with no zero entries so
    the log is always finite.
    """
    cnt = np.zeros(n_fam, dtype=np.float64)
    for pat in patterns:
        p = np.asarray(pat, dtype=np.int64).ravel()
        cnt += np.bincount(p, minlength=n_fam)[:n_fam]
    if cnt.sum() == 0:
        raise ValueError("no family labels given")
    cnt = np.maximum(cnt, 0.5)          # Laplace floor: never -inf surprisal
    return cnt / cnt.sum()


def marginal_entropy(p):
    """H(family) in bits. The per-position cost of a uniformly random mask."""
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def mask_bits(pattern, mask, p_fam):
    """Measured bits supplied by one mask over one reference pattern.

    pattern  (L,) int   the reference's family label at every position
    mask     (L,) bool  True where the label is given to the model
    p_fam    (K,) float family marginal from `family_marginal`
    """
    pattern = np.asarray(pattern, dtype=np.int64)
    mask = np.asarray(mask, dtype=bool)
    if pattern.shape != mask.shape:
        raise ValueError("pattern %s and mask %s differ"
                         % (pattern.shape, mask.shape))
    if not mask.any():
        return 0.0
    return float(-np.log2(np.asarray(p_fam)[pattern[mask]]).sum())


def exact_bits(pattern, mask, p_aa):
    """Measured bits when EXACT residues are supplied instead of families.

    The exact-residue control has to be placed on the same axis as the family
    arms, which means its bits are the surprisal of the residues revealed,
    not of their families. Supplying an exact residue at the same position is
    strictly more information, which is the point of the comparison: the
    family interface is the cheaper signal and the question is what it buys
    per bit.
    """
    pattern = np.asarray(pattern, dtype=np.int64)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return 0.0
    return float(-np.log2(np.asarray(p_aa)[pattern[mask]]).sum())


def residual_entropy_bound(pattern, mask, fam_sizes):
    """Upper bound, in bits, on what is still unknown after conditioning.

    Binding restricts a conditioned position to its family's members, so the
    entropy left there is at most log2|family|: 1 bit for a two-member family
    like K/R, up to log2(6) = 2.58 for aliphatic, against log2(20) = 4.32 for
    an unconstrained position.

    Two things read off this number.

      Upward: the entropy-bounded sampler decides how many positions it may
      commit together by how much uncertainty it is willing to accept at
      once, so a tighter bound permits larger parallel groups at the same
      error tolerance. Conditioning should therefore buy SPEED, and this is
      the quantity that predicts how much.

      Downward: a conditioned position has less room for any reordering rule
      to help, because what is left to get wrong there is smaller. The
      measured version of this is in sampling/selectors.py as the
      margin-versus-sensitivity diagnostic.

    It is an upper bound and nothing more. Context accumulates during
    generation and drives the real entropy below it, so the realised value is
    what the experiment measures; this is only the ceiling the mask sets
    before any sampling happens.
    """
    pattern = np.asarray(pattern, dtype=np.int64)
    mask = np.asarray(mask, dtype=bool)
    sizes = np.asarray(fam_sizes, dtype=np.float64)
    per = np.full(pattern.shape, np.log2(20.0))
    per[mask] = np.log2(sizes[pattern[mask]])
    return dict(total_bits=float(per.sum()),
                mean_bits_per_position=float(per.mean()),
                conditioned_bits=float(per[mask].sum()) if mask.any() else 0.0,
                free_bits=float(per[~mask].sum()) if (~mask).any() else 0.0)


def family_sizes(lut, n_fam):
    """Members per family, from the 20-residue lookup table."""
    lut = np.asarray(lut, dtype=np.int64)
    return np.bincount(lut, minlength=n_fam)[:n_fam].astype(np.int64)
