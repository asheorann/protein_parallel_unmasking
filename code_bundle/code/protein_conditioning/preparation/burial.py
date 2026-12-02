"""Per-residue burial from CA coordinates alone.

There is no DSSP, biotite, freesasa or Biopython in the environment these
experiments run in, so solvent accessibility cannot be computed properly.
The substitute is a nonlocal coordination number: how many other residues sit
within a cutoff of this one, ignoring near neighbours along the chain. A
residue in the core has many; a residue on the surface has few.

This is a PROXY and is reported as one. Never call it solvent accessibility,
and never report it as a fraction of exposed area, because it is neither.

If DSSP or freesasa is installed later, `relative_accessibility` is the hook
to replace, and the window rankings should be rebuilt from the real values.
"""
import numpy as np

CUTOFF = 10.0        # angstroms, CB-less approximation using CA positions
SEQ_SKIP = 2         # |i - j| <= 2 is chain adjacency, not packing


def coordination(ca, cutoff=CUTOFF, seq_skip=SEQ_SKIP):
    """(L,3) CA coordinates -> (L,) count of nonlocal neighbours within cutoff.

    NaN rows (missing coordinates) contribute to nobody and receive NaN, so a
    gap in the structure never silently reads as an exposed residue.
    """
    ca = np.asarray(ca, dtype=np.float64)
    L = ca.shape[0]
    ok = np.isfinite(ca).all(1)
    d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    idx = np.arange(L)
    near = np.abs(idx[:, None] - idx[None, :]) <= seq_skip
    hit = (d <= cutoff) & ~near & ok[None, :]
    out = hit.sum(1).astype(np.float64)
    out[~ok] = np.nan
    return out


def burial_score(ca, **kw):
    """Coordination rescaled to [0, 1] within this protein.

    Rescaling is per protein on purpose: the comparison that matters is which
    positions of THIS reference are buried relative to each other, and raw
    counts shift with chain length and domain compactness.
    """
    c = coordination(ca, **kw)
    ok = np.isfinite(c)
    if ok.sum() < 2:
        return np.full_like(c, np.nan)
    lo, hi = np.nanmin(c), np.nanmax(c)
    if hi - lo < 1e-9:
        return np.where(ok, 0.5, np.nan)
    return (c - lo) / (hi - lo)


def is_buried(burial, quantile=0.75):
    """Top-quartile burial, as a boolean. Used only for display and summaries;
    the window rankings use the continuous score."""
    b = np.asarray(burial, dtype=np.float64)
    ok = np.isfinite(b)
    if ok.sum() == 0:
        return np.zeros(b.shape, dtype=bool)
    thr = np.nanquantile(b, quantile)
    return ok & (b >= thr)


def relative_accessibility(ca):
    """Placeholder for a real SASA calculation. Returns None by design.

    Kept as a named hook so that code which wants real accessibility fails
    loudly instead of silently accepting the coordination proxy in its place.
    """
    return None
