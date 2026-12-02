"""DAPD-style dependency from the denoiser's own self-attention.

DAPD (arXiv 2603.12996, ICML 2026) builds a dependency graph over masked
positions from symmetrised self-attention in the later layers, then commits an
independent set. It is training-free and spends no extra forward passes, which
makes it the baseline our probe-based estimate has to beat: probes cost real
compute and attention does not.

Two cautions this module exists to respect.

Free in forward passes is not free. Asking PyTorch for attention weights
disables the fused attention kernel and materialises an L-by-L matrix per head
per layer, so it costs time and memory. Both are measured and reported rather
than assumed to be zero.

The proxy may not transfer. The layer choice and the symmetrisation were tuned
on text diffusion models, and arXiv 2611.33823 reports that where an
attention-based decoder beats confidence its order collapses to left-to-right,
so the gains may not come from dependency at all. Which layers to read is a
parameter here, and the honest comparison is attention-derived dependency
against probe-measured dependency on the same candidate pool, which is what
Experiment 3 runs.
"""
import numpy as np
import torch

from protein_conditioning.sampling.compute_budget import now

LAST_FRACTION = 0.30     # DAPD reads roughly the last 30 % of layers


def default_attention_layers(n_layers, fraction=LAST_FRACTION):
    k = max(1, int(round(n_layers * fraction)))
    return tuple(range(n_layers - k, n_layers))


def dependency_from_attention(attns, avail, symmetrise="max"):
    """(dep, known, extras) from attention ALREADY RETURNED by a forward pass.

    This is the function the sampler uses. It spends no model evaluation,
    which is the whole point of the attention baseline: DAPD is training-free
    AND evaluation-free, so charging it an extra pass would make our method
    look cheaper than it is by weakening the thing it is compared against.

    Attention is averaged over heads by the attention module, then over the
    selected layers here, then symmetrised. Values are rescaled to [0, 1]
    over the available-by-available submatrix so the threshold in the selector
    means the same thing as it does for probe-measured TV, which also lives in
    [0, 1]. Without that rescaling a tau tuned on one signal is meaningless on
    the other.

    `known` is True for every available pair, because attention gives the
    whole matrix in one pass. That is the real asymmetry against probing: no
    unmeasured pairs, no fallback, and nothing to go stale, since the sampler
    rebuilds this at every step from the attention of that step.

    One caution for whoever tunes this. Rescaling to [0, 1] puts the numbers
    in the same RANGE as total-variation distances; it does not put them on
    the same SCALE. A threshold of 0.3 here and a threshold of 0.3 in TV
    space are different operating points, so the two arms are given separate
    thresholds and both are tuned in the pilot under one protocol.
    """
    t0 = now()
    A = torch.stack([a[0] for a in attns]).mean(0).double()   # (L, L)
    A = torch.maximum(A, A.T) if symmetrise == "max" else 0.5 * (A + A.T)
    M = A.detach().cpu().numpy()
    np.fill_diagonal(M, 0.0)

    L = M.shape[0]
    a = np.asarray(avail, dtype=bool)
    dep = np.zeros((L, L), dtype=np.float64)
    known = np.zeros((L, L), dtype=bool)
    if a.sum() >= 2:
        sub = M[np.ix_(a, a)]
        lo, hi = float(sub.min()), float(sub.max())
        scaled = (sub - lo) / (hi - lo) if hi - lo > 1e-12 else sub * 0.0
        dep[np.ix_(a, a)] = scaled
        known[np.ix_(a, a)] = True
        np.fill_diagonal(known, False)
    return dep, known, dict(seconds=round(now() - t0, 3),
                            raw_min=float(M.min()), raw_max=float(M.max()),
                            rescaled=True)


@torch.no_grad()
def attention_dependency(model, ids, fam, avail, layers=None, bind=True,
                         budget=None, symmetrise="max"):
    """Standalone version: runs the model itself. For diagnostics only.

    The sampler does NOT use this, because it would spend an evaluation the
    published method does not spend. It exists for the section 8.10 analysis
    that compares the attention signal against probe-measured dependency on
    shared generation states, where a separate call is unavoidable.
    """
    if layers is None:
        layers = default_attention_layers(len(model.blocks))
    t0 = now()
    _, _, attns = model(ids, fam, bind=bind, attn_layers=layers)
    if budget is not None:
        budget.probe(1, calls=1, seconds=now() - t0, attention=True)
    dep, known, ex = dependency_from_attention(attns, avail, symmetrise)
    ex["layers"] = list(layers)
    return dep, known, ex
