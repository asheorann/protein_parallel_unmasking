"""Measure dependency by probing: reveal one position, see what moves.

    D[i, j] = TV( p(x_j | context),  p(x_j | context, x_i := a) )

the total-variation shift at j caused by temporarily writing the most likely
residue at i. This is the sensitivity the parallel sampler actually pays for
when it commits i and j in the same step, measured on the model rather than
proxied by geometry or by attention.

SCOPE, as agreed with Pranam: a small number of probes, one candidate residue
per probe, TV rather than mutual information, and no separately trained
estimator. It is an approximation and the limits are named in the paper:
only probed rows of D are known, one residue value per probe, and the
estimate is refreshed on a schedule rather than every step.

WHAT MUST NOT HAPPEN. A probe is temporary. The probe residue must never
become the committed residue, or the sampler quietly turns into greedy argmax
decoding, which in the previous project produced a 131-of-200 polyleucine
sequence that scored 26 pLDDT better than honest sampling. Every probe starts
from the same unmodified state and the state is discarded afterwards.

Probes are batched: n probes are n sequence-level forward evaluations but one
model call, and budget.py records both.
"""
import numpy as np
import torch

from protein_conditioning.sampling.compute_budget import now
from protein_conditioning.sampling.dependency_cache import (  # noqa: F401
    Cache, RefreshSchedule)

MASK_FAM = None     # set per model: model.n_fam is the family-masked symbol


def _aa_probs(logits):
    """(..., 20) logits -> probabilities, in float64 to match the sampler."""
    return torch.softmax(logits.double(), dim=-1)


@torch.no_grad()
def probe_dependency(model, ids, fam, candidates, avail, budget=None,
                     bind=True, base_logits=None, hide_family=False,
                     fam_given=None):
    """Dependency rows for each candidate. Returns (dep, known, extras).

    ids    (1, L) long   current identities, ID_MASK where unwritten
    fam    (1, L) long   current family channel, model.n_fam where unknown
    candidates (m,)      positions to probe, chosen by the caller
    avail  (L,) bool     still-masked positions, the columns worth measuring
    hide_family          Rev 10 ablation: score dependency with the externally
                         supplied labels hidden, so the question becomes
                         whether the constraint helps ESTIMATION as opposed to
                         generation. Labels implied by residues already
                         written are kept, because those are not external.
                         Note this hides the labels from the TRUNK, which is
                         strictly more than turning binding off.
    fam_given (L,) bool  which family labels came from the caller; required
                         when hide_family is set.

    Only rows for probed positions are filled, and `known` says so. Nothing
    else may be assumed to be zero: two positions that were never probed may
    be strongly coupled and the selector has to treat them as unmeasured.
    """
    dev = ids.device
    L = ids.shape[1]
    K = model.n_fam
    dep = np.zeros((L, L), dtype=np.float64)
    known = np.zeros((L, L), dtype=bool)
    t0 = now()

    # THE BASELINE PASS IS NOT FREE AND IS USUALLY NOT NEEDED. The sampler
    # has already run the denoiser on exactly this state to get its
    # confidences, so that result is passed in and reused both for the
    # baseline distribution and for choosing each probe's residue. Running
    # the model again on identical inputs cost two extra sequence-level
    # evaluations per refresh and inflated every reported budget.
    #
    # The one real exception is the family-hidden ablation: hiding the labels
    # changes the denoiser's input, so its baseline genuinely differs and has
    # to be computed. Even there it is computed ONCE and used for both jobs.
    scoring_fam = fam
    if hide_family:
        if fam_given is None:
            raise ValueError("hide_family needs fam_given")
        g = torch.as_tensor(fam_given, device=dev, dtype=torch.bool)[None]
        written = ids < 20
        scoring_fam = torch.where(g & ~written,
                                  torch.full_like(fam, K), fam)

    extra_baseline = 0
    if hide_family or base_logits is None:
        base_lg, _ = model(ids, scoring_fam, bind=bind)
        extra_baseline = 1
        if budget is not None:
            budget.probe(1, calls=1)
    else:
        base_lg = base_logits
    base_probs = _aa_probs(base_lg[0])

    cand = [int(c) for c in np.asarray(candidates).ravel()]
    if not cand:
        return dep, known, dict(n_probes=0, extra_baseline=extra_baseline,
                                seconds=0.0)

    # one batched call for all probes; each row is the same state with one
    # extra residue written, and every row starts from the ORIGINAL state
    B = len(cand)
    ids_p = ids.repeat(B, 1).clone()
    fam_p = scoring_fam.repeat(B, 1).clone()
    probe_tok = []
    for r, i in enumerate(cand):
        tok = int(base_lg[0, i].argmax().item())     # respects binding already
        ids_p[r, i] = tok
        if K and fam_p[r, i].item() == K:
            fam_p[r, i] = model.fam_lut[tok]        # keep the state reachable
        probe_tok.append(tok)
    lg_p, _ = model(ids_p, fam_p, bind=bind)
    if budget is not None:
        budget.probe(B, calls=1, seconds=now() - t0)

    cols = np.flatnonzero(np.asarray(avail))
    for r, i in enumerate(cand):
        p_new = _aa_probs(lg_p[r])
        tv = 0.5 * (p_new - base_probs).abs().sum(-1)
        tv = tv.detach().cpu().numpy()
        for j in cols:
            if int(j) == i:
                continue
            dep[i, int(j)] = float(tv[int(j)])
            known[i, int(j)] = True
    return dep, known, dict(n_probes=B, probe_tokens=probe_tok,
                            extra_baseline=extra_baseline,
                            seconds=round(now() - t0, 3))
