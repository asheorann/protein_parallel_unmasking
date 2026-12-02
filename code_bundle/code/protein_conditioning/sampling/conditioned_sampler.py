"""The one conditioned sampler. Every arm in every experiment goes through it.

One loop, one place where a residue gets committed, and the selection rule is
an argument. That is deliberate: arms that differ only in their selector must
not differ anywhere else, and the previous project's cleanest result came from
a control ladder where exactly that was true.

WHAT IT PRESERVES FROM THE PROVEN SAMPLER, and must keep preserving:

  The nested-mask invariant. Training builds three states per position: both
  masked, family revealed, both revealed. "Identity revealed, family unknown"
  is never constructed, so when the sampler commits a residue at a position
  the caller said nothing about, it writes that residue's family into the
  family channel. Skipping this puts most of the chain in a state the model
  never saw. It was measured in the previous project and was worth at most
  0.003 Ref-TM, so it is not the reason a partial-conditioning curve is flat,
  but it costs nothing and keeps the state legal.

  Gumbel-perturbed commit ranking. Ranking by clean probability and committing
  irrevocably collapses onto the single most predictable residue: measured, it
  produced 131 of 200 identical positions and looked 26 pLDDT better. The
  ranking comes from sample_ref._cat64 rather than being reimplemented here,
  so the two cannot drift.

  Absorbing decoding. A committed position is never reconsidered, which is
  what makes writing its family safe: it can no longer restrict a future
  choice at that position.

Diagnostics are first class. Every step records what the rule did, not only
what it produced, because a rule that never changes the committed set cannot
be the cause of any difference downstream.
"""
import numpy as np
import torch

from protein_conditioning.model import ID_MASK, N_AA
from protein_conditioning.alphabet import AA20
from protein_conditioning.samplers_reference import _cat64, _sched
from protein_conditioning.sampling import position_selectors
from protein_conditioning.sampling.dependency_attention import (
    default_attention_layers, dependency_from_attention)
from protein_conditioning.sampling.compute_budget import Budget, now
from protein_conditioning.sampling.dependency_cache import Cache, RefreshSchedule
from protein_conditioning.sampling.dependency_probes import probe_dependency

RULES = ("confidence", "random", "margin", "low_dep", "attention",
         "entropy_group")


def _clean_probs(logits):
    """Unperturbed probabilities. The Gumbel noise is for RANKING only."""
    return torch.softmax(logits.double(), dim=-1)


def _clean_stats(logits):
    """Clean (unperturbed) probabilities, and the diagnostics read off them.

    Ranking uses the Gumbel-perturbed score, but margin and entropy are
    properties of the model's actual belief and must come from the clean
    distribution, or the margin-versus-sensitivity test is measuring noise.
    """
    p = torch.softmax(logits.double(), dim=-1)
    top2 = p.topk(2, dim=-1).values
    margin = (top2[:, 0] - top2[:, 1]).cpu().numpy()
    ent = -(p.clamp_min(1e-12).log2() * p).sum(-1).cpu().numpy()
    return margin, ent


@torch.no_grad()
def sample_conditioned(model, fam_pattern, fam_given, rule="confidence",
                       steps=100, temperature=1.0, bind=True, seed=0,
                       device="cuda", rank="gumbel",
                       aa_pattern=None, exact_given=None,
                       probes=0, refresh="fixed10", tau=0.3, weight=None,
                       confidence_floor=None,
                       hide_family=False, tolerance=4.0, attn_layers=None,
                       tau_attention=None,
                       keep_invariant=True, max_steps=None, log_every=1,
                       dependency_control="true", trace=None):
    """Generate one sequence under a partial family (or exact) constraint.

    fam_pattern  (L,) int   reference family label at every position
    fam_given    (L,) bool  where the family label is supplied to the model
    aa_pattern   (L,) int   reference residues, for the exact-residue control
    exact_given  (L,) bool  where exact residues are pinned from the start

    rule: see RULES. "entropy_group" ignores the fixed commit schedule and
    chooses its own group size from the entropy budget, so its endpoint is
    forward passes to completion rather than quality at a fixed budget.

    Returns dict(sequence, log, budget, summary).
    """
    if rule not in RULES:
        raise KeyError("unknown rule %r; have %s" % (rule, RULES))
    if dependency_control not in ("true", "coverage", "shuffled"):
        raise ValueError("invalid dependency_control")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    bud = Budget().start()
    if getattr(model, "esm_dim", None):
        model.esm.reset_stats()     # so frozen cost is attributed per cell

    fam_pattern = np.asarray(fam_pattern, dtype=np.int64)
    fam_given = np.asarray(fam_given, dtype=bool)
    L = fam_pattern.shape[0]
    K = model.n_fam

    fam = torch.full((1, L), K, dtype=torch.long, device=device)
    fam[0, torch.as_tensor(fam_given, device=device)] = torch.as_tensor(
        fam_pattern[fam_given], dtype=torch.long, device=device)
    ids = torch.full((1, L), ID_MASK, dtype=torch.long, device=device)

    pinned = np.zeros(L, dtype=bool)
    if exact_given is not None:
        if aa_pattern is None:
            raise ValueError("exact_given needs aa_pattern")
        pinned = np.asarray(exact_given, dtype=bool)
        aa_pattern = np.asarray(aa_pattern, dtype=np.int64)
        ids[0, torch.as_tensor(pinned, device=device)] = torch.as_tensor(
            aa_pattern[pinned], dtype=torch.long, device=device)
        # a written residue implies its family: keep the state legal
        fam[0, torch.as_tensor(pinned, device=device)] = model.fam_lut[
            torch.as_tensor(aa_pattern[pinned], dtype=torch.long,
                            device=device)]

    n_free = int((~pinned).sum())
    plan = _sched(n_free, steps)
    cache = Cache(L)
    sched = RefreshSchedule(refresh, steps)
    log, step = [], 0
    cap = max_steps if max_steps is not None else max(steps * 4, 400)

    # DAPD reads its graph off attention the forward pass already produced,
    # so the attention arm asks for attention on the SAME call it uses to
    # generate. Doing it in a second call would charge the baseline an extra
    # evaluation per refresh that the published method never spends, and
    # would hand it stale attention from a cache besides.
    want_attention = (rule == "attention")
    layers = attn_layers
    if want_attention and layers is None:
        layers = default_attention_layers(len(model.blocks))

    while bool((ids[0] == ID_MASK).any()) and step < cap:
        if want_attention:
            t_attn = now()
            id_logits, _, attns = model(ids, fam, bind=bind,
                                        attn_layers=layers)
            bud.gen(1, calls=1)
            bud.note_attention(now() - t_attn)
        else:
            id_logits, _ = model(ids, fam, bind=bind)
            bud.gen(1, calls=1)
        tok, conf_g = _cat64(id_logits[0], temperature, rank)
        margin, ent = _clean_stats(id_logits[0])
        clean = _clean_probs(id_logits[0])
        conf = conf_g.cpu().numpy()
        avail = (ids[0] == ID_MASK).cpu().numpy()

        # how many to commit: fixed plan, or the entropy budget
        entropy_sel = None
        if rule == "entropy_group":
            # walk candidates in confidence order and admit while the summed
            # entropy stays under tolerance, EB-Sampler's rule. The positions
            # returned here are the ones committed below: budgeting one set
            # and committing another would mean the entropy constraint held
            # on nothing that was written.
            k, entropy_sel = position_selectors.entropy_group(
                ent, avail, tolerance, order_by=conf)
        else:
            k = plan[step] if step < len(plan) else int(avail.sum())
            k = int(min(max(k, 1), int(avail.sum())))

        conf_sel = position_selectors.confidence_topk(conf, avail, k)       # the comparison arm
        info = {}

        if rule == "entropy_group":
            sel = entropy_sel
            info["group_entropy"] = float(ent[sel].sum()) if sel.size else 0.0
            info["entropy_tolerance"] = float(tolerance)
            # the constraint must hold on what was actually committed
            info["within_budget"] = bool(
                sel.size <= 1 or info["group_entropy"] <= tolerance + 1e-9)
        elif rule == "confidence":
            sel = conf_sel
        elif rule == "random":
            sel = position_selectors.random_pick(avail, k, rng)
        elif rule == "margin":
            sel = position_selectors.margin_topk(margin, avail, k)
        elif want_attention:
            # fresh every step, zero extra evaluations
            dep, known, ex = dependency_from_attention(attns, avail,
                                                       symmetrise="max")
            cache.put(dep, known, probed=np.flatnonzero(avail))
            info["refreshed"] = True
            info["refresh_extras"] = ex
            # attention scores rescaled to [0, 1] are NOT total-variation
            # distances, so a threshold tuned on one signal is meaningless on
            # the other. The attention arm gets its own threshold, tuned in
            # the pilot under the same protocol.
            sel, dsel = position_selectors.greedy_low_dependency(
                conf, cache.dep, cache.known, avail, k,
                tau=(tau_attention if tau_attention is not None else tau),
                weight=weight)
            info.update(dsel)
            info["cache_coverage"] = cache.coverage(avail)
            info["candidate_coverage"] = cache.candidate_coverage(conf_sel)
            info["cache_age"] = 0
            info["margin_vs_sensitivity"] = \
                position_selectors.margin_vs_sensitivity(
                    margin, cache.dep, cache.known, avail)
        else:
            if sched.due(step):
                if True:
                    # candidate pool larger than the commit group, so the
                    # selector has alternatives to prefer between
                    pool = position_selectors.confidence_topk(
                        conf, avail, max(probes, k + probes))[:probes]
                    dep, known, ex = probe_dependency(
                        model, ids, fam, pool, avail, budget=bud, bind=bind,
                        base_logits=id_logits,
                        hide_family=hide_family, fam_given=fam_given)
                    from protein_conditioning.rerun.selector_replay import control_matrix
                    if trace is not None:
                        trace(dict(kind="refresh", step=step, dep=dep.copy(), known=known.copy(), probe_positions=pool.copy(), probe_tokens=np.asarray(ex.get("probe_tokens", []))))
                    dep = control_matrix(dep, known, dependency_control, seed + 100003 * step)
                    cache.put(dep, known, probed=pool)
                    info["refreshed"] = True
                    info["refresh_extras"] = ex
            else:
                cache.tick()
            # Section 7.11: never trade away much confidence to improve a
            # dependency score. With a floor, candidates whose confidence is
            # more than `confidence_floor` below the best available are not
            # eligible, however weakly coupled they look.
            eligible = avail.copy()
            if confidence_floor is not None and avail.any():
                best = float(np.max(conf[avail]))
                eligible &= conf >= best - confidence_floor
                if int(eligible.sum()) < k:
                    eligible = avail.copy()
            sel, dsel = position_selectors.greedy_low_dependency(
                conf, cache.dep, cache.known, eligible, k, tau=tau,
                weight=weight)
            info.update(dsel)
            info["cache_coverage"] = cache.coverage(avail)
            info["candidate_coverage"] = cache.candidate_coverage(
                position_selectors.confidence_topk(
                    conf, avail, max(probes, k + probes)))
            info["cache_age"] = cache.age
            info["probed_still_masked"] = cache.probed_still_masked(avail)
            info["margin_vs_sensitivity"] = position_selectors.margin_vs_sensitivity(
                margin, cache.dep, cache.known, avail)

        if sel.size == 0:
            sel = conf_sel
        info.update(position_selectors.firing(sel, conf_sel))

        if trace is not None:
            trace(dict(kind="step", step=step, ids=ids[0].cpu().numpy().copy(), fam=fam[0].cpu().numpy().copy(), avail=avail.copy(), conf=conf.copy(), probs=clean.cpu().numpy().copy(), proposal=tok.cpu().numpy().copy(), entropy=ent.copy(), selected=sel.copy()))
        t = torch.as_tensor(sel, dtype=torch.long, device=device)
        chosen = tok[t]
        ids[0, t] = chosen
        if keep_invariant and K:
            cur = fam[0, t]
            fam[0, t] = torch.where(cur == K, model.fam_lut[chosen], cur)
        cache.drop(sel)

        if step % log_every == 0:
            # `selected` and `tokens` are logged so the post-hoc
            # factorization-error diagnostic can REPLAY this trajectory. The
            # design requires one identical diagnostic across all methods
            # rather than each method's own cached scores, and that is only
            # possible if the committed groups are recoverable.
            # the probability the model actually assigned to what was
            # written. `mean_conf` is the Gumbel-perturbed ranking score and
            # is not a probability, so it must not be used to judge whether a
            # rule bought its dependency score with worse residues.
            committed_prob = float(clean[
                torch.as_tensor(sel, dtype=torch.long, device=device),
                chosen].mean().item()) if sel.size else None
            log.append(dict(step=step, k=int(sel.size),
                            selected=[int(i) for i in sel],
                            tokens=[int(v) for v in chosen.cpu().numpy()],
                            mean_conf=float(np.mean(conf[sel])),
                            mean_committed_prob=committed_prob,
                            mean_entropy=float(np.mean(ent[sel])),
                            mean_margin=float(np.mean(margin[sel])),
                            n_masked=int(avail.sum()), **info))
        step += 1

    bud.stop()
    arr = ids[0].cpu().numpy()
    if (arr >= N_AA).any():
        raise RuntimeError("%d positions never committed after %d steps"
                           % (int((arr >= N_AA).sum()), step))
    seq = "".join(AA20[i] for i in arr)

    fired = [r for r in log if r.get("fired")]
    summary = dict(
        steps_taken=step, rule=rule,
        firing_fraction=len(fired) / max(len(log), 1),
        mean_displacement=float(np.mean(
            [r["displacement_fraction"] for r in log])) if log else 0.0,
        fallback_total=int(sum(r.get("fallback", 0) for r in log)),
        certified_total=int(sum(r.get("certified", 0) for r in log)),
        refreshes=cache.refreshes,
        mean_cache_coverage=float(np.mean(
            [r["cache_coverage"] for r in log if "cache_coverage" in r]))
        if any("cache_coverage" in r for r in log) else None,
        mean_candidate_coverage=float(np.mean(
            [r["candidate_coverage"] for r in log
             if r.get("candidate_coverage") is not None]))
        if any(r.get("candidate_coverage") is not None for r in log) else None,
        # share of steps where dependency actually informed the choice rather
        # than the sampler falling back to confidence
        decision_coverage=float(np.mean(
            [1.0 if r.get("certified", 0) > 0 else 0.0 for r in log
             if "certified" in r])) if any("certified" in r for r in log)
        else None,
        mean_group_size=float(np.mean([r["k"] for r in log])) if log else 0.0,
        # the pilot's confidence-cost gate needs this: a rule must not buy a
        # better dependency score by committing much worse residues
        mean_selected_conf=float(np.mean(
            [r["mean_conf"] for r in log])) if log else None,
        mean_committed_prob=float(np.mean(
            [r["mean_committed_prob"] for r in log
             if r.get("mean_committed_prob") is not None]))
        if any(r.get("mean_committed_prob") is not None for r in log) else None,
    )
    bud.note_frozen(model)
    return dict(sequence=seq, log=log, budget=bud.as_dict(), summary=summary)


def family_compliance(seq, fam_pattern, fam_given, fam_lut):
    """Share of specified positions whose written residue is in the asked family.

    Hard binding should make this 1.0. It is reported anyway: if it ever drops
    below 1.0 the binding path is broken and every number in that run is void,
    so this is a tripwire rather than a metric.
    """
    lut = np.asarray(fam_lut)
    pat = np.asarray(fam_pattern)
    giv = np.asarray(fam_given, dtype=bool)
    if not giv.any():
        return None
    hit = [lut[AA20.index(c)] == pat[i]
           for i, c in enumerate(seq) if giv[i]]
    return float(np.mean(hit))


def exact_compliance(seq, aa_pattern, exact_given):
    """Share of pinned positions still holding the residue they were given.

    The sampler never revisits a committed position, so this should be 1.0 by
    construction. It is checked anyway, for the same reason family compliance
    is: if it ever drops, the pinning path is broken and every number from
    that run is void. A control with no sanity check is not a control.
    """
    aa = np.asarray(aa_pattern)
    giv = np.asarray(exact_given, dtype=bool)
    if not giv.any():
        return None
    return float(np.mean([AA20.index(seq[i]) == aa[i]
                          for i in np.flatnonzero(giv)]))
