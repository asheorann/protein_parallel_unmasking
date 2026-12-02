"""Every experimental condition, in one place. This file is the source of truth.

A condition is a mask plus a sampler. Nothing else varies: the checkpoint,
length, temperature, step count, binding and the five generation seeds are
fixed for all of them and live in DEFAULTS below.

    condition_id = <experiment>_<mask_id>_<sampler>

    experiment1_fraction25_random_block1_family_confidence
    experiment3_fraction25_random_block1_family_attention_dapd

Written as Python rather than YAML on purpose: the grid is partly computed
(block plans, pilot cells), there is no new dependency, and `python -m
protein_conditioning.experiment_plan` prints the whole plan with its generation cost so the run can
be checked before a GPU is booked. It writes results/manifest.json, which is
the machine-readable artifact the drivers and the analysis both read.

STAGES. Every condition passes through: gen (GPU) -> fold (GPU) -> reference_tm (CPU
or GPU) -> seq (CPU). A condition is finished when its file exists at that
stage, and drivers skip finished work, so nothing is ever recomputed or
overwritten by accident.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from protein_conditioning import paths

DEFAULTS = dict(
    checkpoint="ckpt/clustered_cath/dms6.pt",   # homology-purged CATH arm
    control_checkpoint="ckpt/clustered_cath/rand6.pt",  # bit-matched random
    length=200,              # TARGET length, not a guarantee: see tolerance
    length_tolerance=40,     # a domain within +-40 of the target is kept
                             # COMPLETE rather than cut to a round 200, so
                             # reference lengths vary and every per-reference
                             # budget is derived from that reference's own L
    steps=100,
    temperature=1.0,
    bind=True,
    rank="gumbel",          # never "clean": it collapses to a homopolymer
    seeds=(0, 1, 2, 3, 4),
    sampler_invariant=True,  # family written from each committed residue
)

# --- samplers -------------------------------------------------------------
# cost is extra forward passes per 100 generation steps, measured not assumed;
# these are the budgeted estimates that experiments/*.py must confirm.
SAMPLERS = {
    "confidence":     dict(kind="confidence", extra_nfe=0,
                     note="MaskGIT/DPLM rule. The baseline everything is "
                          "compared against."),
    "random":   dict(kind="random", extra_nfe=0,
                     note="positive control: the protocol must be able to "
                          "see this arm lose."),
    "margin":   dict(kind="margin", extra_nfe=0,
                     note="top1-top2 gap. arXiv 2611.33823 proves a large "
                          "margin relative to sensitivity already implies "
                          "dependency-readiness, so this is the baseline "
                          "their theory says is sufficient."),
    "probe5":     dict(kind="probe", probes=5, refresh="fixed10", extra_nfe=50),
    "probe10":    dict(kind="probe", probes=10, refresh="fixed10", extra_nfe=100),
    "probe5_phased":    dict(kind="probe", probes=5, refresh="phased", extra_nfe=95),
    "probe10_phased":   dict(kind="probe", probes=10, refresh="phased", extra_nfe=190),
    "probe10_family_hidden": dict(kind="probe", probes=10, refresh="fixed10", extra_nfe=110,
                     hide_family_in_scoring=True,
                     note="Rev 10 ablation: family labels hidden during "
                          "dependency scoring, restored and bound during "
                          "generation. Hiding the labels is not the same as "
                          "turning binding off, because the family "
                          "embeddings stay visible to the trunk."),
    "attention_dapd":     dict(kind="attention", extra_nfe=0,
                     note="DAPD (arXiv 2603.12996, ICML 2026): attention as "
                          "the dependency graph. Free in forward passes, not "
                          "free in time or memory, so both are measured."),
    "entropy_bounded":       dict(kind="entropy_group", extra_nfe=0, tolerance=1.0,
                     note="entropy-bounded group sizing (EB-Sampler, NeurIPS "
                          "2025). Used to test whether conditioning buys "
                          "SPEED: binding caps residual entropy at "
                          "log2|family|, which should permit larger parallel "
                          "groups at the same error tolerance."),
}

# matched-compute confidence baselines: spend the probe budget on more steps
MATCHED_COMPUTE = {"confidence_steps150": 150, "confidence_steps200": 200}

# Section 4.6: what would make the dependency mechanism worth carrying into
# the expensive panel. Written down BEFORE the pilot runs, because a threshold
# chosen after seeing the numbers is not a threshold.
#
# A configuration must clear all four. Failing any of them is a reportable
# result, not a reason to retune: the previous project's clearest finding came
# from a rule that looked fixed and had merely been switched off.
PILOT_ACCEPTANCE = {
    # thresholds the pilot FREEZES, stored in frozen_sampler.json so the
    # final run cannot quietly use a different operating point. The attention
    # arm gets its own: rescaled attention and total variation share a range,
    # not a scale, so one number does not mean the same thing in both.
    "default_tau_probe": 0.30,
    "default_tau_attention": 0.30,
    "firing_fraction_min": 0.20,
    "note_firing": "dependency must change the committed group on at least "
                   "20 % of eligible steps. Below that the arm is the "
                   "confidence arm with extra compute.",
    "factorization_improvement_min": 0.05,
    "note_factorization": "mean factorization error must fall at least 0.05 "
                          "below the confidence arm on the same references. "
                          "This is the mechanism working, measured directly.",
    "decision_coverage_min": 0.50,
    "note_coverage": "dependency must inform at least half of the reveal "
                     "decisions rather than the sampler falling back to "
                     "confidence. This is DECISION coverage, not global pair "
                     "coverage: ten probes on 200 masked positions can only "
                     "ever measure about 5 % of all pairs, so a global "
                     "threshold would reject a sampler that had everything "
                     "it needed for the choice in front of it.",
    "committed_prob_cost_max": 0.05,
    "note_confidence": "the model's own probability for the residues "
                       "actually written must not fall more than 0.05 below "
                       "the confidence arm. Measured on CLEAN probabilities: "
                       "the Gumbel-perturbed ranking score is not a "
                       "probability and must not be used here. Section 7.11: "
                       "do not buy a dependency diagnostic with worse "
                       "residues.",
}


# Section 10.3: the confirmatory comparisons, named before generation so a
# favourable cell cannot be promoted to a headline after the fact. Everything
# not listed here is secondary or exploratory and is reported as such.
def primary_comparisons():
    """The confirmatory comparisons, named before generation.

    Built as a function rather than a constant because three of them name the
    probe arm, and which arm that is comes from the pilot. Hardcoding
    `probe10` meant that if the pilot chose five probes with phased refresh,
    the experiments would run correctly and every downstream comparison would
    look for a condition that does not exist.
    """
    arms, ablation, _ = _dependency_arms()
    primary = arms[0]
    # The rejected pilot supplies fallback probe5/probe10 arms; match the
    # ablation to the actual parent configuration, not the first arm.
    ablation_parent = ablation.removesuffix("_family_hidden")
    e1 = "experiment1_fraction25_random_block1_family_confidence"
    e3 = "experiment3_fraction25_random_block1_family_"
    return [
        dict(name="block arrangement",
             a="experiment2_fraction25_random_block10_family_confidence",
             b=e1, endpoint="primary_rmsd",
             note="concentrated against distributed, on the shared block-10 "
                  "windows frozen in preparation"),
        dict(name="position selection (Pranam, required)",
             a="experiment2_fraction25_buried_block1_family_confidence",
             b=e1, endpoint="reference_tm",
             note="buried-core against random individual positions"),
        dict(name="family against exact residues (Pranam, required)",
             a=e1,
             b="experiment2_fraction25_random_block1_exact_confidence",
             endpoint="identity_free",
             note="how much sequence freedom the coarser constraint retains "
                  "at identical positions. NOT information-matched: exact "
                  "residues carry about 1.7x the bits"),
        dict(name="probe dependency against confidence",
             a=e3 + primary, b=e1, endpoint="plddt",
             note="section 10.3 prioritises pLDDT here, Ref-TM complementary"),
        dict(name="probe dependency against DAPD attention",
             a=e3 + primary, b=e3 + "attention_dapd", endpoint="plddt",
             note="the two dependency SIGNALS, same candidate pool and "
                  "selector, each with its own threshold"),
        dict(name="family-aware against family-hidden scoring",
             a=e3 + ablation_parent, b=e3 + ablation, endpoint="plddt",
             note="does the constraint help dependency ESTIMATION"),
        dict(name="mechanism diagnostic (primary)",
             a=e3 + primary, b=e1, endpoint="mean_factorization_error",
             note="the independent post-hoc diagnostic, lower is better"),
    ]


# Scope, so the plan can be cut without guessing what is safe to drop.
#
#   required   Pranam asked for it by name in the email of 2026-11-27. If
#              only these run, the project still delivers what he agreed to.
#   design     in the team's own experimental design document, agreed before
#              implementation. Strengthens the paper; not promised to him.
#   extension  added during implementation and NOT in either. Each has a
#              reason, each is defensible, and each is the first thing to cut
#              if compute or time runs short.
SCOPES = ("required", "design", "extension")


def _c(exp, mask, sampler, scope="design", **kw):
    d = dict(experiment=exp, mask_id=mask, sampler=sampler, scope=scope,
             condition_id="%s_%s_%s" % (exp, mask, sampler))
    d.update(kw)
    return d


def frozen_sampler():
    """What the pilot chose, or None if the pilot has not been analysed yet.

    Written by analysis/pilot_dependency.py after it applies
    PILOT_ACCEPTANCE. The final experiment is generated FROM this, so if the
    pilot selects five probes with phased refresh, that is what experiment 3
    runs. Hardcoding probe5 and probe10 here meant the pilot could choose a
    configuration the final panel then ignored.

    The ablation INHERITS the primary's probe count and refresh schedule, so
    the only thing that differs between them is the family information. An
    ablation that also changed the probe budget would be measuring two things
    at once and would answer neither.
    """
    if not os.path.exists(paths.FROZEN_SAMPLER):
        return None
    return json.load(open(paths.FROZEN_SAMPLER))


def _dependency_arms():
    """The probe arms experiment 3 runs, from the pilot when it exists."""
    frozen = frozen_sampler()
    if frozen is None:
        # before the pilot: a placeholder so the plan can be inspected, and
        # a warning so nobody mistakes it for the final configuration
        return ["probe5", "probe10"], "probe10_family_hidden", False
    primary = frozen["primary_sampler"]["name"]
    ablation = primary + "_family_hidden"
    if ablation not in SAMPLERS:
        base = dict(SAMPLERS[primary])
        # the ablation costs one extra baseline evaluation PER REFRESH, and
        # the phased schedule refreshes 19 times, not 10. A hardcoded 10
        # understated the phased ablation's budget by nine evaluations.
        refreshes = 19 if base.get("refresh") == "phased" else 10
        base.update(hide_family_in_scoring=True,
                    extra_nfe=base.get("extra_nfe", 0) + refreshes,
                    note="family-hidden ablation, inheriting the primary "
                         "arm's probe count and refresh schedule so only the "
                         "family information differs")
        SAMPLERS[ablation] = base
    arms = [primary]
    alt = frozen.get("alternative_sampler", {}).get("name")
    if alt and alt != primary:
        arms.append(alt)
    return arms, ablation, True


def conditions():
    """The full plan, in run order."""
    out = []

    # --- Experiment 1: how much conditioning. The GATE for 2 and 3.
    for f in (0, 10, 25, 50, 100):
        out.append(_c("experiment1", "fraction%d_random_block1_family" % f,
                      "confidence", scope="required",
                      role="primary" if f in (25, 100) else "sweep",
                      note="conditioning fraction sweep; nested masks"))

    # --- Experiment 2: arrangement of the same 50 labels
    for size in (1, 5, 10, 25):
        for strategy in ("random", "homogeneous", "buried"):
            if strategy == "homogeneous" and size == 1:
                continue
            mask = "fraction25_%s_block%d_family" % (strategy, size)
            if mask == "fraction25_random_block1_family":
                continue            # identical to the experiment1 cell; reused
            role = ("primary" if (strategy == "random" and size == 10)
                    else "secondary" if strategy in ("random", "buried")
                    else "exploratory")
            # Pranam asked for random against buried-core POSITIONS. The
            # block sizes are the team's own extension of that question.
            scope = ("required" if (strategy == "buried" and size == 1)
                     else "design")
            out.append(_c("experiment2", mask, "confidence", scope=scope,
                          role=role))
    # exact-residue controls at identical positions
    for mask in ("fraction25_random_block1_exact",
                 "fraction25_buried_block1_exact"):
        out.append(_c("experiment2", mask, "confidence", scope="required",
                      role="control",
                      note="exact residues at the SAME positions as the "
                           "matching family arm. NOT bit-matched: exact "
                           "residues carry about 1.7x the information at "
                           "these positions, which must be stated."))

    # --- Experiment 3: dependency-aware decoding, on one shared mask
    arms, ablation, from_pilot = _dependency_arms()
    for sampler in ["random", "margin", "attention_dapd"] + arms + [ablation]:
        # random, the probe arms and the ablation are Pranam's. DAPD is the
        # design document's. margin came from a paper published four days
        # before this plan was written and is the cheapest arm here.
        scope = ("required" if sampler in ["random", ablation] + arms
                 else "extension" if sampler == "margin" else "design")
        out.append(_c("experiment3", "fraction25_random_block1_family",
                      sampler, scope=scope,
                      role=("primary" if sampler in
                            ("attention_dapd", arms[0]) else "arm"),
                      from_pilot=from_pilot))
    for tag, steps in MATCHED_COMPUTE.items():
        out.append(_c("experiment3", "fraction25_random_block1_family",
                      "confidence", scope="design", steps=steps,
                      condition_id="experiment3_fraction25_random_"
                                   "block1_family_%s" % tag,
                      role="matched_compute",
                      note="same wall-clock budget spent on more generation "
                           "steps instead of on dependency estimation"))
    # one high-conditioning cell so the structural endpoints have room to move
    for sampler in ("confidence", arms[0]):
        out.append(_c("experiment3_high",
                      "fraction100_random_block1_family", sampler,
                      scope="extension", role="dynamic_range",
                      note="25 % conditioning sits at the unconditional "
                           "background, where no structural endpoint can "
                           "separate samplers. This cell is where Ref-TM can "
                           "actually move."))

    # --- Experiment 4: does conditioning buy speed
    for f in (0, 10, 25, 50, 100):
        out.append(_c("experiment4", "fraction%d_random_block1_family" % f,
                      "entropy_bounded", scope="extension", role="primary",
                      note="entropy-bounded grouping at fixed tolerance; the "
                           "endpoint is forward passes to completion, not "
                           "quality alone"))
    return out


def pilot_conditions():
    """The dependency pilot: SEPARATE proteins, mechanism endpoints, no folding.

    Runs on `pilot_references.json`, which preparation chose disjoint from the
    final panel. Tuning the probe count, refresh schedule and threshold on the
    same ten proteins the paper reports would be tuning on the test set.

    `confidence` is in here deliberately. Every acceptance criterion is stated
    relative to it (firing against its selection, factorization error against
    its error, confidence cost against its confidence), so without it in the
    pilot there is nothing to accept or reject against.
    """
    return [_c("pilot", "fraction25_random_block1_family", sampler,
               scope="design", role="pilot")
            for sampler in ("confidence", "probe5", "probe10",
                            "probe5_phased", "probe10_phased",
                            "attention_dapd", "margin")]


def _reference_count(path, default):
    """How many references a panel actually has, read from its file."""
    try:
        return len(json.load(open(path))["references"])
    except Exception:                                   # noqa: BLE001
        return default


def summary(conds, n_ref=None):
    # the pilot panel is three proteins, not ten, so a hardcoded ten
    # overstated its cost by more than a factor of three
    if n_ref is None:
        n_ref = _reference_count(paths.REFERENCES, 10)
    n_seed = len(DEFAULTS["seeds"])
    per = n_ref * n_seed
    by = {}
    for c in conds:
        by.setdefault(c["experiment"], []).append(c)
    lines = ["%-18s %6s %10s  %s" % ("experiment", "cells",
                                     "sequences", "role mix")]
    tot = 0
    for e in sorted(by):
        roles = {}
        for c in by[e]:
            roles[c.get("role", "-")] = roles.get(c.get("role", "-"), 0) + 1
        n = len(by[e]) * per
        tot += n
        lines.append("%-18s %6d %10d  %s"
                     % (e, len(by[e]), n,
                        ", ".join("%s=%d" % kv for kv in sorted(roles.items()))))
    lines.append("%-18s %6d %10d" % ("TOTAL", len(conds), tot))
    return "\n".join(lines), tot


def main():
    conds = conditions()
    pilot = pilot_conditions()
    paths.ensure_dirs()
    man = dict(defaults={k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in DEFAULTS.items()},
               samplers=SAMPLERS, matched_compute=MATCHED_COMPUTE,
               pilot_acceptance=PILOT_ACCEPTANCE,
               primary_comparisons=primary_comparisons(),
               conditions=conds, pilot=pilot)
    json.dump(man, open(paths.MANIFEST, "w"), indent=1)

    s, tot = summary(conds)
    print(s)

    per = _reference_count(paths.REFERENCES, 10) * len(DEFAULTS["seeds"])
    print("\nby scope, so the plan can be cut deliberately:")
    print("%-11s %6s %10s  %s" % ("scope", "cells", "sequences", "what it is"))
    what = {"required": "Pranam asked for it by name",
            "design": "in the team's design document",
            "extension": "added during implementation; cut these first"}
    for sc in SCOPES:
        cells = [c for c in conds if c.get("scope") == sc]
        print("%-11s %6d %10d  %s" % (sc, len(cells), len(cells) * per,
                                      what[sc]))
    req = [c for c in conds if c.get("scope") == "required"]
    print("\nrunning only the required set is %d sequences against %d for "
          "everything, and still delivers what was agreed."
          % (len(req) * per, tot))
    if frozen_sampler() is None:
        print("\nNOTE: the pilot has not been analysed, so experiment3 is "
              "shown with PLACEHOLDER probe arms. Run the pilot, then "
              "`python -m protein_conditioning.analysis.pilot_dependency` to "
              "freeze a configuration, then regenerate this manifest. Do not "
              "launch experiment3 from this version of the plan.")
    else:
        f = frozen_sampler()
        print("\nexperiment3 arms come from the pilot: primary %s, "
              "ablation inherits its probe count and schedule."
              % f["primary_sampler"]["name"])
    n_pilot = _reference_count(paths.PILOT_REFERENCES, 3)
    ps, ptot = summary(pilot, n_ref=n_pilot)
    print("\npilot (%d separate references, mechanism endpoints only, no "
          "structures folded):" % n_pilot)
    print(ps)
    print("\nwrote %s" % paths.MANIFEST)
    ids = [c["condition_id"] for c in conds + pilot]
    assert len(ids) == len(set(ids)), "duplicate condition ids"
    print("%d unique condition ids, %d sequences before the pilot"
          % (len(ids), tot))


if __name__ == "__main__":
    main()
