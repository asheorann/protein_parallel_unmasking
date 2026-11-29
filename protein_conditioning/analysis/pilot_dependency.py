"""Apply the pilot acceptance criteria and freeze a configuration. CPU.

    python -m protein_conditioning.analysis.pilot_dependency

Reads the pilot's generated and factorization output, applies the four
numerical gates written down in experiment_plan.PILOT_ACCEPTANCE BEFORE the
pilot ran, and writes results/preparation/frozen_sampler.json. Regenerating
the manifest after that builds experiment 3 from what was chosen.

Why a script rather than a judgement call. The gates exist to stop a
configuration being picked because it looked good once the numbers were in.
A script that applies them mechanically is the difference between a
pre-registered threshold and a threshold that moved.

The four gates, all relative to the confidence arm on the SAME pilot proteins:

  firing          the rule must change the committed group often enough to be
                  capable of causing anything
  factorization   the mechanism must reduce the error it exists to reduce
  coverage        measured dependency must actually be available
  confidence cost it must not buy that by committing much worse residues

Failing a gate is a reportable result, not a reason to retune. If nothing
passes, that is the finding: say so, run experiment 3 with the arms that do
exist, and report the mechanism as inert on this model.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from protein_conditioning import paths
from protein_conditioning.analysis import statistics
from protein_conditioning.analysis.load_results import load
from protein_conditioning.experiment_plan import PILOT_ACCEPTANCE

CANDIDATES = ("probe5", "probe10", "probe5_phased", "probe10_phased")


# Which metrics an arm is EXPECTED to produce depends on what it does.
# Confidence and margin estimate no dependencies, so decision coverage and
# firing fraction do not exist for them and demanding those made a fully
# successful pilot report as incomplete. They supply the baseline the probe
# arms are measured against; they are not candidates themselves.
BASELINE_METRICS = ("mean_committed_prob", "mean_factorization_error")
PROBE_METRICS = BASELINE_METRICS + ("firing_fraction", "decision_coverage")


def required_metrics(sampler):
    return PROBE_METRICS if sampler.startswith("probe") else BASELINE_METRICS


def expected_panel(manifest_path=None, references_path=None):
    """What the pilot SHOULD contain, read from the plan and the panel.

    Taking the expectation from whatever results happen to exist is circular:
    a job that died after one reference and two samplers would describe
    itself as a complete experiment. The expectation comes from
    pilot_references.json and the manifest's pilot conditions instead, so an
    interrupted pilot is recognisable as interrupted.
    """
    import json as _json
    refs, samplers, seeds = [], [], []
    rp = references_path or paths.PILOT_REFERENCES
    if os.path.exists(rp):
        refs = [r["reference_id"] for r in _json.load(open(rp))["references"]]
    mp = manifest_path or paths.MANIFEST
    if os.path.exists(mp):
        man = _json.load(open(mp))
        samplers = [c["sampler"] for c in man.get("pilot", [])]
        seeds = list(man.get("defaults", {}).get("seeds", []))
    return sorted(refs), sorted(set(samplers)), sorted(seeds)


def completeness(rows, expected_references, expected_samplers=None,
                 expected_seeds=None, factorization_seeds=(0,)):
    """Which pilot arms have every metric they owe, on every expected protein.

    An arm missing a metric is INCOMPLETE, never "failed". The two are
    different conclusions and only one of them is about the method: a
    diagnostic that did not finish says nothing about whether a sampler
    works, and treating it as a rejection would retire a configuration for a
    scheduling accident.

    A non-finite value counts as missing. NaN is not a measurement, and a
    check that only tests for None lets it through.
    """
    out = {}
    names = sorted(set(expected_samplers or {r["sampler"] for r in rows}))
    want_refs = set(expected_references)
    for name in names:
        sub = [r for r in rows if r["sampler"] == name]
        missing = {}
        if not sub:
            out[name] = dict(references=[], missing={"generation": sorted(
                want_refs)}, complete=False)
            continue
        if expected_seeds:
            for rid in sorted(want_refs):
                seen = {int(r["seed"]) for r in sub
                        if r["reference_id"] == rid}
                if not set(expected_seeds) <= seen:
                    missing.setdefault("generation", []).append(rid)
        for m in required_metrics(name):
            # the factorization replay runs on a subset of seeds by design,
            # so it is complete when THOSE seeds have it, not all five
            seeds_for = list(factorization_seeds
                             if m == "mean_factorization_error"
                             else (expected_seeds or []))
            # check every (reference, seed) pair, not just whether a
            # reference has the metric somewhere: one seed carrying it while
            # another is missing used to read as complete
            want_pairs = {(rid, sd) for rid in want_refs
                          for sd in (seeds_for or [None])}
            have_pairs = {(r["reference_id"],
                           int(r["seed"]) if seeds_for else None)
                          for r in sub
                          if r.get(m) is not None and np.isfinite(r[m])
                          and (not seeds_for or int(r["seed"]) in seeds_for)}
            gap = want_pairs - have_pairs
            if gap:
                missing[m] = sorted(
                    "%s/seed%s" % (rid, sd) if sd is not None else rid
                    for rid, sd in gap)
        out[name] = dict(references=sorted({r["reference_id"] for r in sub}),
                         missing=missing, complete=not missing)
    return out


def evaluate(rows, gates):
    """Per-candidate gate results, measured against the confidence arm."""
    base = [r for r in rows if r["sampler"] == "confidence"]
    if not base:
        raise SystemExit(
            "the pilot has no confidence arm, so nothing can be accepted or "
            "rejected: every gate is stated relative to it. Regenerate the "
            "pilot with the current experiment_plan.")
    base_fact = statistics.per_reference_means(
        base, "mean_factorization_error")
    # clean probability of the residue actually written, not the perturbed
    # ranking score
    base_conf_val = statistics.per_reference_means(
        base, "mean_committed_prob")

    out = []
    for name in CANDIDATES:
        sub = [r for r in rows if r["sampler"] == name]
        if not sub:
            continue
        fire = float(np.mean([r["firing_fraction"] for r in sub]))
        # DECISION coverage, not global pair coverage: see the note on the
        # gate in experiment_plan.PILOT_ACCEPTANCE
        cov = [r["decision_coverage"] for r in sub
               if r.get("decision_coverage") is not None]
        cov = float(np.mean(cov)) if cov else 0.0
        cand = [r["mean_candidate_coverage"] for r in sub
                if r.get("mean_candidate_coverage") is not None]
        cand = float(np.mean(cand)) if cand else None
        fact = statistics.per_reference_means(sub, "mean_factorization_error")
        d = statistics.paired_bootstrap(base_fact, fact) if (
            base_fact and fact) else dict(diff=float("nan"))
        improvement = d.get("diff", float("nan"))   # confidence minus arm
        conf_arm = statistics.per_reference_means(sub, "mean_committed_prob")
        cost = (statistics.paired_bootstrap(base_conf_val, conf_arm).get("diff")
                if base_conf_val and conf_arm else 0.0)
        # EVERY gate fails closed. A missing measurement is not a pass: the
        # previous version let an undefined confidence cost satisfy its own
        # criterion, which is the one direction an acceptance test must never
        # fail in.
        have_cost = cost is not None and np.isfinite(cost)
        checks = {
            "firing": fire >= gates["firing_fraction_min"],
            "factorization": (np.isfinite(improvement) and improvement
                              >= gates["factorization_improvement_min"]),
            "coverage": cov >= gates["decision_coverage_min"],
            "confidence_cost": (have_cost and
                                cost <= gates["committed_prob_cost_max"]),
        }
        out.append(dict(name=name, firing_fraction=fire,
                        decision_coverage=cov, candidate_coverage=cand,
                        factorization_improvement=float(improvement),
                        confidence_cost=float(cost) if cost is not None else None,
                        nfe=float(np.mean([r["total_nfe"] for r in sub])),
                        seconds=float(np.mean([r["seconds"] for r in sub])),
                        checks=checks, passes=all(checks.values())))
    return out


def write_status(status, detail):
    """Record the pilot's outcome, and retire a frozen choice it no longer
    supports.

    Three outcomes, and they are not interchangeable:

        incomplete  required measurements are missing. Nothing is concluded.
        rejected    the measurements are complete and nothing clears the
                    gates. That IS a finding, and note that failing the gates
                    does not mean the mechanism is inert: an arm can change
                    reveal decisions constantly and still not improve
                    factorization enough to be worth its cost.
        accepted    a configuration cleared all four.

    On anything but `accepted` a previously frozen configuration is renamed
    rather than left in place, because the final experiment reads that file
    and would otherwise silently run a choice the latest pilot does not
    support.
    """
    import datetime
    rec = dict(status=status, written=datetime.datetime.now().isoformat(),
               **detail)
    os.makedirs(os.path.dirname(paths.FROZEN_SAMPLER), exist_ok=True)
    json.dump(rec, open(paths.PILOT_STATUS, "w"), indent=1)
    if status != "accepted" and os.path.exists(paths.FROZEN_SAMPLER):
        stale = paths.FROZEN_SAMPLER + ".stale"
        os.replace(paths.FROZEN_SAMPLER, stale)
        print("\nretired the previous frozen configuration -> %s"
              % os.path.basename(stale))
    return rec


def run(out_path=None, force=None):
    rows, present = load(["pilot"])
    if not rows:
        print("no pilot output. Generate it first:\n"
              "  python -m protein_conditioning.experiments.generate_sequences --pilot")
        return
    expected, samplers, seeds = expected_panel()
    if not expected:
        print("no pilot_references.json, so there is nothing to check the "
              "pilot against. Run preparation first.")
        return
    cover = completeness(rows, expected, expected_samplers=samplers,
                         expected_seeds=seeds)
    incomplete = {k: v for k, v in cover.items() if not v["complete"]}
    if incomplete:
        write_status("incomplete", dict(
            missing={k: v["missing"] for k, v in incomplete.items()},
            expected_references=expected, expected_samplers=samplers,
            expected_seeds=seeds))
        print("\nPILOT INCOMPLETE. These arms are missing measurements, so "
              "no configuration can be accepted OR rejected:\n")
        for name, v in incomplete.items():
            for metric, refs in v["missing"].items():
                print("  %-22s %-26s missing on %s"
                      % (name, metric, ", ".join(refs) or "some references"))
        print("\nMost often this means the factorization replay has not "
              "finished:\n"
              "  python -m protein_conditioning.evaluation.factorization_error"
              " --experiment pilot --seeds 0\n\n"
              "Any previously frozen configuration has been marked stale and "
              "the final experiment will refuse to use it until this passes.")
        return
    results = evaluate(rows, PILOT_ACCEPTANCE)

    lines = ["# Pilot: dependency configuration", "",
             "Gates were fixed before the pilot ran. All four are measured "
             "against the confidence arm on the same pilot proteins.", "",
             "| configuration | firing | decision coverage | "
             "factorization gain | committed-probability cost | NFE | "
             "verdict |",
             "|---|---|---|---|---|---|---|"]
    for r in results:
        failed = [k for k, v in r["checks"].items() if not v]
        lines.append("| %s | %.2f%s | %.2f%s | %+.3f%s | %+.3f%s | %.0f | %s |"
                     % (r["name"],
                        r["firing_fraction"], "" if r["checks"]["firing"] else " x",
                        r["decision_coverage"],
                        "" if r["checks"]["coverage"] else " x",
                        r["factorization_improvement"],
                        "" if r["checks"]["factorization"] else " x",
                        r["confidence_cost"] or 0.0,
                        "" if r["checks"]["confidence_cost"] else " x",
                        r["nfe"],
                        "accept" if r["passes"] else "reject: " + ", ".join(failed)))

    passing = [r for r in results if r["passes"]]
    lines += ["", "## Decision", ""]
    if not passing:
        lines += ["**No configuration clears the gates.** That is the "
                  "finding, not a reason to retune. Report the dependency "
                  "mechanism as inert on this model, run experiment 3 with "
                  "the arms that exist so the comparison is still made, and "
                  "say in the paper which gate each configuration failed.",
                  "", "No frozen configuration was written, so the manifest "
                  "keeps its placeholder arms."]
        frozen = None
        write_status("rejected", dict(
            measured={r["name"]: {k: v for k, v in r.items() if k != "checks"}
                      for r in results},
            failed={r["name"]: [k for k, v in r["checks"].items() if not v]
                    for r in results}))
    else:
        # among passing configurations, the cheapest wins: the project's
        # claim is about cost, so a more expensive arm has to earn it
        best = min(passing, key=lambda r: (r["nfe"], -r["factorization_improvement"]))
        alt = None
        others = [r for r in passing if r["name"] != best["name"]]
        if others:
            alt = max(others, key=lambda r: r["factorization_improvement"])
        frozen = dict(
            primary_sampler=dict(name=best["name"], nfe=best["nfe"],
                                 tau=PILOT_ACCEPTANCE["default_tau_probe"]),
            attention_sampler=dict(
                name="attention_dapd",
                tau=PILOT_ACCEPTANCE["default_tau_attention"],
                note="attention and total variation share a range, not a "
                     "scale, so this threshold is separate from the probe "
                     "arm's and is frozen here alongside it"),
            alternative_sampler=(dict(name=alt["name"], nfe=alt["nfe"])
                                 if alt else {}),
            gates=PILOT_ACCEPTANCE,
            measured={r["name"]: {k: v for k, v in r.items() if k != "checks"}
                      for r in results},
            note="experiment 3's probe arms and its family-hidden ablation "
                 "are generated from this file. The ablation inherits the "
                 "primary arm's probe count and refresh schedule.")
        lines += ["**Primary: %s** (%.0f NFE, factorization gain %+.3f, "
                  "firing %.2f). Cheapest configuration that clears all four "
                  "gates; the claim is about cost, so a more expensive arm "
                  "has to earn its budget."
                  % (best["name"], best["nfe"],
                     best["factorization_improvement"], best["firing_fraction"]),
                  ""]
        if alt:
            lines.append("Alternative reported alongside: %s." % alt["name"])
        lines += ["", "Next: regenerate the manifest so experiment 3 is "
                  "built from this choice.", "",
                  "    python -m protein_conditioning.experiment_plan"]

    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs(paths.ANALYSIS, exist_ok=True)
    open(os.path.join(paths.ANALYSIS, "pilot_dependency.md"), "w").write(
        text + "\n")
    if frozen is not None:
        frozen["status"] = "accepted"
        os.makedirs(os.path.dirname(paths.FROZEN_SAMPLER), exist_ok=True)
        json.dump(frozen, open(paths.FROZEN_SAMPLER, "w"), indent=1)
        write_status("accepted", dict(primary=frozen["primary_sampler"]))
        print("\nwrote %s" % paths.FROZEN_SAMPLER)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    run()


if __name__ == "__main__":
    main()
