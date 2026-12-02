"""Experiment 1: the conditioning sweep, and the gate verdict.

    python -m protein_conditioning.analysis.experiment1_gate

This is the decision point for the whole project. It prints the curve, then
states whether the anchor for Experiments 2 and 3 should stay at 25 % or move.

THE RULE, fixed in advance so the answer is not chosen after seeing it: the
anchor is the lowest fraction whose share of designs at or above the same-fold
threshold exceeds 10 %. Below that, every arm sits at the unconditional
background and no structural endpoint can separate samplers, so a comparison
run there measures nothing.

The previous project's curve on 128 domains, for reference while reading this
one: 0.288 at 0 %, 0.286 at 10 %, 0.290 at 20 and 30 %, 0.297 at 50 %, 0.349 at
70 %, 0.588 at 100 %, with no design above threshold until 50 %.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from protein_conditioning import paths
from protein_conditioning.analysis import statistics
from protein_conditioning.analysis.load_results import load, report_coverage

THRESHOLD = 0.5
GATE_FRACTION = 0.10


def fraction_of(mask_id):
    return int(mask_id.split("_")[0].replace("fraction", ""))


def run(out_path=None):
    rows, present = load(["experiment1"])
    if not rows:
        print("no experiment1 output yet.")
        return
    report_coverage(present)

    conds = sorted({r["condition_id"] for r in rows},
                   key=lambda c: fraction_of(
                       next(x["mask_id"] for x in rows
                            if x["condition_id"] == c)))
    lines = ["# Experiment 1: how much conditioning", "",
             "| fraction | bits | pLDDT | Ref-TM | >=0.5 | >=0.6 | identity |"
             " diversity |", "|---|---|---|---|---|---|---|---|"]
    curve = []
    for c in conds:
        sub = [r for r in rows if r["condition_id"] == c]
        frac = fraction_of(sub[0]["mask_id"])
        tm = [r["reference_tm"] for r in sub if r.get("reference_tm") is not None]
        pl = [r["plddt"] for r in sub if r.get("plddt") is not None]
        idt = [r["identity_global"] for r in sub
               if r.get("identity_global") is not None]
        s = (statistics.success_fraction(sub, "reference_tm", THRESHOLD)
             if tm else {})
        s6 = (statistics.success_fraction(sub, "reference_tm", 0.6)
              if tm else {})
        curve.append(dict(fraction=frac,
                          mean_tm=s.get("mean"),
                          above=s.get("fraction_above"),
                          bits=float(np.mean([r["measured_bits"] for r in sub
                                              if r.get("measured_bits")
                                              is not None] or [0]))))
        lines.append("| %d %% | %.0f | %s | %s | %s | %s | %s | - |"
                     % (frac, curve[-1]["bits"],
                        "%.1f" % np.mean(pl) if pl else "-",
                        "%.3f" % s["mean"] if tm else "-",
                        "%.1f %%" % (100 * s["fraction_above"]) if tm else "-",
                        "%.1f %%" % (100 * s6["fraction_above"]) if tm else "-",
                        "%.3f" % np.mean(idt) if idt else "-"))

    # the gate
    usable = [c for c in curve if c["above"] is not None
              and c["above"] > GATE_FRACTION]
    lines += ["", "## Gate verdict", ""]
    if not any(c["above"] is not None for c in curve):
        lines.append("Ref-TM has not been scored yet, so the gate cannot be "
                     "read. Run the folded and reference_tm stages.")
    elif not usable:
        lines.append("**No fraction clears %.0f %% of designs above TM %.1f.** "
                     "Every conditioning level sits at the unconditional "
                     "background on this panel. Experiments 2 and 3 cannot be "
                     "separated on a structural endpoint at ANY fraction "
                     "tested, so they should be read on local and mechanism "
                     "endpoints only, and `experiment3_high` is the cell to "
                     "trust for anything structural."
                     % (100 * GATE_FRACTION, THRESHOLD))
    else:
        anchor = min(c["fraction"] for c in usable)
        lines.append("**Anchor Experiments 2 and 3 at %d %%.** That is the "
                     "lowest fraction clearing %.0f %% of designs above TM "
                     "%.1f (it reaches %.1f %%). Running them at a lower "
                     "fraction measures arms against each other on a floor."
                     % (anchor, 100 * GATE_FRACTION, THRESHOLD,
                        100 * next(c["above"] for c in usable
                                   if c["fraction"] == anchor)))
        if anchor > 25:
            lines.append("")
            lines.append("The planned 25 %% anchor does NOT clear the gate. "
                         "Either move the anchor or report Experiments 2 and 3 "
                         "on local and mechanism endpoints and treat their "
                         "structural columns as uninformative.")

    # power, printed before anybody reads a contrast
    v = statistics.variance_split(rows, "reference_tm")
    if "sd_between" in v:
        lines += ["", "## What this panel can resolve", "",
                  "Between-reference SD %.3f, within-reference SD %.3f, so "
                  "%.0f %% of the spread is between proteins."
                  % (v["sd_between"], v["sd_within"],
                     100 * v["between_share"]),
                  "",
                  "A paired comparison removes the between-reference part. "
                  "With ten references, the smallest paired difference "
                  "detectable at 80 %% power is about **%.3f Ref-TM** if the "
                  "paired differences have SD %.3f. Read every "
                  "non-significant contrast against that number."
                  % (statistics.resolvable_effect(v["sd_within"], 10),
                     v["sd_within"])]

    text = "\n".join(lines)
    print("\n" + text)
    out_path = out_path or os.path.join(paths.ANALYSIS, "experiment1_gate.md")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    open(out_path, "w").write(text + "\n")
    print("\nwrote %s" % out_path)


if __name__ == "__main__":
    run()
