"""The confirmatory comparisons, and nothing else. CPU.

    python -m protein_conditioning.analysis.primary

Reads `primary_comparisons` out of the manifest -- the seven contrasts named
BEFORE generation -- and reports each one on the ten per-reference means, with
the smallest effect this panel could have resolved printed beside it. Secondary
tables follow, each labelled as secondary.

WHY THE RESOLVABLE EFFECT IS PRINTED EVERY TIME. A non-significant contrast
means nothing until the reader knows what size of effect would have shown up.
Three findings in the previous project died from effects that were never
resolvable in the first place, so the number is not optional here.

ONE DEFECT IS REPORTED RATHER THAN HIDDEN. With no frozen pilot configuration,
experiment_plan._dependency_arms() returns the placeholder pair
(probe5, probe10) and the ablation `probe10_family_hidden`, so comparison 6
pairs probe5 against a probe10 ablation and differs in probe COUNT as well as
in family information. The audit fixed that for the frozen path and left it on
the placeholder path. Both the manifest's pairing and the matched pairing
(probe10 against probe10_family_hidden) are reported, and only the matched one
answers the question.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from protein_conditioning import paths
from protein_conditioning.analysis import statistics
from protein_conditioning.analysis.load_results import load, check_primary_endpoints

LOWER_IS_BETTER = ("primary_rmsd", "mean_factorization_error", "local_rmsd_shape",
                   "reference_rmsd", "total_nfe")


def contrast(rows, a, b, endpoint):
    """Paired a - b on per-reference means, with the resolvable effect."""
    ma = statistics.per_reference_means(rows, endpoint, condition=a)
    mb = statistics.per_reference_means(rows, endpoint, condition=b)
    if not ma or not mb:
        return None
    d = statistics.paired_bootstrap(ma, mb)
    if np.isfinite(d.get("diff", np.nan)):
        d["resolvable"] = statistics.resolvable_effect(
            d["sd_of_difference"], d["n"])
        d["mean_a"], d["mean_b"] = float(np.mean(list(ma.values()))), \
            float(np.mean(list(mb.values())))
    return d


def verdict(d, endpoint):
    if d is None or not np.isfinite(d.get("diff", np.nan)):
        return "no data"
    better_when_negative = endpoint in LOWER_IS_BETTER
    if d["lo"] > 0:
        return "b better" if better_when_negative else "a better"
    if d["hi"] < 0:
        return "a better" if better_when_negative else "b better"
    return "no difference"


def line(label, d, endpoint, width=52):
    if d is None or not np.isfinite(d.get("diff", np.nan)):
        return "| %s | - | - | - | not computed |" % label
    return ("| %s | %.3f vs %.3f | %+.3f [%+.3f, %+.3f] | %.3f | %s |"
            % (label, d["mean_a"], d["mean_b"], d["diff"], d["lo"], d["hi"],
               d["resolvable"], verdict(d, endpoint)))


def run(out_path=None):
    rows, present = load()
    if not rows:
        print("nothing generated yet.")
        return
    man = json.load(open(paths.MANIFEST))
    missing = check_primary_endpoints(rows, paths.MANIFEST)

    L = ["# The confirmatory comparisons", "",
         "Each row is the paired difference over the ten reference proteins, "
         "seeds collapsed to one mean per reference. `resolvable` is the "
         "smallest paired difference this panel could detect at 80 % power: a "
         "`no difference` verdict only rules out effects larger than that.",
         ""]
    if missing:
        L += ["**Endpoints named in the plan but absent from the table:** "
              + ", ".join("%s (%s)" % m for m in missing), ""]
    L += ["| comparison | a vs b | paired difference | resolvable | verdict |",
          "|---|---|---|---|---|"]
    for c in man.get("primary_comparisons", []):
        d = contrast(rows, c["a"], c["b"], c["endpoint"])
        L.append(line("%s (%s)" % (c["name"], c["endpoint"]), d, c["endpoint"]))

    # the ablation, paired at matched probe count: see the module docstring
    e3 = "experiment3_fraction25_random_block1_family_"
    d = contrast(rows, e3 + "probe10", e3 + "probe10_family_hidden", "plddt")
    L += ["", "**The ablation at matched probe count**, which the manifest's "
          "placeholder pairing does not give:", "",
          "| comparison | a vs b | paired difference | resolvable | verdict |",
          "|---|---|---|---|---|",
          line("probe10 vs probe10_family_hidden (plddt)", d, "plddt")]

    # ---------------------------------------------------------- Experiment 2
    L += ["", "## Experiment 2: arrangement of the same labels (secondary)", "",
          "`primary_rmsd` is the endpoint, read on ONE shared set of windows "
          "for every arm. Lower is better.", "",
          "| selection | block | primary RMSD | SSE agreement | Ref-TM | "
          "pLDDT |", "|---|---|---|---|---|---|"]
    base = "experiment1_fraction25_random_block1_family_confidence"
    cells = [("random", 1, base)]
    for strat in ("random", "homogeneous", "buried"):
        for size in (1, 5, 10, 25):
            cid = ("experiment2_fraction25_%s_block%d_family_confidence"
                   % (strat, size))
            if cid in present:
                cells.append((strat, size, cid))
    for strat, size, cid in cells:
        sub = [r for r in rows if r["condition_id"] == cid]
        def g(k):
            v = [r[k] for r in sub if r.get(k) is not None]
            return np.mean(v) if v else float("nan")
        L.append("| %s | %d | %.3f | %.3f | %.3f | %.1f |"
                 % (strat, size, g("primary_rmsd"),
                    g("primary_sse_agreement"), g("reference_tm"), g("plddt")))

    # ---------------------------------------------------------- Experiment 3
    L += ["", "## Experiment 3: decoding rules at 25 % (secondary)", "",
          "All arms share one mask. `factorization` is the independent replay "
          "diagnostic, lower is better; `firing` is the share of steps where "
          "the rule changed the committed group.", "",
          "| arm | NFE | firing | factorization | pLDDT | Ref-TM |",
          "|---|---|---|---|---|---|"]
    arms = [("confidence (Experiment 1)", base)]
    for s in ("random", "margin", "attention_dapd", "probe5", "probe10",
              "probe10_family_hidden", "confidence_steps150",
              "confidence_steps200"):
        if e3 + s in present:
            arms.append((s, e3 + s))
    for label, cid in arms:
        sub = [r for r in rows if r["condition_id"] == cid]
        def g(k):
            v = [r[k] for r in sub if r.get(k) is not None]
            return np.mean(v) if v else float("nan")
        L.append("| %s | %.0f | %.2f | %.4f | %.1f | %.3f |"
                 % (label, g("total_nfe"), g("firing_fraction"),
                    g("mean_factorization_error"), g("plddt"),
                    g("reference_tm")))

    # ------------------------------------------- Experiment 3-high, the anchor
    hi = "experiment3_high_fraction100_random_block1_family_"
    if hi + "confidence" in present:
        L += ["", "## Experiment 3 at 100 % conditioning: the only cell with "
              "structural dynamic range", "",
              "Experiment 1 put 25 % conditioning at the unconditional "
              "background, so this is where a structural endpoint can move "
              "at all.", "",
              "| arm | pLDDT | Ref-TM | >=0.5 | factorization |",
              "|---|---|---|---|---|"]
        for s in ("confidence", "probe5"):
            cid = hi + s
            if cid not in present:
                continue
            sub = [r for r in rows if r["condition_id"] == cid]
            tm = [r["reference_tm"] for r in sub
                  if r.get("reference_tm") is not None]
            def g(k):
                v = [r[k] for r in sub if r.get(k) is not None]
                return np.mean(v) if v else float("nan")
            L.append("| %s | %.1f | %.3f | %.1f %% | %.4f |"
                     % (s, g("plddt"), np.mean(tm) if tm else float("nan"),
                        100 * np.mean(np.array(tm) >= 0.5) if tm else float("nan"),
                        g("mean_factorization_error")))
        d = contrast(rows, hi + "probe5", hi + "confidence", "reference_tm")
        L += ["", line("probe5 vs confidence at 100 % (reference_tm)", d,
                       "reference_tm").replace("| ", "", 1)]

    # ---------------------------------------------------------- Experiment 4
    e4 = [cid for cid in present if cid.startswith("experiment4")]
    if e4:
        L += ["", "## Experiment 4: does conditioning buy speed (secondary)",
              "", "The endpoint is forward passes to completion under a fixed "
              "entropy tolerance, NOT quality at a fixed budget. Binding caps "
              "a conditioned position's entropy, so a monotone fall in NFE "
              "with conditioning is the prediction.", "",
              "| conditioned | NFE to completion | mean group size | pLDDT | "
              "Ref-TM |", "|---|---|---|---|---|"]
        for f in (0, 10, 25, 50, 100):
            cid = ("experiment4_fraction%d_random_block1_family_"
                   "entropy_bounded" % f)
            if cid not in present:
                continue
            sub = [r for r in rows if r["condition_id"] == cid]
            def g(k):
                v = [r[k] for r in sub if r.get(k) is not None]
                return np.mean(v) if v else float("nan")
            L.append("| %d %% | %.1f | %.2f | %.1f | %.3f |"
                     % (f, g("total_nfe"), g("mean_group_size"), g("plddt"),
                        g("reference_tm")))

    text = "\n".join(L)
    print("\n" + text)
    out_path = out_path or os.path.join(paths.ANALYSIS, "primary.md")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    open(out_path, "w").write(text + "\n")
    print("\nwrote %s" % out_path)


if __name__ == "__main__":
    run()
