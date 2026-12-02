"""First thing to run on the GPU box. Nothing else should run until this passes.

Checks the five things that would silently void every downstream number:

  1. the checkpoint loads and its family table matches what Phase 0 assumed
  2. every selection rule produces a COMPLETE sequence with no masks left
  3. hard binding is actually binding: compliance is exactly 1.0
  4. forward-pass counts match what protein_conditioning/experiment_plan.py budgeted
  5. the dependency arms actually fire; an arm that never changes the
     committed set cannot explain any difference in quality, and finding that
     out here costs minutes instead of a few hundred GPU-hours

    python tests/smoke_test_gpu.py --ckpt ckpt/clustered_cath/dms6.pt
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from protein_conditioning import paths
from protein_conditioning.experiments.generate_sequences import load_arm
from protein_conditioning.sampling.conditioned_sampler import family_compliance, sample_conditioned

# (rule, kwargs, expected total NFE at 100 steps). None means unconstrained:
# the entropy sampler chooses its own group sizes, so its step count is the
# measurement rather than something to assert.
RULES = [
    ("confidence", {}, 100),
    ("random", {}, 100),
    ("margin", {}, 100),
    ("attention", {}, 100),
    ("low_dep", dict(probes=5, refresh="fixed10"), 150),
    ("low_dep", dict(probes=10, refresh="fixed10"), 200),
    ("low_dep", dict(probes=5, refresh="phased"), 195),
    ("low_dep", dict(probes=10, refresh="phased"), 290),
    ("low_dep", dict(probes=10, refresh="fixed10", hide_family=True), 210),
    ("entropy_group", dict(tolerance=1.0), None),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/clustered_cath/dms6.pt")
    ap.add_argument("--masks", default=paths.MASKS)
    ap.add_argument("--mask-id",
                    default="fraction25_random_block1_family")
    ap.add_argument("--steps", type=int, default=100)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)
    model, ck = load_arm(a.ckpt, dev)
    lut = np.asarray(ck["fam_lut"], dtype=np.int64)
    print("checkpoint: %.2fM params, n_fam=%d" % (ck["params"] / 1e6,
                                                  ck["n_fam"]))

    masks = json.load(open(a.masks))
    assert np.array_equal(np.asarray(masks["fam_lut"]), lut), (
        "Phase 0 used a different family table from the checkpoint. Rebuild "
        "Phase 0 with --partition matching ck['args']['partition'].")
    print("family table matches Phase 0: ok")

    # the exact-residue interface is a separate code path and gets its own
    # check: pinned positions must still hold what they were given
    exact_id = a.mask_id.replace("_family", "_exact")
    rec = list(masks["masks"][a.mask_id].values())[0]
    L = rec["length"]
    pattern = np.zeros(L, dtype=np.int64)
    given = np.zeros(L, dtype=bool)
    pos = np.asarray(rec["selected_positions"], dtype=np.int64)
    given[pos] = True
    pattern[pos] = np.asarray(rec["supplied_family_labels"])
    print("mask %s: %d of %d positions, %.1f bits\n"
          % (a.mask_id, given.sum(), L, rec["measured_bits"]))

    ok, inert = True, []
    print("%-14s %-26s %6s %6s %6s %7s %6s" % (
        "rule", "opts", "nfe", "calls", "fire", "compl", "sec"))
    for rule, kw, want_nfe in RULES:
        r = sample_conditioned(model, pattern, given, rule=rule,
                               steps=a.steps, device=dev, seed=0, **kw)
        s, b, u = r["sequence"], r["budget"], r["summary"]
        compl = family_compliance(s, pattern, given, lut)
        complete = len(s) == L and set(s) <= set("ACDEFGHIKLMNPQRSTVWY")
        bind_ok = abs(compl - 1.0) < 1e-9
        fires = u["firing_fraction"] > 0 if rule in ("low_dep",
                                                     "attention") else True
        # `fires` is a SCIENTIFIC check, not a technical one, so it is
        # tracked separately: an inert dependency arm runs correctly and is
        # still worthless. The technical gate must not pass silently when it
        # happens, and the scientific gate must not fail the build.
        # the budget is asserted, not merely printed: an arm that silently
        # spends more than its plan invalidates every cost comparison it is in
        nfe_ok = want_nfe is None or b["total_nfe"] == want_nfe
        ok &= complete and bind_ok and nfe_ok
        if rule in ("low_dep", "attention"):
            inert.append((rule, kw, u["firing_fraction"]))
        print("%-14s %-26s %6d %6d %6.2f %7.3f %6.1f%s%s%s%s"
              % (rule, ",".join("%s=%s" % kv for kv in kw.items()) or "-",
                 b["total_nfe"], b["model_calls"], u["firing_fraction"],
                 compl, b["seconds_total"],
                 "" if complete else "  INCOMPLETE",
                 "" if bind_ok else "  BINDING BROKEN",
                 "" if nfe_ok else ("  NFE %d, EXPECTED %d"
                                    % (b["total_nfe"], want_nfe)),
                 "" if fires else "  NEVER FIRES"))
        if rule in ("low_dep", "attention") and not fires:
            print("     ^ this arm equals the confidence arm. Investigate the "
                  "selection rule and cache before spending GPU time: "
                  "coverage=%s age-limited=%s"
                  % (u["mean_cache_coverage"], u["refreshes"]))
    if exact_id in masks["masks"]:
        from protein_conditioning.sampling.conditioned_sampler import (
            exact_compliance)
        from protein_conditioning.alphabet import AA_IDX
        er = list(masks["masks"][exact_id].values())[0]
        epos = np.asarray(er["selected_positions"], dtype=np.int64)
        aa = np.zeros(er["length"], dtype=np.int64)
        eg = np.zeros(er["length"], dtype=bool)
        eg[epos] = True
        aa[epos] = np.asarray(er["supplied_exact_residues"])
        r = sample_conditioned(model, np.zeros(er["length"], dtype=np.int64),
                               np.zeros(er["length"], dtype=bool),
                               rule="confidence", steps=a.steps, device=dev,
                               seed=0, aa_pattern=aa, exact_given=eg)
        ec = exact_compliance(r["sequence"], aa, eg)
        good = abs(ec - 1.0) < 1e-9
        ok &= good
        print("\n%-14s %-26s %6d %6d %6s %7.3f%s"
              % ("exact residues", exact_id.split("_", 1)[1],
                 r["budget"]["total_nfe"], r["budget"]["model_calls"], "-",
                 ec, "" if good else "  PINNING BROKEN"))
    else:
        print("\n(no exact-residue mask built, so that path is untested)")

    print("\n%s" % ("SMOKE PASS (technical: the code runs correctly)"
                    if ok else
                    "SMOKE FAIL: fix before running any experiment"))
    dead = [x for x in inert if x[2] <= 0.0]
    if dead:
        print("\nSCIENTIFIC WARNING, separate from the technical result:")
        for rule, kw, f in dead:
            print("  %s %s never changed the committed group (firing %.2f)."
                  % (rule, kw or "", f))
        print("  Such an arm is the confidence arm with extra compute. The "
              "pilot decides whether it is usable; do not spend the full "
              "panel on it first.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
