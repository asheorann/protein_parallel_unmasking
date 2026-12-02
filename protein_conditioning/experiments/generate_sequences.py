"""The generation driver. One script for every experiment, GPU.

Reads results/manifest.json, so what gets run is decided in protein_conditioning/experiment_plan.py
and never in here. For each condition it loops the ten references and the five
seeds, writes one file per condition to results/generated/, and skips conditions that
already have one.

    python -m protein_conditioning.experiments.generate_sequences --experiment experiment1              # the gate
    python -m protein_conditioning.experiments.generate_sequences --experiment experiment2
    python -m protein_conditioning.experiments.generate_sequences --experiment experiment3 experiment3_high
    python -m protein_conditioning.experiments.generate_sequences --experiment experiment4
    python -m protein_conditioning.experiments.generate_sequences --pilot
    python -m protein_conditioning.experiments.generate_sequences --conditions experiment3_fraction25_random_block1_family_attention_dapd

Resumable by design: a job that dies halfway can be resubmitted and will pick
up where it stopped. Nothing is overwritten without --force.

RUN EXPERIMENT 1 FIRST. It is the gate: on the 128-domain sweep in the
previous project, scattered conditioning sat at the unconditional background
from 10 % to 50 % with no design above the same-fold threshold, so if that
reproduces here then Experiments 2 and 3 are being measured on a floor and
their anchor needs moving before the compute is spent. analysis/exp1.py prints
the gate verdict.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from protein_conditioning import paths
from protein_conditioning.alphabet import AA_IDX
from protein_conditioning.model import MDM
from protein_conditioning.sampling.conditioned_sampler import (
    exact_compliance, family_compliance, sample_conditioned)


_CKPT_DIGEST = {}


def checkpoint_digest(path):
    """SHA-256 of the checkpoint FILE, computed once per run.

    Summary statistics are not a hash. Tensors [1, 2, 3] and [3, 2, 1] share
    a sum, an absolute sum and a standard deviation, so a digest built from
    those collides on different weights, which is exactly the case a
    fingerprint exists to catch. Hashing the bytes cannot collide in any way
    that matters, and reading a 150 MB file once per invocation costs about a
    second.
    """
    if path in _CKPT_DIGEST:
        return _CKPT_DIGEST[path]
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    _CKPT_DIGEST[path] = h.hexdigest()[:16]
    return _CKPT_DIGEST[path]


def _masks_digest(masks, mask_id):
    """The contents of the mask this condition uses, not just its seed."""
    h = hashlib.sha256()
    for rid, rec in sorted((masks.get("masks", {}).get(mask_id) or {}).items()):
        h.update(rid.encode())
        h.update(json.dumps([rec.get("selected_positions"),
                             rec.get("supplied_family_labels"),
                             rec.get("supplied_exact_residues")],
                            sort_keys=True).encode())
    return h.hexdigest()[:16]


def fingerprint(cond, ck, tau, steps, masks, tau_attention=None,
                ckpt_path=None, defaults=None, spec=None):
    """Identifies the configuration a result file was produced under.

    Skipping work because a filename exists is only safe if the existing file
    was produced the same way. Without this, a run at a different threshold,
    a different checkpoint or a rebuilt mask set silently reuses results from
    the old one and the comparison quietly mixes two configurations.
    """
    d = defaults or {}
    payload = json.dumps(dict(
        condition=cond["condition_id"], sampler=cond["sampler"],
        mask_id=cond["mask_id"], steps=steps,
        tau=tau, tau_attention=tau_attention,
        # everything that changes a generated sequence
        seeds=list(d.get("seeds", [])), temperature=d.get("temperature"),
        rank=d.get("rank"), bind=d.get("bind"),
        invariant=d.get("sampler_invariant"), length=d.get("length"),
        sampler_spec=spec,
        weights=(checkpoint_digest(ckpt_path) if ckpt_path else None),
        masks=_masks_digest(masks, cond["mask_id"]),
        fam_lut=list(ck["fam_lut"]) if ck.get("fam_lut") is not None else None,
    ), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def check_family_table(ck, masks):
    """The checkpoint's partition must be the one the masks were built from.

    The smoke test checks this once; the driver checks it every run, because
    a wrong checkpoint would not crash. It would generate confidently, obey a
    binding rule derived from a different partition, and produce numbers that
    look fine and mean nothing.
    """
    a = np.asarray(ck["fam_lut"], dtype=np.int64)
    b = np.asarray(masks["fam_lut"], dtype=np.int64)
    if not np.array_equal(a, b):
        raise SystemExit(
            "checkpoint family table does not match the one Phase 0 used.\n"
            "  checkpoint: %s\n  masks:      %s\n"
            "Rebuild preparation with the partition this checkpoint was "
            "trained on, or point --ckpt at the right checkpoint."
            % (a.tolist(), b.tolist()))


def load_arm(path, device):
    """Load a trained checkpoint. Same format the training script wrote.

    A checkpoint carrying an `esm` fingerprint was trained with a frozen
    ESM-2 identity channel, which is NOT in the file: the same encoder must be
    rebuilt and attached, or the trainable projection reads garbage. Identity
    is checked rather than assumed, because a silently different encoder would
    generate confidently and mean nothing -- the same failure mode the family
    table check above exists for.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    esm = None
    if ck.get("esm"):
        from protein_conditioning.esm_features import FrozenESM2
        want = ck["esm"]
        esm = FrozenESM2(want["name"], device=device, layer=want["layer"])
        if esm.dim != want["dim"]:
            raise SystemExit(
                "frozen encoder %s now has dim %d, trained against %d"
                % (want["name"], esm.dim, want["dim"]))
    m = MDM(a["d"], a["layers"], a["heads"], a["max_len"],
            n_fam=ck["n_fam"],
            fam_lut=(np.array(ck["fam_lut"]) if ck["n_fam"] else None),
            esm_dim=(esm.dim if esm else None))
    m.load_state_dict(ck["model"])
    m = m.eval().to(device)
    if esm is not None:
        m.attach_esm(esm.to(device))
    return m, ck


def sampler_kwargs(spec, defaults):
    """Translate a protein_conditioning/experiment_plan.py sampler entry into sampler arguments."""
    kind = spec["kind"]
    kw = dict(rule={"confidence": "confidence", "random": "random",
                    "margin": "margin", "probe": "low_dep",
                    "attention": "attention",
                    "entropy_group": "entropy_group"}[kind])
    if kind == "probe":
        kw.update(probes=spec.get("probes", 10),
                  refresh=spec.get("refresh", "fixed10"),
                  hide_family=bool(spec.get("hide_family_in_scoring")))
    if kind == "entropy_group":
        kw.update(tolerance=spec.get("tolerance", 1.0))
    return kw


def thresholds(manifest, tau_cli):
    """(tau_probe, tau_attention), from the frozen pilot choice if it exists.

    The attention arm needs its own. Rescaling attention into [0, 1] puts it
    in the same range as total variation, not on the same scale, so one
    number is a different operating point in each and sharing it would
    handicap whichever arm it suits less.
    """
    import json as _json
    frozen = {}
    if os.path.exists(paths.FROZEN_SAMPLER):
        frozen = _json.load(open(paths.FROZEN_SAMPLER))
    gates = manifest.get("pilot_acceptance", {})
    tau_p = (tau_cli if tau_cli is not None
             else frozen.get("primary_sampler", {}).get("tau")
             or gates.get("default_tau_probe", 0.3))
    tau_a = (frozen.get("attention_sampler", {}).get("tau")
             or gates.get("default_tau_attention", 0.3))
    return float(tau_p), float(tau_a)


def resume_from(out_path, want_fingerprint):
    """Cells already finished under the SAME configuration, or none.

    An interrupted condition keeps what it finished. The fingerprint check is
    what makes that safe: resuming into a file written under a different
    threshold or checkpoint would splice two configurations into one result,
    which is worse than redoing the work.
    """
    if not os.path.exists(out_path):
        return [], set()
    try:
        old = json.load(open(out_path))
    except Exception:                                    # noqa: BLE001
        return [], set()
    if old.get("fingerprint") != want_fingerprint:
        return [], set()
    cells = old.get("cells", [])
    by_ref = {}
    for c in cells:
        by_ref.setdefault(c["reference_id"], 0)
        by_ref[c["reference_id"]] += 1
    n_seeds = len(old.get("condition", {}).get("seeds", [])) or None
    done = {r for r, n in by_ref.items()
            if n_seeds is None or n >= n_seeds}
    return cells, done


def run_condition(cond, masks, model, ck, defaults, device, tau, out_path,
                  tau_attention=None, ckpt_path=None, force=False):
    mid = cond["mask_id"]
    if mid not in masks["masks"]:
        raise KeyError("mask %r is not in %s; rebuild Phase 0"
                       % (mid, paths.MASKS))
    per_ref = masks["masks"][mid]
    lut = np.asarray(ck["fam_lut"], dtype=np.int64)
    spec = defaults["samplers"][
        cond["sampler"].replace("confidence_steps150", "confidence")
                       .replace("confidence_steps200", "confidence")]
    kw = sampler_kwargs(spec, defaults)
    steps = int(cond.get("steps", defaults["defaults"]["steps"]))
    exact = mid.endswith("_exact")

    fp = fingerprint(cond, ck, tau, steps, masks,
                     tau_attention=tau_attention, ckpt_path=ckpt_path,
                     defaults=defaults["defaults"], spec=spec)
    n_seeds = len(defaults["defaults"]["seeds"])
    # --force means regenerate, so it must also defeat resuming; otherwise
    # it only defeats the skip and the finished references survive anyway
    records, done = ([], set()) if force else resume_from(out_path, fp)
    # a reference counts as finished only if all of its seeds landed
    counts = {}
    for c in records:
        counts[c["reference_id"]] = counts.get(c["reference_id"], 0) + 1
    done = {r for r, n in counts.items() if n >= n_seeds}
    records = [c for c in records if c["reference_id"] in done]
    if done:
        print("  %-38s resuming, %d reference(s) already done"
              % (cond["condition_id"], len(done)))
    t0 = time.time()
    out = dict(condition=cond, mask_id=mid, steps=steps, tau=tau,
               tau_attention=tau_attention,
               sampler_spec=spec, checkpoint=ck["args"].get("out"),
               partition=masks["partition"], fam_lut=lut.tolist(),
               fingerprint=fp,
               complete=False, cells=records)

    def checkpoint_write():
        """Write after every reference, so an interrupted condition keeps
        what it finished. A condition is fifty sequences; losing all of them
        because the job died on the forty-ninth is avoidable."""
        out["seconds"] = round(time.time() - t0, 1)
        json.dump(out, open(out_path, "w"))

    for ref_id in sorted(per_ref):
        if ref_id in done:
            continue
        r = per_ref[ref_id]
        L = r["length"]
        fam_pattern = np.zeros(L, dtype=np.int64)
        fam_given = np.zeros(L, dtype=bool)
        pos = np.asarray(r["selected_positions"], dtype=np.int64)
        if pos.size:
            fam_given[pos] = True
            fam_pattern[pos] = np.asarray(r["supplied_family_labels"])
        aa_pattern = exact_given = None
        if exact:
            aa_pattern = np.zeros(L, dtype=np.int64)
            exact_given = np.zeros(L, dtype=bool)
            if pos.size:
                exact_given[pos] = True
                aa_pattern[pos] = np.asarray(r["supplied_exact_residues"])
            fam_given[:] = False            # exact residues replace the labels

        for seed in defaults["defaults"]["seeds"]:
            res = sample_conditioned(
                model, fam_pattern, fam_given, steps=steps,
                temperature=defaults["defaults"]["temperature"],
                bind=defaults["defaults"]["bind"], seed=int(seed),
                device=device, rank=defaults["defaults"]["rank"],
                aa_pattern=aa_pattern, exact_given=exact_given,
                tau=tau, tau_attention=tau_attention, **kw)
            rec = dict(reference_id=ref_id, domain_id=r["domain_id"],
                       seed=int(seed), sequence=res["sequence"],
                       summary=res["summary"], budget=res["budget"],
                       measured_bits=r["measured_bits"],
                       conditioned_count=r["conditioned_count"])
            # Both constraint kinds get a tripwire. For families, hard
            # binding should give exactly 1.0; for pinned residues, the
            # supplied identity must still be there at the end. Either
            # dropping below 1.0 voids the run, so neither may go unchecked.
            if exact:
                rec["constraint_satisfaction"] = exact_compliance(
                    res["sequence"], aa_pattern, exact_given)
            else:
                rec["constraint_satisfaction"] = family_compliance(
                    res["sequence"], fam_pattern, fam_given, lut)
                rec["family_compliance"] = rec["constraint_satisfaction"]
            rec["log"] = res["log"]
            records.append(rec)
        checkpoint_write()

    # ORDER MATTERS AND HAS BEEN WRONG TWICE. Compute, validate, THEN mark
    # complete. Marking first put an invalid condition on disk looking
    # finished, where a rerun would skip it on a matching fingerprint and the
    # scoring stages would score it.
    cp = [r["constraint_satisfaction"] for r in records
          if r.get("constraint_satisfaction") is not None]
    violated = bool(cp) and min(cp) < 1.0 - 1e-9

    if violated:
        # Hard binding guarantees 1.0, so anything less means the binding or
        # pinning path is broken and every sequence here is void. Record that
        # on disk so a rerun redoes it and no stage scores it, then stop.
        out["complete"] = False
        out["valid"] = False
        out["violation"] = dict(min_constraint_satisfaction=float(min(cp)),
                                kind="pinning" if exact else "binding")
        checkpoint_write()
        raise SystemExit(
            "CONSTRAINT VIOLATED in %s: satisfaction fell to %.4f with %s "
            "on. Every sequence in this condition is void and generation has "
            "stopped. Investigate before rerunning."
            % (cond["condition_id"], min(cp),
               "exact-residue pinning" if exact else "hard binding"))

    out["complete"] = True
    out["valid"] = True
    checkpoint_write()
    print("  %-38s n=%3d  %5.0fs  nfe=%d  fire=%.2f  compliance=%s"
          % (cond["condition_id"], len(records), out["seconds"],
             records[0]["budget"]["total_nfe"] if records else 0,
             float(np.mean([r["summary"]["firing_fraction"]
                            for r in records])) if records else 0.0,
             ("%.3f" % np.mean(cp)) if cp else "n/a"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", nargs="*", default=[],
                    help="experiment1 experiment2 experiment3 "
                         "experiment3_high experiment4")
    ap.add_argument("--conditions", nargs="*", default=[],
                    help="explicit condition ids")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--scope", nargs="*", default=[],
                    choices=["required", "design", "extension"],
                    help="run only these scopes. `--scope required` is the "
                         "set Pranam asked for by name.")
    ap.add_argument("--manifest", default=paths.MANIFEST)
    ap.add_argument("--masks", default=None,
                    help="defaults to masks.json, or pilot_masks.json when "
                         "--pilot is given. The pilot MUST use its own "
                         "masks: its references are different proteins, so "
                         "the final panel's masks do not even contain them.")
    ap.add_argument("--ckpt", default=None,
                    help="overrides the manifest default")
    ap.add_argument("--tau", type=float, default=None,
                    help="probe dependency threshold. Left unset it comes "
                         "from the frozen pilot choice, which is what should "
                         "happen; pass it only to override deliberately.")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--ignore-pilot-status", action="store_true",
                    help="run the probe arms even though the pilot did not "
                         "accept a configuration. Record why if you use it.")
    a = ap.parse_args()

    man = json.load(open(a.manifest))
    masks_path = a.masks or (paths.PILOT_MASKS if a.pilot else paths.MASKS)
    if not os.path.exists(masks_path):
        raise SystemExit(
            "missing %s.\n%s" % (masks_path,
            "Build the pilot masks first:\n"
            "  python -m protein_conditioning.preparation.conditioning_masks \\\n"
            "      --references %s --out %s" % (paths.PILOT_REFERENCES,
                                                paths.PILOT_MASKS)
            if a.pilot else "Run the preparation steps first."))
    masks = json.load(open(masks_path))
    print("masks: %s (%d references)"
          % (os.path.relpath(masks_path), masks.get("n_references", 0)))
    pool = man["pilot"] if a.pilot else man["conditions"]
    todo = [c for c in pool
            if (not a.experiment or c["experiment"] in a.experiment)
            and (not a.conditions or c["condition_id"] in a.conditions)
            and (not a.scope or c.get("scope") in a.scope)]
    if not todo:
        raise SystemExit("nothing selected; --experiment or --conditions matched none")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = a.ckpt or man["defaults"]["checkpoint"]
    tau, tau_attention = thresholds(man, a.tau)
    print("device %s  checkpoint %s  tau %.2f (probe) / %.2f (attention)"
          % (device, ckpt, tau, tau_attention))
    if not os.path.exists(paths.FROZEN_SAMPLER):
        print("  (no frozen pilot choice yet: using defaults)")
    model, ck = load_arm(ckpt, device)
    print("loaded %.2fM params, n_fam=%d\n" % (ck["params"] / 1e6, ck["n_fam"]))

    check_family_table(ck, masks)
    # a dependency arm must not run on a configuration the latest pilot does
    # not support
    if any(c["sampler"].startswith("probe") for c in todo) and not a.pilot:
        status = "missing"
        if os.path.exists(paths.PILOT_STATUS):
            status = json.load(open(paths.PILOT_STATUS)).get("status")
        if status != "accepted" and not a.ignore_pilot_status:
            raise SystemExit(
                "the pilot status is %r, so the probe arms are not cleared "
                "to run.\n"
                "  incomplete -> finish the pilot's factorization stage\n"
                "  rejected   -> no configuration cleared the gates; report "
                "that, and run experiment3 without the probe arms if you "
                "still want the other comparisons\n"
                "  missing    -> run run/pilot_dependency.sh first\n"
                "Override deliberately with --ignore-pilot-status."
                % status)
    for c in todo:
        out_path = paths.stage_file("generated", c["condition_id"])
        if os.path.exists(out_path) and not a.force:
            try:
                old = json.load(open(out_path))
            except Exception:                            # noqa: BLE001
                old = {}
            want = fingerprint(
                c, ck, tau, int(c.get("steps", man["defaults"]["steps"])),
                masks, tau_attention=tau_attention, ckpt_path=ckpt,
                defaults=man["defaults"],
                spec=man["samplers"].get(c["sampler"]))
            if old.get("valid") is False:
                print("  %-38s REDO (previous run violated its constraints)"
                      % c["condition_id"])
            elif not old.get("complete"):
                print("  %-38s RESUME (incomplete: %d cells on disk)"
                      % (c["condition_id"], len(old.get("cells", []))))
            elif old.get("fingerprint") != want:
                print("  %-38s REDO (different configuration: file %s, "
                      "wanted %s)" % (c["condition_id"],
                                      old.get("fingerprint"), want))
            else:
                print("  %-38s SKIP (same configuration)" % c["condition_id"])
                continue
        run_condition(c, masks, model, ck, man, device, tau, out_path,
                      tau_attention=tau_attention, ckpt_path=ckpt,
                      force=a.force)
    print("\ndone. next: python -m protein_conditioning.evaluation.fold_structures_conditions --experiment %s"
          % " ".join(a.experiment or ["all"]))


if __name__ == "__main__":
    main()
