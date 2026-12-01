"""The independent factorization-error diagnostic. GPU.

    python -m protein_conditioning.evaluation.factorization_error --experiment experiment3

THE PRIMARY MECHANISM DIAGNOSTIC, and the reason it is a separate stage rather
than something each sampler reports about itself: different samplers measure
dependency differently and cover different pairs, so their own cached scores
are not comparable. This replays each trajectory and applies ONE procedure to
every method.

The quantity. When a sampler commits a group S in one step it samples its
members independently, which replaces the joint by the product of marginals.
The error of that substitution, measured directly:

    for each j in S:  TV( p(x_j | state),  p(x_j | state, S\\{j} written) )

Zero means the group factorised and committing it together cost nothing. The
average over every group of a trajectory is the price that sampler paid for
its parallelism.

A method can reduce this and still not improve the generated protein. That is
an informative result, not a failed experiment: it separates "the mechanism
does what it claims" from "what it claims is worth having". Both have to be
reported.

Replay is exact because the sampler logs each committed group and the tokens
it wrote, so the state at every step is reconstructed rather than approximated.
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from protein_conditioning import paths
from protein_conditioning.evaluation import stage
from protein_conditioning.model import ID_MASK
from protein_conditioning.alphabet import AA20

MODEL = {}


def get_model(checkpoint, device):
    if "m" not in MODEL:
        from protein_conditioning.experiments.generate_sequences import load_arm
        MODEL["m"], MODEL["ck"] = load_arm(checkpoint, device)
    return MODEL["m"], MODEL["ck"]


@torch.no_grad()
def trajectory_error(model, fam_pattern, fam_given, log, device, bind=True,
                     max_steps=None, min_group=2, selected_steps=None):
    """Mean factorization error over every multi-position group in one run.

    Steps that commit a single position are skipped: with one member there is
    no joint to factorise, so including them would dilute the number with
    structural zeros and make every method look better at low group sizes.
    """
    L = len(fam_pattern)
    K = model.n_fam
    fam = torch.full((1, L), K, dtype=torch.long, device=device)
    giv = torch.as_tensor(np.asarray(fam_given, dtype=bool), device=device)
    fam[0, giv] = torch.as_tensor(
        np.asarray(fam_pattern)[np.asarray(fam_given, dtype=bool)],
        dtype=torch.long, device=device)
    ids = torch.full((1, L), ID_MASK, dtype=torch.long, device=device)

    aa_index = torch.arange(20, device=device)
    per_step, n_eval = [], 0
    steps = log if max_steps is None else log[:max_steps]
    for rec in steps:
        sel = [int(i) for i in rec.get("selected", [])]
        toks = [int(v) for v in rec.get("tokens", [])]
        if len(sel) >= min_group and (selected_steps is None or rec["step"] in selected_steps):
            base, _ = model(ids, fam, bind=bind)
            n_eval += 1
            p_base = torch.softmax(base[0].double(), -1)[:, aa_index]

            # one batched call: row r writes every member of the group EXCEPT
            # sel[r], which is the leave-one-out state j is scored in
            B = len(sel)
            ids_p = ids.repeat(B, 1).clone()
            fam_p = fam.repeat(B, 1).clone()
            for r in range(B):
                for q, (pos, tk) in enumerate(zip(sel, toks)):
                    if q == r:
                        continue
                    ids_p[r, pos] = tk
                    if K and fam_p[r, pos].item() == K:
                        fam_p[r, pos] = model.fam_lut[tk]
            pert, _ = model(ids_p, fam_p, bind=bind)
            n_eval += B
            tv = []
            for r, j in enumerate(sel):
                p_new = torch.softmax(pert[r].double(), -1)[:, aa_index]
                tv.append(float(0.5 * (p_new[j] - p_base[j]).abs().sum()))
            per_step.append(dict(step=int(rec["step"]), group_size=B,
                                 factorization_error=float(np.mean(tv))))
        # advance the replay state exactly as the sampler did
        for pos, tk in zip(sel, toks):
            ids[0, pos] = tk
            if K and int(fam[0, pos].item()) == K:
                fam[0, pos] = model.fam_lut[torch.as_tensor(
                    tk, device=device)]
    err = [s["factorization_error"] for s in per_step]
    return dict(mean_factorization_error=float(np.mean(err)) if err else None,
                n_groups=len(per_step),
                mean_group_size=float(np.mean(
                    [s["group_size"] for s in per_step])) if per_step else None,
                diagnostic_evaluations=n_eval, per_step=per_step)


def score(gen, cid, masks, checkpoint, device, max_steps, seeds):
    model, ck = get_model(checkpoint, device)
    per_ref = masks["masks"][gen["mask_id"]]
    cells = []
    # The diagnostic replays a trajectory, so it is expensive and runs on a
    # subset. Selected by SEED so it spans all ten references: one seed gives
    # ten sequences, one per reference, and the same ten in every method.
    for c in stage.subset_by_seed(gen["cells"], seeds):
        rec = per_ref[c["reference_id"]]
        L = rec["length"]
        fam_pattern = np.zeros(L, dtype=np.int64)
        fam_given = np.zeros(L, dtype=bool)
        pos = np.asarray(rec["selected_positions"], dtype=np.int64)
        if pos.size:
            fam_given[pos] = True
            fam_pattern[pos] = np.asarray(rec["supplied_family_labels"])
        r = trajectory_error(model, fam_pattern, fam_given, c["log"], device,
                             max_steps=max_steps)
        r.pop("per_step")
        r.update(reference_id=c["reference_id"], seed=c["seed"])
        cells.append(r)
    vals = [c["mean_factorization_error"] for c in cells
            if c["mean_factorization_error"] is not None]
    return dict(n=len(cells),
                mean_factorization_error=float(np.mean(vals)) if vals else None,
                cells=cells)


def main():
    ap = stage.parser(__doc__)
    ap.add_argument("--masks", default=None,
                    help="defaults to masks.json, or pilot_masks.json when "
                         "--experiment pilot is the only selection")
    ap.add_argument("--checkpoint", default="ckpt/clustered_cath/dms6.pt")
    ap.add_argument("--max-steps", type=int, default=None,
                    help="cap replayed steps per sequence; the diagnostic "
                         "costs one call plus one batched call per group")
    stage.add_seed_argument(ap, default=(0,),
                            help_extra="One seed gives ten replayed "
                            "trajectories, one per reference.")
    a = ap.parse_args()
    import json
    masks_path = a.masks
    if masks_path is None:
        # The pilot's references are different proteins and live in a
        # different mask file, so a single call cannot serve both panels:
        # whichever mask set is chosen, the other panel's reference ids are
        # not in it. Refusing is better than silently scoring the pilot
        # against the final panel's masks.
        has_pilot = "pilot" in a.experiment
        has_final = any(e != "pilot" for e in a.experiment)
        if has_pilot and has_final:
            raise SystemExit(
                "run the pilot and the final panel separately: they use "
                "different references and different masks.\n"
                "  --experiment pilot --seeds 0\n"
                "  --experiment experiment3 --conditions <confidence "
                "baseline> --seeds 0")
        masks_path = paths.PILOT_MASKS if has_pilot else paths.MASKS
    masks = json.load(open(masks_path))
    print("masks: %s" % os.path.relpath(masks_path))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stage.run_stage("factorization", a,
                    lambda g, c: score(g, c, masks, a.checkpoint, device,
                                       a.max_steps, a.seeds),
                    note="(post-hoc replay, identical across methods)")


if __name__ == "__main__":
    main()
