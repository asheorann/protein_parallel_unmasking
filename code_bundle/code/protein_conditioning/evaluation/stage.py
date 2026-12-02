"""Shared plumbing for every scoring stage.

Each stage reads results/generated/<condition>.json and writes
results/<stage>/<condition>.json. Stages are independent, resumable and
skip-by-default, so folding can run overnight while sequence metrics run on a
laptop, and a stage that dies can be resubmitted without redoing the rest.

Keeping the iteration here means a new stage is one function plus a main, and
every stage selects conditions the same way.
"""
import argparse
import glob
import json
import os

from protein_conditioning import paths


def add_selection_arguments(parser):
    parser.add_argument("--experiment", nargs="*", default=[],
                        help="experiment1 experiment2 experiment3 "
                             "experiment3_high experiment4 pilot")
    parser.add_argument("--conditions", nargs="*", default=[],
                        help="explicit condition ids")
    parser.add_argument("--force", action="store_true",
                        help="rescore conditions that already have output")
    return parser


def selected_generated(args):
    """Paths of the generated files this invocation should score."""
    out = []
    for p in sorted(glob.glob(os.path.join(paths.GENERATED, "*.json"))):
        cid = os.path.basename(p)[:-5]
        if args.conditions and cid not in args.conditions:
            continue
        if args.experiment and not any(
                cid.startswith(e + "_") for e in args.experiment):
            continue
        out.append((cid, p))
    return out


def stage_fingerprint(gen, args, extra=None):
    """What this stage's output depends on: its input AND its own settings.

    Using the generation fingerprint alone was not enough. Fold with
    `--seeds 0`, then fold again with `--seeds 0 1`: the generated sequences
    have not changed, so the stage skips, and the second run silently keeps
    half the structures it was asked for. Anything that changes what a stage
    computes has to be in here.
    """
    import hashlib
    skip = {"force", "experiment", "conditions"}
    # Hash the SEQUENCES, not only the configuration that produced them.
    # A generation fingerprint says the settings match; the sequences are
    # what a scoring stage actually consumes, and hashing them directly
    # removes any way for the two to disagree. It costs a few milliseconds.
    h = hashlib.sha256()
    for c in gen.get("cells", []):
        h.update(("%s|%s|%s" % (c.get("reference_id"), c.get("seed"),
                                c.get("sequence"))).encode())
    payload = json.dumps(dict(
        source=gen.get("fingerprint"),
        sequences=h.hexdigest()[:16],
        args={k: v for k, v in sorted(vars(args).items()) if k not in skip},
        extra=extra or {},
    ), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def run_stage(stage, args, score_fn, note="", extra=None):
    """Apply score_fn to every selected condition and write its stage file.

    score_fn(generated_dict, condition_id) -> dict to be stored.

    SKIPPING IS BY FINGERPRINT, NOT BY FILENAME. This is the dangerous one:
    generate 50 sequences, fold them, then change a threshold and regenerate.
    The sequences change; the folded file still exists; a filename check
    skips it; and structural metrics from the OLD sequences are reported
    against the new ones. Nothing about that failure looks wrong in any
    output. Each stage file therefore records the fingerprint of the
    generated file it scored, and a stage reruns whenever that fingerprint
    has moved.
    """
    todo = selected_generated(args)
    if not todo:
        raise SystemExit("no generated files matched. Generate first, or "
                         "widen --experiment / --conditions.")
    print("stage %s: %d condition(s)%s" % (stage, len(todo),
                                           (" " + note) if note else ""))
    for cid, path in todo:
        out_path = paths.stage_file(stage, cid)
        gen = json.load(open(path))
        want = stage_fingerprint(gen, args, extra)
        if not gen.get("complete", True) or gen.get("valid") is False:
            print("  %-62s SKIP (generation incomplete or invalid)" % cid)
            continue
        if os.path.exists(out_path) and not args.force:
            try:
                have = json.load(open(out_path)).get("stage_fingerprint")
            except Exception:                            # noqa: BLE001
                have = None
            if have == want and want is not None:
                print("  %-62s SKIP (same sequences)" % cid)
                continue
            print("  %-62s RESCORE (inputs or settings changed: %s -> %s)"
                  % (cid, have, want))
        result = score_fn(gen, cid)
        result["condition_id"] = cid
        result["stage"] = stage
        result["stage_fingerprint"] = want
        result["source_fingerprint"] = gen.get("fingerprint")
        json.dump(result, open(out_path, "w"))
        print("  %-62s ok" % cid)
    print("done -> %s" % os.path.join("results", stage))


def subset_by_seed(cells, seeds):
    """Keep only the named sampling seeds. The ONE way any stage subsets.

    Expensive stages cannot score every sequence, so they score a subset. The
    subset must be chosen by SEED IDENTIFIER and never by position in the
    file, because cells are written in reference order and then seed order:
    taking "the first 10" would take two references five times each and throw
    away the other eight, which defeats the point of a ten-protein panel.
    Selecting by seed keeps all ten references and drops only repeats.

    Pass the same seed ids to every stage and every condition, and choose them
    before looking at any generated sequence. Scoring the promising sequences,
    or a different subset per condition, makes conditions incomparable.
    """
    if not seeds:
        return cells
    keep = {int(s) for s in seeds}
    return [c for c in cells if int(c["seed"]) in keep]


def add_seed_argument(parser, default=(), help_extra=""):
    parser.add_argument(
        "--seeds", type=int, nargs="*", default=list(default),
        help="score only these seed ids, the same ones in every condition. "
             "Empty scores all five. Choose before inspecting any generated "
             "sequence. " + help_extra)
    return parser


def parser(description):
    p = argparse.ArgumentParser(description=description)
    return add_selection_arguments(p)
