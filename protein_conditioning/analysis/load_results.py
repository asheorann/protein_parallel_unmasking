"""Join every stage into one tidy table. One row per sequence.

Analysis modules should never open a stage file themselves. They call
`load()` and get a flat list of records, each carrying its condition, its
reference, its seed and every endpoint that has been computed so far, with
`None` where a stage has not run yet. That way an analysis written today still
runs when only generation has finished, and simply reports fewer columns.

Row keys:  (condition_id, reference_id, seed)
"""
import glob
import json
import os

from protein_conditioning import paths

STAGES = ("folded", "reference_tm", "sequence_metrics",
          "local_structure", "factorization")

# stage file -> which per-cell fields to lift into the row
FIELDS = {
    "folded": ("plddt", "ptm", "pae", "foldable"),
    "reference_tm": ("reference_tm", "reference_rmsd", "permuted_tm"),
    "sequence_metrics": ("constraint_satisfaction", "identity_global",
                         "identity_conditioned", "identity_free",
                         "pseudo_perplexity", "measured_bits"),
    "local_structure": ("primary_rmsd", "primary_sse_agreement",
                        "primary_plddt", "local_rmsd_shape",
                        "local_rmsd_placement", "global_rmsd",
                        "sse_agreement_conditioned", "sse_agreement_free",
                        "plddt_conditioned", "plddt_free"),
    "factorization": ("mean_factorization_error", "n_groups",
                      "mean_group_size"),
}

# Metrics that are properties of a REFERENCE under a condition, not of one
# sequence. Diversity is the spread across that reference's five seeds, so it
# cannot be a per-sequence column; it is attached to every row of that
# reference so analyses can read it, and `per_reference_means` collapses the
# duplicates back to one value per reference.
REFERENCE_LEVEL = {
    "sequence_metrics": ("diversity_global", "diversity_conditioned",
                         "diversity_free", "n_unique"),
}


def _key(cell):
    return (cell["reference_id"], int(cell["seed"]))


def load(experiments=None, conditions=None):
    """Tidy records, plus a per-condition summary of what is present.

    Every key of each sequence's `summary` and `budget` becomes a column, so
    a metric the sampler records is always reachable here without this file
    being edited.
    """
    rows, present, skipped, stale = {}, {}, {}, {}
    for p in sorted(glob.glob(os.path.join(paths.GENERATED, "*.json"))):
        cid = os.path.basename(p)[:-5]
        if conditions and cid not in conditions:
            continue
        if experiments and not any(cid.startswith(e + "_")
                                   for e in experiments):
            continue
        gen = json.load(open(p))
        cond = gen["condition"]
        # the scoring stages refuse to score stale or invalid generations;
        # the analysis has to refuse to READ them, or that protection is
        # bypassed at the last step
        if gen.get("valid") is False:
            skipped[cid] = "generation violated its constraints"
            continue
        if not gen.get("complete", True):
            skipped[cid] = "generation incomplete"
            continue
        present[cid] = dict(generated=True, mask_id=gen["mask_id"],
                            experiment=cond["experiment"],
                            sampler=cond["sampler"], role=cond.get("role"),
                            steps=gen.get("steps"))
        for c in gen["cells"]:
            # The sampler's summary and budget are lifted WHOLESALE rather
            # than through a hand-maintained field list. Twice now a metric
            # was computed, written to disk, and silently dropped here
            # because nobody updated a tuple: first the primary RMSD, then
            # decision coverage, which made the pilot reject every
            # configuration for want of a number that was sitting in the
            # file. A list that must be edited whenever a metric is added is
            # a list that will be out of date.
            row = dict(
                condition_id=cid, experiment=cond["experiment"],
                sampler=cond["sampler"], mask_id=gen["mask_id"],
                role=cond.get("role"), scope=cond.get("scope"),
                reference_id=c["reference_id"], seed=int(c["seed"]),
                sequence=c["sequence"],
                measured_bits=c.get("measured_bits"),
                conditioned_count=c.get("conditioned_count"),
                constraint_satisfaction=c.get("constraint_satisfaction"),
                family_compliance=c.get("family_compliance"),
            )
            for k, v in (c.get("summary") or {}).items():
                row.setdefault(k, v)
            for k, v in (c.get("budget") or {}).items():
                row.setdefault(k, v)
            # stable aliases the analyses and figures use
            row["total_nfe"] = row.get("total_nfe")
            row["generation_nfe"] = row.get("gen_nfe")
            row["seconds"] = row.get("seconds_total")
            rows[(cid, ) + _key(c)] = row

        for st in STAGES:
            f = paths.stage_file(st, cid)
            if not os.path.exists(f):
                present[cid][st] = False
                continue
            d = json.load(open(f))
            if (d.get("source_fingerprint") is not None
                    and gen.get("fingerprint") is not None
                    and d["source_fingerprint"] != gen["fingerprint"]):
                present[cid][st] = "stale"
                stale.setdefault(cid, []).append(st)
                continue
            present[cid][st] = True
            for c in d.get("cells", []):
                k = (cid, ) + _key(c)
                if k not in rows:
                    continue
                for field in FIELDS[st]:
                    if field in c and c[field] is not None:
                        rows[k][field] = c[field]
            # reference-level metrics, broadcast to that reference's rows
            for rid, vals in (d.get("per_reference_diversity") or {}).items():
                for k, row in rows.items():
                    if k[0] == cid and row["reference_id"] == rid:
                        for field in REFERENCE_LEVEL.get(st, ()):
                            if vals.get(field) is not None:
                                row[field] = vals[field]
                        if vals.get("diversity_global") is not None:
                            row["diversity"] = vals["diversity_global"]
    if skipped or stale:
        print("EXCLUDED from the analysis:")
        for cid, why in sorted(skipped.items()):
            print("  %-62s %s" % (cid, why))
        for cid, sts in sorted(stale.items()):
            print("  %-62s stale stage(s): %s" % (cid, ", ".join(sts)))
        print("  Rerun those stages, or use a clean results directory for "
              "the production run.")
    return list(rows.values()), present


def check_primary_endpoints(rows, manifest_path=None):
    """Are the named confirmatory endpoints actually present in the table?

    The loader silently dropping a field is how a primary endpoint goes
    missing without anybody noticing, so this is run by every analysis.
    """
    import json as _json
    manifest_path = manifest_path or paths.MANIFEST
    if not os.path.exists(manifest_path):
        return []
    man = _json.load(open(manifest_path))
    have = set()
    for r in rows:
        have |= {k for k, v in r.items() if v is not None}
    missing = []
    for c in man.get("primary_comparisons", []):
        if c["endpoint"] not in have:
            missing.append((c["name"], c["endpoint"]))
    return missing


def report_coverage(present):
    """Print what has been computed, so an analysis never pretends otherwise."""
    if not present:
        print("nothing generated yet.")
        return
    print("%-62s %4s %6s %7s %7s %6s" % ("condition", "gen", "folded",
                                         "ref-TM", "seq", "local"))
    for cid in sorted(present):
        p = present[cid]
        print("%-62s %4s %6s %7s %7s %6s"
              % (cid, "yes",
                 "yes" if p.get("folded") else "-",
                 "yes" if p.get("reference_tm") else "-",
                 "yes" if p.get("sequence_metrics") else "-",
                 "yes" if p.get("local_structure") else "-"))


def conditions_in(rows, experiment=None, sampler=None, mask_id=None):
    out = []
    for r in rows:
        if experiment and r["experiment"] != experiment:
            continue
        if sampler and r["sampler"] != sampler:
            continue
        if mask_id and r["mask_id"] != mask_id:
            continue
        if r["condition_id"] not in out:
            out.append(r["condition_id"])
    return sorted(out)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="what has been computed so far")
    ap.add_argument("--experiment", nargs="*", default=None)
    a = ap.parse_args()
    rows, present = load(a.experiment)
    report_coverage(present)
    print("\n%d sequences across %d conditions" % (len(rows), len(present)))


if __name__ == "__main__":
    main()
