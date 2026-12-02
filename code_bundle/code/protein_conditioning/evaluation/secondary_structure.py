"""Secondary structure from CA coordinates, and whether it can be trusted.

WHY NOT DSSP. A hand-written chemical pattern has no source protein, so
Ref-TM -- the endpoint that carries Rounds 6 and 7 -- does not exist for it.
The question a designed pattern can answer is different and more direct: did
the model build the structure the pattern ASKED FOR? That needs a secondary
structure assignment, and this environment has no DSSP binary and no
`biotite`, `freesasa`, `mdtraj` or Biopython. Rather than install a stack to
read one number per residue, the assignment below uses CA geometry alone,
which ESMFold already hands back in `ESMFoldScorer.fold(...)["ca"]`.

THE THRESHOLDS ARE IDEAL GEOMETRY, NOT A CITATION. An alpha helix rises
1.5 A per residue at 100 degrees, which puts CA(i)-CA(i+2) near 5.4 A,
CA(i)-CA(i+3) near 5.1 A and CA(i)-CA(i+4) near 6.2 A; an extended strand
rises about 3.3 A per residue, giving 6.7, 10.0 and 13.2 A. The windows below
are those values with tolerance. This is the same family of rule as P-SEA
(Labesse et al. 1997), but the numbers are not quoted from it -- they are
derived here, so they have to be validated here.

AND THEY ARE. `--validate` runs the assignment over the 128 CATH S35 crystal
structures already on disk and asks whether it recovers each domain's CATH
class, which is an independent label this project did not produce. A helix
fraction that separates mainly-alpha from mainly-beta domains on real
structures is good enough to say whether a generated structure is helical.
If that separation fails, nothing downstream of this file should be believed.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from protein_conditioning.evaluation.reference_tm import read_pdb_ca

# ideal CA-CA distances, in angstroms, with tolerance
HELIX = {2: (5.0, 6.1), 3: (4.4, 6.1), 4: (5.2, 7.4)}
STRAND = {2: (6.2, 7.4), 3: (9.0, 10.8), 4: (11.5, 13.6)}
MIN_RUN = 3          # isolated hits are noise; a real element spans >= 3


def _dists(ca, k):
    d = ca[k:] - ca[:-k]
    return np.sqrt((d ** 2).sum(-1))


def assign_sse(ca):
    """-> per-residue array of 'H', 'E' or 'C' for an (n,3) CA trace.

    A position is a candidate for an element when the i..i+4 window matches
    all three distance criteria; the whole window is then marked, which is
    what makes a 5-residue helix register as 5 helical residues rather than
    one. Runs shorter than MIN_RUN are erased afterwards.
    """
    ca = np.asarray(ca, dtype=float)
    n = len(ca)
    lab = np.full(n, "C", dtype="<U1")
    if n < 6:
        return lab
    d = {k: _dists(ca, k) for k in (2, 3, 4)}
    for i in range(n - 4):
        ok_h = all(HELIX[k][0] <= d[k][i] <= HELIX[k][1] for k in (2, 3, 4))
        ok_e = all(STRAND[k][0] <= d[k][i] <= STRAND[k][1] for k in (2, 3, 4))
        if ok_h and not ok_e:
            lab[i:i + 5] = "H"
        elif ok_e and not ok_h:
            # never overwrite a helix assignment with a strand one; helix
            # criteria are the tighter of the two and win ties
            seg = lab[i:i + 5]
            seg[seg == "C"] = "E"
            lab[i:i + 5] = seg
    # erase short runs
    out = lab.copy()
    i = 0
    while i < n:
        j = i
        while j < n and lab[j] == lab[i]:
            j += 1
        if lab[i] in "HE" and (j - i) < MIN_RUN:
            out[i:j] = "C"
        i = j
    return out


CONF = 70.0          # pLDDT above which a residue's conformation is believed


def sse_fractions(ca, plddt_res=None):
    """Secondary-structure fractions, and the confidence-weighted versions.

    WHY THE WEIGHTED ONES EXIST. The bare fractions SATURATE for a helical
    design intent and cannot carry a claim. Measured in Round 8: a
    coiled-coil pattern gives 0.987 helix, its composition-matched scramble
    gives 0.896, and the scramble's mean pLDDT is 57.8 against the designed
    arm's 85.4. ESMFold's low-confidence fallback conformation for an
    aliphatic-plus-charged sequence with no turn-formers IS a helix, so
    helical geometry is assigned whether or not the model believes it, and
    the designed-minus-control contrast collapses to 0.09 at a resolvable
    effect of 0.07-0.10.

    `helix_conf` and `strand_conf` are the fraction of the WHOLE chain that
    is both assigned to that element and predicted with pLDDT > 70. That is
    the quantity a designer cares about -- how much of the chain is
    confidently in the requested conformation -- and it does not saturate,
    because the two arms differ in confidence even where they agree in
    geometry.
    """
    lab = assign_sse(ca)
    n = max(len(lab), 1)
    out = dict(helix=float((lab == "H").sum() / n),
               strand=float((lab == "E").sum() / n),
               coil=float((lab == "C").sum() / n))
    if plddt_res is not None:
        p = np.asarray(plddt_res, dtype=float)
        if p.size >= len(lab):
            p = p[:len(lab)]
            ok = p > CONF
            out["helix_conf"] = float(((lab == "H") & ok).sum() / n)
            out["strand_conf"] = float(((lab == "E") & ok).sum() / n)
            out["conf_frac"] = float(ok.sum() / n)
    return out


def intent_score(frac, intent):
    """The fraction of residues in the element the pattern asked for."""
    return frac["helix"] if intent == "helix" else frac["strand"]


# ------------------------------------------------------------------ validate
def cath_classes(path="data/cath_raw/cath-domain-list.txt"):
    """-> {domain id: class integer}. Column 2 is the CATH class."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.split()
            if len(p) >= 2:
                try:
                    out[p[0]] = int(p[1])
                except ValueError:
                    pass
    return out


CLASS_NAME = {1: "mainly alpha", 2: "mainly beta", 3: "alpha-beta",
              4: "few secondary structures"}


def validate(domains="data/cath_domains", out=None):
    idx = json.load(open(os.path.join(domains, "index.json")))
    cls = cath_classes()
    rows = []
    for dom in idx["domains"]:
        p = os.path.join(domains, "%s.pdb" % dom)
        if not dom or not os.path.exists(p):
            continue
        ca, _ = read_pdb_ca(p)
        if len(ca) < 30:
            continue
        f = sse_fractions(ca)
        rows.append(dict(domain=dom, cath_class=cls.get(dom), n=len(ca), **f))
    print("assigned %d crystal structures" % len(rows))
    byc = {}
    for r in rows:
        byc.setdefault(r["cath_class"], []).append(r)
    print("\n%-28s %5s  %6s  %6s  %6s" % ("CATH class", "n", "helix",
                                          "strand", "coil"))
    summary = {}
    for c in sorted(byc, key=lambda x: (x is None, x)):
        g = byc[c]
        h = float(np.mean([r["helix"] for r in g]))
        e = float(np.mean([r["strand"] for r in g]))
        co = float(np.mean([r["coil"] for r in g]))
        name = CLASS_NAME.get(c, str(c))
        print("%-28s %5d  %6.3f  %6.3f  %6.3f" % (name, len(g), h, e, co))
        summary[str(c)] = dict(name=name, n=len(g), helix=h, strand=e,
                               coil=co)
    a = byc.get(1, [])
    b = byc.get(2, [])
    verdict = None
    if a and b:
        ha = np.array([r["helix"] for r in a])
        hb = np.array([r["helix"] for r in b])
        ea = np.array([r["strand"] for r in a])
        eb = np.array([r["strand"] for r in b])
        # does helix fraction separate the two classes, and strand the other way
        sep_h = ha.mean() - hb.mean()
        sep_e = eb.mean() - ea.mean()
        # a rank test without scipy: AUC via the Mann-Whitney statistic
        def auc(x, y):
            return float(sum((xi > yj) + 0.5 * (xi == yj)
                             for xi in x for yj in y) / (len(x) * len(y)))
        verdict = dict(helix_alpha_minus_beta=float(sep_h),
                       strand_beta_minus_alpha=float(sep_e),
                       auc_helix_alpha_over_beta=auc(ha, hb),
                       auc_strand_beta_over_alpha=auc(eb, ea))
        print("\nhelix fraction, mainly-alpha minus mainly-beta: %+.3f "
              "(AUC %.3f)" % (sep_h, verdict["auc_helix_alpha_over_beta"]))
        print("strand fraction, mainly-beta minus mainly-alpha: %+.3f "
              "(AUC %.3f)" % (sep_e, verdict["auc_strand_beta_over_alpha"]))
        good = (verdict["auc_helix_alpha_over_beta"] > 0.85 and
                verdict["auc_strand_beta_over_alpha"] > 0.85)
        print("\n%s" % ("USABLE: the assignment recovers CATH class on real "
                        "structures." if good else
                        "NOT USABLE: the assignment does not separate the "
                        "classes. Do not use it downstream."))
        verdict["usable"] = bool(good)
    if out:
        json.dump(dict(rows=rows, by_class=summary, verdict=verdict),
                  open(out, "w"), indent=1)
        print("WROTE %s" % out)
    return verdict


# --------------------------------------------------------------------- score
def score_cells(gen, out, batch=8, cells=None):
    """Fold each cell's sequences and report the realised SSE fractions."""
    from protein_conditioning.metrics import ESMFoldScorer
    from protein_conditioning.preparation.designed_patterns import INTENT

    d = json.load(open(gen))
    want = set(cells) if cells else None
    scorer = ESMFoldScorer()
    res = {"gen": gen, "cells": []}
    for c in d["cells"]:
        if want and c["selector"] not in want:
            continue
        seqs = c.get("seqs") or []
        if not seqs:
            continue
        per = []
        for b0 in range(0, len(seqs), batch):
            chunk = seqs[b0:b0 + batch]
            f = scorer.fold(chunk, batch_size=len(chunk))
            pres = f.get("plddt_res") or [None] * len(f["ca"])
            for ca, pr in zip(f["ca"], pres):
                per.append(sse_fractions(ca, pr))
        rule = c.get("rule")
        intent = INTENT.get(rule) if rule else None
        hel = np.array([p["helix"] for p in per])
        strd = np.array([p["strand"] for p in per])
        helc = np.array([p.get("helix_conf", np.nan) for p in per])
        strdc = np.array([p.get("strand_conf", np.nan) for p in per])
        row = dict(selector=c["selector"], rule=rule, kind=c.get("kind"),
                   intent=intent, n=len(per),
                   helix_mean=float(hel.mean()), strand_mean=float(strd.mean()),
                   helix=hel.tolist(), strand=strd.tolist(),
                   helix_conf=helc.tolist(), strand_conf=strdc.tolist(),
                   helix_conf_mean=float(np.nanmean(helc)),
                   strand_conf_mean=float(np.nanmean(strdc)),
                   conf_frac_mean=float(np.nanmean(
                       [p.get("conf_frac", np.nan) for p in per])),
                   variant_of=c.get("variant_of"))
        if intent:
            got = hel if intent == "helix" else strd
            gotc = helc if intent == "helix" else strdc
            row["intent_mean"] = float(got.mean())
            row["intent_conf_mean"] = float(np.nanmean(gotc))
        res["cells"].append(row)
        print("  %-28s n=%3d helix %.3f strand %.3f  conf %.3f%s"
              % (c["selector"], len(per), hel.mean(), strd.mean(),
                 row["conf_frac_mean"],
                 ("  intent(%s) %.3f  CONFIDENT %.3f"
                  % (intent, row["intent_mean"], row["intent_conf_mean"]))
                 if intent else ""), flush=True)
        # Written after every cell, not once at the end. Each cell folds 96
        # sequences and takes minutes, so losing finished cells to a later
        # failure costs far more than the rewrite -- the same lesson
        # conditioning/experiments/reference_tm.py records in its own loop.
        json.dump(res, open(out, "w"))
    json.dump(res, open(out, "w"))
    print("WROTE %s" % out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--domains", default="data/cath_domains")
    ap.add_argument("--gen", default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--cells", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.validate:
        validate(a.domains, a.out)
    if a.gen:
        score_cells(a.gen, a.out, a.batch,
                    [c.strip() for c in a.cells.split(",")] if a.cells
                    else None)


if __name__ == "__main__":
    main()
