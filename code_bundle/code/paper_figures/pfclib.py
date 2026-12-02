"""Shared loading, statistics and style for the paper figures.

Reads only files written by the repository's own stages. Nothing here
regenerates a sequence or a structure: if a number is not already on disk it
is reported missing rather than recomputed a second way.

Scoring provenance. Every TM-score used here comes from the v3 rescoring pass
(`protein_conditioning.rerun.native_fold --rescore-original` for the original
MDM panel, and the same scorer's own output for the new DPLM cells), so all
conditions share one full-length reference-normalised TM-align and one
deterministic permuted-reference pairing. The original project's TM numbers
cropped the permuted pairs and are NOT mixed in.

Uncertainty. Intervals are percentile bootstrap over the TEN REFERENCE
PROTEINS, resampling proteins and not structures, because seeds within a
protein are not independent samples of the question Pranam asked. A
per-protein mean is formed first, then the protein means are resampled.
"""
import json
import os
import numpy as np

# ---------------------------------------------------------------- style

# Categorical slots 1-3 of the validated default palette. These three clear
# the all-pairs CVD and normal-vision floors in light mode, which is the gate
# that matters for scatter and small multiples. Both non-blue slots sit below
# 3:1 against white, so every series also carries a distinct marker and a
# direct text label, and each figure ships its own data table (the relief
# rule). Controls are deliberately NOT a fourth hue: they are neutral grey,
# because a control is a reference level, not another identity.
# Three models now share these axes, so the three hues are slots 1-3 and
# nothing else: those three are the only subset of the palette that clears the
# ALL-PAIRS colour-vision floors, which is the pairlist that applies to dot
# plots and small multiples (worst pair CVD dE 12.6, normal-vision 23.0).
# Slot 4 (yellow) would fail against orange, so DPLM's two samplers share
# ORANGE and are separated by marker instead: colour carries the MODEL
# throughout, and no fourth hue is invented.
BLUE = "#257de0"     # our model, trained from scratch (MDM, 38 M)
ORANGE = "#f47230"   # DPLM-150M baseline, run through our sampler
AQUA = "#00b894"     # our model over a FROZEN ESM-2-150M identity channel
GREY = "#666666"     # reference levels: permuted / shuffled / background, and
                     # DPLM under its own sampler, which reports no NFE and is
                     # therefore a decoding reference rather than an arm
GRID = "#d8d8d8"
INK = "#191919"
INK2 = "#666666"

RC = {
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 6,
    "axes.titlesize": 7,
    "axes.labelsize": 6.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelcolor": INK,
    "axes.edgecolor": INK2,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.9,
    "xtick.labelsize": 5.5,
    "ytick.labelsize": 5.5,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.fontsize": 5.5,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.borderpad": 0.2,
    "legend.labelspacing": 0.3,
    "lines.linewidth": 1.1,
    "lines.markersize": 3.4,
    "lines.markeredgewidth": 0.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(RC)
    return plt


def violin(ax, x, rows, key, color, width=0.34, label=None):
    """One VERTICAL violin at x, with the mean and its interval on top.

    The two carry different things and the figure needs both. The violin body
    is the distribution over the fifty INDIVIDUAL STRUCTURES, which is what a
    reader wants to see instead of a bare dot. The black rule through it is the
    mean with the 95 % bootstrap interval over the TEN PROTEINS, which is the
    uncertainty this study reports, because seeds within a protein are
    repeated draws from one conditioning problem rather than independent
    samples. The violin is therefore wider than the interval nearly always,
    and that is correct, not a contradiction.

    Returns the summary dict so the caller can still write its table.
    """
    import numpy as np
    s = summarise(rows, key)
    v = np.asarray([r.get(key, r.get("value")) for r in rows
                    if r.get(key, r.get("value")) is not None], dtype=float)
    v = v[np.isfinite(v)]
    if v.size >= 2 and np.ptp(v) > 0:
        parts = ax.violinplot([v], positions=[x], widths=width,
                              showextrema=False, showmeans=False,
                              showmedians=False)
        for b in parts["bodies"]:
            b.set_facecolor(color)
            b.set_edgecolor(color)
            b.set_alpha(0.28)
            b.set_linewidth(0.5)
    ax.plot([x, x], [s["lo"], s["hi"]], color=color, lw=1.1, solid_capstyle="butt",
            zorder=4)
    ax.plot([x], [s["mean"]], marker="_", ms=7.0, color=color, mew=1.4,
            zorder=5, label=label)
    return s


def panel_tag(ax, letter, dx=-0.085, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", color=INK, va="top", ha="left")


# ---------------------------------------------------------------- paths

class Tree:
    """Where each stage's output lives, for one results root."""

    def __init__(self, repo, results="results", rerun="rerun_v3_5seed",
                 prep="results"):
        self.repo = repo
        self.results = os.path.join(repo, results)
        self.rerun = os.path.join(self.results, rerun)
        self.final = os.path.join(self.rerun, "final")
        # PFC_RESULTS redirects the stage directories but NOT preparation: all
        # backbones condition on one set of references and one set of frozen
        # masks, so a second tree still reads the first tree's preparation.
        self.prep = os.path.join(repo, prep)

    def rescored(self, cid):
        return os.path.join(self.final, "rescored_original", cid + ".json")

    def folded_new(self, tag):
        return os.path.join(self.final, "folded", tag + ".json")

    def generated_old(self, cid):
        return os.path.join(self.results, "generated", cid + ".json")

    def generated_new(self, tag):
        return os.path.join(self.final, "generated", tag + ".json")

    def seqmetrics(self, cid):
        return os.path.join(self.results, "sequence_metrics", cid + ".json")

    @property
    def references(self):
        return os.path.join(self.prep, "preparation", "references.json")

    @property
    def native(self):
        return os.path.join(self.final, "native.json")


def read(path):
    with open(path) as fh:
        return json.load(fh)


def maybe(path):
    return read(path) if os.path.exists(path) else None


def cell_list(doc):
    """Stage files are either {"cells": [...]} or a bare list of cells.

    The folded and rescored outputs use the bare list; the generated files
    use the wrapper. Accepting both here keeps every caller from guessing.
    """
    if isinstance(doc, list):
        return doc
    return doc.get("cells", [])


# ---------------------------------------------------------------- loading

def structures(tree, name, new):
    """Per-structure rows for one condition: reference, seed, TM, pLDDT.

    `new` picks the v3-native file layout (DPLM arms and the 70 % cell) over
    the rescored original panel. Both carry the same field names because the
    rescoring pass wrote them with the same scorer.
    """
    path = tree.folded_new(name) if new else tree.rescored(name)
    doc = maybe(path)
    if doc is None:
        return []
    out = []
    for c in cell_list(doc):
        if c.get("kind") not in (None, "generated"):
            continue          # native-sequence controls live in native.json
        if c.get("reference_tm") is None:
            continue
        out.append(dict(reference_id=c["reference_id"], seed=int(c["seed"]),
                        tm=float(c["reference_tm"]),
                        plddt=float(c["plddt"]),
                        permuted_tm=(None if c.get("permuted_tm") is None
                                     else float(c["permuted_tm"]))))
    return out


def budgets(tree, name, new):
    """Per-structure compute: total NFE and seconds, plus firing fraction."""
    doc = maybe(tree.generated_new(name) if new else tree.generated_old(name))
    if doc is None:
        return []
    out = []
    for c in cell_list(doc):
        b = c.get("budget") or {}
        s = c.get("summary") or {}
        out.append(dict(reference_id=c["reference_id"], seed=int(c["seed"]),
                        nfe=b.get("total_nfe"),
                        requested=(b.get("requested_iterations")
                                   or s.get("steps_requested")),
                        seconds=b.get("seconds_total"),
                        firing=s.get("firing_fraction"),
                        group=s.get("mean_group_size"),
                        constraint=c.get("constraint_satisfaction")))
    return out


def sequences(tree, name, new):
    """Per-structure generated sequence, for identity and diversity."""
    doc = maybe(tree.generated_new(name) if new else tree.generated_old(name))
    if doc is None:
        return []
    return [dict(reference_id=c["reference_id"], seed=int(c["seed"]),
                 sequence=c["sequence"]) for c in cell_list(doc)]


def reference_sequences(tree):
    doc = read(tree.references)
    return {r["reference_id"]: r for r in doc["references"]}


# ------------------------------------------------- identity / diversity

def identity(a, b):
    n = min(len(a), len(b))
    if not n:
        return float("nan")
    return sum(x == y for x, y in zip(a[:n], b[:n])) / n


def identity_rows(tree, name, new, refs):
    """Identity to the reference protein, computed the same way for both
    models rather than taken from two different stages' aggregates."""
    rows = []
    for s in sequences(tree, name, new):
        ref = refs.get(s["reference_id"])
        if ref is None:
            continue
        rows.append(dict(reference_id=s["reference_id"], seed=s["seed"],
                         value=identity(s["sequence"], ref["sequence"])))
    return rows


def diversity_rows(tree, name, new):
    """Within-reference diversity: mean pairwise difference across seeds.

    One value per reference, not per structure, because diversity is a
    property of the set of samples drawn for that protein.
    """
    by_ref = {}
    for s in sequences(tree, name, new):
        by_ref.setdefault(s["reference_id"], []).append(s["sequence"])
    rows = []
    for rid, seqs in by_ref.items():
        if len(seqs) < 2:
            continue
        d = [1.0 - identity(seqs[i], seqs[j])
             for i in range(len(seqs)) for j in range(i + 1, len(seqs))]
        rows.append(dict(reference_id=rid, seed=None,
                         value=float(np.mean(d))))
    return rows


# ---------------------------------------------------------------- stats

def per_reference(rows, key):
    """Collapse structures to one mean per reference protein."""
    acc = {}
    for r in rows:
        v = r.get(key) if key in r else r.get("value")
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        acc.setdefault(r["reference_id"], []).append(float(v))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def boot(values, reps=10000, seed=0):
    """Percentile bootstrap over reference proteins. Returns mean, lo, hi."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)],
                   dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    if v.size == 1:
        return float(v[0]), float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, v.size, size=(reps, v.size))
    means = v[draws].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), \
        float(np.percentile(means, 97.5))


def summarise(rows, key="tm"):
    """mean, CI and n for one condition, with the per-protein means kept."""
    pr = per_reference(rows, key)
    m, lo, hi = boot(list(pr.values()))
    return dict(mean=m, lo=lo, hi=hi, n_refs=len(pr),
                n_structures=len([r for r in rows
                                  if r.get(key, r.get("value")) is not None]),
                per_reference=pr)


def paired(rows_a, rows_b, key="tm", reps=10000, seed=0):
    """Paired difference a - b over the shared references, bootstrapped.

    Pairing is by reference protein on the intersection, and the count of
    references dropped from either side is returned rather than hidden.
    """
    pa, pb = per_reference(rows_a, key), per_reference(rows_b, key)
    shared = sorted(set(pa) & set(pb))
    d = np.asarray([pa[k] - pb[k] for k in shared], dtype=float)
    if d.size == 0:
        return dict(delta=float("nan"), lo=float("nan"), hi=float("nan"),
                    n_refs=0, only_a=len(pa), only_b=len(pb))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, d.size, size=(reps, d.size))
    means = d[draws].mean(axis=1)
    return dict(delta=float(d.mean()),
                lo=float(np.percentile(means, 2.5)),
                hi=float(np.percentile(means, 97.5)),
                n_refs=d.size,
                only_a=len(set(pa) - set(pb)),
                only_b=len(set(pb) - set(pa)))


# ---------------------------------------------------------------- tables

def write_table(path, header, rows):
    """Every figure ships the numbers it draws, as a tab-separated table."""
    with open(path, "w") as fh:
        fh.write("\t".join(header) + "\n")
        for r in rows:
            fh.write("\t".join("" if x is None else
                               (f"{x:.6g}" if isinstance(x, float) else str(x))
                               for x in r) + "\n")


def fmt_ci(m, lo, hi, nd=3):
    return f"{m:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"
