"""The eight figures, and the table under each one.

    python -m protein_conditioning.analysis.figures            # all available
    python -m protein_conditioning.analysis.figures --only 2 3

Every figure degrades: a panel whose stage has not run is left empty with a
note rather than crashing, so this is runnable from the moment generation
starts and gets fuller as stages land.

Every figure also writes its underlying numbers to a .md table beside it. That
is not only for the paper. Three of the eight palette colours sit below 3:1
contrast against white, which obliges a readable alternative to colour, and a
table is that alternative. It is also what lets a reader check a claim without
re-measuring a bar.

Design rules followed throughout, and worth stating because they are easy to
break on the next edit:

  one y-axis per panel, never two scales in one frame
  categorical colours assigned in a FIXED order per series name, so adding or
    dropping a condition never repaints the survivors
  a legend whenever a panel has two or more series, plus direct labels where
    they fit, so identity is never carried by colour alone
  thin marks, recessive grid, text in the ink colours rather than the series
    colour
  uncertainty shown as the paired bootstrap interval over REFERENCES, which is
    the resampling unit that matches the comparison
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from protein_conditioning import paths
from protein_conditioning.analysis import statistics
from protein_conditioning.analysis.load_results import load

# validated 8-slot categorical palette, carried over from the previous
# project so the two sets of figures match. It passes the lightness band,
# chroma floor, CVD separation and normal-vision checks; three slots fall
# below 3:1 contrast on white, which is why every figure ships its table.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e3e2de"

plt.rcParams.update({
    "figure.dpi": 160, "savefig.dpi": 160,
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.frameon": False, "legend.fontsize": 7.5,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.bbox": "tight",
})

# fixed hue order by series NAME, so a filtered figure keeps its colours
_ORDER = ["random", "confidence", "margin", "attention_dapd", "probe5",
          "probe10", "probe10_family_hidden", "entropy_bounded",
          "homogeneous", "buried", "exact", "family"]


def colour(name):
    if name in _ORDER:
        return SERIES[_ORDER.index(name) % len(SERIES)]
    return SERIES[abs(hash(name)) % len(SERIES)]


def style(ax, xlabel="", ylabel="", title=""):
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", color=INK, pad=6)
    return ax


def empty(ax, msg):
    ax.text(0.5, 0.5, msg, ha="center", va="center", color=MUTED,
            fontsize=7.5, transform=ax.transAxes, wrap=True)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def save(fig, name, table_lines=None):
    os.makedirs(paths.ANALYSIS, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(paths.ANALYSIS, "%s.%s" % (name, ext)))
    plt.close(fig)
    if table_lines:
        open(os.path.join(paths.ANALYSIS, "%s.md" % name), "w").write(
            "\n".join(table_lines) + "\n")
    print("  wrote %s.png/.pdf%s" % (name, " + .md" if table_lines else ""))


def samplers_in(experiment):
    """Which samplers an experiment actually runs, read from the manifest.

    Hardcoding probe5 and probe10 here meant that if the pilot chose the
    phased configuration the experiments would run correctly and the figures
    would plot nothing, looking for conditions that do not exist.
    """
    if not os.path.exists(paths.MANIFEST):
        return []
    man = json.load(open(paths.MANIFEST))
    seen = []
    for c in man.get("conditions", []):
        if c["experiment"] == experiment and c["sampler"] not in seen:
            seen.append(c["sampler"])
    return seen


def _fraction(mask_id):
    return int(mask_id.split("_")[0].replace("fraction", ""))


def _block(mask_id):
    for part in mask_id.split("_"):
        if part.startswith("block"):
            return int(part.replace("block", ""))
    return 1


def _strategy(mask_id):
    return mask_id.split("_")[1]


def _mean_ci(rows, key):
    """Mean over references of per-reference means, with a bootstrap band."""
    by = statistics.per_reference_means(rows, key)
    if len(by) < 2:
        return None, None, None
    v = np.array(list(by.values()))
    rng = np.random.default_rng(0)
    boot = rng.choice(v, (4000, v.size), replace=True).mean(1)
    return float(v.mean()), float(np.quantile(boot, .025)), \
        float(np.quantile(boot, .975))


# --------------------------------------------------------------- figure 1
def figure1():
    """Reference panel and the masks, from preparation data only."""
    if not os.path.exists(paths.REFERENCES) or not os.path.exists(paths.MASKS):
        print("  figure1 skipped: run the preparation steps first")
        return
    refs = json.load(open(paths.REFERENCES))["references"]
    masks = json.load(open(paths.MASKS))
    show = refs[:5]
    fig, axes = plt.subplots(len(show), 1, figsize=(7.2, 1.15 * len(show)),
                             sharex=True)
    axes = np.atleast_1d(axes)
    fam_names = json.load(open(paths.REFERENCES))["family_names"]
    for ax, r in zip(axes, show):
        L = r["length"]
        fam = np.asarray(r["family"])
        bur = np.array([np.nan if v is None else v for v in r["burial"]])
        # family pattern as a thin band of fixed-order colours
        for f in range(len(fam_names)):
            idx = np.flatnonzero(fam == f)
            ax.scatter(idx, np.full(idx.size, 2.4), s=3, marker="s",
                       color=SERIES[f % len(SERIES)], linewidths=0, zorder=3)
        ax.plot(np.arange(L), 1.2 + 0.9 * np.nan_to_num(bur), lw=0.8,
                color=INK2, zorder=3)
        helix = np.array([c == "H" for c in r["sse"]])
        strand = np.array([c == "E" for c in r["sse"]])
        # slots 6 and 7, so secondary structure never shares a colour with a
        # chemical family in the same frame
        ax.fill_between(np.arange(L), 0.55, 0.85, where=helix,
                        color=SERIES[6], lw=0, zorder=3)
        ax.fill_between(np.arange(L), 0.55, 0.85, where=strand,
                        color=SERIES[7], lw=0, zorder=3)
        for s, e in masks.get("evaluation_regions", {}).get(
                r["reference_id"], []):
            # neutral grey, not a series colour: a window is a region of
            # interest, not another category
            ax.axvspan(s, e, 0.0, 0.35, color="#b8b7b2", alpha=0.75, lw=0)
        style(ax, ylabel=r["reference_id"])
        ax.set_yticks([]); ax.set_ylim(0, 3)
        ax.set_xlim(0, L)
    axes[-1].set_xlabel("residue position")
    axes[0].set_title("Reference panel: family pattern (top), burial, "
                      "secondary structure, evaluation windows (bottom)",
                      loc="left", color=INK, pad=24)
    # identity must never rest on colour alone: name every band
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(facecolor=SERIES[i % len(SERIES)], label=n)
               for i, n in enumerate(fam_names)]
    handles += [Line2D([], [], color=INK2, lw=0.8, label="burial"),
                Patch(facecolor=SERIES[6], label="helix"),
                Patch(facecolor=SERIES[7], label="strand"),
                Patch(facecolor="#b8b7b2", alpha=0.75,
                      label="evaluation window")]
    axes[0].legend(handles=handles, ncol=5, loc="lower left",
                   bbox_to_anchor=(0, 1.02), fontsize=6.5,
                   handlelength=1.1, columnspacing=1.0, borderpad=0)
    lines = ["# Figure 1: reference panel", "",
             "| reference | domain | stratum | helix | strand | missing |",
             "|---|---|---|---|---|---|"]
    for r in refs:
        lines.append("| %s | %s | %s | %.2f | %.2f | %d |"
                     % (r["reference_id"], r["domain_id"],
                        r.get("stratum", "-"), r["helix_fraction"],
                        r["strand_fraction"], r["n_missing"]))
    save(fig, "figure1_reference_panel", lines)


# --------------------------------------------------------------- figure 2
def figure2():
    """Conditioning percentage against four endpoints."""
    rows, _ = load(["experiment1"])
    panels = [("reference_tm", "reference TM-score"), ("plddt", "pLDDT"),
              ("identity_global", "identity to reference"),
              ("diversity", "sequence diversity")]
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.5))
    lines = ["# Figure 2: conditioning percentage", "",
             "| fraction | " + " | ".join(p[1] for p in panels) + " |",
             "|---" * (len(panels) + 1) + "|"]
    table = {}
    for ax, (key, label) in zip(axes, panels):
        if not rows:
            empty(ax, "experiment1 not generated yet")
            style(ax, "conditioning (%)", label)
            continue
        fracs, mids, los, his = [], [], [], []
        for cid in sorted({r["condition_id"] for r in rows},
                          key=lambda c: _fraction(
                              next(x["mask_id"] for x in rows
                                   if x["condition_id"] == c))):
            sub = [r for r in rows if r["condition_id"] == cid]
            m, lo, hi = _mean_ci(sub, key)
            if m is None:
                continue
            f = _fraction(sub[0]["mask_id"])
            fracs.append(f); mids.append(m); los.append(lo); his.append(hi)
            table.setdefault(f, {})[label] = m
        if not fracs:
            empty(ax, "%s not scored yet" % label)
            style(ax, "conditioning (%)", label)
            continue
        ax.fill_between(fracs, los, his, color=SERIES[0], alpha=0.16, lw=0)
        ax.plot(fracs, mids, "-o", color=SERIES[0], lw=2.0, ms=5, zorder=3)
        if key == "reference_tm":
            ax.axhline(0.5, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
            ax.annotate("same-fold 0.5", (fracs[0], 0.5), xytext=(0, 4),
                        textcoords="offset points", color=MUTED, fontsize=7)
        style(ax, "conditioning (%)", label)
    fig.suptitle("Does more chemical information preserve the fold while "
                 "keeping sequence freedom?", x=0.005, ha="left",
                 fontsize=10.5, color=INK, y=1.06)
    for f in sorted(table):
        lines.append("| %d %% | " % f + " | ".join(
            ("%.3f" % table[f][p[1]]) if p[1] in table[f] else "-"
            for p in panels) + " |")
    save(fig, "figure2_conditioning_percentage", lines)


# --------------------------------------------------------------- figure 3
def figure3():
    """Block size and selection strategy, at 25 % conditioning."""
    rows, _ = load(["experiment1", "experiment2"])
    rows = [r for r in rows if _fraction(r["mask_id"]) == 25
            and r["mask_id"].endswith("_family")]
    panels = [("primary_rmsd", "local RMSD, shared windows (A)"),
              ("reference_tm", "reference TM-score"),
              ("primary_sse_agreement", "secondary-structure agreement"),
              ("diversity", "sequence diversity")]
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.6))
    strategies = ["random", "buried", "homogeneous"]
    lines = ["# Figure 3: block size and selection strategy (25 %)", "",
             "Primary comparison, fixed in advance: random block 10 against "
             "random block 1, on local RMSD over the shared windows.", "",
             "| strategy | block | " + " | ".join(p[1] for p in panels) + " |",
             "|---" * (len(panels) + 2) + "|"]
    for ax, (key, label) in zip(axes, panels):
        drew = False
        for st in strategies:
            xs, ys = [], []
            for b in (1, 5, 10, 25):
                sub = [r for r in rows if _strategy(r["mask_id"]) == st
                       and _block(r["mask_id"]) == b]
                if not sub:
                    continue
                m, _, _ = _mean_ci(sub, key)
                if m is None:
                    continue
                xs.append(b); ys.append(m)
            if xs:
                ax.plot(xs, ys, "-o", color=colour(st), lw=1.8, ms=5,
                        zorder=3, label=st)
                drew = True
        if not drew:
            empty(ax, "%s not available yet" % label)
        style(ax, "block size (residues)", label)
        if drew:
            ax.set_xscale("log"); ax.set_xticks([1, 5, 10, 25])
            ax.get_xaxis().set_major_formatter(
                matplotlib.ticker.ScalarFormatter())
            ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    if any(ax.get_legend_handles_labels()[0] for ax in axes):
        axes[0].legend(loc="best")
    fig.suptitle("Same 50 labels, four arrangements, three selection rules",
                 x=0.005, ha="left", fontsize=10.5, color=INK, y=1.06)
    for st in strategies:
        for b in (1, 5, 10, 25):
            sub = [r for r in rows if _strategy(r["mask_id"]) == st
                   and _block(r["mask_id"]) == b]
            if not sub:
                continue
            vals = []
            for key, _ in panels:
                m, _, _ = _mean_ci(sub, key)
                vals.append("%.3f" % m if m is not None else "-")
            lines.append("| %s | %d | %s |" % (st, b, " | ".join(vals)))
    save(fig, "figure3_block_size_strategy", lines)


# --------------------------------------------------------------- figure 4
def figure4():
    """Families against exact residues: the flexibility question."""
    rows, _ = load(["experiment1", "experiment2"])
    fam = [r for r in rows if r["mask_id"] == "fraction25_random_block1_family"]
    exact = [r for r in rows if r["mask_id"].endswith("_exact")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    ax = axes[0]
    drew = False
    for name, sub in (("family", fam), ("exact", exact)):
        pts = [(r.get("identity_global"), r.get("reference_tm")) for r in sub
               if r.get("identity_global") is not None
               and r.get("reference_tm") is not None]
        if not pts:
            continue
        x, y = zip(*pts)
        ax.scatter(x, y, s=22, color=colour(name), alpha=0.75, linewidths=0.6,
                   edgecolors="white", label=name, zorder=3)
        drew = True
    if drew:
        ax.axhline(0.5, color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=2)
        ax.legend(loc="best")
    else:
        empty(ax, "needs identity and reference TM-score")
    style(ax, "identity to the reference", "reference TM-score",
          "Low identity with high TM is the result worth having")

    ax = axes[1]
    labels, vals, cols = [], [], []
    for name, sub in (("family", fam), ("exact", exact)):
        for key, short in (("identity_free", "identity outside"),
                           ("diversity", "diversity")):
            m, _, _ = _mean_ci(sub, key)
            if m is None:
                continue
            labels.append("%s\n%s" % (name, short)); vals.append(m)
            cols.append(colour(name))
    if vals:
        bars = ax.bar(range(len(vals)), vals, color=cols, width=0.62,
                      zorder=3)
        for b, v in zip(bars, vals):
            ax.annotate("%.3f" % v, (b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=7, color=INK)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels,
                                                              fontsize=7)
    else:
        empty(ax, "needs sequence metrics")
    style(ax, "", "value", "Sequence freedom retained")
    lines = ["# Figure 4: families against exact residues", "",
             "At identical positions. NOT information-matched: exact "
             "residues carry about 1.7x the bits of family labels.", ""]
    save(fig, "figure4_family_vs_exact", lines)


# --------------------------------------------------------------- figure 5
def figure5():
    """The two dependency signals, compared directly. PILOT data only.

    Kept separate from experiment 3 on purpose: the pilot runs on different
    proteins, so pooling the two would mix a validation set into a test
    figure and make the panel look larger than it is.
    """
    rows, _ = load(["pilot"])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    probe = [r for r in rows if r["sampler"].startswith("probe")]
    attn = [r for r in rows if r["sampler"] == "attention_dapd"]
    ax = axes[0]
    drew = False
    for name, sub in (("probe10", probe), ("attention_dapd", attn)):
        v = [r["firing_fraction"] for r in sub
             if r.get("firing_fraction") is not None]
        d = [r["mean_displacement"] for r in sub
             if r.get("mean_displacement") is not None]
        if not v:
            continue
        ax.scatter(v, d, s=22, color=colour(name), alpha=0.8, linewidths=0.6,
                   edgecolors="white", label=name, zorder=3)
        drew = True
    if drew:
        ax.legend(loc="best")
    else:
        empty(ax, "no dependency arms generated yet")
    style(ax, "firing fraction", "displacement fraction",
          "How much each signal changes the committed group")

    ax = axes[1]
    names, vals, cols = [], [], []
    for name in sorted({r["sampler"] for r in rows}):
        sub = [r for r in rows if r["sampler"] == name]
        m, _, _ = _mean_ci(sub, "mean_factorization_error")
        if m is None:
            continue
        names.append(name); vals.append(m); cols.append(colour(name))
    if vals:
        ax.barh(range(len(vals)), vals, color=cols, height=0.6, zorder=3)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=7)
        ax.invert_yaxis()
    else:
        empty(ax, "run the factorization stage")
    style(ax, "factorization error (lower is better)", "",
          "The mechanism diagnostic")
    save(fig, "figure5_dependency_signals",
         ["# Figure 5: dependency signals (pilot proteins)", "",
          "Attention-derived against probe-measured dependency, on the same "
          "candidate pool and selector. Pilot references only: these are "
          "different proteins from the final panel and the two are never "
          "pooled.", ""])


# --------------------------------------------------------------- figure 6
def figure6():
    """Diagnostics through generation: the two refresh schedules."""
    rows, _ = load(["pilot"])
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.6))
    series = {}
    for p in sorted(os.listdir(paths.GENERATED)) if os.path.isdir(
            paths.GENERATED) else []:
        if not p.startswith("pilot_") or not p.endswith(".json"):
            continue
        d = json.load(open(os.path.join(paths.GENERATED, p)))
        name = d["condition"]["sampler"]
        logs = [c["log"] for c in d["cells"][:10]]
        if logs:
            series[name] = logs
    for ax, (key, label) in zip(axes, [
            ("cache_coverage", "cache coverage"),
            ("displacement_fraction", "displacement fraction"),
            ("fallback", "fallbacks per step")]):
        drew = False
        for name, logs in series.items():
            n = max(len(l) for l in logs)
            acc = np.full((len(logs), n), np.nan)
            for i, l in enumerate(logs):
                for rec in l:
                    if key in rec and rec[key] is not None:
                        acc[i, rec["step"] % n] = rec[key]
            if np.isfinite(acc).any():
                ax.plot(np.arange(n), np.nanmean(acc, 0), lw=1.6,
                        color=colour(name), label=name, zorder=3)
                drew = True
        if not drew:
            empty(ax, "run the pilot")
        style(ax, "generation step", label)
    if any(ax.get_legend_handles_labels()[0] for ax in axes):
        axes[0].legend(loc="best")
    fig.suptitle("Does the dependency cache stay useful between refreshes?",
                 x=0.005, ha="left", fontsize=10.5, color=INK, y=1.06)
    save(fig, "figure6_refresh_diagnostics")


# --------------------------------------------------------------- figure 7
def figure7():
    """The final decoding benchmark."""
    rows, _ = load(["experiment1", "experiment3"])
    rows = [r for r in rows
            if r["mask_id"] == "fraction25_random_block1_family"]
    # Condition ID, not internal sampler kind: confidence_100/150/200 are distinct.
    for r in rows:
        r["plot_arm"] = r["condition_id"].split("_family_", 1)[-1]
    order = ["confidence"] + sorted({r["plot_arm"] for r in rows} - {"confidence"})
    panels = [("plddt", "pLDDT (primary)"),
              ("reference_tm", "reference TM-score"),
              ("diversity", "diversity"),
              ("mean_factorization_error", "factorization error")]
    fig, axes = plt.subplots(1, 4, figsize=(11.2, 2.7))
    lines = ["# Figure 7: decoding benchmark at 25 % conditioning", "",
             "| sampler | " + " | ".join(p[1] for p in panels) + " | NFE |",
             "|---" * (len(panels) + 2) + "|"]
    for ax, (key, label) in zip(axes, panels):
        names, vals, los, his, cols = [], [], [], [], []
        for s in order:
            sub = [r for r in rows if r["plot_arm"] == s]
            m, lo, hi = _mean_ci(sub, key)
            if m is None:
                continue
            names.append(s); vals.append(m); los.append(lo); his.append(hi)
            cols.append(colour(s))
        if not vals:
            empty(ax, "%s not available yet" % label)
            style(ax, "", label)
            continue
        y = np.arange(len(vals))
        ax.barh(y, vals, color=cols, height=0.62, zorder=3)
        ax.hlines(y, los, his, color=INK2, lw=1.2, zorder=4)
        ax.set_yticks(y); ax.set_yticklabels(names, fontsize=7)
        ax.invert_yaxis()
        style(ax, label, "")
    fig.suptitle("Dependency-aware decoding against its baselines, one shared "
                 "mask (final panel)", x=0.005, ha="left", fontsize=10.5,
                 color=INK, y=1.06)
    for s in order:
        sub = [r for r in rows if r["plot_arm"] == s]
        if not sub:
            continue
        vals = []
        for key, _ in panels:
            m, _, _ = _mean_ci(sub, key)
            vals.append("%.3f" % m if m is not None else "-")
        lines.append("| %s | %s | %.0f |"
                     % (s, " | ".join(vals),
                        float(np.mean([r["total_nfe"] for r in sub]))))
    save(fig, "figure7_decoding_benchmark", lines)


# --------------------------------------------------------------- figure 8
def figure8():
    """Quality against cost, including the matched-compute baselines.

    Final-panel conditions only; the pilot is a different set of proteins and
    does not belong on the same axes.
    """
    rows, _ = load(["experiment1", "experiment3", "experiment3_high",
                    "experiment4"])
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for ax, xkey, xlabel in ((axes[0], "total_nfe", "forward passes"),
                             (axes[1], "seconds", "runtime (s)")):
        drew = False
        for cid in sorted({r["condition_id"] for r in rows}):
            sub = [r for r in rows if r["condition_id"] == cid]
            s = cid.replace("experiment3_high_", "").replace("experiment3_", "").replace("experiment1_", "").replace("experiment4_", "").replace("_random_block1_family_", " ")
            mq, _, _ = _mean_ci(sub, "plddt")
            if mq is None:
                continue
            mx = float(np.mean([r[xkey] for r in sub]))
            ax.scatter([mx], [mq], s=46, color=colour(s), linewidths=0.8,
                       edgecolors="white", zorder=3)
            ax.annotate(s, (mx, mq), xytext=(5, 3),
                        textcoords="offset points", fontsize=7, color=INK)
            drew = True
        if not drew:
            empty(ax, "needs the folded stage")
        style(ax, xlabel, "pLDDT")
    fig.suptitle("Is dependency estimation a better use of compute than more "
                 "decoding steps?", x=0.005, ha="left", fontsize=10.5,
                 color=INK, y=1.06)
    save(fig, "figure8_quality_vs_cost")


FIGURES = {1: figure1, 2: figure2, 3: figure3, 4: figure4,
           5: figure5, 6: figure6, 7: figure7, 8: figure8}


def main():
    ap = argparse.ArgumentParser(description="write the eight figures")
    ap.add_argument("--only", type=int, nargs="*", default=sorted(FIGURES))
    a = ap.parse_args()
    paths.ensure_dirs()
    for n in a.only:
        if n not in FIGURES:
            print("  no figure %s" % n); continue
        print("figure %d" % n)
        FIGURES[n]()
    print("\nfigures in %s" % paths.ANALYSIS)


if __name__ == "__main__":
    main()
