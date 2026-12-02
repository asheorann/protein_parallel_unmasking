"""Paper figures for the partial family-conditioning study.

The figure set follows Pranam's guide (pranam_guide.docx) one panel group per
goal he named, and adds DPLM-150M as the external baseline:

  Figure 1  effect of partial conditioning            (his goal 1)
  Figure 2  does position selection matter, and how
            much freedom does a family constraint keep (his goal 2)
  Figure 3  dependency-aware decoding at matched
            compute, with the family-hidden ablation   (his goal 3)
  Figure 4  the focused evaluation panel he asked for  (his goal 4)
  Figure S1 why the dependency arm is reported as a
            negative: the pilot's tau sweep and the
            attention-vs-measured-dependency audit

Run:  ./venv2/bin/python make_figures.py --repo <repo> [--rerun rerun_v3_5seed]

Every panel draws from files the repository's own stages wrote, and each
figure writes a companion .tsv holding exactly the numbers plotted.
"""
import argparse
import json
import os

import numpy as np

import pfclib as L

# ------------------------------------------------------------ conditions

MDM = "experiment1_fraction%d_random_block1_family_confidence"
CURVE_MDM = [(0, MDM % 0, False), (10, MDM % 10, False), (25, MDM % 25, False),
             (50, MDM % 50, False), (70, "mdm_f70_confidence", True),
             (100, MDM % 100, False)]
CURVE_DPLM = [(0, "dplm_f0_confidence", True), (25, "dplm_f25_confidence", True),
              (70, "dplm_f70_confidence", True),
              (100, "dplm_f100_confidence", True)]

POSITIONS = [
    # colour carries the MODEL, marker carries the CONSTRAINT: grey is kept
    # for controls elsewhere in the set, so it is not reused as a third model.
    ("ours, random positions, family", MDM % 25, False, L.BLUE, "o"),
    ("ours, buried core, family",
     "experiment2_fraction25_buried_block1_family_confidence", False,
     L.BLUE, "o"),
    ("ours, random positions, exact residues",
     "experiment2_fraction25_random_block1_exact_confidence", False,
     L.BLUE, "D"),
    ("ours, buried core, exact residues",
     "experiment2_fraction25_buried_block1_exact_confidence", False,
     L.BLUE, "D"),
    ("DPLM-150M, random positions, family", "dplm_f25_confidence", True,
     L.ORANGE, "o"),
    ("DPLM-150M, random positions, exact residues", "dplm_f25_exact", True,
     L.ORANGE, "D"),
]

E3 = "experiment3_fraction25_random_block1_family_%s"
DECODING = [
    ("confidence (reference)", MDM % 25, False, "o"),
    ("random order", E3 % "random", False, "v"),
    ("margin", E3 % "margin", False, "^"),
    ("attention (DAPD)", E3 % "attention_dapd", False, "P"),
    ("dependency, 5 probes", E3 % "probe5", False, "s"),
    ("dependency, 10 probes", E3 % "probe10", False, "s"),
    ("dependency, 10 probes,\nfamily hidden", E3 % "probe10_family_hidden",
     False, "X"),
    ("confidence, 150 steps", E3 % "confidence_steps150", False, "o"),
    ("confidence, 200 steps", E3 % "confidence_steps200", False, "o"),
]
MATCHED = {"confidence (reference)", "confidence, 150 steps",
           "confidence, 200 steps"}


def load_curve(tree, spec, refs):
    """One row per conditioning fraction, for whichever model `spec` names."""
    out = []
    for frac, name, new in spec:
        rows = L.structures(tree, name, new)
        if not rows:
            continue
        s_tm = L.summarise(rows, "tm")
        s_pl = L.summarise(rows, "plddt")
        perm = L.summarise([r for r in rows if r["permuted_tm"] is not None],
                           "permuted_tm")
        bud = L.budgets(tree, name, new)
        ident = L.summarise(L.identity_rows(tree, name, new, refs), "value")
        div = L.summarise(L.diversity_rows(tree, name, new), "value")
        # at 0 % there is no constraint, so "satisfaction" is vacuous: the
        # original pipeline records 1.0 and the v3 path records nothing.
        # Reporting one as 1.0 and the other as missing would be an artefact
        # of which stage wrote the file, so neither is plotted.
        cons = ([] if frac == 0 else
                [b["constraint"] for b in bud if b["constraint"] is not None])
        nfe = [b["nfe"] for b in bud if b["nfe"] is not None]
        sec = [b["seconds"] for b in bud if b["seconds"] is not None]
        out.append(dict(fraction=frac, condition=name, tm=s_tm, plddt=s_pl,
                        permuted=perm, identity=ident, diversity=div,
                        constraint=(float(np.mean(cons)) if cons else None),
                        nfe=(float(np.mean(nfe)) if nfe else None),
                        seconds=(float(np.mean(sec)) if sec else None),
                        rows=rows))
    return out


def errbars(ax, xs, series, color, marker, label, ls="-", z=3):
    m = [s["mean"] for s in series]
    lo = [s["mean"] - s["lo"] for s in series]
    hi = [s["hi"] - s["mean"] for s in series]
    ax.errorbar(xs, m, yerr=[lo, hi], color=color, marker=marker, ls=ls,
                capsize=2.0, elinewidth=1.0, markeredgecolor="white",
                markeredgewidth=0.6, label=label, zorder=z, clip_on=False)


# ------------------------------------------------------------- figure 1

def figure1(tree, out, refs):
    plt = L.style()
    mdm = load_curve(tree, CURVE_MDM, refs)
    dplm = load_curve(tree, CURVE_DPLM, refs)
    native = L.structures(tree, "dplm_f0_native", True)
    shuffle = L.structures(tree, "dplm_f100_pattern_shuffle", True)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95))

    # --- panel A: structural similarity to the reference fold
    ax = axes[0]
    perm = [s for c in mdm for s in c["permuted"]["per_reference"].values()]
    pm, plo, phi = L.boot(perm)
    ax.axhspan(plo, phi, color=L.GREY, alpha=0.16, lw=0, zorder=0)
    ax.axhline(pm, color=L.GREY, lw=1.0, ls=(0, (4, 2)), zorder=1)
    # named in the legend rather than annotated: at this scale every free
    # patch of the panel already has a per-protein trace running through it
    from matplotlib.lines import Line2D
    control_handle = Line2D([], [], color=L.GREY, lw=1.0, ls=(0, (4, 2)),
                            label="unrelated-reference control")

    # faint per-protein traces: the spread Pranam asked to see
    xs = [c["fraction"] for c in mdm]
    for rid in sorted({r for c in mdm for r in c["tm"]["per_reference"]}):
        ys = [c["tm"]["per_reference"].get(rid) for c in mdm]
        if all(y is not None for y in ys):
            ax.plot(xs, ys, color=L.BLUE, alpha=0.16, lw=0.8, zorder=2)

    errbars(ax, xs, [c["tm"] for c in mdm], L.BLUE, "o",
            "ours (trained for this interface)")
    errbars(ax, [c["fraction"] for c in dplm], [c["tm"] for c in dplm],
            L.ORANGE, "s", "DPLM-150M (zero-shot)", ls=(0, (5, 2)))
    if shuffle:
        s = L.summarise(shuffle, "tm")
        ax.plot([100], [s["mean"]], marker="X", color=L.ORANGE, ms=7,
                markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        ax.annotate("DPLM, pattern shuffled\n(composition kept)",
                    xy=(100, s["mean"]), xytext=(52, s["mean"] - 0.055),
                    fontsize=6.8, color=L.ORANGE, ha="left",
                    arrowprops=dict(arrowstyle="-", color=L.ORANGE, lw=0.6))
    ax.set_xlabel("chemical-family positions supplied (%)")
    ax.set_ylabel("TM-score to the reference fold")
    ax.set_title("structural similarity to the reference", loc="left", pad=7)
    L.panel_tag(ax, "A")
    ax.set_xticks([0, 10, 25, 50, 70, 100])
    ax.set_xlim(-4, 104)
    ax.set_ylim(0.19, None)
    h, lab = ax.get_legend_handles_labels()
    trace = Line2D([], [], color=L.BLUE, lw=0.8, alpha=0.4,
                   label="ours, individual proteins")
    ax.legend(handles=h + [trace, control_handle],
              loc="upper left", bbox_to_anchor=(-0.01, 1.0))

    # --- panel B: predicted confidence
    ax = axes[1]
    errbars(ax, xs, [c["plddt"] for c in mdm], L.BLUE, "o", "ours")
    errbars(ax, [c["fraction"] for c in dplm], [c["plddt"] for c in dplm],
            L.ORANGE, "s", "DPLM-150M, our sampler", ls=(0, (5, 2)))
    if native:
        s = L.summarise(native, "plddt")
        ax.errorbar([0], [s["mean"]],
                    yerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]],
                    color=L.AQUA, marker="^", capsize=2.0, elinewidth=1.0,
                    markeredgecolor="white", markeredgewidth=0.6,
                    label="DPLM-150M, its own sampler", zorder=5)
    ax.set_xlabel("chemical-family positions supplied (%)")
    ax.set_ylabel("mean pLDDT")
    ax.set_title("predicted confidence", loc="left", pad=7)
    L.panel_tag(ax, "B")
    ax.set_xticks([0, 10, 25, 50, 70, 100])
    ax.set_xlim(-4, 104)
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.62))

    fig.tight_layout(w_pad=2.6)
    save(fig, out, "figure1_partial_conditioning")

    rows = []
    for tag, series in (("ours", mdm), ("dplm", dplm)):
        for c in series:
            rows.append([tag, c["fraction"], c["condition"],
                         c["tm"]["n_refs"], c["tm"]["n_structures"],
                         c["tm"]["mean"], c["tm"]["lo"], c["tm"]["hi"],
                         c["plddt"]["mean"], c["plddt"]["lo"],
                         c["plddt"]["hi"], c["permuted"]["mean"]])
    for tag, rws in (("dplm_native", native), ("dplm_pattern_shuffle", shuffle)):
        if rws:
            t, p = L.summarise(rws, "tm"), L.summarise(rws, "plddt")
            rows.append([tag, "", tag, t["n_refs"], t["n_structures"],
                         t["mean"], t["lo"], t["hi"], p["mean"], p["lo"],
                         p["hi"], L.summarise(
                             [r for r in rws if r["permuted_tm"] is not None],
                             "permuted_tm")["mean"]])
    L.write_table(os.path.join(out, "figure1_partial_conditioning.tsv"),
                  ["model", "fraction_pct", "condition", "n_proteins",
                   "n_structures", "tm_mean", "tm_lo95", "tm_hi95",
                   "plddt_mean", "plddt_lo95", "plddt_hi95",
                   "permuted_tm_mean"], rows)
    return mdm, dplm


# ------------------------------------------------------------- figure 2

def figure2(tree, out, refs):
    plt = L.style()
    data = []
    for label, name, new, color, marker in POSITIONS:
        rows = L.structures(tree, name, new)
        if not rows:
            continue
        data.append(dict(label=label, name=name, color=color, marker=marker,
                         tm=L.summarise(rows, "tm"),
                         ident=L.summarise(L.identity_rows(tree, name, new,
                                                           refs), "value"),
                         div=L.summarise(L.diversity_rows(tree, name, new),
                                         "value"),
                         rows=rows))

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95))
    ys = np.arange(len(data))[::-1]

    ax = axes[0]
    for y, d in zip(ys, data):
        s = d["tm"]
        ax.errorbar([s["mean"]], [y],
                    xerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]],
                    color=d["color"], marker=d["marker"], capsize=2.0,
                    elinewidth=1.0, markeredgecolor="white",
                    markeredgewidth=0.6, ls="none")
    ax.set_yticks(ys)
    ax.set_yticklabels([d["label"] for d in data], fontsize=7.2)
    ax.set_xlabel("TM-score to the reference fold")
    L.panel_tag(ax, "A", dx=-0.60, dy=1.10)
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    for y, d in zip(ys, data):
        s = d["ident"]
        ax.errorbar([s["mean"]], [y],
                    xerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]],
                    color=d["color"], marker=d["marker"], capsize=2.0,
                    elinewidth=1.0, markeredgecolor="white",
                    markeredgewidth=0.6, ls="none")
    ax.set_yticks(ys)
    ax.set_yticklabels([])
    ax.set_xlabel("identity to the reference sequence")
    L.panel_tag(ax, "B", dx=-0.06, dy=1.10)
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[
        Line2D([], [], color=L.BLUE, marker="o", ls="none", label="ours"),
        Line2D([], [], color=L.ORANGE, marker="o", ls="none",
               label="DPLM-150M"),
        Line2D([], [], color=L.INK2, marker="o", ls="none",
               label="family constraint"),
        Line2D([], [], color=L.INK2, marker="D", ls="none",
               label="exact residues")],
        loc="upper right", fontsize=6.8, ncol=1)

    fig.tight_layout(w_pad=1.0)
    save(fig, out, "figure2_position_and_exactness")

    L.write_table(
        os.path.join(out, "figure2_position_and_exactness.tsv"),
        ["arm", "condition", "n_proteins", "n_structures", "tm_mean",
         "tm_lo95", "tm_hi95", "identity_mean", "identity_lo95",
         "identity_hi95", "diversity_mean"],
        [[d["label"].replace("\n", " "), d["name"], d["tm"]["n_refs"],
          d["tm"]["n_structures"], d["tm"]["mean"], d["tm"]["lo"],
          d["tm"]["hi"], d["ident"]["mean"], d["ident"]["lo"],
          d["ident"]["hi"], d["div"]["mean"]] for d in data])
    return data


# ------------------------------------------------------------- figure 3

def figure3(tree, out):
    plt = L.style()
    data = []
    for label, name, new, marker in DECODING:
        rows = L.structures(tree, name, new)
        bud = L.budgets(tree, name, new)
        nfe = [b["nfe"] for b in bud if b["nfe"] is not None]
        sec = [b["seconds"] for b in bud if b["seconds"] is not None]
        if not rows or not nfe:
            continue
        data.append(dict(label=label, name=name, marker=marker,
                         nfe=float(np.mean(nfe)),
                         seconds=float(np.mean(sec)) if sec else None,
                         plddt=L.summarise(rows, "plddt"),
                         tm=L.summarise(rows, "tm"), rows=rows))
    base = next((d for d in data if d["label"] == "confidence (reference)"),
                None)
    dplm = L.structures(tree, "dplm_f25_confidence", True)

    # Arms are ordered by compute and drawn categorically: five of the nine
    # cost exactly 100 forward passes, so putting compute on a numeric x-axis
    # stacks five arms on one tick. Compute is carried in the tick label
    # instead, which is also where Pranam's "report runtime" lands.
    data.sort(key=lambda d: (d["nfe"], d["label"]))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True)
    ys = np.arange(len(data))[::-1]
    for ax, key, xlab, title, letter in (
            (axes[0], "plddt", "mean pLDDT", "predicted confidence", "A"),
            (axes[1], "tm", "TM-score to the reference fold",
             "structural similarity", "B")):
        if base is not None:
            ax.axvspan(base[key]["lo"], base[key]["hi"], color=L.BLUE,
                       alpha=0.10, lw=0, zorder=0)
            ax.axvline(base[key]["mean"], color=L.BLUE, lw=0.9,
                       ls=(0, (4, 2)), zorder=1, alpha=0.85)
        if dplm:
            sd = L.summarise(dplm, key)
            ax.axvline(sd["mean"], color=L.ORANGE, lw=1.1, ls=(0, (1, 1.6)),
                       zorder=1)
        for y, d in zip(ys, data):
            sv = d[key]
            matched = d["label"] in MATCHED
            ax.errorbar([sv["mean"]], [y],
                        xerr=[[sv["mean"] - sv["lo"]], [sv["hi"] - sv["mean"]]],
                        color=(L.GREY if matched else L.BLUE),
                        marker=d["marker"], capsize=2.0, elinewidth=1.0,
                        markeredgecolor="white", markeredgewidth=0.6,
                        ls="none", zorder=3)
        ax.set_xlabel(xlab)
        ax.set_title(title, loc="left", pad=7)
        L.panel_tag(ax, letter, dx=-0.09)
        ax.grid(axis="y", visible=False)
        ax.set_ylim(-0.7, len(data) - 0.3)
    axes[0].set_yticks(ys)
    # The family-hidden arm returns BIT-IDENTICAL sequences and trajectories
    # to the arm it ablates (50 of 50, confirmed by the repository's own CPU
    # audit), so its row is marked rather than read as a second measurement.
    hidden = "family hidden"
    axes[0].set_yticklabels(
        ["%s  (%d)%s" % (d["label"].replace("\n", " "), round(d["nfe"]),
                         "*" if hidden in d["label"] else "")
         for d in data], fontsize=7.0)
    axes[0].tick_params(axis="y", length=0)
    fig.text(0.005, 0.975, "arm  (forward passes per sequence)",
             fontsize=6.8, color=L.INK2, ha="left", va="top")
    if any(hidden in d["label"] for d in data):
        fig.text(0.005, 0.008,
                 "*bit-identical output to the 10-probe arm it ablates, in "
                 "50 of 50 sequences and decoding trajectories:\nhiding the "
                 "family channel changes nothing, at ten extra passes.",
                 fontsize=6.4, color=L.INK2, ha="left", va="bottom",
                 linespacing=1.4)
    from matplotlib.lines import Line2D
    fig.legend(handles=[
        Line2D([], [], color=L.BLUE, lw=0.9, ls=(0, (4, 2)),
               label="confidence reference, 100 passes"),
        Line2D([], [], color=L.ORANGE, lw=1.1, ls=(0, (1, 1.6)),
               label="DPLM-150M, 100 passes")],
        loc="lower right", bbox_to_anchor=(0.995, 0.055), ncol=2,
        fontsize=6.8)

    fig.tight_layout(w_pad=1.2, rect=(0, 0.135, 1, 0.955))
    save(fig, out, "figure3_dependency_decoding")

    rows_out = []
    for d in data:
        pair_p = L.paired(d["rows"], base["rows"], "plddt") if base else {}
        pair_t = L.paired(d["rows"], base["rows"], "tm") if base else {}
        rows_out.append([d["label"].replace("\n", " "), d["name"], d["nfe"],
                         d["seconds"], d["plddt"]["n_refs"],
                         d["plddt"]["n_structures"], d["plddt"]["mean"],
                         d["plddt"]["lo"], d["plddt"]["hi"],
                         pair_p.get("delta"), pair_p.get("lo"),
                         pair_p.get("hi"), d["tm"]["mean"], d["tm"]["lo"],
                         d["tm"]["hi"], pair_t.get("delta"),
                         pair_t.get("lo"), pair_t.get("hi")])
    L.write_table(
        os.path.join(out, "figure3_dependency_decoding.tsv"),
        ["arm", "condition", "mean_total_nfe", "mean_seconds", "n_proteins",
         "n_structures", "plddt_mean", "plddt_lo95", "plddt_hi95",
         "plddt_delta_vs_confidence", "plddt_delta_lo95", "plddt_delta_hi95",
         "tm_mean", "tm_lo95", "tm_hi95", "tm_delta_vs_confidence",
         "tm_delta_lo95", "tm_delta_hi95"], rows_out)
    return data


# ------------------------------------------------------------- figure 4

def figure4(tree, out, mdm, dplm):
    plt = L.style()
    panels = [
        ("constraint", "constraint satisfaction", None, False),
        ("identity", "identity to reference", None, True),
        ("diversity", "diversity across seeds", None, True),
        ("plddt", "mean pLDDT", None, True),
        ("tm", "TM-score to reference", None, True),
        ("seconds", "seconds per sequence", None, False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.3), sharex=True)
    for ax, (key, ylab, _, is_ci) in zip(axes.ravel(), panels):
        for series, color, marker, ls, name in (
                (mdm, L.BLUE, "o", "-", "ours"),
                (dplm, L.ORANGE, "s", (0, (5, 2)), "DPLM-150M")):
            xs = [c["fraction"] for c in series]
            if is_ci:
                vals = [c[key] for c in series]
                errbars(ax, xs, vals, color, marker, name, ls=ls)
            else:
                ys = [c[key] for c in series]
                ax.plot(xs, ys, color=color, marker=marker, ls=ls, label=name,
                        markeredgecolor="white", markeredgewidth=0.6,
                        clip_on=False)
        ax.set_ylabel(ylab)
        ax.set_xticks([0, 25, 70, 100])
        ax.set_xlim(-4, 104)
        if key == "constraint":
            ax.set_ylim(0.0, 1.08)
    for ax in axes[1]:
        ax.set_xlabel("family positions supplied (%)")
    axes[0][0].legend(loc="lower left")
    fig.suptitle("Focused evaluation: constraint, sequence, structure and cost",
                 x=0.005, ha="left", fontsize=8.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.965), w_pad=2.0, h_pad=1.4)
    save(fig, out, "figure4_evaluation_panel")

    rows = []
    for tag, series in (("ours", mdm), ("dplm", dplm)):
        for c in series:
            rows.append([tag, c["fraction"], c["constraint"],
                         c["identity"]["mean"], c["diversity"]["mean"],
                         c["plddt"]["mean"], c["tm"]["mean"], c["nfe"],
                         c["seconds"], c["tm"]["n_structures"]])
    L.write_table(os.path.join(out, "figure4_evaluation_panel.tsv"),
                  ["model", "fraction_pct", "constraint_satisfaction",
                   "identity_mean", "diversity_mean", "plddt_mean", "tm_mean",
                   "mean_total_nfe", "mean_seconds", "n_structures"], rows)


# ------------------------------------------------------------ figure S1

def figureS1(repo, out):
    plt = L.style()
    pilot = os.path.join(repo, "results", "rerun_v3", "pilot")
    summ = L.maybe(os.path.join(pilot, "summary.json"))
    audit = L.maybe(os.path.join(pilot, "attention_audit.json"))
    if summ is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))

    ax = axes[0]
    modes = [("true", L.BLUE, "o", "measured dependency"),
             ("coverage", L.GREY, "s", "coverage-only control"),
             ("shuffled", L.ORANGE, "^", "shuffled-dependency control")]
    for mode, color, marker, label in modes:
        pts = sorted([(r["tau"], 100 * r["relative_reduction"])
                      for r in summ if r["mode"] == mode and r["tau"]],
                     key=lambda t: t[0])
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color,
                    marker=marker, ls="-", label=label,
                    markeredgecolor="white", markeredgewidth=0.6)
    ax.axhline(10, color=L.INK, lw=1.0, ls=(0, (4, 2)))
    ax.text(0.95, 8.4, "acceptance gate (+10 %)", fontsize=6.8,
            color=L.INK, ha="right")
    ax.axhline(0, color=L.INK2, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel(r"dependency threshold $\tau$")
    ax.set_ylabel("change in independent-set error (%)")
    ax.set_title("pilot threshold sweep", loc="left", pad=7)
    L.panel_tag(ax, "A")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.84))

    ax = axes[1]
    if audit:
        rows = [r for r in audit["summary"]
                if r["stratum"] == "all" and r["age"] == 0
                and r["metric"] == "spearman"]
        sig = {r["signal"]: r for r in rows}
        order = [("attention", "attention", L.BLUE),
                 ("residue separation", "sequence_distance", L.GREY)]
        order = [o for o in order if o[1] in sig]
        ys = np.arange(len(order))[::-1]
        for y, (label, key, color) in zip(ys, order):
            r = sig[key]
            ax.barh([y], [r["mean"]], height=0.34, color=color, zorder=2,
                    alpha=0.85)
            for v in r["per_reference"].values():
                ax.plot([v], [y], marker="|", ms=9, mew=1.2, color=L.INK,
                        zorder=4, clip_on=False)
        ax.set_yticks(ys)
        ax.set_yticklabels([o[0] for o in order], fontsize=7.2)
        ax.set_xlim(0, 0.32)
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlabel("Spearman correlation with measured dependency")
        ax.set_title("what the dependency signals actually predict",
                     loc="left", pad=7)
        L.panel_tag(ax, "B")
        ax.grid(axis="y", visible=False)
        ax.text(0.315, -0.42, "vertical ticks: individual proteins",
                fontsize=6.6, color=L.INK2, ha="right")

    fig.tight_layout(w_pad=2.0)
    save(fig, out, "figureS1_dependency_pilot")

    L.write_table(
        os.path.join(out, "figureS1_dependency_pilot.tsv"),
        ["mode", "tau", "paired_reduction", "relative_reduction",
         "probability_cost", "changed_fraction", "numeric_veto"],
        [[r["mode"], r["tau"], r["paired_reduction"],
          r["relative_reduction"], r["probability_cost"],
          r["changed_fraction"], r["numeric_veto"]] for r in summ])


# ------------------------------------------------------------------ io

def save(fig, out, stem):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{stem}.{ext}"))
    print("wrote", stem)
    import matplotlib.pyplot as plt
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--rerun", default="rerun_v3_5seed")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    tree = L.Tree(a.repo, rerun=a.rerun)
    out = os.path.join(a.out, "figures")
    os.makedirs(out, exist_ok=True)
    refs = L.reference_sequences(tree)
    mdm, dplm = figure1(tree, out, refs)
    figure2(tree, out, refs)
    figure3(tree, out)
    figure4(tree, out, mdm, dplm)
    figureS1(a.repo, out)
    seeds = sorted({r["seed"] for c in mdm for r in c["rows"]})
    meta = dict(repo=a.repo, rerun=a.rerun, seeds=seeds,
                n_proteins=len(refs),
                conditions=[c["condition"] for c in mdm + dplm])
    with open(os.path.join(out, "provenance.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print("seeds drawn:", seeds)


if __name__ == "__main__":
    main()
