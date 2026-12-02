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
# The frozen-ESM-2 backbone reuses the ORIGINAL condition ids, because it is
# the same protocol on the same frozen masks with a different identity
# channel. It is told apart by its results tree, not by its condition name,
# and the 70 % cell was not run for it (that cell exists for the conditioning
# curve only, and adding it would not change a comparison).
CURVE_ESM = [(0, MDM % 0, False), (10, MDM % 10, False), (25, MDM % 25, False),
             (50, MDM % 50, False), (70, "esm_f70_confidence", True),
             (100, MDM % 100, False)]

# Figure 2 is grouped by WHAT WAS SUPPLIED on the x-axis, with the models
# dodged inside each group. Ten separate rows made the reader match a colour
# in a legend to a long label; four groups of up to three put the comparison
# that matters -- same constraint, different model -- side by side.
# Each entry: (x-group label, {model: (condition, v3_layout, tree)}).
E2 = "experiment2_fraction25_%s_block1_%s_confidence"
POSITION_GROUPS = [
    ("random\nfamily", {
        "ours": (MDM % 25, False, "base"),
        "ours_esm150m": (MDM % 25, False, "esm"),
        "dplm": ("dplm_f25_confidence", True, "base")}),
    ("buried core\nfamily", {
        "ours": (E2 % ("buried", "family"), False, "base"),
        "ours_esm150m": (E2 % ("buried", "family"), False, "esm")}),
    ("random\nexact residues", {
        "ours": (E2 % ("random", "exact"), False, "base"),
        "ours_esm150m": (E2 % ("random", "exact"), False, "esm"),
        "dplm": ("dplm_f25_exact", True, "base")}),
    ("buried core\nexact residues", {
        "ours": (E2 % ("buried", "exact"), False, "base"),
        "ours_esm150m": (E2 % ("buried", "exact"), False, "esm")}),
]
MODEL_STYLE = [("ours", "ours, from scratch", L.BLUE),
               ("ours_esm150m", "ours + frozen ESM-2", L.AQUA),
               ("dplm", "DPLM-150M", L.ORANGE)]

# Figure 1's three curves are nudged apart on x. Without this they overplot:
# the from-scratch and frozen-ESM-2 TM-scores differ by 0.003 at 0 % and 0.006
# at 25 %, far less than a marker width, so the aqua series disappeared
# underneath the blue one and read as missing data.
DODGE = {"ours": -1.1, "ours_esm150m": 0.0, "dplm": 1.1}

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

def figure1(tree, out, refs, esm_tree=None):
    plt = L.style()
    mdm = load_curve(tree, CURVE_MDM, refs)
    dplm = load_curve(tree, CURVE_DPLM, refs)
    esm = load_curve(esm_tree, CURVE_ESM, refs) if esm_tree else []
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
    xs = [c["fraction"] + DODGE["ours"] for c in mdm]
    for rid in sorted({r for c in mdm for r in c["tm"]["per_reference"]}):
        ys = [c["tm"]["per_reference"].get(rid) for c in mdm]
        if all(y is not None for y in ys):
            ax.plot(xs, ys, color=L.BLUE, alpha=0.16, lw=0.8, zorder=2)

    errbars(ax, xs, [c["tm"] for c in mdm], L.BLUE, "o",
            "ours, from scratch (38 M)")
    if esm:
        errbars(ax, [c["fraction"] + DODGE["ours_esm150m"] for c in esm], [c["tm"] for c in esm],
                L.AQUA, "^", "ours + frozen ESM-2-150M", ls=(0, (1, 1.4)))
    errbars(ax, [c["fraction"] + DODGE["dplm"] for c in dplm], [c["tm"] for c in dplm],
            L.ORANGE, "s", "DPLM-150M (zero-shot)", ls=(0, (5, 2)))
    if shuffle:
        # Named in the legend, not annotated on the axes: in-figure
        # explanations are out, and this point sits in a crowded corner.
        s = L.summarise(shuffle, "tm")
        ax.plot([100 + DODGE["dplm"]], [s["mean"]], marker="X", color=L.ORANGE,
                ms=5, markeredgecolor="white", markeredgewidth=0.5, zorder=4,
                ls="none", label="DPLM, pattern shuffled")
    ax.set_xlabel("chemical-family positions supplied (%)")
    ax.set_ylabel("TM-score to the reference fold")
    L.panel_tag(ax, "A")
    ax.set_xticks([0, 10, 25, 50, 70, 100])
    ax.set_xlim(-4, 104)
    ax.set_ylim(0.19, None)
    h, lab = ax.get_legend_handles_labels()
    trace = Line2D([], [], color=L.BLUE, lw=0.8, alpha=0.4,
                   label="ours, individual proteins")
    fig._fig1_extra = [trace, control_handle]

    # --- panel B: predicted confidence
    ax = axes[1]
    errbars(ax, xs, [c["plddt"] for c in mdm], L.BLUE, "o", None)
    if esm:
        errbars(ax, [c["fraction"] + DODGE["ours_esm150m"] for c in esm], [c["plddt"] for c in esm],
                L.AQUA, "^", None, ls=(0, (1, 1.4)))
    errbars(ax, [c["fraction"] + DODGE["dplm"] for c in dplm], [c["plddt"] for c in dplm],
            L.ORANGE, "s", None, ls=(0, (5, 2)))
    if native:
        # This point moves from the aqua slot to GREY so the aqua slot can
        # carry the third MODEL. Grey is the set's reserved colour for a
        # reference level, which is exactly what this is: DPLM's own sampler
        # at matched *requested* iterations reports no NFE, so it is a
        # decoding-policy reference and not a compute-matched arm. Drawn
        # orange it would read as a second point of the DPLM series at 0 %.
        s = L.summarise(native, "plddt")
        ax.errorbar([0 + DODGE["dplm"]], [s["mean"]],
                    yerr=[[s["mean"] - s["lo"]], [s["hi"] - s["mean"]]],
                    color=L.GREY, marker="^", capsize=2.0, elinewidth=1.0,
                    markeredgecolor="white", markeredgewidth=0.6, ls="none",
                    label="DPLM-150M, its own sampler\n(decoding reference)",
                    zorder=5)
    ax.set_xlabel("chemical-family positions supplied (%)")
    ax.set_ylabel("mean pLDDT")
    L.panel_tag(ax, "B")
    ax.set_xticks([0, 10, 25, 50, 70, 100])
    ax.set_xlim(-4, 104)
    # One legend for the whole figure, outside the axes: with three curves
    # plus two reference levels an in-axes box covers the data.
    hA, lA = axes[0].get_legend_handles_labels()
    hB, lB = axes[1].get_legend_handles_labels()
    seen, hh, ll = set(), [], []
    for hx, lx in list(zip(hA, lA)) + list(zip(hB, lB)) + [
            (x, x.get_label()) for x in fig._fig1_extra]:
        if lx in seen:
            continue
        seen.add(lx); hh.append(hx); ll.append(lx)
    fig.legend(hh, ll, loc="lower center", bbox_to_anchor=(0.54, -0.02),
               ncol=4, columnspacing=1.3)

    fig.tight_layout(w_pad=2.6, rect=(0, 0.125, 1, 1))
    save(fig, out, "figure1_partial_conditioning")

    rows = []
    for tag, series in (("ours", mdm), ("ours_esm150m", esm), ("dplm", dplm)):
        for c in series:
            rows.append([tag, c["fraction"], c["condition"],
                         c["tm"]["n_refs"], c["tm"]["n_structures"],
                         c["tm"]["mean"], c["tm"]["lo"], c["tm"]["hi"],
                         c["plddt"]["mean"], c["plddt"]["lo"],
                         c["plddt"]["hi"], c["permuted"]["mean"]])
    rows.sort(key=lambda r: (r[0], r[1]))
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
    return mdm, dplm, esm


# ------------------------------------------------------------- figure 2

def figure2(tree, out, refs, esm_tree=None):
    plt = L.style()
    trees = {"base": tree, "esm": esm_tree}
    data = []
    for gi, (glabel, members) in enumerate(POSITION_GROUPS):
        for mkey, mlabel, color in MODEL_STYLE:
            if mkey not in members:
                continue
            name, new, which = members[mkey]
            t = trees[which]
            if t is None:
                continue
            rows = L.structures(t, name, new)
            if not rows:
                continue
            data.append(dict(group=gi, glabel=glabel, model=mkey,
                             label=mlabel, color=color, name=name,
                             rows=rows,
                             ident_rows=L.identity_rows(t, name, new, refs),
                             div_rows=L.diversity_rows(t, name, new)))

    # Dodge the models inside each x-group. Three slots are reserved even in a
    # group that has only two members, so the same model sits at the same
    # offset in every group and the eye can follow one colour across the axis.
    slot = {m[0]: i for i, m in enumerate(MODEL_STYLE)}
    off = {k: (i - 1) * 0.26 for k, i in slot.items()}

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), sharex=True)
    seen = set()
    for ax, key, ylab, letter in (
            (axes[0], "tm", "TM-score to the reference fold", "A"),
            (axes[1], "identity", "identity to the reference sequence", "B")):
        for d in data:
            rows = d["rows"] if key == "tm" else d["ident_rows"]
            k = key if key == "tm" else "value"
            lab = None
            if (key, d["model"]) not in seen:
                seen.add((key, d["model"]))
                lab = d["label"]
            s = L.violin(ax, d["group"] + off[d["model"]], rows, k, d["color"],
                         label=lab)
            d["tm" if key == "tm" else "ident"] = s
        ax.set_ylabel(ylab)
        ax.set_xticks(range(len(POSITION_GROUPS)))
        ax.set_xticklabels([g[0] for g in POSITION_GROUPS])
        ax.set_xlim(-0.6, len(POSITION_GROUPS) - 0.4)
        ax.grid(axis="x", visible=False)
        L.panel_tag(ax, letter, dx=-0.16, dy=1.10)
    for d in data:
        d["div"] = L.summarise(d["div_rows"], "value")

    # Legend outside the axes entirely, under the panels.
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.55, -0.02),
               ncol=3, columnspacing=1.6)
    fig.tight_layout(w_pad=1.6, rect=(0, 0.085, 1, 1))
    save(fig, out, "figure2_position_and_exactness")

    L.write_table(
        os.path.join(out, "figure2_position_and_exactness.tsv"),
        ["supplied", "model", "condition", "n_proteins", "n_structures",
         "tm_mean", "tm_lo95", "tm_hi95", "identity_mean", "identity_lo95",
         "identity_hi95", "diversity_mean"],
        [[d["glabel"].replace("\n", " "), d["model"], d["name"],
          d["tm"]["n_refs"], d["tm"]["n_structures"], d["tm"]["mean"],
          d["tm"]["lo"], d["tm"]["hi"], d["ident"]["mean"], d["ident"]["lo"],
          d["ident"]["hi"], d["div"]["mean"]] for d in data])
    return data


# ------------------------------------------------------------- figure 3

def _arm(tree, label, name, new, marker):
    """One decoding arm from one results tree, or None if it was not run."""
    rows = L.structures(tree, name, new)
    bud = L.budgets(tree, name, new)
    nfe = [b["nfe"] for b in bud if b["nfe"] is not None]
    sec = [b["seconds"] for b in bud if b["seconds"] is not None]
    if not rows or not nfe:
        return None
    return dict(label=label, name=name, marker=marker,
                nfe=float(np.mean(nfe)),
                seconds=float(np.mean(sec)) if sec else None,
                plddt=L.summarise(rows, "plddt"),
                tm=L.summarise(rows, "tm"), rows=rows)


def figure3(tree, out, esm_tree=None):
    plt = L.style()
    data = []
    for label, name, new, marker in DECODING:
        d = _arm(tree, label, name, new, marker)
        if d is None:
            continue
        # The frozen-ESM-2 panel runs the SAME condition ids, so each arm can
        # carry both backbones. NFE is read per backbone rather than shared:
        # the arms cost the same forward passes but not the same seconds, and
        # the seconds are what Pranam asked to see reported.
        d["esm"] = _arm(esm_tree, label, name, new, marker) if esm_tree else None
        data.append(d)
    base = next((d for d in data if d["label"] == "confidence (reference)"),
                None)
    dplm = L.structures(tree, "dplm_f25_confidence", True)

    # Ordered by compute, drawn categorically: five of the nine arms cost
    # exactly 100 forward passes, so a numeric compute axis would stack five
    # of them on one tick. Compute rides in the tick label instead.
    data.sort(key=lambda d: (d["nfe"], d["label"]))
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 4.8), sharex=True)
    xs = np.arange(len(data))
    for ax, key, ylab, letter in (
            (axes[0], "plddt", "mean pLDDT", "A"),
            (axes[1], "tm", "TM-score to the reference fold", "B")):
        if base is not None:
            ax.axhspan(base[key]["lo"], base[key]["hi"], color=L.BLUE,
                       alpha=0.10, lw=0, zorder=0)
            ax.axhline(base[key]["mean"], color=L.BLUE, lw=0.8,
                       ls=(0, (4, 2)), zorder=1, alpha=0.85)
        if dplm:
            ax.axhline(L.summarise(dplm, key)["mean"], color=L.ORANGE, lw=0.9,
                       ls=(0, (1, 1.6)), zorder=1)
        for x, d in zip(xs, data):
            two = d["esm"] is not None
            for d2, color, o in ((d, L.GREY if d["label"] in MATCHED else L.BLUE,
                                  -0.19 if two else 0.0),
                                 (d["esm"], L.AQUA, 0.19)):
                if d2 is None:
                    continue
                L.violin(ax, x + o, d2["rows"], key, color, width=0.32)
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.6, len(data) - 0.4)
        L.panel_tag(ax, letter, dx=-0.075, dy=1.09)
    axes[1].set_xticks(xs)
    # Rotated, not stacked: nine labels of this length overlap when level,
    # and shortening them further would stop naming the rule.
    axes[1].set_xticklabels(["%s  (%d)" % (d["label"].replace("\n", " "),
                                           round(d["nfe"])) for d in data],
                            fontsize=5.2, rotation=28, ha="right",
                            rotation_mode="anchor")
    axes[1].set_xlabel("decoding rule  (forward passes per sequence)")

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=L.BLUE, lw=0.8, ls=(0, (4, 2)),
                      label="confidence reference, 100 passes"),
               Line2D([], [], color=L.ORANGE, lw=0.9, ls=(0, (1, 1.6)),
                      label="DPLM-150M, 100 passes"),
               Line2D([], [], color=L.GREY, lw=2.2,
                      label="matched-compute control")]
    if any(d["esm"] for d in data):
        handles = [Line2D([], [], color=L.BLUE, lw=2.2,
                          label="ours, from scratch"),
                   Line2D([], [], color=L.AQUA, lw=2.2,
                          label="ours + frozen ESM-2")] + handles
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.55, -0.015),
               ncol=5, columnspacing=1.3)

    fig.tight_layout(h_pad=1.2, rect=(0, 0.085, 1, 1))
    save(fig, out, "figure3_dependency_decoding")

    # Each backbone is paired against ITS OWN confidence reference. Pairing the
    # ESM arms against the from-scratch reference would fold a change of model
    # into a change of decoding rule, which is the one confusion this figure
    # exists to prevent.
    esm_base = base["esm"] if base else None
    rows_out = []
    for d in data:
        for tag, d2, ref in (("ours", d, base),
                             ("ours_esm150m", d["esm"], esm_base)):
            if d2 is None:
                continue
            pp = L.paired(d2["rows"], ref["rows"], "plddt") if ref else {}
            pt = L.paired(d2["rows"], ref["rows"], "tm") if ref else {}
            rows_out.append([d["label"].replace("\n", " "), tag, d["name"],
                             d2["nfe"], d2["seconds"], d2["plddt"]["n_refs"],
                             d2["plddt"]["n_structures"], d2["plddt"]["mean"],
                             d2["plddt"]["lo"], d2["plddt"]["hi"],
                             pp.get("delta"), pp.get("lo"), pp.get("hi"),
                             d2["tm"]["mean"], d2["tm"]["lo"], d2["tm"]["hi"],
                             pt.get("delta"), pt.get("lo"), pt.get("hi")])
    L.write_table(
        os.path.join(out, "figure3_dependency_decoding.tsv"),
        ["arm", "model", "condition", "mean_total_nfe", "mean_seconds",
         "n_proteins", "n_structures", "plddt_mean", "plddt_lo95",
         "plddt_hi95", "plddt_delta_vs_own_confidence", "plddt_delta_lo95",
         "plddt_delta_hi95", "tm_mean", "tm_lo95", "tm_hi95",
         "tm_delta_vs_own_confidence", "tm_delta_lo95", "tm_delta_hi95"],
        rows_out)
    return data


# ------------------------------------------------------------- figure 4

def figure4(tree, out, mdm, dplm, esm=()):
    plt = L.style()
    # Constraint satisfaction and runtime are DROPPED from the drawing: the
    # first is exactly 1.0 in every cell where a constraint exists, so the
    # panel was a flat line at the top of its axis, and the second is a
    # property of the backbone rather than of the conditioning fraction, so it
    # was three horizontal lines. Both remain in the .tsv, where a constant is
    # read in one glance instead of costing a sixth of the figure.
    panels = [
        ("identity", "identity to reference", None, True),
        ("diversity", "diversity across seeds", None, True),
        ("plddt", "mean pLDDT", None, True),
        ("tm", "TM-score to reference", None, True),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 1.95), sharex=True)
    for ax, (key, ylab, _, is_ci) in zip(axes, panels):
        for series, color, marker, ls, name in (
                (mdm, L.BLUE, "o", "-", "ours, from scratch"),
                (esm, L.AQUA, "^", (0, (1, 1.4)), "ours + frozen ESM-2"),
                (dplm, L.ORANGE, "s", (0, (5, 2)), "DPLM-150M")):
            if not series:
                continue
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
    for ax in axes:
        ax.set_xlabel("family positions supplied (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.54, 0.005),
               ncol=3, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.105, 1, 1), w_pad=1.8)
    save(fig, out, "figure4_evaluation_panel")

    rows = []
    for tag, series in (("ours", mdm), ("ours_esm150m", esm), ("dplm", dplm)):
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
    ax.axhline(0, color=L.INK2, lw=0.6)
    ax.set_xscale("log")
    ax.set_xlabel(r"dependency threshold $\tau$")
    ax.set_ylabel("change in independent-set error (%)")
    L.panel_tag(ax, "A")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.22), frameon=False)

    ax = axes[1]
    if audit:
        rows = [r for r in audit["summary"]
                if r["stratum"] == "all" and r["age"] == 0
                and r["metric"] == "spearman"]
        sig = {r["signal"]: r for r in rows}
        order = [("attention", "attention", L.BLUE),
                 ("residue separation", "sequence_distance", L.GREY)]
        order = [o for o in order if o[1] in sig]
        xs2 = np.arange(len(order))
        for x, (label, key, color) in zip(xs2, order):
            r = sig[key]
            ax.bar([x], [r["mean"]], width=0.34, color=color, zorder=2,
                   alpha=0.85)
            for v in r["per_reference"].values():
                ax.plot([x], [v], marker="_", ms=9, mew=1.2, color=L.INK,
                        zorder=4, clip_on=False)
        ax.set_xticks(xs2)
        ax.set_xticklabels([o[0] for o in order])
        ax.set_ylim(0, 0.32)
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_ylabel("Spearman correlation with measured dependency")
        L.panel_tag(ax, "B")
        ax.grid(axis="x", visible=False)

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

# ------------------------------------------------------------- figure S2

# The exploratory generation-side tau sweep (RERUN_V3.md:46 sanctions this as
# "an explicitly labeled exploratory run ... not automatic"). The quantiles
# are the ones the pilot swept in replay only; these four directories are the
# first time any of them produced an actual sequence.
TAU_SWEEP = [("p50", "0.00377124749564", 0.003771),
             ("p75", "0.00547907900934", 0.005479),
             ("p90", "0.00754950163721", 0.007550),
             ("p95", "0.00948999955896", 0.009490)]
TAU_ARMS = [("measured dependency", "true", L.BLUE, "o"),
            ("shuffled dependency", "shuffled", L.ORANGE, "^"),
            ("coverage only (rule off)", "coverage", L.GREY, "s")]


def _selector_stats(tree, cid):
    """Mean certified joins and fallback fills per decoding step."""
    doc = L.maybe(tree.generated_new(cid))
    if doc is None:
        return None
    cert, fall = [], []
    for c in L.cell_list(doc):
        for st in c.get("log", []):
            if "certified" in st:
                cert.append(st["certified"])
            if "fallback" in st:
                fall.append(st["fallback"])
    return (float(np.mean(cert)) if cert else float("nan"),
            float(np.mean(fall)) if fall else float("nan"))


def figureS2(repo, out, rerun):
    plt = L.style()
    base = L.Tree(repo, rerun=rerun)
    ref = L.structures(base, MDM % 25, False)   # confidence at 25 %
    ref_p, ref_t = L.summarise(ref, "plddt"), L.summarise(ref, "tm")
    # The tau = 0.30 arm needs no separate point here: it was shown to be
    # byte-identical to the coverage-only control (50 of 50 sequences), which
    # is the grey "rule off" level in panel A.

    data = {}
    for q, slug, tv in TAU_SWEEP:
        t = L.Tree(repo, rerun="rerun_v3_tau_" + q)
        for _, arm, _, _ in TAU_ARMS:
            cid = "mdm_f25_%s_tau%s_p10_fixed10" % (arm, slug)
            rows = L.structures(t, cid, True)
            if not rows:
                continue
            data[(q, arm)] = dict(cid=cid, rows=rows,
                                  plddt=L.summarise(rows, "plddt"),
                                  tm=L.summarise(rows, "tm"),
                                  sel=_selector_stats(t, cid))
    if not data:
        return

    xs = np.arange(len(TAU_SWEEP))
    # Only the quantile goes on the axis; four 6-decimal thresholds collide at
    # any readable font size, and the figure ships them in its table.
    ticks = [q for q, _, _ in TAU_SWEEP]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1))

    # (A) does the threshold bind at all
    ax = axes[0]
    cert = [data[(q, "true")]["sel"][0] for q, _, _ in TAU_SWEEP]
    fall = [data[(q, "true")]["sel"][1] for q, _, _ in TAU_SWEEP]
    cov = data[(TAU_SWEEP[-1][0], "coverage")]["sel"]
    ax.axhline(cov[0], color=L.GREY, lw=0.9, ls=(0, (4, 2)), zorder=1)
    ax.plot(xs, cert, color=L.BLUE, marker="o", markeredgecolor="white",
            markeredgewidth=0.6, zorder=3, clip_on=False)
    ax.plot(xs, fall, color=L.INK2, marker="s", ls=(0, (1, 1.4)),
            markeredgecolor="white", markeredgewidth=0.6, zorder=3,
            clip_on=False)
    ax.text(2.95, cert[-1] - 0.24, "certified joins", color=L.BLUE,
            fontsize=7, fontweight="bold", ha="right", va="top")
    ax.text(2.95, fall[-1] + 0.09, "fallback fills", color=L.INK2, fontsize=7,
            fontweight="bold", ha="right", va="bottom")
    ax.text(0.0, cov[0] + 0.03, "rule switched off", color=L.GREY,
            fontsize=6.8, ha="left")
    ax.set_ylabel("per decoding step")
    ax.set_ylim(0, 1.05)
    ax.set_title("A   the threshold now binds", loc="left", pad=8)

    # (B) and it still buys nothing
    ax = axes[1]
    ax.axhspan(ref_p["lo"], ref_p["hi"], color=L.BLUE, alpha=0.10, lw=0,
               zorder=0)
    ax.axhline(ref_p["mean"], color=L.BLUE, lw=0.9, ls=(0, (4, 2)), zorder=1,
               alpha=0.85)
    for off, (label, arm, colour, marker) in zip((-0.1, 0.0, 0.1), TAU_ARMS):
        series = [data[(q, arm)]["plddt"] for q, _, _ in TAU_SWEEP]
        errbars(ax, xs + off, series, colour, marker, label, ls="none")
    ax.set_ylabel("mean pLDDT")
    ax.set_title("B   no gain over confidence", loc="left", pad=8)

    # (C) the measured signal against its own controls
    ax = axes[2]
    ax.axhline(0, color=L.INK2, lw=0.8, zorder=1)
    rows_c = []
    for off, (lab, arm, colour, marker) in zip(
            (-0.07, 0.07),
            [("vs shuffled dependency", "shuffled", L.ORANGE, "^"),
             ("vs coverage only", "coverage", L.GREY, "s")]):
        ds = [L.paired(data[(q, "true")]["rows"], data[(q, arm)]["rows"], "tm")
              for q, _, _ in TAU_SWEEP]
        ax.errorbar(xs + off, [d["delta"] for d in ds],
                    yerr=[[d["delta"] - d["lo"] for d in ds],
                          [d["hi"] - d["delta"] for d in ds]],
                    color=colour, marker=marker, ls="none", capsize=2.0,
                    elinewidth=1.0, markeredgecolor="white",
                    markeredgewidth=0.6, label=lab, zorder=3, clip_on=False)
        rows_c.append((lab, ds))
        ax.text(0.02, 0.99 if arm == "shuffled" else 0.90,
                lab.replace("vs ", "measured minus "),
                transform=ax.transAxes, color=colour, fontsize=6.6,
                fontweight="bold", ha="left", va="top")
    ax.set_ylabel("paired $\\Delta$ TM-score")
    ax.set_title("C   not better than randomised", loc="left", pad=8)
    lo_all = min(d["lo"] for _, ds in rows_c for d in ds)
    hi_all = max(d["hi"] for _, ds in rows_c for d in ds)
    pad = 0.12 * (hi_all - lo_all)
    ax.set_ylim(lo_all - pad, hi_all + 3.1 * pad)   # headroom for the labels

    for ax in axes:
        ax.set_xticks(xs)
        ax.set_xticklabels(ticks)
        ax.set_xlim(-0.35, len(xs) - 0.65)
        ax.grid(axis="x", visible=False)
    fig.supxlabel("dependency threshold $\\tau$, as a quantile of the "
                  "measured pairwise coupling", fontsize=7.5, y=0.115)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, marker=mk, ls="none",
                      markeredgecolor="white", markeredgewidth=0.6, label=lab)
               for lab, _, c, mk in TAU_ARMS]
    handles += [Line2D([], [], color=L.BLUE, lw=0.9, ls=(0, (4, 2)),
                       label="confidence reference, half the compute")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=4, fontsize=6.8, columnspacing=1.4)
    fig.tight_layout(w_pad=2.0, rect=(0, 0.11, 1, 1))
    save(fig, out, "figureS2_tau_sweep")

    table = []
    for q, slug, tv in TAU_SWEEP:
        for label, arm, _, _ in TAU_ARMS:
            d = data[(q, arm)]
            dp = L.paired(d["rows"], ref, "plddt")
            dt = L.paired(d["rows"], ref, "tm")
            table.append([q, tv, label, d["cid"], d["sel"][0], d["sel"][1],
                          d["plddt"]["n_refs"], d["plddt"]["n_structures"],
                          d["plddt"]["mean"], d["plddt"]["lo"],
                          d["plddt"]["hi"], dp["delta"], dp["lo"], dp["hi"],
                          d["tm"]["mean"], d["tm"]["lo"], d["tm"]["hi"],
                          dt["delta"], dt["lo"], dt["hi"]])
    L.write_table(
        os.path.join(out, "figureS2_tau_sweep.tsv"),
        ["quantile", "tau", "arm", "condition", "certified_per_step",
         "fallback_per_step", "n_proteins", "n_structures", "plddt_mean",
         "plddt_lo95", "plddt_hi95", "plddt_delta_vs_confidence",
         "plddt_delta_lo95", "plddt_delta_hi95", "tm_mean", "tm_lo95",
         "tm_hi95", "tm_delta_vs_confidence", "tm_delta_lo95",
         "tm_delta_hi95"], table)
    return data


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
    ap.add_argument("--esm-results", default=None,
                    help="results root of the frozen-ESM-2 panel, e.g. "
                         "results_esm150m. Omitted, the figures are drawn "
                         "with two models exactly as before.")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)))
    a = ap.parse_args()
    tree = L.Tree(a.repo, rerun=a.rerun)
    esm_tree = None
    if a.esm_results:
        # prep stays "results": one set of references and frozen masks for
        # every backbone, which is what makes these series comparable.
        esm_tree = L.Tree(a.repo, results=a.esm_results, rerun=a.rerun,
                          prep="results")
        if not os.path.isdir(esm_tree.final):
            raise SystemExit(
                "no rescored panel at %s -- run run/esm_figure_panel.sh "
                "(its stage 4 writes it)" % esm_tree.final)
    out = os.path.join(a.out, "figures")
    os.makedirs(out, exist_ok=True)
    refs = L.reference_sequences(tree)
    mdm, dplm, esm = figure1(tree, out, refs, esm_tree)
    figure2(tree, out, refs, esm_tree)
    figure3(tree, out, esm_tree)
    figure4(tree, out, mdm, dplm, esm)
    figureS1(a.repo, out)
    figureS2(a.repo, out, a.rerun)
    seeds = sorted({r["seed"] for c in mdm for r in c["rows"]})
    meta = dict(repo=a.repo, rerun=a.rerun, seeds=seeds,
                n_proteins=len(refs),
                esm_results=a.esm_results,
                esm_conditions=[c["condition"] for c in esm],
                conditions=[c["condition"] for c in mdm + dplm])
    with open(os.path.join(out, "provenance.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print("seeds drawn:", seeds)


if __name__ == "__main__":
    main()
