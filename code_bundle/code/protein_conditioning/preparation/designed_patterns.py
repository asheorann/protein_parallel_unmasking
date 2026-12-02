"""Hand-written chemical-family patterns: a design intent, not a protein.

WHY THIS EXISTS. Every conditioning experiment up to Round 7 took the family
pattern from the target domain's own sequence, because that is what gives a
crystal structure to score Ref-TM against. It also hands a reviewer the only
objection that matters for a METHOD paper: the input may be leaking the
answer. A pattern written by hand from a textbook design rule has no source
protein, so the objection is unavailable by construction -- and the question
becomes the one a method paper should ask: does a specification a designer
could actually write produce the structure they asked for?

The three rules below are standard patterning in de novo design, expressed in
the six dms6 chemical families rather than in residues:

  heptad       Coiled-coil/helical-bundle register (Crick 1953). Period 7
               with hydrophobic a and d, and the classic e/g charge pair.
  amphipathic  A single hydrophobic face at the alpha-helical period of
               ~3.6 residues per turn, with no coiled-coil register.
  beta         Alternating in/out strands (period 2) joined by G/P turns.

Each rule is a FAMILY of patterns, not one pattern: `n_variants` instances
differ in register, phase, strand and loop length, and surface charge. That
matters for the statistics -- with a single pattern per cell, repeated
sampling only measures the sampler's own variance, while variants let every
contrast below be paired design-by-design.

THE CONTROLS ARE THE POINT. Each designed pattern is accompanied by two
patterns with its EXACT family composition and no periodicity:

  _shuf   positions permuted at random
  _block  positions sorted, so each family is one contiguous run

A composition-matched control is what separates "the model responds to the
chemical pattern" from "the model responds to being told to use 30 %
hydrophobic residues". `_block` is the stronger of the two, since a random
permutation still produces local alternation by chance.

Everything here is pure numpy and has no torch or model dependency, so it can
be checked on a login node before anything is submitted.
"""
import numpy as np

# dms6 family indices, from core.alphabet.FAMILIES_DMS6 (insertion order)
HYD, ARO, POL, POS, NEG, SPE = 0, 1, 2, 3, 4, 5
FAM_NAMES = ["aliphatic", "aromatic", "polar", "positive", "negative",
             "special"]
N_FAM = 6

# A surface position is polar by default, but a real design alternates in
# charge to keep the protein soluble and to place salt bridges. Drawing from
# this list rather than writing POL everywhere keeps the composition in the
# range natural sequences occupy.
SURFACE = [POL, POL, POS, NEG]


def _surface(rng, n):
    return list(rng.choice(SURFACE, size=n))


def heptad(L, rng):
    """Coiled-coil register: hydrophobic a and d, charged e and g.

    The canonical heptad is abcdefg with a and d forming the hydrophobic
    seam; e and g flank it and carry the inter-helix salt bridge. Helices
    are broken by a short G/P-rich loop so the chain can form a bundle
    rather than one 200-residue rod.
    """
    pat = np.empty(L, dtype=np.int64)
    aro_at_a = bool(rng.random() < 0.4)      # aromatic core packing at a
    phase = int(rng.integers(0, 7))
    # one loop, placed near the middle, or two for a three-helix bundle
    n_helix = int(rng.integers(1, 4))
    # keep the loops away from the termini, and scale the margin with L so a
    # short smoke-test length does not produce an empty placement range
    margin = max(8, L // 6)
    span = np.arange(margin, max(L - margin, margin + 1))
    n_loop = min(n_helix - 1, len(span))
    loops = sorted(rng.choice(span, n_loop, replace=False)) if n_loop else []
    loop_len = int(rng.integers(4, 7))
    loop_pos = set()
    for s in loops:
        loop_pos.update(range(int(s), int(s) + loop_len))

    for i in range(L):
        if i in loop_pos:
            # a turn: G/P at the edges, polar inside
            pat[i] = SPE if rng.random() < 0.6 else POL
            continue
        r = (i + phase) % 7
        if r == 0:                                    # a
            pat[i] = ARO if aro_at_a and rng.random() < 0.5 else HYD
        elif r == 3:                                  # d
            pat[i] = HYD
        elif r == 4:                                  # e
            pat[i] = NEG
        elif r == 6:                                  # g
            pat[i] = POS
        else:                                         # b, c, f
            pat[i] = _surface(rng, 1)[0]
    return pat


def amphipathic(L, rng):
    """One hydrophobic face at the alpha-helical period, no CC register.

    Period 3.4-3.7 residues per turn and a face spanning 40-50 % of the
    circumference. This is the weaker, more generic helical specification:
    it says "put a greasy stripe along one side" and nothing about how two
    helices should pack against each other.
    """
    pat = np.empty(L, dtype=np.int64)
    period = float(rng.uniform(3.4, 3.7))
    width = float(rng.uniform(0.38, 0.50))
    phase = float(rng.random())
    for i in range(L):
        frac = (i / period + phase) % 1.0
        if frac < width:
            pat[i] = ARO if rng.random() < 0.18 else HYD
        else:
            pat[i] = _surface(rng, 1)[0]
    return pat


def beta(L, rng):
    """Alternating strands joined by turns: the hairpin/sheet rule.

    Inside a strand every other position points into the core, so the
    family pattern alternates with period 2. Turns are G/P-rich, which is
    the one place `special` belongs, and a negative residue at the turn is
    common enough to include.
    """
    pat = np.empty(L, dtype=np.int64)
    i = 0
    inward = int(rng.integers(0, 2))
    while i < L:
        s = int(rng.integers(5, 8))                   # strand length
        for k in range(s):
            if i >= L:
                break
            if (k % 2) == inward:
                pat[i] = ARO if rng.random() < 0.22 else HYD
            else:
                pat[i] = _surface(rng, 1)[0]
            i += 1
        t = int(rng.integers(3, 6))                   # turn length
        for k in range(t):
            if i >= L:
                break
            if k in (0, t - 1):
                pat[i] = SPE
            else:
                pat[i] = NEG if rng.random() < 0.35 else POL
            i += 1
        inward ^= 1                                   # register flips
    return pat


RULES = {"heptad": heptad, "amphipathic": amphipathic, "beta": beta}

# What each rule is ASKING FOR. The experiment succeeds or fails against
# this column, declared before the run rather than chosen afterwards.
INTENT = {"heptad": "helix", "amphipathic": "helix", "beta": "strand"}


def shuffled(pat, rng):
    """Same family composition, positions permuted. Periodicity destroyed."""
    return pat[rng.permutation(len(pat))]


def blocked(pat, rng):
    """Same family composition, each family one contiguous run.

    The strongest composition control: a permutation leaves local
    alternation in place by chance, sorting removes all of it.
    """
    return np.sort(pat, kind="stable")


CONTROLS = {"shuf": shuffled, "block": blocked}


def build(rule, L, n_variants, seed):
    """-> (n_variants, L) designed patterns, plus their two controls.

    The controls are built from the matching designed variant, so every
    contrast is paired: variant v of `heptad` and variant v of
    `heptad_shuf` have identical family counts.
    """
    rng = np.random.default_rng(seed)
    des = np.stack([RULES[rule](L, rng) for _ in range(n_variants)])
    out = {rule: des}
    for cname, fn in CONTROLS.items():
        out["%s_%s" % (rule, cname)] = np.stack(
            [fn(des[v], np.random.default_rng(seed + 1000 + v))
             for v in range(n_variants)])
    return out


def composition(pat):
    c = np.bincount(np.asarray(pat).ravel(), minlength=N_FAM).astype(float)
    return c / max(c.sum(), 1)


def period_power(pat, period, window=18, stride=3):
    """Windowed power of the hydrophobic indicator at a given period.

    WINDOWED, not global, and the distinction is not cosmetic. A beta
    hairpin alternates with period 2 *within* each strand, but the inward
    face changes register across every turn, so the phases cancel and a
    transform over all 200 positions reports nothing. Measuring in 18-residue
    windows and averaging reports the local periodicity that the design rule
    actually specifies. The same applies to a multi-helix heptad, whose loops
    reset the phase.

    Power 1.0 is a pure sinusoid at that period; 0 is none. Used only to
    confirm that the hand-written patterns and their composition-matched
    controls differ the way they are supposed to.
    """
    pat = np.atleast_2d(pat)
    hyd = np.isin(pat, (HYD, ARO)).astype(float)
    out = []
    for row in hyd:
        vals = []
        for s0 in range(0, max(len(row) - window + 1, 1), stride):
            w = row[s0:s0 + window]
            if len(w) < window:
                break
            w = w - w.mean()
            n = len(w)
            k = np.arange(n)
            ang = 2 * np.pi * k / period
            c = (w * np.cos(ang)).sum()
            sn = (w * np.sin(ang)).sum()
            tot = (w ** 2).sum()
            vals.append((c ** 2 + sn ** 2) / max(tot * n / 2.0, 1e-9))
        out.append(float(np.mean(vals)) if vals else float("nan"))
    return np.array(out)


# The period each rule is written at, for the confirmation check only.
RULE_PERIOD = {"heptad": 3.5, "amphipathic": 3.6, "beta": 2.0}
