# Paper figures — partial chemical-family conditioning

Figures for the CIS6270 project-2 write-up, built to the structure Pranam set
out in `pranam_guide.docx`, over **three models**:

| series | what it is | masked-identity CE |
|---|---|---|
| ours, from scratch | 38 M two-level denoiser, trained on this interface | 3.137 bits/residue |
| ours + frozen ESM-2-150M | the same 38 M trunk over a **frozen** ESM-2-150M identity channel | 3.032 bits/residue |
| DPLM-150M | external baseline, zero-shot through our sampler | — |

The scripts read the repository's own stage outputs and write only into this
directory; they regenerate nothing and recompute no metric a second way.

```
cd paper_figures
../venv2/bin/python make_figures.py --repo .. --rerun rerun_v3_5seed \
    --esm-results results_esm150m
```

Dropping `--esm-results` draws the two-model set exactly as before; the
numbers for the other two series do not change either way.

`results/rerun_v3_5seed/` (the five-seed folding outputs these figures read)
is 190 MB and is **not** committed; regenerate it with
`bash run/rerun_v3.sh` plus the five-seed fold described in "Known gaps".
`results_esm150m/` comes from `sbatch run/esm_figure_panel.sh`, which also
rescores it with the same TM scorer (see "Method notes").

`make_figures.py` draws; `pfclib.py` holds loading, statistics and style. Each
figure is written as **PDF (vector, for the manuscript) and PNG at 600 dpi**,
with a `.tsv` beside it holding exactly the numbers plotted, and
`figures/provenance.json` recording the conditions and seeds drawn.

## How the figures answer the guide

| Pranam asked for | Figure |
|---|---|
| the effect of partial conditioning, 0/10/25/50/100 % | 1 (70 % added) |
| whether position selection matters; exact residues at the same positions | 2 |
| dependency-aware decoding at comparable compute, with the family-hidden ablation | 3 |
| constraint satisfaction, diversity, identity, pLDDT, TM-score | 4 |
| — (our own negative result, needed to justify figure 3) | S1 |
| — (the threshold the pre-registered arms never actually tested) | S2 |

## Captions

**Figure 1. Partial family conditioning does not recover the fold until the
pattern is complete.** Ten reference proteins, five sampling seeds per cell (n = 50 structures per point).
(A) TM-score to the experimental reference structure as a function of the
fraction of positions whose chemical family is supplied. Faint traces are
individual proteins; markers are means over proteins with 95 % bootstrap
intervals resampled over proteins. The curve sits at the unrelated-reference
control from 0 % to 70 % and rises only at 100 %. DPLM-150M, used zero-shot
through the same sampler, follows the same shape; shuffling the pattern while
keeping its amino-acid composition returns it to background, so the gain at
100 % comes from which position carries which family and not from composition.
Going from 0 % to 100 % is worth +0.297 TM [+0.182, +0.413] for our model,
and DPLM at 100 % beats its own composition-matched shuffle by +0.205
[+0.099, +0.309]. **Replacing the learned identity embedding with a frozen
ESM-2-150M leaves this curve where it was at five of the six fractions**:
paired over proteins it is -0.003 TM [-0.012, +0.007] at 0 %, -0.006
[-0.018, +0.006] at 25 % and +0.013 [-0.017, +0.041] at 100 %, and the share
of designs clearing TM 0.5 is unchanged to the structure (0 % at 25 %
conditioning, 58 % at 100 % for both). Its own 0 % → 100 % rise, +0.313 TM
[+0.197, +0.428], reproduces the from-scratch model's. **The exception is
70 %**, the only cell where the frozen prior moves a structural endpoint:
+0.038 TM [+0.010, +0.070] over the from-scratch model, paired over the ten
proteins, and +0.064 [+0.019, +0.125] over its own permuted control, which is
the first aqua cell to separate from background at all. Read it as one
positive among six fractions tested, not as a demonstrated advantage: no
correction for multiplicity was applied, and the four lower fractions are
flatly null. (B) Mean pLDDT. Conditioning costs the baseline confidence
monotonically even as it moves toward the reference fold (+16.3 pLDDT
[+7.8, +25.4] from 0 % to 100 % for our model is a recovery from a far lower
floor, not a gain over DPLM's unconditioned 86.5).

**Figure 2. At 25 % conditioning, position choice does not matter, and
exactness helps only the model that was not trained on the interface.** Same
ten proteins and five seeds, all at 25 % of positions supplied, grouped on the
x-axis by what was supplied and dodged by model inside each group. (A)
TM-score and (B) identity to the reference sequence. Buried-core positions are
indistinguishable from random positions for either constraint type (ours,
family: -0.004 TM [-0.014, +0.008], paired over proteins). Replacing the
chemical family with the exact residue at the same positions lifts DPLM-150M
by +0.145 TM [+0.033, +0.275] but leaves our model unchanged, -0.008
[-0.015, +0.000] - a trained family channel already extracts what those
positions carry, while a zero-shot model needs the literal residue. Identity
to the reference roughly doubles under the exact constraint for both models,
which is the sequence freedom the coarser constraint buys. **The frozen
ESM-2 backbone reproduces both null results**: buried minus random is
+0.006 TM [-0.006, +0.019] and exact minus family is +0.004 [-0.017, +0.033],
both intervals straddling zero, so the conclusion that position choice and
exactness do not matter at 25 % is a property of the conditioning protocol and
not of one denoiser.

**Figure 3. No decoding rule beats confidence at its own compute, on either
backbone.** The dependency arms here ran at the pipeline default τ = 0.30,
which is about six times the largest pairwise coupling ever measured and so
cannot reject any pair: they measure probe coverage, not the threshold.
Figure S2 runs the calibrated thresholds and reaches the same conclusion. All
arms use one checkpoint per series and the identical 25 %
constraint; the tick label carries the forward passes per sequence, counting
dependency-scoring calls as Pranam required. Two violins per arm: blue, the
from-scratch model; aqua, the same trunk over frozen ESM-2. Grey marks the
matched-compute confidence controls at 150 and 200 passes. Blue band and dashed
line: the from-scratch confidence reference at 100 passes; dotted orange:
DPLM-150M at the same requested iterations. (A) pLDDT, the endpoint the
protocol prioritises here, and (B) TM-score. **Each backbone is paired against
its own confidence reference**, so a change of model is never read as a change
of decoding rule. Every arm lies inside or below its reference interval on TM.
The largest pLDDT effect is dependency scoring with 5 probes — +0.95
[+0.33, +1.56] from scratch and +1.06 [-0.85, +2.60] over frozen ESM-2, bought
with 1.5× the compute; on the new backbone that interval includes zero, so the
one nominally significant dependency result in the study does not replicate.
Random order *loses* on both (1.36 [0.30, 2.55] and 2.51 [0.66, 4.53]). The
family-hidden ablation returns **byte-identical sequences on both backbones**
(50 of 50 each, re-checked against the new panel rather than assumed): hiding
the labels changes how the probe scores pairs but not the order it commits
them in, so the family channel contributes nothing to the dependency probe
while costing ten extra passes.

**Figure 4. The focused evaluation.** Four panels, one row: identity,
diversity, pLDDT and TM-score against the conditioning fraction. Identity
rises and diversity falls by almost the same amount for all three models, so
the constraint is doing the same work in each. Two of Pranam's requested
metrics are reported in the table rather than drawn, because neither varies
along this figure's x-axis: **constraint satisfaction** is exactly 1.0 in
every cell where a constraint exists (the sampler raises on a violation, so
the panel could only ever show 1.0), and **runtime** is a property of the
backbone, not of the fraction -- 0.43 s per sequence from scratch, 2.3 s over
frozen ESM-2 and 1.95 s for DPLM-150M, on one A100. That 5.3x is the main
practical argument against the frozen channel: nothing can be precomputed, so
every call drags a frozen 148 M forward behind it. Both columns are in
`figure4_evaluation_panel.tsv`.

**Figure S1. Why the dependency arm is reported as a negative.** (A) The pilot
threshold sweep: every τ, including the four calibrated from the measured
dependency distribution, moves the independent-set error the wrong way, far
below the pre-registered +10 % acceptance gate; the coverage-only and
shuffled-dependency controls bracket the measured signal rather than being
beaten by it. (B) Attention predicts measured pairwise dependency no better
than plain separation along the sequence does. This panel uses the pilot's
three proteins and seed 0, as the protocol specifies.

**Figure S2. A calibrated threshold binds, and still buys nothing.** The
exploratory generation-side sweep the protocol provides for
(`RERUN_V3.md:46`, "an explicitly labeled exploratory run ... not
automatic"), run at the four quantiles of the measured pairwise coupling that
the pilot had only ever swept in replay: τ = 0.00377 (p50), 0.00548 (p75),
0.00755 (p90), 0.00949 (p95). Ten proteins, five seeds, 25 % conditioning,
10 probes, `fixed10` refresh, 200 forward passes per sequence — identical to
the pre-registered arms in every respect except τ. (A) The rule's own
mechanics: certified joins rise and fallback fills drop monotonically as τ
relaxes, approaching the coverage-only limit. This is the first evidence that
the threshold binds at all; at τ = 0.30 the arm produced sequences
byte-identical to the coverage-only control, 50 of 50. (B) pLDDT against the
confidence reference, which uses half the compute; every interval overlaps
it. (C) The measured dependency paired against its own controls. Eleven of
twelve intervals span zero, and the one that does not is negative: at p95 the
shuffled-dependency control beats the measured signal by 0.0144 TM
[0.0055, 0.0219]. Fixing the degeneracy strengthens the negative rather than
overturning it. Grey is the coverage-only control here, not a model series.

## Numbers behind the figures

| File | Contents |
|---|---|
| `figure1_partial_conditioning.tsv` | per-fraction TM, pLDDT, permuted control, n |
| `figure2_position_and_exactness.tsv` | per-arm TM, identity, diversity |
| `figureS2_tau_sweep.tsv` | per-τ selector mechanics, pLDDT, TM and paired deltas |
| `figure3_dependency_decoding.tsv` | per-arm compute, pLDDT, TM and paired differences vs **each backbone's own** confidence reference |
| `figure4_evaluation_panel.tsv` | every metric in the panel |
| `figureS1_dependency_pilot.tsv` | the full τ sweep |

Every per-condition table carries a `model` column: `ours`, `ours_esm150m`,
`dplm`.

## Method notes a reader should not have to dig for

- **Uncertainty is bootstrapped over the ten proteins, not over structures.**
  Seeds within a protein are repeated draws from one conditioning problem, so
  resampling them would understate the interval. Per-protein means are formed
  first and the proteins are resampled, 10 000 times, percentile interval.
- **A violin and its interval show different things, and both are needed.**
  In figures 2 and 3 the shaded body is the distribution over the fifty
  individual structures; the rule through it is the mean with the 95 %
  bootstrap interval over the ten proteins, which is the uncertainty above.
  The body is therefore almost always wider than the interval. That is
  correct: one describes the samples, the other describes what is known about
  the mean.
- **The figures carry no prose.** Every caption, footnote and annotation lives
  in this file instead of on the axes, so a figure dropped into a manuscript
  brings no text that has to be reconciled with the surrounding paragraph.
  Panel titles are gone for the same reason: the axis labels already name what
  is plotted.
- **Figure 1 nudges its three curves apart on x** (-1.1 / 0 / +1.1 percentage
  points). Undodged they overplot: the from-scratch and frozen-ESM-2
  TM-scores differ by 0.003 at 0 % and 0.006 at 25 %, less than a marker
  width, so the aqua series vanished under the blue one and read as absent
  data. The x values in the tables are the true fractions, not the dodged
  ones.
- **One scoring pass for everything.** All TM-scores come from the v3
  rescoring, which uses one full-length reference-normalised TM-align and one
  deterministic permuted-reference pairing for every condition and all three
  models. The original project's TM numbers cropped the permuted pairs and are
  not mixed in. The frozen-ESM-2 panel is rescored by stage 4 of
  `run/esm_figure_panel.sh` for exactly this reason: the ordinary
  `score_reference_tm` stage uses the older cropped convention, and mixing the
  two would put different measurements on one axis.
- **All three models share one preparation.** `PFC_RESULTS` redirects the
  stage directories but not `results/preparation` or the manifest, so every
  series conditions on the identical ten references, the identical frozen
  masks and the identical five seeds. That is what makes the from-scratch
  series a no-pretrain ablation of the frozen-ESM-2 series rather than a
  differently-conditioned experiment.
- **τ for the probe arms was frozen on the from-scratch checkpoint** and is
  reused unchanged on the frozen-ESM-2 backbone, so the decoding comparison is
  like-for-like across models. It is *not* tuned for the second model and must
  not be described as if it were.
- **pLDDT is a predictor's confidence**, not a measurement of folding,
  stability or function.
- **The DPLM comparison is at equal *requested* iterations (100), not equal
  measured NFE.** DPLM's own sampler resamples internally and reports no NFE,
  so its 91.5 pLDDT point in Figure 1B is a decoding-policy reference, not a
  compute-matched arm.
- **Colour carries the model, shape carries the constraint**, and reference
  levels are neutral grey throughout. The three model hues are categorical
  slots 1-3 and no more: those three are the only subset of the palette that
  clears the ALL-PAIRS colour-vision floors, which is the pairlist that
  applies to these dot plots (worst pair CVD ΔE 12.6, normal-vision 23.0,
  checked with a validator rather than by eye). Slot 4 would fail against the
  orange already in use, so rather than invent a fourth hue, DPLM under its own
  sampler moved to grey — it reports no NFE and is a decoding reference, not an
  arm. Two of the three hues fall below 3:1 against white, so every series is
  also directly labelled and every figure ships its table.

## Known gaps

- Figure 3's arms have no accepted τ behind them: the pilot rejected all of
  them (Figure S1), so these are the pre-registered arms reported as a
  negative, not a tuned method. They also ran at the inert τ = 0.30 — see
  Figure S2, which repeats the comparison at calibrated thresholds.
- Figure S2's arms are explicitly exploratory, and only the from-scratch
  model was run: the frozen-ESM-2 series has no τ sweep. Per `RERUN_V3.md:46`
  generation "is never tuned on final structural outcomes", so no τ is
  selected on the strength of its pLDDT or TM; the sweep is reported whole.
- The 70 % cell exists for the conditioning curve only; it was not run for the
  position, exactness or decoding comparisons, and **was not run at all for the
  frozen-ESM-2 series**, whose figure-1 curve therefore draws a straight
  segment from 50 % to 100 % with no marker at 70 %. That cell lives outside
  the manifest (it was interpolated between saved masks by the v3 rerun path),
  so adding it means running `protein_conditioning.rerun.generate` for the new
  checkpoint — about 10 GPU-minutes, not yet done.
- The frozen-ESM-2 series answers "was the floor the denoiser?" and the answer
  is no. Its masked-identity CE is 0.105 bits better (3.032 against 3.137) and
  every structural endpoint is unchanged within the intervals. It does not
  answer whether a *larger* or *unfrozen* prior would move them; that would
  need a different experiment, and the family channel still cannot enter
  ESM-2 because its vocabulary has no "family known, identity unknown" symbol.
- Every cell is five seeds over ten proteins. Folding at seeds 2-4 was added
  on 2026-12-01 (job 28569827); no sequence was regenerated, so the five-seed
  figures use exactly the samples the original protocol drew.
