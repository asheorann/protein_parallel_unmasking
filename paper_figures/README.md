# Paper figures — partial chemical-family conditioning

Figures for the CIS6270 project-2 write-up, built to the structure Pranam set
out in `pranam_guide.docx` and adding **DPLM-150M as an external baseline**.

The scripts read the repository's own stage outputs and write only into this
directory; they regenerate nothing and recompute no metric a second way. They
were developed outside the repository and copied in with the finished figures.

```
cd paper_figures
../venv2/bin/python make_figures.py --repo .. --rerun rerun_v3_5seed
```

`results/rerun_v3_5seed/` (the five-seed folding outputs these figures read)
is 190 MB and is **not** committed; regenerate it with
`bash run/rerun_v3.sh` plus the five-seed fold described in "Known gaps".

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
[+0.099, +0.309]. (B) Mean pLDDT. Conditioning costs the baseline confidence
monotonically even as it moves toward the reference fold (+16.3 pLDDT
[+7.8, +25.4] from 0 % to 100 % for our model is a recovery from a far lower
floor, not a gain over DPLM's unconditioned 86.5).

**Figure 2. At 25 % conditioning, position choice does not matter, and
exactness helps only the model that was not trained on the interface.** Same
ten proteins and five seeds, all at 25 % of positions supplied. (A) TM-score
and (B) identity to the reference sequence. Buried-core positions are
indistinguishable from random positions for either constraint type (ours,
family: -0.004 TM [-0.014, +0.008], paired over proteins). Replacing the
chemical family with the exact residue at the same positions lifts DPLM-150M
by +0.145 TM [+0.033, +0.275] but leaves our model unchanged, -0.008
[-0.015, +0.000] - a trained family channel already extracts what those
positions carry, while a zero-shot model needs the literal residue. Identity
to the reference roughly doubles under the exact constraint for both models,
which is the sequence freedom the coarser constraint buys.

**Figure 3. No decoding rule beats confidence at its own compute.** All arms
use one model, one checkpoint and the identical 25 % constraint; the arm label
carries the forward passes per sequence, counting dependency-scoring calls as
Pranam required. Grey marks the matched-compute confidence controls at 150 and
200 passes. Blue band and dashed line: the confidence reference at 100 passes;
dotted orange: DPLM-150M at the same requested iterations. (A) pLDDT, the
endpoint the protocol prioritises here, and (B) TM-score. Every arm lies inside
or below the reference interval on TM; the largest pLDDT effect is +0.95
[+0.33, +1.56] for dependency scoring with 5 probes, bought with 1.5x the
compute, and random order *loses* 1.36 [0.30, 2.55]. The family-hidden
ablation returns bit-identical sequences and decoding trajectories to the arm
it ablates (50 of 50, from the repository's own CPU audit), so the family
channel contributes nothing to the dependency probe while costing ten extra
passes.

**Figure 4. The focused evaluation.** Constraint satisfaction is exactly 1.0
wherever a constraint exists (0 % omitted: nothing is constrained there).
Identity rises and diversity falls with the conditioning fraction, by almost
the same amount for both models, so the constraint is doing the same work in
each. Runtime is wall-clock per sequence on one A100.

**Figure S1. Why the dependency arm is reported as a negative.** (A) The pilot
threshold sweep: every τ, including the four calibrated from the measured
dependency distribution, moves the independent-set error the wrong way, far
below the pre-registered +10 % acceptance gate; the coverage-only and
shuffled-dependency controls bracket the measured signal rather than being
beaten by it. (B) Attention predicts measured pairwise dependency no better
than plain separation along the sequence does. This panel uses the pilot's
three proteins and seed 0, as the protocol specifies.

## Numbers behind the figures

| File | Contents |
|---|---|
| `figure1_partial_conditioning.tsv` | per-fraction TM, pLDDT, permuted control, n |
| `figure2_position_and_exactness.tsv` | per-arm TM, identity, diversity |
| `figure3_dependency_decoding.tsv` | per-arm compute, pLDDT, TM and paired differences vs the confidence reference |
| `figure4_evaluation_panel.tsv` | every metric in the panel |
| `figureS1_dependency_pilot.tsv` | the full τ sweep |

## Method notes a reader should not have to dig for

- **Uncertainty is bootstrapped over the ten proteins, not over structures.**
  Seeds within a protein are repeated draws from one conditioning problem, so
  resampling them would understate the interval. Per-protein means are formed
  first and the proteins are resampled, 10 000 times, percentile interval.
- **One scoring pass for everything.** All TM-scores come from the v3
  rescoring, which uses one full-length reference-normalised TM-align and one
  deterministic permuted-reference pairing for every condition and both
  models. The original project's TM numbers cropped the permuted pairs and are
  not mixed in.
- **pLDDT is a predictor's confidence**, not a measurement of folding,
  stability or function.
- **The DPLM comparison is at equal *requested* iterations (100), not equal
  measured NFE.** DPLM's own sampler resamples internally and reports no NFE,
  so its 91.5 pLDDT point in Figure 1B is a decoding-policy reference, not a
  compute-matched arm.
- **Colour carries the model, shape carries the constraint**, and controls are
  neutral grey throughout. The palette was checked for colour-vision
  separation; both non-blue hues fall below 3:1 against white, so every series
  is also directly labelled and every figure ships its table.

## Known gaps

- Figure 3's arms have no accepted τ behind them: the pilot rejected all of
  them (Figure S1), so these are the pre-registered arms reported as a
  negative, not a tuned method.
- The 70 % cell exists for the conditioning curve only; it was not run for the
  position, exactness or decoding comparisons.
- Every cell is five seeds over ten proteins. Folding at seeds 2-4 was added
  on 2026-12-01 (job 28569827); no sequence was regenerated, so the five-seed
  figures use exactly the samples the original protocol drew.
