# Evaluation and figures

Six scoring stages and eight figures. Every stage reads
`results/generated/<condition>.json` and writes `results/<stage>/<condition>.json`,
so stages are independent, resumable and skip-by-default. A stage that dies can
be resubmitted; nothing is overwritten without `--force`.

```
generated  ->  folded            ESMFold pLDDT, pTM, pAE, per-residue pLDDT   GPU
           ->  reference_tm      TM-score against the deposited structure     CPU
           ->  sequence_metrics  constraint satisfaction, identity, diversity CPU (+GPU for pppl)
           ->  local_structure   local RMSD and secondary-structure agreement CPU
           ->  factorization     the post-hoc parallel-commit diagnostic      GPU
```

```bash
python -m protein_conditioning.evaluation.fold_conditions --experiment experiment1 --seeds 0 1
python -m protein_conditioning.evaluation.score_reference_tm --experiment experiment1
python -m protein_conditioning.evaluation.sequence_metrics --experiment experiment1 --no-perplexity
python -m protein_conditioning.evaluation.local_structure --experiment experiment2
python -m protein_conditioning.evaluation.factorization_error --experiment experiment3
python -m protein_conditioning.analysis.load_results        # what has been computed
python -m protein_conditioning.analysis.figures             # all eight figures
```

---

## The four decisions that make these numbers comparable

### Expensive stages score a subset, chosen by seed

`--seeds 0 1` keeps two of the five seeds in every condition: 20 structures
per condition, all ten references. `--seeds 0` keeps one per reference, ten
sequences, which is what the replay-based factorization diagnostic uses.

The rule lives in one place, `evaluation/stage.subset_by_seed`, and selection
is by seed identifier and never by position in the file. Cells are written in
reference order and then seed order, so "the first ten" would be two
references five times each and the other eight thrown away. Selecting by seed
keeps every reference and drops only repeats.

Pass the same seed ids to every stage and every condition, and choose them
before looking at any generated sequence. Scoring the promising sequences, or
a different subset per condition, makes conditions incomparable.

Sequence-level metrics use all five seeds, because they are cheap and because
diversity is defined across the five outputs of one reference.

### Local structure is read on SHARED windows

This is the one that bit us. Each condition has its own conditioned blocks, so
the obvious implementation evaluates each arm on its own regions, and then the
block-1 arm and the block-10 arm are being measured on different parts of the
protein. That comparison is meaningless, and section 3.9 of the design forbids
it explicitly.

So preparation freezes one set of windows: the five 10-residue blocks of
`fraction25_random_block10_family`, stored in `masks.json` as
`evaluation_regions`. Every arm of the primary comparison is read on those same
windows, including block-1 and unconditional. `local_structure.py` reports
`primary_rmsd`, `primary_sse_agreement` and `primary_plddt` on the shared
windows, and keeps each condition's own-block numbers as a secondary column.

`primary_rmsd` is the primary endpoint of Experiment 2.

### Local RMSD is reported two ways, and they mean different things

Shape: align the window on its own, then measure. Placement: align the whole
chain, then measure the window. A region can have the right shape in the wrong
place, and conflating the two hides exactly that. Windows shorter than four
residues get no geometry at all, only secondary-structure agreement and pLDDT,
because superposition on three points is not interpretable.

### Factorization error is measured once, identically, for every method

Each sampler keeps its own dependency estimates, over different pairs, by
different procedures. Comparing those cached scores across methods would
compare the procedures rather than the outcomes. So the diagnostic is a
separate stage that replays each trajectory from the sampler's log and applies
one procedure:

    for each j in a committed group S:
        TV( p(x_j | state),  p(x_j | state with S\{j} written) )

Zero means the group factorised and committing it in parallel cost nothing. The
replay is exact because the sampler logs every committed group and the tokens
it wrote. Single-position steps are skipped: with one member there is no joint
to factorise, and counting them would dilute the number with structural zeros.

This is the primary mechanism diagnostic. A method can reduce it and still not
improve the protein, and that is an informative result, not a failure: it
separates "the mechanism does what it claims" from "what it claims is worth
having".

---

## Statistics

Ten references, five seeds. The seeds are repeated draws on the same
conditioning input, not independent observations of the method, so **the
effective sample size is ten**. Every comparison runs on the ten per-reference
means.

`analysis/statistics.py` provides:

- `paired_bootstrap` resamples REFERENCES and reports the paired difference,
  its interval, a sign-flip p-value, and how many of the ten references point
  the same way. A four-to-six split with a significant mean is worth knowing
  about.
- `resolvable_effect` is the smallest paired difference detectable at 80 %
  power. Print it next to every contrast; a null is only informative once the
  reader knows what size of effect would have shown up.
- `variance_split` says whether spread is between proteins or between seeds,
  which answers whether more seeds or more proteins would help.
- `success_fraction` reports the share above a threshold alongside the mean,
  and flags bimodality. The previous project's conditioned distributions were
  bimodal, with almost nothing in the middle band, so the mean fell between the
  modes and described no actual sequence.

The seven confirmatory comparisons are named in `experiment_plan.py` as
`PRIMARY_COMPARISONS` and written into the manifest before generation, so a
favourable cell cannot be promoted to a headline afterwards. Everything else is
secondary or exploratory and is reported as such.

---

## The figures

All eight from section 11 of the design. Each degrades: a panel whose stage has
not run is left empty with a note, so this is runnable from the moment
generation starts.

| figure | what it shows |
|---|---|
| 1 | the reference panel: family pattern, burial, secondary structure, the frozen evaluation windows |
| 2 | conditioning percentage against TM-score, pLDDT, identity and diversity |
| 3 | block size by selection strategy, with the primary comparison marked |
| 4 | families against exact residues: identity on x, TM-score on y |
| 5 | the two dependency signals, and the factorization-error ranking |
| 6 | cache coverage, displacement and fallbacks through generation, both refresh schedules |
| 7 | the final decoding benchmark |
| 8 | quality against forward passes and against runtime |

Each figure also writes a `.md` table of its own numbers. That is partly for
the paper and partly an accessibility requirement: three of the eight palette
colours fall below 3:1 contrast on white, which obliges a readable alternative
to colour.

The palette is the one from the previous project, re-validated: it passes the
lightness band, chroma floor, colourblind separation and normal-vision checks.
Series colours are assigned by NAME in a fixed order, so filtering a figure
never repaints the surviving series. Within a figure, two different encodings
never share a colour, and no panel has two y-scales.
