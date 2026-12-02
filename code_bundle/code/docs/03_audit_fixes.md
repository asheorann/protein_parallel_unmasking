# External audit, 2026-11-29: what was wrong and what changed

An independent review of the repository raised eleven issues. Ten were real.
One had already been fixed. All are now closed. This file records them so the
same mistakes are not reintroduced, and so the paper's methods section can be
written from a true account of the code.

## The four that would have corrupted results silently

**Conditioning masks were not reproducible.** The per-reference random seed
was derived with Python's `hash()`, which is randomised per interpreter
session, so running preparation twice with the same `--seed` produced
different conditioned positions. Every arm is supposed to see the same mask;
they would not have. Now seeded with sha256, and verified identical across
separate interpreter sessions.

**Placement RMSD compared unaligned coordinate frames.** `kabsch_rmsd`
returned only a scalar, so the "align the whole chain, then read the window"
number was computed from raw coordinates with no superposition at all.
ESMFold's frame and the crystal's frame are unrelated, so it was measuring the
arbitrary offset between two coordinate systems. On two identical structures
in different frames it returned 173 A where the answer is 0. `kabsch_fit` now
returns the fitted coordinates and placement is read out of a single global
superposition. Shape RMSD was always correct, so the primary endpoint was not
affected.

**Structural coordinates were assumed to line up with the sequence.** The PDB
parser returns both coordinates and the structure's own sequence; the code
discarded the sequence and assumed coordinate *i* belonged to residue *i*. One
unresolved residue shifts everything after it, and nothing downstream could
detect it: burial would be attributed to the wrong residues, buried blocks
selected from the wrong windows, local RMSD computed on the wrong regions.
Coordinates are now aligned against the reference sequence, an explicit
residue mapping is stored, and a reference whose structure does not map
completely is excluded from the panel rather than used.

**The analysis loader never saw the primary endpoint.** `primary_rmsd`,
`primary_sse_agreement` and `primary_plddt` were computed by the evaluation
stage and absent from the loader's field list, as were the whole factorization
stage and per-reference diversity. The primary endpoint of Experiment 2 and
the primary mechanism diagnostic of Experiment 3 would both have been invisible
to every analysis and figure. All now load, and
`check_primary_endpoints` verifies that every endpoint named in
`PRIMARY_COMPARISONS` is actually present in the table.

## The three that invalidated comparisons

**The pilot used the final test proteins.** Hyperparameters would have been
chosen on the same ten proteins the paper reports, which is the selection bias
this project has already lost three findings to. `select_references` now picks
both panels in one pass, pilot disjoint from final by construction, and raises
if they ever overlap. The pilot also gains the confidence baseline it was
missing: every acceptance gate is stated relative to it.

**The pilot's choice never reached the final experiment.** Experiment 3's arms
were hardcoded to `probe5`/`probe10` with the ablation fixed at
`probe10_family_hidden`. If the pilot selected five probes with phased
refresh, the final panel would have run something else, and the ablation could
have differed from its own full method in probe count as well as family
information, which would answer neither question. `analysis/pilot_dependency`
now applies the four pre-registered gates, writes `frozen_sampler.json`, and
the manifest is generated from it. The ablation inherits the primary arm's
probe count and schedule automatically. Until the pilot is analysed, the plan
prints a warning that its probe arms are placeholders.

**DAPD was handicapped.** The attention baseline spent a second forward pass
to fetch attention and then cached it for ten steps. The published method
spends no extra evaluation and has fresh attention every step, so the baseline
was being weakened in our favour on the one axis this project claims to care
about. Attention now comes from the same call that generates, rebuilt every
step, at zero extra evaluations. Its extraction time is recorded separately,
because evaluation-free is not the same as free.

## The three about cost and correctness

**Probing ran the model twice on inputs it had already seen.** Each refresh
recomputed the baseline distribution and then recomputed the same logits again
to choose probe residues, both identical to the pass the sampler had just
made. Measured budgets were 170/220/233/328 against a plan of
150/200/195/290. The sampler now passes its logits in, and
`tests/test_compute_budget.py` checks every arm against the design's table.
The family-hidden ablation still needs one baseline pass per refresh, because
hiding the labels genuinely changes the input, and it is computed once.

**The smoke test crashed, and could pass while reporting failure.** Its default
mask id was a pre-rename string, so it raised `KeyError` immediately. It also
computed whether the dependency arms fire and left that out of the pass
criterion. Fixed, and the two kinds of check are now separated: the technical
gate says the code runs correctly, and a scientific warning says when an arm
is inert. An inert arm is a finding for the pilot, not a build failure.

**Exact-residue arms had no constraint check.** Compliance was only written for
family conditioning, so the exact control had no sanity check at all. Both
kinds now report `constraint_satisfaction`, and either falling below 1.0 voids
the run.

## Already fixed before the audit

The factorization diagnostic selected `cells[:10]`, which is the first two
references five times each rather than one seed from each of ten. It had been
changed to select by seed identifier a few hours earlier; both it and the
folding stage now share one subset rule in `evaluation/stage.subset_by_seed`.

## Two things the audit was right to flag that are not bugs

Rescaling attention to [0, 1] does not make a threshold comparable with one in
total-variation space. The attention arm now takes its own `tau_attention`,
tuned separately under the same pilot protocol.

Every RMSD here is C-alpha RMSD. No N, C or O atom is used anywhere, so none of
it may be written up as backbone RMSD.


---

# Second audit round: runability and scope

A follow-up review raised ten further points. All were real. All are closed.

## The one that invalidated a result

**Experiment 4 budgeted one set of positions and committed another.** The
sampler asked `entropy_group_size` how many positions the entropy budget
allowed, threw away the positions it had chosen, and then committed the
top-k by Gumbel-perturbed confidence instead. Those are different sets. With
a 1-bit budget the rule might admit two positions carrying 0.2 and 0.3 bits
while the sampler committed two carrying 1.8 and 2.0, so the entropy
constraint held on nothing that was actually written, and the experiment's
whole claim rests on that constraint.

Fixed by making the function return the positions and the sampler commit
them. The walk is now in confidence order with the entropy budget as the
stopping rule, which is EB-Sampler's own formulation. Each step records
`group_entropy` and a `within_budget` flag so a violation would show up in
the log rather than being assumed away. The old name survives as a
deprecated alias and a unit test now checks that a high-entropy head cannot
be smuggled in by confidence order.

## Reproducibility and correctness

**Results were skipped on filename alone.** A condition whose file existed
was skipped even if that file came from a different checkpoint, a different
threshold or a rebuilt mask set, so two configurations could silently mix in
one table. Each file now carries a fingerprint of its checkpoint, mask seed,
family table, step count and threshold, and a mismatch forces a rerun with
the reason printed.

**Output was written once, at the end of a condition.** Fifty sequences lost
because a job died on the forty-ninth. Now written after every reference,
with a `complete` flag, and an incomplete file is redone rather than trusted.

**The driver never checked the checkpoint's family table.** Only the smoke
test did. A wrong checkpoint would not crash: it would generate confidently
under a binding rule derived from a different partition and produce numbers
that look fine and mean nothing. The driver now asserts it on every run.

**GPU timing did not synchronise.** CUDA is asynchronous, so `time.time()`
around a model call measures when work was queued, not when it finished, and
dependency-scoring time was systematically understated in exactly the
comparison this project cares about. All timing now goes through a
synchronising clock.

**The panel could silently shrink.** Fewer than ten references changes every
effect size and every resolvable-effect calculation. Preparation now refuses
to continue unless `--allow-short` is passed deliberately.

## Plumbing

`requirements.txt` listed only torch, transformers and numpy, while the code
imports `tmtools` for TM-align and `matplotlib` for figures. Both added, with
the deliberately absent tools named as absent.

`run/experiment1_gate.sh` called `fold_structures`, which is the previous
project's scorer and takes that project's file format. It now calls
`fold_conditions`, then reference TM-score, then the gate analysis.

## Scope, which was the fairest point

The plan had grown past what was agreed. Every condition is now tagged:

| scope | cells | sequences | what it is |
|---|---|---|---|
| required | 12 | 600 | Pranam asked for it by name |
| design | 12 | 600 | in the team's design document |
| extension | 8 | 400 | added during implementation |

`--scope required` runs the 600 that deliver what was agreed. The extensions
are `margin`, `experiment3_high` and `experiment4`, and they are the first
things to cut. Deferring Experiment 4 entirely is a defensible call: it is
the most novel piece and the least owed to anyone.


---

# Third audit round

Nine further points, all real, all closed. The reviewer ran the samplers
against a synthetic checkpoint and counted forward passes with PyTorch hooks;
their counts matched the budget tracker exactly once the crash below was
patched.

## The crash

**DAPD raised `UnboundLocalError` immediately.** When the attention path was
moved into the generation forward pass, a string replacement silently failed
to match and left the old model-calling block inside the new function, which
no longer receives `model`, `ids`, `layers` or `budget`. The function is now
what its name says: it processes attention tensors it is handed. Verified by
reading the body back and checking that it references nothing outside its
three parameters.

The lesson is narrow and worth recording: a replacement that does not match
fails quietly. Every edit of this kind now gets read back.

## The validity issue the previous round only half fixed

**The pilot still ran on the final proteins.** Preparation was selecting a
disjoint pilot panel and writing `pilot_references.json`, but nothing ever
built masks for it and the driver always loaded `masks.json`, so the pilot
generated 50 sequences on the ten final references instead of 15 on the three
pilot ones. Half a fix is worse than none here, because the file existed and
looked like the problem was solved.

`run/prepare.sh` now builds both mask sets, and the driver and the
factorization stage select `pilot_masks.json` automatically when the pilot is
selected, failing with instructions if it is absent.

## Two gates that were measuring the wrong thing

**Cache coverage was unachievable as defined.** It was computed over every
masked pair, and ten probes on 200 masked positions can only ever measure
about 5 % of those; measured directly, the best case is 0.098 against a gate
of 0.10. The gate would have rejected every configuration for arithmetic
reasons. Replaced with DECISION coverage, the share of reveal decisions that
dependency actually informed, with candidate coverage reported alongside and
global coverage kept as a description rather than a gate.

**The confidence-cost gate used a quantity that is not a probability.** It
read `mean_conf`, which is the Gumbel-perturbed log-softmax score used for
ranking. The sampler now also records the model's clean probability for the
residue actually written, and the gate uses that.

## Hardcoding that would have survived the pilot and broken the analysis

The primary statistical comparisons and the figure ordering both named
`probe10` and `probe10_family_hidden` literally. If the pilot chose the
phased configuration, the experiments would have run correctly and every
downstream comparison and figure would have looked for conditions that do not
exist. Comparisons are now generated from the frozen choice, and figures read
their sampler list from the manifest.

The frozen file now also stores the thresholds, including a separate one for
the attention arm, and the driver reads both from it. Previously
`tau_attention` existed in the sampler and nothing ever supplied it, so DAPD
and the probe arm shared an operating point despite the code's own comment
saying they must not.

Figures 5 and 8 were pooling pilot and final conditions. They are separated:
the pilot is a different set of proteins and putting them on the same axes
makes a validation set look like part of the test panel.

## Evaluation ignored the mapping preparation had worked out

Preparation aligns each reference's sequence to its coordinates and stores an
explicit `residue_mapping`, and both structural evaluators then indexed
`ca[:length]` straight into the PDB, which reintroduces exactly the offset the
mapping exists to correct. Both now read through the mapping, with unmapped
positions as NaN rather than as a silent shift.

## Ordering

The pilot acceptance analysis needs the factorization stage, and the
documented order ran it afterwards, so every configuration would have failed
the factorization gate as undefined. `run/pilot_dependency.sh` now runs the
four steps in order, and the analysis stops with instructions if the stage is
missing.


---

# Fourth audit round

Five points, all real, all closed. Two of them are mine from round three.

## The loader dropped the metrics round three added, again

The sampler computed decision coverage, candidate coverage and the clean
committed probability; the generated files stored them; `load_results.py`
read none of the three. The pilot analysis therefore saw `None`, treated it
as zero, and would have rejected every configuration with a reported coverage
of 0 % against measured values of 39 % to 93 %.

This is the same failure as the primary-RMSD one two rounds earlier, and I
fixed that instance without fixing the cause. The loader now lifts every key
of each sequence's `summary` and `budget` wholesale instead of through a
hand-maintained tuple, so a metric the sampler records is reachable without
this file being edited. A list that has to be updated whenever a metric is
added is a list that will be out of date.

## The acceptance test failed open

`cost is None or not np.isfinite(cost) or cost <= threshold` meant a missing
confidence measurement SATISFIED its own criterion. Every gate now fails
closed, and a missing measurement produces `incomplete` rather than a pass or
a failure.

## Incomplete results were read as conclusions

The analysis checked that some factorization result existed, not that every
arm had one on every pilot protein, so a diagnostic that had not finished
read as a rejection. There is now a per-arm completeness check and three
distinct outcomes:

| status | meaning |
|---|---|
| incomplete | required measurements are missing; nothing is concluded |
| rejected | measurements are complete and nothing clears the gates |
| accepted | a configuration cleared all four |

Worth stating because it is easy to conflate: rejected does not mean the
mechanism is inert. An arm can change reveal decisions constantly and still
not improve factorization enough to justify its cost, and that is a different
finding from one that never fires.

## A failed pilot left the old choice in place

`frozen_sampler.json` was only written on success, so a later failing pilot
left the previous configuration on disk and the final experiment would have
used it. The status is now recorded separately, a non-accepted pilot renames
the frozen file to `.stale`, and the generation driver refuses to run the
probe arms unless the status says accepted. `--ignore-pilot-status` overrides
it deliberately.

## NaN coordinates would have crashed, not just returned NaN

Unmapped positions were filled with NaN and handed to the alignment routines.
Tested directly, that does not produce a NaN result: `numpy.linalg.svd` raises
`LinAlgError: SVD did not converge`. Both evaluators now align only positions
where both structures have coordinates, and record how many were used.

Reference selection already excluded incomplete and unmapped candidates, so
this should never trigger. The filtering is there because a structural number
that silently becomes NaN, or a stage that dies at hour six, is worse than one
that is simply absent.


---

# Fifth audit round

Ten points, all real, all closed.

## The dangerous one: stale evaluation results

Every scoring stage skipped a condition whose output file existed, with no
check that the file described the current sequences. Generate 50 proteins,
fold them, change a threshold, regenerate: the sequences change, the folded
file still exists, the stage skips it, and structural metrics from the old
sequences get reported against the new ones. Nothing in any output looks
wrong.

Generation files already carried a fingerprint. Each stage file now records
the fingerprint of the generated file it scored, and a stage reruns whenever
that has moved, printing which fingerprint it had and which it wanted.

## Fingerprints that did not cover what changes results

The fingerprint hashed the checkpoint's path, parameter count and validation
loss, the mask seed, and the probe threshold. It did not hash the weights
themselves, the mask contents, or the attention threshold. Two checkpoints
can share a path and a parameter count and hold different tensors; a rebuilt
mask file can share a seed and different positions.

Now included: a cheap digest of every weight tensor's shape and summary
statistics, a digest of the actual selected positions and supplied labels for
that condition's mask, and `tau_attention`.

## The factorization stage could not serve both panels

`run/evaluate.sh` called it with `--experiment experiment3 pilot`, and the
mask selection only chose the pilot's masks when the pilot was the sole
selection. The pilot's references are different proteins, so either mask set
is missing half the reference ids. The stage now refuses a mixed call with
instructions, and the script runs the panels separately.

It also now scores the confidence baseline from Experiment 1 explicitly. The
primary mechanism endpoint is the difference between the confidence arm's
factorization error and the dependency arm's, and the control was not being
scored, so the contrast could not have been computed at all.

## A broken constraint now stops the run

Constraint satisfaction below 1.0 printed a warning and carried on. Hard
binding guarantees 1.0, so anything less means the binding or pinning path is
broken and every sequence in that condition is void. Continuing fills the
results tree with numbers that look fine. It raises now.

## Smaller, and all real

Sequence evaluation read `family_compliance`, which the driver stopped
writing for exact-residue arms when both kinds started reporting
`constraint_satisfaction`, so the exact controls had no compliance value. It
reads the right field with the old one as a fallback.

Interrupted conditions restarted from zero. They resume, keeping references
whose seeds all landed, and only when the fingerprint matches: resuming into
a file written under a different configuration would splice two
configurations into one result.

The smoke test printed forward-pass counts without asserting them, and
covered neither the family-hidden path nor exact-residue pinning. It now
asserts the budget for all nine arms against the design table and exercises
both paths.

The pilot summary used a hardcoded ten references and reported 350 sequences
for a three-protein panel. It reads each panel's own size and reports 105.


---

# Sixth audit round

The reviewer ran the complete pilot this time, all seven conditions plus the
factorization replay, on a synthetic checkpoint. Everything generated and
scored; the acceptance analysis then refused to finish. Ten points, all real,
all closed.

## The blocking bug, and it was mine from round five

`REQUIRED_METRICS` was a flat tuple applied to every sampler, and it demanded
decision coverage and firing fraction from the confidence and margin arms.
Those arms estimate no dependencies, so the metrics do not exist for them,
and a completely successful pilot reported as incomplete.

Requirements are now per sampler. Baselines owe the committed probability and
the factorization error, which is what the probe arms are measured against;
only the probe arms owe dependency diagnostics.

## The completeness check was circular

It derived the expected references and samplers from whatever results
existed, so a job that died after one protein and two samplers would have
described itself as a complete experiment. Expectations now come from
`pilot_references.json` and the manifest's pilot conditions, and a NaN counts
as missing rather than present, since a check for `None` lets NaN through.

## Invalid results were written as complete

The constraint check raised, but only after `complete` had been written to
disk. A rerun would skip that file on a matching fingerprint and the scoring
stages would score it. Validation now happens first, a violation records
`complete: false` and `valid: false`, and both the scoring stages and the
analysis loader refuse such a file.

## The checkpoint digest could collide

It hashed each tensor's sum, absolute sum and standard deviation. Tensors
[1, 2, 3] and [3, 2, 1] share all three, and the reviewer demonstrated two
different checkpoints producing an identical digest. Replaced with SHA-256 of
the checkpoint file, computed once per run.

The generation fingerprint also now includes the seeds, temperature, ranking
mechanism, binding setting, sequence length and the full sampler spec, none
of which it covered.

## Stage fingerprints ignored the stage's own settings

Folding with `--seeds 0` and then with `--seeds 0 1` skipped the second run:
the sequences had not changed, so the stage considered itself current, and
half the requested structures were never produced. Each stage now fingerprints
its input AND its own arguments.

And the analysis loader was bypassing that protection entirely, combining a
generation fingerprinted `new` with a factorization result fingerprinted
`old` and reading generations marked incomplete. It now excludes both and
prints what it excluded and why.

## Smaller

`--force` defeated the skip but `run_condition` still resumed the finished
references, so it did not actually regenerate. It now defeats both.

The dynamically built family-hidden ablation added ten baseline evaluations
to its NFE estimate regardless of schedule; the phased schedule refreshes 19
times. The measured accounting was always right, the manifest estimate was
not.

`run/experiment3_dependency.sh` still demanded a manual `TAU` and ran the
optional high-conditioning cell by default. Thresholds come from the frozen
pilot file now, and the extensions are opt-in in both run scripts.

# Seventh audit round

Four items. One was a crash, one was mine from round six, and two were
standing cautions that are now actual changes.

## The blocking bug, mine again: `NameError: cp`

`generate_sequences.py` crashed with `NameError: name 'cp' is not defined`
the moment it finished its first condition, which under `set -e` killed every
run script. Two of my round-six edits had collided: one deleted the line that
built `cp`, the other moved `complete = True` above the validation that reads
it. Rather than patch a region I had already patched twice, I rewrote the
whole tail of `run_condition`, and the order is now spelled out in a comment
because getting it wrong is what put an invalid condition on disk looking
finished: compute, validate, **then** mark complete.

Two undefined-name bugs in three rounds is a pattern a test can close, so
`tests/test_no_undefined_names.py` runs pyflakes over the package and fails on
any undefined name or unused local. I confirmed it catches this one by
reintroducing the bug and watching it fail, then restored the file. It also
flagged two dead locals, which are gone.

## Per-seed completeness

The pilot completeness checker asked whether each reference had a valid
measurement somewhere, not whether every required seed had one. A panel where
seed 0 was complete and seed 1 was missing read as complete, and the pilot
would have been accepted on half its data. It now checks every
`(reference, seed)` pair and names the gaps as `reference/seed1`. The
factorization replay keeps its own narrower seed set, since running it on a
subset is a deliberate design choice rather than a gap.

## Evaluation fingerprints now hash the sequences

A stage's fingerprint recorded the generation *configuration*, so two runs
with matching settings but different outputs were indistinguishable to it. It
now hashes the actual sequences — reference, seed and residues — alongside the
config and the stage's own arguments. It costs a few milliseconds and removes
the only remaining way for a cached score to belong to sequences other than
the ones on disk. The operational advice stands anyway: generate production
results into a clean directory.

## Truncated reference domains — now fixed, not just recorded

Earlier rounds recorded this as a caution rather than a change: reference
preparation took the first 200 residues of every longer domain, and a fragment
of a domain need not fold independently into the conformation its structure
shows. It is now fixed properly.

`annotate_residues` keeps a domain **complete** whenever its own length is
within 40 residues of the 200-residue target, and only cuts domains longer
than that. `select_references` orders each stratum so complete domains are
taken first, reaching a truncated one only when a stratum has too few, and the
report names every such substitution. Because lengths now vary, the
Experiment 2 budget is derived per reference from its own L, with the leftover
placed as one shorter remainder block, so all four block sizes still specify
the same number of positions on the same reference. At L=200 the plan is
byte-identical to the fixed plan it replaces.
