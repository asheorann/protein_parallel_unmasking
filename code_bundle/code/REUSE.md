# What came from the previous repo, and what changed

The previous project's code was run by the team and its numbers are published
in its own reports, so it is copied here rather than rewritten. Anything
modified is listed with the reason.

## Verbatim, except for import paths

| here | came from |
|---|---|
| `protein_conditioning/alphabet.py` | `core/alphabet.py` |
| `protein_conditioning/data.py` | `core/data.py` |
| `protein_conditioning/sample_ref.py` | `core/two_level/sample.py` |
| `protein_conditioning/metrics.py` | `core/metrics.py` (holds the per-sequence pTM fix) |
| `protein_conditioning/dist_metrics.py` | `conditioning/metrics.py` (FPD, MMD, NSR floors) |
| `protein_conditioning/stats_ref.py` | `core/analysis/report.py` (bootstrap paired contrasts) |
| `protein_conditioning/evaluation/sse.py` | `conditioning/analysis/sse.py` (CA-geometry SSE, validated at AUC 1.000) |
| `protein_conditioning/evaluation/reference_tm.py` | `conditioning/experiments/reference_tm.py` |
| `protein_conditioning/evaluation/fold.py` | `core/run_score.py` |
| `protein_conditioning/preparation/fetch_structures.py` | `conditioning/patterns/fetch_cath_domains.py` |
| `protein_conditioning/preparation/designed_patterns.py` | `conditioning/patterns/designed.py` |

Import rewrites only: `core.X` to `protein_conditioning.X`, `conditioning.X` to the new path,
and one `sys.path` depth fix in `eval/fold.py` and `stats_ref.py` because the
files moved one level in the tree. No logic touched.

## Modified

**`protein_conditioning/model.py`** from `core/two_level/model.py`. Three additive changes, all
opt-in, all defaulting to the previous behaviour byte for byte:

- `Block.forward(..., return_attn=False)` can return attention weights. Needed
  for the DAPD baseline. The default path still passes `need_weights=False`.
- `MDM.trunk(..., attn_layers=None)` can collect attention from chosen layers.
  Which layers is a parameter, not a constant, because DAPD's choice was tuned
  on text models and must not be assumed to transfer.
- `MDM.forward(..., attn_layers=None, allow=None)`. `allow` is an extra
  per-position restriction on top of binding, which is how a conditioned
  position can be narrowed below its full family without retraining, down to a
  single residue. That is the granularity ladder and the exact-residue
  interface in the same mechanism.

Nothing else changed, so the checkpoint loads unmodified and any previous
number reproduces by calling the model the old way.

## Ported, not copied

**`protein_conditioning/sampling/probes.py`** reimplements the dependency probing from
`idea_a_contacts/signals/dependency.py`. The original is kept at
`protein_conditioning/sampling/_dependency_dplm_reference.py` for reference but does not run
here: it is written against DPLM, so it needs a tokenizer, banned-token ids
and CLS/EOS offsets that the two-level model does not have. The measured
quantity is the same, D[i,j] as a total-variation shift, and the new version
adds batching and the nested-mask invariant during probes.

`protein_conditioning/_run_generate_reference.py` is `core/two_level/run_generate.py`, kept
because it documents the cell format that `eval/fold.py` and `eval/reference_tm.py`
expect. It is not part of the new pipeline.

## Data that shipped with the zip and is reused directly

`data/clustered_cath/devcand_ids.txt`, `heldout_patterns.json` and
`heldout_sel.json`: the 128 held-out CATH S35 domains and their mapping to CATH
domain ids. Phase 0 selects the ten references from these, so the panel is a
subset of the set the previous results were measured on.

`ckpt/clustered_cath/*.json` are the training sidecars. **The `.pt` weights are
not in the zip and must be copied from the cluster.**

## Validated against known numbers

`protein_conditioning/sampling/bits.py` reproduces the previous project's information figures
exactly on the 128 held-out domains: H(family) = 2.421 bits per position and
484 bits for a full 200-position pattern. That is the check that the bits
accounting here and the bit-matching in the previous comparisons mean the same
thing.
