# The frozen ESM-2 identity channel

Why there is a second backbone, what changed, and what must not be claimed.

---

## The problem this fixes

The from-scratch denoiser (`ckpt/clustered_cath/dms6.pt`, 38 M params, 12
layers x 512, 20 k steps, 75 GPU-minutes) removes about **1.2 of the 4.3 bits**
per masked residue: masked-identity CE 2.174 nats = 3.14 bits against a
4.32-bit uniform baseline. The consequence shows up in every structural
endpoint below full conditioning:

| conditioned | pLDDT | Ref-TM | designs above TM 0.5 |
|---|---|---|---|
| 0 % | 35.8 | 0.281 | 0 % |
| 10 % | 34.4 | 0.260 | 0 % |
| 25 % | 33.0 | 0.288 | 0 % |
| 50 % | 32.9 | 0.281 | 0 % |
| 100 % | 44.6 | 0.521 | 45 % |

Pranam's central question is whether partial family constraints preserve the
reference fold while allowing sequence variation. At the 25 % anchor he asked
for, nothing folds either way, so the question was being asked on a floor: the
position-selection and decoding comparisons were measuring arms against each
other at the unconditional background. The sequence prior, not the
conditioning protocol, is what is missing.

## What changed, and what deliberately did not

The identity channel becomes a **frozen** ESM-2-150M
(`facebook/esm2_t30_150M_UR50D`, 640-dim, 30 layers, 148 M params, never
updated). Its hidden states are projected into the existing trunk:

```
ids (aa or ID_MASK -- the live diffusion state)
  |
  +-- frozen ESM-2-150M  (eval, requires_grad_(False))   ->  h (L, 640)
  |        \-- Linear(640 -> 512)                 [trainable]
  +-- fam_emb(family | FAM_MASK)                  [trainable, unchanged]
  +-- pos                                         [trainable, unchanged]
        v  (sum)
  12 x Block(d=512, heads=8)                      [trainable, unchanged]
        v
  id_head (family-bound), fam_head                [unchanged]
```

Unchanged on purpose: corpus (158,590 homology-purged SwissProt sequences),
length filter, three-state corruption, `gamma=2.0`, binding, steps, batch,
lr, warmup, cosine schedule, grad clipping, seed, references, masks, and the
`(ids, fam, pad_mask) -> (id_logits, fam_logits)` interface. Because the
interface is identical, **no sampler, selector, probe or evaluation stage
needed editing**, and the from-scratch model remains a clean no-pretrain
ablation on the identical frozen masks rather than a differently-trained
model.

`esm2_t30_150M_UR50D` was chosen for parameter parity with the DPLM-150M
baseline arm, so the three backbones in the paper are comparable in size:
38 M trained from scratch, 150 M frozen + 38 M trained, 150 M fully
pretrained as a diffusion LM.

## The leakage rule

**ESM-2 must see exactly the mask the diffusion state has.** Embeddings are
never precomputed per sequence. Feeding it the native sequence and asking the
trainable head to predict masked identities hands it the answer: every
masked-position metric would be void and the structural numbers would look
excellent. So `FrozenESM2.embed` is called with the live `ids` on every
forward, `ID_MASK` maps to ESM-2's `<mask>`, and
`tests/test_esm_hybrid.py` asserts that no amino-acid token ever reaches the
encoder at a masked position. That test is a precondition of
`run/train_esm_hybrid.sh`, not an optional check.

## Two honest limitations

**The family channel cannot enter ESM-2.** Its vocabulary has no "family
known, identity unknown" symbol -- that third state is the project's
contribution and has no pretrained counterpart. The family channel therefore
enters the trainable trunk as `fam_emb`. Early in a trajectory, when nearly
everything is masked, ESM-2's input is almost all `<mask>` and the family
channel plus position do almost all the work; the pretrained prior earns its
keep only once identities commit. If the new model helps, expect the gain to
be concentrated in the middle and late trajectory.

**Cost.** Because nothing can be precomputed, every model call drags a frozen
148 M forward behind it -- generation steps and dependency probes alike, since
a probe writes a residue and so changes the encoder's input. `Budget` records
`frozen_calls` and `frozen_seconds` (a subset of `seconds_total`, not an
addition), so the arm is never described as costing the same NFE as the
from-scratch one. Pranam asked for dependency-scoring calls to be inside the
budget and for runtime to be reported; this keeps both true.

## How to run it

```bash
# 1. the leakage guard, on CPU, no weights needed
./venv2/bin/python tests/test_esm_hybrid.py

# 2. train (frozen encoder is already in the HuggingFace cache)
sbatch run/train_esm_hybrid.sh

# 3. READ THE CE REPORT the training script prints. If masked-identity CE
#    has not fallen well below 3.14 bits/residue, stop here and report that:
#    a panel on a model that still cannot fold anything reproduces the floor
#    at four times the cost.

# 4. Pranam's required panel, written beside the old one, never over it
sbatch run/esm_panel.sh            # -> results_esm150m/
```

`PFC_RESULTS` redirects the six stage directories and `analysis`.
`results/preparation` and `results/manifest.json` are **not** redirected:
both backbones must condition on the identical references and frozen masks or
the comparison is not a comparison.

## What the panel can and cannot settle

It can settle whether the floor was the denoiser. Read
`results_esm150m/analysis/experiment1_gate.md` first: if 25 % conditioning now
clears TM 0.5 on a reasonable share of designs, Experiments 2 and 3 finally
have dynamic range and can be anchored where Pranam asked. If it does not, the
honest finding is that partial family conditioning does not reach a foldable
regime even with a pretrained prior, and the paper reports that.

It cannot settle the dependency question any more cleanly than before unless
the cost-matched controls move. On the old backbone probe5 beat confidence by
+1.80 pLDDT at 150 NFE against 100, and confidence at 150 and 200 steps
reached 35.1 and 35.0 against probe5's 34.8 -- the advantage was the extra
compute, not the dependency signal. `run/esm_panel.sh` therefore regenerates
`confidence_steps150` and `confidence_steps200` alongside the probe arms, and
any claim about dependency-aware decoding must be read against them.

One thing does improve for free: the family-hidden ablation. On the old
backbone `probe10` and `probe10_family_hidden` produced 50/50 byte-identical
sequences, so the ablation tested nothing. Hiding family labels now removes a
real trainable input to the trunk, which `tests/test_esm_hybrid.py` checks.
