# Preparation: the ten references, and how positions get selected

Everything here runs on CPU, needs no checkpoint, and produces no generated
sequences. That is the point. Every choice about which proteins and which
positions is made and frozen before a single sequence exists, so none of it can
be influenced by which choices happen to generate well.

Run it in this order. The order is not cosmetic: references are chosen using
annotations, so annotation comes first.

```
1. fetch_structures      download the crystal structures
2. annotate_residues     per-residue secondary structure and burial
3. select_references     pick the ten, stratified on measured structure
4. conditioning_masks    build and freeze every mask
5. experiment_plan       write the manifest
```

---

## Step 1. Download the structures

```bash
python -m protein_conditioning.preparation.fetch_structures --out data/cath_domains
```

The repository already ships the 128 held-out CATH S35 domains in
`data/clustered_cath/`: `heldout_patterns.json` holds their sequences,
`devcand_ids.txt` maps each to its CATH domain identifier. This step downloads
one `.pdb` per domain from CATHDB.

In the previous project 127 of 128 downloaded successfully, so expect one
failure and expect it to be fine.

**Check before moving on:** `ls data/cath_domains/*.pdb | wc -l` should be near
128. If it is near zero, the network is blocked and nothing downstream will
have a structural axis.

---

## Step 2. Annotate every candidate

```bash
python -m protein_conditioning.preparation.annotate_residues
```

Writes `results/preparation/residues.json`: one row per position of all 128
candidates. A domain whose own length is within `--tolerance` (40) of
`--length` (200) is kept **complete**, at whatever length it actually is; only
domains longer than 240 are cut to 200, and those are flagged `truncated` so
reference selection can avoid them. Cutting a 240-residue domain down to a
round number removes residues that pack against the ones kept, so the
deposited structure stops being the structure of the fragment being
conditioned, and Ref-TM would then score against the wrong target. Per
position it records the residue, its
chemical family, hydrophobicity, secondary structure, burial, and whether
coordinates exist there at all.

**Secondary structure** comes from `evaluation/secondary_structure.py`, which
assigns helix, strand or coil from CA-CA distance patterns. There is no DSSP in
this environment, so this is the substitute. It is not a guess: it was
validated on these same 127 domains against their CATH class and separates
mainly-alpha from mainly-beta at AUC 1.000, which is what licenses using it.

**Burial** is a nonlocal coordination number: how many other residues sit
within 10 angstroms, ignoring chain neighbours two positions away or closer,
then rescaled to 0 to 1 within each protein. A core residue has many
neighbours, a surface residue few.

This is a proxy and must be called one. It is not solvent-accessible surface
area and it is not a relative accessibility. `burial.py` has a
`relative_accessibility` function that deliberately returns `None`, so code
that wants real accessibility fails loudly rather than quietly accepting the
proxy in its place. If freesasa or DSSP is ever installed, that is the one
function to replace, and the window rankings have to be rebuilt afterwards.

**Check before moving on:** the script prints how many candidates had a
readable structure. If it prints zero, go back to step 1.

---

## Step 3. Choose the ten references, and make them diverse

```bash
python -m protein_conditioning.preparation.select_references
```

Diversity here means **measured** structural diversity, not diversity of
domain identifiers. The procedure, in `preparation/select_references.py`:

1. Keep only candidates that have a structure with no missing coordinates.
   A reference with gaps cannot support a local structural endpoint, and the
   local endpoint is Experiment 2's primary measurement.
2. Assign each to a stratum from its own secondary-structure composition.
   `stratum()` calls it alpha if the helix fraction exceeds the strand fraction
   by more than 0.10 and is itself at least 0.20, beta in the mirror case, and
   mixed otherwise.
3. Shuffle within each stratum under a fixed seed, then take three alpha,
   three beta and four mixed.
4. If a stratum is short, top up from the others and from candidates that have
   partial coordinates, and record every substitution in the output's `notes`.

The shuffle is seeded so the panel is reproducible, and it exists so the choice
does not silently depend on the order of the candidate list.

**The rule that matters most:** nothing about generated quality enters this
step. Only the reference's own sequence and structure do. A panel chosen
because it generates well cannot test anything, and three findings in the
previous project died from exactly this kind of selection effect.

The script prints the panel as a table. **Check this before moving on:**

- the helix and strand fractions should actually differ across rows, so the
  panel spans structure rather than being ten of the same thing
- the `miss` column should be 0 everywhere
- `notes` in the JSON should be empty; if it lists top-ups, a stratum was
  short and the panel is less balanced than intended

To change the balance, pass `--n-alpha`, `--n-beta`, `--n-mixed`. To get a
different draw of the same balance, change `--seed`. Do both before generating
anything, never after.

---

## Step 4. Select positions, which is where the 25 % is decided

```bash
python -m protein_conditioning.preparation.conditioning_masks
```

Writes `results/preparation/masks.json`. One mask per condition per reference,
with the exact positions, the labels supplied there, and the information
accounting. Every sampler later reads the same file, which is what makes
Experiment 3's six arms comparable at all.

25 % of the chain is specified in every block condition. Because references
are complete domains, lengths vary, so the budget is derived from each
reference's own L rather than assumed to be 50: a 213-residue reference
specifies 53 positions in all four block conditions, a 187-residue one
specifies 47. When the budget does not divide by the block size, the leftover
goes into one shorter **remainder block**, recorded in `selection_info`, so
that every block size still supplies the same number of positions on the same
reference. Dropping the leftover instead would make the block-size conditions
differ in how much information they supply as well as how it is grouped, and
the comparison would be confounded.

For a 200-residue reference the budget is **50 specified positions**, and the
plan is exactly what it always was. What changes is how those 50 are chosen
and how they are grouped:

| block size | number of blocks | 50 positions as |
|---|---|---|
| 1 | 50 | 50 single positions |
| 5 | 10 | 10 runs of 5 |
| 10 | 5 | 5 runs of 10 |
| 25 | 2 | 2 runs of 25 |

### The three selection strategies

All three supply the **reference protein's own family labels** at the positions
they choose. None of them invents a label. The strategies differ only in where
they look.

**random.** Blocks placed uniformly at random, by rejection sampling in
`candidate_windows.random_blocks`. Non-overlapping, and separated by at least
one free position, because two adjacent blocks of 10 are one block of 20 and
that would quietly undo the block-size manipulation the whole experiment rests
on.

**homogeneous**, the chemical strategy. Every contiguous window of each size is
enumerated once in `candidate_windows.enumerate_windows` and scored for
homogeneity, the fraction of the window belonging to its most common family.
`select_blocks` then walks windows from most to least homogeneous and greedily
takes any that does not overlap or touch one already taken, until the budget is
met.

**buried**, the structural strategy. Identical machinery, ranked by mean burial
instead, and restricted to windows where every position has coordinates. At
block size 1 this is literally "the 50 most buried individual residues, no two
adjacent", which is the comparison Pranam asked for.

Both ranked strategies use `rank_key()`, which is the only place a ranking is
defined. Changing a criterion means changing that one function, before
generation.

### The number this step exists to produce

Two masks with 50 positions each do not necessarily carry the same information,
because a common family label says less than a rare one. On this panel:

| mask | positions | measured bits | mean homogeneity |
|---|---|---|---|
| `fraction25_random_block5_family` | 50 | 121.2 | - |
| `fraction25_homogeneous_block5_family` | 50 | **102.3** | 0.75 |
| `fraction25_buried_block5_family` | 50 | 118.2 | 0.47 |
| `fraction25_random_block1_exact` | 50 | **209.8** | - |

Selecting for homogeneity is selecting for low entropy, almost by definition,
so the homogeneous arm receives about 16 % less information than random at the
same position count. Any "chemically meaningful positions beat random
positions" claim therefore has to be paired against the random arm nearest it
in **measured bits**, not the one with the same percentage. Otherwise the
comparison measures the budget rather than the strategy.

Random against buried is already bit-matched at 118 against 121, so that
comparison is fair as it stands.

The exact-residue control is not bit-matched and cannot be: exact residues
carry about 1.7 times the information of family labels at identical positions.
That is the point of the comparison, and it has to be stated rather than
hidden.

### Two things the masks guarantee

**Nested fractions.** The 10 % mask is a subset of the 25 %, which is a subset
of the 50 %, built by drawing one permutation per reference and taking
prefixes. Without nesting, a difference between fractions could be which
positions were drawn rather than how many.

**Mask seeds separate from generation seeds.** A mask is drawn once per
reference with `--seed` and reused across all five sampling seeds, so variation
across seeds is sampling variation and nothing else.

**Check before moving on:** the script prints every mask with its position
count, measured bits and achieved homogeneity or burial, then lists any
configuration it could not build. That list should be empty. If a budget cannot
be met at a block size it is flagged rather than silently filled at a different
size, because a silently resized block would break the one thing Experiment 2
varies.

---

## Step 5. Freeze the plan

```bash
python -m protein_conditioning.experiment_plan
```

Writes `results/manifest.json` and prints every condition with its generation
cost. This is the last CPU step. After it, the plan is a file that the drivers
read, and changing what runs means changing `experiment_plan.py` rather than a
command line.

---

## What to hand over, and what to check first

Send your teammate the repository plus `results/preparation/` and
`results/manifest.json`. The checkpoint weights live on the cluster and are not
in the repository.

Their first command is the smoke test, not an experiment:

```bash
python tests/smoke_test_gpu.py --ckpt ckpt/clustered_cath/dms6.pt
```

Its first assertion compares the family table in `masks.json` against the one
inside the checkpoint. If those disagree, every mask was built against a
different chemical partition from the model's and nothing downstream means
anything, which is worth catching in one second rather than after a run.
