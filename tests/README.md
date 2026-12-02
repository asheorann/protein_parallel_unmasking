# Tests

There is no pytest in this project's environment. Each file is a plain
`main()` that prints one `PASS`/`FAIL` line per check and returns an exit
code, so it runs anywhere Python does:

```bash
PYTHONPATH=. python tests/test_esm_hybrid.py        # and so on
```

`PYTHONPATH=.` is required — every file inserts the repository root on
`sys.path` itself, but the module imports resolve more predictably with it
set.

## The seven, and what each one protects

All seven run on CPU. None needs a GPU, a checkpoint, or a downloaded
structure. Confirmed by running them: all seven pass at the current commit.

| file | what breaks if it fails |
|---|---|
| `test_esm_hybrid.py` | **the leakage guard, and the only one that is a precondition rather than a check.** If ESM-2 ever sees a true residue at a position the trainable trunk is predicting, every masked-position number in the study is void and the structures look excellent for the wrong reason. Also asserts no encoder parameter requires grad, that the family-hidden ablation moves the identity logits, that wiring errors raise rather than pass silently, and that the from-scratch path is untouched. `run/train_esm_hybrid.sh` and `run/esm_figure_panel.sh` both run it first under `set -e`. Needs `transformers` and the cached `esm2_t30_150M_UR50D`; the real-encoder group skips itself if the model is not cached, and the rest still runs against a stub that mirrors the real token mapping. |
| `test_compute_budget.py` | the cost comparisons. The study's dependency claims are partly about compute, so an arm that quietly spends more than its plan says invalidates the comparison it sits in. Checks the forward-pass arithmetic against the design's table, including that attention scoring spends nothing beyond generation. |
| `test_no_undefined_names.py` | GPU time. Three of the worst bugs in this repository's history were undefined names, and all three survived every other check, because Python compiles a function body without resolving its names — the error arrives when the line finally executes, which can be hours into a job. Also flags unused locals. |
| `test_position_selectors.py` | the decoding rules. One small, readable property per check: if one fails the rule is wrong, not the harness. |
| `test_statistics.py` | the intervals. Synthetic data with known answers. |
| `test_rerun_v2.py` | the v3 protocol's controls: the reversed tokenizer mapping, and the family and exact constraint checks. Prints a single summary line rather than one per check. |
| `test_rerun_v3.py` | the v3 additions: nested masks, rank statistics, trace invariance, the NLL holdout, the native-API mock, paired analysis, the freeze guard, and fold/resume. Also a single summary line. Uses mocks, so no pretrained model is required. |

## Two helpers, not tests

`make_synthetic_references.py` writes a synthetic
`results/preparation/references.json` from the real held-out CATH sequences
with **fabricated** burial and secondary structure. That is enough to exercise
mask construction, block selection and the bits accounting, which are pure
combinatorics over the family pattern. It is not enough to test the buried
strategy's biology, only its mechanics — so delete the fixture once the real
structures are downloaded, or the masks you freeze will be built on invented
structure.

`smoke_test_gpu.py` is the only file here that needs a GPU and a checkpoint.
It checks the five things that would silently void every downstream number,
and is the gate before any generation run.

## Running everything that does not need a GPU

```bash
for f in tests/test_*.py; do
    PYTHONPATH=. python "$f" >/dev/null 2>&1 \
        && echo "PASS $f" || echo "FAIL $f"
done
```
