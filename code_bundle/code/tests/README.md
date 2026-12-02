# Tests

`test_selectors.py` is CPU-only and runs anywhere. The mask pipeline can also
be exercised on CPU without any structures downloaded:

```bash
python tests/make_fixture.py      # synthetic references, no structures needed
python tests/test_selectors.py
python -m protein_conditioning.preparation.conditioning_masks       # exercises the whole mask pipeline
```

`make_fixture.py` writes a synthetic `results/preparation/references.json` using
the real held-out sequences with fabricated burial and secondary structure.
That is enough to test mask construction, block selection and the bits
accounting, which are pure combinatorics over the family pattern. It is not
enough to test the buried strategy's biology, only its mechanics, so delete
the fixture once the real structures are downloaded.

`smoke_test_gpu.py` needs a GPU and the checkpoint. It is the gate for everything
in `protein_conditioning/sampling/`, none of which has been executed yet.
