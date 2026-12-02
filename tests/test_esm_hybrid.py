"""Guards for the frozen-ESM-2 identity channel. No GPU, no weights needed.

The first check is the one that matters. If ESM-2 ever sees a true residue at
a position the trainable trunk is being asked to predict, every masked-position
number in the paper is void and the structures look wonderful for the wrong
reason. It is cheap to assert and impossible to spot in a loss curve.

    ./venv2/bin/python tests/test_esm_hybrid.py

The last group only runs if ESM-2-150M is in the HuggingFace cache; it checks
the real tokenizer mapping, which the stub can only mirror.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from protein_conditioning.alphabet import AA20, PARTITIONS, family_table
from protein_conditioning.model import (ID_MASK, MDM, N_AA, corrupt_hier,
                                        count_params, loss_hier)

# ESM-2 vocabulary ids for AA20 order, then <mask> for ID_MASK.
ESM_IDS = {"A": 5, "C": 23, "D": 13, "E": 9, "F": 18, "G": 6, "H": 21,
           "I": 12, "K": 15, "L": 4, "M": 20, "N": 17, "P": 14, "Q": 16,
           "R": 10, "S": 8, "T": 11, "V": 7, "W": 22, "Y": 19}

_fails = []


def check(name, cond):
    print(("  PASS  " if cond else "  FAIL  ") + name)
    if not cond:
        _fails.append(name)
    return cond


class StubESM:
    """Records exactly what the frozen encoder is shown."""

    def __init__(self, dim=640):
        self.dim = dim
        self.mask_id = 32
        self.pad_id = 1
        self.lut = torch.as_tensor([ESM_IDS[a] for a in AA20]
                                   + [self.mask_id], dtype=torch.long)
        self.seen = []
        self.stats = {"calls": 0, "tokens": 0, "seconds": 0.0}

    def embed(self, ids, pad_mask=None):
        self.seen.append((ids.clone(), None if pad_mask is None
                          else pad_mask.clone()))
        self.stats["calls"] += 1
        return torch.zeros(*ids.shape, self.dim)


def _model(esm=None):
    names, lut = family_table(PARTITIONS["dms6"])
    m = MDM(d=32, layers=2, heads=4, max_len=64, n_fam=len(names),
            fam_lut=lut, esm_dim=(esm.dim if esm else None))
    if esm is not None:
        m.attach_esm(esm)
    return m, torch.as_tensor(lut, dtype=torch.long)


def main():
    print("THE LEAKAGE GUARD")
    esm = StubESM()
    m, fam_lut = _model(esm)
    aa = torch.randint(0, N_AA, (8, 64))
    loss_hier(m, aa, fam_lut, 6, gen=torch.Generator().manual_seed(0))
    check("the frozen encoder is actually called", bool(esm.seen))
    clean, vacuous, leaked = True, False, False
    for ids, _ in esm.seen:
        masked = ids == ID_MASK
        vacuous |= not bool(masked.any())
        leaked |= bool((ids[masked] != ID_MASK).any())
        clean &= bool((ids != aa).any())
    check("something was masked, so the check is not vacuous", not vacuous)
    check("NO true residue reaches ESM-2 at a masked position", not leaked)
    check("the encoder is never shown the clean sequence", clean)

    ids, fam, idm, _ = corrupt_hier(aa[:4], fam_lut, 6, torch.full((4,), 0.5))
    m(ids, fam)
    shown, _ = esm.seen[-1]
    check("the encoder's input IS the trunk's diffusion state",
          torch.equal(shown, ids))
    check("every id-masked position arrives as ID_MASK",
          bool((shown[idm] == ID_MASK).all()))

    print("\nFROZEN MEANS FROZEN")
    keys = list(m.state_dict())
    check("no frozen encoder weights in the checkpoint",
          not any("esm" in k and "proj" not in k for k in keys))
    check("the trainable projection IS in the checkpoint",
          "esm_proj.weight" in keys)
    check("the optimizer cannot see the encoder",
          all("_esm" not in n for n, _ in m.named_parameters()))

    scratch, _ = _model(None)
    delta = count_params(m) - count_params(scratch)
    check("the only parameter change is embedding -> projection",
          delta == (640 * 32 + 32) - (N_AA + 1) * 32)

    print("\nTHE DEGENERATE ABLATION MUST NOW BITE")
    # probe10 and probe10_family_hidden produced byte-identical sequences on
    # the from-scratch model. Hiding family labels now removes a real input.
    m.eval()
    allmask = torch.full((1, 64), ID_MASK)
    fam_known = fam_lut[torch.randint(0, N_AA, (1, 64))]
    with torch.no_grad():
        a, _ = m(allmask, fam_known, bind=False)
        b, _ = m(allmask, torch.full((1, 64), 6), bind=False)
    check("hiding family labels moves the identity logits",
          not torch.allclose(a, b))

    print("\nWIRING ERRORS ARE REFUSED")
    for name, fn, want in [
            ("attaching to a from-scratch model raises",
             lambda: _model(None)[0].attach_esm(StubESM()), ValueError),
            ("a dimension mismatch raises",
             lambda: MDM(d=32, layers=2, heads=4, max_len=64, n_fam=6,
                         fam_lut=fam_lut.numpy(),
                         esm_dim=640).attach_esm(StubESM(dim=320)),
             ValueError),
            ("a forward with no encoder attached raises",
             lambda: MDM(d=32, layers=2, heads=4, max_len=64, n_fam=6,
                         fam_lut=fam_lut.numpy(), esm_dim=640)(
                             torch.full((1, 8), ID_MASK),
                             torch.full((1, 8), 6)), RuntimeError)]:
        try:
            fn()
            check(name, False)
        except want:
            check(name, True)
        except Exception as e:                                  # noqa: BLE001
            check(name + f" (got {type(e).__name__})", False)

    print("\nTHE FROM-SCRATCH PATH IS UNTOUCHED")
    s, slut = _model(None)
    s.eval()
    ids = torch.randint(0, N_AA, (2, 64))
    with torch.no_grad():
        p, pf = s(ids, slut[ids])
        q, qf = s(ids, slut[ids])
    check("deterministic and unchanged in shape",
          torch.equal(p, q) and torch.equal(pf, qf))
    check("it still owns a learned identity embedding",
          hasattr(s, "id_emb") and not hasattr(s, "esm_proj"))

    cached = os.path.expanduser(
        "~/.cache/huggingface/hub/models--facebook--esm2_t30_150M_UR50D")
    if not os.path.isdir(cached):
        print("\n(skipping the real encoder: ESM-2-150M not cached)")
    else:
        print("\nTHE REAL ENCODER")
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from protein_conditioning.esm_features import FrozenESM2
        real = FrozenESM2(device="cpu")
        ids = torch.tensor([[0, 1, ID_MASK, 3, ID_MASK, 5, 6, 7]])
        pad = torch.tensor([[False] * 6 + [True] * 2])
        tok, attn = real.tokens(ids, pad)
        check("<cls> first", int(tok[0, 0]) == real.cls_id)
        check("residues map to the ESM-2 vocabulary",
              bool((tok[0, 1:7] == real.lut[ids[0, :6]]).all()))
        check("ID_MASK maps to <mask>",
              int(tok[0, 3]) == real.mask_id
              and int(tok[0, 5]) == real.mask_id)
        check("<eos> sits right after the last real residue, not at the end",
              int(tok[0, 7]) == real.eos_id)
        check("padding is <pad>", bool((tok[0, 8:] == real.pad_id).all()))
        check("attention covers cls + 6 residues + eos",
              int(attn.sum()) == 8)
        h = real.embed(ids, pad)
        check("embeddings come back (B, L, dim) float32",
              h.shape == (1, 8, real.dim) and h.dtype == torch.float32)
        check("the call is counted for the compute budget",
              real.stats["calls"] == 1 and real.stats["seconds"] > 0)
        check("no encoder parameter requires grad",
              all(not p.requires_grad for p in real.model.parameters()))
        check("the AA20 stub mapping matched the real tokenizer",
              bool((StubESM().lut == real.lut.cpu()).all()))

    print("\n%s" % ("ALL PASS" if not _fails
                    else "FAILURES: " + "; ".join(_fails)))
    return 1 if _fails else 0


if __name__ == "__main__":
    sys.exit(main())
