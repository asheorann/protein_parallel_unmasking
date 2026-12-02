"""Frozen ESM-2 as the identity-channel feature extractor.

WHY THIS EXISTS. The 38 M from-scratch denoiser removes only ~1.2 of the 4.3
bits per masked residue, and its designs do not fold below 100 % conditioning
(pLDDT 33, Ref-TM 0.28). The sequence prior, not the conditioning protocol, is
the floor. This module supplies that prior from a pretrained model that is
never updated, so the contribution stays "what does partial family
conditioning buy", not "we scaled a protein language model".

WHAT IS FROZEN AND WHAT IS NOT.
    frozen      ESM-2 (default esm2_t30_150M_UR50D), eval(), requires_grad_(False)
    trainable   the Linear that projects its hidden states into d, the family
                embedding, the positional embedding, the 12 blocks, both heads

THE ONE THING THAT MUST NOT HAPPEN. ESM-2 must see EXACTLY the mask the
diffusion state has. Feeding it the native sequence and asking the trainable
head to predict masked identities hands it the answer: every masked-position
metric would be meaningless and the structural numbers would look wonderful.
So embeddings are NEVER precomputed per sequence -- they are recomputed from
`ids` at every call, one frozen forward per diffusion step, and `ids` is the
same tensor the trainable trunk sees. `tests/test_esm_hybrid.py` asserts that
no amino-acid token reaches ESM-2 at a position where ids == ID_MASK.

WHAT ESM-2 CANNOT CARRY. Its vocabulary has no "family known, identity
unknown" symbol, so the family channel cannot enter here. It enters the
trainable trunk as `fam_emb` and is added to these features. Consequence,
stated in the paper: at high mask rates ESM-2's input is nearly all <mask>,
so early in the trajectory the family channel and position do almost all the
work, and the pretrained prior earns its keep only once identities commit.

COST. One forward per call, counted. Each dependency probe writes a residue
and therefore changes this input, so probes pay for a frozen forward too;
`stats` exposes calls, tokens and seconds so the compute budget Pranam asked
for stays honest.
"""
import time

import torch

from protein_conditioning.alphabet import AA20
from protein_conditioning.model import ID_MASK, N_AA

DEFAULT_NAME = "facebook/esm2_t30_150M_UR50D"


class FrozenESM2:
    """Frozen ESM-2 encoder over the identity channel.

    Not an ``nn.Module`` on purpose: it must never appear in the trainable
    model's ``state_dict`` or ``parameters()``. The checkpoint stays ~38 M and
    the optimizer cannot touch these weights even by accident.
    """

    def __init__(self, name=DEFAULT_NAME, device="cpu", dtype=torch.float32,
                 layer=-1):
        from transformers import AutoModel, AutoTokenizer

        self.name = name
        self.layer = layer
        self.dtype = dtype
        tok = AutoTokenizer.from_pretrained(name)
        self.pad_id = tok.pad_token_id
        self.cls_id = tok.cls_token_id
        self.eos_id = tok.eos_token_id
        self.mask_id = tok.mask_token_id

        # ids in [0, 20]: 20 amino acids in AA20 order, then ID_MASK.
        lut = [tok.convert_tokens_to_ids(a) for a in AA20] + [self.mask_id]
        assert len(lut) == N_AA + 1 and all(i is not None for i in lut)
        assert ID_MASK == N_AA, "lut assumes ID_MASK is the last index"
        self.lut = torch.as_tensor(lut, dtype=torch.long)

        # add_pooling_layer=False: the pooler is randomly initialised and
        # unused here, and "frozen" should mean every weight is pretrained.
        self.model = AutoModel.from_pretrained(
            name, add_pooling_layer=False).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.dim = int(self.model.config.hidden_size)
        self.device = torch.device(device)
        self.to(device)
        self.stats = {"calls": 0, "tokens": 0, "seconds": 0.0}

    # ------------------------------------------------------------------ util
    def to(self, device):
        self.device = torch.device(device)
        self.model.to(self.device, dtype=self.dtype)
        self.lut = self.lut.to(self.device)
        return self

    def reset_stats(self):
        self.stats = {"calls": 0, "tokens": 0, "seconds": 0.0}

    def fingerprint(self):
        """Identity of the frozen half, for the checkpoint sidecar."""
        return {"name": self.name, "dim": self.dim, "layer": self.layer,
                "dtype": str(self.dtype),
                "n_params": sum(p.numel() for p in self.model.parameters())}

    # ------------------------------------------------------------- the thing
    def tokens(self, ids, pad_mask=None):
        """(B, L) model ids -> (B, L+2) ESM-2 input ids and attention mask.

        <cls> goes first and <eos> goes immediately after the last real
        residue of each row, with <pad> after it -- not at a fixed index, or
        short rows would be told their padding is sequence.
        """
        if ids.min() < 0 or ids.max() > N_AA:
            raise ValueError("ids outside [0, ID_MASK]; wrong vocabulary")
        B, L = ids.shape
        dev = ids.device
        body = self.lut[ids]                                   # (B, L)
        if pad_mask is None:
            lens = torch.full((B,), L, dtype=torch.long, device=dev)
        else:
            body = body.masked_fill(pad_mask, self.pad_id)
            lens = (~pad_mask).sum(1)
        out = torch.full((B, L + 2), self.pad_id, dtype=torch.long, device=dev)
        out[:, 0] = self.cls_id
        out[:, 1:L + 1] = body
        out[torch.arange(B, device=dev), lens + 1] = self.eos_id
        attn = (out != self.pad_id).long()
        attn[:, 0] = 1
        return out, attn

    @torch.no_grad()
    def embed(self, ids, pad_mask=None):
        """(B, L) model ids -> (B, L, dim) float32 hidden states.

        `ids` is the live diffusion state: ID_MASK positions become ESM-2's
        <mask>, which is what it was pretrained on. Nothing is cached.
        """
        t0 = time.perf_counter()
        inp, attn = self.tokens(ids, pad_mask)
        inp = inp.to(self.device)
        attn = attn.to(self.device)
        want = self.layer % (self.model.config.num_hidden_layers + 1)
        if want == self.model.config.num_hidden_layers:
            h = self.model(input_ids=inp,
                           attention_mask=attn).last_hidden_state
        else:
            h = self.model(input_ids=inp, attention_mask=attn,
                           output_hidden_states=True).hidden_states[want]
        h = h[:, 1:ids.shape[1] + 1].float()
        self.stats["calls"] += 1
        self.stats["tokens"] += int(attn.sum())
        self.stats["seconds"] += time.perf_counter() - t0
        return h.to(ids.device)
