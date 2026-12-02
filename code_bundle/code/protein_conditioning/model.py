"""Flat and two-level masked diffusion models over protein sequences (Idea B).

Both arms share one backbone, one parameter budget and one objective family,
so the only difference is the state space.

FLAT (baseline, MDLM/absorbing):
    a position is either an amino acid or [MASK].
    loss = E_t (1/t) * sum_{masked} -log p(a_i | x_t)

TWO-LEVEL (the proposal):
    a position is in one of three states
        both masked        family unknown, identity unknown
        family revealed    family known,  identity unknown
        revealed           both known
    Identity determines family, so "family masked but identity revealed" is
    not a reachable state and is never constructed.
    The family is masked with probability p_fam = p_id ** gamma, gamma >= 1,
    so the family channel is revealed earlier than the identity channel --
    the asymmetric schedule the proposal asks for.
    loss = E_t [ (1/p_id) sum_{id masked} -log p(a_i | .)
               + (1/p_fam) sum_{fam masked} -log p(f_i | .) ]

Binding: when the family is known, the identity head's logits are restricted
to that family's members. HDLM (arXiv:2510.08632) found a hard restriction
was its worst setting, so bindingness is a parameter (soft_xi < 1 trains with
occasionally wrong family labels) rather than an axiom.

NOTE ON THE OBJECTIVE. Each level uses the MDLM continuous-time weighting
applied to its own schedule. That is a per-level bound, not HDLM's exact
hierarchical CTMC ELBO, so validation losses are NOT comparable across arms
as likelihoods. Arms are compared on generation quality and on masked
cross-entropy at a fixed grid of mask rates, both of which are comparable.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_AA = 20
ID_MASK = 20            # identity-masked symbol
FAM_MASK_OFFSET = 1     # family-masked symbol is index K


class Block(nn.Module):
    def __init__(self, d, heads, drop=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop,
                                          batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(),
                                 nn.Linear(4 * d, d), nn.Dropout(drop))

    def forward(self, x, key_padding_mask=None, return_attn=False):
        """return_attn additionally yields the averaged attention weights.

        Added for the DAPD-style baseline, which reads its dependency graph
        off self-attention. It is opt-in and the default path is byte-for-byte
        the behaviour every published number in the previous project was
        produced with: need_weights=False, nothing returned but the residual.
        Asking for weights is not free, so experiments time it.
        """
        h = self.ln1(x)
        if return_attn:
            a, w = self.attn(h, h, h, key_padding_mask=key_padding_mask,
                             need_weights=True, average_attn_weights=True)
            x = x + a
            return x + self.mlp(self.ln2(x)), w
        a, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask,
                         need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class MDM(nn.Module):
    """One backbone, two heads. `n_fam=0` gives the flat baseline."""

    def __init__(self, d=512, layers=12, heads=8, max_len=256, n_fam=0,
                 drop=0.0, fam_lut=None, esm_dim=None):
        """`esm_dim` set -> the identity channel is a frozen ESM-2 feature.

        The learned identity embedding is then replaced by a trainable
        projection of hidden states supplied by `protein_conditioning.
        esm_features.FrozenESM2`, attached with `attach_esm`. Everything else
        -- family embedding, positions, blocks, both heads, binding -- is
        unchanged, and so is the `(ids, fam, pad_mask) -> (id_logits,
        fam_logits)` interface, which is why no sampler, selector, probe or
        evaluation stage needs editing.
        """
        super().__init__()
        self.n_fam = n_fam
        self.max_len = max_len
        self.esm_dim = esm_dim
        if esm_dim:
            # The frozen encoder is NOT held as a submodule: see attach_esm.
            self.esm_proj = nn.Linear(esm_dim, d)
            self._esm = []
        else:
            self.id_emb = nn.Embedding(N_AA + 1, d)      # 20 aa + id-mask
        if n_fam:
            self.fam_emb = nn.Embedding(n_fam + 1, d)    # families + fam-mask
            self.register_buffer(
                "fam_lut", torch.as_tensor(fam_lut, dtype=torch.long))
            # (n_fam, 20) boolean membership, for the binding restriction
            memb = torch.zeros(n_fam, N_AA, dtype=torch.bool)
            for a in range(N_AA):
                memb[int(fam_lut[a]), a] = True
            self.register_buffer("memb", memb)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, heads, drop)
                                     for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.id_head = nn.Linear(d, N_AA)
        self.fam_head = nn.Linear(d, n_fam) if n_fam else None
        self.apply(self._init)

    def attach_esm(self, esm):
        """Hold the frozen encoder without registering it.

        Kept in a plain list so `nn.Module.__setattr__` never sees it: the
        150 M frozen parameters stay out of `state_dict()`, out of
        `parameters()` and therefore out of the optimizer. A checkpoint of
        this model is ~38 M and reproduces only if the same frozen encoder is
        attached, which is why `esm` identity is recorded in the sidecar.
        """
        if not self.esm_dim:
            raise ValueError("model was built without esm_dim")
        if esm.dim != self.esm_dim:
            raise ValueError(f"esm dim {esm.dim} != built for {self.esm_dim}")
        self._esm = [esm]
        return self

    @property
    def esm(self):
        if not self.esm_dim:
            return None
        if not self._esm:
            raise RuntimeError("frozen ESM-2 not attached; call attach_esm")
        return self._esm[0]

    def _identity_features(self, ids, pad_mask):
        """The identity channel: learned embedding, or frozen ESM-2.

        `ids` is passed through untouched, so masked positions reach ESM-2 as
        <mask>. Nothing here may substitute a true residue at a masked
        position -- that is the leakage the whole design hinges on.
        """
        if self.esm_dim:
            return self.esm_proj(self.esm.embed(ids, pad_mask))
        return self.id_emb(ids)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def trunk(self, ids, fam=None, pad_mask=None, attn_layers=None):
        """attn_layers: collect attention from these layer indices.

        Negative indices count from the end, so attn_layers=(-4, -3, -2, -1)
        is the last four layers. DAPD reads the last ~30 % of layers; which
        layers to use is a parameter here rather than a constant, because the
        published choice was tuned on text models and must not be assumed to
        transfer. Returns (h, attns) when requested, else h as before.
        """
        B, L = ids.shape
        x = self._identity_features(ids, pad_mask) + self.pos(
            torch.arange(L, device=ids.device))[None]
        if self.n_fam:
            x = x + self.fam_emb(fam)
        if attn_layers is None:
            for blk in self.blocks:
                x = blk(x, key_padding_mask=pad_mask)
            return self.ln_f(x)
        want = {i % len(self.blocks) for i in attn_layers}
        attns = []
        for i, blk in enumerate(self.blocks):
            if i in want:
                x, w = blk(x, key_padding_mask=pad_mask, return_attn=True)
                attns.append(w)
            else:
                x = blk(x, key_padding_mask=pad_mask)
        return self.ln_f(x), attns

    def forward(self, ids, fam=None, pad_mask=None, bind=True,
                attn_layers=None, allow=None):
        """allow: (B, L, 20) bool, an EXTRA restriction on top of binding.

        Used for the granularity ladder, where a conditioned position is
        narrowed below its full family without retraining: binding already
        restricts to the family, and `allow` can restrict further, down to a
        single residue, which is exactly the exact-residue interface. The
        true residue must remain allowed or the position becomes unsatisfiable.
        """
        out = self.trunk(ids, fam, pad_mask, attn_layers=attn_layers)
        h, attns = out if attn_layers is not None else (out, None)
        id_logits = self.id_head(h)
        fam_logits = self.fam_head(h) if self.n_fam else None
        if self.n_fam and bind:
            known = fam < self.n_fam
            ok = torch.ones_like(id_logits, dtype=torch.bool)
            ok[known] = self.memb[fam[known]]
            id_logits = id_logits.masked_fill(~ok, -1e4)
        if allow is not None:
            id_logits = id_logits.masked_fill(~allow, -1e4)
        if attn_layers is not None:
            return id_logits, fam_logits, attns
        return id_logits, fam_logits


# --------------------------------------------------------------- corruption
def corrupt_flat(aa, t, gen=None):
    """aa (B, L) in [0,20); -> ids with ID_MASK, and the masked indicator."""
    p = t[:, None]
    m = torch.rand(aa.shape, device=aa.device, generator=gen) < p
    ids = aa.masked_fill(m, ID_MASK)
    return ids, m


def corrupt_hier(aa, fam_lut, n_fam, t, gamma=2.0, soft_xi=1.0, gen=None):
    """Build the three-state corruption.

    Returns ids, fam, id_masked, fam_masked. `soft_xi` < 1 replaces a
    revealed family label by a wrong one with probability 1 - soft_xi, which
    is HDLM's soft hierarchy applied at training time.
    """
    p_id = t[:, None]
    p_fam = p_id ** gamma
    u = torch.rand(aa.shape, device=aa.device, generator=gen)
    id_masked = u < p_id
    fam_masked = u < p_fam                     # nested, so fam_masked => id_masked
    ids = aa.masked_fill(id_masked, ID_MASK)
    fam_true = fam_lut[aa]
    fam = fam_true.clone()
    fam[fam_masked] = n_fam                    # the family-masked symbol
    if soft_xi < 1.0:
        shown = ~fam_masked
        flip = (torch.rand(aa.shape, device=aa.device, generator=gen)
                < (1.0 - soft_xi)) & shown
        if flip.any():
            wrong = torch.randint(0, n_fam, (int(flip.sum()),),
                                  device=aa.device, generator=gen)
            fam[flip] = wrong
    return ids, fam, id_masked, fam_masked


# -------------------------------------------------------------------- losses
def loss_flat(model, aa, pad_mask=None, eps=1e-3, gen=None):
    B = aa.shape[0]
    t = torch.rand(B, device=aa.device, generator=gen) * (1 - eps) + eps
    ids, m = corrupt_flat(aa, t, gen)
    if pad_mask is not None:
        m = m & ~pad_mask
    logits, _ = model(ids, pad_mask=pad_mask)
    ce = F.cross_entropy(logits.transpose(1, 2), aa, reduction="none")
    w = (1.0 / t)[:, None]
    n = m.sum().clamp_min(1)
    return (ce * m * w).sum() / n, {"ce_id": float(
        (ce * m).sum().item() / n.item())}


def loss_hier(model, aa, fam_lut, n_fam, pad_mask=None, gamma=2.0,
              soft_xi=1.0, eps=1e-3, bind=True, gen=None,
              fam_weight_clip=None):
    """Two-level loss.

    `fam_weight_clip` caps the 1/p_fam weight. Why it exists: with gamma=2 the
    family channel is masked with probability p_fam = t**2, and the matching
    weight is 1/t**2, which reaches 1e6 at the eps=1e-3 end of the t range.
    The estimator is unbiased -- the expected weighted contribution is L at
    every t -- but its variance grows as 1/t**2, because at small t only a
    handful of positions are family-masked and each is multiplied by a huge
    weight. Measured consequence on ckpt/dms6.pt: fam_head's argmax accuracy
    is 0.3634 against a majority-class floor of 0.3633 at every reveal level,
    and its cross-entropy is 1.5716 nats against a marginal entropy of 1.662,
    so the head learned the marginal and 5 % more. Clipping the weight trades
    a little bias for bounded variance; `None` keeps the original behaviour so
    every published number reproduces.
    """
    B = aa.shape[0]
    t = torch.rand(B, device=aa.device, generator=gen) * (1 - eps) + eps
    ids, fam, idm, fm = corrupt_hier(aa, fam_lut, n_fam, t, gamma, soft_xi,
                                     gen)
    if pad_mask is not None:
        idm = idm & ~pad_mask
        fm = fm & ~pad_mask
    id_logits, fam_logits = model(ids, fam, pad_mask=pad_mask, bind=bind)
    ce_id = F.cross_entropy(id_logits.transpose(1, 2), aa, reduction="none")
    fam_true = fam_lut[aa]
    ce_fam = F.cross_entropy(fam_logits.transpose(1, 2), fam_true,
                             reduction="none")
    p_id = t[:, None]
    p_fam = p_id ** gamma
    n_id = idm.sum().clamp_min(1)
    n_fam_m = fm.sum().clamp_min(1)
    w_fam = 1.0 / p_fam
    if fam_weight_clip is not None:
        w_fam = w_fam.clamp(max=float(fam_weight_clip))
    l_id = (ce_id * idm / p_id).sum() / n_id
    l_fam = (ce_fam * fm * w_fam).sum() / n_fam_m
    return l_id + l_fam, {"ce_id": float((ce_id * idm).sum().item()
                                         / n_id.item()),
                          "ce_fam": float((ce_fam * fm).sum().item()
                                          / n_fam_m.item())}


# ------------------------------------------------------------- AR baseline
class ARLM(nn.Module):
    """Causal transformer at matched size. DiMA reports AR beats from-scratch
    discrete diffusion by a wide margin on SwissProt at 35M, so this arm is
    required for an honest comparison."""

    def __init__(self, d=512, layers=12, heads=8, max_len=256, drop=0.0):
        super().__init__()
        self.emb = nn.Embedding(N_AA + 1, d)       # +1 = BOS
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, heads, drop)
                                     for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_AA)
        self.max_len = max_len
        self.apply(MDM._init)

    def forward(self, ids):
        B, L = ids.shape
        x = self.emb(ids) + self.pos(torch.arange(L, device=ids.device))[None]
        cm = torch.triu(torch.ones(L, L, device=ids.device, dtype=torch.bool),
                        diagonal=1)
        for blk in self.blocks:
            h = blk.ln1(x)
            a, _ = blk.attn(h, h, h, attn_mask=cm, need_weights=False)
            x = x + a
            x = x + blk.mlp(blk.ln2(x))
        return self.head(self.ln_f(x))


def count_params(m):
    return sum(p.numel() for p in m.parameters())
