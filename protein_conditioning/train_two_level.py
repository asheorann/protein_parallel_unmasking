"""Train the two-level denoiser, optionally over frozen ESM-2 features.

Ported from the previous project's `core/two_level/train.py` with ONE change:
`--esm` replaces the learned identity embedding with a trainable projection of
frozen ESM-2 hidden states. Corpus, length filter, corruption, objective,
schedule, optimizer, clipping and checkpoint format are byte-identical to the
run that produced `ckpt/clustered_cath/dms6.pt`, so the from-scratch model
stays a valid no-pretrain ablation rather than a differently-trained model.

    # reproduce the existing 38 M baseline (sanity check of the port)
    python -m protein_conditioning.train_two_level --arm hier \
        --train-file data/clustered_cath/train_purged.txt \
        --dev-file data/swissprot_dev.txt --out ckpt/clustered_cath/dms6_port.pt

    # the new model: frozen ESM-2-150M identity channel
    python -m protein_conditioning.train_two_level --arm hier --esm \
        --train-file data/clustered_cath/train_purged.txt \
        --dev-file data/swissprot_dev.txt --out ckpt/esm_hybrid/dms6_esm150m.pt

The corpus is SwissProt, length-filtered to [40, max_len - 2], with every
BLAST neighbour (E <= 1e-3, depth 2) of the 128 held-out CATH domains removed:
158,590 sequences. The held-out CATH domains are the evaluation panel and are
never trained on.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from protein_conditioning.alphabet import (AA_IDX, PARTITIONS, family_table,
                                           random_family_table)
from protein_conditioning.data import load_swissprot
from protein_conditioning.model import (MDM, count_params, loss_flat,
                                        loss_hier)


def encode(seqs, max_len):
    """-> uint8 array (N, max_len) of aa indices, 255 for pad."""
    out = np.full((len(seqs), max_len), 255, dtype=np.uint8)
    for i, s in enumerate(seqs):
        idx = np.array([AA_IDX[c] for c in s], dtype=np.uint8)
        out[i, :len(s)] = idx
    return out


def batches(arr, bs, rng, device):
    n = arr.shape[0]
    while True:
        order = rng.permutation(n)
        for i in range(0, n - bs + 1, bs):
            sel = arr[order[i:i + bs]]
            x = torch.from_numpy(sel.astype(np.int64)).to(device)
            pad = x == 255
            x = x.masked_fill(pad, 0)
            yield x, pad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["flat", "hier"], default="hier")
    ap.add_argument("--partition", default="dms6")
    ap.add_argument("--random-partition", action="store_true")
    ap.add_argument("--partition-seed", type=int, default=0)
    ap.add_argument("--soft-xi", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--fam-weight-clip", type=float, default=None)
    ap.add_argument("--no-bind", action="store_true")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--max-n", type=int, default=None)
    ap.add_argument("--train-file",
                    default="data/clustered_cath/train_purged.txt")
    ap.add_argument("--dev-file", default="data/swissprot_dev.txt")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=None)
    # --- the only new flags ---
    ap.add_argument("--esm", action="store_true",
                    help="frozen ESM-2 identity channel instead of a learned "
                         "embedding. The encoder is never updated.")
    ap.add_argument("--esm-name", default=None,
                    help="default: esm2_t30_150M_UR50D, for parity with "
                         "DPLM-150M")
    ap.add_argument("--esm-layer", type=int, default=-1)
    ap.add_argument("--esm-fp16", action="store_true",
                    help="run the frozen encoder in fp16. Its outputs are "
                         "cast back to fp32 before the trainable projection.")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    tag = args.tag or os.path.basename(args.out).replace(".pt", "")

    tr, va = load_swissprot(min_len=40, max_len=args.max_len - 2,
                            max_n=args.max_n, train_file=args.train_file,
                            dev_file=args.dev_file)
    Xtr, Xva = encode(tr, args.max_len), encode(va, args.max_len)
    print(f"[{tag}] train {len(tr)} val {len(va)} tokens/epoch "
          f"{int((Xtr != 255).sum())}", flush=True)

    fam_lut, n_fam, lut = None, 0, None
    if args.arm == "hier":
        base = PARTITIONS[args.partition]
        if args.random_partition:
            names, lut = random_family_table(base, args.partition_seed)
        else:
            names, lut = family_table(base)
        n_fam = len(names)
        fam_lut = torch.as_tensor(lut, dtype=torch.long, device=dev)
        print(f"[{tag}] partition {args.partition} k={n_fam} "
              f"sizes={[int((lut == i).sum()) for i in range(n_fam)]}",
              flush=True)

    esm, esm_fp = None, None
    if args.esm:
        from protein_conditioning.esm_features import (DEFAULT_NAME,
                                                       FrozenESM2)
        esm = FrozenESM2(args.esm_name or DEFAULT_NAME, device=dev,
                         dtype=torch.float16 if args.esm_fp16
                         else torch.float32,
                         layer=args.esm_layer)
        esm_fp = esm.fingerprint()
        print(f"[{tag}] frozen {esm_fp['name']} dim {esm_fp['dim']} "
              f"{esm_fp['n_params']/1e6:.0f}M params, NOT trained", flush=True)

    model = MDM(args.d, args.layers, args.heads, args.max_len, n_fam=n_fam,
                fam_lut=(lut if args.arm == "hier" else None),
                esm_dim=(esm.dim if esm else None)).to(dev)
    if esm:
        model.attach_esm(esm)
    n_train = count_params(model)
    print(f"[{tag}] trainable {n_train/1e6:.2f}M"
          + (f" (+ {esm_fp['n_params']/1e6:.0f}M frozen)" if esm else ""),
          flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=args.wd, betas=(0.9, 0.98))

    def lr_at(s):
        if s < args.warmup:
            return args.lr * s / max(args.warmup, 1)
        p = (s - args.warmup) / max(args.steps - args.warmup, 1)
        return args.lr * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    def step_loss(x, pad, gen=None):
        if args.arm == "flat":
            return loss_flat(model, x, pad, gen=gen)
        return loss_hier(model, x, fam_lut, n_fam, pad, gamma=args.gamma,
                         soft_xi=args.soft_xi, bind=not args.no_bind,
                         gen=gen, fam_weight_clip=args.fam_weight_clip)

    @torch.no_grad()
    def evaluate(nb=20):
        model.eval()
        g = torch.Generator(device=dev).manual_seed(1234)
        tot, parts = 0.0, {}
        it = batches(Xva, min(args.batch, 128), np.random.default_rng(7), dev)
        for _ in range(nb):
            x, pad = next(it)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(dev == "cuda")):
                l, d = step_loss(x, pad, gen=g)
            tot += float(l)
            for k, v in d.items():
                parts[k] = parts.get(k, 0.0) + v
        model.train()
        return tot / nb, {k: v / nb for k, v in parts.items()}

    it = batches(Xtr, args.batch, rng, dev)
    hist = []
    t0 = time.time()
    best = float("inf")
    for s in range(1, args.steps + 1):
        for gp in opt.param_groups:
            gp["lr"] = lr_at(s)
        x, pad = next(it)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=(dev == "cuda")):
            loss, d = step_loss(x, pad)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if s % 200 == 0:
            frz = (f" esm {esm.stats['seconds']:.0f}s/"
                   f"{esm.stats['calls']} calls" if esm else "")
            print(f"[{tag}] step {s}/{args.steps} loss {float(loss):.4f} "
                  f"{d} lr {lr_at(s):.2e} {time.time()-t0:.0f}s{frz}",
                  flush=True)
        if s % args.eval_every == 0 or s == args.steps:
            vl, vd = evaluate()
            hist.append({"step": s, "train": float(loss), "val": vl, **vd})
            print(f"[{tag}] EVAL step {s} val {vl:.4f} {vd}", flush=True)
            best = min(best, vl)

    meta = {"tag": tag, "args": vars(args), "history": hist, "best_val": best,
            "params": n_train, "esm": esm_fp,
            "esm_stats": (dict(esm.stats) if esm else None),
            "seconds": time.time() - t0}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "n_fam": n_fam,
                "fam_lut": (lut.tolist() if args.arm == "hier" else None),
                **meta}, args.out)
    with open(args.out.replace(".pt", ".json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[{tag}] DONE best_val {best:.4f} in {time.time()-t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
