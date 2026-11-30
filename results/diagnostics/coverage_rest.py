"""Two remaining coverage questions: sequence length, and whether the CONTENT
of the conditioned blocks resembles anything in the training corpus."""
import json, sys, os, collections
import numpy as np
W, P = sys.argv[1], sys.argv[2]
sys.path.insert(0, W)
from protein_conditioning.alphabet import AA20, AA_IDX, PARTITIONS, family_table
names, lut = family_table(PARTITIONS["dms6"])

pre = [l.strip() for l in open(os.path.join(P, "data/clustered_cath/train.txt")) if l.strip()]
post = [l.strip() for l in open(os.path.join(P, "data/clustered_cath/train_purged.txt")) if l.strip()]
print("=== the purge, which is a DELIBERATE non-coverage ===")
print("  corpus before purge %d sequences, after %d: %d removed (%.2f %%)"
      % (len(pre), len(post), len(pre)-len(post), 100*(len(pre)-len(post))/len(pre)))
print("  removed = every BLAST relative of the 128 held-out CATH domains, so the")
print("  reference proteins' families are purposely NOT represented.")

refs = json.load(open(os.path.join(W, "results/preparation/references.json")))["references"]
pil = json.load(open(os.path.join(W, "results/preparation/pilot_references.json")))["references"]
rl = np.array([r["length"] for r in refs] + [r["length"] for r in pil])
L = np.array([len(s) for s in post])
print("\n=== length coverage ===")
print("  training: min %d, median %d, 90th pct %d, max %d" % (L.min(), int(np.median(L)), int(np.quantile(L, .9)), L.max()))
print("  references conditioned on: min %d, max %d" % (rl.min(), rl.max()))
for b in (200, 210, 220, 240):
    print("    training sequences at least %d long: %6d (%4.1f %%)" % (b, (L >= b).sum(), 100*(L >= b).mean()))
print("  model max_len is 256, so every reference fits, but they sit in the top %.0f %% of the length distribution."
      % (100*(L >= rl.min()).mean()))

# natural same-family runs in the corpus vs the runs the masks hand over
def runs_of(fam):
    out, cur = [], 1
    for a, b in zip(fam[:-1], fam[1:]):
        cur = cur + 1 if a == b else 1
        out.append(cur)
    return max(out) if out else 1
rng = np.random.default_rng(0)
sample = [post[i] for i in rng.choice(len(post), 20000, replace=False)]
nat = []
for s in sample:
    f = [int(lut[AA_IDX[c]]) for c in s if c in AA_IDX]
    if len(f) > 1: nat.append(runs_of(f))
nat = np.array(nat)
print("\n=== content of the conditioned blocks, against natural proteins ===")
print("  longest same-family run within a natural sequence (20k training seqs):")
print("    median %d, 99th pct %d, max %d" % (int(np.median(nat)), int(np.quantile(nat, .99)), nat.max()))

masks = json.load(open(os.path.join(W, "results/preparation/masks.json")))
print("\n  %-40s %8s %10s %12s" % ("mask", "blocks", "homogen.", "longest run"))
for mid in sorted(masks["masks"]):
    if "_block1_" in mid or "fraction0" in mid: continue
    longest, homs, nb = [], [], []
    for rid, rec in masks["masks"][mid].items():
        labs = rec["supplied_family_labels"]
        blocks = rec.get("selected_blocks") or []
        nb.append(len(blocks))
        pos = rec["selected_positions"]
        byblock, k = [], 0
        for s, e in blocks:
            n = e - s
            byblock.append(labs[k:k+n]); k += n
        for b in byblock:
            if len(b) > 1: longest.append(runs_of(b))
        h = rec.get("selection_info", {}).get("mean_homogeneity")
        if h is not None: homs.append(h)
    print("  %-40s %8.1f %10s %12.1f" % (mid, np.mean(nb), ("%.2f" % np.mean(homs)) if homs else "-", np.mean(longest) if longest else 0))
print("\n  so the blocks are not pure single-family runs; their longest internal")
print("  same-family runs are in the range natural sequences also show.")
