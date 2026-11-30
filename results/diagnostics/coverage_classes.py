"""Do the training data cover every class the protocol would condition on?"""
import json, sys, os, collections
import numpy as np
W, P = sys.argv[1], sys.argv[2]
sys.path.insert(0, W)
from protein_conditioning.alphabet import AA20, AA_IDX, PARTITIONS, family_table

names, lut = family_table(PARTITIONS["dms6"])
print("=== the six classes conditioned on (partition dms6, from the checkpoint) ===")
for f, nm in enumerate(names):
    print("  %d  %-14s %s" % (f, nm, " ".join(a for a in AA20 if lut[AA_IDX[a]] == f)))

train = os.path.join(P, "data/clustered_cath/train_purged.txt")
seqs = [l.strip() for l in open(train) if l.strip()]
print("\n=== training corpus: %s ===" % os.path.relpath(train, P))
L = np.array([len(s) for s in seqs])
print("  %d sequences, %d residues; length min %d, median %d, max %d" % (len(seqs), L.sum(), L.min(), int(np.median(L)), L.max()))

cnt = collections.Counter()
aacnt = collections.Counter()
present = collections.Counter()
bad = collections.Counter()
for s in seqs:
    fams = set()
    for ch in s:
        aacnt[ch] += 1
        i = AA_IDX.get(ch)
        if i is None:
            bad[ch] += 1; continue
        f = int(lut[i]); cnt[f] += 1; fams.add(f)
    for f in fams: present[f] += 1
tot = sum(cnt.values())
print("\n=== class coverage in training ===")
print("  %-3s %-14s %13s %8s %12s %10s" % ("id", "class", "residues", "share", "sequences", "of corpus"))
for f, nm in enumerate(names):
    print("  %-3d %-14s %13d %7.2f%% %12d %9.2f%%" % (f, nm, cnt[f], 100*cnt[f]/tot, present[f], 100*present[f]/len(seqs)))
missing = [f for f in range(len(names)) if cnt[f] == 0]
print("  classes never seen in training: %s" % (missing or "none"))
print("  amino acids never seen: %s" % ([a for a in AA20 if aacnt[a] == 0] or "none"))
if bad: print("  NON-STANDARD characters in the corpus: %s" % dict(bad))

print("\n=== classes actually supplied by the masks, against the training marginal ===")
masks = json.load(open(os.path.join(W, "results/preparation/masks.json")))
train_marg = np.array([cnt[f]/tot for f in range(len(names))])
rows = []
for mid in sorted(masks["masks"]):
    comp = np.zeros(len(names))
    exact = collections.Counter()
    for rec in masks["masks"][mid].values():
        c = rec.get("family_composition")
        if c: comp += np.array(c)
        for r in rec.get("supplied_exact_residues", []) or []:
            exact[AA20[r]] += 1
    if comp.sum() == 0: continue
    p = comp/comp.sum()
    miss = [names[f] for f in range(len(names)) if comp[f] == 0]
    rows.append((mid, comp.sum(), p, miss, exact))
print("  %-40s %6s  %s" % ("mask", "labels", "  ".join("%-6s" % n[:6] for n in names)))
print("  %-40s %6s  %s   (training marginal)" % ("", "", "  ".join("%6.3f" % v for v in train_marg)))
for mid, n, p, miss, _ in rows:
    print("  %-40s %6d  %s%s" % (mid, n, "  ".join("%6.3f" % v for v in p), "   MISSING: " + ",".join(miss) if miss else ""))
ex = [r for r in rows if r[4]]
if ex:
    print("\n  exact-residue arms: residues supplied vs present in training")
    for mid, n, p, miss, e in ex:
        never = [a for a in e if aacnt[a] == 0]
        print("    %-40s %2d distinct residues, %s" % (mid, len(e), "all present in training" if not never else "NEVER IN TRAINING: %s" % never))
