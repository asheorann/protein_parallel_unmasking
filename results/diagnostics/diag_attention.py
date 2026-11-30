"""Why does the attention (DAPD) arm never fire at tau = 0.30?  CPU diagnostic."""
import json, sys, os
import numpy as np, torch
W = sys.argv[1]
sys.path.insert(0, W)
os.chdir(W)
torch.set_num_threads(2)
from protein_conditioning.experiments.generate_sequences import load_arm
from protein_conditioning.sampling import conditioned_sampler as cs
from protein_conditioning.sampling import dependency_attention as da

model, ck = load_arm("ckpt/clustered_cath/dms6.pt", "cpu")
masks = json.load(open("results/preparation/masks.json"))
rec = masks["masks"]["fraction25_random_block1_family"]["ref00"]
L = rec["length"]
pattern = np.zeros(L, dtype=np.int64); given = np.zeros(L, dtype=bool)
pos = np.asarray(rec["selected_positions"]); given[pos] = True
pattern[pos] = np.asarray(rec["supplied_family_labels"])

stats = []
orig = da.dependency_from_attention
def spy(attns, avail, symmetrise="max"):
    dep, known, ex = orig(attns, avail, symmetrise)
    a = np.asarray(avail, bool)
    if a.sum() >= 3:
        sub = dep[np.ix_(a, a)]
        off = sub[~np.eye(sub.shape[0], dtype=bool)]
        stats.append(dict(n=int(a.sum()), q50=float(np.quantile(off, .5)), q90=float(np.quantile(off, .9)),
                          q99=float(np.quantile(off, .99)), frac_ge_03=float((off >= 0.3).mean()),
                          frac_ge_01=float((off >= 0.1).mean()), frac_ge_005=float((off >= 0.05).mean())))
    return dep, known, ex
cs.dependency_from_attention = spy

print("reference ref00, L=%d, %d positions given" % (L, given.sum()))
print("%-8s %7s %9s %9s %9s" % ("tau", "firing", "displace", "certified", "fallback"))
for tau in (0.30, 0.20, 0.10, 0.05, 0.03, 0.02, 0.01):
    stats.clear()
    r = cs.sample_conditioned(model, pattern, given, rule="attention", steps=100, device="cpu",
                              seed=0, tau_attention=tau)
    u = r["summary"]
    print("%-8.2f %7.2f %9.3f %9d %9d" % (tau, u["firing_fraction"], u["mean_displacement"],
                                          u["certified_total"], u["fallback_total"]))
    if tau == 0.30:
        keep = list(stats)
print()
print("rescaled attention among still-masked pairs, tau=0.30 run (off-diagonal):")
print("%-10s %6s %8s %8s %8s %10s %10s %10s" % ("step", "masked", "median", "q90", "q99", ">=0.30", ">=0.10", ">=0.05"))
for i in (0, 10, 25, 50, 75, 90, len(keep) - 1):
    if i < len(keep):
        s = keep[i]
        print("%-10d %6d %8.4f %8.4f %8.4f %9.4f%% %9.3f%% %9.3f%%" % (i, s["n"], s["q50"], s["q90"], s["q99"],
              100*s["frac_ge_03"], 100*s["frac_ge_01"], 100*s["frac_ge_005"]))
print("mean share of masked pairs at or above 0.30 over the run: %.4f %%" % (100*np.mean([s["frac_ge_03"] for s in keep])))
