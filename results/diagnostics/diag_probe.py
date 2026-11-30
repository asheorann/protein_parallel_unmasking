"""Why do the probe arms fire?  Is it measured coupling >= tau, or unmeasured pairs?  CPU diagnostic."""
import json, sys, os
import numpy as np, torch
W = sys.argv[1]
sys.path.insert(0, W); os.chdir(W)
torch.set_num_threads(2)
from protein_conditioning.experiments.generate_sequences import load_arm
from protein_conditioning.sampling import conditioned_sampler as cs
from protein_conditioning.sampling import position_selectors as ps
from protein_conditioning.sampling import dependency_probes as dp

model, ck = load_arm("ckpt/clustered_cath/dms6.pt", "cpu")
masks = json.load(open("results/preparation/pilot_masks.json"))

tv_values = []
orig_probe = dp.probe_dependency
def probe_spy(*a, **k):
    dep, known, ex = orig_probe(*a, **k)
    tv_values.append(dep[known])
    return dep, known, ex
cs.probe_dependency = probe_spy

count = dict(skipped_unknown=0, skipped_coupled=0, picks=0, picks_displacing=0)
def greedy_spy(conf, dep, known, avail, k, tau=None, weight=None, symmetrise="max"):
    """Re-walk the selector's own decision and record WHY each more-confident candidate was passed over."""
    sel, info = ps_orig(conf, dep, known, avail, k, tau=tau, weight=weight, symmetrise=symmetrise)
    av = avail.copy()
    order = np.argsort(-np.where(av, conf, -np.inf), kind="stable")
    kk = int(min(k, int(av.sum())))
    if kk <= 1:
        return sel, info
    chosen = [int(order[0])]; av[chosen[0]] = False
    while len(chosen) < kk:
        picked = None
        for i in order:
            i = int(i)
            if not av[i]:
                continue
            vals, ok = [], True
            for j in chosen:
                ka, kb = known[i, j], known[j, i]
                if not (ka or kb):
                    ok = False; continue
                vals.append(max(dep[i, j], dep[j, i]) if (ka and kb) else (dep[i, j] if ka else dep[j, i]))
            cpl = max(vals) if vals else 0.0
            if ok and cpl < tau:
                picked = i; break
            if not ok:
                count["skipped_unknown"] += 1
            else:
                count["skipped_coupled"] += 1
        if picked is None:
            break
        count["picks"] += 1
        chosen.append(picked); av[picked] = False
    return sel, info
ps_orig = ps.greedy_low_dependency
ps.greedy_low_dependency = greedy_spy

print("%-9s %-18s %7s %9s %9s | candidates passed over: %-10s %-12s" % ("protein", "arm", "firing", "certified", "fallback", "unmeasured", "coupled>=tau"))
for rid in ("pilot00", "pilot01", "pilot02"):
    rec = masks["masks"]["fraction25_random_block1_family"][rid]
    L = rec["length"]
    pattern = np.zeros(L, dtype=np.int64); given = np.zeros(L, dtype=bool)
    pos = np.asarray(rec["selected_positions"]); given[pos] = True
    pattern[pos] = np.asarray(rec["supplied_family_labels"])
    for probes, refresh in ((5, "fixed10"), (10, "fixed10"), (10, "phased")):
        for kq in count: count[kq] = 0
        r = cs.sample_conditioned(model, pattern, given, rule="low_dep", steps=100, device="cpu", seed=0,
                                  probes=probes, refresh=refresh, tau=0.30)
        u = r["summary"]
        print("%-9s %-18s %7.2f %9d %9d | %27d %12d" % (rid, "probe%d %s" % (probes, refresh), u["firing_fraction"],
              u["certified_total"], u["fallback_total"], count["skipped_unknown"], count["skipped_coupled"]))
v = np.concatenate(tv_values)
print()
print("measured dependency (total-variation shift), all probed pairs in these nine runs: n = %d" % v.size)
for q in (0.5, 0.9, 0.99, 0.999, 0.9999):
    print("  quantile %-7s %.4f" % (q, np.quantile(v, q)))
print("  maximum          %.4f" % v.max())
for t in (0.30, 0.10, 0.05, 0.02, 0.01):
    print("  share >= %.2f    %.4f %%" % (t, 100 * (v >= t).mean()))
