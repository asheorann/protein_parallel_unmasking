"""Does training ever construct the STATE the protocol conditions in?

Training (corrupt_hier, gamma=2): one u ~ U(0,1) per position, p_id = t,
p_fam = t**2, so per position
    both masked        u <  t**2
    family only        t**2 <= u < t      (family revealed, identity masked)
    both revealed      u >= t
Conditioning: family revealed at f of L positions, identity masked EVERYWHERE.
"""
import json, sys
import numpy as np
W = sys.argv[1]
sys.path.insert(0, W)
import torch
from protein_conditioning.model import corrupt_hier

TRAIN_DRAWS = 20000 * 256      # steps x batch, from the checkpoint sidecar
L = 200
gamma = 2.0
eps = 1e-3

print("=== the state the protocol asks for, against the training manifold ===")
print("At training time t, a position is family-only with prob t-t^2 and")
print("identity-revealed with prob 1-t. Both cannot be chosen independently.\n")
print("  %-12s %12s %14s %14s" % ("t", "both masked", "family only", "id revealed"))
for t in (1.0, 0.98, 0.9, 0.75, 0.5, 0.25, 0.1):
    print("  %-12.3f %11.1f%% %13.1f%% %13.1f%%" % (t, 100*t**2, 100*(t-t**2), 100*(1-t)))
print("\n  the family-only share is at most 25.0%% (at t=0.5), where half of all")
print("  identities are revealed. Our conditions reveal NO identities at the start.")

# empirical: simulate the real corruption and locate our conditions on it
g = torch.Generator().manual_seed(0)
N = 400000
aa = torch.randint(0, 20, (N, L), generator=g)
fam_lut = torch.as_tensor(np.load(W + "/results/preparation/lut.npy")) if False else torch.randint(0, 6, (20,))
t = torch.rand(N, generator=g) * (1 - eps) + eps
ids, fam, idm, fm = corrupt_hier(aa, fam_lut, 6, t, gamma, 1.0, g)
fam_only = (fm == False) & (idm == True)          # family revealed, identity masked
f_frac = fam_only.float().mean(1).numpy()
id_rev = (~idm).float().mean(1).numpy()

print("\n=== %d simulated training draws (L=%d, gamma=%.1f) ===" % (N, L, gamma))
print("  %-26s %10s %12s %14s" % ("condition asked for", "family only", "id revealed", "draws matching"))
for f in (0.10, 0.25, 0.50, 1.00):
    tol = 0.02
    hit = (np.abs(f_frac - f) <= tol) & (id_rev <= 0.005)
    # scale the observed rate to the number of draws training actually made
    rate = hit.mean()
    exp_train = rate * TRAIN_DRAWS
    print("  %-26s %9.0f%% %11.0f%% %14s" % ("fraction%d" % (100*f), 100*f, 0,
          "%d of %d  (~%.0f in all %s training draws)" % (hit.sum(), N, exp_train, f"{TRAIN_DRAWS:,}")))
print("\n  closest training states to each condition (draws with no identity revealed):")
clean = id_rev <= 0.005
print("    draws with 0 identities revealed: %d of %d (%.2f %%)" % (clean.sum(), N, 100*clean.mean()))
if clean.any():
    print("    among those, family-only share: max %.1f %%, 99th pct %.1f %%, median %.1f %%"
          % (100*f_frac[clean].max(), 100*np.quantile(f_frac[clean], .99), 100*np.median(f_frac[clean])))

# contiguity: experiment 2 conditions on BLOCKS; training reveals scattered positions
def longest_run(m):
    best = cur = 0
    for v in m:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best
runs = np.array([longest_run(r) for r in fam_only.numpy()[:40000]])
print("\n=== Experiment 2 conditions on contiguous blocks; training reveals scattered positions ===")
print("  longest contiguous family-only run per training draw: max %d, 99.9th pct %d, median %d"
      % (runs.max(), int(np.quantile(runs, .999)), int(np.median(runs))))
q = 0.25          # the largest family-only rate training ever has
for b in (5, 10, 25):
    p_start = q ** b
    exp = p_start * (L - b + 1) * TRAIN_DRAWS
    print("  a revealed block of %2d: at the most favourable t, expected occurrences in all %s draws = %s"
          % (b, f"{TRAIN_DRAWS:,}", ("%.0f" % exp) if exp >= 1 else ("%.2g" % exp)))
print("  (and every such draw also has ~50 %% of identities revealed, which ours do not)")
