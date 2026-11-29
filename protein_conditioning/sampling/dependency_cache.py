"""Refresh scheduling and dependency bookkeeping. No torch, so it is testable.

Split out of probes.py on purpose: everything here is arithmetic over which
pairs are measured and how stale they are, and the pilot analysis needs it
without a GPU in the room.
"""
import numpy as np


class RefreshSchedule:
    """When to recompute dependency.

    fixed10   every 10 steps. The baseline, and the previous project found a
              fixed interval beat a change-triggered policy at equal cost.
    phased    every 3 steps early, 7 in the middle, 12 late, on the hypothesis
              that predictions settle as context accumulates. Predetermined,
              not learned, and it is a hypothesis to test rather than assume.
    """

    def __init__(self, kind="fixed10", steps=100,
                 phases=((0.30, 3), (0.70, 7), (1.01, 12))):
        self.kind = kind
        self.steps = steps
        self.phases = phases
        self._last = None
        self._phase = None

    def interval(self, step):
        if self.kind == "fixed10":
            return 10
        frac = step / max(self.steps, 1)
        for upto, iv in self.phases:
            if frac < upto:
                return iv
        return self.phases[-1][1]

    def phase_of(self, step):
        frac = step / max(self.steps, 1)
        for p, (upto, _) in enumerate(self.phases):
            if frac < upto:
                return p
        return len(self.phases) - 1

    def due(self, step):
        """True on step 0, at every phase boundary, and every interval steps."""
        if self._last is None:
            self._last = step
            self._phase = self.phase_of(step)
            return True
        ph = self.phase_of(step)
        if self.kind != "fixed10" and ph != self._phase:
            self._phase = ph
            self._last = step
            return True
        if step - self._last >= self.interval(step):
            self._last = step
            return True
        return False


class Cache:
    """Dependency estimates between refreshes, with its own bookkeeping.

    Entries for positions that have since been committed are dropped, because
    a dependency to a written residue is no longer a parallel-commit risk.
    `coverage` is the share of currently available pairs that are measured,
    and it is the number that says whether the selector had anything to work
    with. A cache that empties before the next refresh makes the arm equal to
    confidence, which is a result to report rather than a bug to hide.
    """

    def __init__(self, L):
        self.L = L
        self.dep = np.zeros((L, L), dtype=np.float64)
        self.known = np.zeros((L, L), dtype=bool)
        self.age = 0
        self.refreshes = 0
        self.probed = []

    def put(self, dep, known, probed=()):
        self.dep, self.known = dep, known
        self.age = 0
        self.refreshes += 1
        self.probed = [int(p) for p in probed]

    def tick(self):
        self.age += 1

    def drop(self, positions):
        for p in positions:
            self.known[int(p), :] = False
            self.known[:, int(p)] = False

    def candidate_coverage(self, candidates):
        """Measured share of pairs among the positions actually in play.

        GLOBAL COVERAGE IS THE WRONG DENOMINATOR FOR A DECISION. Ten probes
        on 200 masked positions measure about 5 % of all directional pairs
        and cannot do better, so a 10 % global threshold is unreachable by
        construction and would reject a sampler that had everything it
        needed. What matters is whether the pairs among the handful of
        candidates being chosen between are measured, and after a refresh
        that is usually most of them.

        Global coverage is still reported, as a description of the cache
        rather than as a gate.
        """
        c = [int(i) for i in np.asarray(candidates).ravel()]
        if len(c) < 2:
            return 0.0
        sub = self.known[np.ix_(c, c)]
        pairs = len(c) * (len(c) - 1)
        return float(sub.sum() / pairs) if pairs else 0.0

    def coverage(self, avail):
        a = np.asarray(avail, dtype=bool)
        n = int(a.sum())
        if n < 2:
            return 0.0
        sub = self.known[np.ix_(a, a)]
        pairs = n * (n - 1)
        return float(sub.sum() / pairs) if pairs else 0.0

    def probed_still_masked(self, avail):
        if not self.probed:
            return 0.0
        a = np.asarray(avail, dtype=bool)
        return float(np.mean([a[p] for p in self.probed]))
