"""Count everything the sampler spends, because the claim is about cost.

Four numbers, kept apart on purpose. A probe is a sequence-level forward
evaluation, but ten probes can go through the model as one batched call, so
reporting only one of the two either overstates or understates the cost
depending on which you pick. Both are recorded, plus wall-clock, which is the
only number a reader can compare across methods.

Structure evaluation is never timed in here: folding is a separate stage and
mixing it in would hide the sampler's cost.
"""
import time


def now():
    """A timestamp that is meaningful for GPU work.

    CUDA kernels are asynchronous, so time.time() around a model call returns
    when the work was QUEUED, not when it finished. Without synchronising,
    dependency-scoring time is systematically understated and the whole
    quality-against-runtime comparison tilts in favour of whichever arm
    queues the most work. Synchronising costs a little and makes the numbers
    mean what they say.
    """
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:                                   # noqa: BLE001
        pass
    return time.perf_counter()


class Budget:
    def __init__(self):
        self.gen_nfe = 0          # sequence-level passes for generation
        self.probe_nfe = 0        # sequence-level passes for dependency
        self.model_calls = 0      # actual batched forward calls
        self.attn_calls = 0       # calls that also returned attention
        self.seconds_total = 0.0
        self.seconds_scoring = 0.0   # time inside dependency work
        self.seconds_attention = 0.0  # extra time from extracting attention
        self.frozen_calls = 0     # frozen ESM-2 forwards, if attached
        self.frozen_seconds = 0.0
        self._t0 = None

    def start(self):
        self._t0 = now()
        return self

    def stop(self):
        if self._t0 is not None:
            self.seconds_total += now() - self._t0
            self._t0 = None
        return self

    def gen(self, n_seq=1, calls=1):
        self.gen_nfe += n_seq
        self.model_calls += calls

    def probe(self, n_seq, calls=1, seconds=0.0, attention=False):
        self.probe_nfe += n_seq
        self.model_calls += calls
        self.seconds_scoring += seconds
        if attention:
            self.attn_calls += calls

    def note_attention(self, seconds):
        """Attention extraction spends no extra evaluation, but it disables
        the fused kernel and materialises an L-by-L matrix per layer, so its
        cost is real and shows up in wall clock. Recorded separately so the
        attention arm is never described as free when it is only
        evaluation-free."""
        self.attn_calls += 1
        self.seconds_attention += seconds

    def note_frozen(self, model):
        """Charge the frozen ESM-2 identity channel, if there is one.

        Every model call -- generation step AND dependency probe -- drags a
        frozen 150 M forward behind it, because the encoder must see the live
        mask and so nothing can be precomputed. Reporting NFE alone would
        make the ESM-2 arm look as cheap as the from-scratch one. Called once
        at the end of a cell: the encoder counts its own calls and seconds.

        `frozen_seconds` is a SUBSET of `seconds_total`, not an addition to
        it: the frozen forward happens inside the timed region. It is split
        out so a reader can see how much of the arm's wall clock is the
        pretrained prior rather than the sampler.
        """
        esm = getattr(model, "esm", None) if getattr(
            model, "esm_dim", None) else None
        if esm is None:
            return self
        self.frozen_calls += int(esm.stats["calls"])
        self.frozen_seconds += float(esm.stats["seconds"])
        esm.reset_stats()
        return self

    def as_dict(self):
        return dict(gen_nfe=self.gen_nfe, probe_nfe=self.probe_nfe,
                    total_nfe=self.gen_nfe + self.probe_nfe,
                    model_calls=self.model_calls, attn_calls=self.attn_calls,
                    seconds_total=round(self.seconds_total, 3),
                    seconds_scoring=round(self.seconds_scoring, 3),
                    seconds_attention=round(self.seconds_attention, 3),
                    frozen_calls=self.frozen_calls,
                    frozen_seconds=round(self.frozen_seconds, 3))
