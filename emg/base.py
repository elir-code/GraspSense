"""
EMGSource: the common interface every EMG backend implements.

A backend only has to write `samples()`, a generator that yields
(time.monotonic(), value 0-1023) at roughly `rate_hz`. This base class runs
that generator in a background thread and buffers the samples in a queue.

The main loop runs at camera speed (~30 Hz), so once per frame it calls
`drain()` to collect every sample that arrived since the last call
(~16 samples at 500 Hz / 30 fps).
"""
import queue
import threading
import time


class EMGSource:
    def __init__(self, rate_hz=500):
        self.rate_hz = rate_hz
        self._q = queue.Queue()
        self._stop = threading.Event()
        self._thread = None

    # --- to implement in subclasses -----------------------------------
    def samples(self):
        """Yield (t_monotonic, value) forever (or until the data runs out)."""
        raise NotImplementedError

    # --- shared machinery ---------------------------------------------
    def start(self):
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self):
        for sample in self.samples():
            if self._stop.is_set():
                break
            self._q.put(sample)

    def drain(self):
        """Return all samples received since the last call (oldest first)."""
        out = []
        while True:
            try:
                out.append(self._q.get_nowait())
            except queue.Empty:
                return out

    def stop(self):
        self._stop.set()

    def handle_key(self, key):
        """Keyboard hook; only SimEMG uses it."""
        return False


def paced(rate_hz, stop_event):
    """
    Generator that ticks at rate_hz and yields the monotonic time of each tick.
    Uses an absolute schedule (next_t += period) so timing errors don't
    accumulate; if we fall behind (e.g. the OS paused us) it resynchronises
    instead of bursting to catch up.
    """
    period = 1.0 / rate_hz
    next_t = time.monotonic()
    while not stop_event.is_set():
        now = time.monotonic()
        if now < next_t:
            time.sleep(next_t - now)
        elif now - next_t > 0.1:      # >100 ms behind: resync
            next_t = now
        yield time.monotonic()
        next_t += period
