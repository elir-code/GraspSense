"""
ReplayEMG: play back a recorded envelope from a CSV.

Expected CSV: two columns, time in seconds and envelope value 0-1023, e.g.
    t,env
    0.000,102
    0.002,99
A header row is optional, and the column names don't matter, so the
emg.csv written by our own session logger (t,value) replays as-is.

Samples are re-emitted with the original spacing between them, but stamped
with the *current* time.monotonic(), so the rest of the pipeline can't tell a
replay from a live sensor.
"""
import csv
import time

from .base import EMGSource


def load_csv(path):
    times, values = [], []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            try:
                times.append(float(row[0]))
                values.append(int(round(float(row[1]))))
            except ValueError:
                continue  # header or junk line
    if len(times) < 2:
        raise ValueError(f"{path}: need at least 2 numeric rows of (t, env)")
    return times, values


class ReplayEMG(EMGSource):
    def __init__(self, cfg, path):
        super().__init__(cfg["rate_hz"])
        self.loop = cfg["replay_loop"]
        self.times, self.values = load_csv(path)
        print(f"[ReplayEMG] {len(self.values)} samples, "
              f"{self.times[-1] - self.times[0]:.1f} s from {path}")

    def samples(self):
        while not self._stop.is_set():
            t0_file = self.times[0]
            t0_now = time.monotonic()
            for t_file, v in zip(self.times, self.values):
                if self._stop.is_set():
                    return
                due = t0_now + (t_file - t0_file)
                delay = due - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                yield time.monotonic(), max(0, min(1023, v))
            if not self.loop:
                print("[ReplayEMG] end of file")
                return
