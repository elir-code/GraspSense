"""
MCP3008EMG: real EMG envelope from an MCP3008 10-bit ADC over SPI (Jetson).

Wiring: envelope output of the EMG front end -> MCP3008 CH0;
MCP3008 on SPI0 CS0 = /dev/spidev0.0 (enable SPI on the 40-pin header with
`sudo /opt/nvidia/jetson-io/jetson-io.py` first).

The SPI loop runs in its own *process* (not a thread) so 500 Hz sampling is
not disturbed by the GIL while YOLO and drawing run in the main process.
Samples come back through a multiprocessing.Queue; drain() empties it.
The process is started with the "spawn" method: forking a process that
already has torch / CUDA threads is unsafe.

Timestamps are taken in the worker with time.monotonic(). On Linux that is
the system-wide CLOCK_MONOTONIC, so they are directly comparable with the
camera timestamps in the main process. (macOS starts the clock near 0 for
each process, but this backend only runs on the Jetson.)

spidev is imported inside the worker, so this file can be imported on a Mac.

Wiring check on the Jetson, before running the whole pipeline:
    sudo ~/yolo-env/bin/python -m emg.mcp3008
prints the raw reading 10 times a second with a bar; relax, then squeeze.
"""
import multiprocessing as mp
import queue
import time

from .base import EMGSource, paced


def read_mcp3008(spi, channel):
    """One single-ended conversion: 3-byte transaction, 10-bit result."""
    r = spi.xfer2([1, (8 + channel) << 4, 0])
    return ((r[1] & 0x03) << 8) | r[2]


def _spi_worker(cfg, out_q, stop_event):
    """Runs in the child process."""
    try:
        import spidev
        spi = spidev.SpiDev()
        spi.open(cfg["spi_bus"], cfg["spi_device"])     # /dev/spidev0.0
        spi.max_speed_hz = cfg["spi_speed_hz"]
        spi.mode = cfg["spi_mode"]
    except Exception as e:  # report to the main process instead of dying silently
        out_q.put(("error", f"MCP3008 SPI open failed: {e!r}"))
        return
    try:
        for t in paced(cfg["rate_hz"], stop_event):
            out_q.put((t, read_mcp3008(spi, cfg["adc_channel"])))
    except Exception as e:
        out_q.put(("error", f"MCP3008 read failed: {e!r}"))
    finally:
        spi.close()


class MCP3008EMG(EMGSource):
    def __init__(self, cfg):
        super().__init__(cfg["rate_hz"])
        self.cfg = cfg
        self._pending = []
        ctx = mp.get_context("spawn")
        self._mq = ctx.Queue()
        self._mstop = ctx.Event()
        self._proc = ctx.Process(target=_spi_worker, args=(cfg, self._mq, self._mstop), daemon=True)

    def start(self):
        self._proc.start()
        # Fail fast: wait (max 5 s) for the first sample or an error.
        try:
            first = self._mq.get(timeout=5.0)
        except queue.Empty:
            raise RuntimeError("MCP3008 worker produced no samples within 5 s")
        self._check(first)
        self._pending = [first]
        print(f"[MCP3008EMG] streaming from /dev/spidev{self.cfg['spi_bus']}.{self.cfg['spi_device']} "
              f"ch{self.cfg['adc_channel']} @ {self.rate_hz} Hz")

    @staticmethod
    def _check(sample):
        if isinstance(sample[0], str):          # ("error", message) from the worker
            raise RuntimeError(sample[1])

    def drain(self):
        out, self._pending = self._pending, []
        while True:
            try:
                s = self._mq.get_nowait()
            except queue.Empty:
                break
            self._check(s)
            out.append(s)
        if not out and not self._proc.is_alive():
            raise RuntimeError("MCP3008 worker process exited")
        return out

    def stop(self):
        self._mstop.set()
        if self._proc.is_alive():            # False if it never started (start() failed)
            self._proc.join(timeout=1.0)
            if self._proc.is_alive():
                self._proc.terminate()

    def samples(self):  # not used: the worker process produces the samples
        raise NotImplementedError


if __name__ == "__main__":
    # Wiring check: print CH0 10x per second until Ctrl+C.
    #   about 0-100 relaxed and rising when you squeeze -> wiring is fine
    #   stuck at 0       -> no signal: check ENV -> CH0, MyoWare power, electrodes
    #   stuck at 1023    -> MyoWare gain screw too high (or ENV on 5 V)
    #   random 0..1023   -> MCP3008 wiring (CLK/DIN/DOUT/CS) or a floating input
    import spidev
    from config import CONFIG

    c = CONFIG["emg"]
    spi = spidev.SpiDev()
    spi.open(c["spi_bus"], c["spi_device"])
    spi.max_speed_hz = c["spi_speed_hz"]
    spi.mode = c["spi_mode"]
    print(f"/dev/spidev{c['spi_bus']}.{c['spi_device']} CH{c['adc_channel']} (0-1023, Ctrl+C to stop)")
    try:
        while True:
            v = read_mcp3008(spi, c["adc_channel"])
            print(f"{v:5d}  {v * 3.3 / 1023:4.2f} V  " + "#" * (v // 16), flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        spi.close()
