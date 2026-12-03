"""
PCA9685Hand: 5 finger servos on a PCA9685 16-channel PWM board (Jetson).

Wiring: PCA9685 on the Orin Nano 40-pin header I2C (pins 3/5 = bus 7),
address 0x40; servos on channels 0-4 (thumb, index, middle, ring, pinky);
servo power from a separate 5-6 V supply, NOT the Jetson.
Check it is visible with:  sudo i2cdetect -y -r 7   (should show 40)

Driver: a minimal PCA9685 driver on top of smbus2 (pure Python, no board
detection), rather than Adafruit Blinka, whose board detection may not know
a brand-new JetPack. smbus2 is imported inside __init__ (lazily), so the
simulator never needs it.

Angle mapping: flexion 0..90 deg is mapped linearly onto the per-finger
pulse widths open_us..closed_us from CONFIG["hand"], which is where each
servo's direction and range get calibrated.
"""
import time

from .base import HandOutput

# PCA9685 registers
MODE1, MODE2, PRESCALE, LED0_ON_L = 0x00, 0x01, 0xFE, 0x06
SLEEP, AUTO_INC, RESTART = 0x10, 0x20, 0x80
OSC_HZ = 25_000_000


class PCA9685Hand(HandOutput):
    def __init__(self, poses, cfg):
        from smbus2 import SMBus           # lazy: only needed on real hardware

        self.cfg = cfg
        self.addr = cfg["i2c_address"]
        self.bus = SMBus(cfg["i2c_bus"])
        self._set_pwm_freq(cfg["pwm_hz"])
        print(f"[PCA9685Hand] bus {cfg['i2c_bus']} addr 0x{self.addr:02x} "
              f"channels {cfg['channels']} @ {cfg['pwm_hz']} Hz")
        super().__init__(poses)
        self.set_grasp("open")

    def _set_pwm_freq(self, hz):
        prescale = round(OSC_HZ / (4096 * hz)) - 1          # 121 for 50 Hz
        self.bus.write_byte_data(self.addr, MODE2, 0x04)    # totem-pole outputs
        self.bus.write_byte_data(self.addr, MODE1, SLEEP)   # prescale is only writable while asleep
        self.bus.write_byte_data(self.addr, PRESCALE, prescale)
        self.bus.write_byte_data(self.addr, MODE1, AUTO_INC)  # wake, auto-increment registers
        time.sleep(0.005)                                     # oscillator start-up
        self.bus.write_byte_data(self.addr, MODE1, AUTO_INC | RESTART)

    def _set_pulse_us(self, channel, us):
        period_us = 1_000_000 / self.cfg["pwm_hz"]
        off = int(round(us / period_us * 4096))
        off = max(0, min(4095, off))
        # ON at tick 0, OFF at tick `off`: 4 registers per channel
        self.bus.write_i2c_block_data(self.addr, LED0_ON_L + 4 * channel,
                                      [0, 0, off & 0xFF, off >> 8])

    def _apply(self, angles, name, closure):
        c = self.cfg
        for ch, flex, us0, us90 in zip(c["channels"], angles, c["open_us"], c["closed_us"]):
            k = min(max(flex / 90.0, 0.0), 1.0)
            self._set_pulse_us(ch, us0 + k * (us90 - us0))

    def close(self):
        self.bus.close()
