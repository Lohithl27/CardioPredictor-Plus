"""
max30102.py
Register-level driver for the MAX30102 pulse oximeter on a Raspberry Pi
(I2C bus 1, address 0x57). Wiring: VIN->3V3, GND->GND, SDA->GPIO2 (pin 3),
SCL->GPIO3 (pin 5). Leave INT unconnected.

FIFO averaging of 4 with a 400 Hz ADC gives 100 samples/s out (matches vitals.FS).
"""

from __future__ import annotations

import os
import time

ADDR = 0x57
PART_ID_REG = 0xFF
PART_ID_VALUE = 0x15

REG_FIFO_WR = 0x04
REG_FIFO_OVF = 0x05
REG_FIFO_RD = 0x06
REG_FIFO_DATA = 0x07
REG_FIFO_CFG = 0x08
REG_MODE = 0x09
REG_SPO2_CFG = 0x0A
REG_LED_RED = 0x0C
REG_LED_IR = 0x0D


class MAX30102:
    # 0x1F (about 6 mA) keeps the IR signal well below the 18-bit ceiling on a fingertip.
    # 0x3F came close to saturating. Override with the MAX30102_LED environment variable
    # (hex, for example MAX30102_LED=2F) if a particular finger or board needs another value.
    def __init__(self, bus_no: int = 1, led_current: int | None = None):
        from smbus2 import SMBus  # imported here so simulated runs need no smbus
        if led_current is None:
            led_current = int(os.environ.get("MAX30102_LED", "1F"), 16)
        self.led_current = led_current
        self.bus = SMBus(bus_no)
        self.configure()

    def configure(self) -> None:
        """(Re)start the sensor. Also used to recover after a power dip or loose wire."""
        part = self._read(PART_ID_REG)
        if part != PART_ID_VALUE:
            raise RuntimeError(f"MAX30102 not found at 0x{ADDR:02X} (part id 0x{part:02X})")
        self._write(REG_MODE, 0x40)          # reset
        time.sleep(0.1)
        for reg in (REG_FIFO_WR, REG_FIFO_OVF, REG_FIFO_RD):
            self._write(reg, 0x00)           # clear FIFO pointers
        self._write(REG_FIFO_CFG, 0x5F)      # average 4, rollover on
        self._write(REG_MODE, 0x03)          # SpO2 mode: red + IR
        self._write(REG_SPO2_CFG, 0x2F)      # ADC range 4096 nA, 400 Hz, 411 us pulse
        self._write(REG_LED_RED, self.led_current)
        self._write(REG_LED_IR, self.led_current)

    def sleep(self) -> None:
        """Shut the chip down (LEDs off, almost no current). wake() starts it again."""
        self._write(REG_MODE, 0x80)

    def wake(self) -> None:
        self.configure()

    def _retry(self, fn, *args):
        """A loose wire gives a brief I/O error: try a few times before giving up."""
        for attempt in range(4):
            try:
                return fn(*args)
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(0.01 * (attempt + 1))

    def _read(self, reg: int) -> int:
        return self._retry(self.bus.read_byte_data, ADDR, reg)

    def _write(self, reg: int, value: int) -> None:
        self._retry(self.bus.write_byte_data, ADDR, reg, value)

    def read_samples(self) -> list[tuple[int, int]]:
        """Return all new (ir, red) samples waiting in the FIFO."""
        wr = self._read(REG_FIFO_WR)
        rd = self._read(REG_FIFO_RD)
        count = (wr - rd) & 0x1F
        if count == 0 and self._read(REG_FIFO_OVF) > 0:
            count = 32                       # pointers wrapped: the FIFO is completely full
        out = []
        for _ in range(count):
            d = self._retry(self.bus.read_i2c_block_data, ADDR, REG_FIFO_DATA, 6)
            red = ((d[0] << 16) | (d[1] << 8) | d[2]) & 0x3FFFF
            ir = ((d[3] << 16) | (d[4] << 8) | d[5]) & 0x3FFFF
            out.append((ir, red))
        return out

    def close(self) -> None:
        self.bus.close()
