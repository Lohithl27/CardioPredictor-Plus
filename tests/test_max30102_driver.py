"""MAX30102 driver logic against a fake I2C bus (no hardware needed)."""
import sys, types
import pytest


class FakeBus:
    def __init__(self, fail_first=0):
        self.regs = {0xFF: 0x15, 0x04: 0, 0x05: 0, 0x06: 0}
        self.fail = fail_first
        self.writes = []

    def read_byte_data(self, addr, reg):
        if self.fail > 0:
            self.fail -= 1
            raise OSError(5, "Input/output error")
        return self.regs.get(reg, 0)

    def write_byte_data(self, addr, reg, val):
        self.writes.append((reg, val))
        self.regs[reg] = val

    def read_i2c_block_data(self, addr, reg, n):
        return [0x01, 0x00, 0x00, 0x02, 0x00, 0x00][:n]

    def close(self):
        pass


def make(monkeypatch, bus, **kw):
    fake = types.ModuleType("smbus2")
    fake.SMBus = lambda n: bus
    monkeypatch.setitem(sys.modules, "smbus2", fake)
    from hardware.max30102 import MAX30102
    return MAX30102(**kw)


def test_default_led_is_1f(monkeypatch):
    monkeypatch.delenv("MAX30102_LED", raising=False)
    bus = FakeBus()
    s = make(monkeypatch, bus)
    assert (0x0D, 0x1F) in bus.writes and (0x0C, 0x1F) in bus.writes
    assert s.led_current == 0x1F


def test_led_env_override(monkeypatch):
    monkeypatch.setenv("MAX30102_LED", "2F")
    bus = FakeBus()
    make(monkeypatch, bus)
    assert (0x0D, 0x2F) in bus.writes


def test_transient_io_error_is_retried(monkeypatch):
    bus = FakeBus()
    s = make(monkeypatch, bus)
    bus.fail = 2                                   # two glitches, then fine
    assert s._read(0xFF) == 0x15


def test_persistent_io_error_still_raises(monkeypatch):
    bus = FakeBus()
    s = make(monkeypatch, bus)
    bus.fail = 99
    with pytest.raises(OSError):
        s._read(0xFF)


def test_full_fifo_is_read(monkeypatch):
    bus = FakeBus()
    s = make(monkeypatch, bus)
    bus.regs[0x04] = 5; bus.regs[0x06] = 5; bus.regs[0x05] = 3   # wr == rd but overflowed
    assert len(s.read_samples()) == 32
    bus.regs[0x05] = 0
    assert s.read_samples() == []
