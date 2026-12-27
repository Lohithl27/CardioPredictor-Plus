import time
from sensor_service import SensorService


class FakeSource:
    def __init__(self):
        self.slept = 0
        self.woke = 0
        self.t = 0

    def read_samples(self):
        time.sleep(0.05)
        return [(800, 700)] * 5

    def sleep(self):
        self.slept += 1

    def wake(self):
        self.woke += 1


def test_sensor_sleeps_when_idle_and_wakes_on_request():
    src = FakeSource()
    svc = SensorService(src, "max30102", idle_seconds=0.2)
    svc.start()
    try:
        deadline = time.time() + 4
        while not svc.asleep and time.time() < deadline:
            time.sleep(0.1)
        assert svc.asleep and src.slept == 1
        assert svc.get_live()["asleep"] is True and svc.get_live()["finger"] is False
        svc.wake()
        deadline = time.time() + 4
        while svc.asleep and time.time() < deadline:
            time.sleep(0.1)
        assert not svc.asleep and src.woke == 1
    finally:
        svc.stop()


def test_finger_keeps_sensor_awake():
    svc = SensorService(FakeSource(), "max30102", idle_seconds=5)
    svc._active_until = 0
    svc.live = {"finger": True}
    svc._maybe_sleep(time.monotonic())
    assert not svc.asleep and svc.source.slept == 0
    assert svc._active_until > time.monotonic()


def test_sensor_without_sleep_support_never_sleeps():
    class Plain:
        def read_samples(self):
            return []
    svc = SensorService(Plain(), "simulated", idle_seconds=0.1)
    svc._active_until = 0
    svc.live = {"finger": False}
    svc._maybe_sleep(time.monotonic())
    assert not svc.asleep and not svc.can_sleep()


def test_idle_zero_keeps_sensor_running():
    svc = SensorService(FakeSource(), "max30102", idle_seconds=0)
    svc.live = {"finger": False}
    svc._maybe_sleep(time.monotonic() + 1000)
    assert not svc.asleep
