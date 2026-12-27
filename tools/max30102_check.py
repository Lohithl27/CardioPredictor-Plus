"""Raw MAX30102 check. Stop the service first: sudo systemctl stop cardiopredictor
Run from the project folder:  .venv/bin/python tools/max30102_check.py [led_hex] [seconds]
Keep a fingertip resting lightly on the sensor while it records."""
import sys, time, csv, pathlib
import numpy as np
root = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(root / "src"), str(root / "src" / "hardware")]
from max30102 import MAX30102
from vitals import estimate_vitals

led = int(sys.argv[1], 16) if len(sys.argv) > 1 else 0x3F
secs = int(sys.argv[2]) if len(sys.argv) > 2 else 20
s = MAX30102(led_current=led)
print(f"LED current register 0x{led:02X}. Place a fingertip on the sensor now and rest it lightly...")
t0 = time.time()
while True:                                   # wait until a finger is on the sensor
    got = s.read_samples()
    if got and np.mean([g[0] for g in got]) > 30000:
        break
    time.sleep(0.05)
    if time.time() - t0 > 60:
        sys.exit("No finger detected within 60 s.")
print("Finger found. Settling 4 s, then recording; keep still...")
t0 = time.time()
while time.time() - t0 < 4:
    s.read_samples(); time.sleep(0.02)
rows, t0 = [], time.time()
while time.time() - t0 < secs:
    got = s.read_samples()
    rows += got
    if not got:
        time.sleep(0.02)
ovf = s._read(0x05)
elapsed = time.time() - t0
s.close()
a = np.array(rows, dtype=float)
if len(a) < 50:
    sys.exit(f"Only {len(a)} samples read: the FIFO is not filling.")
ir, red = a[:, 0], a[:, 1]
def bandpass(x, lo=0.7, hi=3.0, fs=100):
    X = np.fft.rfft(x - x.mean()); f = np.fft.rfftfreq(len(x), 1 / fs)
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, len(x))
ac = np.std(bandpass(ir))                      # heartbeat-band swing only (drift removed)
steps = np.abs(np.diff(np.convolve(ir, np.ones(25) / 25, mode="valid")[::25])) / ir.mean()
print(f"samples: {len(a)} in {elapsed:.1f} s = {len(a)/elapsed:.1f}/s (expected 100)")
print(f"FIFO overflow counter at end: {ovf} (non-zero means samples were lost)")
print(f"IR  mean {ir.mean():.0f}  min {ir.min():.0f}  max {ir.max():.0f}   (18-bit limit 262143)")
print(f"RED mean {red.mean():.0f}  min {red.min():.0f}  max {red.max():.0f}")
pct = 100 * ac / ir.mean()
print(f"IR heartbeat-band swing (std): {ac:.0f} counts = {pct:.2f} % of the signal")
print("  -> " + ("STRONG pulse, detection should work." if pct >= 0.4 else
      "usable but weak; improve contact." if pct >= 0.15 else
      "VERY WEAK pulse: fingertip contact or warmth is the problem, not the code."))
if steps.max() > 0.001: print("  -> The signal has sudden steps: the finger or sensor MOVED during recording.")
if ir.max() >= 262000: print("-> IR is SATURATED: lower the LED current (try 0x1F) or press less.")
elif ir.mean() < 30000: print("-> IR is LOW: no finger, or press a little more / raise LED current (try 0x7F).")
print("per second  IR min..max (a steady finger stays within about +-10 % of its mean):")
for k in range(0, len(a) - 99, 100):
    c = ir[k:k + 100]
    print(f"  s{k//100:>2}: {c.min():8.0f} .. {c.max():8.0f}")
v = estimate_vitals(a[:, [0, 1]].reshape(-1, 2))
print("app estimate:", v)
out = root / "max30102_raw.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["ir", "red"]); w.writerows(rows)
print("raw samples saved to", out)
