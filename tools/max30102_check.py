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
secs = int(sys.argv[2]) if len(sys.argv) > 2 else 15
s = MAX30102(led_current=led)
print(f"LED current register 0x{led:02X}. Recording {secs} s, keep still...")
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
ac = np.std(ir - np.convolve(ir, np.ones(100) / 100, mode="same"))
print(f"samples: {len(a)} in {elapsed:.1f} s = {len(a)/elapsed:.1f}/s (expected 100)")
print(f"FIFO overflow counter at end: {ovf} (non-zero means samples were lost)")
print(f"IR  mean {ir.mean():.0f}  min {ir.min():.0f}  max {ir.max():.0f}   (18-bit limit 262143)")
print(f"RED mean {red.mean():.0f}  min {red.min():.0f}  max {red.max():.0f}")
print(f"IR pulse swing (AC std): {ac:.0f}   ratio AC/DC: {100*ac/ir.mean():.2f} %  (good: 0.2 to 3 %)")
if ir.max() >= 262000: print("-> IR is SATURATED: lower the LED current (try 0x1F) or press less.")
elif ir.mean() < 30000: print("-> IR is LOW: no finger, or press a little more / raise LED current (try 0x7F).")
v = estimate_vitals(a[:, [0, 1]].reshape(-1, 2))
print("app estimate:", v)
out = root / "max30102_raw.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["ir", "red"]); w.writerows(rows)
print("raw samples saved to", out)
