"""Check a completed QVGA YUYV DMA run. This only reads the existing firmware report."""
import subprocess
import sys
from pathlib import Path

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "build/dma")
proc = subprocess.run(["cmake", "--build", folder, "--target", "report"],
                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=20)
print(proc.stdout)
proc.check_returncode()
lines = [row for row in proc.stdout.splitlines() if row.startswith("0x")]
if len(lines) != 1 or len(lines[0].split()) not in (41, 81):
    raise SystemExit("Expected a DMA or paced report")
data = [int(x, 16) for x in lines[0].split()]
if data[0] != 1:
    raise SystemExit(f"Probe status {data[0]:#x} (zero means still running)")
if data[8:16] != [240] * 4 + [9792080, 2447745, 3456525, 19538610]:
    raise SystemExit("Unexpected QVGA YUYV output")
if any(data[23:29]) or not 0 < data[2] <= data[1] <= 8192 or not 0 < data[3] < 32768:
    raise SystemExit("Heap, workspace or stack check failed")
if len(data) == 81:
    valid = skipped = 0
    if data[32:37] != [1, 1, 1, 0, 0]:
        raise SystemExit("DMA self-test or transfer failed")
    for i, rate in enumerate([15, 20, 25, 30, 15]):
        start = 41 + 8 * i
        fps, frames, ok, dropped, missing, irq, push, recovered = data[start:start + 8]
        if (fps != rate or frames != (5 if i == 4 else 100) or ok + dropped != frames
                or not dropped <= missing <= dropped * 240 or not irq or not push):
            raise SystemExit(f"Inconsistent trial {i}")
        if i == 4 and (ok, dropped, recovered) != (4, 1, 1):
            raise SystemExit("Injected stall did not recover")
        print(f"{fps} FPS: {ok}/{frames} complete, {missing} skipped rows, "
              f"max IRQ {irq / 168:.2f} us, max push {push / 168:.2f} us")
        valid += ok
        skipped += missing
    if data[29] != valid or sum(data[30:32]) + skipped != 405 * 240:
        raise SystemExit("Frame or row accounting mismatch")
    sys.exit(0)

if data[29:37] != [100, 12000, 12000, 1, 1, 1, 0, 0]:
    raise SystemExit("DMA frame, ownership, timeout or data check failed")
wait, push, fastest, slowest = data[37:]
if not (wait and push and fastest and all(fastest <= n <= slowest for n in data[4:6])):
    raise SystemExit("Invalid DWT counters")
print(f"100 frames, 24000 rows, {fastest / 168000:.3f}–{slowest / 168000:.3f} ms/frame")
