"""检查已完成的 QVGA 或 VGA YUYV DMA 测试，仅读取现有固件报告。"""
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
cache = (folder / "CMakeCache.txt").read_text().splitlines()
target = "PROBE_TARGET:BOOL=ON" in cache
endurance = "PROBE_ENDURANCE:BOOL=ON" in cache
vga = "PROBE_VGA:BOOL=ON" in cache
height = 480 if vga else 240
capacity = 49152 if vga else 24576 if target else 8192
rates = [15, 20, 25, 30, 15]
if vga:
    # 首轮 VGA 扫频测试时尚不支持配置频率上限。
    high = next((int(line.split("=")[1]) for line in cache if line.startswith("PROBE_VGA_MAX:")), None)
    rates = [6, 8, 10, 12, 6] if high is None else [high - 3, high - 2, high - 1, high, 6]
if target:
    # 编号为 4 的试验结束时帧索引为 4。质心坐标以半像素为单位。
    if len(data) != 81 or data[8:16] != [4, 1280, 16, 12, 40, 32, 71, 55]:
        raise SystemExit("Unexpected moving target result")
    print("Target area 1280, bounds (16,12,40,32), centroid (35.5,27.5)")
elif data[8:16] != [240] * 4 + [9792080, 2447745, 3456525, 19538610]:
    raise SystemExit("Unexpected QVGA YUYV output")
if any(data[23:29]) or not 0 < data[2] <= data[1] <= capacity or not 0 < data[3] < 32768:
    raise SystemExit("Heap, workspace or stack check failed")
if vga and any(data[16:23]):
    print("Synchronous frame, DWT cycles (threshold fused into Gaussian)")
    for label, ticks in zip(["DMA", "Gray", "Gaussian", "Threshold", "Erode", "Dilate",
                             "Components"], data[16:23]):
        print(f"{label}: {ticks} cycles")
if len(data) == 81:
    valid = skipped = 0
    counts = [100, 100, 100, 10000 if endurance else 100, 5]
    if data[32:37] != [1, 1, 1, 0, 0]:
        raise SystemExit("DMA self-test or transfer failed")
    for i, rate in enumerate(rates):
        start = 41 + 8 * i
        fps, frames, ok, dropped, missing, irq, push, recovered = data[start:start + 8]
        if (fps != rate or frames != counts[i] or ok + dropped != frames
                or not dropped <= missing <= dropped * height or not irq or not push):
            raise SystemExit(f"Inconsistent trial {i}")
        if i == 4 and (ok, dropped, recovered) != (4, 1, 1):
            raise SystemExit("Injected stall did not recover")
        print(f"{fps} FPS: {ok}/{frames} complete, {missing} skipped rows, "
              f"max IRQ {irq / 168:.2f} us, max push {push / 168:.2f} us")
        valid += ok
        skipped += missing
    if data[29] != valid or sum(data[30:32]) + skipped != sum(counts) * height:
        raise SystemExit("Frame or row accounting mismatch")
    if target and valid != sum(counts) - 1:
        raise SystemExit("Unexpected frame loss in moving target test")
    sys.exit(0)

if data[29:37] != [100, 12000, 12000, 1, 1, 1, 0, 0]:
    raise SystemExit("DMA frame, ownership, timeout or data check failed")
wait, push, fastest, slowest = data[37:]
if not (wait and push and fastest and all(fastest <= n <= slowest for n in data[4:6])):
    raise SystemExit("Invalid DWT counters")
print(f"100 frames, 24000 rows, {fastest / 168000:.3f}–{slowest / 168000:.3f} ms/frame")
