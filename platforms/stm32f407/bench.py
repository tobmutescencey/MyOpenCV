"""Build and run F407 DWT benchmarks. Flash is overwritten only with --flash."""
import argparse
import csv
from pathlib import Path
import re
import subprocess

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--flash", action="store_true", help="erase affected sectors and run all builds")
parser.add_argument("--serial", required=True, help="CMSIS-DAP serial")
parser.add_argument("--dsp-sum", action="store_true", help="use USADA8 for checksums")
parser.add_argument("--opt", choices=["Os", "O2", "O3"], help="run one optimization level")
parser.add_argument("--source", choices=["BGR888", "GRAY8", "YUYV", "UYVY", "RGB565_LE",
                                         "RGB565_BE"], default="BGR888")
parser.add_argument("--height", type=int, choices=[240, 480])
args = parser.parse_args()


def run(*cmd):
    proc = subprocess.run(cmd, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=120)
    if proc.returncode:
        raise SystemExit(proc.stdout)
    return proc.stdout


def measure(folder, height):
    binary = folder / "probe.bin"
    script = (f"init; reset halt; flash write_image erase {binary} 0x08000000 bin; "
              f"verify_image {binary} 0x08000000 bin; reset run; sleep 5000; halt; "
              "echo DATA=[read_memory 0x20000000 32 23]; "
              "echo RCC=[read_memory 0x40023804 32 2]; "
              "echo ACR=[read_memory 0x40023c00 32 1]; resume; shutdown")
    log = run("openocd", "-f", "interface/cmsis-dap.cfg", "-c", f"adapter serial {args.serial}",
              "-c", "transport select swd", "-f", "target/stm32f4x.cfg", "-c",
              "adapter speed 1000; gdb_port disabled; tcl_port disabled; telnet_port disabled",
              "-c", script)
    (root / folder / "run.log").write_text(log)

    def words(label):
        return [int(v, 0) for v in log.split(label + "=")[1].splitlines()[0].split()]

    data = words("DATA")
    pll, cfgr = words("RCC")
    if (pll & 0xf437fff != 0x7005410 or cfgr & 0xfcfc != 0x9408 or
            words("ACR")[0] & 0x707 != 0x705):
        raise SystemExit(log)
    rest = data[5] - sum(data[16:])
    if (len(data) != 23 or data[0] != 1 or data[8:12] != [height] * 4 or
            min(data[4:6] + data[16:] + [rest]) <= 0):
        raise SystemExit(log)
    return [(root / binary).stat().st_size, *data[1:6], *data[16:], rest]


if not re.fullmatch(r"[\w.-]+", args.serial):
    parser.error("invalid serial")
suffix = "-sum" if args.dsp_sum else ""
if args.opt:
    suffix += "-" + args.opt
if args.height:
    suffix += f"-{args.height}"
if args.source != "BGR888":
    suffix += "-" + args.source
output = root / "build" / f"benchmark{suffix}.csv"
output.parent.mkdir(exist_ok=True)
configs = []
for height in ([args.height] if args.height else [240, 480]):
    for opt in ([args.opt] if args.opt else ["Os", "O2", "O3"]):
        folder = Path("build") / f"{height}-{opt}{suffix}"
        run("cmake", "-S", ".", "-B", folder, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
            f"-DPROBE_SOURCE={args.source}", "-DPROBE_PROFILE=ON", f"-DPROBE_DSP_SUM={int(args.dsp_sum)}",
            f"-DPROBE_OPT={opt}", f"-DPROBE_QVGA={int(height == 240)}")
        run("cmake", "--build", folder, "-j6")
        configs.append((folder, height, opt))
if args.flash:
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("height opt flash budget peak stack first second input gray gaussian "
                        "threshold erode dilate callback other".split())
        for folder, height, opt in configs:
            row = [height, opt, *measure(folder, height)]
            print(*row, flush=True)
            writer.writerow(row)
            stream.flush()

    from summary import summarize
    summarize(output)
