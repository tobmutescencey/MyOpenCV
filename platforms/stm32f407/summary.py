"""Convert the raw second-frame counters to a Markdown report."""
import csv
from pathlib import Path


def summarize(path):
    lines = [
        "# STM32F407ZGT6 · 168 MHz · DWT",
        "",
        "每组复位运行两帧，以下按第二帧计算。时间按标称频率折算，含合成输入与回调。",
        "",
        "| 分辨率 | 优化 | Flash B | 工作区峰值 B | 栈估值 B | 周期/像素 | ms/帧 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    parts = [
        "", "## 第二帧各项周期 / 输入像素", "",
        "| 分辨率 | 优化 | 输入 | 灰度 | 高斯 | 两次阈值 | 腐蚀 | 膨胀 | 四路回调 | 其余 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    with path.open() as stream:
        for row in csv.DictReader(stream):
            h = int(row["height"])
            w = h * 4 // 3
            total = int(row["second"])
            prefix = f"| {w}×{h} | -{row['opt']} | "
            lines.append(prefix + f"{row['flash']} | {row['peak']} | {row['stack']} | "
                         f"{total / (w*h):.2f} | {total / 168000:.2f} |")
            fields = "input gray gaussian threshold erode dilate callback other".split()
            parts.append(prefix + " | ".join(f"{int(row[k]) / (w*h):.2f}" for k in fields) + " |")
    path.with_suffix(".md").write_text("\n".join(lines + parts) + "\n")


if __name__ == "__main__":
    summarize(Path(__file__).resolve().parent / "build/benchmark.csv")
