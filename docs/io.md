# 图像、视频与摄像头

[项目首页](../README.md) · [文档索引](guide.md) · [构建与接入](build.md) · [技术路线](roadmap.md)

静态图像可直接使用 PGM 或 PPM。视频文件、交互窗口和摄像头分别依赖 FFmpeg、SDL2 和 Linux V4L2。

[io — PGM/PPM + JPEG 读写](#io--pgmppm--jpeg-读写) · [本地视频文件读写](#本地视频文件读写) · [摄像头采集](#摄像头采集) · [HighGUI 实时预览](#highgui-实时预览)

## io — PGM/PPM + JPEG 读写

`imread` 按**魔数**分派：`P5`/`P6` 走自己的 Netpbm 解析，`FF D8` 走 libjpeg。
`imwrite` 按**扩展名**分派：`.jpg`/`.jpeg` 走 JPEG，其余写 PGM/PPM。

```cpp
Mat imread(const std::string& path);                        // 失败抛 runtime_error
void imwrite(const std::string& path, const Mat& m, int jpegQuality = 95);
```

- **P6 读进来转成 BGR，写出去转回 RGB**。OpenCV 的颜色约定是 BGR，只有转一下才能和 `cv::cvtColor` 对应上，JPEG 同理
- 格式判断看内容不看扩展名：把 JPEG 改名成 `.pgm` 也能正确读出
- JPEG 编解码链 libjpeg（`find_package(JPEG)`，没装就只支持 PGM/PPM，配置时会打印提示）
- P5/P6 的魔数、宽、高和 `MAXVAL` 之间需要空白分隔。字段间的空白后可写 `#` 行注释。
- 宽、高必须是 `int` 范围内的正十进制数，仅支持 `MAXVAL=255`。`MAXVAL` 后只读取一个空白分隔符（CRLF 算一个），后面的空白或 `#` 按像素读取。
- 读取 P5/P6 时需要可定位的文件。分配图像前检查像素字节数和文件剩余长度。数字溢出、分隔符非法或像素数据不足时抛出 `std::runtime_error`。

测试：往返（写出去再读回来逐像素比）、PIL 交叉验证（`imwrite` 的文件 PIL 能读且像素一致）、cv2 交叉验证、CRLF 头部、ROI 写入（不连续路径）；JPEG 样图解码与 `cv::imread` 逐像素一致。编码测试检查 OpenCV 读回的尺寸和彩色图往返误差。

## 本地视频文件读写

通过 pkg-config 检测 libavformat、libavcodec（主版本至少 59）、libavutil 和 libswscale。
需要开发库，无需安装 ffmpeg 命令行程序。缺少依赖或配置 `-DMYCV_FFMPEG=OFF` 时，
文件读写的 `open` 返回 false，原有 V4L2 摄像头接口仍可使用。

```bash
cmake -S . -B build -DMYCV_FFMPEG=ON
cmake --build build --target sample_video
./build/sample_video input.mp4
./build/sample_video input.mp4 output.avi
./build/sample_video input.mp4 stable.mp4 --stabilize
```

只有播放需要 SDL2。播放时按空格暂停或继续，A/D 后退或前进约一秒，Q 或 Esc 退出。
导出示例拒绝覆盖已有文件。直接调用 `VideoWriter::open` 会覆盖同名文件，请与输入路径分开。

```cpp
mycv::VideoCapture cap("input.mp4");
if (!cap.isOpened() || cap.fps() <= 0) return 1;
mycv::VideoWriter out("result.mkv", cap.fps(), {cap.width(), cap.height()});
if (!out.isOpened()) return 1;
mycv::Mat frame;
while (cap.read(frame)) {
    if (!out.write(frame)) return 1;
}
if (!out.release() || !cap.eof()) return 1;
```

- `read` 按显示顺序输出独立的 U8C3 BGR 帧。失败时清空输出，`eof()` 区分正常读完和解码失败。文件解码格式取决于本机 FFmpeg。
- `width()`、`height()` 返回输出尺寸，`fps()` 返回平均或推测帧率。未知帧率返回 0。`frameCount()` 优先使用容器记录的帧数，未知时返回 0，读到 EOF 后更新为实际帧数。
- `position()` 返回下一帧序号，从 0 开始。`seekFrame(i)` 成功后下次读取第 i 帧，失败时保留原位置。为准确处理变帧率和延迟帧，当前从头解码到目标帧，长视频远距离定位较慢。
- 输出为恒定帧率、单视频轨，不复制音频、字幕或原始时间戳。按平均帧率导出变帧率视频时，局部播放速度可能变化。支持 U8C1 和 U8C3（包括非连续 ROI），每帧须与打开时指定的尺寸相同。显式检查 `release()` 返回值以发现延迟写入错误。

| 输出扩展名 | 编码 | 说明 |
|---|---|---|
| .mp4 | MPEG-4 Part 2 | 有损，YUV 4:2:0，宽高均须为偶数 |
| .avi | MJPEG | 有损，各帧独立压缩 |
| .mkv | FFV1 | 无损，适合保存像素级处理结果 |

## 摄像头采集

Linux 下使用单平面 V4L2 Streaming 设备，优先选择 YUYV（BT.601 有限范围），
启用 libjpeg 时可回退到 MJPEG。其他平台上 `open` 返回 false。

```cpp
mycv::VideoCapture cap(0, 640, 480, 30);
mycv::Mat frame;
while (cap.read(frame)) {
    // frame 是独立的 U8C3 BGR 图像，可在下一次读取后继续使用。
}
```

`open(index, width, height, fps)` 会先关闭旧设备。默认请求 640×480，
fps 默认 0，沿用驱动设置。用 `isOpened()` 检查打开结果，
用 `width()`、`height()`、`fps()` 获取协商值（未知帧率为 0）。
等待约 2 秒超时、坏帧或设备错误时，`read` 清空输出并返回 false。
`release()` 或析构时停止采集。

在已配置的构建目录中编译示例，读取 /dev/video0 的 30 帧并将最后一帧保存到当前目录的 capture.ppm（覆盖同名文件）。

```bash
cmake --build build --target sample_capture
./build/sample_capture
```

## HighGUI 实时预览

安装 SDL2 开发包后重新配置。Linux 下可运行以下示例，按 Q、Esc 或关闭窗口退出。末尾加帧数（例如 `./build/sample_preview 60`）可自动结束。

```bash
cmake -S . -B build
cmake --build build --target sample_preview
./build/sample_preview
```

按数字键切换模式，0 显示原图，1 为 Shi-Tomasi，2 为 Harris，3 为 FAST-9，4 为 BRIEF 匹配，5 为 ORB 匹配，6 为 ORB + RANSAC，7 为光流轨迹，8 为防抖对比。

- `./build/sample_preview --flow` 使用模拟运动图案，无需摄像头。末尾加帧数可自动退出。
- `./build/sample_preview 0 7` 使用摄像头。黄色点表示当前跟踪位置，蓝色线条显示最近 24 帧的轨迹。空格清空轨迹并重新检测。
- 模式 7 剔除正反向跟踪偏差大于 1 像素或正向灰度误差大于 25 的点。剩余点少于 60 时补充 Shi-Tomasi 角点，最多 100 个。

运行 `./build/sample_preview 0 5` 可直接用 ORB 匹配参考帧和当前帧。空格重设参考帧，橙线连接互为最近邻且汉明距离不超过 48 的点。48 是演示阈值，仍可能误匹配。
运行 `./build/sample_preview 0 6` 只显示通过 RANSAC 的匹配。示例最多采样 250 次，至少有 8 个内点时才绘制匹配和有效的参考帧投影边界（青色）。
也可以用 `./build/sample_preview 0 1` 直接进入 Shi-Tomasi 模式，第一个参数 0 表示不限帧数。

在主线程调用以下接口。显示循环中每帧调用一次 `waitKey` 处理事件。

| 接口 | 行为 |
|---|---|
| `imshow(name, image)` | 显示 U8C1 灰度或 U8C3 BGR，支持 ROI。同名窗口复用，尺寸随图像更新 |
| `waitKey(delay = 0)` | 等待按键并返回 SDL 键码。正值按毫秒超时，非正值持续等待。超时或无窗口返回 -1，关闭最后一个窗口返回 27 |
| `destroyAllWindows()` | 关闭所有 MyOpenCV 窗口，可重复调用 |

未检测到 SDL2 时仍可构建库，此时不构建预览示例，调用 `imshow` 会抛出 `std::runtime_error`。
