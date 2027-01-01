# 平面视觉阶段基线

[性能报告目录](README.md) · [文档索引](../guide.md) · [测量与复跑](../build.md#编译与测试)

2027-01-01，基于 `afe758f` 和本轮标定文件、NEON 扩展。网页预览在库外独立构建。本文保留旧相机安装位置的验证记录，不提供可复用的桌面位姿。

## 树莓派 5 实拍记录

使用 640 × 480 USB 相机、12 × 10 内角点、16 mm 方格。以下为先前实机试验记录。

| 项目 | 验证方法 | 结果 |
|---|---|---|
| 相机内参 | 15 张不同姿态照片共同拟合 | 重投影 RMS 0.1622 px |
| 留出验证 | 前 12 张重新拟合，最后 3 张共 360 个角点验证 | RMS 0.1667 px，最大 0.4126 px |
| 分区验证 | 按图像中心矩形和其余区域分组 | 中心 300 点 RMS 0.1717 px，边缘 60 点 RMS 0.1385 px |
| 工作平面 | 平放棋盘，120 点估计棋盘到相机的位姿 | 重投影 RMS 0.1929 px |
| 水平位移 | 操作者沿格线移动红色鼠标两格 | 名义 32 mm，显示 31 mm，单次差值 1 mm |
| 动态预览 | 移动鼠标观察轨迹、实测中心与外推位置 | 完成目视检查，未统计实机预测误差分布 |

留出照片只对 12 张重新拟合的模型独立。位移试验使用同一棋盘格作长度参考，未控制目标高度和手动对齐误差。不能据此承诺全视野 ±1 mm 精度。后续需用独立量具分区重复测量。

## 软件回归

| 环境 | 验证范围 | 通过 |
|---|---|---|
| x86-64，Clang 21，Release | 含可选 OpenCV 对拍 | 70/70 |
| AArch64，Clang 21，QEMU 用户态，Release | 关闭 OpenCV 对拍、JPEG、FFmpeg、SDL2、OpenMP，保留 NEON | 54/54 |

本轮扩展了 NEON 的有符号 16 位单方向 Sobel 和双方向梯度。行内核测试覆盖宽度 1 至 66、非连续视图、正负极值和边界。模拟执行验证了数值结果，尚未在树莓派上测量新内核的实际性能。既有[平面运动估计基准](../planar-motion.md#性能基线)只测滤波和预测。

```bash
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j4
ctest --test-dir build/release --output-on-failure
cmake --build build/release --target sample_calibrate sample_planar_motion bench_planar_motion
./build/release/sample_planar_motion
./build/release/tests/bench_planar_motion
```

AArch64 交叉运行需使用目标平台的 CMake 工具链文件，设置 `CMAKE_CROSSCOMPILING_EMULATOR` 为 QEMU 及其 sysroot 参数，按表中范围关闭可选组件。测试数量会随可选依赖变化。

## 下一项实测

固定摄像头和光照，框选有纹理的工件。用同一序列复测旋转、遮挡、离场、相似物干扰和重入。记录失锁时是否仍有错误输出、重捕获时间、误认次数和端到端 P95 延迟。
