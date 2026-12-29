# MyOpenCV --- 精简版OpenCV实现

笔者想深入探寻CV底层原理，于是心血来潮，基于OpenCV 4.10,
从零实现一套精简版 OpenCV。

## 项目结构

```text
MyOpenCV/
├── CMakeLists.txt               库、可选依赖与测试构建配置
├── .clang-format                C++ 格式配置
├── .gitignore
├── README.md
├── LICENSE
├── include/mycv/                公共接口
│   ├── mycv.hpp                 汇总头
│   ├── core/
│   │   ├── types.hpp            类型编码与几何类型
│   │   ├── check.hpp            参数检查
│   │   ├── memory.hpp           对齐内存分配
│   │   ├── saturate.hpp         饱和转换
│   │   ├── matx.hpp             固定尺寸矩阵与向量
│   │   ├── arithm.hpp           逐元素运算
│   │   ├── channels.hpp         通道拆分、提取与合并
│   │   ├── stat.hpp             统计归约
│   │   ├── mathfuncs.hpp        逐元素数学函数
│   │   ├── linalg.hpp           矩阵乘法、求解与分解
│   │   ├── matrix_ops.hpp       转置、拼接与平铺
│   │   └── mat.hpp              Mat、共享 ROI、内存复用与 convertTo
│   ├── highgui/
|   |   └──highgui.hpp           SDL2 窗口与键盘事件
│   ├── video/
|   |   ├── stabilizer.hpp       全局运动估计与视频防抖
│   |   └── tracking.hpp         图像金字塔与稀疏光流
│   ├── calib3d/camera.hpp       相机模型、去畸变和位姿接口
│   ├── features2d/
|   |   └──features2d.hpp        二进制特征与匹配
│   ├── imgproc/
│   │   ├── color.hpp            BGR 转灰度
│   │   ├── stitch.hpp           双图拼接接口
│   │   ├── geom.hpp             缩放、仿射、透视和重映射
│   │   ├── thresh.hpp           五种阈值处理
│   │   ├── filter.hpp           边界处理、互相关、分离滤波、平滑与求导
│   │   ├── morph.hpp            结构元素、腐蚀与膨胀
│   │   ├── draw.hpp             直线、矩形、圆与椭圆
│   │   ├── contours.hpp         外轮廓、凸包与最小面积矩形
│   │   ├── corners.hpp          角点响应与检测
│   │   └── edge.hpp             Canny 边缘检测
│   └── io/
│       ├── image.hpp            PGM/PPM 与可选 JPEG 读写
│       └── video.hpp            摄像头与视频文件读写
├── src/
│   ├── core/
│   │   ├── mat.cpp              Mat 生命周期与视图管理
│   │   ├── copy.cpp             初始化、填充与掩膜复制
│   │   ├── arithm.cpp           逐元素运算
│   │   ├── channels.cpp         通道拆分、提取与合并
│   │   ├── stat.cpp             统计归约
│   │   ├── mathfuncs.cpp        逐元素数学函数
│   │   ├── linalg.cpp           LU、QR、SVD 与方程求解
│   │   ├── gemm.cpp             实数和复数矩阵乘法
│   │   ├── matrix_ops.cpp       转置、拼接与平铺
│   │   ├── depth.hpp            深度分发
│   │   ├── convert.cpp          数据深度与数值转换
│   │   └── memory.cpp           对齐内存分配实现
│   ├── highgui/highgui.cpp      SDL2 窗口与键盘事件
│   ├── calib3d/
|   |   ├── chessboard.cpp       棋盘检测与亚像素定位
|   |   └── camera.cpp           投影、逆畸变和 PnP 求解
│   ├── video/
|   |   ├── stabilizer.cpp       运动补偿与在线轨迹平滑
│   |   └── video/tracking.cpp   多尺度 Lucas–Kanade 跟踪
│   ├── features2d/              BRIEF、ORB 和 BFMatcher
│   ├── imgproc/
│   │   ├── detail.hpp           内部共享工具、并行行处理与梯度计算
│   │   ├── color.cpp
│   │   ├── stitch.cpp           自动配准、画布计算与羽化融合
│   │   ├── similarity.cpp       相似变换估计与内点筛选
│   │   ├── homography.cpp       归一化 DLT 与 RANSAC
│   │   ├── warp.cpp             坐标变换与反向采样
│   │   ├── geom.cpp
│   │   ├── thresh.cpp
│   │   ├── filter.cpp
│   │   ├── morph.cpp
│   │   ├── draw.cpp
│   │   ├── contours.cpp
│   │   ├── corners.cpp          Harris、Shi-Tomasi、FAST-9
│   │   └── edge.cpp
│   └── io/
│       ├── image.cpp
│       ├── video_file.cpp       FFmpeg 文件解码、定位与编码
│       └── video.cpp            Linux V4L2 采集
├── tests/
│   ├── CMakeLists.txt           单元测试、可选对拍与基准配置
│   ├── test_utils.hpp           公共断言、异常检查与随机图像
│   ├── test_matrix.cpp          矩阵视图、掩膜与重叠内存
│   ├── test_arithm.cpp          逐元素运算、数值边界与重叠视图
│   ├── test_core_ops.cpp        统计、通道、算术与数学函数
│   ├── test_linalg.cpp          分解与求解残差
│   ├── test_gemm.cpp            矩阵乘法、转置与重叠视图
│   ├── test_mat.cpp             Mat 行为、移动语义与内存复用
│   ├── test_regressions.cpp     边界尺寸、类型与 JPEG 回归测试
│   ├── test_pipeline.cpp        输出复用、重叠 ROI、转换与滤波测试
│   ├── compare/
│   │   ├── arithm.cpp           逐元素运算对拍
│   │   ├── core_ops.cpp         统计、算术、数学函数与线性代数对拍
│   │   ├── gemm.cpp             矩阵乘法对拍
│   │   ├── matrix.cpp           矩阵操作对拍
│   │   ├── compare_utils.hpp    图像视图与最大绝对误差
│   │   ├── image.cpp            图像读写、灰度转换与阈值处理
│   │   ├── geometry.cpp         缩放
│   │   ├── filter.cpp           滤波与梯度
│   │   ├── morphology.cpp       形态学
│   │   ├── draw.cpp             绘图
│   │   ├── contours.cpp         轮廓与几何拟合
│   │   ├── corners.cpp          Harris、Shi-Tomasi、FAST-9
│   │   └── edge.cpp             Canny
│   ├── test_calibration.cpp     棋盘检测与标定回归
│   ├── test_stabilizer.cpp      抖动抑制、匀速平移与切换场景
│   ├── test_video_file.cpp      文件往返、帧序和跳转
│   ├── test_tracking.cpp        位移、连续跟踪与异常输入
│   ├── test_pose_ransac.cpp     含离群点的位姿与坐标轴绘制
│   ├── test_camera.cpp          投影与位姿恢复
│   ├── test_orb.cpp             旋转与尺度匹配
│   ├── test_features2d.cpp      描述子、汉明距离与平移匹配
│   ├── test_corners.cpp         角点检测与筛选
│   ├── test_stitch.cpp          配准与拼接测试
│   ├── test_homography.cpp      单应矩阵与内点筛选
│   ├── test_warp.cpp            几何变换与边界测试
│   ├── test_highgui.cpp         模拟窗口与事件
│   └── bench.cpp                可选性能基准
├── samples/
│   ├── stitch.cpp               命令行拼接两张图
│   ├── calibrate.cpp            摄像头和照片标定示例
│   ├── video.cpp                播放、转码及离线防抖
│   ├── pose_ransac.cpp          模拟动态位姿及误匹配筛选
│   ├── pose.cpp                 模拟立方体位姿估计
│   ├── preview.cpp              实时摄像头预览
│   ├── capture.cpp              采集并保存单帧
│   ├── hello.cpp
│   └── gray.cpp                 空文件，待实现
└── data/                        测试图像
    ├── chessboard_9x6.svg       A4 横向棋盘，每格 25 mm
    ├── test_gray.pgm
    ├── test_gray.jpg
    ├── test_color.ppm
    └── test_color.jpg
```

## 实现进度（截至 2026.12.29）

| 模块 | 已实现接口 | 当前支持范围 |
| --- | --- | --- |
| 核心类型与内存 | 类型编码、几何类型、`MYCV_ASSERT`、`makeBuffer` | 64 字节对齐分配 |
| 矩阵与转换 | `Mat`、`create`、`clone`、`roi`、`convertTo`、`saturate_cast` | 同尺寸同类型复用内存，ROI 共享存储，七种深度互转 |
| 逐元素运算 | `add`、`subtract`、`multiply`、`divide`、`absdiff`、`addWeighted` | 七种深度，逐通道运算，支持原地写入和重叠 ROI |
| 统计 | `sum`、`mean`、`minMaxLoc`、`norm` | 逐通道统计、极值位置及范数 |
| 通道 | `split`、`merge`、`extractChannel` | 七种深度、非连续 ROI |
| 数学函数 | `sqrt`、`pow`、`exp`、`log` | 32F、64F，逐通道 |
| 线性代数 | `determinant`、`solve`、`invert`、`lu`、`qr`、`svd` | 单通道 32F、64F |
| 矩阵乘法 | `A * B`、`gemm` | 32F、64F 实数和复数矩阵，支持转置、加权和累加 |
| 图像读写 | `imread`、`imwrite` | PGM（P5）、PPM（P6），检测到 libjpeg 时支持 JPEG |
| 图像拼接 | `stitch` | 双图自动配准、手动指定单应矩阵、羽化融合 |
| 单应矩阵 | `findHomography` | 全点拟合、RANSAC 与内点掩码 |
| 几何变换 | `warpAffine`、`warpPerspective`、`remap` | 最近邻、双线性插值 |
| 颜色与缩放 | `cvtColor`、`resize` | BGR 转灰度，双线性缩放 |
| 阈值处理 | `threshold` | 五种固定阈值模式 |
| 边界处理 | `borderInterpolate`、`copyMakeBorder` | `BORDER_REPLICATE`、`BORDER_REFLECT_101` |
| 通用滤波 | `filter2D`、`convolve2D`、`sepFilter2D` | 二维互相关与分离滤波，8U 输入，支持 8U、16S、32F、64F 输出 |
| 平滑 | `blur`、`gaussianBlur`、`medianBlur` | 滑动求和、定点高斯滤波、滑动直方图 |
| 图像求导 | `sobel`、`scharr`、`laplacian`、`spatialGradient` | 前三者可选输出深度，`spatialGradient` 同时输出两个 16S 梯度分量 |
| 形态学 | `getStructuringElement`、`erode`、`dilate` | 矩形、十字形、椭圆形结构元素 |
| 绘图 | `line`、`rectangle`、`circle`、`ellipse` | 直线、矩形、圆、轴对齐椭圆 |
| 轮廓与几何 | `findContours`、`boundingRect`、`contourArea`、`convexHull`、`minAreaRect` | 外轮廓提取、外接矩形、面积、凸包与最小面积旋转矩形 |
| 棋盘标定 | `cornerSubPix`、`findChessboardCorners`、`calibrateCamera` | 平面标定及内外参联合优化 |
| 相机几何 | `rodrigues`、`projectPoints`、`undistortPoints`、`initUndistortMap`、`undistort`、`solvePnP` | 已知内参的针孔相机 |
| 视频防抖 | `estimateAffinePartial2D`、`estimateGlobalMotion`、`VideoStabilizer` | 平移、旋转、等比缩放补偿 |
| 稀疏光流 | `pyrDown`、`buildOpticalFlowPyramid`、`calcOpticalFlowPyrLK` | 金字塔降采样、亚像素跟踪 |
| 特征匹配 | `brief`、`orb`、`BFMatcher`、`NORM_HAMMING` | 256 位描述子、最近邻与交叉验证 |
| 角点检测 | `cornerHarris`、`cornerMinEigenVal`、`goodFeaturesToTrack`、`fast` | U8C1 灰度输入 |
| 边缘检测 | `canny` | 单通道 8U 输入，支持 L1、L2 梯度幅值 |

**视频输入输出**　支持 Linux V4L2 摄像头和可选的 FFmpeg 本地视频文件读写。

依赖单向向下，不反向：

```
  types.hpp      check.hpp      memory.hpp
      └──────────────┼──────────────┘
                     ▼
                 mat.hpp
        ┌────────────┼────────────┐
        ▼            ▼            ▼
   io/image.hpp  color.hpp    geom.hpp ...
        └────────────┼────────────┘
                     ▼
               samples / tests
```


## 矩阵基础操作

```cpp
#include <mycv/mycv.hpp>

void example() {
    using namespace mycv;
    Mat a = Mat::eye(3, 4, F32C1);
    a.diag(1).setTo(2);                 // 写回主对角线上方第一条对角线
    Mat flat = a.reshape(1, 1);         // 1 × 12，共享数据
    Mat b = hconcat(a, a.col(0));       // 3 × 5
    Mat c = vconcat(b, b.row(0));       // 4 × 5
    Mat d = repeat(c.t(), 2, 3);        // 10 × 12

    Mat image(3, 4, U8C3, Scalar(20, 40, 60));
    image.at<Vec3b>(0, 0) = Vec3b(0, 128, 255);
    Mat mask = Mat::eye(3, 4, U8C1);
    Mat selected;
    image.copyTo(selected, mask);
}
```

- 三参数构造函数只分配存储。可用第四个参数或 `zeros`、`ones`、`eye` 初始化。多通道的 `ones` 和 `eye` 只在第一通道写 1。所有通道填相同值用 `Scalar::all(x)`。超过四通道时填充仅支持相同值。
- `row`、`col`、`rowRange`、`colRange`、`diag` 和 `reshape` 返回共享视图。区间左闭右开。改变行数需要连续存储，非连续 ROI 可先调用 `clone()`。转置 `t()` 生成独立矩阵。
- `setTo` 和 `copyTo` 接受同尺寸 8U 掩膜，非零表示选中。单通道掩膜选择整个像素，同通道数掩膜逐通道选择。`copyTo` 新分配时将未选中位置清零，复用输出时保留原值。
- `Matx<T, M, N>` 按行存储，用 `m(i, j)` 访问。`Vec<T, N>` 是单列矩阵，用 `v[i]` 访问。提供 `Vec3b`、`Vec3f`、`Vec3d`、`Matx33d` 和 `Matx44d`。

### 矩阵布局与拼接

| 函数 | 用途 | 示例 |
| --- | --- | --- |
| `transpose(A)` 或 `A.t()` | 交换行列，得到独立矩阵 | 2×3 转为 3×2 |
| `hconcat(A,B)` | 将同类型、等高的矩阵左右拼接 | 2×3 和 2×4 拼成 2×7 |
| `vconcat(A,B)` | 将同类型、等宽的矩阵上下拼接 | 2×3 和 4×3 拼成 6×3 |
| `repeat(A,ny,nx)` | 纵向重复 ny 次，横向重复 nx 次 | 对 2×3 矩阵调用 `repeat(A,2,3)` 得到 4×9 |

### 逐元素运算

两个输入矩阵须非空，尺寸、深度和通道数相同。结果保持输入类型。每个函数都可以返回新矩阵，也可以写入指定的 `dst`。

```cpp
mycv::Mat a(2, 3, mycv::F32C1, 2.0);
mycv::Mat b(2, 3, mycv::F32C1, 0.5);
auto sum = mycv::add(a, b);        // 每个元素为 2.5
auto diff = mycv::subtract(a, b);  // 按 a - b 计算，每个元素为 1.5
mycv::multiply(diff, b, diff);     // 对应元素相乘，原地写回 0.75
```

下表用 x、y 表示两个输入在同一位置、同一通道上的值。公式给出写回目标类型前的计算结果。

| 函数 | 计算 | 典型用途 |
| --- | --- | --- |
| `add(a,b)` | x + y | 叠加两幅图像的亮度 |
| `subtract(a,b)` | x − y | 扣除背景，保留变化方向时需选用有符号或浮点类型 |
| `multiply(a,b)` | x × y | 用每个像素自己的权重缩放亮度，矩阵积另用 `a * b` |
| `absdiff(a,b)` | abs(x − y) | 比较相邻帧，亮度增加和降低都计入变化量 |
| `divide(a,b,scale)` | scale × x / y，默认 scale 为 1 | 按参考图归一化，整数除零得到 0，浮点除零遵循 IEEE 754 |
| `addWeighted(a,alpha,b,beta,gamma)` | alpha × x + beta × y + gamma | 混合图像并加上亮度偏移量 gamma |

前四项对 8/16 位整数做饱和处理，32S 回绕，浮点数按原精度计算。后两项使用双精度计算，整数结果舍入并饱和，包括 32S。例如对 8U 的 10 和 30，`subtract` 得到 0，`absdiff` 得到 20。若要得到 −20，可先把两幅图都转为 16S。

### 通道与统计

```cpp
#include <mycv/mycv.hpp>

void inspect(const mycv::Mat &bgr) {
    auto planes = mycv::split(bgr);
    auto restored = mycv::merge(planes);
    auto green = mycv::extractChannel(restored, 1);
    auto average = mycv::mean(green)[0];
    double low, high;
    mycv::Point darkest, brightest;
    mycv::minMaxLoc(green, &low, &high, &darkest, &brightest);
    auto error = mycv::norm(bgr, restored, mycv::NORM_INF);
}
```

| 函数 | 用途与结果 |
| --- | --- |
| `split(src)` | 拆成独立的单通道矩阵，BGR 图像按蓝、绿、红的顺序返回 |
| `merge(planes)` | 按顺序合并同尺寸、同深度的矩阵，输出通道数等于输入通道数之和 |
| `extractChannel(src,k)` | 只复制所需通道，编号从 0 开始 |
| `sum(src)` | 每个通道分别求和。用 0/255 掩膜的总和除以 255 可得到选中像素数 |
| `mean(src)` | 每通道总和除以像素数。和 `sum` 一样，支持 1～4 通道，返回 `Scalar` |
| `minMaxLoc(src,...)` | 查询单通道极值及其 (列, 行) 坐标。并列时返回逐行扫描的第一个位置，不需要的输出可传 `nullptr` |
| `norm(src,kind)` | 将所有通道的数值一起计算范数，用于衡量矩阵整体大小 |
| `norm(a,b,kind)` | 直接计算两矩阵之差的范数，先转为双精度再相减，避免无符号差值被截为 0 |

例如两个位置的误差分别为 −3 和 4。`NORM_INF` 取最大绝对误差，结果为 4。`NORM_L1` 累加绝对值，结果为 7。默认的 `NORM_L2` 对平方和开根号，结果为 5。比较图像是否逐像素一致时，可以检查 `norm(a,b,NORM_INF) == 0`。

### 数学函数

[mathfuncs.hpp](include/mycv/core/mathfuncs.hpp) 中的四个函数对每个位置的每个通道独立运算。输入须为非空 32F 或 64F 矩阵，输出保持原尺寸、通道数和深度。可直接返回新矩阵，也可传入 `dst` 原地写回。8U 图像可先用 `src.convertTo(mycv::DEPTH_32F, 1.0 / 255)` 转到 [0, 1]。

| 函数 | 对单个值 x 的计算 | 什么时候用 | 数值示例 |
| --- | --- | --- | --- |
| `sqrt(src)` | 算术平方根 √x | 从梯度平方和求幅值 | 9 得到 3，−4 得到 NaN |
| `pow(src,power)` | 整数指数计算 x 的幂，非整数指数先取 x 的绝对值 | 平方、立方，或对归一化图像做幂律变换 | −4 的三次幂为 −64，指数 0.5 时得到 2 |
| `exp(src)` | 自然指数 eˣ | 将自然对数域的值还原到正数尺度，或计算指数衰减权重 | 0 得到 1，1 约为 2.71828 |
| `log(src)` | 绝对值的自然对数 ln(abs(x)) | 压缩跨越多个数量级的幅值 | 1 和 −1 都得到 0，0 得到负无穷 |

**负数输入要特别留意**。`sqrt(src)` 与 `pow(src,0.5)` 对负数的处理不同。`log` 会丢失符号，因此 `exp(log(src))` 对有限非零输入近似还原的是绝对值。要对含零的非负图像做对数压缩，可以先给每个元素加 1。

下面用两个方向的梯度计算幅值。`spatialGradient` 输出 16S，先转为浮点数可避免平方和在整数运算中饱和。

```cpp
#include <mycv/mycv.hpp>

mycv::Mat gradientMagnitude(const mycv::Mat &gray) {
    mycv::Mat dx, dy;
    mycv::spatialGradient(gray, dx, dy);  // 输入为 U8C1
    auto gx = dx.convertTo(mycv::DEPTH_32F);
    auto gy = dy.convertTo(mycv::DEPTH_32F);
    auto squares = mycv::add(mycv::pow(gx, 2), mycv::pow(gy, 2));
    return mycv::sqrt(squares);
}
```

### 方程求解与矩阵分解

| 函数 | 解决的问题 |
| --- | --- |
| `determinant(A)` | 求方阵行列式，绝对值表示线性变换对体积的缩放倍数，符号反映方向是否翻转 |
| `solve(A,B,X)` | 已知系数和右端项，求解 `A*X=B`。只需要 X 时可直接求解 |
| `invert(A)` | 求满足 `A*inverse=I` 的逆矩阵，例如反向应用可逆线性变换 |
| `lu(A,L,U,P)` | 将置换后的方阵分解为下三角和上三角矩阵，便于分步求解或计算行列式 |
| `qr(A,Q,R)` | 提取正交归一的列向量，利用 R 表示原矩阵各列在这些方向上的坐标 |
| `svd(A,w,U,Vt)` | 按奇异值大小排列输入与输出方向，可用来估计数值秩或构造低秩近似 |

```cpp
#include <mycv/mycv.hpp>

void solveExample() {
    mycv::Mat a = mycv::Mat::eye(3, 3, mycv::F64C1);
    a.at<double>(0, 1) = 2;
    mycv::Mat b(3, 1, mycv::F64C1, 1), x;
    if (mycv::solve(a, b, x)) {
        double residual = mycv::norm(a * x, b);
    }
    mycv::Mat q, r, w, u, vt;
    mycv::qr(a, q, r);
    mycv::svd(a, w, u, vt);
}
```

[线性代数实现](src/core/linalg.cpp) 接受单通道 32F 或 64F 实数矩阵，内部使用双精度。多输出分解要求不同的输出对象，并为各结果分配独立存储。

- `lu(A,L,U,P)` 使用部分选主元，满足 `P*A = L*U`。`determinant`、`solve` 和 `invert` 共用 LU 消元，要求 A 为方阵。`solve` 支持多列右端项。遇到零主元时，行列式为零，`lu`、`solve`、`invert(A,dst)` 返回 false 并保留输出，`invert(A)` 抛出异常。零主元检查无法判断病态程度。
- `qr` 使用 Householder 反射。设 `A` 为 m×n、`r = min(m,n)`，则 `A = Q*R`，Q 为 m×r，R 为 r×n。
- `svd` 使用单边 Jacobi 旋转，满足 `A = U*diag(w)*Vt`。U 为 m×r，Vt 为 r×n，w 为降序的 r×1 奇异值列。小于等于最大奇异值乘以 `max(m,n) * epsilon(double)` 的值按零处理。最多扫描 100 轮，未收敛时抛出异常。

### 矩阵乘法

对 `Mat` 使用 `A * B` 或 `mycv::gemm(A, B)` 计算矩阵积。左矩阵的列数必须等于右矩阵的行数，`m × k` 乘 `k × n` 得到 `m × n`。结果中每个元素是左矩阵的一行与右矩阵的一列对应相乘后求和的结果。

```cpp
#include <mycv/mycv.hpp>

void exampleGemm() {
    mycv::Mat a(2, 3, mycv::F32C1, 2.0);
    mycv::Mat b(3, 4, mycv::F32C1, 0.5);
    mycv::Mat product = a * b;            // 2 × 4，每个元素为 3
    mycv::Mat dst;
    mycv::gemm(a, b, dst);                // 写入已有的 Mat
    mycv::gemm(a, b, 2, product, 1, dst); // 2 * (a * b) + product
    auto gram = a.t() * a;                // 3 × 3
}
```

- 各输入类型须相同。实数矩阵用 `F32C1` 或 `F64C1`，复数矩阵用 `F32C2` 或 `F64C2`，两个通道依次存放实部、虚部。整数矩阵可先调用 `convertTo(DEPTH_32F)` 或 `convertTo(DEPTH_64F)`。
- `gemm(A, B, alpha, C, beta, dst, flags)` 计算 `alpha * A * B + beta * C`。可用按位或组合 `GEMM_1_T`、`GEMM_2_T`、`GEMM_3_T`，分别对 A、B、C 做普通转置。复数转置保留虚部符号。C 为空或 beta 为零时忽略加数。
- `A * B` 直接返回计算完成的 `Mat`。输出与输入共享存储时，`gemm` 先计算临时结果再写回，支持原地运算和重叠 ROI。

#### 学习笔记：现代矩阵乘法常用算法与实现

GEMM 定义了要计算的矩阵表达式。同一个 GEMM 接口可以根据矩阵形状、数据类型和硬件选择不同算法。以 `A[m×k] * B[k×n]` 为例，经典算法需要 `mkn` 次标量乘法。调整循环顺序和分块主要减少数据搬运，Strassen 则减少乘法次数。

**MyOpenCV 的基础实现使用经典三重循环**。[gemmImpl](src/core/gemm.cpp) 按 `i → k → j` 的顺序计算。下面用实数矩阵的第 `i` 行说明，省略加权和写回。

```cpp
// A 和 B 为 F32C1，i 是当前输出行号
std::vector<double> sum(B.cols, 0.0);
for (int k = 0; k < A.cols; ++k) {
    const double a = A.at<float>(i, k);
    const float *b = B.ptr<float>(k);
    for (int j = 0; j < B.cols; ++j)
        sum[j] += a * b[j];
}
```

按 `i → j → k` 逐个计算点积时，内层沿 B 的一列跨行读取。交换后两层循环后，每次取出 A 的一个值，乘以 B 的一整行并累加。这样 B 和 `sum` 都按地址连续访问。基础实现用 `double` 累加一行，时间复杂度为 `O(mkn)`，行缓冲占用 `O(n)` 空间。显式转置和重叠输出还会使用临时矩阵。

| 方法 | 核心做法 | 适用场景与代价 |
| --- | --- | --- |
| CPU 分块与打包（Blocking、Packing） | 沿三个维度分块，把反复使用的子矩阵重排成连续的小块，尽量留在各级缓存中 | 适合中大型稠密矩阵。小矩阵可能花更多时间打包数据。[BLIS 的分块与并行设计](https://www.cs.utexas.edu/~flame/pubs/blis3_ipdps14.pdf) |
| 寄存器微内核（Microkernel） | 在寄存器中同时累加一个小输出块，利用 SIMD 和融合乘加指令（FMA），多个线程可分工计算不同输出块 | 常与 CPU 分块配合。块大小受向量宽度和寄存器数量限制 |
| GPU 分层分块（Tiling） | 线程块协作加载子矩阵，在共享内存和寄存器中复用数据。支持的硬件和精度可用 Tensor Core 完成小块矩阵乘加 | 适合大矩阵或批量运算。若数据在 CPU 上，还要计入传输时间。[NVIDIA CUTLASS 实现说明](https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/efficient_gemm.html) |
| Strassen 分治 | 把两个方阵各分成四块，用 7 次子矩阵乘法和额外加减法代替常规的 8 次乘法。递归到底时复杂度为 `O(n^(log₂ 7)) ≈ O(n^2.807)` | 大型稠密方阵可尝试有限层递归，再交给常规 GEMM。需权衡额外访存、加减法和舍入误差。[快速矩阵乘法的实现与评估](https://www.cs.utexas.edu/~flame/BLISRetreat2017/slides/Jianyu_BLIS_Retreat_2017.pdf) |
| 稀疏矩阵乘法 | 按 CSR 等格式记录非零值及其位置。SpMM 计算稀疏矩阵乘稠密矩阵，SpGEMM 处理两个稀疏矩阵相乘 | 适合含大量零的矩阵。性能取决于非零元素分布和结果稀疏度。[NVIDIA cuSPARSE 文档](https://docs.nvidia.com/cuda/pdf/CUSPARSE_Library.pdf) |

**实数矩阵的分块实现** 使用 8×256 的双精度累加块，内层按列计算，启用 OpenMP 时使用 `omp simd`。若 m < 8、k < 32 或 n < 64，直接走基础实现。其余情况在 OpenMP 可用、至少两个行块且 mkn ≥ 2,000,000 时最多使用 4 个线程。串行时若 B 的元素总量不超过 1 MiB，仍使用基础实现。复数矩阵沿用逐行算法。尚未实现打包、GPU、Strassen 或稀疏矩阵路径。

比较性能时应分别测试小方阵、大方阵和长宽差异明显的矩阵，固定线程数与数据类型，并对照 [OpenCV 对拍测试](tests/compare/gemm.cpp) 检查数值误差。

## 输出复用与滤波深度

```cpp
#include <mycv/mycv.hpp>

void process(const mycv::Mat &bgr, mycv::Mat &gray, mycv::Mat &gx) {
    mycv::cvtColor(bgr, gray, mycv::COLOR_BGR2GRAY);
    mycv::sobel(gray, gx, 1, 0, 3, mycv::DEPTH_16S);
}
```

跨帧保留 `gray` 和 `gx`。尺寸与类型一致时，`create` 保留数据、步长及共享关系。输出为 ROI 时写回父图。单输出算子检测到共享存储时先复制输入，临时工作区仍会分配。双输出 `spatialGradient` 要求两个不同的输出对象。若两个输出 ROI 交叠，函数为 `dy` 另行分配。

- `src.convertTo(dst, DEPTH_32F, 1.0 / 255)` 保留通道数，支持七种内置深度。整数输出经 `saturate_cast` 舍入和饱和。
- `filter2D` 和 `sepFilter2D` 接受 8U 图像、F32C1 核。分离核可以用行或列向量。输出深度支持 8U、16S、32F、64F，传 -1 保持输入深度。
- `sobel`、`scharr`、`laplacian` 和 `convolve2D` 在旧参数后追加输出深度与边界模式，默认保持 8U。边界按 ROI 自身计算，支持 `BORDER_REFLECT_101` 和 `BORDER_REPLICATE`。
- 均值、高斯和分离滤波按核高度缓存水平结果。Canny 保留两行梯度、三行幅值，连通标记仍覆盖整图。

## 角点检测

```cpp
auto gray = mycv::cvtColor(frame, mycv::COLOR_BGR2GRAY);
auto points = mycv::goodFeaturesToTrack(gray, 200, 0.01, 10);
for (auto p : points)
    mycv::circle(frame, {int(p.x), int(p.y)}, 3, {0, 255, 0});
```

- `cornerHarris(gray, 3, 3, 0.04)` 和 `cornerMinEigenVal(gray, 3)` 输出 F32C1 响应图。仅支持 3×3 Sobel，统计窗口边长 1–255，边界支持 REFLECT_101 和 REPLICATE。
- `goodFeaturesToTrack` 默认使用 Shi-Tomasi。上例保留超过最强响应 1% 的局部极大值，按响应降序选取最多 200 点，间距至少 10 像素。数量设为 0 表示不限，可传入同尺寸 U8C1 掩码，或将 useHarrisDetector 设为 true。
- `fast(gray, 30)` 使用半径 3 的 16 点圆周，连续 9 点比中心亮或暗超过 30 即为候选。阈值范围 0–255，默认开启非极大值抑制。
- 两个检测接口返回 `std::vector<Point2f>`，只检测当前帧，不维护跨帧对应关系。

## BRIEF 描述子与匹配

```cpp
// grayA 和 grayB 是两张 U8C1 灰度图。
auto a = mycv::brief(grayA, mycv::goodFeaturesToTrack(grayA, 200, .01, 10));
auto b = mycv::brief(grayB, mycv::goodFeaturesToTrack(grayB, 200, .01, 10));
mycv::BFMatcher matcher(mycv::NORM_HAMMING, true);
for (auto m : matcher.match(a.descriptors, b.descriptors)) {
    auto from = a.points[m.queryIdx];
    auto to = b.points[m.trainIdx];
    // m.distance 表示两个描述子中不同的位数。
}
```

`brief` 将坐标四舍五入后采样，跳过非有限坐标及中心距边缘不足 15 像素的点。
先做 5×5 均值滤波，再比较固定的 256 对像素，按低位优先打包。每行 32 字节，
行号对应返回的 points。没有有效点时返回空矩阵。采样模式由本项目定义，两侧应使用相同实现；
单独调用 `brief` 时没有方向和尺度补偿。

`norm(a, b, NORM_HAMMING)` 统计两个同尺寸 U8C1 矩阵按位异或后的置位数，单输入时直接统计置位数。
`BFMatcher` 仅支持等宽 U8C1 描述子的汉明距离，默认单向匹配。同距优先选择较小行号。
开启交叉验证时仅保留互为最近邻的点。关闭交叉验证后可用 `knnMatch(query, train, 2)`
获取每行最多两个近邻，使用距离比筛选前先检查该行是否有两个结果。

## 棋盘格相机标定

[打印棋盘](data/chessboard_9x6.svg) 为 A4 横向，10×7 个方格，对应 9×6 个内角点。
以实际大小打印，贴到平整的硬板上。用尺量连续几格的总宽再除以格数，确认实际边长。
示例第三个参数是边长（毫米），打印缩放后应改用实测值。

```bash
cmake --build build --target sample_calibrate
./build/sample_calibrate 9 6 25
```

Linux 实时模式需要 V4L2 和 SDL2。保持棋盘完整可见，绿色圆圈应落在内角点上。
空格采纳当前角点，U 撤销，C 计算并退出，Q 或 Esc 取消。程序只保留角点，不保存摄像头图像。
至少需要三幅不同倾角的棋盘，建议采集 10–20 幅，覆盖画面中心和四周，包含水平、竖直两个方向的倾斜。
一组照片应保持焦距、对焦和分辨率一致。也可以直接读取同尺寸照片。

```bash
./build/sample_calibrate 9 6 25 photos/*.pgm
```

```cpp
std::vector<std::vector<mycv::Point2f>> views;
for (const auto &image : images) {
    std::vector<mycv::Point2f> corners;
    if (mycv::findChessboardCorners(image, {9, 6}, corners))
        views.push_back(corners);
}
mycv::CalibrationResult result;
if (mycv::calibrateCamera(views, imageSize, {9, 6}, 25, result)) {
    auto corrected = mycv::undistort(images.front(), result.camera);
}
```

- `cornerSubPix` 在灰度图上迭代优化初始点，窗口参数为半宽和半高。棋盘检测接受 U8C1 或 U8C3，按行输出优化后的完整角点。每轴至少 3 个内角点，最多 4096 点。遮挡、强透视、方格过小或背景纹理复杂时可能漏检。
- `calibrateCamera` 采用零倾斜针孔模型，用张正友法初始化内参，逐视图求解位姿，最后通过阻尼最小二乘联合优化内参、五个畸变系数和全部位姿。结果包含 camera、每幅图对应的 rvecs 和 tvecs、像素重投影 RMS。退化或求解失败时返回 false，保留原结果。
- RMS 衡量已采集点的拟合误差。画面边缘覆盖不足时，即使 RMS 很低，高阶径向畸变系数也可能不准。建议用未参与标定的照片检查去畸变后的直线和边缘。

## 相机模型与位姿估计

运行模拟示例，观察三维点投影、带噪声的位姿恢复和重投影均方根误差。

```bash
cmake --build build --target sample_pose
./build/sample_pose
```

`CameraModel` 参数顺序为 `fx, fy, cx, cy, k1, k2, p1, p2, k3`。
焦距和主点以像素为单位，倾斜系数为零。三个径向系数 k1、k2、k3 和两个切向系数 p1、p2 默认均为零。
示例参数为模拟值，实际使用需提供对应设备和分辨率的标定参数。

```cpp
mycv::CameraModel camera{610, 615, 320, 240, -.1, .025, .001, -.002, 0};
mycv::Vec3d r, t;
// object 是 Point3f 列表，image 是同序的原始像素 Point2f 列表。
if (mycv::solvePnP(object, image, camera, r, t)) {
    auto rotation = mycv::rodrigues(r);
    auto projected = mycv::projectPoints(object, r, t, camera);
}
```

- 世界点到相机坐标的变换为 Xc = R Xw + t。旋转向量长度是弧度，平移与三维点使用同一单位。投影时深度不能为零。
- 平面至少 4 对点，以单应矩阵初始化；非平面至少 6 对点，以 DLT 初始化。两者均用阻尼最小二乘优化像素重投影误差。点数不足、退化或求解失败返回 false，保留输出。普通 `solvePnP` 使用全部点，存在误匹配时可用 `solvePnPRansac`。
- `undistortPoints` 用牛顿法返回归一化坐标，不能直接当成原始像素输入上述示例。`undistort` 支持 U8C1、U8C3，保持原尺寸与内参。处理视频时可先调用 `initUndistortMap(camera, size, mapX, mapY)`，然后逐帧复用 `remap`。

## 鲁棒位姿估计与三维坐标轴

```bash
cmake --build build --target sample_pose_ransac
./build/sample_pose_ransac
```

示例使用模拟相机，无需标定或接入摄像头。绿色圆点为内点，橙色叉为被剔除的观测，
蓝灰色线框根据估计位姿投影。空格切换误匹配，Q 或 Esc 退出。传入正整数可限制帧数。
无 SDL2 时可运行 `./build/sample_pose_ransac --save pose.ppm` 保存首帧，会覆盖同名文件。

```cpp
std::vector<int> inliers;
mycv::Vec3d r, t;
if (mycv::solvePnPRansac(object, image, camera, r, t, inliers)) {
    mycv::drawFrameAxes(frame, camera, r, t, 50);
}
```

- 平面每轮抽取 4 对点，非平面抽取 6 对。默认最多 500 次，阈值 3 像素，目标置信度 0.99。固定随机种子，按内点数及平方误差选择模型，再用内点重新拟合。返回的下标按原输入顺序排列。求解失败保留输出。
- 仅相机前方且重投影误差不超过阈值的点计为内点。应用中还应根据场景检查内点数量和空间分布，最小点集本身没有排错冗余。
- `drawFrameAxes` 在 U8C3 画面上绘制 X 红、Y 绿、Z 蓝三条轴，轴长与平移单位一致。原点在相机后方时跳过绘制，端点在相机后方时跳过对应轴。

## ORB 多尺度特征

```cpp
auto a = mycv::orb(grayA);
auto b = mycv::orb(grayB);
mycv::BFMatcher matcher(mycv::NORM_HAMMING, true);
auto matches = matcher.match(a.descriptors, b.descriptors);
```

`orb(gray, maxFeatures = 500, scaleFactor = 1.2, levels = 8, fastThreshold = 20)`
接受 U8C1 灰度图。特征上限为 0 时返回空结果，缩放因子须大于 1，层数范围为 1–64，
FAST 阈值范围为 0–255。各层用 FAST-9 检测、Harris 排序，跳过距边缘不足 20 像素的点。
在半径 15 的圆内计算灰度质心方向，再旋转本项目的 BRIEF 采样点对。
与 OpenCV 的 ORB 采样模式不同，匹配两侧都应使用本项目的 `orb`。

返回的 `OrbFeatures` 中，`points` 为原图坐标，`angles` 为从向右方向顺时针计量的角度（度），
`octaves` 为实际金字塔层号（原图为 0），与 `descriptors` 每行的 32 字节一一对应。

## 单应矩阵与 RANSAC

```cpp
// a、b 是上面的 ORB 结果。匹配方向决定 H 将图 A 的点投影到图 B。
std::vector<mycv::Point2f> src, dst;
for (auto m : matches) {
    if (m.distance > 48) continue;
    src.push_back(a.points[m.queryIdx]);
    dst.push_back(b.points[m.trainIdx]);
}
mycv::Mat mask;
auto H = mycv::findHomography(src, dst, mycv::RANSAC, 3.0, mask);
if (!H.empty()) {
    auto aligned = mycv::warpPerspective(grayA, H, {grayB.cols, grayB.rows});
}
```

默认方法 0 用全部点做归一化 DLT，通过 SVD 求解。RANSAC 每次抽取四对点，
按目标图上的欧氏重投影误差筛选内点，默认阈值 3 像素，最多 2000 次，目标置信度 0.995。
使用固定随机种子，并尝试用内点重新拟合。输出 H 为 3×3 F64C1，mask 为 N×1 U8C1，
第 i 行为 1 表示接受第 i 对输入点。点数不足四对或无法求解时返回空矩阵，掩码清零。
单应模型适合平面目标或相机绕光心旋转，存在明显视差时无法同时对齐所有深度。

## 双图自动拼接

两张照片需要有纹理清晰的公共区域，适合拍摄平面物体或绕光心旋转相机。第一张图固定，第二张图变换到第一张图的坐标系。

```bash
cmake --build build --target sample_stitch
./build/sample_stitch left.ppm right.ppm panorama.ppm
```

输入须同为 U8C1 灰度图或 U8C3 BGR 图。输出文件会覆盖同名文件，启用 libjpeg 时也可使用 JPEG。

```cpp
auto panorama = mycv::stitch(base, other);
if (!panorama.empty()) mycv::imwrite("panorama.ppm", panorama);
```

- 默认用 ORB 提取特征，通过双向最近邻和 0.8 距离比筛选匹配，再用 RANSAC 估计单应矩阵。至少需要 8 个内点，且内点占比不低于 25%。
- 已知第二张图到第一张图的变换时可用 `stitch(base, other, H)`，H 为 3×3 单通道浮点矩阵。此时跳过自动配准。
- 画布覆盖两图的像素中心，支持负偏移。重叠区按像素到各自图像边缘的距离加权，黑色像素也参与融合。两图均未覆盖的区域填黑。
- 自动配准失败、投影无界或画布超过 6400 万像素时返回空矩阵。重复纹理可能导致误配，明显视差、运动物体或曝光差异可能留下重影或接缝。

## 多尺度 Lucas–Kanade 稀疏光流

```cpp
// prev 和 next 为相邻两帧、同尺寸 U8C1 灰度图。
auto points = mycv::goodFeaturesToTrack(prev, 100, .015, 14);
std::vector<mycv::Point2f> tracked;
std::vector<uint8_t> status;
std::vector<float> error;
mycv::calcOpticalFlowPyrLK(prev, next, points, tracked, status, error);
for (size_t i = 0; i < points.size(); ++i) {
    if (!status[i]) continue;
    auto dx = tracked[i].x - points[i].x;
    auto dy = tracked[i].y - points[i].y;
    // dx 和 dy 是相对上一帧的像素位移。
}
```

- `pyrDown` 使用 5×5 可分离二项式滤波，镜像边界不重复端点，宽高向上取半。支持 U8C1 和 U8C3。
- `buildOpticalFlowPyramid` 的第 0 层共享输入灰度图。默认最高层下标为 3，下一层宽或高不大于窗口时提前停止。
- `calcOpticalFlowPyrLK` 从粗层到细层传递位移，用双线性插值采样，按模板的 Scharr 梯度迭代。默认窗口 21×21，最多迭代 30 次，步长阈值 0.01 像素，最小特征值阈值 0.0001。窗口边长必须为至少 3 的奇数，面积最多 1048576 像素。
- 输出顺序与输入一致，允许原地更新点集。纹理不足或点中心越界时 status 为 0，坐标保留输入值，error 为正无穷。成功时 error 为末帧与模板窗口的灰度平均绝对差。遮挡、重复纹理或大幅光照变化仍可能导致误跟踪。

## 视频防抖

```bash
cmake --build build --target sample_preview
./build/sample_preview --stabilize
```

模拟夜景包含缓慢横移、快速抖动和旋转，左侧为输入，右侧为防抖结果。末尾加帧数可自动退出。
使用 Linux 摄像头时运行 `./build/sample_preview 0 8`。空格重置轨迹，Q 或 Esc 退出。

```cpp
mycv::VideoStabilizer stabilizer(0.85);
mycv::Mat frame;
while (camera.read(frame)) {
    auto stable = stabilizer.process(frame);
    mycv::imshow("Before / After", mycv::hconcat(frame, stable));
    if (mycv::waitKey(1) == 27) break;
}
```

- `estimateAffinePartial2D(src, dst, mask)` 通过两点 RANSAC 和内点最小二乘拟合，返回从源到目标的 2×3 F64C1 相似变换及 N×1 U8C1 掩码。默认阈值 3 像素，最多 1000 次，目标置信度 0.99。退化或点数不足时返回空矩阵。
- `estimateGlobalMotion(previous, current)` 接受同尺寸的灰度或 BGR 图。先检测 Shi-Tomasi 角点，再做双向 LK 检查，以 2 像素阈值估计主导运动。至少需要 8 个内点，且占筛选后匹配的一半以上（含一半）。
- `VideoStabilizer` 逐帧处理 U8C1 或 U8C3。每路视频使用独立实例。历史权重范围为 [0,1)，越高抖动抑制越强，平移跟随越慢。默认 0.85。按图像中心平滑位移、旋转角和对数尺度。调用 `correction()` 可获取当前输入到输出的变换。
- 首帧、分辨率变化或运动估计失败时返回原帧副本并清空补偿。切换视频源时调用 `reset()`。画面保持原尺寸，边缘以镜像补齐，较大抖动可能出现重复纹理。大面积运动前景、视差或滚动快门畸变可能降低效果。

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

## 编译与测试

```bash
cmake -B build -G Ninja
cmake --build build

cd build && ctest --output-on-failure
```

- 找不到 OpenCV 时跳过对拍。可用 `-DMYCV_BUILD_COMPARE_TESTS=OFF` 主动关闭。基准仍需要 OpenCV。
- 支持 SSE2 的目标自动启用灰度形态学向量化。OpenMP 可用时，灰度转换、缩放和阈值处理在输出达到 524288 像素时最多用四个线程。可用 `-DMYCV_OPENMP=OFF` 关闭。
- `test_pipeline` 检查复用、交叠 ROI、转换、边界与滤波深度。`test_regressions` 覆盖单行单列、非法深度和 JPEG 失败路径。
- `test_mat` 只依赖本库，测 Mat 自身行为
- 安装 OpenCV 后，`test_compare_opencv` 目标构建各模块的独立对拍程序。运行 `ctest --test-dir build -R test_compare_opencv` 执行全部对拍。

性能基准单独编，不进 ctest：

```bash
cmake -DMYCV_BUILD_BENCH=ON -B build
cmake --build build --target bench
taskset -c 0 ./build/tests/bench
```

`taskset` 不是可选项：混合架构 CPU 上进程会在 P 核和 E 核之间迁移，结果差近 2 倍。

## core — Mat

一块按行排列的像素内存，六个字段描述。所有算法通过 `ptr(r)` 取行首指针，不直接接触 `data`。

```cpp
struct Mat {
    int rows, cols, type;
    size_t step;                    // 每行字节数
    uint8_t* data;                  // 指向本 Mat 第一个像素
    std::shared_ptr<uint8_t> owner; // buffer 所有权
};
```

- 浅拷贝，两个头共用一块 buffer；`clone()` 才复制像素
- `roi(Rect)` 返回新头，共享 owner，**step 沿用原图**，所以非整宽 ROI 不连续
- `at<T>(r, c)` 的 `c` 是元素序号不是列号：U8C3 上取第 c 列像素的 G 通道写 `at<uint8_t>(r, c*3+1)`
- `makeBuffer` 按 64 字节对齐分配，`F32C1` 才能安全 `reinterpret_cast<float*>`


`test_mat.cpp` 覆盖移动语义、 create/step、ptr↔at 地址一致、clone 独立、ROI 共享、refcount（ROI 活过原图）、非法参数抛异常。

## core — types / check / memory

**types.hpp**：像素类型编码 `type = depth + ((cn-1) << 3)`，低 3 位是深度，高位是通道数；常量 `U8C1` / `U8C3` / `S16C1` / `F32C1`。 \
**check.hpp**：`MYCV_ASSERT(cond)` 展开成 `if (!cond) throw std::runtime_error(...)`，消息含表达式原文和文件行号。不用 `assert`，因为 CMake 默认 Release，`NDEBUG` 会把 `assert` 整个编掉。\
**memory.hpp**：`makeBuffer(bytes)` 返回 `shared_ptr<uint8_t>`，用 `operator new(bytes, std::align_val_t{64})` 分配，deleter 必须用同样形式的带对齐的 `operator delete`。不用 `aligned_alloc`，因为它要求 size 是 alignment 的整数倍，而 `create(3,4,U8C1)` 是 12 字节。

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

## imgproc — cvtColor

```cpp
Mat cvtColor(const Mat& src, int code);   // 目前只实现 COLOR_BGR2GRAY
```

15 位定点系数，和 OpenCV 4.10 的 `color.simd_helpers.hpp` 一致：

```
gray = (b*3735 + g*19235 + r*9798 + 16384) >> 15
```

- 三个系数之和必须等于 `2^15`（32768），否则纯白 255 会算成 256 溢出
- `s[0]` 是 B，配 3735；写成 `s[0]*9798` 红蓝权重对调，出来是张合理但偏色的灰度图

测试：`test_compare_opencv_image` 的文件对拍、640×480 随机图、ROI 输入、五个边界色，**全部零容差**。

## imgproc — 几何变换

```cpp
// 绕图像中心逆时针旋转 20 度，保持原画布大小，超出画布的部分会裁掉。
mycv::Point2f center{(src.cols - 1) * 0.5f, (src.rows - 1) * 0.5f};
auto matrix = mycv::getRotationMatrix2D(center, 20, 1.0);
auto rotated = mycv::warpAffine(src, matrix, {src.cols, src.rows});
```

| 接口 | 输入与结果 |
|---|---|
| `getRotationMatrix2D(center, angle, scale)` | 角度单位为度，返回 2×3 双精度矩阵 |
| `getAffineTransform(src, dst)` | 两组 `Point2f[3]` 对应点，返回 2×3 双精度矩阵 |
| `getPerspectiveTransform(src, dst)` | 两组 `Point2f[4]` 对应点，返回右下角为 1 的 3×3 双精度矩阵 |
| `warpAffine`、`warpPerspective` | 接受单通道浮点矩阵和输出尺寸。默认对正向矩阵求逆，已有逆矩阵时传 `INTER_LINEAR \| WARP_INVERSE_MAP` |
| `remap(src, mapX, mapY)` | 两张等大的 F32C1 坐标表给出每个目标像素对应的源图 x、y，输出尺寸与表相同 |

三个采样接口支持 U8C1 和 U8C3，均可在 src 后传入输出 Mat，支持原地操作和重叠 ROI。
可选最近邻或双线性插值（默认，每轴 32 档），边界可选常量（默认黑色）、复制或 REFLECT_101。
常量边界仅用于这些采样接口。投影分母为零、坐标非有限或绝对值达到 2^52 时使用填充值。
点集求解依赖 LU，遇到零主元抛出异常，近退化点集的结果可能不稳定。

## imgproc — resize

```cpp
Mat resize(const Mat& src, Size dstSize, int interpolation = INTER_LINEAR);
```

双线性插值，权重 11 位定点（`COEF_SCALE = 2048`），累加后 `>> 22`。

- 坐标用半像素中心约定 `(d + 0.5) * scale - 0.5`。写成 `d * scale` 会整体偏移半个像素
- 两个权重必须互补（`w0 = 2048 - w1`）。否则各自独立四舍五入的话和可能是 2047/2049，两个权重之和不是2048了
- 边界 clamp 后要把小数部分清零，否则最后一行会拿最后两个像素重复加权
- 权重和 = `2048*2048`，最大累加 `255*2048*2048 < INT_MAX`，用 `int` 累加不溢出

测试：六种目标尺寸 + 恒等变换 + ROI 输入。恒等和 0.5 倍缩放零差异，其余比例允许差 1。

## imgproc — threshold

```cpp
Mat threshold(const Mat& src, double thresh, double maxval, int type);
```

对 8U 图像的每个通道独立比较。设 x 为输入值，t 为向下取整的阈值，M 为舍入并限制到 0～255 的 `maxval`。等于阈值时走右侧分支。

| 模式 | 用途 | x > t | x ≤ t |
| --- | --- | --- | --- |
| `THRESH_BINARY` | 提取亮区域 | M | 0 |
| `THRESH_BINARY_INV` | 提取暗区域 | 0 | M |
| `THRESH_TRUNC` | 限制最大亮度 | t 饱和到 0～255 | x |
| `THRESH_TOZERO` | 保留亮区域的原始强度 | x | 0 |
| `THRESH_TOZERO_INV` | 保留暗区域的原始强度 | 0 | x |

测试：7 个阈值 × 5 种 type + 6 个 maxval + ROI 输入，**全部零差异**。

## imgproc — 滤波函数选择

| 希望得到的结果 | 函数 | 计算方式 |
| --- | --- | --- |
| 平滑局部波动 | `blur`、`gaussianBlur` | 前者对邻域取均值，后者赋予中心附近更大的权重 |
| 去除孤立亮点和暗点 | `medianBlur` | 逐通道取邻域中值 |
| 观察某一方向的亮度变化 | `sobel`、`scharr` | 使用不同的 3×3 核近似一阶导数，选择 16S 或浮点输出可保留方向符号 |
| 同时获取水平、垂直梯度 | `spatialGradient` | 单次遍历计算两个 16S 梯度分量，见[梯度幅值示例](#数学函数) |
| 观察亮度变化率的变化 | `laplacian` | 计算水平与垂直二阶导数之和 |
| 使用自定义权重 | `filter2D`、`convolve2D`、`sepFilter2D` | 前两者做二维互相关，核不翻转。可分离的核可以用第三个函数沿两个方向依次处理 |

## imgproc — filter：convolve2D

```cpp
Mat convolve2D(const Mat &src, const Mat &kernel, Point anchor = {-1, -1});
```

核用 `Mat(F32C1)` 表达，复用 `create` 的 64 字节对齐。`anchor` 只有 `-1` 表示取核中心。

- 整数舍入用 `std::nearbyint`（银行家舍入）。与OpenCV的处理保持一致
- `sum` 用 `double`：sobel 有负系数，laplace 中心是 -4，结果可能为负，直接转 `uint8_t` 会回绕成亮白
- 边界是 `BORDER_REFLECT_101`（下标 -1 映到 1，`n` 映到 `n-2`）
- 偶数核（2×2）锚点是 `kh/2`，不是 `kh/2-1`。约定错了 2×2 的结果会整体往右下偏一格
- `anchor` 判断必须写 `== -1`。写成 `< 0` 的话 `anchor={-5,0}` 也被当成默认值，后面的范围断言永远不触发（2026.11.20 记录）

测试：九个核（单位/均值/高斯/sobel xy/laplace/1×3/2×2/5×5）在 U8C1 和 U8C3 上全部零差异，加权核比图大（3×5 图 + 5×5 核）。

## imgproc — filter：blur / sobel

```cpp
Mat blur(const Mat &src, Size ksize);
Mat sobel(const Mat &src, int dx, int dy, int ksize = 3);
```

- `blur` 拒绝偶数 ksize。偶数面积时 `sum/area` 会出现精确的 .5，`cv::blur` 利用 `boxFilter`（整数除）和 `filter2D`（浮点乘 + `cvRound`）舍入方向不同
- `sobel` 的核和是 0，**不归一化**。`/8` 是 `cv::Sobel` 的可选 `scale` 参数，默认 1.0，加了结果整体缩小 8 倍
- `sobel` 在随机噪声上约 17% 像素饱和到 0/255，这是 8 位输出的正常现象，不是 bug
- `dy=1` 的核是 `[[-1,-2,-1],[0,0,0],[1,2,1]]`（下减上）。取反后梯度角整体偏 180°，画面上看不出来，做 `atan2` 才会错

测试：blur 五种 ksize（含非方形 5×3、3×7）+ sobel 两个方向，U8C1/U8C3 全部零差异；偶数 ksize、零尺寸、`dx+dy!=1`、`ksize!=3` 五种非法输入都抛异常。

### gaussianBlur

```cpp
Mat gaussianBlur(const Mat &src, Size ksize, double sigmaX = 0, double sigmaY = 0);
```

可分离两趟 + 2^8 定点，和 `cv::GaussianBlur` **逐字节一致**。

- 核压成整数（和恒为 256）：水平趟整数累加不舍入（最大 `255*256`），垂直趟后 `(acc + 2^15) >> 16`。`CV_DESCALE` 是 round half up，不是银行家舍入，写成截断会全图偏暗 1
- **定点化不是 `round(k*256)`**，是误差扩散：左半边逐项 `cvRound(k[i]*256 + err)`、误差带到下一项，中心项用 `256 - 2*sum` 补齐。直接 round 在 5×5/7×7/11×11 上差 1~2
- `sigma <= 0` 且 ksize 是 3/5/7/9 时核是**写死的整数比**：3 → 1,2,1 /4；5 → 1,4,6,4,1 /16；7 → 2,7,14,18,14,7,2 /64；9 → 4,13,30,51,60,51,30,13,4 /256。其他尺寸才走 `sigma = 0.15n + 0.35` 的指数公式
- `sigmaY <= 0` 取 `sigmaX`；单行/单列图把那一维的核缩成 1，否则 `reflect101` 在 n=1 上原地打转
- 反射索引按像素算再乘 `cn`，直接按字节反射会让三通道错位

测试：灰度 + 彩色随机图 × ksize{3,5,7,9,11,15} × sigma{0,0.8,1.2,1.5,2.5}、非方形核 5×3 / 7×5、单行/单列、偶数 ksize 与超大 ksize 抛异常，**全部零差异**。速度：640×480 单线程 0.77~9.86 ms，比 OpenCV 慢 9~17 倍（它走 SIMD；方框核的滑动窗口在这里用不上，高斯核不均匀）。

### medianBlur

```cpp
Mat medianBlur(const Mat &src, int ksize);
```

排序取中间值，不是加权求和，所以不走 `convolve2D`。去椒盐噪声是它的主场：3×3 窗口里 8 个 10 加一个 200，`blur` 出 31、`gaussianBlur` 出 58，中值直接是 10 —— 离群值被丢掉，没参与平均。

- **边界是 `BORDER_REPLICATE`**（越界坐标夹到边缘），和 `blur` / `gaussianBlur` 的 `REFLECT_101` **相反**
- `ksize` 必须是不小于 1 的奇数；`ksize == 1` 不抛异常，直接等于拷贝
- **中值唯一**（奇数个元素），没有并列歧义，所以能做到逐字节零差异
- 实现是**滑动直方图**：256 桶 + 中值指针，每像素只做 2k 次桶增减，耗时基本不随 k 变（k=3/5/9 都在 6 ms 上下）。排序版（每像素 `nth_element`）k=3 要 21 ms、k=9 要 199 ms
- 中值指针的维护：`below` = 严格小于 `med` 的个数，中值满足 `below <= m < below + hist[med]`，滑一格后上下各修正一次，通常 0~2 步

测试：灰度 / 彩色 / 椒盐 × ksize{1,3,5,7,9,15}、单行 / 单列 / 1×1 / 2×2 四种退化尺寸、ksize 0 与偶数抛异常，**全部零差异**。速度：640×480 单线程 k=3 6.4 ms / k=5 5.8 ms / k=9 6.2 ms（k=9 和 `cv::medianBlur` 持平，k=3 慢 35 倍，它走 SIMD 排序网络）。

### Scharr / Laplacian / spatialGradient

```cpp
Mat scharr(const Mat &src, int dx, int dy);             // 3x3
Mat laplacian(const Mat &src, int ksize = 1);           // ksize 只支持 1 或 3
void spatialGradient(const Mat &src, Mat &dx, Mat &dy); // 输出 S16C1
```

三个小核导数。前两个走 `convolve2D`，`spatialGradient` 单独展开。

- **Scharr 核** `[-3,0,3;-10,0,10;-3,0,3]`（一维 `[3,10,3]` 和 `[-1,0,1]` 的外积），方向精度比 Sobel 高。核和仍是 0、不归一化，8U 输出照样饱和
- **Laplacian 的两个核** 都计算两个方向的二阶导数之和。`ksize=1` 使用上下左右四个邻点，核为 `[0,1,0;1,-4,1;0,1,0]`。`ksize=3` 使用四个对角邻点，核为 `[2,0,2;0,-8,0;2,0,2]`。
- **`spatialGradient` 输出 `S16C1`**：16 位装得下 ±1020，**不饱和**，一次计算两个方向。输出前先 `create(H, W, S16C1)`，不能复用一个 U8 的 dst
- `spatialGradient` 只支持 U8C1（OpenCV 同样如此），多通道抛异常

测试：灰度 + 彩色 × scharr dx/dy、laplacian ksize 1/3 全部零差异；spatialGradient 和 `cv::spatialGradient` 逐元素零差异，另加一条「峰值必须 > 255」的饱和检查；`scharr(1,1)`、`laplacian(5)`、三通道 spatialGradient 都抛异常。速度：640×480 单线程 scharr 2.02 ms、laplacian 2.02 ms、spatialGradient 0.42 ms（核展开省掉了核循环，比走 `convolve2D` 快 5 倍）。

## imgproc — morph：erode / dilate

```cpp
Mat getStructuringElement(int shape, Size ksize);   // MORPH_RECT / MORPH_CROSS
Mat erode(const Mat &src, const Mat &kernel);
Mat dilate(const Mat &src, const Mat &kernel);
```

邻域取最小 / 最大，结果一定是邻域里已经存在的像素值。

- **边界策略**：越界像素直接跳过（`if (sy < 0 || sy >= rows) continue;`），不反射也不填充。等价于 erode 外面填 255、dilate 填 0。沿用 `reflect101` 会让轮廓整体缩一圈
- `erode` 初值 255，`dilate` 初值 0（8 位里的 ±∞）。
- 核里是 0 的位置要跳过，否则十字核退化成矩形核
- `getStructuringElement` 的 `create(ksize.height, ksize.width, U8C1)`：先行后列。
- `MORPH_ELLIPSE` 不是数学椭圆，是整数近似：每行算半宽 `dx = round(c·√((r²-dy²)/r²))`，填中间 `[c-dx, c+dx]`。`round` 要 half-to-even（`nearbyint`），1.732 → 2；用截断会得到瘦一圈的错误结果。`create` 的内存未初始化，椭圆分支要先 `memset` 清零

测试：RECT/CROSS × 3×3/5×5/5×3/4×4 六种核 + ELLIPSE × 3×3/5×5/7×7/5×3/4×4/1×1 六种，erode/dilate 在 U8C1/U8C3 上全部零差异；灰度图验证 erode 不变亮、dilate 不变暗；ROI 输入自洽；未知 shape 抛异常。

## imgproc — draw：line / rectangle / circle / ellipse

```cpp
void line(Mat &img, Point pt1, Point pt2, const Scalar &color, int thickness = 1);
void rectangle(Mat &img, Point pt1, Point pt2, const Scalar &color, int thickness = 1);
void circle(Mat &img, Point center, int radius, const Scalar &color, int thickness = 1);
void ellipse(Mat &img, Point center, Size axes, const Scalar &color, int thickness = 1);
```

绘图支持非空的 **1～4 通道 8U 图像**，超过 4 通道时在修改图像前抛出 `std::runtime_error`。仅绘制图像内的部分。闭合图形用 `thickness = 1` 描边、`-1` 填充。

- `line` 直接计算可见区间内的 Bresenham 像素，粗线使用方形笔刷，`thickness = -1` 按 1 处理。
- `rectangle` ：四条 `line`，四个角画两次无害
- `circle` 内部调 `ellipse`，圆就是 `axes = {r, r}` 的特例，一套光栅化算法
- `ellipse` 的 `axes` 表示正半轴。描边通常使用 Zingl 算法，任一半轴超过 65536 时改为按可见行和列计算边界，边缘像素的取整可能有差异。
- 填充走的是另一条路：浮点扫描线，`dx = rx·√(1-(dy/ry)²)`
- `Scalar` 是 `double`，写进 `U8` 前必须 clamp（`{300,-5,128}` → `255/0/128`）

**circle / ellipse 和 OpenCV 对不上**：OpenCV 用参数化步进，`cv::circle` 在 r=5 时第 2 行是 `###.###`（中间缺一格）。复刻它要读 `drawing.cpp` 的定点算法，投入产出比太低。测试里用弱断言：轴对称、四个轴顶点落在半径上、填充面积在 `π·rx·ry` 的 10% 内。

测试：七条线段 + 矩形描边/填充逐像素对比；圆和椭圆的对称性、顶点、面积、颜色 clamp、越界裁剪。

## imgproc — contours：findContours

```cpp
std::vector<std::vector<Point>> findContours(const Mat &binary);   // 只取外轮廓
Rect boundingRect(const std::vector<Point> &contour);              // 轴对齐外接矩形
double contourArea(const std::vector<Point> &contour);             // 鞋带公式
std::vector<Point> convexHull(std::vector<Point> pts);             // 单调链
RotatedRect minAreaRect(const std::vector<Point> &contour);        // 最小旋转外接矩形
```

- 使用 **Moore 邻域跟踪**：从每个连通域最左上的白像素起步，沿 8 邻域绕一圈
- **起点手动加进轮廓**。`contour` 从第二个点开始推的话，圆的顶点会漏掉一行，外接矩形少 1 像素
- 扫描从"来路"的顺时针下一位开始，不能从来路本身开始，否则原地打转（2026.11.21）
- `boundingRect` 的宽高包含两端，按 `max - min + 1` 计算。宽或高超出 `int` 范围时抛出 `std::runtime_error`。`minAreaRect` 在凸包退化为点或线时也使用这个限制。
- `contourArea` 用鞋带公式，单条边的行列式用 64 位整数计算，使用 `long double` 累加，最终返回 `double` 面积。

测试：实心矩形、两个分离物体、L 形、带孔方环、单像素、三个物体+噪声，共六组。对拍检查轮廓数量和每个外接矩形，并打印最大面积差。

### convexHull / minAreaRect

- `convexHull`  **Andrew 单调链** 算法：按 (x,y) 排序，从左到右扫出下凸包、从右到左扫出上凸包，遇到右转就弹栈。`cross <= 0` 去掉共线点，只用整数叉积、没有浮点误差
- `minAreaRect` 枚举**凸包的每一条边**：最小外接矩形必然有一条边和凸包的某条边共线。用旋转卡壳维护三个支撑点，沿凸包单向推进。已知凸包后耗时 O(h)，h 为凸包顶点数。
- `RotatedRect` 的约定是**自己的**：`width >= height`，`angle` 是长边与 x 轴夹角、落在 `[0,180)`。OpenCV 的 `cv::RotatedRect` 是 `angle ∈ (0,90]` 且宽高方向相反，对比前要先归一化
- **minAreaRect 可能有多解**：三角形沿任一条边扣出的矩形面积相同，正方形和近似圆也一样。所以测试按定义验证（面积一致 + 所有点在框内），不比中心点和角度

测试：轴对齐矩形、旋转 30°、三角形、正方形、16 边形近似圆、随机 200 点。对拍要求面积差小于 1 像素²，输入点最大出界距离小于 0.6 像素。

## imgproc — edge：canny

```cpp
Mat canny(const Mat &src, double low, double high, bool L2gradient = false);
```

Sobel → 幅值 → 非极大值抑制 → 双阈值滞后，四步。src 必须是 `U8C1`。
- **边界是 `BORDER_REPLICATE`**，和 `convolve2D` 默认的 `REFLECT_101` 相反。噪声图上两种边界有 994/60000 个像素幅值不同
- 方向分档用定点：`gya = |gy| << 15`、`TG22 = 13573`（tan22.5°·2¹⁵）。`gya < |gx|·TG22` 走水平、`gya > |gx|·(TG22+65536)` 走垂直、其余走对角
- **破平方式不对称**：水平/垂直是 `m > 前一个 && m >= 后一个`，对角是两个严格 `>`。全写成 `>` 边会被劈成两半（200×300 噪声图上错 1913 像素）
- `L2gradient = true` 时幅值用 `gx²+gy²`，阈值先 `min(32767, t)` 再平方
- 多通道抛异常（OpenCV 取各通道最大梯度），`apertureSize` 只支持 3

测试：pgm 文件图 + 200×300 随机噪声 + 台阶/弱台阶图，5 组阈值 × 3 张图 + L2 + 浮点阈值，**全部零差异**；多通道和空图抛异常。速度：640×480 单线程 3.63 ms，`cv::Canny` 3.94 ms。


## 和 OpenCV 的差异

下表列出 [OpenCV 对拍测试](tests/compare) 的通过条件。像素误差取所有通道的最大绝对差。零容差仅适用于已测输入和参数组合。

| 功能 | MyOpenCV 支持范围 | 对拍通过条件 |
|---|---|---|
| `cvtColor`、`threshold` | BGR 转灰度、五种固定阈值模式 | 像素误差为 0 |
| `warpAffine`、`warpPerspective`、`remap` | 两种插值、三种边界模式 | 对拍样例最大绝对误差 ≤ 1 |
| `resize` | 仅双线性插值 | 缩放误差 ≤ 1，原尺寸误差为 0 |
| `filter2D`、`convolve2D` | 8U 输入、F32C1 核，按互相关计算。ROI 使用自身边界 | 通过 `convolve2D` 与 `cv::filter2D` 对拍，8U 输出误差为 0 |
| `sepFilter2D` | 两个 F32C1 一维核 | 使用 Sobel 水平求导核与 `cv::Sobel` 对拍，16S、32F、64F 输出误差为 0 |
| `blur`、`gaussianBlur`、`medianBlur` | 8U 输入，核尺寸为正奇数。高斯核另有尺寸上限 | 像素误差为 0 |
| `sobel`、`scharr`、`laplacian` | Sobel 和 Scharr 仅支持 3×3 一阶导，Laplacian 支持核尺寸 1 和 3 | 8U、16S、32F、64F 已测组合误差为 0 |
| `spatialGradient` | 单通道 8U 输入，输出两个 16S 梯度分量 | 两个方向误差均为 0 |
| `canny` | 单通道 8U 输入，固定 3×3 Sobel，支持 L1 和 L2 | 边缘图误差为 0 |
| `erode`、`dilate` | 8U 输入，跳过越界像素 | 像素误差为 0 |
| `line`、`rectangle` | 已测线段和矩形 | 像素误差为 0 |
| `circle`、`ellipse` | 光栅化结果可能不同 | 检查对称性、顶点和填充面积，未逐像素对拍 |
| `findContours`、`boundingRect`、`contourArea` | 只提取外轮廓，点序可能不同 | 轮廓数量和外接矩形须一致。面积差仅打印，不影响测试结果 |
| `convexHull` | 去除共线中间点 | 仅比较凸包点数 |
| `minAreaRect` | 长边为宽，角度范围为 [0°, 180°)。最小矩形可能有多解 | 面积差 < 1 像素²，输入点最大出界距离 < 0.6 像素 |
| PGM / PPM | 仅支持 8 位二进制 P5、P6 | 彩色 PPM 样图解码误差为 0 |
| JPEG 解码 | 需启用 libjpeg | 彩色和灰度样图解码误差为 0 |
| JPEG 编码 | 质量参数为 95 的测试样图 | OpenCV 可读回且尺寸一致，彩色图往返误差 < 40。未比较文件哈希 |

[流水线测试](tests/test_pipeline.cpp) 另行检查 `convertTo`、`saturate_cast`、`copyMakeBorder`、输出复用与重叠 ROI。这些检查不依赖 OpenCV。

## 约束（截至2026.12.29）

- `Mat::convertTo` 支持 8U、8S、16U、16S、32S、32F、64F，转换时保留通道数。各图像算子支持的输入深度见上表。
- 图像读写支持 PGM、PPM 和可选的 JPEG，暂不支持 PNG。
- `MYCV_ASSERT` 检查失败抛出 `std::runtime_error`。不支持的转换或滤波输出深度会抛出 `std::invalid_argument`。
- 尚未验证超过 4K 的图像。

## 计划（2027）

视频音轨保留与长视频快速定位
