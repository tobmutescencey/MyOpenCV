# MyOpenCV 文档索引

[项目首页](../README.md) · [构建与接入](build.md) · [接口索引](#接口索引) · [兼容性](#和-opencv-的差异) · [技术路线](roadmap.md)

## 理解视觉计算基础设施

- **接入设备**。从[借用外部像素](core.md#借用外部像素)开始，确认输入有效期，再用[静态内存规划](core.md#静态内存规划)安排缓冲区。多分支处理可[按读写关系推导生命周期](core.md#从读写关系推导生命周期)。
- **设计流水线**。先看[算子依赖与执行计划](architecture.md#从算子依赖到执行计划)，再看[流式边界](streaming.md#算子特征与流式边界)与[融合实测](streaming.md#sobel-与二值化融合)。
- **评估部署**。核对[设备预算](performance.md#如何验证设备预算)、[已有实测与目标平台](platform.md)及[构建选项](build.md#构建选项)。
- **参与开发**。[技术路线](roadmap.md#下一阶段的开发顺序)列出计划与验收场景，下方接口索引记录现有能力。

## 选择入口

| 想完成的任务 | 建议阅读顺序 | 可运行入口 |
|---|---|---|
| 多个分支共享输入行 | [逐行分发](graph.md#多消费者逐行调度) → [双输入汇合](graph.md#双输入行同步) | [四路输出](../samples/graph_stream.cpp) · [灰度差分](../samples/graph_join.cpp) |
| 为多个输出规划内存 | [固定节点计算图](graph.md#固定节点计算图) → [生命周期分析](core.md#从读写关系推导生命周期) | [双分支计算图](../samples/image_graph.cpp) |
| 预先确定处理预算 | [设计原则](architecture.md#长期设计原则) → [需求查询](core.md#查询内存需求) → [作用域回收](core.md#作用域分配) | [融合降采样与滤波](optimizations.md#一段可运行的预算验证) |
| 用最少代码处理第一张图 | [独立应用示例](build.md#处理第一张图像) → [输出复用](imgproc.md#输出复用与滤波深度) | [输入样图](../data/test_color.ppm) |
| 在有限内存中处理视频帧 | [借用外部像素](core.md#借用外部像素) → [固定临时内存预算](core.md#固定临时内存预算) | [工作区测试](../tests/test_workspace.cpp) |
| 从采集端逐行处理图像 | [颜色筛选](imgproc.md#hsv-转换与颜色筛选) → [行流水线](streaming.md) | [sample_row_pipeline](../samples/row_pipeline.cpp) |
| 用连续匹配点估计相机轨迹 | [特征匹配](features.md) → [双视图几何](geometry.md) → [固定地图里程计](geometry.md#单目视觉里程计) | [test_odometry](../tests/test_odometry.cpp) |
| 估计相机姿态并对齐 IMU 时间 | [视觉与惯性姿态融合](attitude.md) → [联合标定](attitude.md#相机与-imu-联合标定) | [sample_attitude](../samples/attitude.cpp) |
| 把像素位置换成平面距离和速度 | [相机标定](camera.md) → [工作平面](spatial.md) → [运动估计](planar-motion.md) | [sample_planar_motion](../samples/planar_motion.cpp) |
| 识别并跟踪一个目标 | [目标标记与跟踪](perception.md) → [匹配与跟踪实验](matching-tracking.md) | [sample_texture_replay](../samples/texture_replay.cpp) |
| 评估视觉跟随闭环 | [坐标系与长度单位](spatial.md#坐标系与长度单位) → [伺服仿真](servo.md) | [sample_servo](../samples/servo.cpp) |
| 评估内存或定位耗时 | [架构](architecture.md) → [资源预算](performance.md) → [性能报告](benchmarks/README.md) | [基准命令](build.md#编译与测试) |

下文命令默认在仓库根目录运行。示例按需构建。完成仓库配置后，运行 `cmake --build build --target sample_planar_motion`，将目标名替换为上表对应项。测试可执行文件位于构建目录的 `tests/` 下。

## 专题目录

### [矩阵与内存管理](core.md)

<a id="core--mat"></a>[core — Mat](core.md#core--mat) · <a id="core--types--check--memory"></a>[core — types / check / memory](core.md#core--types--check--memory)

<a id="复用临时缓冲区"></a>[复用临时缓冲区](core.md#复用临时缓冲区) · <a id="借用外部像素"></a>[借用外部像素](core.md#借用外部像素) · [只读与可写视图](core.md#只读与可写图像视图) · <a id="固定临时内存预算"></a>[固定临时内存预算](core.md#固定临时内存预算) · <a id="行流水线"></a>[行流水线](core.md#行流水线) · <a id="标量与-simd-行内核"></a>[标量与 SIMD 行内核](core.md#标量与-simd-行内核)

<a id="矩阵基础操作"></a>[矩阵基础操作](core.md#矩阵基础操作) · <a id="矩阵布局与拼接"></a>[矩阵布局与拼接](core.md#矩阵布局与拼接) · <a id="逐元素运算"></a>[逐元素运算](core.md#逐元素运算) · <a id="通道与统计"></a>[通道与统计](core.md#通道与统计) · <a id="数学函数"></a>[数学函数](core.md#数学函数) · <a id="方程求解与矩阵分解"></a>[方程求解与矩阵分解](core.md#方程求解与矩阵分解) · <a id="矩阵乘法"></a>[矩阵乘法](core.md#矩阵乘法) · <a id="学习笔记现代矩阵乘法常用算法与实现"></a>[学习笔记：现代矩阵乘法常用算法与实现](core.md#学习笔记现代矩阵乘法常用算法与实现)

### [图像处理与轮廓](imgproc.md)

<a id="输出复用与滤波深度"></a>[输出复用与滤波深度](imgproc.md#输出复用与滤波深度)

<a id="imgproc--cvtcolor"></a>[imgproc — cvtColor](imgproc.md#imgproc--cvtcolor) · <a id="hsv-转换与颜色筛选"></a>[HSV 转换与颜色筛选](imgproc.md#hsv-转换与颜色筛选) · <a id="非均匀光照下的红色分割"></a>[非均匀光照下的红色分割](imgproc.md#非均匀光照下的红色分割) · <a id="逐行光照补偿与高光填补"></a>[逐行光照补偿与高光填补](imgproc.md#逐行光照补偿与高光填补) · <a id="imgproc--几何变换"></a>[imgproc — 几何变换](imgproc.md#imgproc--几何变换) · <a id="imgproc--resize"></a>[imgproc — resize](imgproc.md#imgproc--resize) · <a id="imgproc--threshold"></a>[imgproc — threshold](imgproc.md#imgproc--threshold) · <a id="imgproc--滤波函数选择"></a>[imgproc — 滤波函数选择](imgproc.md#imgproc--滤波函数选择) · <a id="imgproc--filterconvolve2d"></a>[imgproc — filter：convolve2D](imgproc.md#imgproc--filterconvolve2d) · <a id="imgproc--filterblur--sobel"></a>[imgproc — filter：blur / sobel](imgproc.md#imgproc--filterblur--sobel) · <a id="gaussianblur"></a>[gaussianBlur](imgproc.md#gaussianblur) · <a id="medianblur"></a>[medianBlur](imgproc.md#medianblur) · <a id="scharr--laplacian--spatialgradient"></a>[Scharr / Laplacian / spatialGradient](imgproc.md#scharr--laplacian--spatialgradient) · <a id="imgproc--morpherode--dilate"></a>[imgproc — morph：erode / dilate](imgproc.md#imgproc--morpherode--dilate) · <a id="imgproc--drawline--rectangle--circle--ellipse"></a>[imgproc — draw：line / rectangle / circle / ellipse](imgproc.md#imgproc--drawline--rectangle--circle--ellipse) · <a id="imgproc--contoursfindcontours"></a>[imgproc — contours：findContours](imgproc.md#imgproc--contoursfindcontours) · <a id="convexhull--minarearect"></a>[convexHull / minAreaRect](imgproc.md#convexhull--minarearect)

<a id="轮廓筛选与形状描述"></a>[轮廓筛选与形状描述](imgproc.md#轮廓筛选与形状描述) · <a id="直线与椭圆拟合"></a>[直线与椭圆拟合](imgproc.md#直线与椭圆拟合) · <a id="imgproc--edgecanny"></a>[imgproc — edge：canny](imgproc.md#imgproc--edgecanny) · <a id="如何连接弱边"></a>[如何连接弱边](imgproc.md#如何连接弱边)

### [流式处理与标记检测](streaming.md)

<a id="流式连通域分析"></a>[流式连通域分析](streaming.md#流式连通域分析) · <a id="可组合的逐行预处理"></a>[可组合的逐行预处理](streaming.md#可组合的逐行预处理) · <a id="执行计划与内存预算"></a>[执行计划与内存预算](streaming.md#执行计划与内存预算) · <a id="后端选择与自定义行算子"></a>[后端选择与自定义行算子](streaming.md#后端选择与自定义行算子) · <a id="逐行输入与帧尾处理"></a>[逐行输入与帧尾处理](streaming.md#逐行输入与帧尾处理) · <a id="逐行几何标记检测"></a>[逐行几何标记检测](streaming.md#逐行几何标记检测) · <a id="颜色与几何联合筛选"></a>[颜色与几何联合筛选](streaming.md#颜色与几何联合筛选) · <a id="颜色标记连续跟踪"></a>[颜色标记连续跟踪](streaming.md#颜色标记连续跟踪) · <a id="标记视频回放与逐帧评分"></a>[标记视频回放与逐帧评分](streaming.md#标记视频回放与逐帧评分) · <a id="标记质量与遮挡实验"></a>[标记质量与遮挡实验](streaming.md#标记质量与遮挡实验)

### [相机标定与位姿估计](camera.md)

<a id="棋盘格相机标定"></a>[棋盘格相机标定](camera.md#棋盘格相机标定) · <a id="相机模型与位姿估计"></a>[相机模型与位姿估计](camera.md#相机模型与位姿估计) · <a id="三维刚体变换"></a>[三维刚体变换](camera.md#三维刚体变换) · <a id="让特征点与矫正图像对齐"></a>[让特征点与矫正图像对齐](camera.md#让特征点与矫正图像对齐) · <a id="鲁棒位姿估计与三维坐标轴"></a>[鲁棒位姿估计与三维坐标轴](camera.md#鲁棒位姿估计与三维坐标轴)

### [双视图几何与视觉里程计](geometry.md)

<a id="双视图对极几何"></a>[双视图对极几何](geometry.md#双视图对极几何) · <a id="从匹配点估计-f-和-e"></a>[从匹配点估计 F 和 E](geometry.md#从匹配点估计-f-和-e) · <a id="从本质矩阵得到相对位姿候选"></a>[从本质矩阵得到相对位姿候选](geometry.md#从本质矩阵得到相对位姿候选) · <a id="自动选择位姿与三角测量"></a>[自动选择位姿与三角测量](geometry.md#自动选择位姿与三角测量) · <a id="双目块匹配"></a>[双目块匹配](geometry.md#双目块匹配)

<a id="单目视觉里程计"></a>[单目视觉里程计](geometry.md#单目视觉里程计) · <a id="光束法平差"></a>[光束法平差](geometry.md#光束法平差)

### [视觉与惯性姿态融合](attitude.md)

<a id="相机与陀螺仪姿态融合"></a>[相机与陀螺仪姿态融合](attitude.md#相机与陀螺仪姿态融合) · <a id="合成姿态回放"></a>[合成姿态回放](attitude.md#合成姿态回放) · <a id="时钟漂移与陀螺仪零偏联合标定"></a>[时钟漂移与陀螺仪零偏联合标定](attitude.md#时钟漂移与陀螺仪零偏联合标定) · <a id="时间戳抖动与长时间视觉中断"></a>[时间戳抖动与长时间视觉中断](attitude.md#时间戳抖动与长时间视觉中断) · <a id="在线陀螺仪零偏跟踪"></a>[在线陀螺仪零偏跟踪](attitude.md#在线陀螺仪零偏跟踪) · <a id="连续错误视觉定位"></a>[连续错误视觉定位](attitude.md#连续错误视觉定位) · <a id="相机与-imu-安装旋转误差"></a>[相机与 IMU 安装旋转误差](attitude.md#相机与-imu-安装旋转误差) · <a id="自动估计相机与-imu-安装旋转"></a>[自动估计相机与 IMU 安装旋转](attitude.md#自动估计相机与-imu-安装旋转) · <a id="相机与-imu-联合标定"></a>[相机与 IMU 联合标定](attitude.md#相机与-imu-联合标定) · <a id="大时差搜索与周期运动歧义"></a>[大时差搜索与周期运动歧义](attitude.md#大时差搜索与周期运动歧义)

### [角点、特征匹配与拼接](features.md)

<a id="角点检测"></a>[角点检测](features.md#角点检测) · <a id="brief-描述子与匹配"></a>[BRIEF 描述子与匹配](features.md#brief-描述子与匹配)

<a id="orb-多尺度特征"></a>[ORB 多尺度特征](features.md#orb-多尺度特征) · <a id="单应矩阵与-ransac"></a>[单应矩阵与 RANSAC](features.md#单应矩阵与-ransac) · <a id="双图自动拼接"></a>[双图自动拼接](features.md#双图自动拼接)

### [光流、视频防抖与目标跟踪](tracking.md)

<a id="多尺度-lucaskanade-稀疏光流"></a>[多尺度 Lucas–Kanade 稀疏光流](tracking.md#多尺度-lucaskanade-稀疏光流) · <a id="复用光流金字塔"></a>[复用光流金字塔](tracking.md#复用光流金字塔) · <a id="首次跟踪的存储准备"></a>[首次跟踪的存储准备](tracking.md#首次跟踪的存储准备) · <a id="视频防抖"></a>[视频防抖](tracking.md#视频防抖) · <a id="防抖外部存储"></a>[防抖外部存储](tracking.md#防抖外部存储)

<a id="灰度模板定位"></a>[灰度模板定位](tracking.md#灰度模板定位) · <a id="归一化相关与金字塔搜索"></a>[归一化相关与金字塔搜索](tracking.md#归一化相关与金字塔搜索) · <a id="边缘形状匹配"></a>[边缘形状匹配](tracking.md#边缘形状匹配) · <a id="平面目标定位"></a>[平面目标定位](tracking.md#平面目标定位) · <a id="单目标连续跟踪"></a>[单目标连续跟踪](tracking.md#单目标连续跟踪) · <a id="失锁重捕获与多目标追踪"></a>[失锁重捕获与多目标追踪](tracking.md#失锁重捕获与多目标追踪)

### [图像、视频与摄像头](io.md)

<a id="io--pgmppm--jpeg-读写"></a>[io — PGM/PPM + JPEG 读写](io.md#io--pgmppm--jpeg-读写)

<a id="本地视频文件读写"></a>[本地视频文件读写](io.md#本地视频文件读写) · <a id="摄像头采集"></a>[摄像头采集](io.md#摄像头采集)

<a id="highgui-实时预览"></a>[HighGUI 实时预览](io.md#highgui-实时预览)

### [树莓派验证记录](platform.md)

<a id="树莓派-5-原生验证"></a>[树莓派 5 原生验证](platform.md#树莓派-5-原生验证) · <a id="usb-摄像头红色圆形标记跟踪"></a>[USB 摄像头红色圆形标记跟踪](platform.md#usb-摄像头红色圆形标记跟踪)

### [构建与接入](build.md)

[处理第一张图像](build.md#处理第一张图像) · [引用外部源码](build.md#引用外部源码) · [构建选项](build.md#构建选项)

<a id="编译与测试"></a>[编译与测试](build.md#编译与测试)

## 接口索引

| 模块 | 已实现接口 | 当前支持范围 |
| --- | --- | --- |
| 核心类型与内存 | 类型编码、几何类型、`MYCV_ASSERT`、`makeBuffer` | 64 字节对齐分配 |
| [存储与预算](core.md) | `ConstImageView`、`ImageView`、`Workspace`、`MemoryPlan`、`BufferSchedule` | 外部像素借用、临时分配与静态布局 |
| [计算图](graph.md) | `GraphStep`、`ImageGraphPlan`、`ImageGraphStream` | 固定节点、整帧输出、逐行分支与饱和减法汇合 |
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
| 颜色与缩放 | `cvtColor`、`inRange`、`hsvMask`、`resize` | BGR 转灰度或 HSV、范围筛选、双线性缩放 |
| 阈值处理 | `threshold` | 五种固定阈值模式 |
| 边界处理 | `borderInterpolate`、`copyMakeBorder` | `BORDER_REPLICATE`、`BORDER_REFLECT_101` |
| 通用滤波 | `filter2D`、`convolve2D`、`sepFilter2D` | 二维互相关与分离滤波，8U 输入，支持 8U、16S、32F、64F 输出 |
| 平滑 | `blur`、`gaussianBlur`、`medianBlur` | 滑动求和、定点高斯滤波、固定比较与滑动直方图 |
| 图像求导 | `sobel`、`scharr`、`laplacian`、`spatialGradient` | 前三者可选输出深度，`spatialGradient` 同时输出两个 16S 梯度分量 |
| 形态学 | `getStructuringElement`、`erode`、`dilate` | 矩形、十字形、椭圆形结构元素 |
| 绘图 | `line`、`rectangle`、`circle`、`ellipse` | 直线、矩形、圆、轴对齐椭圆 |
| 轮廓与几何 | `findContours`、`boundingRect`、`contourArea`、`convexHull`、`minAreaRect`、`fitLine`、`fitEllipse` | 外轮廓、面积、凸包、外接矩形、直线与椭圆拟合 |
| 棋盘标定 | `cornerSubPix`、`findChessboardCorners`、`calibrateCamera` | 平面标定及内外参联合优化 |
| 相机几何 | `rodrigues`、`projectPoints`、`undistortPoints`、`initUndistortMap`、`undistort`、`solvePnP` | 已知内参的针孔相机 |
| 视频防抖 | `estimateAffinePartial2D`、`estimateGlobalMotion`、`VideoStabilizer` | 平移、旋转、等比缩放补偿 |
| 稀疏光流 | `pyrDown`、`pyrDownGray`、`buildOpticalFlowPyramid`、`calcOpticalFlowPyrLK` | 金字塔降采样、亚像素跟踪 |
| 特征匹配 | `brief`、`orb`、`BFMatcher`、`NORM_HAMMING` | 256 位描述子、最近邻与交叉验证 |
| 角点检测 | `cornerHarris`、`cornerMinEigenVal`、`goodFeaturesToTrack`、`fast` | U8C1 灰度输入 |
| 边缘检测 | `canny` | 单通道 8U 输入，支持 L1、L2 梯度幅值 |
| 高层感知 | `TargetModel`、`ObjectTracker`、`MarkerPipeline` | 建模、跟踪、失锁与搜索诊断 |
| 标定文件 | `loadCameraCalibration`、`loadBoardExtrinsics` | 分辨率校验与棋盘位姿读写 |
| 平面定位 | `WorkPlaneLocator`、`PlanarMotion` | 射线求交、速度与短时预测 |
| 运动与几何 | `MonocularOdometry`、`RigidTransform` | 固定地图位姿与坐标变换 |

**视频输入输出**　支持 Linux V4L2 摄像头和可选的 FFmpeg 本地视频文件读写。


## 和 OpenCV 的差异

下表列出 [OpenCV 对拍测试](../tests/compare) 的通过条件。像素误差取所有通道的最大绝对差。零容差仅适用于已测输入和参数组合。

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

[流水线测试](../tests/test_pipeline.cpp) 另行检查 `convertTo`、`saturate_cast`、`copyMakeBorder`、输出复用与重叠 ROI。这些检查不依赖 OpenCV。

## 约束

- `Mat::convertTo` 支持 8U、8S、16U、16S、32S、32F、64F，转换时保留通道数。各图像算子支持的输入深度见上表。
- 图像读写支持 PGM、PPM 和可选的 JPEG，暂不支持 PNG。
- `MYCV_ASSERT` 检查失败抛出 `std::runtime_error`。不支持的转换或滤波输出深度会抛出 `std::invalid_argument`。
- 尚未验证超过 4K 的图像。
