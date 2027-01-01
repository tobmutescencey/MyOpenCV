#pragma once

#include <mycv/core/image_view.hpp>
#include <mycv/core/mat.hpp>

namespace mycv {
enum ColorCode { COLOR_BGR2GRAY = 6, COLOR_BGR2HSV = 40 };

// 输入 U8C3。灰度输出 U8C1，HSV 输出 U8C3，H 为 0..179，S/V 为 0..255。
Mat cvtColor(const Mat &src, int code);
void cvtColor(const Mat &input, Mat &dst, int code);

// 视图输出须已匹配尺寸和类型，输入输出有效像素不得交叠。不会重绑定或创建快照。
void cvtColor(ConstImageView src, ImageView dst, int code);

// U8C3 灰度世界白平衡。任一通道均值为零时保持原图。
Mat grayWorld(const Mat &bgr);
void grayWorld(const Mat &bgr, Mat &dst);

// U8C1 或 BGR U8C3，按平均亮度统一缩放各通道。全黑图保持不变，饱和截断可能影响均值。
Mat normalizeBrightness(const Mat &src, double target = 128);
void normalizeBrightness(const Mat &src, Mat &dst, double target = 128);

// 8U，1 至 4 通道。各通道都落入闭区间才输出 255，否则输出 0。
Mat inRange(const Mat &src, Scalar lower, Scalar upper);
void inRange(const Mat &src, Mat &dst, Scalar lower, Scalar upper);

struct HsvRange {
    int hMin = 0, hMax = 179;
    int sMin = 0, sMax = 255;
    int vMin = 0, vMax = 255;
};

// 在 BGR 样本中按初始范围筛选，以 S、V 各自的下分位数提高下限。无匹配时保留原范围。
HsvRange adaptHsvRange(const Mat &bgr, HsvRange range, double quantile = 0.1);

// 逐行光照补偿。块宽为零关闭亮度补偿，非零时按块内最大 V 缩放 vMin。
// maxGlareWidth 限制两端均命中的高光缺口长度，零表示不填补。
struct HsvLighting {
    int blockWidth = 0;
    int vFloor = 0;
    int maxGlareWidth = 0;
};

// 直接从 BGR 生成 U8C1 掩膜。hMin > hMax 时色相区间跨越 179/0。
Mat hsvMask(const Mat &bgr, HsvRange range);
Mat hsvMask(const Mat &bgr, HsvRange range, HsvLighting lighting);
void hsvMask(const Mat &bgr, Mat &dst, HsvRange range, HsvLighting lighting);
void hsvMask(const Mat &bgr, Mat &dst, HsvRange range);
// 与 cvtColor 的视图重载采用相同的输出约束。
void hsvMask(ConstImageView src, ImageView dst, HsvRange range, HsvLighting lighting = {});
} // namespace mycv
