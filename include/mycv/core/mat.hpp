#pragma once

#include "mycv/core/matx.hpp"
#include "mycv/core/saturate.hpp"
#include "mycv/core/types.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
namespace mycv {
struct Mat {
    Mat() = default;
    Mat(int r, int c, int t) { create(r, c, t); }
    Mat(int r, int c, int t, Scalar value) : Mat(r, c, t) { setTo(value); }
    static Mat zeros(int r, int c, int t) { return Mat(r, c, t, Scalar()); }
    static Mat ones(int r, int c, int t) { return Mat(r, c, t, Scalar(1)); }
    static Mat eye(int r, int c, int t);

    Mat &setTo(Scalar value, const Mat &mask);
    Mat &setTo(Scalar value) { return setTo(value, Mat()); }
    void copyTo(Mat &dst, const Mat &mask) const;
    void copyTo(Mat &dst) const { copyTo(dst, Mat()); }

    // 半开区间，视图共享原矩阵的存储。
    Mat rowRange(int begin, int end) const;
    Mat colRange(int begin, int end) const;
    Mat rowRange(Range r) const { return rowRange(r.start, r.end); }
    Mat colRange(Range r) const { return colRange(r.start, r.end); }
    Mat row(int i) const { return roi({0, i, cols, 1}); }
    Mat col(int i) const { return roi({i, 0, 1, rows}); }
    Mat diag(int offset = 0) const;
    Mat reshape(int cn, int newRows = 0) const;
    Mat t() const;
    Mat(const Mat &) = default;
    Mat &operator=(const Mat &) = default;
    Mat(Mat &&other) noexcept;
    Mat &operator=(Mat &&other) noexcept;

    int rows = 0;
    int cols = 0;
    int type = 0; // U8C1 / U8C3 / F32C1

    size_t step = 0; // 每一行字节数
    uint8_t *data = nullptr; // 指向Mat的第一个像素
    std::shared_ptr<uint8_t> owner; // buffer所有权

    bool empty() const { return data == nullptr || rows <= 0 || cols <= 0; }
    bool isContinuous() const {
        return rows == 1 || step == static_cast<size_t>(cols) * elemSize(type);
    } // 判断是否连续：连续内存能够当作一维数组使用，卷积时可以直接跑指针，不用操心行尾

    // 模板访问器
    uint8_t *ptr(int r);
    const uint8_t *ptr(int r) const;

    template <class T> T *ptr(int r) { return reinterpret_cast<T *>(ptr(r)); }

    template <class T> const T *ptr(int r) const { return reinterpret_cast<const T *>(ptr(r)); }

    template <class T> T &at(int r, int c) { return ptr<T>(r)[c]; }

    template <class T> const T &at(int r, int c) const { return ptr<T>(r)[c]; }

    // 尺寸和类型一致时复用原视图，保留内容、共享关系和 ROI 步长。否则重新分配。
    void create(int rows, int cols, int type); // 分配 rows×cols，step = cols*elemSize
    // 保留通道数，逐标量计算 alpha * src + beta。
    void convertTo(Mat &dst, int ddepth, double alpha = 1, double beta = 0) const;
    Mat convertTo(int ddepth, double alpha = 1, double beta = 0) const;
    Mat clone() const; // 深拷贝，新 buffer，连续
    Mat roi(const Rect &r) const; // 共享 owner，data 偏移，同 step
    void release(); // 清空，owner 计数减一
};

// 矩阵乘法，要求 a.cols == b.rows。支持同类型的浮点实矩阵或复矩阵。
Mat operator*(const Mat &a, const Mat &b);

} // namespace mycv
