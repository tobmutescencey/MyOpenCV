#pragma once
#include "../test_utils.hpp"
#include <mycv/mycv.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <string>
#include <vector>

// CMake 里定义了 MYCV_DATA_DIR；单编这个文件时退回相对路径
#ifndef MYCV_DATA_DIR
#define MYCV_DATA_DIR "data"
#endif

inline std::string dataPath(const char *name) { return std::string(MYCV_DATA_DIR) + "/" + name; }

// 两幅同尺寸图逐像素比（按通道数展开），返回最大绝对差。
// 尺寸或类型不同直接报错，避免负误差通过容差检查。
inline cv::Mat cvView(const mycv::Mat &m) {
    return cv::Mat(m.rows, m.cols, m.type, m.data, m.step);
}

inline double maxDiff(const mycv::Mat &a, const cv::Mat &b) {
    if (a.empty() || a.rows != b.rows || a.cols != b.cols || a.type != b.type())
        throw std::runtime_error("maxDiff: incompatible images");
    return cv::norm(cvView(a), b, cv::NORM_INF);
}

// 两幅 mycv 图之间比
inline double maxDiff(const mycv::Mat &a, const mycv::Mat &b) {
    return maxDiff(a, cvView(b));
}
