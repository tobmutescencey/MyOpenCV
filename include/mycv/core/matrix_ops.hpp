#pragma once
#include <mycv/core/mat.hpp>
#include <vector>

namespace mycv {
void transpose(const Mat &src, Mat &dst);
Mat transpose(const Mat &src);
void hconcat(const std::vector<Mat> &src, Mat &dst);
void vconcat(const std::vector<Mat> &src, Mat &dst);
void hconcat(const Mat &a, const Mat &b, Mat &dst);
void vconcat(const Mat &a, const Mat &b, Mat &dst);
Mat hconcat(const Mat &a, const Mat &b);
Mat vconcat(const Mat &a, const Mat &b);
void repeat(const Mat &src, int ny, int nx, Mat &dst);
Mat repeat(const Mat &src, int ny, int nx);
} // namespace mycv
