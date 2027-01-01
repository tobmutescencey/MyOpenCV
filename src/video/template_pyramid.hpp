#pragma once
#include <mycv/imgproc/template_match.hpp>

namespace mycv::detail {
// 同一搜索区域内的多组模板共用最多三层降采样图像，生命周期限于本次搜索。
struct SearchPyramid {
    Mat image;
    Mat levels[3];
    TemplatePeak match(const Mat &pattern, int depth);
};
} // namespace mycv::detail
