#include "../video/target_features.hpp"
#include <mycv/core/check.hpp>
#include <mycv/imgproc/color.hpp>
#include <mycv/perception/target_model.hpp>

namespace mycv {
TargetModel TargetModel::fromROI(const Mat &frame, Rect roi) {
    MYCV_ASSERT(!frame.empty() && (frame.type == U8C1 || frame.type == U8C3));
    auto patch = frame.roi(roi);
    auto image = frame.type == U8C1 ? patch : cvtColor(patch, COLOR_BGR2GRAY);
    MYCV_ASSERT(!detail::targetFeatures(image, {0, 0, image.cols, image.rows}).empty());
    return TargetModel(frame.type == U8C1 ? image.clone() : image);
}
} // namespace mycv
