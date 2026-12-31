#pragma once
#include <mycv/imgproc/color.hpp>

namespace mycv::detail {
void validateHsvRange(HsvRange range, HsvLighting lighting = {});
void hsvMaskRow(const uint8_t *bgr, uint8_t *mask, int width, const HsvRange &range,
                HsvLighting lighting);
} // namespace mycv::detail
