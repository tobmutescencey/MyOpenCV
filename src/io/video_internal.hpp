#pragma once
#include <mycv/core/mat.hpp>

namespace mycv::detail {
Mat decodeYuyv(const uint8_t *data, size_t bytes, int width, int height, size_t stride);
#ifdef MYCV_HAVE_JPEG
Mat decodeMjpeg(const uint8_t *data, size_t bytes, int width, int height);
#endif
}
