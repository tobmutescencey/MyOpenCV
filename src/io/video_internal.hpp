#pragma once
#include <mycv/core/mat.hpp>
#include <string>

namespace mycv::detail {
struct FileReader {
    int width = 0, height = 0;
    double fps = 0;
    int64_t count = 0, position = 0;
    bool eof = false;
    virtual ~FileReader() = default;
    virtual Mat next() = 0;
    virtual bool seek(int64_t index) = 0;
};
std::unique_ptr<FileReader> openVideoFile(const std::string &path);

Mat decodeYuyv(const uint8_t *data, size_t bytes, int width, int height, size_t stride);
#ifdef MYCV_HAVE_JPEG
Mat decodeMjpeg(const uint8_t *data, size_t bytes, int width, int height);
#endif
} // namespace mycv::detail
