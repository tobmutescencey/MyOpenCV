#include "../video/target_features.hpp"
#include <fstream>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/io/image.hpp>
#include <mycv/perception/target_model.hpp>

namespace mycv {
namespace {
bool colorFile(const std::string &path) {
    return path.size() >= 5 && path.compare(path.size() - 5, 5, ".mycv") == 0;
}
} // namespace

TargetModel TargetModel::load(const std::string &path) {
    if (colorFile(path)) {
        std::ifstream in(path);
        std::string magic, extra;
        int version, shape;
        ColorTarget c{};
        auto &t = c.range;
        MYCV_ASSERT(in >> magic >> version >> shape >> c.size.width >> c.size.height >> c.pixels >>
                    t.hMin >> t.hMax >> t.sMin >> t.vMin);
        MYCV_ASSERT(magic == "MYCV_COLOR" && version == 1 && !(in >> extra) && in.eof());
        MYCV_ASSERT(shape >= 0 && shape <= int(MarkerShape::Triangle));
        MYCV_ASSERT(c.size.width > 0 && c.size.height > 0 && c.pixels >= 100 &&
                    c.pixels <= std::numeric_limits<size_t>::max() / 2 &&
                    c.pixels <= uint64_t(c.size.width) * c.size.height);
        MYCV_ASSERT(t.hMin >= 0 && t.hMin < 180 && t.hMax >= 0 && t.hMax < 180 && t.sMin >= 0 &&
                    t.sMin <= 255 && t.vMin >= 0 && t.vMin <= 255);
        c.shape = MarkerShape(shape);
        return TargetModel(c);
    }
    Mat image = imread(path);
    MYCV_ASSERT(image.type == U8C1);
    MYCV_ASSERT(!detail::targetFeatures(image, {0, 0, image.cols, image.rows}).empty());
    return TargetModel(image);
}

void TargetModel::save(const std::string &path) const {
    if (color_) {
        MYCV_ASSERT(colorFile(path));
        std::ofstream out(path);
        auto &c = *color_;
        out << "MYCV_COLOR 1 " << int(c.shape) << ' ' << c.size.width << ' ' << c.size.height << ' '
            << c.pixels << ' ' << c.range.hMin << ' ' << c.range.hMax << ' ' << c.range.sMin << ' '
            << c.range.vMin << '\n';
        out.close();
        MYCV_ASSERT(out);
        return;
    }
    MYCV_ASSERT(path.size() >= 4 && path.compare(path.size() - 4, 4, ".pgm") == 0);
    imwrite(path, pattern_);
}
} // namespace mycv
