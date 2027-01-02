#pragma once
#include "scene.hpp"
#include <mycv/imgproc/components.hpp>

namespace detection {
struct Result {
    unsigned count = 0;
    mycv::ComponentStats object{};
    static void accept(const mycv::ComponentStats &s, void *ctx) {
        auto &out = *static_cast<Result *>(ctx);
        ++out.count;
        out.object = s;
    }

    bool matches(unsigned frame) const {
        const auto &b = object.bounds;
        // 高斯滤波后矩形四角的值为 139，矩形外最大为 71。开运算可恢复矩形，
        // 以半像素为步长的质心坐标可以精确表示。
        return count == 1 && object.pixels == 1280 && b.width == 40 && b.height == 32 &&
               b.x == 8 + 2 * int(frame % (scene::width / 2 - 28)) && b.y == 8 + int(frame % (scene::height - 48)) &&
               object.cx == b.x + 19.5 && object.cy == b.y + 15.5;
    }
};
} // namespace detection
