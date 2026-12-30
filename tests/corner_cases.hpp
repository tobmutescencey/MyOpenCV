#pragma once
#include "test_utils.hpp"
#include <mycv/imgproc/color.hpp>
#include <mycv/imgproc/filter.hpp>

// 与防抖的半分辨率选点、原图回退使用相同的点数和间距。
template <class Run> void cornerCases(Run run) {
    using namespace mycv;
    for (int scale : {2, 1}) {
        int w = 1280 / scale, h = 720 / scale;
        auto gray = cvtColor(makeRandomBGR(h, w, 317), COLOR_BGR2GRAY);
        auto smooth = gaussianBlur(gray, {5, 5}, 1.2);
        auto detect = [&](const char *name, const Mat &image) {
            run(name, image, 180, 10. / scale);
        };
        detect("smooth", smooth);
        auto board = Mat::zeros(h, w, U8C1);
        detect("blank", board);
        // 每格 2×2，内部有大面积同分峰值。
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                board.ptr(y)[x] = ((x / 2 + y / 2) % 2) * 255;
        detect("dense", board);
        run("dense_close", board, 180, 2.);
        // 前 7/8 行的弱峰值会被末尾的强响应淘汰。
        for (int y = 0; y < 7 * h / 8; ++y)
            for (int x = 0; x < w; ++x)
                board.ptr(y)[x] /= 16;
        detect("late", board);
    }
}
