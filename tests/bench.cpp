// 性能基准：mycv 对比 OpenCV。不进 ctest，手动跑。
// 用法：ninja bench && taskset -c 0 ./tests/bench
//
//   grep CMAKE_BUILD_TYPE build/CMakeCache.txt
// 混合架构 CPU（P 核 + E 核）要用 taskset 绑核，不然结果会跳变
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <mycv/core/linalg.hpp>
#include <mycv/imgproc/color.hpp>
#include <mycv/imgproc/filter.hpp>
#include <mycv/imgproc/geom.hpp>
#include <mycv/imgproc/morph.hpp>
#include <mycv/imgproc/thresh.hpp>

using clk = std::chrono::steady_clock;

// 结果放全局，防止编译器把整个计算当死代码删掉
static mycv::Mat g_keep;
static cv::Mat g_keepCv;

template <class F> static double timeMs(F f, int reps = 20) {
    f(); // 预热，避开冷 cache 和首次分配
    const auto t0 = clk::now();
    for (int i = 0; i < reps; ++i)
        f();
    const auto t1 = clk::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
}

int main() {
    const int W = 640, H = 480;

    mycv::Mat bgr;
    bgr.create(H, W, mycv::U8C3);
    std::mt19937 rng(1u);
    std::uniform_int_distribution<int> dist(0, 255);
    for (int r = 0; r < H; ++r) {
        uint8_t *p = bgr.ptr(r);
        for (int i = 0; i < W * 3; ++i)
            p[i] = static_cast<uint8_t>(dist(rng));
    }

    mycv::Mat gray = mycv::cvtColor(bgr, mycv::COLOR_BGR2GRAY);
    mycv::Mat k3 = mycv::getStructuringElement(mycv::MORPH_RECT, {3, 3});
    mycv::Mat k5 = mycv::getStructuringElement(mycv::MORPH_ELLIPSE, {5, 5});

    cv::Mat cvBgr(H, W, CV_8UC3, bgr.data, bgr.step);
    cv::Mat cvGray;
    cv::cvtColor(cvBgr, cvGray, cv::COLOR_BGR2GRAY);
    cv::setNumThreads(1); // 和单线程的 mycv 比才有意义

    std::printf("=== mycv ===\n");
    const double tCvt = timeMs([&] { g_keep = mycv::cvtColor(bgr, mycv::COLOR_BGR2GRAY); });
    const double tThr =
        timeMs([&] { g_keep = mycv::threshold(gray, 128, 255, mycv::THRESH_BINARY); });
    const double tBlur3 = timeMs([&] { g_keep = mycv::blur(gray, {3, 3}); });
    const double tBlur5 = timeMs([&] { g_keep = mycv::blur(gray, {5, 5}); });
    const double tBlur7 = timeMs([&] { g_keep = mycv::blur(gray, {7, 7}); });
    const double tSobel = timeMs([&] { g_keep = mycv::sobel(gray, 1, 0); });
    const double tErode = timeMs([&] { g_keep = mycv::erode(gray, k3); });
    const double tDilate = timeMs([&] { g_keep = mycv::dilate(gray, k5); });
    const double tResize =
        timeMs([&] { g_keep = mycv::resize(bgr, {W / 2, H / 2}, mycv::INTER_LINEAR); });

    std::printf("=== OpenCV（单线程）===\n");
    const double cCvt = timeMs([&] { cv::cvtColor(cvBgr, g_keepCv, cv::COLOR_BGR2GRAY); });
    const double cThr =
        timeMs([&] { cv::threshold(cvGray, g_keepCv, 128, 255, cv::THRESH_BINARY); });
    const double cBlur3 = timeMs([&] { cv::blur(cvGray, g_keepCv, cv::Size(3, 3)); });
    const double cBlur5 = timeMs([&] { cv::blur(cvGray, g_keepCv, cv::Size(5, 5)); });
    const double cBlur7 = timeMs([&] { cv::blur(cvGray, g_keepCv, cv::Size(7, 7)); });
    const double cSobel = timeMs([&] { cv::Sobel(cvGray, g_keepCv, CV_8U, 1, 0, 3); });
    const double cErode = timeMs([&] { cv::erode(cvGray, g_keepCv, cv::Mat::ones(3, 3, CV_8U)); });
    const double cResize = timeMs(
        [&] { cv::resize(cvBgr, g_keepCv, cv::Size(W / 2, H / 2), 0, 0, cv::INTER_LINEAR); });

    std::printf("\n%-26s %8s %8s %7s\n", "操作（640x480，ms）", "mycv", "OpenCV", "倍数");
    auto row = [](const char *name, double a, double b) {
        std::printf("%-26s %8.3f %8.3f %6.1fx\n", name, a, b, b > 0 ? a / b : 0.0);
    };
    row("cvtColor BGR2GRAY", tCvt, cCvt);
    row("threshold", tThr, cThr);
    row("blur 3x3", tBlur3, cBlur3);
    row("blur 5x5", tBlur5, cBlur5);
    row("blur 7x7", tBlur7, cBlur7);
    row("sobel dx", tSobel, cSobel);
    row("erode 3x3", tErode, cErode);
    row("resize 0.5x", tResize, cResize);
    std::printf("%-26s %8.3f %8s\n", "dilate 5x5 ellipse", tDilate, "-");
    std::printf("\nGEMM 32F 方阵，复用输出，单位 ms\n");
    for (int n : {64, 256, 512}) {
        mycv::Mat a(n, n, mycv::F32C1, 1), b(n, n, mycv::F32C1, 0.5), dst;
        cv::Mat left(n, n, CV_32F, a.data), right(n, n, CV_32F, b.data), out;
        const int reps = n == 64 ? 200 : n == 256 ? 10 : 4;
        double mine = timeMs([&] { mycv::gemm(a, b, dst); }, reps);
        double ref = timeMs([&] { cv::gemm(left, right, 1, cv::Mat(), 0, out); }, reps);
        row(std::to_string(n).c_str(), mine, ref);
    }
    return 0;
}
