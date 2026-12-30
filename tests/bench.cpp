// Release 基准，独立于 CTest。运行方式和各项计时范围见 docs/benchmarks/README.md。
#include "compare/compare_utils.hpp"
#include "corner_cases.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <stdexcept>

using namespace mycv;

namespace {
using Clock = std::chrono::steady_clock;
constexpr int samples = 21;

void require(bool ok, const std::string &name) {
    if (!ok) throw std::runtime_error("benchmark validation failed: " + name);
}

// 每个请求单独计时。保留各次采样，便于区分稳定开销和离群值。
template <class F>
void measure(const std::string &name, Size size, const char *library, F run) {
    for (int i = 0; i < 3; ++i) run();
    std::array<double, samples> times;
    for (double &ms : times) {
        auto start = Clock::now();
        run();
        ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    auto sorted = times;
    std::sort(sorted.begin(), sorted.end());
    std::printf("%s,%dx%d,%s,%.6f,%.6f", name.c_str(), size.width, size.height, library,
                sorted[samples / 2], sorted[(95 * samples + 99) / 100 - 1]);
    for (double t : times) std::printf(",%.6f", t);
    std::puts("");
}

template <class M, class C>
void compare(const std::string &name, Size size, M mine, C reference, double tolerance = 0) {
    Mat dst;
    cv::Mat ref;
    mine(dst);
    reference(ref);
    require(cv::checkRange(cvView(dst)) && cv::checkRange(ref) && maxDiff(dst, ref) <= tolerance,
            name);
    measure(name, size, "mycv", [&] { mine(dst); });
    measure(name, size, "opencv", [&] { reference(ref); });
}

void images(Size size) {
    int w = size.width, h = size.height;
    auto bgr = makeRandomBGR(h, w, 317);
    auto gray = cvtColor(bgr, COLOR_BGR2GRAY);
    auto color = cvView(bgr), mono = cvView(gray);
    compare("gray", size, [&](Mat &d) { cvtColor(bgr, d, COLOR_BGR2GRAY); },
            [&](cv::Mat &d) { cv::cvtColor(color, d, cv::COLOR_BGR2GRAY); });
    compare("threshold", size, [&](Mat &d) { threshold(gray, d, 128, 255, THRESH_BINARY); },
            [&](cv::Mat &d) { cv::threshold(mono, d, 128, 255, cv::THRESH_BINARY); });
    for (int k : {3, 5, 7})
        compare("blur" + std::to_string(k), size, [&](Mat &d) { blur(gray, d, {k, k}); },
                [&](cv::Mat &d) { cv::blur(mono, d, {k, k}); });
    compare("sobel", size, [&](Mat &d) { sobel(gray, d, 1, 0); },
            [&](cv::Mat &d) { cv::Sobel(mono, d, CV_8U, 1, 0); });
    compare("gaussian5", size, [&](Mat &d) { gaussianBlur(gray, d, {5, 5}, 1.2); },
            [&](cv::Mat &d) { cv::GaussianBlur(mono, d, {5, 5}, 1.2); });
    compare("median5", size, [&](Mat &d) { medianBlur(gray, d, 5); },
            [&](cv::Mat &d) { cv::medianBlur(mono, d, 5); });
    auto rect = getStructuringElement(MORPH_RECT, {3, 3});
    auto ellipse = getStructuringElement(MORPH_ELLIPSE, {5, 5});
    auto r = cvView(rect), e = cvView(ellipse);
    compare("erode3", size, [&](Mat &d) { erode(gray, d, rect); },
            [&](cv::Mat &d) { cv::erode(mono, d, r); });
    compare("dilate5", size, [&](Mat &d) { dilate(gray, d, ellipse); },
            [&](cv::Mat &d) { cv::dilate(mono, d, e); });
    compare("resize_half", size, [&](Mat &d) { resize(bgr, d, {w / 2, h / 2}); },
            [&](cv::Mat &d) { cv::resize(color, d, {w / 2, h / 2}); });
    compare("canny", size, [&](Mat &d) { canny(gray, d, 50, 150); },
            [&](cv::Mat &d) { cv::Canny(mono, d, 50, 150); });
    compare("pyr_down", size, [&](Mat &d) { pyrDown(gray, d); },
            [&](cv::Mat &d) { cv::pyrDown(mono, d); });

    // 双方均在每次调用时申请输出，单独报告返回值路径。
    measure("blur5_new", size, "mycv", [&] { blur(gray, {5, 5}); });
    measure("blur5_new", size, "opencv", [&] {
        cv::Mat tmp;
        cv::blur(mono, tmp, {5, 5});
    });
}

// 单独测行内核的调用方。奇数宽度用错位的非连续视图，边界按视图本身处理。
void backends(Size size) {
    int w = size.width, h = size.height;
    int offset = w % 2, stride = w + (offset ? 5 : 0);
    auto bgr = makeRandomBGR(h, stride, 317).colRange(offset, offset + w);
    auto color = cvView(bgr);
    compare("gray", size, [&](Mat &d) { cvtColor(bgr, d, COLOR_BGR2GRAY); },
            [&](cv::Mat &d) { cv::cvtColor(color, d, cv::COLOR_BGR2GRAY); });

    auto gray = Mat(h, stride, U8C1).colRange(offset, offset + w);
    cvtColor(bgr, gray, COLOR_BGR2GRAY);
    auto mono = cvView(gray);
    Mat dx, dy, small;
    cv::Mat rx, ry;
    auto gradient = [&] { spatialGradient(gray, dx, dy); };
    auto reference = [&] { cv::spatialGradient(mono, rx, ry); };
    gradient();
    reference();
    require(maxDiff(dx, rx) == 0 && maxDiff(dy, ry) == 0, "spatialGradient");
    measure("gradient", size, "mycv", gradient);
    measure("gradient", size, "opencv", reference);
    auto derivative = [&](const char *name, int dx, int depth) {
        compare(name, size, [&](Mat &d) { sobel(gray, d, dx, 1 - dx, 3, depth); },
                [&](cv::Mat &d) { cv::Sobel(mono, d, depth, dx, 1 - dx); });
    };
    derivative("sobel", 1, DEPTH_8U); // 沿用原有横向 8U 项名
    derivative("sobel_y_8u", 0, DEPTH_8U);
    derivative("sobel_x_16s", 1, DEPTH_16S);
    derivative("sobel_y_16s", 0, DEPTH_16S);
    derivative("sobel_x_32f", 1, DEPTH_32F);
    derivative("sobel_y_32f", 0, DEPTH_32F);
    derivative("sobel_x_64f", 1, DEPTH_64F);
    derivative("sobel_y_64f", 0, DEPTH_64F);
    Workspace work;
    auto fused = [&] { pyrDownGray(bgr, small, work); };
    fused();
    require(norm(small, pyrDown(gray), NORM_INF) == 0, "pyrDownGray");
    measure("fused_gray_down", size, "mycv", fused);
}

void orbCases() {
    Size size{1280, 720};
    auto gray = cvtColor(makeRandomBGR(size.height, size.width, 317), COLOR_BGR2GRAY);
    measure("fast", size, "mycv", [&] { fast(gray, 20); });
    auto run = [&](const char *name, const Mat &src, int limit, int levels) {
        auto features = orb(src, limit, 1.2, levels);
        require(features.points.size() <= size_t(limit) &&
                    features.descriptors.rows == int(features.points.size()), name);
        measure(name, size, "mycv", [&] { orb(src, limit, 1.2, levels); });
    };
    run("orb_single", gray, 100, 1);
    run("orb", gray, 500, 8);
    run("orb_smooth", gaussianBlur(gray, {5, 5}, 1.2), 500, 8);
    gray.setTo(0);
    run("orb_blank", gray, 500, 8);
}

void cannyCases() {
    for (Size size : {Size{640, 480}, Size{1280, 720}, Size{1920, 1080}}) {
        auto gray = cvtColor(makeRandomBGR(size.height, size.width, 317), COLOR_BGR2GRAY);
        auto run = [&](const char *name, const Mat &src, int low, int high, bool l2 = false) {
            auto ref = cvView(src);
            compare(name, size, [&](Mat &d) { canny(src, d, low, high, l2); },
                    [&](cv::Mat &d) { cv::Canny(ref, d, low, high, 3, l2); });
        };
        run("noise", gray, 50, 150);
        run("mixed_l2", gray, 40, 400, true);
        run("strong_only", gray, 50, 50);
        run("smooth", gaussianBlur(gray, {5, 5}, 1.2), 50, 150);
        gray.setTo(0);
        run("blank", gray, 50, 150);
    }
}

void medianCases() {
    for (Size size : {Size{1280, 720}, Size{7, 719}}) {
        int w = size.width;
        auto parent = makeRandomBGR(size.height, w + 5, 317);
        auto gray = cvtColor(parent, COLOR_BGR2GRAY);
        for (auto src : {gray.colRange(1, w + 1), parent.colRange(1, w + 1)}) {
            auto ref = cvView(src);
            for (int k : {3, 5, 15}) {
                auto name = std::string(src.type == U8C1 ? "gray" : "bgr") + "_median" +
                            std::to_string(k);
                compare(name, size, [&](Mat &d) { medianBlur(src, d, k); },
                        [&](cv::Mat &d) { cv::medianBlur(ref, d, k); });
            }
        }
    }
}

void fusion(Size size) {
    auto src = makeRandomBGR(size.height, size.width, 317);
    Mat gray, dst;
    Workspace workspace;
    auto separate = [&] {
        cvtColor(src, gray, COLOR_BGR2GRAY);
        pyrDown(gray, dst);
    };
    separate();
    require(norm(dst, pyrDownGray(src), NORM_INF) == 0, "pyrDownGray");
    measure("gray_then_down", size, "mycv", separate);
    gray.release();
    measure("fused_local", size, "mycv", [&] { pyrDownGray(src, dst); });
    measure("fused_gray_down", size, "mycv", [&] { pyrDownGray(src, dst, workspace); });
    std::vector<std::byte> storage(workspace.peakBytes() + alignof(int) - 1);
    Workspace fixed(storage.data(), storage.size());
    measure("fused_fixed", size, "mycv", [&] { pyrDownGray(src, dst, fixed); });
    std::fprintf(stderr, "%dx%d workspace %zu bytes\n", size.width, size.height,
                 workspace.reservedBytes());
}

void tracking(Size size, bool measureReuse = false) {
    int w = size.width, h = size.height;
    auto texture = gaussianBlur(makeRandomBGR(h, w + 3, 317), {5, 5}, 1.2);
    auto a = texture.colRange(0, w), b = texture.colRange(3, w + 3);
    auto left = cvtColor(a, COLOR_BGR2GRAY), right = cvtColor(b, COLOR_BGR2GRAY);
    auto detect = [&] { return goodFeaturesToTrack(left, 180, .01, 10); };
    auto points = detect();
    require(points.size() == 180, "corners");
    measure("corners", size, "mycv", detect);
    measure("pyramid", size, "mycv", [&] { buildOpticalFlowPyramid(left); });
    std::vector<Point2f> tracked;
    std::vector<uint8_t> status;
    std::vector<float> error;
    measure("lk_forward", size, "mycv", [&] {
        calcOpticalFlowPyrLK(left, right, points, tracked, status, error);
    });
    require(std::count(status.begin(), status.end(), 1) > 150, "lk_forward");
    Workspace work;
    LKCache cache;
    measure("lk_cached", size, "mycv", [&] {
        calcOpticalFlowPyrLK(left, right, points, tracked, status, error, work, cache);
    });
    {
        std::vector<uint8_t> pixels(cache.pixelBytes());
        cache.release();
        LKCache external(pixels.data(), pixels.size());
        measure("lk_external", size, "mycv", [&] {
            calcOpticalFlowPyrLK(left, right, points, tracked, status, error, work, external);
        });
    }
    work.release();
    auto motion = estimateGlobalMotion(left, right);
    require(!motion.empty() && std::abs(motion.at<double>(0, 2) + 3) < .25, "motion");
    measure("motion", size, "mycv", [&] { estimateGlobalMotion(left, right); });
    measure("warp", size, "mycv", [&] {
        warpAffine(a, motion, size, INTER_LINEAR, BORDER_REFLECT_101);
    });
    VideoStabilizer stabilizer;
    stabilizer.process(a);
    bool useB = true;
    measure("stabilize", size, "mycv", [&] {
        stabilizer.process(useB ? b : a);
        useB = !useB;
    });
    require(!stabilizer.correction().empty(), "stabilize");
    if (measureReuse) {
        stabilizer.reset();
        Mat output;
        stabilizer.process(a, output);
        useB = true;
        measure("stabilize_reuse", size, "mycv", [&] {
            stabilizer.process(useB ? b : a, output);
            useB = !useB;
        });
        require(!stabilizer.correction().empty(), "stabilize_reuse");
        stabilizer.reset();
        std::vector<uint8_t> pixels(VideoStabilizer::requiredPixelBytes(size));
        std::vector<std::byte> scratch(20 * w);
        Workspace fixed(scratch.data(), scratch.size());
        VideoStabilizer external(pixels.data(), pixels.size());
        external.process(a, output, fixed);
        useB = true;
        measure("stabilize_external", size, "mycv", [&] {
            external.process(useB ? b : a, output, fixed);
            useB = !useB;
        });
        require(!external.correction().empty(), "stabilize_external");
    }
}

void geometry() {
    auto scene = makeRandomBGR(240, 480, 71);
    auto a = scene.colRange(0, 336), b = scene.colRange(144, 480);
    auto gray = cvtColor(a, COLOR_BGR2GRAY);
    require(!orb(gray).points.empty(), "orb");
    measure("orb", {336, 240}, "mycv", [&] { orb(gray); });
    auto panorama = stitch(a, b);
    require(norm(scene, panorama, NORM_INF) == 0, "stitch");
    measure("stitch", {336, 240}, "mycv", [&] { stitch(a, b); });

    CameraModel camera{720, 705, 318, 241, -.13, .035, .001, -.002, .008};
    std::vector<Point3f> board;
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 9; ++x) board.push_back({float(x), float(y), 0});
    std::vector<std::vector<Point2f>> views;
    for (int i = 0; i < 10; ++i) {
        Vec3d r{.4 * std::sin(i), .45 * std::cos(i), .13 * std::sin(2 * i)};
        Vec3d t{-4 + std::cos(i), -2.5, 16.5 + std::sin(i)};
        views.push_back(projectPoints(board, r, t, camera));
    }
    Vec3d rotation, translation;
    measure("pnp54", {640, 480}, "mycv", [&] {
        require(solvePnP(board, views[0], camera, rotation, translation), "pnp54");
    });
    CalibrationResult result;
    measure("calibrate10", {640, 480}, "mycv", [&] {
        require(calibrateCamera(views, {640, 480}, {9, 6}, 1, result), "calibrate10");
    });
    require(result.rms < .001, "calibration residual");
}

void irregular() {
    Mat a(127, 65, F32C1, .25), b(65, 259, F32C1, 2);
    auto l = cvView(a), r = cvView(b);
    compare("gemm_k65", {259, 127}, [&](Mat &d) { gemm(a, b, d); },
            [&](cv::Mat &d) { cv::gemm(l, r, 1, cv::Mat(), 0, d); });
    auto roi = makeRandomBGR(723, 1285, 317).roi({2, 1, 1279, 719});
    auto src = cvView(roi);
    compare("resize_roi", {1279, 719}, [&](Mat &d) { resize(roi, d, {853, 479}); },
            [&](cv::Mat &d) { cv::resize(src, d, {853, 479}); }, 1);
}

void fileIO() {
    auto read = [](const char *name) {
        auto path = dataPath(name);
        measure(name, {32, 24}, "mycv", [&] { imread(path); });
    };
    read("test_color.ppm");
#ifdef MYCV_HAVE_JPEG
    read("test_color.jpg");
#endif
#ifdef MYCV_HAVE_FFMPEG
    namespace fs = std::filesystem;
    auto dir = fs::temp_directory_path() /
               ("mycv-bench-" + std::to_string(Clock::now().time_since_epoch().count()));
    require(fs::create_directory(dir), "temporary directory");
    auto path = (dir / "clip.mkv").string();
    auto frame = makeRandomBGR(240, 320, 71);
    measure("ffv1_write8", {320, 240}, "mycv", [&] {
        VideoWriter writer(path, 25, {320, 240});
        for (int i = 0; i < 8; ++i) require(writer.write(frame), "ffv1 write");
        require(writer.release(), "ffv1 release");
    });
    measure("ffv1_read8", {320, 240}, "mycv", [&] {
        VideoCapture reader(path);
        Mat decoded;
        for (int i = 0; i < 8; ++i) require(reader.read(decoded), "ffv1 read");
    });
    fs::remove(path);
    fs::remove(dir);
#endif
}
} // namespace

int main(int argc, char **argv) try {
    // 使用相同的请求线程数。底层 BLAS 另由运行环境限制。
    const char *setting = std::getenv("OMP_NUM_THREADS");
    std::string threads = setting ? setting : "";
    require(threads == "1" || threads == "4", "set OMP_NUM_THREADS=1 or 4");
    cv::setNumThreads(std::stoi(threads));
    std::printf("case,size,library,p50_ms,p95_ms");
    for (int i = 1; i <= samples; ++i) std::printf(",run%d_ms", i);
    std::puts("");
    if (argc > 1) {
        std::string mode = argv[1];
        if (argc == 2 && mode == "--orb") {
            orbCases();
            return 0;
        }
        if (argc == 2 && mode == "--canny") {
            cannyCases();
            return 0;
        }
        if (argc == 2 && mode == "--median") {
            medianCases();
            return 0;
        }
        if (argc == 2 && mode == "--corners") {
            cornerCases([](const char *name, const Mat &image, int limit, double distance) {
                auto detect = [&] { return goodFeaturesToTrack(image, limit, .01, distance); };
                require(detect().size() == (std::string(name) == "blank" ? 0 : size_t(limit)), name);
                measure(name, {image.cols, image.rows}, "mycv", detect);
            });
            return 0;
        }
        if (argc == 2 && mode == "--stabilizer") {
            tracking({1280, 720}, true);
            return 0;
        }
        require(argc == 2 && (mode == "--fusion" || mode == "--backends"),
                "expected --fusion, --backends, --orb, --canny, --median, --corners or --stabilizer");
        for (Size s : {Size{640, 480}, Size{1280, 720}, Size{1920, 1080}})
            (mode == "--fusion" ? fusion : backends)(s);
        if (mode == "--backends") backends({1279, 719});
        return 0;
    }
    for (int n : {64, 256, 512}) {
        Mat a(n, n, F32C1, 1), b(n, n, F32C1, .5);
        auto l = cvView(a), r = cvView(b);
        compare("gemm", {n, n}, [&](Mat &d) { gemm(a, b, d); },
                [&](cv::Mat &d) { cv::gemm(l, r, 1, cv::Mat(), 0, d); });
    }
    for (Size s : {Size{640, 480}, Size{1280, 720}, Size{1920, 1080}}) {
        images(s);
        tracking(s);
    }
    geometry();
    irregular();
    fileIO();
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
