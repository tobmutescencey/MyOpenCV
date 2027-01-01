// Keep allocation instrumentation out of the latency executable.
#ifdef MYCV_COUNT_GRAPH_NEW
#include "allocation_counter.hpp"
#endif
#include "test_utils.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <mycv/mycv.hpp>
#include <opencv2/imgproc.hpp>

namespace {
using namespace mycv;
constexpr int width = 640, height = 480, samples = 400;
constexpr size_t pixels = width * height;

void store(size_t, int y, const uint8_t *row, size_t bytes, void *ctx) {
    std::memcpy(static_cast<Mat *>(ctx)->ptr(y), row, bytes);
}

struct Measurement {
    const char *name;
    size_t bufferBytes;
    std::array<double, samples> times{};
    int maxError = 0;
    size_t different = 0;
#ifdef MYCV_COUNT_GRAPH_NEW
    size_t calls = 0, extra = 0;
#endif

    template <class F> void measure(int index, F run) {
        if (index < 0) {
            run();
            return;
        }
#ifdef MYCV_COUNT_GRAPH_NEW
        const auto initial = allocation_counter::live.load();
        const auto start = allocation_counter::calls.load();
        allocation_counter::peak = initial;
        run();
        calls += allocation_counter::calls.load() - start;
        extra = std::max(extra, allocation_counter::peak.load() - initial);
#else
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        run();
        times[index] = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
#endif
    }

    void compare(const Mat &out, const Mat &ref) {
        for (int y = 0; y < height; ++y) {
            auto a = out.ptr(y), b = ref.ptr(y);
            for (int x = 0; x < width; ++x) {
                maxError = std::max(maxError, std::abs(int(a[x]) - b[x]));
                different += a[x] != b[x];
            }
        }
    }

    void print(bool compared = true, int count = samples) {
        std::printf("%s buffers=%zu ", name, bufferBytes);
        if (compared) std::printf("diff=%zu max_error=%d ", different, maxError);
#ifdef MYCV_COUNT_GRAPH_NEW
        std::printf("new/frame=%.2f extra_live_peak=%zu\n", double(calls) / count, extra);
#else
        std::sort(times.begin(), times.begin() + count);
        std::printf("P50=%.4f P95=%.4f P99=%.4f ms\n", times[count / 2 - 1],
                    times[count * 95 / 100 - 1], times[(count * 99 + 99) / 100 - 1]);
#endif
    }
};

int filters(const Mat &src) {
    // Keep the same image and reusable destinations for all isolated measurements.
    Mat gray, out, weights(1, 7, F32C1, Scalar(0.125));
    cvtColor(src, gray, COLOR_BGR2GRAY);
    const auto rect3 = getStructuringElement(MORPH_RECT, {3, 3});
    const auto rect5 = getStructuringElement(MORPH_RECT, {5, 5});
    const auto rect7 = getStructuringElement(MORPH_RECT, {7, 7});
    auto profile = [&](const char *name, auto run) {
        run();
        Measurement m{name, size_t(out.cols) * size_t(out.rows) * elemSize(out.type)};
        for (int i = -5; i < 40; ++i) m.measure(i, run);
        m.print(false, 40);
    };
    profile("gray", [&] { cvtColor(src, out, COLOR_BGR2GRAY); });
    profile("erode5-gray", [&] { erode(gray, out, rect5); });
    profile("dilate7-gray", [&] { dilate(gray, out, rect7); });
    profile("erode3-bgr", [&] { erode(src, out, rect3); });
    profile("dilate5-bgr", [&] { dilate(src, out, rect5); });
    profile("erode7-bgr", [&] { erode(src, out, rect7); });
    for (int k : {3, 5, 7}) {
        const char *name = k == 3 ? "gaussian3-bgr" : k == 5 ? "gaussian5-bgr" : "gaussian7-bgr";
        profile(name, [&] { gaussianBlur(src, out, {k, k}); });
    }
    profile("gaussian9-bgr", [&] { gaussianBlur(src, out, {9, 9}, 1.5); });
    profile("sep7-bgr", [&] { sepFilter2D(src, out, DEPTH_32F, weights, weights); });
    return 0;
}
} // namespace

int main(int argc, char **argv) {
    cv::setNumThreads(1);
    using S = GraphStep;
    const auto src = makeRandomBGR(height, width, 100);
    if (argc == 2 && std::strcmp(argv[1], "--filters") == 0) return filters(src);
    const auto kernel = getStructuringElement(MORPH_RECT, {3, 3});
    const ImageGraphPlan graph(Size{width, height},
                               std::array{S::gray(), S::gaussian3(0), S::binary(1, 100),
                                          S::erode3(2), S::dilate3(3)}, {4});
    std::vector<uint8_t> arena(graph.layout().bytes()), rows(graph.streamPlan().workspaceBytes);
    Workspace workspace(rows.data(), rows.size());
    Mat a(height, width, U8C1), b(height, width, U8C1), streamed(height, width, U8C1);
    auto stream = graph.makeGraphStream(workspace, store, &streamed);
    std::array<Mat, 5> frame;
    Mat ref(height, width, U8C1), temp(height, width, U8C1);
    cv::Mat input(height, width, CV_8UC3, src.data, src.step);
    cv::Mat c(height, width, CV_8UC1, ref.data), d(height, width, CV_8UC1, temp.data);
    cv::Mat rect(3, 3, CV_8UC1, kernel.data, kernel.step);
    Measurement step{"step", 2 * pixels}, full{"frame", arena.size()},
        flow{"stream", rows.size() + pixels}, opencv{"opencv", 2 * pixels};

    if (argc == 2 && std::strcmp(argv[1], "--operators") == 0) {
        Measurement gray{"gray", pixels}, smooth{"gaussian3", pixels}, binary{"binary", pixels},
            minimum{"erode3", pixels}, maximum{"dilate3", pixels};
        for (int i = -20; i < samples; ++i) {
            gray.measure(i, [&] { cvtColor(src, a, COLOR_BGR2GRAY); });
            smooth.measure(i, [&] { gaussianBlur(a, b, {3, 3}); });
            binary.measure(i, [&] { threshold(b, a, 100, 255, THRESH_BINARY); });
            minimum.measure(i, [&] { erode(a, b, kernel); });
            maximum.measure(i, [&] { dilate(b, a, kernel); });
        }
        for (auto *op : {&gray, &smooth, &binary, &minimum, &maximum})
            op->print(false);
        return 0;
    }
    if (argc != 1) return 2;

    // Rotate the first route each iteration. All routes materialize the complete final mask.
    for (int i = -20; i < samples; ++i) {
        for (int k = 0; k < 4; ++k) {
            switch ((i + 20 + k) % 4) {
            case 0:
                step.measure(i, [&] {
                    cvtColor(src, a, COLOR_BGR2GRAY);
                    gaussianBlur(a, b, {3, 3});
                    threshold(b, a, 100, 255, THRESH_BINARY);
                    erode(a, b, kernel);
                    dilate(b, a, kernel);
                });
                break;
            case 1:
                full.measure(i, [&] { frame = graph.run(src, arena.data(), arena.size()); });
                break;
            case 2:
                flow.measure(i, [&] {
                    stream.reset();
                    stream.pushRows(ConstImageView(src));
                    stream.finish();
                });
                break;
            case 3:
                opencv.measure(i, [&] {
                    cv::cvtColor(input, c, cv::COLOR_BGR2GRAY);
                    cv::GaussianBlur(c, d, {3, 3}, 0);
                    cv::threshold(d, c, 100, 255, cv::THRESH_BINARY);
                    cv::erode(c, d, rect);
                    cv::dilate(d, c, rect);
                });
            }
        }
    }
    if (c.data != ref.data || d.data != temp.data) return 2;
    step.compare(a, ref);
    full.compare(frame[4], ref);
    flow.compare(streamed, ref);
    step.print();
    full.print();
    flow.print();
    opencv.print();
    return step.different || full.different || flow.different;
}
