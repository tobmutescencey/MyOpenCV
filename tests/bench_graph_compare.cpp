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
#include <string_view>

namespace {
using namespace mycv;
constexpr int width = 640, height = 480, samples = 400, warmup = 20;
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
    size_t calls = 0, extra = 0, firstCalls = 0, warmupCalls = 0;
    bool first = true;
#endif

    template <class F> void measure(int index, F run) {
#ifdef MYCV_COUNT_GRAPH_NEW
        const auto initial = allocation_counter::live.load();
        const auto start = allocation_counter::calls.load();
        allocation_counter::peak = initial;
        run();
        const auto n = allocation_counter::calls.load() - start;
        if (first) firstCalls = n;
        first = false;
        if (index < 0)
            warmupCalls += n;
        else
            calls += n;
        extra = std::max(extra, allocation_counter::peak.load() - initial);
#else
        if (index < 0) {
            run();
            return;
        }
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
        std::printf("first_new=%zu warmup_new=%zu measured_new=%zu new/frame=%.2f "
                    "extra_live_peak=%zu\n",
                    firstCalls, warmupCalls, calls, double(calls) / count, extra);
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
        Measurement m{name, 0};
        for (int i = -5; i < 40; ++i)
            m.measure(i, run);
        m.bufferBytes = size_t(out.cols) * size_t(out.rows) * elemSize(out.type);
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

enum Route { STEP, FRAME, STREAM, OPENCV, ALL };
constexpr const char *names[] = {"step", "frame", "stream", "opencv"};

template <bool gradient, size_t N>
int benchmark(const Mat &src, const std::array<GraphStep, N> &nodes, Route only) {
    constexpr auto imageBytes = (gradient ? 3 : 2) * pixels;
    const auto enabled = [&](Route route) { return only == ALL || only == route; };
    const auto kernel = getStructuringElement(MORPH_RECT, {3, 3});
    const ImageGraphPlan graph(Size{width, height}, nodes, {N - 1});
    const auto plan = graph.streamPlan();
    std::printf("case=%s input=%zu workspace=%zu waiting_rows=%zu warmup=%d samples=%d\n",
                gradient ? "gradient" : "chain", pixels * 3, plan.workspaceBytes,
                plan.waitingRows.back(), warmup, samples);
    std::vector<uint8_t> arena(enabled(FRAME) ? graph.layout().bytes() : 0);
    std::array<Mat, N> frame;
    Mat a, b, e, streamed, ref, temp, third;
    if (enabled(STEP)) {
        a.create(height, width, U8C1);
        b.create(height, width, U8C1);
        if (gradient) e.create(height, width, U8C1);
    }
    cv::Mat input(height, width, CV_8UC3, src.data, src.step);
    cv::Mat rect(3, 3, CV_8UC1, kernel.data, kernel.step), c, d, f;
    if (enabled(OPENCV)) {
        auto wrap = [](Mat &m) {
            m.create(height, width, U8C1);
            return cv::Mat(height, width, CV_8UC1, m.data, m.step);
        };
        c = wrap(ref);
        d = wrap(temp);
        if (gradient) f = wrap(third);
    }
    Measurement step{"step", imageBytes}, full{"frame", arena.size()},
        flow{"stream", plan.workspaceBytes + pixels}, opencv{"opencv", imageBytes};
    auto run = [&](ImageGraphStream<N> *stream) {
        // Equal warm-up and rotating order. Every route writes a full final image.
        for (int i = -warmup; i < samples; ++i) {
            for (int k = 0; k < 4; ++k) {
                const auto route = Route((i + warmup + k) % 4);
                if (!enabled(route)) continue;
                switch (route) {
                case STEP:
                    step.measure(i, [&] {
                        cvtColor(src, a, COLOR_BGR2GRAY);
                        gaussianBlur(a, b, {3, 3});
                        if constexpr (gradient) {
                            gaussianBlur(b, a, {3, 3});
                            erode(a, b, kernel);
                            dilate(a, e, kernel);
                            subtract(e, b, a);
                        } else {
                            threshold(b, a, 100, 255, THRESH_BINARY);
                            erode(a, b, kernel);
                            dilate(b, a, kernel);
                        }
                    });
                    break;
                case FRAME:
                    full.measure(i, [&] { frame = graph.run(src, arena.data(), arena.size()); });
                    break;
                case STREAM:
                    flow.measure(i, [&] {
                        stream->reset();
                        stream->pushRows(ConstImageView(src));
                        stream->finish();
                    });
                    break;
                case OPENCV:
                    opencv.measure(i, [&] {
                        cv::cvtColor(input, c, cv::COLOR_BGR2GRAY);
                        cv::GaussianBlur(c, d, {3, 3}, 0);
                        if constexpr (gradient) {
                            cv::GaussianBlur(d, c, {3, 3}, 0);
                            cv::erode(c, d, rect);
                            cv::dilate(c, f, rect);
                            cv::subtract(f, d, c);
                        } else {
                            cv::threshold(d, c, 100, 255, cv::THRESH_BINARY);
                            cv::erode(c, d, rect);
                            cv::dilate(d, c, rect);
                        }
                    });
                    break;
                case ALL:
                    break;
                }
            }
        }
    };
    if (enabled(STREAM)) {
        std::vector<uint8_t> rows(plan.workspaceBytes);
        Workspace workspace(rows.data(), rows.size());
        streamed.create(height, width, U8C1);
        auto stream = graph.makeGraphStream(workspace, store, &streamed);
        run(&stream);
        std::printf("workspace_peak=%zu\n", workspace.peakBytes());
    } else {
        run(nullptr);
    }
    if (enabled(OPENCV) &&
        (c.data != ref.data || d.data != temp.data || (gradient && f.data != third.data)))
        return 2;
    if (only != ALL) {
        Measurement *results[] = {&step, &full, &flow, &opencv};
        results[only]->print(false);
        return 0;
    }
    step.compare(a, ref);
    full.compare(frame.back(), ref);
    flow.compare(streamed, ref);
    step.print();
    full.print();
    flow.print();
    opencv.print(false);
    return step.different || full.different || flow.different;
}
} // namespace

int main(int argc, char **argv) {
    cv::setNumThreads(1);
    using S = GraphStep;
    const auto src = makeRandomBGR(height, width, 100);
    if (argc == 2 && std::strcmp(argv[1], "--filters") == 0) return filters(src);
    const auto kernel = getStructuringElement(MORPH_RECT, {3, 3});
    if (argc == 2 && std::strcmp(argv[1], "--operators") == 0) {
        Mat a(height, width, U8C1), b(height, width, U8C1);
        Measurement gray{"gray", pixels}, smooth{"gaussian3", pixels}, binary{"binary", pixels},
            minimum{"erode3", pixels}, maximum{"dilate3", pixels};
        for (int i = -warmup; i < samples; ++i) {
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

    Route only = ALL;
    const bool gradient = argc > 1 && std::string_view(argv[1]) == "--gradient";
    const int next = gradient ? 2 : 1;
    if (argc != next) {
        if (argc != next + 2 || std::string_view(argv[next]) != "--only") return 2;
        for (int i = 0; i < ALL; ++i)
            if (std::string_view(argv[next + 1]) == names[i]) only = Route(i);
        if (only == ALL) return 2;
    }
    if (gradient) {
        const std::array nodes{S::gray(),    S::gaussian3(0), S::gaussian3(1),
                               S::erode3(2), S::dilate3(2),   S::subtract(4, 3)};
        return benchmark<true>(src, nodes, only);
    }
    const std::array nodes{S::gray(), S::gaussian3(0), S::binary(1, 100), S::erode3(2),
                           S::dilate3(3)};
    return benchmark<false>(src, nodes, only);
}
