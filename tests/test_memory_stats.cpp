#include <mycv/video/stabilizer.hpp>
#include "../src/core/memory_stats.hpp"
#include "test_utils.hpp"
#include "corner_cases.hpp"
#include <string_view>
#include <mycv/imgproc/corners.hpp>
#include <mycv/imgproc/filter.hpp>

// 分开计量帧间保留的像素、输出和单次调用峰值，排除输入纹理的生成过程。
static void frameMemory(bool reuse) {
    using namespace mycv;
    auto texture = gaussianBlur(makeRandomBGR(720, 1283, 317), {5, 5}, 1.2);
    auto a = texture.colRange(0, 1280), b = texture.colRange(3, 1283);
    const auto input = detail::bufferStats().liveBytes;
    VideoStabilizer stabilizer;
    Mat output;
    std::puts("case,input_bytes,state_before,output_before,peak_bytes,state_after,output_after,"
              "workspace_after,mat_allocations");
    auto measure = [&](const char *name, const Mat &frame) {
        auto before = detail::bufferStats();
        size_t oldOutput = output.step * output.rows;
        detail::resetBufferPeak();
        if (reuse) {
            auto address = output.data;
            stabilizer.process(frame, output);
            if (oldOutput) CHECK(output.data == address);
        } else {
            output = stabilizer.process(frame);
        }
        auto after = detail::bufferStats();
        size_t newOutput = output.step * output.rows;
        std::printf("%s,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n", name, input,
                    before.liveBytes - input - oldOutput, oldOutput, after.peakBytes,
                    after.liveBytes - input - newOutput, newOutput,
                    stabilizer.workspace().reservedBytes(), after.allocations - before.allocations);
        CHECK(after.peakBytes >= before.liveBytes && after.peakBytes >= after.liveBytes);
        return after.peakBytes - before.liveBytes;
    };
    measure("first", a);
    output.release();
    measure("second", b);
    output.release();
    measure("steady", a);
    auto tracking = measure(reuse ? "reuse" : "replace", b);
    CHECK(!stabilizer.correction().empty());
    texture.setTo(0);
    auto cut = measure("cut", a);
    CHECK(stabilizer.correction().empty());
    auto blank = measure("blank", b);
    CHECK(stabilizer.correction().empty());
    if (reuse) {
        // 成功时只需半宽三行。切镜回退到原图。空白帧还要补建上一帧的低分辨率层。
        CHECK(tracking <= 3 * 640 * sizeof(float));
        CHECK(cut <= 3 * 1280 * sizeof(float));
        CHECK(blank <= 640 * 360 + 320 * 180 + 160 * 90 + 3 * 1280 * sizeof(float));
    }
}

int main() {
    using namespace mycv;
    auto before = detail::bufferStats();
    {
        Mat image(10, 20, U8C3, 0);
        auto view = image.colRange(0, 10);
        image.release();
        auto shared = detail::bufferStats();
        CHECK(shared.allocations == before.allocations + 1);
        CHECK(shared.liveBytes == before.liveBytes + 600);
        Mat dst;
        blur(view, dst, {3, 3});
        blur(view, dst, {3, 3});
        auto after = detail::bufferStats();
        CHECK(after.allocations == shared.allocations + 1);
        CHECK(after.liveBytes == before.liveBytes + 900);
        CHECK(after.peakBytes >= after.liveBytes);
    }
    CHECK(detail::bufferStats().liveBytes == before.liveBytes);
    {
        auto texture = gaussianBlur(makeRandomBGR(720, 1283, 317), {5, 5}, 1.2);
        auto a = texture.colRange(0, 1280), b = texture.colRange(3, 1283);
        VideoStabilizer stabilizer;
        stabilizer.process(a);
        stabilizer.process(b);
        auto count = stabilizer.workspace().allocations();
        auto warm = detail::bufferStats();
        for (int i = 0; i < 4; ++i)
            stabilizer.process(i % 2 ? b : a);
        auto stats = detail::bufferStats();
        CHECK(!stabilizer.correction().empty());
        CHECK(stats.liveBytes == warm.liveBytes);
        CHECK(stats.allocations - warm.allocations <= 4 * 20); // 原基线为每帧 32 次
        CHECK(stabilizer.workspace().allocations() == count);
        std::printf("Workspace: %zu allocations during warmup, %zu bytes reserved\n",
                    count, stabilizer.workspace().reservedBytes());
        stabilizer.reset();
        CHECK(stabilizer.workspace().reservedBytes() == 0);
        CHECK(detail::bufferStats().liveBytes == before.liveBytes + texture.step * texture.rows);
        std::printf("720p Mat buffers: %.2f allocations/frame, %zu live bytes, %zu peak bytes\n",
                    (stats.allocations - warm.allocations) / 4., stats.liveBytes, stats.peakBytes);
    }
    CHECK(detail::bufferStats().liveBytes == before.liveBytes);
    frameMemory(false);
    frameMemory(true);
    CHECK(detail::bufferStats().liveBytes == before.liveBytes);
    std::puts("case,size,limit,distance,selected,candidate_bytes,grid_bytes");
    cornerCases([](const char *name, const Mat &image, int limit, double distance) {
        auto points = goodFeaturesToTrack(image, limit, .01, distance);
        auto stats = detail::cornerStats();
        if (std::string_view(name) == "blank") {
            CHECK(points.empty() && !stats.candidateBytes && !stats.gridBytes);
        } else {
            CHECK(points.size() == size_t(limit));
            // 针对这两组尺寸做容量回归，允许标准库按不同倍率扩容。
            CHECK(stats.candidateBytes < size_t(image.rows) * image.cols * sizeof(float));
            CHECK(stats.gridBytes <= 320 * sizeof(size_t));
            if (std::string_view(name) == "dense")
                CHECK(stats.candidateBytes <= size_t(image.rows) * 48);
        }
        std::printf("%s,%dx%d,%d,%.1f,%zu,%zu,%zu\n", name, image.cols, image.rows, limit,
                    distance, points.size(), stats.candidateBytes, stats.gridBytes);
    });
    CHECK(detail::bufferStats().liveBytes == before.liveBytes);
    return testResult("memory_stats");
}
