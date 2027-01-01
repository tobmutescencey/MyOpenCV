#include <cstdio>
#include <mycv/core/buffer_schedule.hpp>
#include <mycv/imgproc/filter.hpp>
#include <mycv/imgproc/thresh.hpp>
#include <mycv/video/tracking.hpp>

int main() {
    using namespace mycv;
    enum Buffer { DownWork, BlurWork, Gray, Smooth, SmoothMask, RawMask, Count };
    constexpr Size size{128, 72}, half{64, 36}, kernel{5, 5};
    const auto down = pyrDownGrayMemory(size);
    const auto blurReq = blurMemory(half, U8C1, kernel);
    BufferSchedule<Count> schedule;
    schedule.step({}, {BufferWrite::scratch(DownWork, down), {Gray, down.outputBytes}});
    schedule.step({Gray}, {BufferWrite::scratch(BlurWork, blurReq), {Smooth, blurReq.outputBytes}});
    schedule.step({Smooth}, {{SmoothMask, blurReq.outputBytes}});
    schedule.step({Gray}, {{RawMask, down.outputBytes}});
    const auto plan = schedule.compile({SmoothMask, RawMask});

    const char *names[] = {"down work", "blur work", "gray", "smooth", "smooth mask", "raw mask"};
    size_t separate = 0;
    for (size_t i = 0; i < Count; ++i) {
        const auto b = plan.lifetime(i);
        separate += b.bytes;
        std::printf("%-12s [%zu,%zu) %zu B at %zu\n", names[i], b.begin, b.end, b.bytes,
                    plan.offset(i));
    }
    std::printf("separate %zu B, planned %zu B\n", separate, plan.bytes());

    alignas(64) static std::byte arena[8192];
    if (plan.bytes() > sizeof arena) return 1;
    auto image = [&](Buffer id) {
        return Mat::wrap(half.height, half.width, U8C1, plan.address(id, arena, sizeof arena),
                         plan.lifetime(id).bytes);
    };
    Mat src(size.height, size.width, U8C3);
    for (int y = 0; y < src.rows; ++y)
        for (int x = 0; x < 3 * src.cols; ++x)
            src.ptr(y)[x] = uint8_t(37 * x + 13 * y + x * y);

    auto gray = image(Gray);
    {
        auto work = plan.workspace(DownWork, arena, sizeof arena);
        pyrDownGray(src, gray, work);
    }
    auto smoothMask = image(SmoothMask);
    {
        auto smooth = image(Smooth);
        {
            auto work = plan.workspace(BlurWork, arena, sizeof arena);
            blur(gray, smooth, kernel, work);
        }
        threshold(smooth, smoothMask, 127, 255, THRESH_BINARY);
    }
    auto rawMask = image(RawMask);
    threshold(gray, rawMask, 127, 255, THRESH_BINARY);

    // 使用独立分配的参考图验证两个分支，参考路径不计入计划。
    auto ref = pyrDownGray(src);
    auto filtered = blur(ref, kernel);
    for (int y = 0; y < half.height; ++y)
        for (int x = 0; x < half.width; ++x)
            if (rawMask.ptr(y)[x] != (ref.ptr(y)[x] > 127 ? 255 : 0) ||
                smoothMask.ptr(y)[x] != (filtered.ptr(y)[x] > 127 ? 255 : 0))
                return 1;
    return 0;
}
