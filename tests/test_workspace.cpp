#include "test_utils.hpp"
#include <mycv/mycv.hpp>

using namespace mycv;

static void checkScopes() {
    alignas(64) std::byte storage[128];
    Workspace ws(storage, sizeof storage), dynamic;
    CHECK(throwsAs<std::logic_error>([&] { Workspace::Scope invalid(dynamic); }));
    {
        Workspace::Scope outer(ws);
        CHECK(outer.allocate(1) == storage);
        CHECK(throwsAs<std::invalid_argument>([&] { outer.allocate(1, 3); }));
        CHECK(throwsAs<std::bad_alloc>([&] {
            Workspace::Scope inner(ws);
            CHECK(throwsAs<std::logic_error>([&] { outer.allocate(1); }));
            CHECK(inner.allocate(64, 64) == storage + 64);
            inner.allocate(1);
        }));
        CHECK(ws.usedBytes() == 1 && ws.peakBytes() == 128);
        CHECK(outer.allocate(127, 1) == storage + 1);
    }
    CHECK(ws.usedBytes() == 0 && ws.allocations() == 0);
}

static void checkExternalOutput() {
    for (int width : {1, 2, 3, 4, 17, 640}) {
        const auto src = makeRandomBGR(9, width, width);
        const auto req = pyrDownGrayMemory({width, src.rows});
        auto expected = pyrDown(cvtColor(src, COLOR_BGR2GRAY));
        const size_t stride = expected.cols + 7;
        std::vector<uint8_t> pixels(stride * expected.rows, 0xa5);
        auto dst = Mat::wrap(expected.rows, expected.cols, U8C1, pixels.data(), pixels.size(),
                             stride);
        std::vector<int> storage((req.workspaceBytes + sizeof(int) - 1) / sizeof(int));
        Workspace ws(storage.data(), req.workspaceBytes);
        {
            Workspace::Scope scope(ws);
            CHECK(throwsAs<std::logic_error>([&] { pyrDownGray(src, dst, ws); }));
        }
        pyrDownGray(src, dst, ws);
        CHECK(ws.peakBytes() == req.workspaceBytes && ws.usedBytes() == 0);
        CHECK(req.outputBytes == size_t(expected.rows) * expected.cols);
        CHECK(dst.data == pixels.data() && norm(dst, expected, NORM_INF) == 0);
        for (int y = 0; y < expected.rows; ++y)
            for (size_t x = expected.cols; x < stride; ++x)
                CHECK(pixels[y * stride + x] == 0xa5);
    }
}

static void checkImageBudgets() {
    CHECK_THROWS(blurMemory({2, 2}, F32C1, {3, 3}));
    CHECK_THROWS(blurMemory({2, 2}, U8C1, {2, 3}));
    CHECK_THROWS(blurMemory({2, 2}, U8C1, {3, 3}, BORDER_CONSTANT));
    CHECK_THROWS(resizeMemory({2, 2}, U8C1, {1, 1}, INTER_NEAREST));
    CHECK_THROWS(resizeMemory({2, 2}, U8C3, {0, 1}));
    CHECK_THROWS(blurMemory({2147483647, 1}, U8C1, {1, 2147483647}));

    auto verify = [](MemoryRequirement req, const Mat &expected, auto run) {
        const size_t row = size_t(expected.cols) * channels(expected.type);
        CHECK(req.bound == MemoryBound::Exact && req.persistentBytes == 0);
        CHECK(req.outputBytes == row * expected.rows);
        const size_t stride = row + 5;
        std::vector<uint8_t> output(stride * expected.rows, 0x5a);
        auto dst = Mat::wrap(expected.rows, expected.cols, expected.type, output.data(),
                             output.size(), stride);
        alignas(std::max_align_t) std::byte storage[4096];
        CHECK(req.workspaceBytes <= sizeof storage);
        if (req.workspaceBytes > sizeof storage) return;
        if (req.workspaceBytes) {
            Workspace small(storage, req.workspaceBytes - 1);
            CHECK(throwsAs<std::bad_alloc>([&] { run(dst, small); }));
            CHECK(small.usedBytes() == 0 && small.allocations() == 0);
        }
        Workspace ws(req.workspaceBytes ? storage : nullptr, req.workspaceBytes);
        for (int i = 0; i < 2; ++i) {
            run(dst, ws);
            CHECK(ws.peakBytes() == req.workspaceBytes && ws.usedBytes() == 0);
            CHECK(ws.allocations() == 0 && dst.data == output.data());
            CHECK(norm(dst, expected, NORM_INF) == 0);
            for (int y = 0; y < dst.rows; ++y)
                for (size_t x = row; x < stride; ++x)
                    CHECK(output[y * stride + x] == 0x5a);
        }
    };
    auto color = makeRandomBGR(14, 20, 68);
    for (auto image : {color, cvtColor(color, COLOR_BGR2GRAY)}) {
        auto src = image.roi({1, 1, 18, 12});
        const Size size{src.cols, src.rows};
        for (Size kernel : {Size{1, 1}, Size{5, 3}, Size{3, 15}}) {
            auto req = blurMemory(size, src.type, kernel);
            verify(req, blur(src, kernel),
                   [&](Mat &dst, Workspace &ws) { blur(src, dst, kernel, ws); });
        }
        for (Size target : {Size{9, 6}, Size{9, 7}, Size{25, 16}}) {
            auto req = resizeMemory(size, src.type, target);
            CHECK((req.workspaceBytes == 0) == (target.height == 6));
            verify(req, resize(src, target),
                   [&](Mat &dst, Workspace &ws) { resize(src, dst, target, ws); });
        }
    }
    // 用单像素输入触发 64 位累加，横向大核不增加缓存行数。
    Mat pixel = Mat::zeros(1, 1, U8C1);
    pixel.ptr(0)[0] = 255;
    const Size wide{8388609, 1};
    auto req = blurMemory({1, 1}, U8C1, wide);
    CHECK(req.alignment == alignof(int64_t) && req.workspaceBytes == 24);
    verify(req, pixel, [&](Mat &dst, Workspace &ws) { blur(pixel, dst, wide, ws); });
}

int main() {
    checkImageBudgets();
    checkScopes();
    checkExternalOutput();
    Workspace pool;
    auto src = makeRandomBGR(127, 193, 19).roi({1, 2, 189, 123});
    auto gray = cvtColor(src, COLOR_BGR2GRAY);
    auto filtered = blur(src, {5, 3});
    auto scaled = resize(src, {97, 65});
    Mat a, b;
    std::vector<Point2f> points{{45, 56}}, next;
    std::vector<float> error;
    std::vector<uint8_t> status;
    auto run = [&](Workspace &pool) {
        blur(src, a, {5, 3}, pool);
        resize(src, b, {97, 65}, pool);
        calcOpticalFlowPyrLK(gray, gray, points, next, status, error, pool);
        CHECK(status[0] && error[0] == 0);
        CHECK(norm(a, filtered, NORM_INF) == 0);
        CHECK(norm(b, scaled, NORM_INF) == 0);
    };
    run(pool);
    auto count = pool.allocations();
    CHECK(count > 0);
    run(pool);
    CHECK(pool.allocations() == count);
    Workspace copy = pool;
    CHECK(copy.reservedBytes() == 0);
    pool.release();
    CHECK(pool.reservedBytes() == 0 && pool.allocations() == 0);
    CHECK(norm(a, filtered, NORM_INF) == 0);
    blur(a, a, {3, 3}, pool);
    CHECK(norm(a, blur(filtered, {3, 3}), NORM_INF) == 0);
    alignas(std::max_align_t) std::byte storage[80 * 189 + 5]{};
    auto budget = [&](size_t bytes, auto op) {
        Workspace exact(storage, bytes);
        op(exact);
        op(exact);
        CHECK(exact.peakBytes() == bytes && exact.allocations() == 0);
        Workspace small(storage, bytes - 1);
        CHECK(throwsAs<std::bad_alloc>([&] { op(small); }));
        CHECK(small.allocations() == 0);
        // 在多次申请中途失败后，立即用同一空间执行较小的操作。
        resize(src, b, {49, 33}, small);
        CHECK(norm(b, resize(src, {49, 33}), NORM_INF) == 0);
    };
    budget(32 * 189, [&](Workspace &w) {
        blur(gray, a, {5, 5}, w);
        CHECK(norm(a, blur(gray, {5, 5}), NORM_INF) == 0);
    });
    budget(80 * 189, [&](Workspace &w) {
        blur(src, a, {5, 5}, w);
        CHECK(norm(a, blur(src, {5, 5}), NORM_INF) == 0);
    });
    budget(8 * (97 + 65), [&](Workspace &w) {
        resize(src, b, {97, 65}, w);
        CHECK(norm(b, scaled, NORM_INF) == 0);
    });
    CHECK_THROWS(pyrDownGrayMemory({0, 1}));
    const auto req = pyrDownGrayMemory({src.cols, src.rows});
    CHECK(req.bound == MemoryBound::Exact && req.workspaceBytes == 192 + 40 * 95);
    CHECK(req.outputBytes == 95 * 62 && req.alignment == alignof(int));
    CHECK(pyrDownGrayMemory({src.cols, 1}).workspaceBytes == req.workspaceBytes);
    budget(req.workspaceBytes, [&](Workspace &w) {
        pyrDownGray(src, a, w);
        CHECK(norm(a, pyrDownGray(src), NORM_INF) == 0);
    });
    budget(7408, [&](Workspace &w) {
        calcOpticalFlowPyrLK(gray, gray, points, next, status, error, w);
        CHECK(status[0] && error[0] == 0 && next[0].x == 45 && next[0].y == 56);
    });

    Workspace zero(nullptr, 0);
    CHECK(throwsAs<std::invalid_argument>([] { Workspace invalid(nullptr, 1); }));
    CHECK(throwsAs<std::bad_alloc>([&] { blur(src, a, {5, 5}, zero); }));
    resize(src.roi({0, 0, 188, 122}), b, {94, 61}, zero);
    CHECK(zero.peakBytes() == 0 && zero.isFixed());

    constexpr size_t capacity = 80 * 189 + 3;
    storage[0] = storage[capacity + 1] = std::byte{42};
    Workspace fixed(storage + 1, capacity);
    blur(src, a, {5, 5}, fixed);
    CHECK(fixed.peakBytes() == capacity);
    CHECK(storage[0] == std::byte{42} && storage[capacity + 1] == std::byte{42});
    fixed.release();
    CHECK(fixed.peakBytes() == 0 && fixed.reservedBytes() == capacity);
    run(fixed);
    Workspace independent = fixed;
    CHECK(!independent.isFixed() && independent.peakBytes() == 0);
    fixed = pool;
    CHECK(fixed.isFixed() && fixed.peakBytes() == 0);
    run(fixed);
    pool = fixed;
    CHECK(!pool.isFixed() && pool.reservedBytes() == 0);
    run(pool);
    CHECK(pool.peakBytes() == 56 * 189);
    return testResult("workspace");
}
