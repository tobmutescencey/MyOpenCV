#include "test_utils.hpp"
#include <mycv/mycv.hpp>

using namespace mycv;

int main() {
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
    budget(192 + 40 * 95, [&](Workspace &w) {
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
