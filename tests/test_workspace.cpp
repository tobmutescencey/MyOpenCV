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
    auto run = [&] {
        blur(src, a, {5, 3}, pool);
        resize(src, b, {97, 65}, pool);
        calcOpticalFlowPyrLK(gray, gray, points, next, status, error, pool);
        CHECK(status[0] && error[0] == 0);
        CHECK(norm(a, filtered, NORM_INF) == 0);
        CHECK(norm(b, scaled, NORM_INF) == 0);
    };
    run();
    auto count = pool.allocations();
    CHECK(count > 0);
    run();
    CHECK(pool.allocations() == count);
    Workspace copy = pool;
    CHECK(copy.reservedBytes() == 0);
    pool.release();
    CHECK(pool.reservedBytes() == 0 && pool.allocations() == 0);
    CHECK(norm(a, filtered, NORM_INF) == 0);
    blur(a, a, {3, 3}, pool);
    CHECK(norm(a, blur(filtered, {3, 3}), NORM_INF) == 0);
    return testResult("workspace");
}
