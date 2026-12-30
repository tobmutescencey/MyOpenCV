#include "test_utils.hpp"
#include "../src/core/overlap.hpp"
#include "../src/geometry/ransac.hpp"
#include <mycv/imgproc/stitch.hpp>
#include <cmath>
#include <limits>
#include <mycv/mycv.hpp>
#ifdef __linux__
#include <sys/stat.h>
#include <sys/sysmacros.h>
#endif

using namespace mycv;

static void gradientViews() {
    Mat image(4, 1, U8C1);
    for (int i = 0; i < 4; ++i) image.ptr(i)[0] = 10 * i;
    Mat parent(6, 6, S16C1);
    auto dx = parent.roi({2, 2, 1, 4});
    auto dy = parent.diag().rowRange(0, 4);
    spatialGradient(image, dx, dy);
    CHECK(dx.at<int16_t>(0, 0) == 0);
    CHECK(dy.at<int16_t>(2, 0) == 80);
}

static void numericChecks() {
    Mat zero = Mat::zeros(1, 1, F64C1);
    Mat invalid(1, 1, F64C1, std::numeric_limits<double>::quiet_NaN());
    // 作为误差判据时，NaN 与 0 不应被报告为相等。
    CHECK(std::isnan(norm(invalid, zero, NORM_INF)));
    CHECK(std::isnan(norm(invalid, NORM_INF)));
    for (int type : {F32C1, F64C1}) {
        Mat tiny(1, 1, type, type == F32C1 ? 1e-38 : 1e-310);
        Mat x(1, 1, F64C1, 7);
        CHECK(!solve(tiny, Mat(1, 1, type, 10), x));
        CHECK(x.type == F64C1 && x.at<double>(0, 0) == 7);
    }
    Mat uniform(3, 3, U8C1, 123);
    CHECK_THROWS(gaussianBlur(uniform, {3, 3}, std::numeric_limits<double>::infinity()));
    uniform.ptr(1)[1] = 255;
    auto blurred = gaussianBlur(uniform, {3, 3}, 1e-200);
    CHECK(norm(blurred, uniform, NORM_INF) == 0);
}

int main() {
    Mat parent(6, 6, U8C1, 1);
    auto left = parent.colRange(0, 3), right = parent.colRange(3, 6);
    CHECK(detail::readable(left, right).data == left.data);
    CHECK(detail::readable(left, parent.col(2)).data != left.data);
    CHECK(detail::overlaps(parent.diag(), right));
    CHECK(!detail::overlaps(parent.diag(), parent.diag(1)));
    CHECK(!detail::overlaps(Mat(), Mat()));
    CHECK(detail::iterationLimit(4, 2, 2, .9, 100) == 13);
    CHECK(detail::iterationLimit(4, 2, 2, .9, 5) == 5);
    CHECK(!detail::betterConsensus(4, 1, 4, 1, 4));
    CHECK(detail::betterConsensus(4, .5, 4, 1, 4));
    gradientViews();
#ifdef __linux__
    // 只在确认为 Linux 的写满设备时运行，避免创建普通文件。
    struct stat device {};
    if (stat("/dev/full", &device) == 0 && S_ISCHR(device.st_mode) &&
        major(device.st_rdev) == 1 && minor(device.st_rdev) == 7) {
        CHECK_THROWS(imwrite("/dev/full", Mat::zeros(1, 1, U8C1)));
    } else {
        std::puts("SKIP /dev/full");
    }
#endif
    numericChecks();
    return testResult("audit");
}
