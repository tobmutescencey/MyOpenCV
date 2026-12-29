#include "test_utils.hpp"
#include <mycv/mycv.hpp>

using namespace mycv;

static Mat shift(double x, double y) {
    Mat h = Mat::eye(3, 3, F64C1);
    h.at<double>(0, 2) = x;
    h.at<double>(1, 2) = y;
    return h;
}

int main() {
    auto original = makeRandomBGR(240, 480, 71);
    auto left = original.roi({0, 0, 336, 240});
    auto right = original.roi({144, 0, 336, 240});
    for (bool reverse : {false, true}) {
        auto result = reverse ? stitch(right, left) : stitch(left, right);
        CHECK(result.rows == 240 && result.cols == 480 && result.type == U8C3);
        if (result.rows == 240 && result.cols == 480)
            CHECK(norm(result, original, NORM_INF) == 0);
    }
    auto gray = cvtColor(original, COLOR_BGR2GRAY);
    auto top = gray.roi({0, 0, 480, 180}), bottom = gray.roi({0, 60, 480, 180});
    auto vertical = stitch(bottom, top);
    CHECK(vertical.rows == gray.rows && vertical.cols == gray.cols);
    if (vertical.rows == gray.rows && vertical.cols == gray.cols)
        CHECK(norm(vertical, gray, NORM_INF) == 0);

    // 已知轻度透视变换，检查自动配准后的画布范围和公共区域亮度误差。
    auto texture = blur(gray, {3, 3});
    auto h = shift(52, 12);
    h.at<double>(0, 1) = .04;
    h.at<double>(2, 0) = .00015;
    auto view = warpPerspective(texture, h, {400, 200}, INTER_LINEAR | WARP_INVERSE_MAP);
    auto aligned = stitch(texture, view);
    CHECK(aligned.cols == texture.cols && aligned.rows == texture.rows);
    if (aligned.cols == texture.cols && aligned.rows == texture.rows)
        CHECK(norm(aligned, texture, NORM_L1) / (texture.cols * texture.rows) < 4);
    CHECK(stitch(left, makeRandomBGR(240, 336, 23)).empty());

    Mat black = Mat::zeros(9, 8, U8C1), white(9, 8, U8C1, Scalar(200));
    auto blend = stitch(black, white, shift(4, 0).convertTo(DEPTH_32F));
    CHECK(blend.rows == 9 && blend.cols == 12);
    auto row = blend.ptr(4);
    CHECK(row[3] == 0 && row[4] == 25 && row[5] == 75);
    CHECK(row[6] == 125 && row[7] == 175 && row[8] == 200);
    auto diagonal = stitch(white, white, shift(-2, -3));
    CHECK(diagonal.cols == 10 && diagonal.rows == 12);
    CHECK(diagonal.ptr(0)[0] == 200 && diagonal.ptr(0)[9] == 0);
    CHECK(diagonal.ptr(11)[0] == 0 && diagonal.ptr(11)[9] == 200);

    auto perspective = shift(0, 0);
    perspective.at<double>(2, 0) = 0.05;
    auto warped = stitch(black, white, perspective);
    CHECK(warped.ptr(4)[0] == 100 && warped.ptr(4)[7] == 0);
    perspective.at<double>(2, 0) = -0.2;
    CHECK(stitch(black, white, perspective).empty());
    CHECK(stitch(black, white, shift(1e15, 0)).empty());
    CHECK(stitch(black, white, Mat::zeros(3, 3, F64C1)).empty());
    CHECK(stitch(black, white).empty());
    CHECK(stitch(Mat::zeros(160, 160, U8C1), gray).empty());
    CHECK_THROWS(stitch(Mat(), gray));
    CHECK_THROWS(stitch(original, gray));
    CHECK_THROWS(stitch(left, right, Mat::eye(2, 2, F64C1)));
    return testResult("test_stitch");
}
