#include "test_utils.hpp"
#include <algorithm>
#include <mycv/mycv.hpp>
#include <type_traits>
#include <utility>

using namespace mycv;

static_assert(std::is_convertible_v<ImageView, ConstImageView>);
static_assert(!std::is_constructible_v<ImageView, ConstImageView>);
static_assert(!std::is_constructible_v<ImageView, const Mat &>);
static_assert(!std::is_constructible_v<ConstImageView, Mat &&>);
static_assert(!std::is_constructible_v<ImageView, Mat &&>);
static_assert(std::is_same_v<decltype(std::declval<ConstImageView>().roi({}).ptr(0)),
                             const uint8_t *>);
static_assert(std::is_trivially_copyable_v<ImageView>);

static void checkLayout() {
    const uint8_t pixels[19]{};
    auto src = ConstImageView::wrap(3, 3, U8C1, pixels, sizeof pixels, 8);
    CHECK(src.spanBytes() == sizeof pixels && !src.isContinuous());
    auto roi = src.roi({1, 1, 2, 2}).roi({1, 1, 1, 1});
    CHECK(roi.ptr(0) == pixels + 18 && roi.isContinuous() && roi.step == 8);
    CHECK_THROWS(src.ptr(-1));
    CHECK_THROWS(src.ptr(3));
    CHECK_THROWS(src.roi({2, 2, 2, 1}));
    CHECK_THROWS(src.roi({0, 0, 0, 1}));
    CHECK_THROWS(ConstImageView::wrap(3, 3, U8C1, pixels, 18, 8));
    CHECK_THROWS(ConstImageView::wrap(3, 3, U8C1, pixels, 19, 2));
    CHECK_THROWS(ConstImageView::wrap(3, 3, U8C1, pixels, 19, SIZE_MAX));
    CHECK_THROWS(ConstImageView::wrap(1, 1, U8C1, nullptr, 1));
    alignas(8) uint8_t buffer[24]{};
    CHECK_THROWS(ImageView::wrap(1, 1, F32C1, buffer + 1, 4));
    CHECK_THROWS(ImageView::wrap(2, 1, F32C1, buffer, 24, 5));
    auto writable = ImageView::wrap(2, 2, F32C1, buffer, 24, 12);
    CHECK(writable.rowBytes() == 8 && writable.spanBytes() == 20);
    CHECK(writable.roi({1, 1, 1, 1}).data == buffer + 16);
}

static void checkColor() {
    const auto input = makeRandomBGR(11, 41, 18);
    const auto owners = input.owner.use_count();
    ConstImageView src = ConstImageView(input).roi({1, 2, 37, 7});
    CHECK(input.owner.use_count() == owners && src.data == input.ptr(2) + 3);
    auto ref = input.roi({1, 2, 37, 7});
    for (int code : {COLOR_BGR2GRAY, COLOR_BGR2HSV}) {
        auto expected = cvtColor(ref, code);
        auto padded = Mat::zeros(7, 40, expected.type);
        auto dst = ImageView(padded).roi({1, 0, 37, 7});
        cvtColor(src, dst, code);
        CHECK(norm(padded.roi({1, 0, 37, 7}), expected, NORM_INF) == 0);
        CHECK(padded.owner.use_count() == 1);
        for (int y = 0; y < padded.rows; ++y)
            CHECK(padded.ptr(y)[0] == 0 && dst.ptr(y)[dst.rowBytes()] == 0);
    }
    Mat mask(7, 37, U8C1);
    HsvRange red{170, 10, 70, 255, 50, 240};
    hsvMask(src, ImageView(mask), red, {7, 20, 4});
    CHECK(norm(mask, hsvMask(ref, red, {7, 20, 4}), NORM_INF) == 0);
    CHECK_THROWS(cvtColor(src, ImageView(mask), COLOR_BGR2HSV));
    CHECK_THROWS(cvtColor(src, ImageView(mask).roi({0, 0, 36, 7}), COLOR_BGR2GRAY));

    // 输入输出处在同一分配的相邻列。跨行交叠必须在写入第一行之前拒绝。
    uint8_t pixels[24]{};
    auto bgr = ImageView::wrap(3, 2, U8C3, pixels, 24, 8);
    bgr.ptr(0)[0] = 255;
    auto conflict = ImageView::wrap(3, 2, U8C1, pixels + 6, 18, 7);
    CHECK_THROWS(cvtColor(bgr, conflict, COLOR_BGR2GRAY));
    CHECK_THROWS(hsvMask(bgr, conflict, red));
    CHECK(pixels[6] == 0);
    auto adjacent = ImageView::wrap(3, 2, U8C1, pixels + 6, 18, 8);
    cvtColor(bgr, adjacent, COLOR_BGR2GRAY);
    CHECK(pixels[6] == 29 && pixels[0] == 255);
}

static void checkBatches() {
    const auto input = makeRandomBGR(8, 23, 8);
    const auto view = ConstImageView(input).roi({1, 0, 19, 8});
    Mat output(8, 19, U8C1);
    auto collect = [](int y, const uint8_t *row, size_t width, void *context) {
        std::copy_n(row, width, static_cast<Mat *>(context)->ptr(y));
    };
    Workspace ws;
    RowPipeline pipe({19, 8}, {{RowOp::BgrToGray}, {RowOp::Gaussian3}}, ws, collect, &output);
    CHECK_THROWS(pipe.pushRows(ConstImageView(input)));
    CHECK_THROWS(pipe.pushRows(ConstImageView(output)));
    pipe.pushRows(view.roi({0, 0, 19, 3}));
    CHECK_THROWS(pipe.pushRows(view));
    CHECK(pipe.stats().inputRows == 3 && pipe.stats().outputRows == 2);
    pipe.pushRows(view.roi({0, 3, 19, 5}));
    pipe.finish();
    auto expected = gaussianBlur(cvtColor(input.roi({1, 0, 19, 8}), COLOR_BGR2GRAY), {3, 3});
    CHECK(norm(output, expected, NORM_INF) == 0);
    pipe.reset();
    pipe.pushRows(view);
    pipe.finish();
    CHECK(norm(output, expected, NORM_INF) == 0);
}

int main() {
    checkLayout();
    checkColor();
    checkBatches();
    return testResult("image_view");
}
