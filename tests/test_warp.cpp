#include <cmath>
#include <mycv/mycv.hpp>
#include <stdexcept>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr)) throw std::runtime_error(#expr);                                              \
    } while (0)

using namespace mycv;
template <class F> void rejects(F fn) {
    try {
        fn();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("expected exception");
}

int main() {
    Mat image(2, 2, U8C1);
    image.ptr(0)[0] = 10;
    image.ptr(0)[1] = 20;
    image.ptr(1)[0] = 30;
    image.ptr(1)[1] = 40;
    auto rot = getRotationMatrix2D({0.5f, 0.5f}, 90, 1);
    warpAffine(image, image, rot.convertTo(DEPTH_32F), {2, 2});
    CHECK(image.ptr(0)[0] == 20 && image.ptr(1)[1] == 30);
    warpAffine(image, image, rot, {2, 2}, WARP_INVERSE_MAP | INTER_NEAREST);
    CHECK(image.ptr(0)[0] == 10 && image.ptr(1)[1] == 40);

    Point2f a[] = {{0, 0}, {1, 0}, {0, 1}}, b[] = {{1, 0}, {2, 0}, {1, 1}};
    auto shift = getAffineTransform(a, b);
    auto moved = warpAffine(image, shift, {3, 2}, INTER_LINEAR, BORDER_CONSTANT, 7);
    CHECK(moved.ptr(0)[0] == 7 && moved.ptr(1)[2] == 40);
    Mat left = moved.roi({0, 0, 2, 2}), right = moved.roi({1, 0, 2, 2});
    warpPerspective(left, right, Mat::eye(3, 3, F64C1), {2, 2});
    CHECK(moved.ptr(1)[1] == 7 && moved.ptr(1)[2] == 30);

    Mat x(1, 4, F32C1), y(1, 4, F32C1, Scalar(0.5));
    x.ptr<float>(0)[0] = 0.5f;
    x.ptr<float>(0)[1] = -0.5f;
    x.ptr<float>(0)[2] = NAN;
    x.ptr<float>(0)[3] = 1e30f;
    auto mapped = remap(image, x, y, INTER_LINEAR, BORDER_CONSTANT, 4);
    CHECK(mapped.data[0] == 25 && mapped.data[1] == 12);
    CHECK(mapped.data[2] == 4 && mapped.data[3] == 4);
    CHECK(remap(image, x, y, INTER_LINEAR, BORDER_REPLICATE).data[1] == 20);
    remap(image, x, x, y, INTER_LINEAR, BORDER_REFLECT_101);
    CHECK(x.data[1] == 25);

    // (x,y) -> (2x,2y)/(1+x)，将矩形映射到梯形。
    Point2f box[] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    Point2f trapezoid[] = {{0, 0}, {1, 0}, {1, 1}, {0, 2}};
    auto h = getPerspectiveTransform(box, trapezoid);
    CHECK(std::abs(h.at<double>(2, 0) - 1) < 1e-12);
    auto projected = warpPerspective(image, h, {2, 3}, INTER_LINEAR, BORDER_CONSTANT, 13);
    CHECK(projected.ptr(1)[0] == 20 && projected.ptr(1)[1] == 40);
    CHECK(projected.ptr(2)[0] == 30 && projected.ptr(2)[1] == 13);
    h.at<double>(2, 0) = -1;
    auto horizon = warpPerspective(image, h, {2, 1}, WARP_INVERSE_MAP, BORDER_CONSTANT, 17);
    CHECK(horizon.ptr(0)[1] == 17);
    box[3] = box[2];
    rejects([&] { getPerspectiveTransform(box, trapezoid); });

    Point2f line[] = {{0, 0}, {1, 1}, {2, 2}};
    rejects([&] { getAffineTransform(line, b); });
    rejects([&] { warpPerspective(image, rot, {2, 2}); });
    rejects([&] { warpAffine(image, rot, {0, 1}); });
    rejects([&] { warpAffine(image, rot, {1, 1}, 5); });
    rejects([&] { remap(image, x, y); });
    rejects([&] { warpPerspective(image, Mat::zeros(3, 3, F64C1), {2, 2}); });
}
