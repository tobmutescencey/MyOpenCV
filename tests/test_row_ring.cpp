#include "test_utils.hpp"
#include "../src/imgproc/row_pipeline.hpp"
#include <array>

using namespace mycv;

static void checkWindow(int height, int anchor, int step, BorderType border) {
    Mat src = Mat::zeros(13, 3, U8C1);
    for (int y = 0; y < src.rows; ++y)
        for (int x = 0; x < src.cols; ++x)
            src.ptr(y)[x] = 3 * y + x;
    int produced = 0, consumed = 0;
    auto produce = [&](const uint8_t *input, int *slot, bool replacing) {
        CHECK(replacing == (produced >= height));
        const int source = borderInterpolate(produced - anchor, src.rows, border);
        CHECK(input == src.ptr(source));
        for (int x = 0; x < src.cols; ++x) {
            if (replacing) CHECK(slot[x] == (produced - height) * 3 + x);
            slot[x] = produced * 3 + x;
        }
        ++produced;
    };
    auto consume = [&](int y, auto window) {
        CHECK(y == consumed && produced == y * step + height);
        for (int j = 0; j < height; ++j)
            for (int x = 0; x < src.cols; ++x)
                CHECK(window(j)[x] == (y * step + j) * 3 + x);
        ++consumed;
    };
    detail::streamRows<int>(src, 3, height, anchor, step, border,
                            std::pmr::new_delete_resource(), produce, consume);
    CHECK(consumed == (src.rows + step - 1) / step);
    CHECK(produced == height + (consumed - 1) * step);
}

int main() {
    std::array<int, 6> storage{};
    detail::RowRing<int> ring(storage.data(), storage.size(), 2, 3);
    CHECK(ring.slot(0) == ring.slot(3));
    CHECK(ring.slot(1) == ring.slot(3000000001LL));
    CHECK_THROWS(ring.slot(-1));
    CHECK_THROWS(detail::RowRing<int>(storage.data(), 5, 2, 3));
    detail::RowRing<int> empty(nullptr, 0, 1, 0);
    CHECK_THROWS(empty.slot(0));
    for (int h : {1, 2, 3, 5, 16})
        for (int a = 0; a < h; ++a)
            for (int s = 1; s <= h; ++s)
                for (auto border : {BORDER_REPLICATE, BORDER_REFLECT_101})
                    checkWindow(h, a, s, border);
    return testResult("row_ring");
}
