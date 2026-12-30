#include "test_utils.hpp"
#include <utility>
#include <cstdint>
#include <cstdio>
#include <exception>

#include <mycv/core/mat.hpp>
#include <mycv/core/types.hpp>
#include <mycv/imgproc/contours.hpp>

// ---- types.hpp 的编译期验收 ----
static_assert(mycv::U8C1 == 0, "U8C1 应是深度 8U + 单通道");
static_assert(mycv::U8C3 == 16, "U8C3 = 0 + (3-1)<<3");
static_assert(mycv::F32C1 == 5, "F32C1 的 type 值等于 DEPTH_32F");
static_assert(mycv::channels(mycv::U8C3) == 3, "channels 先右移再 +1");
static_assert(mycv::channels(mycv::U8C1) == 1, "单通道不能算成 0");
static_assert(mycv::depthOf(mycv::F32C1) == mycv::DEPTH_32F, "depthOf 取低 3 位");
static_assert(mycv::elemSize1(mycv::F32C1) == 4, "float 单通道 4 字节");
static_assert(mycv::elemSize(mycv::U8C1) == 1, "U8C1 一像素一字节");
static_assert(mycv::elemSize(mycv::U8C3) == 3, "U8C3 一像素三字节");
static_assert(mycv::elemSize(mycv::F32C1) == 4, "F32C1 一像素四字节");
static_assert(mycv::elemSize(7) == 0, "未支持的深度落到 default 返回 0");

// 造一张 rows×cols 的 U8C1
static mycv::Mat makeTestMat(int rows, int cols) {
    mycv::Mat m;
    m.create(rows, cols, mycv::U8C1);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            m.at<uint8_t>(r, c) = static_cast<uint8_t>(r * cols + c);
    return m;
}

static void test_create_reuse() {
    mycv::Mat m = makeTestMat(4, 6);
    m.at<uint8_t>(1, 2) = 123;
    auto *original = m.data;
    m.create(4, 6, mycv::U8C1);
    CHECK(m.data == original);
    CHECK(m.at<uint8_t>(1, 2) == 123);

    mycv::Mat alias = m;
    alias.create(4, 6, mycv::U8C1);
    CHECK(alias.data == m.data && alias.owner == m.owner);

    auto sub = m.roi({2, 1, 3, 2});
    sub.create(2, 3, mycv::U8C1);
    CHECK(sub.data == m.ptr(1) + 2 && sub.step == m.step);
    sub.at<uint8_t>(1, 0) = 99;
    CHECK(m.at<uint8_t>(2, 2) == 99);

    sub.create(2, 3, mycv::F32C1);
    CHECK(sub.owner != m.owner && sub.step == 3 * sizeof(float));
    alias.create(6, 4, mycv::U8C1);
    CHECK(alias.owner != m.owner && alias.step == 4);
    CHECK(m.at<uint8_t>(1, 2) == 123);
}

static void test_create() {
    mycv::Mat m;
    m.create(3, 4, mycv::U8C1);
    CHECK(m.rows == 3);
    CHECK(m.cols == 4);
    CHECK(m.type == mycv::U8C1);
    CHECK(m.step == 4);
    CHECK(m.data != nullptr);
    CHECK(!m.empty());
    CHECK(m.isContinuous());
    CHECK(reinterpret_cast<uintptr_t>(m.data) % 64 == 0);

    mycv::Mat f;
    f.create(2, 2, mycv::F32C1);
    CHECK(f.step == 8);
    CHECK(f.isContinuous());

    // 重复 create 覆盖旧 buffer
    m.create(8, 8, mycv::U8C1);
    CHECK(m.rows == 8);
    CHECK(m.step == 8);

    // 非法参数测试
    CHECK_THROWS(m.create(0, 4, mycv::U8C1));
    CHECK_THROWS(m.create(4, -1, mycv::U8C1));
    CHECK_THROWS(m.create(2, 2, 7)); // 未支持的 type
    CHECK(m.rows == 8); // 失败的 create 不该把对象改坏
}

static void test_access() {
    mycv::Mat g = makeTestMat(3, 4);
    CHECK(g.at<uint8_t>(0, 0) == 0);
    CHECK(g.at<uint8_t>(1, 2) == 6);
    CHECK(g.at<uint8_t>(2, 3) == 11);
    CHECK(&g.at<uint8_t>(1, 0) == g.ptr<uint8_t>(1));
    CHECK(g.ptr<uint8_t>(1)[2] == 6);

    // const 路径
    const mycv::Mat &cg = g;
    CHECK(cg.at<uint8_t>(1, 2) == 6);
    CHECK(cg.ptr<uint8_t>(2)[3] == 11);

    // U8C3
    mycv::Mat c3;
    c3.create(2, 2, mycv::U8C3);
    for (int r = 0; r < 2; ++r)
        for (int c = 0; c < 2; ++c) {
            c3.at<uint8_t>(r, c * 3 + 0) = static_cast<uint8_t>(10 + c);
            c3.at<uint8_t>(r, c * 3 + 1) = static_cast<uint8_t>(20 + c);
            c3.at<uint8_t>(r, c * 3 + 2) = static_cast<uint8_t>(30 + c);
        }
    CHECK(c3.step == 6);
    CHECK(c3.at<uint8_t>(1, 0) == 10);
    CHECK(c3.at<uint8_t>(1, 3) == 11);
    CHECK(c3.at<uint8_t>(1, 5) == 31);

    // F32C1
    mycv::Mat f;
    f.create(2, 3, mycv::F32C1);
    f.at<float>(0, 2) = 1.25f;
    f.at<float>(1, 0) = -4.5f;
    CHECK(f.step == 12);
    CHECK(f.at<float>(0, 2) == 1.25f);
    CHECK(f.at<float>(1, 0) == -4.5f);

    // 越界、、空 Mat
    CHECK_THROWS(g.ptr(-1));
    CHECK_THROWS(g.ptr(3));
    mycv::Mat empty;
    CHECK_THROWS(empty.ptr(0));
}

static void test_clone() {
    mycv::Mat img = makeTestMat(4, 6);
    mycv::Mat cp = img.clone();

    CHECK(cp.rows == 4);
    CHECK(cp.cols == 6);
    CHECK(cp.type == mycv::U8C1);
    CHECK(cp.step == 6);
    CHECK(cp.isContinuous());

    bool same = true;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 6; ++c)
            if (cp.at<uint8_t>(r, c) != img.at<uint8_t>(r, c)) same = false;
    CHECK(same);

    // 深拷贝：改原图不影响副本
    img.at<uint8_t>(1, 2) = 7;
    CHECK(cp.at<uint8_t>(1, 2) == 8);
    CHECK(img.at<uint8_t>(1, 2) == 7);

    // 不连续源：必须逐行拷，第 1 行要取自原图第 2 行
    mycv::Mat sub = img.roi({2, 1, 3, 2});
    CHECK(!sub.isContinuous());
    mycv::Mat sc = sub.clone();
    CHECK(sc.isContinuous());
    CHECK(sc.step == 3);
    CHECK(sc.at<uint8_t>(0, 0) == img.at<uint8_t>(1, 2));
    CHECK(sc.at<uint8_t>(0, 2) == img.at<uint8_t>(1, 4));
    CHECK(sc.at<uint8_t>(1, 0) == img.at<uint8_t>(2, 2));
    CHECK(sc.at<uint8_t>(1, 2) == img.at<uint8_t>(2, 4));
}

static void test_roi() {
    mycv::Mat img = makeTestMat(4, 6);
    mycv::Mat sub = img.roi({2, 1, 3, 2}); // x=2 y=1 w=3 h=2

    CHECK(sub.rows == 2);
    CHECK(sub.cols == 3);
    CHECK(sub.type == mycv::U8C1);
    CHECK(sub.step == img.step); // 沿用原图步长
    CHECK(!sub.isContinuous()); // 3 列 / 6 列，非整宽
    CHECK(sub.data == img.data + img.step + 2);
    CHECK(sub.at<uint8_t>(0, 0) == 8); // 原图 (1,2)
    CHECK(sub.at<uint8_t>(1, 2) == 16); // 原图 (2,4)

    // 共享：改 ROI，原图同步变
    sub.at<uint8_t>(0, 0) = 99;
    CHECK(img.at<uint8_t>(1, 2) == 99);

    // 整宽 ROI 仍然连续
    mycv::Mat full = img.roi({0, 0, 6, 2});
    CHECK(full.step == 6);
    CHECK(full.isContinuous());

    // roi 套 roi
    mycv::Mat inner = sub.roi({1, 1, 2, 1}); // sub 内 (1,1) 起，即原图 (2,3)
    CHECK(inner.at<uint8_t>(0, 0) == img.at<uint8_t>(2, 3));

    // 越界 / 负数 / 零尺寸
    CHECK_THROWS(img.roi({0, 0, 7, 1}));
    CHECK_THROWS(img.roi({-1, 0, 2, 2}));
    CHECK_THROWS(img.roi({0, 0, 0, 2}));
    CHECK_THROWS(img.roi({0, 3, 2, 2})); // y+h 越界
}

static void test_lifetime() {
    // ROI 比原图活得久
    mycv::Mat keeper;
    {
        mycv::Mat tmp;
        tmp.create(10, 10, mycv::U8C1);
        tmp.at<uint8_t>(3, 4) = 42;
        keeper = tmp.roi({0, 0, 5, 5});
        CHECK(keeper.at<uint8_t>(3, 4) == 42);
    }
    CHECK(keeper.at<uint8_t>(3, 4) == 42);
    keeper.at<uint8_t>(0, 0) = 5;
    CHECK(keeper.at<uint8_t>(0, 0) == 5);

    // release 原图，ROI 仍然可用
    mycv::Mat a;
    a.create(5, 5, mycv::U8C1);
    a.at<uint8_t>(2, 2) = 33;
    mycv::Mat b = a.roi({1, 1, 3, 3});
    a.release();
    CHECK(a.empty());
    CHECK(a.data == nullptr);
    CHECK(b.at<uint8_t>(1, 1) == 33);

    // 普通拷贝也只是浅拷贝：两个头共用 buffer
    mycv::Mat c = b;
    c.at<uint8_t>(0, 0) = 77;
    CHECK(b.at<uint8_t>(0, 0) == 77);
}

static void test_move() {
    auto image = makeTestMat(5, 5);
    image.at<uint8_t>(2, 2) = 42;
    mycv::Mat roi = image.roi({1, 1, 2, 2});
    mycv::Mat moved(std::move(roi));
    CHECK(roi.empty() && !roi.owner && roi.step == 0);
    image = std::move(moved);
    CHECK(moved.empty() && !moved.owner && moved.rows == 0);
    CHECK(image.step == 5 && image.at<uint8_t>(1, 1) == 42);
}

static void testExternal() {
    using namespace mycv;
    uint8_t bytes[14] = {};
    Mat view = Mat::wrap(3, 4, U8C1, bytes, sizeof bytes, 5);
    CHECK(!view.owner && !view.isContinuous() && view.step == 5);
    view.setTo(7);
    CHECK(bytes[4] == 0 && bytes[9] == 0 && bytes[13] == 7);
    auto roi = view.roi({1, 1, 3, 2});
    auto copy = roi.clone();
    view.create(3, 4, U8C1);
    CHECK(view.data == bytes);
    view.create(2, 2, U8C1);
    CHECK(view.owner && view.data != bytes);
    roi.setTo(9);
    CHECK(bytes[13] == 9 && copy.ptr(1)[2] == 7);
    roi.release();
    CHECK(bytes[13] == 9);

    float data[6] = {};
    auto floats = Mat::wrap(2, 3, F32C1, data, sizeof data);
    floats.at<float>(1, 2) = 3.5f;
    CHECK(data[5] == 3.5f && floats.isContinuous());
    CHECK_THROWS(Mat::wrap(2, 1, F32C1, data, sizeof data, 5));
    CHECK_THROWS(Mat::wrap(1, 1, F32C1, reinterpret_cast<uint8_t *>(data) + 1, 4));
    CHECK_THROWS(Mat::wrap(3, 4, U8C1, bytes, 13, 5));
    CHECK_THROWS(Mat::wrap(3, 4, U8C1, bytes, 14, 3));
    CHECK_THROWS(Mat::wrap(3, 4, U8C1, bytes, 14, SIZE_MAX));
    CHECK_THROWS(Mat::wrap(1, 1, U8C1, nullptr, 1));
    CHECK_THROWS(Mat::wrap(0, 1, U8C1, bytes, 1));
    CHECK_THROWS(Mat::wrap(1, 1, 7, bytes, 1));

    // 单行图像没有下一行，轮廓标记区也不应按行距分配。
    uint8_t mask[] = {1, 0, 1};
    CHECK(findContours(Mat::wrap(1, 3, U8C1, mask, 3, SIZE_MAX)).size() == 2);
    auto borrowed = Mat::wrap(3, 4, U8C1, bytes, sizeof bytes, 5);
    auto shifted = Mat::wrap(2, 4, U8C1, bytes + 5, 9, 5);
    borrowed.row(0).setTo(1);
    borrowed.row(1).setTo(2);
    borrowed.rowRange(0, 2).copyTo(shifted);
    CHECK(bytes[5] == 1 && bytes[10] == 2);

    // 外部视图与有所有权的 Mat 交叠，逐行复制前必须保存源像素。
    Mat parent = makeTestMat(4, 5);
    auto expected = parent.clone();
    Mat dst = Mat::wrap(3, 5, U8C1, parent.ptr(1), 15);
    parent.rowRange(0, 3).copyTo(dst);
    for (int i = 0; i < 15; ++i) CHECK(dst.data[i] == expected.data[i]);
}

int main() {
    testExternal();
    test_move();
    test_create();
    test_create_reuse();
    test_access();
    test_clone();
    test_roi();
    test_lifetime();

    return testResult("test_mat");
}
