#include "compare_utils.hpp"

// 7. convolve2D：九个核，连续输入零容差
static mycv::Mat makeKernel(int rows, int cols, const std::vector<float> &v) {
    mycv::Mat k;
    k.create(rows, cols, mycv::F32C1);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c)
            k.at<float>(r, c) = v[static_cast<std::size_t>(r) * cols + c];
    return k;
}

static cv::Mat toCvKer(const mycv::Mat &k) {
    cv::Mat out(k.rows, k.cols, CV_32FC1);
    for (int r = 0; r < k.rows; ++r)
        for (int c = 0; c < k.cols; ++c)
            out.at<float>(r, c) = k.at<float>(r, c);
    return out;
}

static void testConvolve() {
    const float g = 1.0f / 16.0f;
    struct Kern {
        const char *name;
        int rows, cols;
        std::vector<float> v;
    };
    const std::vector<Kern> kernels = {
        {"identity", 3, 3, {0, 0, 0, 0, 1, 0, 0, 0, 0}},
        {"box 1/9",
         3,
         3,
         {1 / 9.f, 1 / 9.f, 1 / 9.f, 1 / 9.f, 1 / 9.f, 1 / 9.f, 1 / 9.f, 1 / 9.f, 1 / 9.f}},
        {"gauss 1/16", 3, 3, {g, 2 * g, g, 2 * g, 4 * g, 2 * g, g, 2 * g, g}},
        {"sobel x", 3, 3, {-1, 0, 1, -2, 0, 2, -1, 0, 1}},
        {"sobel y", 3, 3, {-1, -2, -1, 0, 0, 0, 1, 2, 1}},
        {"laplace 4", 3, 3, {0, 1, 0, 1, -4, 1, 0, 1, 0}},
        {"1x3 mean", 1, 3, {1 / 3.f, 1 / 3.f, 1 / 3.f}},
        {"2x2 mean", 2, 2, {0.25f, 0.25f, 0.25f, 0.25f}},
        {"5x5 gauss", 5, 5, {1,  4, 6, 4,  1,  4,  16, 24, 16, 4, 6, 24, 36,
                             24, 6, 4, 16, 24, 16, 4,  1,  4,  6, 4, 1}},
    };

    mycv::Mat bgr = makeRandomBGR(40, 50, 7u);
    cv::Mat bgrRef(bgr.rows, bgr.cols, CV_8UC3, bgr.data, bgr.step);

    // 单通道同一份数据
    mycv::Mat gray;
    gray.create(40, 50, mycv::U8C1);
    for (int r = 0; r < 40; ++r) {
        const uint8_t *s = bgr.ptr(r);
        uint8_t *d = gray.ptr(r);
        for (int i = 0; i < 50; ++i)
            d[i] = s[i * 3];
    }
    cv::Mat grayRef(40, 50, CV_8UC1, gray.data, gray.step);

    for (const auto &kc : kernels) {
        mycv::Mat k = makeKernel(kc.rows, kc.cols, kc.v);
        cv::Mat ck = toCvKer(k);

        mycv::Mat mg = mycv::convolve2D(gray, k);
        cv::Mat rg;
        cv::filter2D(grayRef, rg, -1, ck, cv::Point(-1, -1), 0, cv::BORDER_REFLECT_101);

        mycv::Mat mc = mycv::convolve2D(bgr, k);
        cv::Mat rc;
        cv::filter2D(bgrRef, rc, -1, ck, cv::Point(-1, -1), 0, cv::BORDER_REFLECT_101);

        CHECK(maxDiff(mg, rg) == 0);
        CHECK(maxDiff(mc, rc) == 0);
    }

    // 单位核必须逐字节等于原图
    mycv::Mat ident = makeKernel(3, 3, {0, 0, 0, 0, 1, 0, 0, 0, 0});
    CHECK(maxDiff(mycv::convolve2D(gray, ident), gray) == 0);
    CHECK(maxDiff(mycv::convolve2D(bgr, ident), bgr) == 0);

    // 核比图大：3x5 的图 + 5x5 核
    mycv::Mat tiny = makeRandomBGR(3, 5, 11u);
    cv::Mat tinyRef(3, 5, CV_8UC3, tiny.data, tiny.step);
    mycv::Mat k5 = makeKernel(5, 5, kernels.back().v);
    cv::Mat ck5 = toCvKer(k5);
    mycv::Mat mt = mycv::convolve2D(tiny, k5);
    cv::Mat rt;
    cv::filter2D(tinyRef, rt, -1, ck5, cv::Point(-1, -1), 0, cv::BORDER_REFLECT_101);
    CHECK(maxDiff(mt, rt) == 0);

    // 不连续输入：cv::filter2D 对 submatrix 有自己的边界路径，结果和 clone 后不同，
    // 所以这里只验自洽性 + 用 clone 后的连续版本对拍
    mycv::Mat sub = bgr.roi({10, 5, 20, 15});
    CHECK(!sub.isContinuous());
    mycv::Mat kbox = makeKernel(3, 3, kernels[1].v);
    cv::Mat ckbox = toCvKer(kbox);

    mycv::Mat onRoi = mycv::convolve2D(sub, kbox);
    mycv::Mat subC = sub.clone();
    mycv::Mat onClone = mycv::convolve2D(subC, kbox);
    CHECK(onRoi.isContinuous());
    CHECK(maxDiff(onRoi, onClone) == 0); // ROI 和 clone 必须等价

    cv::Mat rc;
    cv::filter2D(bgrRef(cv::Rect(10, 5, 20, 15)).clone(), rc, -1, ckbox, cv::Point(-1, -1), 0,
                 cv::BORDER_REFLECT_101);
    CHECK(maxDiff(onClone, rc) == 0);

    // 非法 anchor：-5 不是"默认值"，必须抛
    CHECK_THROWS(mycv::convolve2D(gray, ident, {-5, 0}));
}

// 8. blur / sobel：核生成 + convolve2D，零容差
static void testBlurSobel() {
    mycv::Mat bgr = makeRandomBGR(40, 50, 23u);
    cv::Mat bgrRef(40, 50, CV_8UC3, bgr.data, bgr.step);

    mycv::Mat gray;
    gray.create(40, 50, mycv::U8C1);
    for (int r = 0; r < 40; ++r) {
        const uint8_t *s = bgr.ptr(r);
        uint8_t *d = gray.ptr(r);
        for (int i = 0; i < 50; ++i)
            d[i] = s[i * 3 + 1];
    }
    cv::Mat grayRef(40, 50, CV_8UC1, gray.data, gray.step);

    // blur：方形 + 非方形
    const cv::Size blurSizes[] = {{3, 3}, {5, 5}, {7, 7}, {5, 3}, {3, 7}};
    for (const auto &ks : blurSizes) {
        mycv::Mat mg = mycv::blur(gray, {ks.width, ks.height});
        cv::Mat rg;
        cv::blur(grayRef, rg, ks);
        CHECK(maxDiff(mg, rg) == 0);

        mycv::Mat mc = mycv::blur(bgr, {ks.width, ks.height});
        cv::Mat rc;
        cv::blur(bgrRef, rc, ks);
        CHECK(maxDiff(mc, rc) == 0);
    }

    // sobel：dx / dy
    for (int d = 0; d <= 1; ++d) {
        const int dx = 1 - d, dy = d;

        mycv::Mat mg = mycv::sobel(gray, dx, dy);
        cv::Mat rg;
        cv::Sobel(grayRef, rg, CV_8U, dx, dy, 3);
        CHECK(maxDiff(mg, rg) == 0);

        mycv::Mat mc = mycv::sobel(bgr, dx, dy);
        cv::Mat rc;
        cv::Sobel(bgrRef, rc, CV_8U, dx, dy, 3);
        CHECK(maxDiff(mc, rc) == 0);
    }

    // 非法参数：偶数 ksize、零尺寸、dx+dy!=1、ksize!=3
    CHECK_THROWS(mycv::blur(gray, {4, 4}));
    CHECK_THROWS(mycv::blur(gray, {0, 3}));
    CHECK_THROWS(mycv::sobel(gray, 0, 0));
    CHECK_THROWS(mycv::sobel(gray, 1, 1));
    CHECK_THROWS(mycv::sobel(gray, 1, 0, 5));
}

static void testGaussian() {
    mycv::Mat bgr = makeRandomBGR(120, 160, 31u);
    cv::Mat bgrRef(120, 160, CV_8UC3, bgr.data, bgr.step);

    mycv::Mat gray;
    gray.create(120, 160, mycv::U8C1);
    for (int r = 0; r < 120; ++r) {
        const uint8_t *s = bgr.ptr(r);
        uint8_t *d = gray.ptr(r);
        for (int i = 0; i < 160; ++i)
            d[i] = s[i * 3 + 1];
    }
    cv::Mat grayRef(120, 160, CV_8UC1, gray.data, gray.step);

    // ksize × sigma：sigma=0 的 3/5/7/9 走写死的整数核，其余走 exp 公式 + 误差扩散定点化
    const int sizes[] = {3, 5, 7, 9, 11, 15};
    const double sigmas[] = {0.0, 0.8, 1.2, 1.5, 2.5};
    for (int ks : sizes) {
        for (double sg : sigmas) {
            mycv::Mat mg = mycv::gaussianBlur(gray, {ks, ks}, sg);
            cv::Mat rg;
            cv::GaussianBlur(grayRef, rg, cv::Size(ks, ks), sg);
            CHECK(maxDiff(mg, rg) == 0);

            if (sg == 0.0 || sg == 1.2) { // 彩色少跑几组省时间
                mycv::Mat mc = mycv::gaussianBlur(bgr, {ks, ks}, sg);
                cv::Mat rc;
                cv::GaussianBlur(bgrRef, rc, cv::Size(ks, ks), sg);
                CHECK(maxDiff(mc, rc) == 0);
            }
        }
    }

    // 非方形核 + sigmaY 缺省取 sigmaX / 显式给 sigmaY
    {
        mycv::Mat m1 = mycv::gaussianBlur(gray, {5, 3}, 1.1);
        cv::Mat r1;
        cv::GaussianBlur(grayRef, r1, cv::Size(5, 3), 1.1);
        CHECK(maxDiff(m1, r1) == 0);

        mycv::Mat m2 = mycv::gaussianBlur(gray, {7, 5}, 0, 1.4);
        cv::Mat r2;
        cv::GaussianBlur(grayRef, r2, cv::Size(7, 5), 0, 1.4);
        CHECK(maxDiff(m2, r2) == 0);
    }

    // 单行 / 单列 / 单点：那一维的核要缩成 1，否则 reflect101 在 n=1 上原地打转
    {
        mycv::Mat row, col;
        row.create(1, 37, mycv::U8C1);
        col.create(37, 1, mycv::U8C1);
        for (int i = 0; i < 37; ++i) {
            row.ptr(0)[i] = static_cast<uint8_t>(i * 7);
            col.ptr(i)[0] = static_cast<uint8_t>(i * 11);
        }
        cv::Mat rowRef(1, 37, CV_8UC1, row.data, row.step);
        cv::Mat colRef(37, 1, CV_8UC1, col.data, col.step);

        mycv::Mat mr = mycv::gaussianBlur(row, {5, 5}, 0);
        cv::Mat rr;
        cv::GaussianBlur(rowRef, rr, cv::Size(5, 5), 0);
        CHECK(maxDiff(mr, rr) == 0);

        mycv::Mat mc = mycv::gaussianBlur(col, {5, 5}, 0);
        cv::Mat rc;
        cv::GaussianBlur(colRef, rc, cv::Size(5, 5), 0);
        CHECK(maxDiff(mc, rc) == 0);
    }

    // 偶数 ksize、比图还大的 ksize 都要抛
    CHECK_THROWS(mycv::gaussianBlur(gray, {4, 4}, 0));
    CHECK_THROWS(mycv::gaussianBlur(gray, {999, 999}, 0));
}

static void testMedian() {
    mycv::Mat bgr = makeRandomBGR(120, 160, 41u);
    cv::Mat bgrRef(120, 160, CV_8UC3, bgr.data, bgr.step);

    mycv::Mat gray;
    gray.create(120, 160, mycv::U8C1);
    for (int r = 0; r < 120; ++r) {
        const uint8_t *s = bgr.ptr(r);
        uint8_t *d = gray.ptr(r);
        for (int i = 0; i < 160; ++i)
            d[i] = s[i * 3 + 1];
    }
    cv::Mat grayRef(120, 160, CV_8UC1, gray.data, gray.step);

    // 椒盐噪声：中值的看家场景
    mycv::Mat salt = gray.clone();
    cv::Mat saltRef = grayRef.clone();
    std::mt19937 rng(5);
    for (int r = 0; r < 120; ++r) {
        uint8_t *d = salt.ptr(r);
        for (int c = 0; c < 160; ++c) {
            const int u = static_cast<int>(rng() & 0xffff);
            if (u < 3277)
                d[c] = 0;
            else if (u > 62258)
                d[c] = 255;
        }
    }
    saltRef = cv::Mat(120, 160, CV_8UC1, salt.data, salt.step);

    const int sizes[] = {1, 3, 5, 7, 9, 15};
    for (int ks : sizes) {
        for (int k = 0; k < 3; ++k) {
            const mycv::Mat &mi = (k == 0) ? gray : (k == 1 ? bgr : salt);
            const cv::Mat &ri = (k == 0) ? grayRef : (k == 1 ? bgrRef : saltRef);
            mycv::Mat m = mycv::medianBlur(mi, ks);
            cv::Mat r;
            cv::medianBlur(ri, r, ks);
            CHECK(maxDiff(m, r) == 0);
        }
    }

    // 退化尺寸：REPLICATE 边界下都能算（1×N、N×1、1×1、2×2）
    {
        mycv::Mat row, col, dot, two;
        row.create(1, 37, mycv::U8C1);
        col.create(37, 1, mycv::U8C1);
        dot.create(1, 1, mycv::U8C1);
        two.create(2, 2, mycv::U8C1);
        for (int i = 0; i < 37; ++i) {
            row.ptr(0)[i] = static_cast<uint8_t>(i * 7);
            col.ptr(i)[0] = static_cast<uint8_t>(i * 11);
        }
        dot.ptr(0)[0] = 123;
        two.ptr(0)[0] = 5;
        two.ptr(0)[1] = 250;
        two.ptr(1)[0] = 40;
        two.ptr(1)[1] = 90;

        const mycv::Mat *ms[] = {&row, &col, &dot, &two};
        for (const auto *m : ms) {
            cv::Mat rr(m->rows, m->cols, CV_8UC1, m->data, m->step);
            mycv::Mat mine = mycv::medianBlur(*m, 5);
            cv::Mat ref;
            cv::medianBlur(rr, ref, 5);
            CHECK(maxDiff(mine, ref) == 0);
        }
    }

    // ksize 0 / 偶数都要抛；ksize==1 是拷贝
    CHECK_THROWS(mycv::medianBlur(gray, 0));
    CHECK_THROWS(mycv::medianBlur(gray, 4));
    CHECK(maxDiff(mycv::medianBlur(gray, 1), gray) == 0);
}

static void testGradientFamily() {
    mycv::Mat bgr = makeRandomBGR(40, 50, 53u);
    cv::Mat bgrRef(40, 50, CV_8UC3, bgr.data, bgr.step);

    mycv::Mat gray;
    gray.create(40, 50, mycv::U8C1);
    for (int r = 0; r < 40; ++r) {
        const uint8_t *s = bgr.ptr(r);
        uint8_t *d = gray.ptr(r);
        for (int i = 0; i < 50; ++i) d[i] = s[i * 3 + 1];
    }
    cv::Mat grayRef(40, 50, CV_8UC1, gray.data, gray.step);

    // Scharr：3x3 核 [-3,0,3;-10,0,10;-3,0,3]，核和 0、不归一化，8U 输出照样饱和
    for (int d = 0; d <= 1; ++d) {
        const int dx = 1 - d, dy = d;
        mycv::Mat mg = mycv::scharr(gray, dx, dy);
        cv::Mat rg;
        cv::Scharr(grayRef, rg, CV_8U, dx, dy);
        CHECK(maxDiff(mg, rg) == 0);

        mycv::Mat mc = mycv::scharr(bgr, dx, dy);
        cv::Mat rc;
        cv::Scharr(bgrRef, rc, CV_8U, dx, dy);
        CHECK(maxDiff(mc, rc) == 0);
    }

    // Laplacian：ksize=1 是四邻域，ksize=3 是八邻域
    for (int ks : {1, 3}) {
        mycv::Mat mg = mycv::laplacian(gray, ks);
        cv::Mat rg;
        cv::Laplacian(grayRef, rg, CV_8U, ks);
        CHECK(maxDiff(mg, rg) == 0);

        mycv::Mat mc = mycv::laplacian(bgr, ks);
        cv::Mat rc;
        cv::Laplacian(bgrRef, rc, CV_8U, ks);
        CHECK(maxDiff(mc, rc) == 0);
    }

    // spatialGradient：输出 16 位有符号，不饱和
    {
        mycv::Mat mdx, mdy;
        mycv::spatialGradient(gray, mdx, mdy);
        cv::Mat rdx, rdy;
        cv::spatialGradient(grayRef, rdx, rdy);
        CHECK(mdx.type == mycv::S16C1 && mdy.type == mycv::S16C1);
        CHECK(maxDiff(mdx, rdx) == 0);
        CHECK(maxDiff(mdy, rdy) == 0);

        // 随机图上梯度最大值必须超过 255，否则说明被截断成 8 位了
        int peak = 0;
        for (int r = 0; r < mdx.rows; ++r) {
            const int16_t *p = mdx.ptr<int16_t>(r);
            for (int c = 0; c < mdx.cols; ++c) {
                const int v = p[c] > 0 ? p[c] : -p[c];
                if (v > peak) peak = v;
            }
        }
        CHECK(peak > 255);
    }

    // 非法参数：scharr 的 dx+dy、laplacian 的 ksize、spatialGradient 的多通道
    CHECK_THROWS(mycv::scharr(gray, 1, 1));
    CHECK_THROWS(mycv::laplacian(gray, 5));
    {
        mycv::Mat a, b;
        CHECK_THROWS(mycv::spatialGradient(bgr, a, b));
    }
}

static void testFilterDepths() {
    mycv::Mat src, kx, ky;
    src.create(13, 43, mycv::U8C1);
    cv::Mat input(src.rows, src.cols, CV_8UC1, src.data, src.step);
    cv::randu(input, 0, 256);
    kx.create(1, 3, mycv::F32C1);
    ky.create(3, 1, mycv::F32C1);
    for (int i = 0; i < 3; ++i) {
        kx.at<float>(0, i) = i - 1;
        ky.at<float>(i, 0) = i == 1 ? 2 : 1;
    }
    cv::Mat expected;
    auto compare = [&](mycv::Mat result) {
        CHECK(maxDiff(result, expected) == 0);
    };
    for (int depth : {CV_16S, CV_32F, CV_64F}) {
        for (auto border : {mycv::BORDER_REPLICATE, mycv::BORDER_REFLECT_101}) {
            cv::Sobel(input, expected, depth, 1, 0, 3, 1, 0, border);
            compare(mycv::sobel(src, 1, 0, 3, depth, border));
            compare(mycv::sepFilter2D(src, depth, kx, ky, {-1, -1}, 0, border));
            cv::Sobel(input, expected, depth, 0, 1, 3, 1, 0, border);
            compare(mycv::sobel(src, 0, 1, 3, depth, border));
            cv::Scharr(input, expected, depth, 0, 1, 1, 0, border);
            compare(mycv::scharr(src, 0, 1, depth, border));
            cv::Laplacian(input, expected, depth, 3, 1, 0, border);
            compare(mycv::laplacian(src, 3, depth, border));
        }
    }
}

// 两侧映射重叠、跨像素分块、末尾窄条带和偏心锚点。
static void testTiledFilters() {
    using namespace mycv;
    std::mt19937 rng(404);
    const auto kx = makeKernel(1, 6, {1, -1, 2, 0, -2, 1});
    const auto ky = makeKernel(3, 1, {1, 2, 1});
    for (int cn : {1, 2, 3, 4}) {
        for (int w : {1, 2, 4, 85, 86, 128, 129, 171, 257, 513}) {
            Mat src = Mat(11, w + 4, makeType(DEPTH_8U, cn)).roi({1, 1, w, 9});
            for (int y = 0; y < src.rows; ++y)
                for (int x = 0; x < w * cn; ++x)
                    src.ptr(y)[x] = uint8_t(rng());
            auto input = cvView(src);
            cv::Mat expected;
            for (int k : {3, 5, 7}) {
                const auto rect = getStructuringElement(MORPH_RECT, {k, k});
                cv::erode(input, expected, cvView(rect));
                CHECK(maxDiff(erode(src, rect), expected) == 0);
                cv::dilate(input, expected, cvView(rect));
                CHECK(maxDiff(dilate(src, rect), expected) == 0);
                if (w == 1 || k <= 2 * w - 1) {
                    cv::GaussianBlur(input, expected, {k, k}, 0);
                    auto inplace = src.clone();
                    gaussianBlur(inplace, inplace, {k, k});
                    CHECK(maxDiff(inplace, expected) == 0);
                }
            }
            for (auto border : {BORDER_REFLECT_101, BORDER_REPLICATE}) {
                for (int anchor : {0, 2, 5}) {
                    cv::sepFilter2D(input, expected, CV_32F, cvView(kx), cvView(ky),
                                    {anchor, 0}, 3, border);
                    CHECK(maxDiff(sepFilter2D(src, DEPTH_32F, kx, ky, {anchor, 0}, 3, border),
                                  expected) == 0);
                }
            }
        }
    }
}

int main() {
    testTiledFilters();
    testConvolve();
    testBlurSobel();
    testGaussian();
    testMedian();
    testGradientFamily();
    testFilterDepths();
    return testResult("test_compare_opencv_filter");
}
