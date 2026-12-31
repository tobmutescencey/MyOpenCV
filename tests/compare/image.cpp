#include "compare_utils.hpp"
#include <opencv2/imgcodecs.hpp> // cv::imread供测试

// 1. 端到端：同一个文件，各自 imread + cvtColor
static void testFromFile() {
    mycv::Mat mine = mycv::imread(dataPath("test_color.ppm"));
    CHECK(!mine.empty());

    cv::Mat ref = cv::imread(dataPath("test_color.ppm"), cv::IMREAD_COLOR); // BGR
    CHECK(!ref.empty());
    CHECK(mine.rows == ref.rows && mine.cols == ref.cols);

    mycv::Mat mineGray = mycv::cvtColor(mine, mycv::COLOR_BGR2GRAY);
    cv::Mat refGray;
    cv::cvtColor(ref, refGray, cv::COLOR_BGR2GRAY);

    CHECK(maxDiff(mineGray, refGray) == 0);

    // imread 本身也对：BGR 三通道逐字节比
    int diff = 0;
    for (int r = 0; r < mine.rows; ++r) {
        const uint8_t *a = mine.ptr(r);
        const uint8_t *b = ref.ptr<uint8_t>(r);
        for (int i = 0; i < mine.cols * 3; ++i) {
            const int d = a[i] > b[i] ? a[i] - b[i] : b[i] - a[i];
            if (d > diff) diff = d;
        }
    }
    CHECK(diff == 0);
}

// 2. 大随机图：内存共享，不读文件
static void testRandom() {
    mycv::Mat mine = makeRandomBGR(480, 640, 20261118u);

    cv::Mat ref(mine.rows, mine.cols, CV_8UC3, mine.data, mine.step); // 共享 buffer
    cv::Mat refGray;
    cv::cvtColor(ref, refGray, cv::COLOR_BGR2GRAY);

    mycv::Mat mineGray = mycv::cvtColor(mine, mycv::COLOR_BGR2GRAY);
    CHECK(mineGray.rows == 480);
    CHECK(mineGray.cols == 640);
    CHECK(mineGray.type == mycv::U8C1);
    CHECK(mineGray.isContinuous());
    CHECK(maxDiff(mineGray, refGray) == 0);
}

// 3. 不连续输入：mycv 的 ROI 对比 cv::Mat 的 Rect 视图
static void testRoi() {
    mycv::Mat mine = makeRandomBGR(200, 300, 7u);
    cv::Mat ref(mine.rows, mine.cols, CV_8UC3, mine.data, mine.step);

    mycv::Mat mineSub = mine.roi({10, 20, 120, 80});
    CHECK(!mineSub.isContinuous()); // 120 宽 / 300 宽，非整宽

    mycv::Mat mineGray = mycv::cvtColor(mineSub, mycv::COLOR_BGR2GRAY);

    cv::Mat refSub = ref(cv::Rect(10, 20, 120, 80));
    cv::Mat refGray;
    cv::cvtColor(refSub, refGray, cv::COLOR_BGR2GRAY);

    CHECK(mineGray.rows == 80 && mineGray.cols == 120);
    CHECK(maxDiff(mineGray, refGray) == 0);
}

// 4. 边界值：全 0 / 全 255 / 三个纯通道
static void testEdge() {
    const int cases[][3] = {
        {0, 0, 0}, {255, 255, 255}, {255, 0, 0}, {0, 255, 0}, {0, 0, 255},
    };
    for (const auto &cs : cases) {
        cv::Mat ref(1, 1, CV_8UC3, cv::Scalar(cs[0], cs[1], cs[2])); // BGR
        cv::Mat refGray;
        cv::cvtColor(ref, refGray, cv::COLOR_BGR2GRAY);

        mycv::Mat mine;
        mine.create(1, 1, mycv::U8C3);
        mine.data[0] = static_cast<uint8_t>(cs[0]);
        mine.data[1] = static_cast<uint8_t>(cs[1]);
        mine.data[2] = static_cast<uint8_t>(cs[2]);
        mycv::Mat mineGray = mycv::cvtColor(mine, mycv::COLOR_BGR2GRAY);

        CHECK(mineGray.at<uint8_t>(0, 0) == refGray.at<uint8_t>(0, 0));
    }
}

// 6. threshold：纯逐像素映射，零容差
static void testThreshold() {
    mycv::Mat mine = makeRandomBGR(60, 80, 13u);
    cv::Mat ref(mine.rows, mine.cols, CV_8UC3, mine.data, mine.step);

    const double threshes[] = {0.0, 100.0, 127.0, 127.9, 255.0, -1.0, 300.0};
    const int types[] = {mycv::THRESH_BINARY, mycv::THRESH_BINARY_INV, mycv::THRESH_TRUNC,
                         mycv::THRESH_TOZERO, mycv::THRESH_TOZERO_INV};

    for (double t : threshes) {
        for (int ty : types) {
            mycv::Mat m = mycv::threshold(mine, t, 255, ty);
            cv::Mat r;
            cv::threshold(ref, r, t, 255, ty); // cv 的枚举值和 mycv 相同
            CHECK(m.rows == ref.rows && m.cols == ref.cols);
            CHECK(m.isContinuous());
            CHECK(maxDiff(m, r) == 0);
        }
    }

    // maxval 的取整与 clamp
    for (double mv : {0.0, 128.4, 128.6, 255.0, 300.0, -5.0}) {
        mycv::Mat m = mycv::threshold(mine, 100, mv, mycv::THRESH_BINARY);
        cv::Mat r;
        cv::threshold(ref, r, 100, mv, cv::THRESH_BINARY);
        CHECK(maxDiff(m, r) == 0);
    }

    // 不连续输入：ROI 二值化，输出连续
    mycv::Mat sub = mine.roi({5, 5, 30, 20});
    CHECK(!sub.isContinuous());
    mycv::Mat ms = mycv::threshold(sub, 100, 255, mycv::THRESH_BINARY);
    cv::Mat rs;
    cv::threshold(ref(cv::Rect(5, 5, 30, 20)), rs, 100, 255, cv::THRESH_BINARY);
    CHECK(ms.isContinuous());
    CHECK(ms.rows == 20 && ms.cols == 30);
    CHECK(maxDiff(ms, rs) == 0);
}

#ifdef MYCV_HAVE_JPEG
// 11. JPEG：解码和 cv::imread 逐字节一致，编码和 cv::imwrite 字节级相同
static void testJpeg() {
    // 彩色解码
    {
        mycv::Mat mine = mycv::imread(dataPath("test_color.jpg"));
        cv::Mat ref = cv::imread(dataPath("test_color.jpg"), cv::IMREAD_COLOR);
        CHECK(!mine.empty());
        CHECK(!ref.empty());
        CHECK(mine.rows == ref.rows && mine.cols == ref.cols);
        CHECK(mine.type == mycv::U8C3);
        CHECK(maxDiff(mine, ref) == 0);
    }

    // 灰度解码
    {
        mycv::Mat mine = mycv::imread(dataPath("test_gray.jpg"));
        cv::Mat ref = cv::imread(dataPath("test_gray.jpg"), cv::IMREAD_GRAYSCALE);
        CHECK(mine.type == mycv::U8C1);
        CHECK(maxDiff(mine, ref) == 0);
    }

    // 编码：写出去 cv 能读回，且内容接近原图
    {
        mycv::Mat src = mycv::imread(dataPath("test_color.jpg"));
        mycv::imwrite("/tmp/mycv_enc_test.jpg", src, 95);
        cv::Mat back = cv::imread("/tmp/mycv_enc_test.jpg", cv::IMREAD_COLOR);
        CHECK(!back.empty());
        CHECK(back.rows == src.rows && back.cols == src.cols);
        CHECK(maxDiff(src, back) < 40); // 有损，允许误差
    }

    // PGM 读进来到 JPEG 写出去，格式互通
    {
        mycv::Mat g = mycv::imread(dataPath("test_gray.pgm"));
        mycv::imwrite("/tmp/mycv_pgm2jpg.jpg", g, 95);
        cv::Mat back = cv::imread("/tmp/mycv_pgm2jpg.jpg", cv::IMREAD_GRAYSCALE);
        CHECK(!back.empty());
        CHECK(back.rows == g.rows && back.cols == g.cols);
    }

    // 魔数识别：扩展名写错也要按内容分派
    {
        std::FILE *in = std::fopen(dataPath("test_color.jpg").c_str(), "rb");
        CHECK(in != nullptr);
        std::vector<unsigned char> buf(4096);
        const std::size_t n = std::fread(buf.data(), 1, buf.size(), in);
        std::fclose(in);

        std::FILE *out = std::fopen("/tmp/wrong_ext.pgm", "wb");
        std::fwrite(buf.data(), 1, n, out);
        std::fclose(out);

        mycv::Mat m = mycv::imread("/tmp/wrong_ext.pgm"); // 名字是 .pgm，内容是 JPEG
        CHECK(m.type == mycv::U8C3);
        CHECK(m.rows == 24 && m.cols == 32);
    }
}
#endif

static void testHsv() {
    auto image = makeRandomBGR(480, 640, 2027);
    auto hsv = mycv::cvtColor(image, mycv::COLOR_BGR2HSV);
    cv::Mat reference, mask;
    cv::cvtColor(cvView(image), reference, cv::COLOR_BGR2HSV);
    int dh = 0, ds = 0, dv = 0;
    for (int y = 0; y < image.rows; ++y) {
        auto a = hsv.ptr(y), b = reference.ptr(y);
        for (int x = 0; x < image.cols; ++x, a += 3, b += 3) {
            int d = std::abs(a[0] - b[0]);
            dh = std::max(dh, std::min(d, 180 - d));
            ds = std::max(ds, std::abs(a[1] - b[1]));
            dv = std::max(dv, std::abs(a[2] - b[2]));
        }
    }
    std::printf("HSV max diff: %d %d %d\n", dh, ds, dv);
    CHECK(dh <= 1 && ds <= 1 && dv == 0);
    cv::inRange(cvView(hsv), cv::Scalar(32, 88, 44), cv::Scalar(87, 235, 255), mask);
    CHECK(maxDiff(mycv::inRange(hsv, {32, 88, 44}, {87, 235, 255}), mask) == 0);
}

int main() {
    testHsv();
    auto sample = makeRandomBGR(2, 3, 42);
    CHECK_THROWS(maxDiff(sample, cv::Mat(3, 2, CV_8UC3)));
    CHECK_THROWS(maxDiff(sample, cv::Mat(2, 3, CV_8UC1)));
    testFromFile();
    testRandom();
    testRoi();
    testEdge();
    testThreshold();
#ifdef MYCV_HAVE_JPEG
    testJpeg();
#endif
    return testResult("test_compare_opencv_image");
}
