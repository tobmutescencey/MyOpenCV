#include "compare_utils.hpp"

static void testCanny() {
    // 三种输入：文件里的灰度图、随机噪声（边最多）、台阶 + 弱台阶（考滞后阈值）
    mycv::Mat pgm = mycv::imread(dataPath("test_gray.pgm"));
    CHECK(!pgm.empty());

    mycv::Mat bgr = makeRandomBGR(200, 300, 77u);
    mycv::Mat noise;
    noise.create(200, 300, mycv::U8C1);
    for (int r = 0; r < 200; ++r) {
        const uint8_t *s = bgr.ptr(r);
        uint8_t *d = noise.ptr(r);
        for (int i = 0; i < 300; ++i)
            d[i] = s[i * 3 + 1];
    }

    mycv::Mat step;
    step.create(60, 80, mycv::U8C1);
    for (int r = 0; r < 60; ++r) {
        uint8_t *d = step.ptr(r);
        for (int c = 0; c < 80; ++c)
            d[c] = (c >= 10 && c < 40) ? 200 : ((c >= 50 && c < 70) ? 3 : 0);
    }

    mycv::Mat images[] = {pgm, noise, step};
    cv::Mat refs[] = {cv::Mat(pgm.rows, pgm.cols, CV_8UC1, pgm.data, pgm.step),
                      cv::Mat(noise.rows, noise.cols, CV_8UC1, noise.data, noise.step),
                      cv::Mat(step.rows, step.cols, CV_8UC1, step.data, step.step)};

    // low 管连接、high 管种子：阈值扫一串，L1 和 L2 都要对上
    const double pairs[][2] = {{20, 60}, {60, 180}, {120, 360}, {250, 750}, {5, 500}};
    for (int k = 0; k < 3; ++k) {
        for (const auto &p : pairs) {
            mycv::Mat mine = mycv::canny(images[k], p[0], p[1]);
            cv::Mat ref;
            cv::Canny(refs[k], ref, p[0], p[1]);
            CHECK(maxDiff(mine, ref) == 0);
        }

        mycv::Mat mine = mycv::canny(images[k], 30, 90, true);
        cv::Mat ref;
        cv::Canny(refs[k], ref, 30, 90, 3, true);
        CHECK(maxDiff(mine, ref) == 0);
    }

    // 浮点阈值也是 cvFloor
    {
        mycv::Mat mine = mycv::canny(pgm, 50.5, 100.2);
        cv::Mat ref;
        cv::Canny(refs[0], ref, 50.5, 100.2);
        CHECK(maxDiff(mine, ref) == 0);
    }

    // 多通道、空图都要抛
    CHECK_THROWS(mycv::canny(bgr, 50, 150));
    CHECK_THROWS(mycv::canny(mycv::Mat(), 50, 150));
}

int main() {
    testCanny();
    return testResult("test_compare_opencv_edge");
}
