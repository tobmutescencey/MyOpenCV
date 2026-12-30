#include <algorithm>
#include <string>
#include "test_utils.hpp"
#include <mycv/mycv.hpp>
#include <cmath>

using namespace mycv;

// 在九个位置检查背景变换，避免只看中心平移而漏掉旋转误差。
static double worstError(const Mat &estimate, const Mat &truth, Size size) {
    double worst = 0;
    for (int y : {0, size.height / 2, size.height - 1})
        for (int x : {0, size.width / 2, size.width - 1}) {
            auto delta = [&](int i) {
                auto a = estimate.ptr<double>(i), b = truth.ptr<double>(i);
                return (a[0] - b[0]) * x + (a[1] - b[1]) * y + a[2] - b[2];
            };
            double error = std::hypot(delta(0), delta(1));
            CHECK(std::isfinite(error));
            worst = std::max(worst, error);
        }
    return worst;
}

int main() {
    Size size{641, 481};
    for (std::string scene : {"weak", "rotation", "occlusion", "foreground"}) {
        int failures = 0;
        double worst = 0;
        for (int i = 0; i < 4; ++i) {
            auto gray = cvtColor(makeRandomBGR(size.height, size.width, 531 + i), COLOR_BGR2GRAY);
            auto a = gaussianBlur(gray, {5, 5}, 1.2);
            if (scene == "weak") a = a.convertTo(DEPTH_8U, .25, 96);
            double angle = scene == "rotation" ? (i - 1.5) * .8 : 0;
            auto truth = getRotationMatrix2D({320, 240}, angle, 1);
            truth.at<double>(0, 2) += i % 2 ? -3.5 : 4;
            truth.at<double>(1, 2) += 2;
            auto b = warpAffine(a, truth, size, INTER_LINEAR, BORDER_REFLECT_101);
            if (scene == "occlusion") b.roi({120, 80, 200, 240}).setTo(128);
            if (scene == "foreground") {
                auto patch = a.roi({120, 80, 200, 240});
                auto target = b.roi({109, 85, 200, 240});
                patch.copyTo(target);
            }
            auto motion = estimateGlobalMotion(a, b);
            if (motion.empty()) ++failures;
            else worst = std::max(worst, worstError(motion, truth, size));
        }
        std::printf("%s failures %d/4 max %.4f px\n", scene.c_str(), failures, worst);
        CHECK(failures == 0 && worst < .25);
    }
    // 大图走降采样路径，交替平移后切换到无纹理画面。
    auto texture = gaussianBlur(makeRandomBGR(480, 646, 317), {5, 5}, 1.2);
    VideoStabilizer stabilizer(.8);
    stabilizer.process(texture.colRange(3, 643));
    double last = 0, squared = 0;
    for (int i = 0; i < 8; ++i) {
        int dx = i % 2 ? -3 : 3;
        stabilizer.process(texture.colRange(3 - dx, 643 - dx));
        auto h = stabilizer.correction();
        if (h.empty()) return 1;
        auto row = h.ptr<double>(0);
        double x = row[0] * (319.5 + dx) + row[1] * 239.5 + row[2] - 319.5;
        squared += (x - last) * (x - last);
        last = x;
    }
    std::printf("Jitter RMS %.4f px\n", std::sqrt(squared / 8));
    CHECK(squared / 8 < 1);
    stabilizer.process(Mat::zeros(480, 640, U8C1));
    CHECK(stabilizer.correction().empty());
    return testResult("motion_quality");
}
