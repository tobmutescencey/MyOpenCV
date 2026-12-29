#include "compare_utils.hpp"
#include <opencv2/video/tracking.hpp>

int main() {
    using namespace mycv;
    auto bgr = makeRandomBGR(322, 435, 19).roi({3, 1, 425, 319});
    auto gray = cvtColor(bgr, COLOR_BGR2GRAY);
    for (auto src : {bgr, gray, gray.row(0), gray.col(0)}) {
        cv::Mat ref;
        cv::pyrDown(cvView(src), ref);
        CHECK(maxDiff(pyrDown(src), ref) == 0);
    }
    auto src = gaussianBlur(gray, {5, 5}, 1.2);
    std::vector<Point2f> points, tracked;
    std::vector<cv::Point2f> input, output;
    for (int y = 96; y <= 224; y += 32)
        for (int x = 96; x <= 320; x += 32) {
            points.push_back({x + .25f, y + .5f});
            input.emplace_back(x + .25f, y + .5f);
        }
    for (int level : {0, 3}) {
        float dx = level ? 8.25f : .75f, dy = level ? -5.5f : -.5f;
        cv::Mat dest;
        cv::warpAffine(cvView(src), dest, cv::Matx23d(1, 0, dx, 0, 1, dy), cvView(src).size(),
                       cv::INTER_LINEAR, cv::BORDER_REFLECT_101);
        Mat next(src.rows, src.cols, U8C1);
        dest.copyTo(cvView(next));
        std::vector<uint8_t> status, reference;
        std::vector<float> errors, refErrors;
        cv::calcOpticalFlowPyrLK(cvView(src), dest, input, output, reference, refErrors, {21, 21},
                                 level);
        calcOpticalFlowPyrLK(src, next, points, tracked, status, errors, {21, 21}, level);
        CHECK(status == reference);
        double worst = 0, actual = 0;
        for (size_t i = 0; i < input.size(); ++i) {
            CHECK(status[i]);
            worst = std::max(
                worst, double(std::hypot(tracked[i].x - output[i].x, tracked[i].y - output[i].y)));
            actual = std::max(actual, double(std::hypot(tracked[i].x - points[i].x - dx,
                                                        tracked[i].y - points[i].y - dy)));
            CHECK(std::abs(errors[i] - refErrors[i]) < .3);
        }
        std::printf("Level %d max difference %.5f px, max displacement error %.5f px\n", level,
                    worst, actual);
        CHECK(worst < .03 && actual < .15);
    }
    return testResult("test_compare_opencv_tracking");
}
