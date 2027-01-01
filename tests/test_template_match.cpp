#include "test_utils.hpp"
#include <algorithm>
#include <cmath>
#include <mycv/imgproc/template_match.hpp>

using namespace mycv;

static void comparePeak(const Mat &image, const Mat &pattern, TemplateMetric metric) {
    auto full = matchTemplate(image, pattern, metric);
    auto peak = matchTemplatePeak(image, pattern, metric);
    CHECK(peak.bounds.x == full.bounds.x && peak.bounds.y == full.bounds.y &&
          peak.bounds.width == full.bounds.width && peak.bounds.height == full.bounds.height);
    CHECK(peak.score == full.score || (std::isnan(peak.score) && std::isnan(full.score)));
}

static void reference(const Mat &image, const Mat &pattern, TemplateMetric metric) {
    auto m = matchTemplate(image, pattern, metric);
    CHECK(m.response.type == F64C1 && m.response.rows == image.rows - pattern.rows + 1 &&
          m.response.cols == image.cols - pattern.cols + 1);
    CHECK(m.bounds.width == pattern.cols && m.bounds.height == pattern.rows);
    double best = -1;
    Point expected;
    for (int y = 0; y <= image.rows - pattern.rows; ++y)
        for (int x = 0; x <= image.cols - pattern.cols; ++x) {
            double cost = 0;
            for (int j = 0; j < pattern.cols; ++j)
                for (int i = 0; i < pattern.rows; ++i) {
                    double d = image.at<uint8_t>(y + i, x + j) - pattern.at<uint8_t>(i, j);
                    cost += metric == TemplateMetric::SAD ? std::abs(d) : std::pow(d, 2);
                }
            CHECK(m.response.at<double>(y, x) == cost);
            if (best < 0 || cost < best) {
                best = cost;
                expected = {x, y};
            }
        }
    CHECK(m.score == best && m.bounds.x == expected.x && m.bounds.y == expected.y);
}

static void checkCorrelation() {
    using M = TemplateMetric;
    // 257² 个最大乘积仍可用 uint32_t，258² 必须走宽累加。
    for (int side : {257, 258}) {
        Mat bright(side, side, U8C1, Scalar::all(255));
        bright.ptr(0)[0] = 254;
        for (auto metric : {M::NCC, M::ZNCC}) {
            auto peak = matchTemplatePeak(bright, bright, metric);
            CHECK(peak.bounds.width == side && peak.score == 1.);
        }
    }
    std::mt19937 rng(412);
    Mat image = Mat(15, 23, U8C1).roi({1, 2, 19, 11});
    Mat pattern = Mat(7, 10, U8C1).roi({2, 1, 7, 5});
    for (auto p : {&image, &pattern})
        for (int y = 0; y < p->rows; ++y)
            for (int x = 0; x < p->cols; ++x) p->ptr(y)[x] = uint8_t(rng());
    for (auto metric : {M::NCC, M::ZNCC}) {
        auto m = matchTemplate(image, pattern, metric);
        double best = -2;
        for (int y = 0; y <= image.rows - pattern.rows; ++y)
            for (int x = 0; x <= image.cols - pattern.cols; ++x) {
                double a = 0, b = 0, aa = 0, bb = 0, ab = 0;
                if (metric == M::ZNCC) {
                    for (int i = 0; i < 5; ++i)
                        for (int j = 0; j < 7; ++j) {
                            a += image.ptr(y + i)[x + j] / 35.;
                            b += pattern.ptr(i)[j] / 35.;
                        }
                }
                for (int i = 0; i < 5; ++i)
                    for (int j = 0; j < 7; ++j) {
                        double u = image.ptr(y + i)[x + j] - a, v = pattern.ptr(i)[j] - b;
                        aa += u * u;
                        bb += v * v;
                        ab += u * v;
                    }
                double score = ab / std::sqrt(aa * bb);
                CHECK(std::abs(m.response.at<double>(y, x) - score) < 1e-12);
                best = std::max(best, score);
            }
        CHECK(std::abs(m.score - best) < 1e-12);
        Mat zero = Mat::zeros(5, 7, U8C1);
        auto invalid = matchTemplate(image, zero, metric);
        CHECK(!invalid.bounds.width && std::isnan(invalid.score));
        CHECK(std::isnan(invalid.response.at<double>(0, 0)));
        CHECK(std::isnan(matchTemplate(zero, pattern, metric).score));
    }
    Mat flat(9, 9, U8C1, 50);
    CHECK(std::isnan(matchTemplate(flat, flat, M::ZNCC).score));
    CHECK(matchTemplate(flat, flat, M::NCC).score == 1);
    Mat a(1, 4, U8C1, 0), b(1, 2, U8C1, 0);
    a.ptr(0)[2] = 20;
    b.ptr(0)[1] = 10;
    auto mixed = matchTemplate(a, b, M::ZNCC);
    CHECK(std::isnan(mixed.response.at<double>(0, 0)));
    CHECK(mixed.bounds.x == 1 && mixed.score == 1 && mixed.response.at<double>(0, 2) == -1);
}

static void checkPyramid() {
    using M = TemplateMetric;
    std::mt19937 rng(741);
    Mat image(71, 99, U8C1);
    for (int y = 0; y < image.rows; ++y)
        for (int x = 0; x < image.cols; ++x) image.ptr(y)[x] = uint8_t(rng() % 100);
    for (auto metric : {M::SAD, M::SSD, M::NCC, M::ZNCC}) {
        for (Point p : {Point{0, 0}, Point{67, 40}, Point{35, 17}}) {
            auto pattern = image.roi({p.x, p.y, 32, 31});
            comparePeak(image, pattern, metric);
            auto exact = matchTemplate(image, pattern, metric);
            for (int level : {0, 1, 2}) {
                auto m = matchTemplatePyramid(image, pattern, metric, level);
                CHECK(m.bounds.x == p.x && m.bounds.y == p.y && m.score == exact.score);
            }
        }
    }
    auto patch = image.roi({19, 23, 31, 29});
    for (auto metric : {M::NCC, M::ZNCC}) {
        auto pattern = patch.clone();
        for (int i = 0; i < pattern.rows; ++i)
            for (int j = 0; j < pattern.cols; ++j)
                pattern.ptr(i)[j] = 2 * patch.ptr(i)[j] + (metric == M::ZNCC ? 35 : 0);
        auto m = matchTemplatePyramid(image, pattern, metric);
        CHECK(m.bounds.x == 19 && m.bounds.y == 23 && m.score == 1);
    }
    CHECK_THROWS(matchTemplatePyramid(image, patch, M::SSD, -1));
    CHECK_THROWS(matchTemplatePyramid(image, patch, M::SSD, 1, -1));
    auto flat = image.roi({3, 2, 64, 48});
    auto probe = patch.clone();
    flat.setTo(80);
    for (auto metric : {M::SAD, M::SSD, M::NCC, M::ZNCC}) comparePeak(flat, probe, metric);
    auto invalid = matchTemplatePyramid(flat, probe, M::ZNCC);
    CHECK(!invalid.bounds.width && std::isnan(invalid.score));
    CHECK(matchTemplatePyramid(flat, probe, M::NCC).bounds.width == probe.cols);
    flat.ptr(47)[63] = 81;
    auto corner = flat.roi({33, 19, 31, 29});
    CHECK(matchTemplatePyramid(flat, corner, M::ZNCC, 0).score == 1);
    image.setTo(0);
    CHECK(std::isnan(matchTemplatePyramid(image, patch, M::ZNCC).score));
}

int main() {
    checkCorrelation();
    checkPyramid();
    Mat image(2, 3, U8C1), pattern(1, 2, U8C1);
    for (int i = 0; i < 6; ++i) image.ptr(i / 3)[i % 3] = i;
    pattern.ptr(0)[0] = 2;
    pattern.ptr(0)[1] = 3;
    auto sad = matchTemplate(image, pattern, TemplateMetric::SAD);
    auto ssd = matchTemplate(image, pattern, TemplateMetric::SSD);
    // 第一行差值为 (-2,-2)、(-1,-1)，第二行为 (1,1)、(2,2)。
    for (int i = 0; i < 4; ++i) {
        double d = i == 0 || i == 3 ? 2 : 1;
        CHECK(sad.response.at<double>(i / 2, i % 2) == 2 * d);
        CHECK(ssd.response.at<double>(i / 2, i % 2) == 2 * d * d);
    }
    CHECK(sad.bounds.x == 1 && sad.bounds.y == 0);
    std::mt19937 rng(414);
    for (auto metric : {TemplateMetric::SAD, TemplateMetric::SSD}) {
        for (int k = 0; k < 30; ++k) {
            Mat a(14, 21, U8C1), b(9, 13, U8C1);
            for (auto p : {&a, &b})
                for (int y = 0; y < p->rows; ++y)
                    for (int x = 0; x < p->cols; ++x) p->ptr(y)[x] = uint8_t(rng());
            reference(a.roi({2, 1, 17, 12}), b.roi({1, 1, 1 + k % 11, 1 + k % 7}), metric);
        }
        Mat white(300, 300, U8C1, 255), black = Mat::zeros(300, 300, U8C1);
        reference(white, black, metric); // SSD 超过 32 位无符号整数
        reference(black, black.roi({0, 0, 1, 1}), metric);
        for (int y : {0, 9})
            for (int x : {0, 12}) {
                auto roi = Mat::zeros(15, 20, U8C1).roi({2, 3, 15, 11});
                auto patch = roi.roi({x, y, 3, 2});
                patch.setTo(255);
                auto m = matchTemplate(roi, patch, metric);
                CHECK(m.bounds.x == x && m.bounds.y == y && m.score == 0);
            }
        CHECK_THROWS(matchTemplate({}, pattern, metric));
        CHECK_THROWS(matchTemplate(image, {}, metric));
        CHECK_THROWS(matchTemplate(pattern, image, metric));
        CHECK_THROWS(matchTemplate(image, Mat(1, 1, F32C1), metric));
        CHECK_THROWS(matchTemplate(Mat(2, 3, U8C3), pattern, metric));
    }
    CHECK_THROWS(matchTemplate(image, pattern, static_cast<TemplateMetric>(99)));
    return testResult("test_template_match");
}
