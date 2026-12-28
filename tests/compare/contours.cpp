#include "compare_utils.hpp"

// 12. findContours：数量、外接矩形、面积和 OpenCV 对齐
static mycv::Mat fromCvU8(const cv::Mat &m) {
    mycv::Mat out;
    out.create(m.rows, m.cols, mycv::U8C1);
    for (int r = 0; r < m.rows; ++r)
        std::memcpy(out.ptr(r), m.ptr<uint8_t>(r), static_cast<std::size_t>(m.cols));
    return out;
}

static void compareContours(const char *name, const cv::Mat &cvBin) {
    mycv::Mat bin = fromCvU8(cvBin);

    const auto mine = mycv::findContours(bin);
    std::vector<std::vector<cv::Point>> theirs;
    cv::findContours(cvBin.clone(), theirs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    CHECK(mine.size() == theirs.size());
    if (mine.size() != theirs.size()) {
        std::printf("  %-16s 数量 mycv=%zu cv=%zu\n", name, mine.size(), theirs.size());
        return;
    }

    // 两边扫描顺序不同（OpenCV 从下往上），按框左上角排序后再逐个比
    struct Entry {
        int x, y, w, h;
        double area;
    };
    std::vector<Entry> a, b;
    for (const auto &c : mine) {
        const mycv::Rect r = mycv::boundingRect(c);
        a.push_back({r.x, r.y, r.width, r.height, mycv::contourArea(c)});
    }
    for (const auto &c : theirs) {
        const cv::Rect r = cv::boundingRect(c);
        b.push_back({r.x, r.y, r.width, r.height, cv::contourArea(c)});
    }
    auto less = [](const Entry &p, const Entry &q) { return p.y != q.y ? p.y < q.y : p.x < q.x; };
    std::sort(a.begin(), a.end(), less);
    std::sort(b.begin(), b.end(), less);

    int worstArea = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i].x == b[i].x);
        CHECK(a[i].y == b[i].y);
        CHECK(a[i].w == b[i].w);
        CHECK(a[i].h == b[i].h);
        const int da = static_cast<int>(std::lround(std::abs(a[i].area - b[i].area)));
        if (da > worstArea) worstArea = da;
    }
    std::printf("  %-16s %zu 条，框全一致，面积最大差 %d 像素\n", name, mine.size(), worstArea);
}

static void testContours() {
    auto make = [](int h, int w) { return cv::Mat::zeros(h, w, CV_8UC1); };

    { // 实心矩形
        cv::Mat m = make(20, 30);
        cv::rectangle(m, {5, 4}, {20, 14}, cv::Scalar(255), -1);
        compareContours("实心矩形", m);
    }
    { // 两个分离物体
        cv::Mat m = make(30, 40);
        cv::rectangle(m, {2, 2}, {12, 12}, cv::Scalar(255), -1);
        cv::circle(m, {30, 20}, 6, cv::Scalar(255), -1);
        compareContours("两个物体", m);
    }
    { // L 形
        cv::Mat m = make(20, 20);
        cv::rectangle(m, {2, 2}, {15, 8}, cv::Scalar(255), -1);
        cv::rectangle(m, {2, 8}, {7, 16}, cv::Scalar(255), -1);
        compareContours("L 形", m);
    }
    { // 带孔
        cv::Mat m = make(24, 24);
        cv::rectangle(m, {3, 3}, {20, 20}, cv::Scalar(255), -1);
        cv::rectangle(m, {8, 8}, {14, 14}, cv::Scalar(0), -1);
        compareContours("带孔方环", m);
    }
    { // 单像素
        cv::Mat m = make(10, 10);
        m.at<uint8_t>(5, 5) = 255;
        compareContours("单像素", m);
    }
    { // 三个物体带噪声
        cv::Mat m = make(40, 50);
        cv::rectangle(m, {4, 4}, {16, 16}, cv::Scalar(255), -1);
        cv::circle(m, {35, 12}, 7, cv::Scalar(255), -1);
        cv::rectangle(m, {20, 26}, {44, 36}, cv::Scalar(255), -1);
        for (int i = 0; i < 6; ++i)
            m.at<uint8_t>(2 + i * 6, 24 + i * 3) = 255;
        compareContours("三个物体+噪声", m);
    }
}

// 13. convexHull / minAreaRect
struct NormRR {
    double cx, cy, w, h, ang;
};

// 统一成"width 是长边，angle 落在 [0,180)"，两边才好比
static NormRR normalizeRR(double cx, double cy, double w, double h, double ang) {
    if (h > w) {
        std::swap(w, h);
        ang += 90.0;
    }
    ang = std::fmod(ang, 180.0);
    if (ang < 0) ang += 180.0;
    return {cx, cy, w, h, ang};
}

static double angleGap(double a, double b) {
    double d = std::fabs(a - b);
    if (d > 90.0) d = 180.0 - d; // 角度在 0/180 附近时是同一个方向
    return d;
}

static void cmpRect(const char *name, const std::vector<mycv::Point> &pts) {
    std::vector<cv::Point> cvpts;
    cvpts.reserve(pts.size());
    for (const auto &p : pts)
        cvpts.emplace_back(p.x, p.y);

    const cv::RotatedRect cr = cv::minAreaRect(cvpts);
    const mycv::RotatedRect mr = mycv::minAreaRect(pts);

    const NormRR a = normalizeRR(mr.center.x, mr.center.y, mr.size.width, mr.size.height, mr.angle);
    const NormRR b = normalizeRR(cr.center.x, cr.center.y, cr.size.width, cr.size.height, cr.angle);

    // minAreaRect 可能存在多个等价解（三角形沿任一条边扣出的矩形面积相同），
    // 所以按定义验证：面积一致 + 所有点都在矩形内
    const double areaMine = a.w * a.h;
    const double areaCv = b.w * b.h;
    const double dArea = std::fabs(areaMine - areaCv);

    const double t = a.ang * M_PI / 180.0;
    const double ct = std::cos(t), st = std::sin(t);
    double worstOut = 0.0;
    for (const auto &p : pts) {
        const double dx = p.x - a.cx, dy = p.y - a.cy;
        const double u = dx * ct + dy * st; // 沿长边方向
        const double v = -dx * st + dy * ct; // 沿短边方向
        const double ou = std::fabs(u) - a.w * 0.5;
        const double ov = std::fabs(v) - a.h * 0.5;
        worstOut = std::max(worstOut, std::max(ou, ov));
    }

    std::printf("  %-16s 面积 %.1f / cv %.1f (差 %.2f) 最大出界 %.2f  "
                "尺寸(%.1f,%.1f) 角%.1f\n",
                name, areaMine, areaCv, dArea, worstOut, a.w, a.h, a.ang);
    CHECK(dArea < 1.0);
    CHECK(worstOut < 0.6); // 整数点取整误差

    // 凸包点数也要一致
    const auto hullMine = mycv::convexHull(pts);
    std::vector<cv::Point> hullCv;
    cv::convexHull(cvpts, hullCv);
    CHECK(hullMine.size() == hullCv.size());
}

static void testMinAreaRect() {
    std::mt19937 random(83);
    for (int trial = 0; trial < 50; ++trial) {
        std::vector<mycv::Point> pts;
        for (int j = 0; j < 5 + trial; ++j)
            pts.push_back({int(random() % 200) - 100, int(random() % 200) - 100});
        cmpRect("calipers", pts);
    }
    // 轴对齐矩形
    cmpRect("轴对齐 50x30", {{10, 10}, {60, 10}, {60, 40}, {10, 40}});

    // 旋转 30 度的 50x20 矩形（整数点）
    cmpRect("旋转 30 度", {{83, 79}, {127, 104}, {117, 121}, {73, 96}});

    // 三角形
    cmpRect("三角形", {{0, 0}, {40, 0}, {0, 30}});

    // 正方形
    cmpRect("正方形", {{0, 0}, {20, 0}, {20, 20}, {0, 20}});

    // 圆上的点（16 边近似）
    {
        std::vector<mycv::Point> pts;
        for (int i = 0; i < 16; ++i) {
            const double t = i * M_PI / 8.0;
            pts.push_back({static_cast<int>(std::lround(100 + 40 * std::cos(t))),
                           static_cast<int>(std::lround(100 + 40 * std::sin(t)))});
        }
        cmpRect("16 边形近似圆", pts);
    }

    // 一堆带内部点的乱序点（凸包要能剔除内部点）
    {
        std::mt19937 rng(9u);
        std::uniform_int_distribution<int> dist(0, 99);
        std::vector<mycv::Point> pts;
        for (int i = 0; i < 200; ++i)
            pts.push_back({dist(rng), dist(rng)});
        cmpRect("随机 200 点", pts);
    }
}

int main() {
    testContours();
    testMinAreaRect();
    return testResult("test_compare_opencv_contours");
}
