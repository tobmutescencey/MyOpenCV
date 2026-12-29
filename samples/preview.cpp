#include <mycv/mycv.hpp>
#include <cmath>
#include <deque>
#include <iostream>
#include <string>

// 单应模型只适用于近似平面的场景。至少八个内点才显示参考帧的投影边界。
static void drawMatches(mycv::Mat &frame, const mycv::BinaryFeatures &reference,
                        const mycv::BinaryFeatures &current, bool robust) {
    mycv::BFMatcher matcher(mycv::NORM_HAMMING, true);
    std::vector<mycv::Point2f> src, dst;
    for (auto m : matcher.match(reference.descriptors, current.descriptors)) {
        if (m.distance > 48) continue;
        src.push_back(reference.points[m.queryIdx]);
        dst.push_back(current.points[m.trainIdx]);
    }
    mycv::Mat mask, h;
    if (robust) {
        if (src.size() < 8) return;
        h = mycv::findHomography(src, dst, mycv::RANSAC, 3, mask, 250);
        if (h.empty() || mycv::sum(mask)[0] < 8) return;
    }
    for (size_t i = 0; i < src.size(); ++i) {
        if (robust && !mask.ptr(int(i))[0]) continue;
        mycv::Point p{int(src[i].x), int(src[i].y)}, q{int(dst[i].x), int(dst[i].y)};
        mycv::line(frame, p, q, {0, 180, 255});
        mycv::circle(frame, q, 3, {0, 255, 0});
    }
    if (!robust) return;
    mycv::Point corners[4];
    double first = 0;
    for (int i = 0; i < 4; ++i) {
        int x = i == 1 || i == 2 ? frame.cols - 1 : 0;
        int y = i >= 2 ? frame.rows - 1 : 0;
        auto dot = [&](int row) {
            auto r = h.ptr<double>(row);
            return r[0] * x + r[1] * y + r[2];
        };
        double w = dot(2);
        if (!i) first = w;
        if (w * first <= 0) return;
        double u = dot(0) / w, v = dot(1) / w;
        if (!(std::abs(u) < 10.0 * frame.cols && std::abs(v) < 10.0 * frame.rows)) return;
        corners[i] = {int(std::lround(u)), int(std::lround(v))};
    }
    for (int i = 0; i < 4; ++i)
        mycv::line(frame, corners[i], corners[(i + 1) % 4], {255, 220, 0}, 2);
}

// 保存最近 24 帧轨迹，用反向跟踪剔除不一致的点。
struct FlowPreview {
    using Trail = std::deque<mycv::Point2f>;
    mycv::Mat previous;
    std::vector<Trail> trails;

    void draw(mycv::Mat &frame, const mycv::Mat &gray) {
        using namespace mycv;
        if (previous.rows != gray.rows || previous.cols != gray.cols) trails.clear();
        if (!trails.empty()) {
            std::vector<Point2f> from, to, back;
            for (const auto &trail : trails) from.push_back(trail.back());
            std::vector<uint8_t> forward, reverse;
            std::vector<float> error, reverseError;
            calcOpticalFlowPyrLK(previous, gray, from, to, forward, error);
            calcOpticalFlowPyrLK(gray, previous, to, back, reverse, reverseError);
            std::vector<Trail> kept;
            for (size_t i = 0; i < trails.size(); ++i) {
                if (!forward[i] || !reverse[i] || error[i] > 25 ||
                    std::hypot(from[i].x - back[i].x, from[i].y - back[i].y) > 1)
                    continue;
                trails[i].push_back(to[i]);
                if (trails[i].size() > 24) trails[i].pop_front();
                kept.push_back(std::move(trails[i]));
            }
            trails = std::move(kept);
        }
        if (trails.size() < 60) {
            for (auto p : goodFeaturesToTrack(gray, 160, .015, 14)) {
                bool close = false;
                for (const auto &trail : trails) {
                    auto q = trail.back();
                    if (std::hypot(p.x - q.x, p.y - q.y) < 14) {
                        close = true;
                        break;
                    }
                }
                if (!close) trails.push_back({p});
                if (trails.size() == 100) break;
            }
        }
        auto point = [](Point2f p) { return Point{int(std::lround(p.x)), int(std::lround(p.y))}; };
        for (const auto &trail : trails) {
            for (size_t j = 1; j < trail.size(); ++j) {
                double intensity = double(j) / trail.size();
                line(frame, point(trail[j-1]), point(trail[j]),
                     {255, 80 + 175 * intensity, 30}, 2);
            }
            circle(frame, point(trail.back()), 3, {45, 210, 255}, -1);
        }
        gray.copyTo(previous);
    }
};

// 合成一组平移及转动的标记，让没有摄像头的环境也能演示轨迹。
static mycv::Mat motionFrame(int index) {
    using namespace mycv;
    Mat frame(480, 640, U8C3, Scalar(36, 24, 16));
    double t = index * .035;
    for (int i = 0; i < 24; ++i) {
        double a = t + i * .65;
        int x = int(90 + 92 * (i % 6) + 34 * std::cos(a));
        int y = int(77 + 105 * (i / 6) + 32 * std::sin(a));
        double angle = (i % 2 ? -t : t) + i;
        Point corners[4];
        for (int j = 0; j < 4; ++j) {
            double u = angle + j * std::acos(-1.) / 2;
            corners[j] = {x + int(std::round(19 * std::cos(u))),
                          y + int(std::round(19 * std::sin(u)))};
        }
        for (int j = 0; j < 4; ++j)
            line(frame, corners[j], corners[(j+1)%4], {175, 160, 145}, 2);
        circle(frame, {x, y}, 4, {95, 95, 95}, -1);
    }
    return frame;
}

int main(int argc, char **argv) try {
    // 可指定帧数用于短时测试，默认一直预览。
    bool demo = argc > 1 && std::string(argv[1]) == "--flow";
    int limitIndex = demo ? 2 : 1;
    int limit = argc > limitIndex ? std::stoi(argv[limitIndex]) : 0;
    int mode = demo ? 7 : (argc > 2 ? std::stoi(argv[2]) : 0);
    if (mode < 0 || mode > 7 || limit < 0) {
        std::cerr << "用法：sample_preview [帧数，0 不限] [模式 0-7] 或 sample_preview --flow [帧数]\n";
        return 1;
    }
    std::cout << "0 原图  1 Shi-Tomasi  2 Harris  3 FAST-9  4 BRIEF 匹配  5 ORB 匹配  6 ORB + RANSAC  7 光流轨迹  空格重置  Q/Esc 退出\n";
    mycv::VideoCapture camera;
    if (!demo && !camera.open(0)) {
        std::cerr << "无法打开 /dev/video0\n";
        return 1;
    }
    mycv::Mat frame, gray;
    mycv::BinaryFeatures reference;
    FlowPreview flow;
    int index = 0;
    while (true) {
        if (demo) frame = motionFrame(index++);
        else if (!camera.read(frame)) {
            std::cerr << "摄像头读取失败\n";
            return 1;
        }
        if (mode) {
            mycv::cvtColor(frame, gray, mycv::COLOR_BGR2GRAY);
            if (mode == 7) {
                flow.draw(frame, gray);
            } else if (mode >= 4) {
                mycv::BinaryFeatures current;
                if (mode >= 5)
                    current = mycv::orb(gray, 250, 1.2, 5);
                else
                    current = mycv::brief(gray, mycv::goodFeaturesToTrack(gray, 200, .01, 10));
                if (reference.descriptors.empty()) reference = current;
                drawMatches(frame, reference, current, mode == 6);
            } else {
                auto points = mode == 3 ? mycv::fast(gray, 30)
                                        : mycv::goodFeaturesToTrack(gray, 200, .01, 10, {}, 3, mode == 2);
                for (auto p : points)
                    mycv::circle(frame, {int(p.x), int(p.y)}, 3, {0, 255, 0});
            }
        }
        mycv::imshow("MyOpenCV", frame);
        int key = mycv::waitKey(demo ? 20 : 1);
        if (key >= '0' && key <= '7' && mode != key - '0') {
            mode = key - '0';
            reference = {};
            flow = {};
        }
        if (key == ' ') {
            reference = {};
            flow = {};
        }
        if (key == 27 || key == 'q' || (limit > 0 && --limit == 0)) break;
    }
    if (mode == 7) {
        size_t full = 0;
        for (const auto &trail : flow.trails)
            if (trail.size() == 24) ++full;
        std::cout << "当前跟踪 " << flow.trails.size() << " 点，连续 24 帧 " << full << " 点\n";
    }
    mycv::destroyAllWindows();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
