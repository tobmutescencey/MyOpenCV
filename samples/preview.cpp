#include <mycv/mycv.hpp>
#include <cmath>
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

int main(int argc, char **argv) try {
    // 可指定帧数用于短时测试，默认一直预览。
    int limit = argc > 1 ? std::stoi(argv[1]) : 0;
    int mode = argc > 2 ? std::stoi(argv[2]) : 0;
    if (mode < 0 || mode > 6 || limit < 0) {
        std::cerr << "用法：sample_preview [帧数，0 不限] [模式 0-6]\n";
        return 1;
    }
    std::cout << "0 原图  1 Shi-Tomasi  2 Harris  3 FAST-9  4 BRIEF 匹配  5 ORB 匹配  6 ORB + RANSAC  空格重设参考帧  Q/Esc 退出\n";
    mycv::VideoCapture camera(0);
    if (!camera.isOpened()) {
        std::cerr << "无法打开 /dev/video0\n";
        return 1;
    }
    mycv::Mat frame, gray;
    mycv::BinaryFeatures reference;
    while (true) {
        if (!camera.read(frame)) {
            std::cerr << "摄像头读取失败\n";
            return 1;
        }
        if (mode) {
            mycv::cvtColor(frame, gray, mycv::COLOR_BGR2GRAY);
            if (mode >= 4) {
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
        int key = mycv::waitKey(1);
        if (key >= '0' && key <= '6' && mode != key - '0') {
            mode = key - '0';
            reference = {};
        }
        if (key == ' ') reference = {};
        if (key == 27 || key == 'q' || (limit > 0 && --limit == 0)) break;
    }
    mycv::destroyAllWindows();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
