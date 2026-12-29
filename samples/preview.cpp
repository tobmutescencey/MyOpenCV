#include <mycv/mycv.hpp>
#include <iostream>
#include <string>

int main(int argc, char **argv) try {
    // 可指定帧数用于短时测试，默认一直预览。
    int limit = argc > 1 ? std::stoi(argv[1]) : 0;
    int mode = argc > 2 ? std::stoi(argv[2]) : 0;
    if (mode < 0 || mode > 4 || limit < 0) {
        std::cerr << "用法：sample_preview [帧数，0 不限] [模式 0-4]\n";
        return 1;
    }
    std::cout << "0 原图  1 Shi-Tomasi  2 Harris  3 FAST-9  4 BRIEF 匹配  空格重设参考帧  Q/Esc 退出\n";
    mycv::VideoCapture camera(0);
    if (!camera.isOpened()) {
        std::cerr << "无法打开 /dev/video0\n";
        return 1;
    }
    mycv::Mat frame, gray;
    mycv::BinaryFeatures reference;
    mycv::BFMatcher matcher(mycv::NORM_HAMMING, true);
    while (true) {
        if (!camera.read(frame)) {
            std::cerr << "摄像头读取失败\n";
            return 1;
        }
        if (mode) {
            mycv::cvtColor(frame, gray, mycv::COLOR_BGR2GRAY);
            auto points = mode == 3 ? mycv::fast(gray, 30)
                                    : mycv::goodFeaturesToTrack(gray, 200, .01, 10, {}, 3, mode == 2);
            if (mode == 4) {
                auto current = mycv::brief(gray, points);
                if (reference.descriptors.empty()) reference = current;
                for (auto m : matcher.match(reference.descriptors, current.descriptors)) {
                    if (m.distance > 48) continue;
                    auto a = reference.points[m.queryIdx], b = current.points[m.trainIdx];
                    mycv::line(frame, {int(a.x), int(a.y)}, {int(b.x), int(b.y)}, {0, 180, 255});
                    mycv::circle(frame, {int(b.x), int(b.y)}, 3, {0, 255, 0});
                }
            } else {
                for (auto p : points)
                    mycv::circle(frame, {int(p.x), int(p.y)}, 3, {0, 255, 0});
            }
        }
        mycv::imshow("MyOpenCV", frame);
        int key = mycv::waitKey(1);
        if (key >= '0' && key <= '4') mode = key - '0';
        if (key == ' ' || mode != 4) reference = {};
        if (key == 27 || key == 'q' || (limit > 0 && --limit == 0)) break;
    }
    mycv::destroyAllWindows();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
