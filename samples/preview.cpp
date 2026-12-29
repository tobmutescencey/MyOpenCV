#include <mycv/mycv.hpp>
#include <iostream>

int main(int argc, char **argv) try {
    // 可指定帧数用于短时测试，默认一直预览。
    int limit = argc > 1 ? std::stoi(argv[1]) : 0;
    mycv::VideoCapture camera(0);
    if (!camera.isOpened()) {
        std::cerr << "无法打开 /dev/video0\n";
        return 1;
    }
    mycv::Mat frame;
    while (true) {
        if (!camera.read(frame)) {
            std::cerr << "摄像头读取失败\n";
            return 1;
        }
        mycv::imshow("MyOpenCV", frame);
        int key = mycv::waitKey(1);
        if (key == 27 || key == 'q' || (limit > 0 && --limit == 0)) break;
    }
    mycv::destroyAllWindows();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
