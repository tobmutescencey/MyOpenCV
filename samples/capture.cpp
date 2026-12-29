#include <mycv/mycv.hpp>
#include <iostream>

int main() {
    mycv::VideoCapture cap(0);
    if (!cap.isOpened()) {
        std::cerr << "无法打开 /dev/video0，请检查设备、访问权限和采集格式\n";
        return 1;
    }
    std::cout << cap.width() << " x " << cap.height() << ", FPS = " << cap.fps() << '\n';
    mycv::Mat frame;
    for (int i = 0; i < 30; ++i) {
        if (!cap.read(frame)) {
            std::cerr << "读取第 " << i + 1 << " 帧失败\n";
            return 1;
        }
    }
    mycv::imwrite("capture.ppm", frame);
}
