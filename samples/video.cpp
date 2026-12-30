#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <mycv/mycv.hpp>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) try {
    if (argc < 2 || argc > 4 || (argc == 4 && std::string(argv[3]) != "--stabilize")) {
        std::cerr << "用法：sample_video 输入视频 [输出视频 [--stabilize]]\n";
        return 1;
    }
    mycv::VideoCapture source(argv[1]);
    if (!source.isOpened()) throw std::runtime_error("无法打开输入视频");
    std::cout << source.width() << " x " << source.height() << ", " << source.fps() << " FPS";
    if (source.frameCount()) std::cout << ", " << source.frameCount() << " 帧";
    std::cout << '\n';
    bool exporting = argc >= 3;
    if (exporting && std::filesystem::exists(argv[2]))
        throw std::runtime_error("输出路径已存在，请指定新文件");
    if (exporting && source.fps() <= 0) throw std::runtime_error("缺少有效帧率，无法导出");
    if (!exporting) std::cout << "空格暂停或继续，A/D 前后跳转约一秒，Q/Esc 退出\n";
    mycv::Mat frame, stable;
    mycv::VideoWriter writer;
    mycv::VideoStabilizer stabilizer;
    using Clock = std::chrono::steady_clock;
    auto interval = std::chrono::duration<double>(1.0 / (source.fps() > 0 ? source.fps() : 25));
    auto deadline = Clock::now() + interval;
    int64_t written = 0;
    while (source.read(frame)) {
        if (exporting) {
            if (!writer.isOpened() && !writer.open(argv[2], source.fps(), {frame.cols, frame.rows}))
                throw std::runtime_error("无法创建输出视频，请检查扩展名、编码器和尺寸");
            if (argc == 4) stabilizer.process(frame, stable);
            if (!writer.write(argc == 4 ? stable : frame))
                throw std::runtime_error("视频帧编码失败");
            ++written;
            continue;
        }
        mycv::imshow("MyOpenCV Video", frame);
        auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now());
        int key = mycv::waitKey(int(std::clamp<int64_t>(ms.count(), 1, 10000)));
        deadline += interval;
        if (key == ' ') {
            key = mycv::waitKey();
            deadline = Clock::now() + interval;
        }
        if (key == 'q' || key == 27) break;
        if (key == 'a' || key == 'd') {
            int64_t step = std::max<int64_t>(1, std::llround(source.fps()));
            int64_t target =
                std::max<int64_t>(0, source.position() - 1 + (key == 'a' ? -step : step));
            if (source.frameCount()) target = std::min(target, source.frameCount() - 1);
            if (!source.seekFrame(target)) std::cerr << "跳转失败\n";
            deadline = Clock::now() + interval;
        }
    }
    if (!writer.release()) throw std::runtime_error("写入文件尾失败");
    if (!source.eof() && frame.empty()) throw std::runtime_error("视频解码失败");
    if (exporting) {
        if (!written) throw std::runtime_error("输入无可用视频帧");
        std::cout << "已导出 " << written << " 帧，无音频\n";
    } else {
        mycv::destroyAllWindows();
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
