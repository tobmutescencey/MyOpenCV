#include <mycv/mycv.hpp>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) try {
    if (argc < 4) {
        std::cerr << "用法：sample_calibrate 每行内角点数 每列内角点数 方格边长mm [照片...]\n";
        return 1;
    }
    mycv::Size pattern{std::stoi(argv[1]), std::stoi(argv[2])}, size{};
    double square = std::stod(argv[3]);
    if (pattern.width < 3 || pattern.height < 3 || !(square > 0))
        throw std::invalid_argument("请检查棋盘规格");
    std::vector<std::vector<mycv::Point2f>> views;
    std::vector<mycv::Point2f> corners;
    auto detect = [&](const mycv::Mat &image) {
        if (size.width && (image.cols != size.width || image.rows != size.height))
            throw std::runtime_error("所有图像必须使用相同分辨率");
        size = {image.cols, image.rows};
        return mycv::findChessboardCorners(image, pattern, corners);
    };
    if (argc == 4) {
        mycv::VideoCapture cap(0);
        if (!cap.isOpened()) throw std::runtime_error("无法打开摄像头");
        std::cout << "空格采纳当前角点，U 撤销，C 计算，Esc 或 Q 退出。不会保存照片。\n";
        mycv::Mat frame;
        for (;;) {
            if (!cap.read(frame)) throw std::runtime_error("读取失败");
            bool found = detect(frame);
            for (auto p : corners)
                mycv::circle(frame, {int(p.x), int(p.y)}, 3, {0, 255, 0});
            mycv::imshow("MyOpenCV Calibration", frame);
            int key = mycv::waitKey(1);
            if (key == 'q' || key == 27) return 0;
            if (key == ' ' && found) views.push_back(corners);
            if (key == 'u' && !views.empty()) views.pop_back();
            if (key == ' ' || key == 'u') std::cout << "已采纳 " << views.size() << " 组\n";
            if (key == 'c') {
                if (views.size() >= 3) break;
                std::cout << "请至少采集三组不同倾角的棋盘\n";
            }
        }
        mycv::destroyAllWindows();
    } else {
        for (int i = 4; i < argc; ++i) {
            if (detect(mycv::imread(argv[i]))) views.push_back(corners);
            else std::cerr << "未检测到完整棋盘，跳过 " << argv[i] << '\n';
        }
    }
    mycv::CalibrationResult result;
    if (!mycv::calibrateCamera(views, size, pattern, square, result))
        throw std::runtime_error("标定失败，请补充不同倾角的完整棋盘图像");
    auto c = result.camera;
    std::cout << std::setprecision(10) << size.width << " x " << size.height << ", "
              << views.size() << " views\nfx fy cx cy  " << c.fx << ' ' << c.fy << ' '
              << c.cx << ' ' << c.cy << "\nk1 k2 p1 p2 k3  " << c.k1 << ' ' << c.k2
              << ' ' << c.p1 << ' ' << c.p2 << ' ' << c.k3 << "\nRMS (px)  " << result.rms << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
