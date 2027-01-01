#include <iomanip>
#include <iostream>
#include <mycv/mycv.hpp>
#include <set>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) try {
    if (argc < 4) {
        std::cerr << "用法：sample_calibrate 每行内角点数 每列内角点数 方格边长mm [--save "
                     "内参文件] [标定照片... "
                     "[--validate 验证照片...]]\n";
        return 1;
    }
    mycv::Size pattern{std::stoi(argv[1]), std::stoi(argv[2])}, size{};
    double square = std::stod(argv[3]);
    if (pattern.width < 3 || pattern.height < 3 || !(square > 0))
        throw std::invalid_argument("请检查棋盘规格");
    std::vector<std::vector<mycv::Point2f>> views, validation;
    std::vector<std::string> names;
    std::set<std::string> trainingPaths;
    bool validating = false;
    std::vector<mycv::Point2f> corners;
    auto detect = [&](const mycv::Mat &image) {
        if (size.width && (image.cols != size.width || image.rows != size.height))
            throw std::runtime_error("所有图像必须使用相同分辨率");
        size = {image.cols, image.rows};
        return mycv::findChessboardCorners(image, pattern, corners);
    };
    int firstPhoto = 4;
    std::string output;
    if (argc > 4 && std::string(argv[4]) == "--save") {
        if (argc < 6 || !*argv[5]) throw std::invalid_argument("请指定内参文件");
        output = argv[5];
        firstPhoto = 6;
    }
    if (argc == firstPhoto) {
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
        for (int i = firstPhoto; i < argc; ++i) {
            if (std::string(argv[i]) == "--validate") {
                if (validating || views.empty()) throw std::invalid_argument("请先指定标定照片");
                validating = true;
                continue;
            }
            if (output == argv[i]) throw std::invalid_argument("内参文件与照片路径重复");
            if (validating && trainingPaths.count(argv[i]))
                throw std::invalid_argument("标定与验证照片路径重复：" + std::string(argv[i]));
            if (detect(mycv::imread(argv[i]))) {
                (validating ? validation : views).push_back(corners);
                if (validating)
                    names.emplace_back(argv[i]);
                else
                    trainingPaths.insert(argv[i]);
            } else
                std::cerr << "未检测到完整棋盘，跳过 " << argv[i] << '\n';
        }
    }
    if (validating && validation.empty()) throw std::runtime_error("没有有效验证照片");
    mycv::CalibrationResult result;
    if (!mycv::calibrateCamera(views, size, pattern, square, result))
        throw std::runtime_error("标定失败，请补充不同倾角的完整棋盘图像");
    auto c = result.camera;
    std::cout << std::setprecision(10) << size.width << " x " << size.height << ", " << views.size()
              << " views\nfx fy cx cy  " << c.fx << ' ' << c.fy << ' ' << c.cx << ' ' << c.cy
              << "\nk1 k2 p1 p2 k3  " << c.k1 << ' ' << c.k2 << ' ' << c.p1 << ' ' << c.p2 << ' '
              << c.k3 << "\nRMS (px)  " << result.rms << '\n';
    if (validating) {
        mycv::CalibrationEvaluation report;
        if (!mycv::evaluateCalibration(c, validation, size, pattern, report))
            throw std::runtime_error("验证棋盘位姿求解失败");
        auto print = [](const std::string &name, const mycv::ReprojectionStats &s) {
            std::cout << name << "  n=" << s.count;
            if (s.count)
                std::cout << "  RMS=" << s.rms << " px  max=" << s.maxError << " px";
            else
                std::cout << "  无覆盖";
            std::cout << '\n';
        };
        for (size_t i = 0; i < names.size(); ++i)
            print(names[i], report.perView[i]);
        print("验证集", report.overall);
        print("中心", report.center);
        print("边缘", report.edge);
    }
    if (!output.empty()) mycv::saveCameraCalibration(output, {size, c, result.rms});
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
