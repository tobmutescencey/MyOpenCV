// 仅使用纹理。按命令行顺序读取同尺寸图像，标准输出为逐帧 CSV。
#include <charconv>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <mycv/io/image.hpp>
#include <mycv/perception.hpp>
#include <stdexcept>
#include <string>

namespace {
int number(const char *text) {
    int n;
    const char *end = text + std::char_traits<char>::length(text);
    auto result = std::from_chars(text, end, n);
    if (result.ec != std::errc{} || result.ptr != end || n < 0)
        throw std::invalid_argument("框选参数必须为非负整数");
    return n;
}
} // namespace

int main(int argc, char **argv) try {
    using namespace mycv;
    ObjectTrackerOptions options;
    if (argc > 1 &&
        (std::string(argv[1]) == "--similarity" || std::string(argv[1]) == "--robust")) {
        options.texture.robustRecovery = std::string(argv[1]) == "--robust";
        options.texture.searchSimilarity = true;
        --argc;
        ++argv;
    }
    if (argc < 4 || (std::string(argv[1]) != "--model" && std::string(argv[1]) != "--roi"))
        throw std::invalid_argument("用法 sample_texture_replay [--similarity | --robust] [--roi x "
                                    "y w h [--save 新模板.pgm] | --model 模板.pgm] 图像...");
    ObjectTracker tracker(options);
    int first = 3;
    Rect roi{};
    std::string save;
    if (std::string(argv[1]) == "--model") {
        auto model = TargetModel::load(argv[2]);
        if (model.color()) throw std::invalid_argument("请提供灰度纹理模板");
        tracker.setModel(model);
    } else {
        if (argc < 7) throw std::invalid_argument("请指定框选区域和图像");
        roi = {number(argv[2]), number(argv[3]), number(argv[4]), number(argv[5])};
        first = 6;
        if (std::string(argv[first]) == "--save") {
            if (argc < 9) throw std::invalid_argument("缺少模板路径或图像");
            save = argv[7];
            if (std::filesystem::path(save).extension() != ".pgm" || std::filesystem::exists(save))
                throw std::invalid_argument("请指定尚不存在的 .pgm 模板文件");
            first = 8;
        }
    }
    Size size{};
    const bool pose = options.texture.searchSimilarity;
    std::cout << "frame,state,x_px,y_px" << (pose ? ",angle_deg,scale" : "") << '\n';
    for (int i = first; i < argc; ++i) {
        Mat frame = imread(argv[i]);
        if (i == first) {
            size = {frame.cols, frame.rows};
            if (!tracker.ready()) {
                if (roi.width <= 0 || roi.height <= 0 || roi.x > size.width - roi.width ||
                    roi.y > size.height - roi.height)
                    throw std::invalid_argument("框选区域为空或超出首帧");
                if (!tracker.select(frame, roi)) throw std::runtime_error("纹理不足，请重选区域");
                if (!save.empty()) tracker.model().save(save);
            }
        }
        if (frame.cols != size.width || frame.rows != size.height)
            throw std::invalid_argument("图像尺寸变化，请分段回放");
        auto result = tracker.update(frame);
        std::cout << i - first << ',';
        if (!result.valid()) {
            std::cout << (pose ? "lost,,,,\n" : "lost,,\n");
            continue;
        }
        auto p = result.track->center;
        std::cout << (result.state == TrackState::Reacquired ? "reacquired" : "tracking") << ','
                  << p.x << ',' << p.y;
        if (pose) {
            const auto &corners = result.track->corners;
            double dx = corners[1].x - corners[0].x, dy = corners[1].y - corners[0].y;
            std::cout << ',' << std::atan2(-dy, dx) * 180 / std::acos(-1.) << ','
                      << std::hypot(dx, dy) / (tracker.model().size().width - 1);
        }
        std::cout << '\n';
    }
} catch (const std::exception &e) {
    std::cerr << "sample_texture_replay: " << e.what() << '\n';
    return 1;
}
