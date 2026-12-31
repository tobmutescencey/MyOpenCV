#include <cmath>
#include <filesystem>
#include <iostream>
#include <mycv/highgui/highgui.hpp>
#include <mycv/imgproc/draw.hpp>
#include <mycv/io/video.hpp>
#include <mycv/perception.hpp>
#include <stdexcept>

using namespace mycv;

int main(int argc, char **argv) try {
    if (argc > 3)
        throw std::runtime_error(
            "用法：sample_object_tracker [视频文件 或 --camera] [模型.pgm 或 模型.mycv]");
    VideoCapture input;
    bool camera = argc < 2 || std::string(argv[1]) == "--camera";
    if (!(camera ? input.open(0) : input.open(argv[1]))) throw std::runtime_error("无法打开输入");
    const std::string window = "MyOpenCV | Drag or click | R: select | S: save | Q: quit";
    const std::string file = argc == 3 ? argv[2] : "";
    ObjectTracker tracker;
    if (argc == 3 && std::filesystem::exists(file)) tracker.setModel(TargetModel::load(file));
    bool select = !tracker.ready();
    bool overflow = false;
    Mat frame;
    std::cout << "左键拖框或单击，R 重选，S 保存模板，Q 或 Esc 退出。\n";
    for (;;) {
        if (!input.read(frame)) {
            if (input.eof()) break;
            throw std::runtime_error("读取输入帧失败");
        }
        while (select) {
            auto box = selectROI(window, frame, 1);
            if (!box) {
                destroyAllWindows();
                return 0;
            }
            bool click = box->width == 1 && box->height == 1;
            select =
                click ? !tracker.selectAt(frame, {box->x, box->y}) : !tracker.select(frame, *box);
            if (select)
                std::cerr << "未识别到彩色标记或纹理不足，请重新选择。\n";
            else
                std::cout << (tracker.model().color() ? "颜色与形状跟踪\n" : "纹理跟踪\n");
        }
        bool expired = tracker.expired();
        auto result = tracker.update(frame);
        const auto &report = tracker.colorReport();
        if (report && report->overflow && !overflow)
            std::cerr << "候选过多（" << report->candidates << "），本帧无法确定目标。\n";
        overflow = report && report->overflow;
        if (!expired && tracker.expired()) std::cout << "目标已丢失，按 R 重新选择。\n";
        if (result.valid()) {
            auto &corners = result.track->corners;
            auto pixel = [](Point2f p) {
                return Point{int(std::lround(p.x)), int(std::lround(p.y))};
            };
            for (int i = 0; i < 4; ++i)
                line(frame, pixel(corners[i]), pixel(corners[(i + 1) % 4]), {0, 255, 0}, 2);
            circle(frame, pixel(result.track->center), 3, {0, 255, 255}, -1);
        }
        imshow(window, frame);
        int key = waitKey(1);
        if (key == 27 || key == 'q') break;
        if (key == 'r') select = true;
        if (key == 's') {
            auto model = tracker.model();
            auto ext = model.color() ? ".mycv" : ".pgm";
            auto path = std::filesystem::path(file.empty() ? "workpiece" : file);
            path.replace_extension(ext);
            if (std::filesystem::exists(path))
                std::cerr << "文件已存在，未覆盖 " << path << '\n';
            else {
                model.save(path.string());
                std::cout << "已保存 " << path << '\n';
            }
        }
    }
    destroyAllWindows();
    return 0;
} catch (const std::exception &e) {
    destroyAllWindows();
    std::cerr << e.what() << '\n';
    return 1;
}
