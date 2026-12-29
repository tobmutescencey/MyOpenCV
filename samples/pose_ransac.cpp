#include <cmath>
#include <iostream>
#include <mycv/mycv.hpp>
#include <string>

namespace {
using namespace mycv;
Point rounded(Point2f p) { return {int(std::lround(p.x)), int(std::lround(p.y))}; }

// 仅用模拟坐标，观测点带亚像素扰动，每四个点引入一个误匹配。
Mat render(int frame, bool outliers) {
    const CameraModel camera{700, 705, 400, 300, -.08, .02, .001, -.001};
    double time = frame * .035;
    Vec3d rotation{.42 + .25 * std::sin(time), -.52 + .26 * std::sin(.7 * time),
                   .45 * std::cos(.6 * time)};
    std::vector<Point3f> points;
    for (int z : {-1, 1})
        for (int y : {-1, 1})
            for (int x : {-1, 1})
                points.push_back({x * 90.f, y * 90.f, z * 90.f});
    for (int i = 0; i < 56; ++i) {
        Point3f p{float(i * 73 % 171 - 85), float(i * 47 % 173 - 86), float(i * 53 % 169 - 84)};
        float side = i % 2 ? 90.f : -90.f;
        if (i % 3 == 0) p.x = side;
        if (i % 3 == 1) p.y = side;
        if (i % 3 == 2) p.z = side;
        points.push_back(p);
    }
    auto observations = projectPoints(points, rotation, {0, 0, 620}, camera);
    for (int i = 0; i < int(points.size()); ++i) {
        observations[i].x += .35f * std::sin(i + time);
        observations[i].y += .35f * std::cos(i + time);
        if (outliers && i % 4 == 0) {
            observations[i].x += i % 8 ? 120 : -120;
            observations[i].y += i % 12 ? 90 : -90;
        }
    }
    Vec3d r, t;
    std::vector<int> inliers;
    if (!solvePnPRansac(points, observations, camera, r, t, inliers, 200, 2))
        throw std::runtime_error("位姿求解失败");
    auto projected = projectPoints(points, r, t, camera);
    Mat canvas(600, 800, U8C3, Scalar(32, 22, 15));
    for (int x = 0; x < canvas.cols; x += 40)
        line(canvas, {x, 0}, {x, 599}, {46, 33, 24});
    for (int y = 20; y < canvas.rows; y += 40)
        line(canvas, {0, y}, {799, y}, {46, 33, 24});
    for (int i = 0; i < 8; ++i)
        for (int bit : {1, 2, 4})
            if (!(i & bit))
                line(canvas, rounded(projected[i]), rounded(projected[i | bit]), {205, 164, 98}, 2);
    std::vector<bool> keep(points.size());
    double error = 0;
    for (int i : inliers) {
        keep[i] = true;
        double dx = observations[i].x - projected[i].x, dy = observations[i].y - projected[i].y;
        error += dx * dx + dy * dy;
    }
    for (int i = 0; i < int(points.size()); ++i) {
        Point p = rounded(observations[i]);
        if (keep[i]) {
            circle(canvas, p, 3, {167, 238, 86}, -1);
        } else {
            line(canvas, {p.x - 4, p.y - 4}, {p.x + 4, p.y + 4}, {48, 151, 255}, 2);
            line(canvas, {p.x - 4, p.y + 4}, {p.x + 4, p.y - 4}, {48, 151, 255}, 2);
        }
    }
    drawFrameAxes(canvas, camera, r, t, 155, 4);
    if (frame % 30 == 0)
        std::cout << "内点 " << inliers.size() << "/" << points.size() << "  RMS "
                  << std::sqrt(error / inliers.size()) << " px\n";
    return canvas;
}
} // namespace

int main(int argc, char **argv) try {
    if (argc == 3 && std::string(argv[1]) == "--save") {
        mycv::imwrite(argv[2], render(0, true));
        return 0;
    }
    int limit = argc == 2 ? std::stoi(argv[1]) : 0;
    if (limit < 0 || argc > 2)
        throw std::invalid_argument("用法：sample_pose_ransac [帧数 | --save 文件名]");
    bool outliers = true;
    std::cout << "空格切换误匹配，Q/Esc 退出\n";
    for (int frame = 0; !limit || frame < limit; ++frame) {
        mycv::imshow("MyOpenCV | PnP RANSAC", render(frame, outliers));
        int key = mycv::waitKey(25);
        if (key == 27 || key == 'q') break;
        if (key == ' ') outliers = !outliers;
    }
    mycv::destroyAllWindows();
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
