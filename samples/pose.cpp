#include <cmath>
#include <iostream>
#include <mycv/mycv.hpp>

int main() {
    // 模拟 640×480 相机观测边长 100 mm 的立方体，加入可重复的亚像素扰动。
    mycv::CameraModel camera{610, 615, 320, 240, -.1, .025, .001, -.002, 0};
    std::vector<mycv::Point3f> object;
    for (float z : {0.f, 100.f})
        for (float y : {-50.f, 50.f})
            for (float x : {-50.f, 50.f}) object.push_back({x, y, z});
    auto image = mycv::projectPoints(object, {.2, -.3, .1}, {20, -10, 600}, camera);
    for (size_t i = 0; i < image.size(); ++i) {
        image[i].x += .2f * std::sin(float(i));
        image[i].y += .2f * std::cos(float(i));
    }
    mycv::Vec3d r, t;
    if (!mycv::solvePnP(object, image, camera, r, t)) {
        std::cerr << "位姿求解失败\n";
        return 1;
    }
    auto projected = mycv::projectPoints(object, r, t, camera);
    double error = 0;
    for (size_t i = 0; i < image.size(); ++i) {
        double dx = projected[i].x - image[i].x, dy = projected[i].y - image[i].y;
        error += dx * dx + dy * dy;
    }
    std::cout << "旋转向量 (rad)  " << r[0] << ' ' << r[1] << ' ' << r[2] << '\n'
              << "平移向量 (mm)   " << t[0] << ' ' << t[1] << ' ' << t[2] << '\n'
              << "重投影 RMS (px) " << std::sqrt(error / image.size()) << '\n';
}
