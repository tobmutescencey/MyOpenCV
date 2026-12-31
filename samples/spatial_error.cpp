#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <mycv/perception/rectangle_pose.hpp>
#include <random>

using namespace mycv;

int main() {
    CameraModel camera{800, 800, 320, 240};
    std::puts("case,depth_mm,accepted,total,position_p50_mm,position_p95_mm,angle_p95_deg,rms_p95_px");
    struct Experiment {
        const char *name;
        int trials;
        double focal, sizeScale, pixelSigma;
    };
    const Experiment cases[]{{"ideal", 1, 800, 1, 0}, {"pixel", 200, 800, 1, .25},
                             {"focal", 1, 808, 1, 0}, {"size", 1, 800, 1.01, 0}};
    for (int depth : {400, 800, 1200}) {
        Vec3d r{.3, -.2, .12}, t{25, -15, depth};
        auto truth = RigidTransform::fromRodrigues(r, t);
        auto pixels = projectPoints({{-60,-40,0},{60,-40,0},{60,40,0},{-60,40,0}}, r, t, camera);
        for (auto [mode, total, focal, scale, sigma] : cases) {
            auto input = camera;
            input.fx = input.fy = focal;
            std::mt19937 rng(711);
            std::normal_distribution<double> jitter(0., 1.);
            std::vector<double> distances, angles, rms;
            for (int i = 0; i < total; ++i) {
                std::array<Point2f, 4> corners;
                std::copy(pixels.begin(), pixels.end(), corners.begin());
                if (sigma > 0) {
                    for (auto &p : corners) {
                        p.x += float(sigma * jitter(rng));
                        p.y += float(sigma * jitter(rng));
                    }
                }
                auto pose = locateRectangle(input, corners, 120 * scale, 80 * scale);
                if (!pose) continue;
                auto delta = truth.inverse() * pose->objectToCamera;
                auto v = delta.translation(), w = delta.rotationVector();
                distances.push_back(std::hypot(v[0], v[1], v[2]));
                angles.push_back(std::hypot(w[0], w[1], w[2]) * 180 / std::acos(-1.));
                rms.push_back(pose->reprojection.rms);
            }
            if (distances.empty()) return 1;
            for (auto values : {&distances, &angles, &rms}) std::sort(values->begin(), values->end());
            auto quantile = [](const std::vector<double> &values, size_t percent) {
                return values[(percent * values.size() + 99) / 100 - 1];
            };
            std::printf("%s,%d,%zu,%d,%.6f,%.6f,%.6f,%.6f\n", mode, depth, distances.size(), total,
                        quantile(distances, 50), quantile(distances, 95),
                        quantile(angles, 95), quantile(rms, 95));
        }
    }
}
