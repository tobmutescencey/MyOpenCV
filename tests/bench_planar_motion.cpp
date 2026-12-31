#include <chrono>
#include <cstdio>
#include <mycv/perception/planar_motion.hpp>

int main() {
    using namespace mycv;
    using Clock = std::chrono::steady_clock;
    double checksum = 0;
    auto measure = [&](const char *name, int runs, auto task) {
        auto start = Clock::now();
        for (int i = 0; i < runs; ++i) task();
        double ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
        std::printf("%s (%d runs): %.1f ns/run\n", name, runs, ns / runs);
    };
    int frame = 0;
    auto step = [&](PlanarMotion &motion) {
        auto result = motion.update(Point2f{float(frame % 300), 20}, frame / 30.);
        ++frame;
        if (result) checksum += result->predict(.3).x;
    };
    measure("construct + 5 frames", 20000, [&] {
        PlanarMotion motion;
        for (int i = 0; i < 5; ++i) step(motion);
    });
    PlanarMotion motion;
    for (int i = 0; i < 300; ++i) step(motion);
    measure("steady frame", 500000, [&] { step(motion); });
    measure("loss + 5 frames", 20000, [&] {
        motion.update({}, frame++ / 30.);
        for (int i = 0; i < 5; ++i) step(motion);
    });
    std::printf("checksum %.3f\n", checksum);
}
