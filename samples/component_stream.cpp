#include <array>
#include <cstdio>
#include <mycv/imgproc/components.hpp>

int main() {
    using namespace mycv;
    constexpr Size size{640, 480};
    std::array<uint8_t, size.width> line{};
    for (int radius : {0, 16}) {
        ComponentOptions options;
        options.mode = ComponentMode::Centroid;
        options.threshold = 127;
        options.localRadius = radius;
        std::vector<uint8_t> storage(componentStreamWorkspaceBytes(size, options));
        Workspace workspace(storage.data(), storage.size());
        int received = 0;
        auto report = [](const ComponentStats &s, void *context) {
            std::printf("after %d rows: %zu pixels, center (%.1f, %.1f)\n",
                        *static_cast<int *>(context), s.pixels, s.cx, s.cy);
        };
        ComponentStream stream(size, workspace, report, &received, options);
        for (int frame = 0; frame < 2; ++frame) {
            stream.reset();
            for (int y = 0; y < size.height; ++y) {
                line.fill(20);
                if ((y >= 10 && y < 22) || y >= size.height - 8)
                    for (int x = 30 + frame; x < 46 + frame; ++x)
                        line[x] = 220;
                received = y + 1;
                stream.pushRow(line.data(), line.size());
            }
            stream.finish();
        }
        std::printf("radius %d, workspace peak %zu B, workspace heap blocks %zu\n", radius,
                    workspace.peakBytes(), workspace.allocations());
    }
}
