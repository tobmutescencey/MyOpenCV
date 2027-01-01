#include "test_utils.hpp"
#include <mycv/mycv.hpp>

using namespace mycv;

static void checkLayout() {
    const MemoryPlan<4> plan({BufferLifetime{15, 1, 0, 2}, BufferLifetime{32, 16, 1, 4},
                              BufferLifetime{16, 8, 2, 3}, BufferLifetime{1, 1, 0, 2}});
    CHECK(plan.bytes() == 48 && plan.alignment() == 16);
    CHECK(plan.offset(0) == 0 && plan.offset(1) == 16);
    CHECK(plan.offset(2) == 0 && plan.offset(3) == 15);
    alignas(16) std::byte storage[49];
    CHECK(plan.address(2, storage, 48) == storage);
    CHECK(throwsAs<std::bad_alloc>([&] { plan.workspace(0, storage, 47); }));
    CHECK(throwsAs<std::invalid_argument>([&] { plan.address(0, storage + 1, 48); }));
    CHECK(throwsAs<std::invalid_argument>([&] { plan.address(0, nullptr, 48); }));
    CHECK(throwsAs<std::out_of_range>([&] { plan.offset(4); }));
    CHECK(throwsAs<std::invalid_argument>([&] { MemoryPlan<1>({BufferLifetime{10, 3, 0, 1}}); }));
    CHECK(throwsAs<std::invalid_argument>([&] { MemoryPlan<1>({BufferLifetime{10, 1, 1, 1}}); }));
    CHECK(throwsAs<std::overflow_error>([&] {
        MemoryPlan<2>({BufferLifetime{SIZE_MAX, 1, 0, 1}, BufferLifetime{1, 8, 0, 1}});
    }));
    CHECK(throwsAs<std::overflow_error>([&] {
        MemoryPlan<2>({BufferLifetime{SIZE_MAX, 1, 0, 1}, BufferLifetime{1, 1, 0, 1}});
    }));
    const MemoryPlan<1> zero({BufferLifetime::scratch(resizeMemory({4, 4}, U8C1, {2, 2}), 0, 1)});
    CHECK(zero.bytes() == 0 && zero.workspace(0, nullptr, 0).isFixed());
}

static void checkRandomLayouts() {
    std::mt19937 rng(43);
    for (int round = 0; round < 200; ++round) {
        std::array<BufferLifetime, 12> blocks;
        for (auto &b : blocks) {
            size_t start = rng() % 8;
            b = {rng() % 64, size_t(1) << (rng() % 6), start, start + 1 + rng() % 5};
        }
        MemoryPlan<12> plan(blocks);
        for (size_t i = 0; i < blocks.size(); ++i) {
            const auto &a = blocks[i];
            CHECK(plan.offset(i) % a.alignment == 0);
            CHECK(plan.offset(i) + a.bytes <= plan.bytes());
            if (!a.bytes) continue;
            // 穷举对齐位置，独立检查首次适配与存活区间不重叠。
            for (size_t pos = 0; pos <= plan.offset(i); pos += a.alignment) {
                bool fits = true;
                for (size_t j = 0; j < i; ++j) {
                    const auto &b = blocks[j];
                    if (!b.bytes || a.end <= b.begin || b.end <= a.begin) continue;
                    if (pos < plan.offset(j) + b.bytes && plan.offset(j) < pos + a.bytes)
                        fits = false;
                }
                CHECK(fits == (pos == plan.offset(i)));
            }
        }
    }
}

static void checkSchedule() {
    BufferSchedule<4> schedule;
    CHECK(throwsAs<std::invalid_argument>([&] { schedule.step({0}, {{0, 16}}); }));
    CHECK(throwsAs<std::invalid_argument>([&] { schedule.step({}, {{1, 16}, {1, 8}}); }));
    CHECK(throwsAs<std::invalid_argument>([&] { schedule.step({}, {{1, 16, 3}}); }));
    CHECK(throwsAs<std::out_of_range>([&] { schedule.step({}, {{4, 1}}); }));
    schedule.step({}, {{0, 16, 8}});
    CHECK(throwsAs<std::invalid_argument>([&] { schedule.compile(); }));
    CHECK(throwsAs<std::invalid_argument>([&] { schedule.step({0}, {{1, 8}, {0, 16}}); }));
    schedule.step({0}, {{1, 16}});
    schedule.step({1}, {{2, 16}});
    schedule.step({0}, {{3, 16}});
    const auto plan = schedule.compile({1, 3});
    CHECK(plan.lifetime(0).begin == 0 && plan.lifetime(0).end == 4);
    CHECK(plan.lifetime(1).begin == 1 && plan.lifetime(1).end == 5);
    CHECK(plan.lifetime(2).begin == 2 && plan.lifetime(2).end == 3);
    CHECK(plan.lifetime(3).begin == 3 && plan.lifetime(3).end == 5);
    CHECK(plan.offset(2) == plan.offset(3) && plan.bytes() == 48);
    CHECK(plan.offset(0) != plan.offset(3) && plan.offset(1) != plan.offset(3));
    CHECK(schedule.compile().lifetime(1).end == 3);
    CHECK(throwsAs<std::out_of_range>([&] { schedule.compile({4}); }));

    BufferSchedule<2> emptyScratch;
    emptyScratch.step({}, {{0, 0}});
    emptyScratch.step({0}, {{1, 0}});
    CHECK(emptyScratch.compile({1}).bytes() == 0);
}

static void checkPipeline() {
    const auto down = pyrDownGrayMemory({128, 72});
    const auto filter = blurMemory({64, 36}, U8C1, {5, 5});
    BufferSchedule<3> schedule;
    schedule.step({}, {BufferWrite::scratch(0, down), {2, down.outputBytes}});
    schedule.step({2}, {BufferWrite::scratch(1, filter)});
    const auto plan = schedule.compile();
    CHECK(plan.offset(0) == plan.offset(1));
    CHECK(plan.bytes() == std::max(down.workspaceBytes, filter.workspaceBytes) + down.outputBytes);
    alignas(64) std::byte storage[64 * 1024];
    Workspace arena(storage, sizeof storage);
    auto src = makeRandomBGR(72, 128, 73);
    Mat dst(36, 64, U8C1);
    {
        Workspace::Scope scope(arena);
        auto *base = scope.allocate(plan.bytes(), plan.alignment());
        auto small = Mat::wrap(36, 64, U8C1, plan.address(2, base, plan.bytes()), down.outputBytes);
        {
            auto ws = plan.workspace(0, base, plan.bytes());
            pyrDownGray(src, small, ws);
            CHECK(ws.peakBytes() == down.workspaceBytes);
        }
        auto ws = plan.workspace(1, base, plan.bytes());
        blur(small, dst, {5, 5}, ws);
        CHECK(ws.peakBytes() == filter.workspaceBytes);
    }
    CHECK(arena.usedBytes() == 0 && arena.peakBytes() == plan.bytes());
    CHECK(norm(dst, blur(pyrDownGray(src), {5, 5}), NORM_INF) == 0);
}

int main() {
    checkLayout();
    checkRandomLayouts();
    checkSchedule();
    checkPipeline();
    return testResult("memory_plan");
}
