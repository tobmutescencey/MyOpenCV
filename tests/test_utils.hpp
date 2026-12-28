#pragma once
#include <cstdio>
#include <random>
#include <stdexcept>
#include <mycv/core/mat.hpp>

inline int g_failed = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                            \
            ++g_failed;                                                                            \
        }                                                                                          \
    } while (0)

template <typename Error, typename F> bool throwsAs(F run) {
    try {
        run();
    } catch (const Error &) {
        return true;
    }
    return false;
}

#define CHECK_THROWS(...) CHECK(throwsAs<std::runtime_error>([&] { __VA_ARGS__; }))

inline int testResult(const char *name) {
    if (g_failed) std::fprintf(stderr, "%s: %d check(s) failed\n", name, g_failed);
    return g_failed ? 1 : 0;
}

// 造一张 rows×cols 的随机 BGR，mycv 和 cv::Mat 共享同一块内存，不用落盘
inline mycv::Mat makeRandomBGR(int rows, int cols, unsigned seed) {
    mycv::Mat m;
    m.create(rows, cols, mycv::U8C3);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);
    for (int r = 0; r < rows; ++r) {
        uint8_t *p = m.ptr(r);
        for (int i = 0; i < cols * 3; ++i)
            p[i] = static_cast<uint8_t>(dist(rng));
    }
    return m;
}
