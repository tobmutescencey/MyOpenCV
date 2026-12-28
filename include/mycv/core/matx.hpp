#pragma once
#include <cstdint>
#include <type_traits>

namespace mycv {
// 固定尺寸，按行连续存放。向量是单列矩阵。
template <class T, int M, int N> struct Matx {
    static_assert(M > 0 && N > 0);
    static constexpr int rows = M, cols = N;
    T val[M * N]{};

    constexpr Matx() = default;
    template <class... Args, std::enable_if_t<sizeof...(Args) == M * N, int> = 0>
    constexpr Matx(Args... args) : val{static_cast<T>(args)...} {}

    constexpr T &operator()(int i, int j) { return val[i * N + j]; }
    constexpr const T &operator()(int i, int j) const { return val[i * N + j]; }
    constexpr T &operator[](int i) { return val[i]; }
    constexpr const T &operator[](int i) const { return val[i]; }
};

template <class T, int N> using Vec = Matx<T, N, 1>;
using Vec3b = Vec<uint8_t, 3>;
using Vec3f = Vec<float, 3>;
using Vec3d = Vec<double, 3>;
using Matx33d = Matx<double, 3, 3>;
using Matx44d = Matx<double, 4, 4>;
} // namespace mycv
