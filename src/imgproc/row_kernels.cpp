#include "detail.hpp"
#include "filter_internal.hpp"
#include "gray.hpp"
#include <algorithm>
#include <cstddef>
#include <type_traits>

// 只让专用函数生成 AVX2 指令，整个库仍按默认指令集编译。
#if defined(MYCV_SIMD) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define MYCV_HAVE_AVX2
#include <immintrin.h>
#elif defined(MYCV_SIMD) && defined(__aarch64__) && defined(__ARM_NEON)
#define MYCV_HAVE_NEON
#include "row_neon.hpp"
#endif

namespace mycv::detail {
namespace {
// 在像素循环外决定要写的分量，便于编译器向量化标量公式。
enum class Axis { X, Y, Both };

#ifdef MYCV_HAVE_AVX2
// 每半个向量放 4 个 BGR 像素。两次读取重叠 8 字节，合计恰好覆盖 24 字节。
// shuffle 中的 -1 补零，将字节扩成 16 位的 (B,G) 和 (R,0) 对。
__attribute__((target("avx2"))) inline __m256i gray8(const uint8_t *src) {
    auto lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src));
    auto hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + 8));
    auto pixels = _mm256_set_m128i(hi, lo);
    // 高半区从第 8 字节开始读，第 5 个像素在其中偏移 12 - 8 = 4。
    const auto bg = _mm256_setr_epi8(0, -1, 1, -1, 3, -1, 4, -1, 6, -1, 7, -1, 9, -1, 10, -1, 4, -1,
                                     5, -1, 7, -1, 8, -1, 10, -1, 11, -1, 13, -1, 14, -1);
    const auto r = _mm256_setr_epi8(2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1, 6,
                                    -1, -1, -1, 9, -1, -1, -1, 12, -1, -1, -1, 15, -1, -1, -1);
    // madd 对每对相邻的 16 位数做乘加，32 位累加值不超过 255 × 32768。
    auto sumBG = _mm256_madd_epi16(_mm256_shuffle_epi8(pixels, bg),
                                   _mm256_set1_epi32(grayBlue | (grayGreen << 16)));
    auto sumR = _mm256_madd_epi16(_mm256_shuffle_epi8(pixels, r), _mm256_set1_epi32(grayRed));
    auto sum = _mm256_add_epi32(sumBG, sumR);
    return _mm256_srli_epi32(_mm256_add_epi32(sum, _mm256_set1_epi32(16384)), 15);
}

// 两个 AVX2 行内核都返回第一个尚未处理的列号，剩余部分共用标量路径。
template <bool Binary = false>
__attribute__((target("avx2"))) int grayAvx2(const uint8_t *src, uint8_t *dst, int width,
                                             uint8_t threshold = 0, bool inverse = false) {
    int x = 0;
    for (; width - x >= 16; x += 16, src += 48) {
        // packs 分两半压缩，4 像素一组的顺序为 0, 2, 1, 3，交换中间两组。
        auto words = _mm256_packs_epi32(gray8(src), gray8(src + 24));
        words = _mm256_permute4x64_epi64(words, _MM_SHUFFLE(3, 1, 2, 0));
        auto bytes =
            _mm_packus_epi16(_mm256_castsi256_si128(words), _mm256_extracti128_si256(words, 1));
        if constexpr (Binary) {
            // 无符号饱和减的结果为零，当且仅当灰度值不大于阈值。
            auto diff = _mm_subs_epu8(bytes, _mm_set1_epi8(static_cast<char>(threshold)));
            auto le = _mm_cmpeq_epi8(diff, _mm_setzero_si128());
            bytes = _mm_xor_si128(le, _mm_set1_epi8(inverse ? 0 : -1));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + x), bytes);
    }
    return x;
}

__attribute__((target("avx2"))) inline __m256i load16(const uint8_t *p) {
    return _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
}

// 16 个有符号梯度直接写进目标行。只有 8U 输出需要饱和。
template <class D> __attribute__((target("avx2"))) inline void storeGradient(D *dst, __m256i g) {
    auto lo = _mm256_castsi256_si128(g);
    auto hi = _mm256_extracti128_si256(g, 1);
    if constexpr (std::is_same_v<D, uint8_t>) {
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst), _mm_packus_epi16(lo, hi));
    } else if constexpr (std::is_same_v<D, int16_t>) {
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst), g);
    } else {
        // 浮点转换先把每半组的 8 个数符号扩展到 32 位。
        for (int i = 0; i < 2; ++i) {
            auto v = _mm256_cvtepi16_epi32(i == 0 ? lo : hi);
            if constexpr (std::is_same_v<D, float>) {
                _mm256_storeu_ps(dst, _mm256_cvtepi32_ps(v));
            } else {
                _mm256_storeu_pd(dst, _mm256_cvtepi32_pd(_mm256_castsi256_si128(v)));
                _mm256_storeu_pd(dst + 4, _mm256_cvtepi32_pd(_mm256_extracti128_si256(v, 1)));
            }
            dst += 8;
        }
    }
}

// 两个 Sobel 核共用对角差 a = 右下 - 左上，b = 右上 - 左下。
// dx = a + b + 2(右 - 左)，dy = a - b + 2(下 - 上)，范围均为 ±1020。
template <Axis axis, class D>
__attribute__((target("avx2"))) int gradientAvx2(const uint8_t *top, const uint8_t *mid,
                                                 const uint8_t *bottom, D *dx, D *dy, int width) {
    int x = 1;
    // 最右一次读取到 x + 16，留出一个右邻居。
    for (; width - x >= 17; x += 16) {
        auto a = _mm256_sub_epi16(load16(bottom + x + 1), load16(top + x - 1));
        auto b = _mm256_sub_epi16(load16(top + x + 1), load16(bottom + x - 1));
        if constexpr (axis != Axis::Y) {
            auto h = _mm256_sub_epi16(load16(mid + x + 1), load16(mid + x - 1));
            storeGradient(dx + x, _mm256_add_epi16(_mm256_add_epi16(a, b), _mm256_add_epi16(h, h)));
        }
        if constexpr (axis != Axis::X) {
            auto v = _mm256_sub_epi16(load16(bottom + x), load16(top + x));
            storeGradient(dy + x, _mm256_add_epi16(_mm256_sub_epi16(a, b), _mm256_add_epi16(v, v)));
        }
    }
    return x;
}
#endif
} // namespace

RowBackend nativeRowBackend() noexcept {
#ifdef MYCV_HAVE_AVX2
    if (__builtin_cpu_supports("avx2")) return RowBackend::AVX2;
#elif defined(MYCV_HAVE_NEON)
    return RowBackend::NEON;
#endif
    return RowBackend::Scalar;
}

void grayRow(const uint8_t *src, uint8_t *dst, int width) {
    grayRow(src, dst, width, nativeRowBackend() != RowBackend::Scalar);
}

void grayRow(const uint8_t *src, uint8_t *dst, int width, [[maybe_unused]] bool accelerated) {
    int first = 0;
#ifdef MYCV_HAVE_AVX2
    if (accelerated && width >= 16) first = grayAvx2(src, dst, width);
#elif defined(MYCV_HAVE_NEON)
    if (accelerated && width >= 8) first = grayNeon(src, dst, width);
#endif
    grayRowScalar(src + std::size_t(first) * 3, dst + first, width - first);
}

void grayThresholdRow(const uint8_t *src, uint8_t *dst, int width,
                      [[maybe_unused]] bool accelerated, uint8_t threshold, bool inverse) {
    int first = 0;
#ifdef MYCV_HAVE_AVX2
    if (accelerated && width >= 16) first = grayAvx2<true>(src, dst, width, threshold, inverse);
#elif defined(MYCV_HAVE_NEON)
    if (accelerated && width >= 8) first = grayNeon<true>(src, dst, width, threshold, inverse);
#endif
    src += std::size_t(first) * 3;
    for (int x = first; x < width; ++x, src += 3)
        dst[x] = ((grayPixel(src) > threshold) != inverse) ? 255 : 0;
}

namespace {
// 单向与双向共用边界映射和标量尾部。
template <Axis axis, class D>
void sobelRows(const uint8_t *rm, const uint8_t *r0, const uint8_t *rp, int W, D *ox, D *oy,
               BorderType border, [[maybe_unused]] bool accelerated) {
    auto convert = [](int g) -> D {
        if constexpr (std::is_same_v<D, uint8_t>) return std::clamp(g, 0, 255);
        return g;
    };
    auto pixel = [&](int x, int xm, int xp) {
        int a = rp[xp] - rm[xm], b = rm[xp] - rp[xm];
        if constexpr (axis != Axis::Y) ox[x] = convert(a + b + 2 * (r0[xp] - r0[xm]));
        if constexpr (axis != Axis::X) oy[x] = convert(a - b + 2 * (rp[x] - rm[x]));
    };
    pixel(0, borderInterpolate(-1, W, border), borderInterpolate(1, W, border));
    int first = 1;
#ifdef MYCV_HAVE_AVX2
    if (W >= 18 && accelerated) first = gradientAvx2<axis>(rm, r0, rp, ox, oy, W);
#elif defined(MYCV_HAVE_NEON)
    if constexpr (std::is_same_v<D, uint8_t> || std::is_same_v<D, int16_t>) {
        if (accelerated && W >= 10)
            first = sobelNeon<axis != Axis::Y, axis != Axis::X>(rm, r0, rp, ox, oy, W);
    }
#endif
#ifdef _OPENMP
#pragma omp simd
#endif
    for (int x = first; x < W - 1; ++x)
        pixel(x, x - 1, x + 1);
    if (W > 1) pixel(W - 1, W - 2, borderInterpolate(W, W, border));
}

template <Axis axis, class D>
void sobelRow(const Mat &src, int y, D *ox, D *oy, BorderType border) {
    sobelRows<axis>(src.ptr(borderInterpolate(y - 1, src.rows, border)), src.ptr(y),
                    src.ptr(borderInterpolate(y + 1, src.rows, border)), src.cols, ox, oy, border,
                    nativeRowBackend() != RowBackend::Scalar);
}
} // namespace

void sobelWindow(const uint8_t *top, const uint8_t *mid, const uint8_t *bottom, int width,
                 bool horizontal, uint8_t *dst, bool accelerated) {
    if (horizontal)
        sobelRows<Axis::X, uint8_t>(top, mid, bottom, width, dst, nullptr, BORDER_REFLECT_101,
                                    accelerated);
    else
        sobelRows<Axis::Y, uint8_t>(top, mid, bottom, width, nullptr, dst, BORDER_REFLECT_101,
                                    accelerated);
}

void gradientRow(const Mat &src, int y, int16_t *ox, int16_t *oy, BorderType border) {
    sobelRow<Axis::Both>(src, y, ox, oy, border);
}

void sobelGray(const Mat &src, Mat &dst, bool horizontal, int depth, BorderType border) {
    borderInterpolate(0, src.cols, border);
    filter_detail::outputDepth(depth, [&](auto val) {
        using D = decltype(val);
        dst.create(src.rows, src.cols, depth == -1 ? U8C1 : depth);
        for (int y = 0; y < src.rows; ++y) {
            auto out = dst.ptr<D>(y);
            if (horizontal)
                sobelRow<Axis::X, D>(src, y, out, nullptr, border);
            else
                sobelRow<Axis::Y, D>(src, y, nullptr, out, border);
        }
    });
}
} // namespace mycv::detail
