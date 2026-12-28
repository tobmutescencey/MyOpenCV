#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace mycv {
// 整数输出按当前舍入模式取整，NaN 置零，超范围值饱和。
template <class T> T saturate_cast(double value) {
    if constexpr (std::is_integral_v<T>) {
        if (std::isnan(value)) return 0;
        if (value <= std::numeric_limits<T>::lowest()) return std::numeric_limits<T>::lowest();
        if (value >= std::numeric_limits<T>::max()) return std::numeric_limits<T>::max();
        value = std::nearbyint(value);
    }
    return static_cast<T>(value);
}
} // namespace mycv
