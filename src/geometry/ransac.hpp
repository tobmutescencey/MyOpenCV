#pragma once
#include <cmath>
#include <cstddef>

namespace mycv::detail {
// 优先保留内点多的模型，同数时只接受更低的内点平方误差。
inline bool betterConsensus(std::size_t count, double cost, std::size_t bestCount,
                            double bestCost, int minimum) {
    return count >= std::size_t(minimum) &&
           (count > bestCount || (count == bestCount && cost < bestCost));
}

// 一次试验中无放回抽样。全内点由调用方提前退出，迭代上限只减不增。
inline int iterationLimit(int total, int inliers, int sample, double confidence, int limit) {
    double probability = 1;
    for (int j = 0; j < sample; ++j)
        probability *= double(inliers - j) / (total - j);
    double needed = std::ceil(std::log1p(-confidence) / std::log1p(-probability));
    return needed < limit ? int(needed) : limit;
}
} // namespace mycv::detail
