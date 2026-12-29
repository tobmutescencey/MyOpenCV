#include "../core/hamming.hpp"
#include <algorithm>
#include <mycv/core/check.hpp>
#include <mycv/features2d/features2d.hpp>
#include <utility>

namespace mycv {
BFMatcher::BFMatcher(int normType, bool crossCheck) : crossCheck_(crossCheck) {
    MYCV_ASSERT(normType == NORM_HAMMING);
}

std::vector<std::vector<DMatch>> BFMatcher::knnMatch(const Mat &query, const Mat &train,
                                                     int k) const {
    MYCV_ASSERT(k > 0 && (!crossCheck_ || k == 1));
    MYCV_ASSERT(query.empty() || query.type == U8C1);
    MYCV_ASSERT(train.empty() || train.type == U8C1);
    MYCV_ASSERT(query.empty() || train.empty() || query.cols == train.cols);
    std::vector<std::vector<DMatch>> result(query.rows);
    if (query.empty() || train.empty()) return result;
    k = std::min(k, train.rows);
    // pair 按距离、行号排序。反向最近邻与正向距离在同一遍扫描中计算。
    using Neighbor = std::pair<uint64_t, int>;
    std::vector<Neighbor> distances(train.rows);
    std::vector<Neighbor> reverse;
    if (crossCheck_) reverse.assign(train.rows, {UINT64_MAX, -1});
    for (int i = 0; i < query.rows; ++i) {
        auto row = query.ptr(i);
        for (int j = 0; j < train.rows; ++j) {
            auto d = detail::hamming(row, train.ptr(j), query.cols);
            distances[j] = {d, j};
            if (crossCheck_ && d < reverse[j].first) reverse[j] = {d, i};
        }
        std::partial_sort(distances.begin(), distances.begin() + k, distances.end());
        result[i].reserve(k);
        for (int j = 0; j < k; ++j) {
            auto [distance, index] = distances[j];
            result[i].push_back({i, index, float(distance)});
        }
    }
    if (crossCheck_)
        for (int i = 0; i < query.rows; ++i)
            if (reverse[result[i][0].trainIdx].second != i) result[i].clear();
    return result;
}

std::vector<DMatch> BFMatcher::match(const Mat &query, const Mat &train) const {
    std::vector<DMatch> matches;
    for (const auto &row : knnMatch(query, train, 1))
        if (!row.empty()) matches.push_back(row.front());
    return matches;
}
} // namespace mycv
