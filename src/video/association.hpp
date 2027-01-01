#pragma once
#include <mycv/video/target_tracker.hpp>

namespace mycv::detail {
struct Proposal {
    TargetTrack track{};
    Rect box{}; // 模板搜索命中时需要重新初始化光流
    double score = 0;
    bool conflict = false;
    bool searched = false; // 包括未找到候选的模板搜索
};

Point2f boxCenter(Rect box);
Proposal propose(TargetTracker &tracker, const Mat &gray, const Mat &pattern, Point2f last,
                 bool lost, bool searchSimilarity = false, bool robust = false);
bool confirm(TargetTracker &tracker, const Mat &gray, const Proposal &candidate);
} // namespace mycv::detail
