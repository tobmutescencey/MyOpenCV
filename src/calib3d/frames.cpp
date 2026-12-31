#include <mycv/calib3d/frames.hpp>
#include <mycv/core/check.hpp>
#include <utility>

namespace mycv {
FrameTree::FrameTree(std::string root, LengthUnit unit) : unit_(unit) {
    MYCV_ASSERT(!root.empty());
    MYCV_ASSERT(unit == LengthUnit::Metre || unit == LengthUnit::Millimetre);
    nodes_.emplace(std::move(root), Node{});
}

const FrameTree::Node &FrameTree::node(std::string_view name) const {
    auto it = nodes_.find(name);
    MYCV_ASSERT(it != nodes_.end());
    return it->second;
}

void FrameTree::add(std::string name, std::string_view parent, const RigidTransform &toParent) {
    MYCV_ASSERT(!name.empty() && nodes_.find(name) == nodes_.end());
    auto depth = node(parent).depth + 1;
    nodes_.emplace(std::move(name), Node{std::string(parent), depth, toParent});
}

void FrameTree::update(std::string_view name, const RigidTransform &toParent) {
    auto it = nodes_.find(name);
    MYCV_ASSERT(it != nodes_.end() && it->second.depth > 0);
    it->second.toParent = toParent;
}

RigidTransform FrameTree::transform(std::string_view from, std::string_view to) const {
    auto a = &node(from), b = &node(to);
    RigidTransform source, target;
    // 只累积到最近公共祖先，避免将无关的大平移带入近距离计算。
    while (a != b) {
        if (a->depth >= b->depth) {
            source = a->toParent * source;
            a = &node(a->parent);
        } else {
            target = b->toParent * target;
            b = &node(b->parent);
        }
    }
    return target.inverse() * source;
}
} // namespace mycv
