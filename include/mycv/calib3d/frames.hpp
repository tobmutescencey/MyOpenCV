#pragma once
#include <map>
#include <mycv/calib3d/rigid.hpp>
#include <string>
#include <string_view>

namespace mycv {
enum class LengthUnit { Metre, Millimetre };

// 每个新坐标系只挂到一个已存在的父系。整棵树的平移和点坐标共用一个单位。
class FrameTree {
  public:
    explicit FrameTree(std::string root, LengthUnit unit);
    LengthUnit unit() const { return unit_; }
    void add(std::string name, std::string_view parent, const RigidTransform &toParent);
    void update(std::string_view name, const RigidTransform &toParent);
    // 返回目标系下的变换快照。未知名称抛异常。
    RigidTransform transform(std::string_view from, std::string_view to) const;

  private:
    struct Node {
        std::string parent;
        std::size_t depth;
        RigidTransform toParent;
    };
    const Node &node(std::string_view name) const;
    LengthUnit unit_;
    std::map<std::string, Node, std::less<>> nodes_;
};
} // namespace mycv
