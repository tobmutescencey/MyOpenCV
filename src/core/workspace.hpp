#pragma once
#include <mycv/core/workspace.hpp>

namespace mycv {
struct WorkspaceAccess {
    static std::pmr::memory_resource *get(Workspace &workspace) { return &workspace; }
};
} // namespace mycv
