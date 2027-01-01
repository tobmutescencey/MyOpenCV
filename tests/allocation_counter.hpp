#pragma once
#include <atomic>
#include <cstddef>

// 仅链接到独立的内存测试进程。计数范围为可替换的全局 C++ new/delete。
namespace allocation_counter {
extern std::atomic<std::size_t> live, peak, calls, requested;
}
