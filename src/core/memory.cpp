#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>

#include <mycv/core/memory.hpp>

#ifdef MYCV_MEMORY_STATS
#include "memory_stats.hpp"
#include <atomic>
namespace mycv::detail {
static std::atomic<size_t> allocations{0}, live{0}, peak{0};

BufferStats bufferStats() { return {allocations.load(), live.load(), peak.load()}; }
void resetBufferPeak() { peak.store(live.load()); }
} // namespace mycv::detail
#endif

namespace mycv {
std::shared_ptr<uint8_t> makeBuffer(size_t bytes) {
    if (bytes == 0) {
        return {};
    }
    void *p = ::operator new(bytes, std::align_val_t{64});
#ifdef MYCV_MEMORY_STATS
    ++detail::allocations;
    const size_t current = (detail::live += bytes);
    size_t previous = detail::peak.load();
    while (previous < current && !detail::peak.compare_exchange_weak(previous, current)) {}
    return std::shared_ptr<uint8_t>(static_cast<uint8_t *>(p), [bytes](uint8_t *q) {
        ::operator delete(q, std::align_val_t{64});
        detail::live -= bytes;
    });
#else
    return std::shared_ptr<uint8_t>(static_cast<uint8_t *>(p),
                                    [](uint8_t *q) { ::operator delete(q, std::align_val_t{64}); });
#endif
}
} // namespace mycv
