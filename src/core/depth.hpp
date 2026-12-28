#pragma once
#include <cstdint>
#include <mycv/core/types.hpp>
#include <stdexcept>

namespace mycv::detail {
template <class F> void dispatch(int depth, F run) {
    switch (depth) {
    case DEPTH_8U:
        return run(uint8_t{});
    case DEPTH_8S:
        return run(int8_t{});
    case DEPTH_16U:
        return run(uint16_t{});
    case DEPTH_16S:
        return run(int16_t{});
    case DEPTH_32S:
        return run(int32_t{});
    case DEPTH_32F:
        return run(float{});
    case DEPTH_64F:
        return run(double{});
    default:
        throw std::invalid_argument("invalid depth");
    }
}
} // namespace mycv::detail
