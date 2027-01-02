#include "../core/workspace.hpp"
#include "component_memory.hpp"
#include "row_ring.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/imgproc/components.hpp>
#include <new>

namespace mycv {
namespace {
using Z = std::complex<double>;
struct Run {
    int left, right;
    size_t id;
};

using Mode = ComponentMode;

// 仅保留当前模式所需的累加器，基础模式不保存任何浮点量。
template <Mode> struct Accumulator {};
template <> struct Accumulator<Mode::Centroid> {
    double sx, sy;
};
template <> struct Accumulator<Mode::Geometry> {
    Z origin, z1, z2;
    double radial;
};
template <> struct Accumulator<Mode::Full> : Accumulator<Mode::Geometry> {
    Z z3, z4;
};

template <Mode M> struct Region : Accumulator<M> {
    size_t parent, count;
    int left, right, top, bottom;

    static Region span(int left, int right, int y, size_t id) {
        Region r{};
        r.parent = id;
        r.count = size_t(right - left) + 1;
        r.left = left;
        r.right = right;
        r.top = r.bottom = y;
        if constexpr (M == Mode::Centroid) {
            r.sx = (left + .5 * (right - left)) * r.count;
            r.sy = double(y) * r.count;
        } else if constexpr (M >= Mode::Geometry) {
            // 以首段中点为原点。连续整数区间的奇数阶中心矩为零。
            double n = double(r.count);
            r.origin = {left + .5 * (right - left), double(y)};
            r.radial = n * (n * n - 1) / 12;
            r.z2 = r.radial;
            if constexpr (M == Mode::Full) r.z4 = r.radial * (3 * n * n - 7) / 20;
        }
        return r;
    }

    void merge(const Region &b) {
        if constexpr (M == Mode::Centroid) {
            this->sx += b.sx;
            this->sy += b.sy;
        } else if constexpr (M >= Mode::Geometry) {
            Z d = b.origin - this->origin, d2 = d * d;
            double n = double(b.count);
            this->z1 += b.z1 + n * d;
            this->z2 += b.z2 + 2. * d * b.z1 + n * d2;
            this->radial += b.radial + 2 * std::real(std::conj(d) * b.z1) + n * std::norm(d);
            if constexpr (M == Mode::Full) {
                this->z3 += b.z3 + 3. * d * b.z2 + 3. * d2 * b.z1 + n * d2 * d;
                this->z4 += b.z4 + 4. * d * b.z3 + 6. * d2 * b.z2 + d2 * d * (4. * b.z1 + n * d);
            }
        }
        count += b.count;
        left = std::min(left, b.left);
        right = std::max(right, b.right);
        top = std::min(top, b.top);
        bottom = std::max(bottom, b.bottom);
    }
};

template <Mode M>
void emit(const Region<M> &r, Size size, const ComponentOptions &options, ComponentVisitor visit,
          void *context) {
    if (r.count < options.minPixels) return;
    bool border = !r.left || !r.top || r.right == size.width - 1 || r.bottom == size.height - 1;
    if (border && options.excludeBorder) return;
    ComponentStats stats{};
    stats.bounds = {r.left, r.top, r.right - r.left + 1, r.bottom - r.top + 1};
    stats.pixels = r.count;
    stats.touchesBorder = border;
    if constexpr (M == Mode::Centroid) {
        stats.cx = r.sx / r.count;
        stats.cy = r.sy / r.count;
    } else if constexpr (M >= Mode::Geometry) {
        double n = double(r.count);
        Z mean = r.z1 / n, m2 = mean * mean, center = mean + r.origin;
        stats.cx = center.real();
        stats.cy = center.imag();
        stats.spread = (r.radial / n - std::norm(mean) + 1. / 6) / n;
        stats.anisotropy = std::abs(r.z2 / n - m2) / n;
        if constexpr (M == Mode::Full) {
            Z c3 = (r.z3 - 3. * mean * r.z2) / n + 2. * m2 * mean;
            Z c4 = (r.z4 - 4. * mean * r.z3 + 6. * m2 * r.z2) / n - 3. * m2 * m2;
            stats.h3 = std::abs(c3) / (n * std::sqrt(n));
            stats.h4 = std::abs(c4) / (n * n);
        }
    }
    visit(stats, context);
}

using Runs = std::pmr::vector<Run>;

void fixedRuns(const uint8_t *row, int width, const ComponentOptions &options, Runs &runs) {
    auto foreground = [&](uint8_t value) { return (value > options.threshold) != options.dark; };
    const auto *end = row + width;
    for (auto p = row; p != end;) {
#if defined(MYCV_PACKED_ROWS) || (defined(__ARM_FEATURE_SIMD32) && defined(__thumb2__))
        // 使用非反向固定阈值时，像素值为零的点始终属于背景。
        if (!options.dark) {
            while (end - p >= 16) {
                uint32_t a, b, c, d;
                std::memcpy(&a, p, 4);
                std::memcpy(&b, p + 4, 4);
                std::memcpy(&c, p + 8, 4);
                std::memcpy(&d, p + 12, 4);
                if (a | b | c | d) break;
                p += 16;
            }
        }
#endif
        auto start = std::find_if(p, end, foreground);
        if (start == end) break;
        p = start + 1;
#if defined(MYCV_PACKED_ROWS) || (defined(__ARM_FEATURE_SIMD32) && defined(__thumb2__))
        // 存在连续亮像素时，阈值必小于 255。只跳过四个字节全为白色的完整字，
        // 再逐字节定位亮区的准确终点。
        if (!options.dark) {
            while (end - p >= 4) {
                uint32_t word;
                std::memcpy(&word, p, 4);
                if (word != UINT32_MAX) break;
                p += 4;
            }
        }
#endif
        p = std::find_if_not(p, end, foreground);
        runs.push_back({int(start - row), int(p - row) - 1, 0});
    }
}

// 列和随行号更新。窗口在图像边界截短，比较时交叉相乘，保留均值的小数部分。
void localRuns(const uint8_t *row, int w, int height, const ComponentOptions &options,
               const std::pmr::vector<uint32_t> &columns, Runs &runs) {
    int r = options.localRadius;
    int64_t sum = 0;
    int start = -1, left = 0, end = 0;
    for (int x = 0; x < w; ++x) {
        if (x > r) sum -= columns[left++];
        while (end < w && end - x <= r)
            sum += columns[end++];
        int64_t count = int64_t(end - left) * height;
        int64_t delta = row[x] * count - sum;
        bool hit = (options.dark ? -delta : delta) > options.minContrast * count;
        if (hit && start < 0) start = x;
        if (!hit && start >= 0) {
            runs.push_back({start, x - 1, 0});
            start = -1;
        }
    }
    if (start >= 0) runs.push_back({start, w - 1, 0});
}

template <class R> size_t root(std::pmr::vector<R> &regions, size_t i) {
    while (regions[i].parent != i) {
        regions[i].parent = regions[regions[i].parent].parent;
        i = regions[i].parent;
    }
    return i;
}
template <class F> decltype(auto) dispatch(Mode mode, F fn) {
    switch (mode) {
    case Mode::Basic:
        return fn(Region<Mode::Basic>{});
    case Mode::Centroid:
        return fn(Region<Mode::Centroid>{});
    case Mode::Geometry:
        return fn(Region<Mode::Geometry>{});
    case Mode::Full:
        return fn(Region<Mode::Full>{});
    }
    MYCV_THROW(std::runtime_error("MyOpenCV: invalid component mode"));
}

template <class R> size_t requiredBytes(int width, const ComponentOptions &options) {
    MYCV_ASSERT(width > 0 && (options.connectivity == 4 || options.connectivity == 8));
    size_t slots = (size_t(width) + 1) / 2;
    size_t stride = 2 * sizeof(Run) + (options.connectivity == 4 ? 2 : 1) * sizeof(R);
    constexpr size_t padding = 2 * (alignof(Run) - 1) + alignof(R) - 1;
    MYCV_ASSERT(slots <= (std::numeric_limits<size_t>::max() - padding) / stride);
    size_t base = slots * stride + padding;
    MYCV_ASSERT(options.minPixels > 0 && options.localRadius >= 0 && options.localRadius <= 32767);
    if (!options.localRadius) {
        MYCV_ASSERT(options.threshold >= 0 && options.threshold <= 255);
        return base;
    }
    MYCV_ASSERT(options.minContrast >= 0 && options.minContrast <= 255);
    size_t extra = size_t(width) * sizeof(uint32_t) + alignof(uint32_t) - 1;
    MYCV_ASSERT(base <= std::numeric_limits<size_t>::max() - extra);
    return base + extra;
}

// 当前行可在 push 内直接读取，只保存跨调用存活的历史行。
int ringRows(Size size, int radius) { return std::min(size.height - 1, 2 * radius); }

struct StreamCall {
    bool &busy;
    explicit StreamCall(bool &flag) : busy(flag) { busy = true; }
    ~StreamCall() { busy = false; }
};

void validatePixel(Size size, Point p) {
    MYCV_ASSERT((p.x == -1 && p.y == -1) ||
                (p.x >= 0 && p.x < size.width && p.y >= 0 && p.y < size.height));
}

template <class R> struct Scanner {
    Size size;
    ComponentOptions options;
    ComponentVisitor visit;
    void *context;
    Runs prev, curr;
    std::pmr::vector<R> regions;
    std::pmr::vector<uint32_t> columns;
    std::pmr::vector<uint8_t> ring;
    int next = 0;
    static constexpr size_t none = std::numeric_limits<size_t>::max();
    size_t selected = none;

    Scanner(Size imageSize, std::pmr::memory_resource *pool, ComponentVisitor callback, void *user,
            const ComponentOptions &opts, bool streaming)
        : size(imageSize), options(opts), visit(callback), context(user), prev(pool), curr(pool),
          regions(pool), columns(pool), ring(pool) {
        size_t limit = (size_t(size.width) + 1) / 2;
        prev.reserve(limit);
        curr.reserve(limit);
        // 8 连通时旧分量和新建分量的代表点横坐标至少相隔 2。
        // 4 连通时相邻两行可以交错排列且完全不相连。
        regions.reserve(options.connectivity == 8 ? limit : 2 * limit);
        if (options.localRadius) {
            columns.resize(size.width);
            if (streaming) ring.resize(size_t(size.width) * ringRows(size, options.localRadius));
        }
    }

    void reset() {
        prev.clear();
        curr.clear();
        regions.clear();
        std::fill(columns.begin(), columns.end(), 0);
        next = 0;
        selected = none;
    }

    void process(const uint8_t *row, int y, int height) {
        curr.clear();
        if (options.localRadius)
            localRuns(row, size.width, height, options, columns, curr);
        else
            fixedRuns(row, size.width, options, curr);
        int reach = options.connectivity == 8 ? 1 : 0;
        size_t first = 0;
        for (auto &run : curr) {
            int left = run.left, right = run.right;
            while (first < prev.size() && prev[first].right < left - reach)
                ++first;
            if (first == prev.size() || prev[first].left > right + reach) {
                run.id = regions.size();
                regions.push_back(R::span(left, right, y, run.id));
                continue;
            }
            size_t id = root(regions, prev[first].id);
            regions[id].merge(R::span(left, right, y, id));
            for (size_t j = first + 1; j < prev.size() && prev[j].left <= right + reach; ++j) {
                size_t other = root(regions, prev[j].id);
                if (id == other) continue;
                if (regions[id].count < regions[other].count) std::swap(id, other);
                regions[id].merge(regions[other]);
                regions[other].parent = id;
                regions[other].count = 0;
            }
            run.id = id;
        }
        // 本行不再出现的根已经闭合。先解析所有引用，再原地压紧活跃分量。
        for (auto &run : curr)
            run.id = root(regions, run.id);
        // 点击行确定分量。后续合并和压紧时只跟随一个根，不增加每个分量的存储。
        auto pixel = options.requiredPixel;
        if (pixel.y == y) {
            for (auto &run : curr)
                if (run.left <= pixel.x && pixel.x <= run.right) selected = run.id;
        } else if (selected != none) {
            selected = root(regions, selected);
        }
        size_t nextSelected = none;
        size_t live = 0;
        for (size_t i = 0; i < regions.size(); ++i) {
            auto &r = regions[i];
            if (r.parent != i) continue;
            if (r.bottom < y) {
                if (pixel.x < 0 || i == selected) emit(r, size, options, visit, context);
            } else {
                if (i == selected) nextSelected = live;
                r.parent = live++;
            }
        }
        for (auto &run : curr)
            run.id = regions[run.id].parent;
        live = 0;
        for (size_t i = 0; i < regions.size(); ++i) {
            if (regions[i].count && regions[i].bottom == y) {
                regions[live++] = regions[i];
            }
        }
        selected = nextSelected;
        regions.resize(live);
        prev.swap(curr);
    }

    void complete() {
        for (size_t i = 0; i < regions.size(); ++i)
            if (options.requiredPixel.x < 0 || i == selected)
                emit(regions[i], size, options, visit, context);
    }

    // 局部模式下在输出中心行之后立即移除离开窗口的行，下一次写入才能覆盖该槽位。
    template <class RowAt> void flush(int received, RowAt rowAt) {
        int r = options.localRadius;
        while (next < received && (received == size.height || received - next > r)) {
            int top = std::max(0, next - r);
            process(rowAt(next), next, received - top);
            if (next >= r) {
                auto old = rowAt(next - r);
                for (int x = 0; x < size.width; ++x)
                    columns[x] -= old[x];
            }
            ++next;
        }
    }

    template <class RowAt> void addLocal(const uint8_t *row, int y, RowAt rowAt) {
        for (int x = 0; x < size.width; ++x)
            columns[x] += row[x];
        flush(y + 1, rowAt);
    }

    void push(const uint8_t *row, int y) {
        if (!options.localRadius) {
            process(row, y, 1);
            return;
        }
        detail::RowRing<uint8_t> history(ring.data(), ring.size(), size.width,
                                         ringRows(size, options.localRadius));
        // y 与 y-2r 共用一槽，先扣除离开窗口的行，再写入。末行会排空窗口。
        addLocal(row, y, [&](int index) -> const uint8_t * {
            return index == y ? row : history.slot(index);
        });
        if (y + 1 < size.height) std::memcpy(history.slot(y), row, size.width);
    }
};

template <class R>
void scan(const Mat &gray, Workspace &workspace, ComponentVisitor visit, void *context,
          const ComponentOptions &options) {
    MYCV_ASSERT(!gray.empty() && gray.type == U8C1 && visit);
    MYCV_ASSERT(size_t(gray.rows) <= std::numeric_limits<size_t>::max() / size_t(gray.cols));
    validatePixel({gray.cols, gray.rows}, options.requiredPixel);
    requiredBytes<R>(gray.cols, options);
    Scanner<R> scanner({gray.cols, gray.rows}, WorkspaceAccess::get(workspace), visit, context,
                       options, false);
    for (int y = 0; y < gray.rows; ++y) {
        if (options.localRadius)
            scanner.addLocal(gray.ptr(y), y, [&](int index) { return gray.ptr(index); });
        else
            scanner.process(gray.ptr(y), y, 1);
    }
    scanner.complete();
}

} // namespace

size_t componentWorkspaceBytes(int width, const ComponentOptions &options) {
    return dispatch(options.mode,
                    [&](auto r) { return requiredBytes<decltype(r)>(width, options); });
}

MemoryRequirement componentMemory(Size size, const ComponentOptions &options, size_t limit) {
    const auto bytes = componentWorkspaceBytes(size.width, options);
    return detail::componentResults<ComponentStats>(size, options, bytes, limit);
}

MemoryRequirement componentStreamMemory(Size size, const ComponentOptions &options) {
    return {componentStreamWorkspaceBytes(size, options), 0, 0, 1, MemoryBound::UpperBound};
}

void scanComponents(const Mat &gray, Workspace &workspace, ComponentVisitor visit, void *context,
                    const ComponentOptions &options) {
    dispatch(options.mode,
             [&](auto r) { scan<decltype(r)>(gray, workspace, visit, context, options); });
}

size_t componentStreamWorkspaceBytes(Size size, const ComponentOptions &options) {
    MYCV_ASSERT(size.width > 0 && size.height > 0);
    constexpr auto max = std::numeric_limits<size_t>::max();
    MYCV_ASSERT(size_t(size.height) <= max / size_t(size.width));
    validatePixel(size, options.requiredPixel);
    size_t base = componentWorkspaceBytes(size.width, options);
    size_t state = dispatch(options.mode, [](auto r) {
        using S = Scanner<decltype(r)>;
        return sizeof(S) + alignof(S) - 1;
    });
    size_t ring = size_t(size.width) * ringRows(size, options.localRadius);
    MYCV_ASSERT(base <= max - state && ring <= max - state - base);
    return state + base + ring;
}

ComponentStream::ComponentStream(Size size, Workspace &workspace, ComponentVisitor visit,
                                 void *context, const ComponentOptions &options)
    : size_(size), options_(options), pool_(WorkspaceAccess::get(workspace)) {
    MYCV_ASSERT(visit);
    componentStreamWorkspaceBytes(size, options);
    dispatch(options.mode, [&](auto r) {
        using S = Scanner<decltype(r)>;
        void *memory = pool_->allocate(sizeof(S), alignof(S));
#ifdef MYCV_FAIL_STOP
        scanner_ = new (memory) S(size, pool_, visit, context, options, true);
#else
        try {
            scanner_ = new (memory) S(size, pool_, visit, context, options, true);
        } catch (...) {
            pool_->deallocate(memory, sizeof(S), alignof(S));
            throw;
        }
#endif
    });
}

ComponentStream::~ComponentStream() {
    dispatch(options_.mode, [&](auto r) {
        using S = Scanner<decltype(r)>;
        static_cast<S *>(scanner_)->~S();
        pool_->deallocate(scanner_, sizeof(S), alignof(S));
    });
}

void ComponentStream::pushRow(const uint8_t *row, size_t bytes) {
    MYCV_ASSERT(!stopped_ && rows_ < size_.height && row && bytes >= size_t(size_.width));
    StreamCall call(busy_);
    stopped_ = true;
    dispatch(options_.mode,
             [&](auto r) { static_cast<Scanner<decltype(r)> *>(scanner_)->push(row, rows_); });
    ++rows_;
    stopped_ = false;
}

void ComponentStream::finish() {
    MYCV_ASSERT(!stopped_ && rows_ == size_.height);
    StreamCall call(busy_);
    stopped_ = true;
    dispatch(options_.mode,
             [&](auto r) { static_cast<Scanner<decltype(r)> *>(scanner_)->complete(); });
}

void ComponentStream::reset() {
    MYCV_ASSERT(!busy_);
    dispatch(options_.mode,
             [&](auto r) { static_cast<Scanner<decltype(r)> *>(scanner_)->reset(); });
    rows_ = 0;
    stopped_ = false;
}

void analyzeComponents(const Mat &gray, std::vector<ComponentStats> &out, Workspace &workspace,
                       const ComponentOptions &options) {
    analyzeComponents(gray, out, workspace, options, std::numeric_limits<size_t>::max());
}

size_t analyzeComponents(const Mat &gray, std::vector<ComponentStats> &out, Workspace &workspace,
                         const ComponentOptions &options, size_t limit) {
    struct Collector {
        std::vector<ComponentStats> &out;
        size_t limit, used = 0;
    } collector{out, limit};
    scanComponents(
        gray, workspace,
        [](const ComponentStats &stats, void *context) {
            auto &c = *static_cast<Collector *>(context);
            const size_t index = c.used++;
            if (index >= c.limit) return;
            if (index < c.out.size())
                c.out[index] = stats;
            else
                c.out.push_back(stats);
        },
        &collector, options);
    out.resize(std::min(limit, collector.used));
    return collector.used;
}

std::vector<ComponentStats> analyzeComponents(const Mat &gray, const ComponentOptions &options) {
    Workspace workspace;
    std::vector<ComponentStats> result;
    analyzeComponents(gray, result, workspace, options);
    return result;
}
} // namespace mycv
