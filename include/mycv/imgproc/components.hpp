#pragma once
#include <limits>
#include <mycv/core/mat.hpp>
#include <mycv/core/workspace.hpp>
#include <vector>

namespace mycv {
// 各档依次增加质心、二阶形状特征、三四阶形状特征。
enum class ComponentMode { Basic, Centroid, Geometry, Full };

struct ComponentOptions {
    int threshold = 0; // 默认非零前景。dark 时取 <= threshold
    bool dark = false;
    std::size_t minPixels = 1;
    int localRadius = 0; // 1..32767 时使用局部均值，忽略 threshold
    int minContrast = 15;
    int connectivity = 8; // 4 或 8
    bool excludeBorder = false;
    ComponentMode mode = ComponentMode::Full;
    Point requiredPixel{-1, -1}; // 仅保留包含该前景像素的分量，(-1,-1) 表示不限
};

// 未请求的浮点统计量为零。按 options.mode 判断字段是否有效。
struct ComponentStats {
    Rect bounds;
    std::size_t pixels;
    double cx, cy;
    bool touchesBorder;
    // 面积归一化径向二阶矩，以及二、三、四阶中心复矩的归一化模。
    double spread, anisotropy, h3, h4;
};

// outputBytes 为保留结果的有效字节上界，不含 vector 自身及额外容量。
MemoryRequirement componentMemory(Size size, const ComponentOptions &options = {},
                                  std::size_t limit = std::numeric_limits<std::size_t>::max());
MemoryRequirement componentStreamMemory(Size size, const ComponentOptions &options = {});
std::size_t componentWorkspaceBytes(int width, const ComponentOptions &options = {});

// U8C1，按分量结束顺序同步回调。引用仅在回调期间有效，禁止重入同一工作区。
using ComponentVisitor = void (*)(const ComponentStats &, void *);
void scanComponents(const Mat &gray, Workspace &workspace, ComponentVisitor visit,
                    void *context = nullptr, const ComponentOptions &options = {});

// 逐行输入的工作区包含扫描器状态和局部阈值所需的环形缓冲区。
std::size_t componentStreamWorkspaceBytes(Size size, const ComponentOptions &options = {});

// 单通道 8 位图像，按从上到下的顺序输入。工作区须独占并存活到流析构。
// 回调在 pushRow 或 finish 中同步执行。禁止在回调中重入本对象。
class ComponentStream {
  public:
    ComponentStream(Size size, Workspace &workspace, ComponentVisitor visit,
                    void *context = nullptr, const ComponentOptions &options = {});
    ~ComponentStream();
    ComponentStream(const ComponentStream &) = delete;
    ComponentStream &operator=(const ComponentStream &) = delete;
    // bytes 至少为图像宽度，只读取前 width 字节，返回后即可复用输入行。
    void pushRow(const uint8_t *row, std::size_t bytes);
    void finish(); // 收齐全部行后调用一次，输出剩余分量
    void reset(); // 丢弃当前帧状态，复用已分配的空间

  private:
    Size size_;
    ComponentOptions options_;
    std::pmr::memory_resource *pool_;
    void *scanner_ = nullptr;
    int rows_ = 0;
    bool stopped_ = false, busy_ = false;
};

// 保留最先结束的至多 limit 个分量，返回通过筛选的总数（含未写入的分量）。
std::size_t analyzeComponents(const Mat &gray, std::vector<ComponentStats> &out,
                              Workspace &workspace, const ComponentOptions &options,
                              std::size_t limit);
void analyzeComponents(const Mat &gray, std::vector<ComponentStats> &out, Workspace &workspace,
                       const ComponentOptions &options = {});
std::vector<ComponentStats> analyzeComponents(const Mat &gray,
                                              const ComponentOptions &options = {});
} // namespace mycv
