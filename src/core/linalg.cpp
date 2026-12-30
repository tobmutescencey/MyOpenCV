#include <algorithm>
#include <cmath>
#include <limits>
#include <mycv/core/check.hpp>
#include <mycv/core/linalg.hpp>
#include <numeric>
#include <vector>

namespace mycv {
namespace {
void checkReal(const Mat &a) { MYCV_ASSERT(!a.empty() && (a.type == F32C1 || a.type == F64C1)); }

// 对角线及上三角保存 U，下三角保存 L 的消元系数（对角线隐含为 1）。
// 每列选择绝对值最大的剩余主元，记录行交换以便同时置换右端项。
struct LUFactors {
    Mat packed;
    std::vector<int> order;
    int sign = 1;
};

LUFactors factor(const Mat &a) {
    checkReal(a);
    MYCV_ASSERT(a.rows == a.cols);
    const int n = a.rows;
    LUFactors f{a.convertTo(DEPTH_64F), std::vector<int>(n)};
    std::iota(f.order.begin(), f.order.end(), 0);
    for (int k = 0; k < n; ++k) {
        int pivot = k;
        for (int i = k + 1; i < n; ++i)
            if (std::abs(f.packed.at<double>(i, k)) > std::abs(f.packed.at<double>(pivot, k)))
                pivot = i;
        auto top = f.packed.ptr<double>(k);
        if (pivot != k) {
            std::swap_ranges(top, top + n, f.packed.ptr<double>(pivot));
            std::swap(f.order[k], f.order[pivot]);
            f.sign = -f.sign;
        }
        if (top[k] == 0) {
            f.sign = 0;
            break;
        }
        for (int i = k + 1; i < n; ++i) {
            auto row = f.packed.ptr<double>(i);
            row[k] /= top[k];
            for (int j = k + 1; j < n; ++j)
                row[j] -= row[k] * top[j];
        }
    }
    return f;
}
} // namespace

bool lu(const Mat &a, Mat &lower, Mat &upper, Mat &permutation) {
    MYCV_ASSERT(&lower != &upper && &lower != &permutation && &upper != &permutation);
    const auto f = factor(a);
    if (!f.sign) return false;
    const int n = a.rows, type = a.type;
    Mat l = Mat::eye(n, n, F64C1), u = Mat::zeros(n, n, F64C1), p = Mat::zeros(n, n, F64C1);
    for (int i = 0; i < n; ++i) {
        p.at<double>(i, f.order[i]) = 1;
        for (int j = 0; j < n; ++j)
            (j < i ? l : u).at<double>(i, j) = f.packed.at<double>(i, j);
    }
    lower = l.convertTo(type);
    upper = u.convertTo(type);
    permutation = p.convertTo(type);
    return true;
}

double determinant(const Mat &a) {
    const auto f = factor(a);
    if (!f.sign) return 0;
    double det = f.sign;
    for (int i = 0; i < a.rows; ++i)
        det *= f.packed.at<double>(i, i);
    return det;
}

bool solve(const Mat &a, const Mat &b, Mat &x) {
    MYCV_ASSERT(!b.empty() && b.type == a.type && b.rows == a.rows);
    const auto f = factor(a);
    if (!f.sign) return false;
    Mat rhs = b.convertTo(DEPTH_64F);
    // 在临时解中检查目标深度的范围，失败时保留调用者的输出。
    const double limit = a.type == F32C1 ? std::numeric_limits<float>::max()
                                         : std::numeric_limits<double>::max();
    Mat solution(b.rows, b.cols, F64C1);
    for (int j = 0; j < b.cols; ++j) {
        // 前代 L*y=P*b，再在同一列回代 U*x=y。
        for (int i = 0; i < a.rows; ++i) {
            double value = rhs.at<double>(f.order[i], j);
            for (int k = 0; k < i; ++k)
                value -= f.packed.at<double>(i, k) * solution.at<double>(k, j);
            solution.at<double>(i, j) = value;
        }
        for (int i = a.rows - 1; i >= 0; --i) {
            double value = solution.at<double>(i, j);
            for (int k = i + 1; k < a.rows; ++k)
                value -= f.packed.at<double>(i, k) * solution.at<double>(k, j);
            value /= f.packed.at<double>(i, i);
            if (!std::isfinite(value) || std::abs(value) > limit) return false;
            solution.at<double>(i, j) = value;
        }
    }
    solution.convertTo(x, a.type);
    return true;
}

bool invert(const Mat &a, Mat &inverse) {
    checkReal(a);
    MYCV_ASSERT(a.rows == a.cols);
    return solve(a, Mat::eye(a.rows, a.cols, a.type), inverse);
}
Mat invert(const Mat &a) {
    Mat inverse;
    MYCV_ASSERT(invert(a, inverse));
    return inverse;
}

namespace {
// 左乘 Householder 反射 H = I - 2vvᵀ。v 为单位向量，仅作用于第 k 行及以后。
void reflect(Mat &target, const std::vector<double> &v, int k) {
    for (int j = k; j < target.cols; ++j) {
        double dot = 0;
        for (int i = k; i < target.rows; ++i)
            dot += v[i] * target.at<double>(i, j);
        for (int i = k; i < target.rows; ++i)
            target.at<double>(i, j) -= 2 * v[i] * dot;
    }
}
} // namespace

void qr(const Mat &a, Mat &q, Mat &r) {
    checkReal(a);
    MYCV_ASSERT(&q != &r);
    const int m = a.rows, n = a.cols, rankSize = std::min(m, n), type = a.type;
    Mat upper = a.convertTo(DEPTH_64F);
    std::vector<std::vector<double>> vectors(rankSize, std::vector<double>(m));
    for (int k = 0; k < rankSize; ++k) {
        auto &v = vectors[k];
        double length = 0;
        for (int i = k; i < m; ++i) {
            v[i] = upper.at<double>(i, k);
            length = std::hypot(length, v[i]);
        }
        if (length == 0) continue;
        // 选同号相加，避免首项相减时损失有效数字。
        for (int i = k; i < m; ++i)
            v[i] /= length;
        v[k] += std::copysign(1.0, v[k]);
        const double scale = std::sqrt(2 * std::abs(v[k]));
        for (int i = k; i < m; ++i)
            v[i] /= scale;
        reflect(upper, v, k);
        for (int i = k + 1; i < m; ++i)
            upper.at<double>(i, k) = 0;
    }
    Mat basis = Mat::eye(m, rankSize, F64C1);
    for (int k = rankSize - 1; k >= 0; --k)
        reflect(basis, vectors[k], k);
    q = basis.convertTo(type);
    r = upper.rowRange(0, rankSize).convertTo(type);
}

namespace {
void rotateColumns(Mat &a, int p, int q, double cosine, double sine) {
    for (int i = 0; i < a.rows; ++i) {
        auto row = a.ptr<double>(i);
        const double x = row[p], y = row[q];
        row[p] = cosine * x - sine * y;
        row[q] = sine * x + cosine * y;
    }
}

// 单边 Jacobi，反复旋转列对使内积趋近于 0，同时累积右奇异向量。
bool orthogonalizePair(Mat &a, Mat &v, int p, int q) {
    double xx = 0, yy = 0, xy = 0;
    for (int i = 0; i < a.rows; ++i) {
        const auto row = a.ptr<double>(i);
        xx += row[p] * row[p];
        yy += row[q] * row[q];
        xy += row[p] * row[q];
    }
    // 输入已按最大元素归一化，数值上为零的列留给正交基补全。
    const double tolerance = std::numeric_limits<double>::epsilon() * a.rows;
    if (std::min(xx, yy) <= tolerance * tolerance ||
        std::abs(xy) <= tolerance * std::sqrt(xx) * std::sqrt(yy))
        return false;
    const double tau = (yy - xx) / (2 * xy);
    const double t = std::copysign(1.0, tau) / (std::abs(tau) + std::hypot(1.0, tau));
    const double cosine = 1 / std::hypot(1.0, t);
    rotateColumns(a, p, q, cosine, t * cosine);
    rotateColumns(v, p, q, cosine, t * cosine);
    return true;
}

// 零奇异值对应的列可自由选择。从标准基中选一个，去掉已确定的方向。
void completeColumn(Mat &u, int j, int &nextAxis) {
    while (nextAxis < u.rows) {
        const int k = nextAxis++;
        for (int i = 0; i < u.rows; ++i)
            u.at<double>(i, j) = i == k;
        for (int pass = 0; pass < 2; ++pass) {
            for (int col = 0; col < j; ++col) {
                double dot = 0;
                for (int i = 0; i < u.rows; ++i)
                    dot += u.at<double>(i, j) * u.at<double>(i, col);
                for (int i = 0; i < u.rows; ++i)
                    u.at<double>(i, j) -= dot * u.at<double>(i, col);
            }
        }
        double length = 0;
        for (int i = 0; i < u.rows; ++i)
            length = std::hypot(length, u.at<double>(i, j));
        if (length < 1e-8) continue;
        for (int i = 0; i < u.rows; ++i)
            u.at<double>(i, j) /= length;
        return;
    }
    throw std::runtime_error("svd: 无法补全正交基");
}

double jacobiSweeps(Mat &work, Mat &right) {
    const int m = work.rows, n = work.cols;
    // 缩放后再做列内积，避免大数平方溢出。
    double scale = 0;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            const double x = work.at<double>(i, j);
            MYCV_ASSERT(std::isfinite(x));
            scale = std::max(scale, std::abs(x));
        }
    if (scale > 0)
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j)
                work.at<double>(i, j) /= scale;
    bool changed = true;
    for (int sweep = 0; sweep < 100 && changed; ++sweep) {
        changed = false;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q)
                changed |= orthogonalizePair(work, right, p, q);
    }
    if (changed) throw std::runtime_error("svd: Jacobi 迭代未收敛");
    return scale;
}
} // namespace

void svd(const Mat &a, Mat &w, Mat &u, Mat &vt) {
    checkReal(a);
    MYCV_ASSERT(&w != &u && &w != &vt && &u != &vt);
    const bool wide = a.rows < a.cols;
    const int type = a.type;
    Mat work = (wide ? a.t() : a).convertTo(DEPTH_64F);
    const int m = work.rows, n = work.cols;
    Mat right = Mat::eye(n, n, F64C1);
    const double scale = jacobiSweeps(work, right);
    std::vector<double> lengths(n);
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i)
            lengths[j] = std::hypot(lengths[j], work.at<double>(i, j));
    std::sort(order.begin(), order.end(), [&](int x, int y) { return lengths[x] > lengths[y]; });
    Mat values(n, 1, F64C1), left(m, n, F64C1), rightT(n, n, F64C1);
    int nextAxis = 0;
    const double threshold = lengths[order.front()] * m * std::numeric_limits<double>::epsilon();
    for (int j = 0; j < n; ++j) {
        const int k = order[j];
        for (int i = 0; i < n; ++i)
            rightT.at<double>(j, i) = right.at<double>(i, k);
        if (lengths[k] <= threshold) {
            values.at<double>(j, 0) = 0;
            completeColumn(left, j, nextAxis);
        } else {
            values.at<double>(j, 0) = lengths[k] * scale;
            for (int i = 0; i < m; ++i)
                left.at<double>(i, j) = work.at<double>(i, k) / lengths[k];
        }
    }
    w = values.convertTo(type);
    u = (wide ? rightT.t() : left).convertTo(type);
    vt = (wide ? left.t() : rightT).convertTo(type);
}
} // namespace mycv
