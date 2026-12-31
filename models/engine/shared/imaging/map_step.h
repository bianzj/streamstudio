// 最大后验分析的有界步长求解；在固定容量的矩阵内仅处理当前有效控制变量。

#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace stream::map_detail {

inline constexpr int kMaxControls = 7;
using Controls = std::array<double, kMaxControls>;
using Matrix = std::array<Controls, kMaxControls>;

// Invert the leading block with partial pivoting and a relative pivot tolerance.
inline bool invert(Matrix& a, int n)
{
    Matrix inverse{};
    for (int i = 0; i < n; ++i) inverse[i][i] = 1.0;
    double scale = 0.0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) scale = std::max(scale, std::abs(a[i][j]));
    if (!(scale > 0.0) || !std::isfinite(scale)) return false;
    for (int column = 0; column < n; ++column) {
        int pivot = column;
        for (int row = column + 1; row < n; ++row)
            if (std::abs(a[row][column]) > std::abs(a[pivot][column])) pivot = row;
        if (!(std::abs(a[pivot][column]) > 1e-12 * scale)) return false;
        std::swap(a[pivot], a[column]);
        std::swap(inverse[pivot], inverse[column]);
        const double diagonal = a[column][column];
        for (int k = 0; k < n; ++k) { a[column][k] /= diagonal; inverse[column][k] /= diagonal; }
        for (int row = 0; row < n; ++row) {
            if (row == column) continue;
            const double factor = a[row][column];
            if (factor == 0.0) continue;
            for (int k = 0; k < n; ++k) { a[row][k] -= factor * a[column][k]; inverse[row][k] -= factor * inverse[column][k]; }
        }
    }
    a = inverse;
    return true;
}

// Minimize 0.5 d^T normal d - rhs^T d in the feasible box around x.
inline bool boundedMapStep(const Matrix& normal, const Controls& rhs, const Controls& x, const Controls& sd,
                           const Controls& low, const Controls& high, int n, Controls& next)
{
    Matrix scaled{};
    Controls force{}, lower{}, upper{}, step{};
    enum Active { Free, Lower, Upper, Fixed };
    std::array<Active, kMaxControls> active{};
    for (int i = 0; i < n; ++i) {
        force[i] = rhs[i] * sd[i];
        lower[i] = (low[i] - x[i]) / sd[i];
        upper[i] = (high[i] - x[i]) / sd[i];
        if (!(normal[i][i] > 0.0) || !std::isfinite(force[i])) return false;
        if (lower[i] == upper[i]) active[i] = Fixed;
        for (int j = 0; j < n; ++j) scaled[i][j] = normal[i][j] * sd[i] * sd[j];
    }
    for (int attempt = 0; attempt < 4 * n * n + 1; ++attempt) {
        std::array<int, kMaxControls> free{};
        int count = 0;
        for (int i = 0; i < n; ++i) if (active[i] == Free) free[count++] = i;
        Matrix reduced{};
        Controls freeForce{};
        for (int i = 0; i < count; ++i) {
            const int a = free[i];
            freeForce[i] = force[a];
            for (int j = 0; j < n; ++j) if (active[j] != Free) freeForce[i] -= scaled[a][j] * step[j];
            for (int j = 0; j < count; ++j) reduced[i][j] = scaled[a][free[j]];
        }
        if (count > 0 && !invert(reduced, count)) return false;
        Controls trial = step;
        int hit = -1;
        double fraction = 1;
        Active bound = Free;
        for (int i = 0; i < count; ++i) {
            const int a = free[i];
            trial[a] = 0;
            for (int j = 0; j < count; ++j) trial[a] += reduced[i][j] * freeForce[j];
            if (!std::isfinite(trial[a])) return false;
            if (trial[a] >= lower[a] && trial[a] <= upper[a]) continue;
            const bool hitsLower = trial[a] < lower[a];
            const double limit = hitsLower ? lower[a] : upper[a];
            const double ratio = (limit - step[a]) / (trial[a] - step[a]);
            if (ratio <= fraction) { fraction = ratio; hit = a; bound = hitsLower ? Lower : Upper; }
        }
        if (hit >= 0) {
            for (int i = 0; i < count; ++i) {
                const int a = free[i];
                step[a] = std::clamp(step[a] + fraction * (trial[a] - step[a]), lower[a], upper[a]);
            }
            step[hit] = bound == Lower ? lower[hit] : upper[hit];
            active[hit] = bound;
            continue;
        }
        step = trial;
        // A bound can be released if its multiplier makes an inward step decrease the quadratic.
        int release = -1;
        double violation = 1e-12;
        for (int i = 0; i < n; ++i) {
            if (active[i] != Lower && active[i] != Upper) continue;
            double remaining = force[i];
            for (int j = 0; j < n; ++j) remaining -= scaled[i][j] * step[j];
            const double inward = (active[i] == Lower ? remaining : -remaining) / scaled[i][i];
            if (inward > violation) { release = i; violation = inward; }
        }
        if (release >= 0) {
            active[release] = Free;
            continue;
        }
        next = x;
        for (int i = 0; i < n; ++i)
            next[i] = active[i] == Lower ? low[i] : active[i] == Upper ? high[i] : std::clamp(x[i] + step[i] * sd[i], low[i], high[i]);
        return true;
    }
    return false;
}

}  // namespace stream::map_detail
