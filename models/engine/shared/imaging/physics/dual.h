// ==========================================================================
// 文件：dual.h
// 功能：前向模式自动微分类型 Dual<N>（别名 Ad）及其数学函数，供可微物理核心使用
// 主要模块：
//   1. Dual<N>：值 v + N 个偏导数 d，四则运算与比较运算符
//   2. Ad / kAdSize：同化实际使用的 8 维版本
//   3. ad:: 命名空间：exp/log/sqrt/pow 等数学函数，对 double 与 Dual 两种类型同名重载
//   4. ad::min / max / clamp：与 std 版本相同的取舍规则，导数取被选中分支
// 数据流：canopy、radiosity、soil_emissivity、shortwave、energy 等核心以标量类型为模板参数；
//         正向成像用 double，同化/反演用 Ad 运行同一份代码，得到精确雅可比
// 约定：导数只对被选中的分支有效（限幅处导数为 0、min/max 取较小/较大者的导数）；
//       sqrt/cbrt/pow 在 0 处导数取 0 以避免产生 inf/NaN；ad:: 函数对 double 的行为与 std 完全一致
// ==========================================================================

#pragma once
// Forward-mode automatic differentiation for the differentiable STREAM operators.
//
// Dual<N> carries a value and N partial derivatives. The canopy, hom3 radiosity, soil emissivity, shortwave and
// energy-balance kernels are templates on their scalar type: the forward model runs them with double, the
// assimilation runs the same code with Ad and obtains exact derivatives (no finite differences, no second copy of
// the physics). Branches and clamps follow the value, so derivatives are those of the active branch.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace stream {

template <int N>
struct Dual {
    double v = 0.0;
    std::array<double, N> d{};

    Dual() = default;
    // 将常量提升为零梯度的对偶数。
    Dual(double value) : v(value) {}  // constants promote implicitly
    // 为指定控制量播种单位导数，越界时保留零梯度。
    static Dual seed(double value, int index)
    {
        Dual result(value);
        if (index >= 0 && index < N) result.d[index] = 1.0;
        return result;
    }

    // 将值和各控制方向的导数分别累加。
    Dual& operator+=(const Dual& o) { v += o.v; for (int i = 0; i < N; ++i) d[i] += o.d[i]; return *this; }
    // 逐分量扣除另一个对偶数的值和梯度。
    Dual& operator-=(const Dual& o) { v -= o.v; for (int i = 0; i < N; ++i) d[i] -= o.d[i]; return *this; }
    // 先用未更新的值计算乘积法则，再覆盖原值。
    Dual& operator*=(const Dual& o)
    {
        for (int i = 0; i < N; ++i) d[i] = d[i] * o.v + v * o.d[i];
        v *= o.v;
        return *this;
    }
    // 缓存商以应用商法则，分母非零由调用方保证。
    Dual& operator/=(const Dual& o)
    {
        const double q = v / o.v;
        for (int i = 0; i < N; ++i) d[i] = (d[i] - q * o.d[i]) / o.v;
        v = q;
        return *this;
    }
    // 通过左操作数副本累加，保留两侧原梯度。
    friend Dual operator+(Dual a, const Dual& b) { return a += b; }
    // 对左操作数副本做差，同时传播梯度差。
    friend Dual operator-(Dual a, const Dual& b) { return a -= b; }
    // 在副本上应用乘积法则。
    friend Dual operator*(Dual a, const Dual& b) { return a *= b; }
    // 在副本上应用商法则，不修改分母。
    friend Dual operator/(Dual a, const Dual& b) { return a /= b; }
    // 同时反转原值与所有导数的符号。
    friend Dual operator-(Dual a) { a.v = -a.v; for (int i = 0; i < N; ++i) a.d[i] = -a.d[i]; return a; }
    // 一元正号保留原值与各方向梯度。
    friend Dual operator+(const Dual& a) { return a; }
    // 严格小于只比较原值，不对梯度排序。
    friend bool operator<(const Dual& a, const Dual& b) { return a.v < b.v; }
    // 严格大于只比较原值，不对梯度排序。
    friend bool operator>(const Dual& a, const Dual& b) { return a.v > b.v; }
    // 小于等于允许值相同而梯度不同。
    friend bool operator<=(const Dual& a, const Dual& b) { return a.v <= b.v; }
    // 大于等于允许值相同而梯度不同。
    friend bool operator>=(const Dual& a, const Dual& b) { return a.v >= b.v; }
    // 判断数值相等时忽略各控制量的导数。
    friend bool operator==(const Dual& a, const Dual& b) { return a.v == b.v; }
    // 按原值判异；导数差异本身不改变分支。
    friend bool operator!=(const Dual& a, const Dual& b) { return a.v != b.v; }
};

// 别名：同化的控制量个数上限为 8，Ad 即 8 维 Dual。
// Controls of one pixel never exceed 8 (four component temperatures + soil moisture + Vcmax + LAI).
constexpr int kAdSize = 8;
using Ad = Dual<kAdSize>;

namespace ad {

// 工具：value 取出标量值；chain 按链式法则 d(f(x)) = f'(x)·dx 构造结果，
//       各一元函数据此给出函数值 f 与导数 df。
inline double value(double x) { return x; }
// 提取不含梯度的标量供条件判断。
template <int N> double value(const Dual<N>& x) { return x.v; }

// 用局部导数缩放输入梯度，将函数值和梯度组合成结果。
template <int N>
Dual<N> chain(const Dual<N>& x, double f, double df)
{
    Dual<N> result(f);
    for (int i = 0; i < N; ++i) result.d[i] = df * x.d[i];
    return result;
}

// 纯标量指数走标准库，不构造导数数组。
inline double exp(double x) { return std::exp(x); }
// 复用指数函数值作为局部导数。
template <int N> Dual<N> exp(const Dual<N>& x) { const double e = std::exp(x.v); return chain(x, e, e); }
// 用标准库计算指数减一，避免小量相减损失精度。
inline double expm1(double x) { return std::expm1(x); }
// 保持小量指数差的精度，导数仍按指数函数传播。
template <int N> Dual<N> expm1(const Dual<N>& x) { return chain(x, std::expm1(x.v), std::exp(x.v)); }
// 纯标量自然对数沿用标准库的定义域行为。
inline double log(double x) { return std::log(x); }
// 以输入倒数为局部导数传播自然对数梯度。
template <int N> Dual<N> log(const Dual<N>& x) { return chain(x, std::log(x.v), 1.0 / x.v); }
// 用标准库直接计算 log(1+x)，避免先加一的精度损失。
inline double log1p(double x) { return std::log1p(x); }
// 按 1/(1+x) 缩放梯度并保留小量对数的精度。
template <int N> Dual<N> log1p(const Dual<N>& x) { return chain(x, std::log1p(x.v), 1.0 / (1.0 + x.v)); }
// 纯标量直接求十进制对数。
inline double log10(double x) { return std::log10(x); }
// 将自然对数梯度除以 ln(10) 得到十进制对数梯度。
template <int N> Dual<N> log10(const Dual<N>& x) { return chain(x, std::log10(x.v), 1.0 / (x.v * std::log(10.0))); }
// 纯标量平方根沿用标准库的定义域行为。
inline double sqrt(double x) { return std::sqrt(x); }
// 用平方根值计算局部导数；根为零时取零导数。
template <int N> Dual<N> sqrt(const Dual<N>& x)
{
    const double s = std::sqrt(x.v);
    return chain(x, s, s > 0.0 ? 0.5 / s : 0.0);
}
// 以实数立方根处理正、负标量。
inline double cbrt(double x) { return std::cbrt(x); }
// 按立方根平方的倒数传播梯度，在零点取零导数。
template <int N> Dual<N> cbrt(const Dual<N>& x)
{
    const double c = std::cbrt(x.v);
    return chain(x, c, c != 0.0 ? 1.0 / (3.0 * c * c) : 0.0);
}
// 纯标量双曲正弦走标准库。
inline double sinh(double x) { return std::sinh(x); }
// 用双曲余弦作为双曲正弦的局部导数。
template <int N> Dual<N> sinh(const Dual<N>& x) { return chain(x, std::sinh(x.v), std::cosh(x.v)); }
// 返回以弧度表示的标量反正切。
inline double atan(double x) { return std::atan(x); }
// 按 1/(1+x²) 缩放反正切梯度。
template <int N> Dual<N> atan(const Dual<N>& x) { return chain(x, std::atan(x.v), 1.0 / (1.0 + x.v * x.v)); }
// 求纯标量绝对值，不携带导数。
inline double abs(double x) { return std::abs(x); }
// 负值时翻转梯度；零点沿用非负分支。
template <int N> Dual<N> abs(const Dual<N>& x) { return x.v < 0.0 ? -x : x; }
// 底数与指数均为标量时直接调用标准库。
inline double pow(double x, double p) { return std::pow(x, p); }
// 固定指数时对底数求导，底数为零时取零导数。
template <int N> Dual<N> pow(const Dual<N>& x, double p)
{
    const double f = std::pow(x.v, p);
    return chain(x, f, x.v != 0.0 ? p * f / x.v : 0.0);
}
// 固定底数时对指数求导，要求底数可取自然对数。
template <int N> Dual<N> pow(double base, const Dual<N>& e)
{
    const double f = std::pow(base, e.v);
    return chain(e, f, f * std::log(base));
}

// 判定：对 Dual 只检查值 v，不检查导数。
inline bool isfinite(double x) { return std::isfinite(x); }
// 只检查原值的有限性，不验证导数分量。
template <int N> bool isfinite(const Dual<N>& x) { return std::isfinite(x.v); }

// Same selection rules as std::min / std::max / std::clamp (first argument kept on ties, NaN passes clamp),
// so the double instantiation reproduces the original forward code exactly.
inline double min(double a, double b) { return std::min(a, b); }
// 标量最大值沿用标准库的相等值选择规则。
inline double max(double a, double b) { return std::max(a, b); }
// 将标量限制在给定闭区间内。
inline double clamp(double x, double low, double high) { return std::clamp(x, low, high); }
// 选较小值及其梯度；相等时保留左参数。
template <int N> Dual<N> min(const Dual<N>& a, const Dual<N>& b) { return b.v < a.v ? b : a; }
// 常数更小时返回零梯度，否则保留左参数梯度。
template <int N> Dual<N> min(const Dual<N>& a, double b) { return b < a.v ? Dual<N>(b) : a; }
// 右值严格更小时保留其梯度，否则返回常数。
template <int N> Dual<N> min(double a, const Dual<N>& b) { return b.v < a ? b : Dual<N>(a); }
// 选较大值及其梯度；相等时保留左参数。
template <int N> Dual<N> max(const Dual<N>& a, const Dual<N>& b) { return a.v < b.v ? b : a; }
// 常数更大时返回零梯度，否则保留左参数梯度。
template <int N> Dual<N> max(const Dual<N>& a, double b) { return a.v < b ? Dual<N>(b) : a; }
// 右值严格更大时保留其梯度，否则返回常数。
template <int N> Dual<N> max(double a, const Dual<N>& b) { return a < b.v ? b : Dual<N>(a); }
// 越过常数边界时截断梯度，恰在边界时保留输入梯度。
template <int N> Dual<N> clamp(const Dual<N>& x, double low, double high)
{
    return x.v < low ? Dual<N>(low) : high < x.v ? Dual<N>(high) : x;
}
// 越界时采用对应边界的梯度，区间内沿用输入梯度。
template <int N> Dual<N> clamp(const Dual<N>& x, const Dual<N>& low, const Dual<N>& high)
{
    return x.v < low.v ? low : high.v < x.v ? high : x;
}
// 低于下限时梯度归零，高于上限时采用上限的梯度。
template <int N> Dual<N> clamp(const Dual<N>& x, double low, const Dual<N>& high)
{
    return x.v < low ? Dual<N>(low) : high.v < x.v ? high : x;
}
// 仅在常数输入高于可微上限时传递上限梯度。
template <int N> Dual<N> clamp(double x, double low, const Dual<N>& high)
{
    return x < low ? Dual<N>(low) : high.v < x ? high : Dual<N>(x);
}

}  // namespace ad
}  // namespace stream
