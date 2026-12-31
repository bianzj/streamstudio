// C++ / GLSL 共享的体元植被角度关系。坐标轴 Y 朝上；LIDF 频率已由宿主按物性表计算。
#ifndef VOXEL_LEAF_SHARED_H
#define VOXEL_LEAF_SHARED_H
#ifdef __cplusplus
#define VL_CANOPY_FN template<class Leaf> inline
#define VL_CANOPY const Leaf&
#define VL_PI 3.14159265358979323f
using lidf::lidfGamma;
using lidf::lidfProjection;
using std::abs;
// 为 C++ 路径补齐 GLSL 的平方根倒数运算。
inline float inversesqrt(float x) { return 1.0f / std::sqrt(x); }
#else
#define VL_CANOPY_FN
#define VL_CANOPY Canopy
#define VL_PI PI
#endif

// 模块：冠层叶片投影 G。输入：Canopy（含 lidf 频率与常数 G）、方向（无需归一化）。
// 输出：G；lidfValid==0 时回退为用户常数 G，否则用 LIDF 按天顶角余弦 mu=|dir.y| 计算。
// Leaf projection function G(Omega) of a turbid canopy (Ross): from the SAIL
// leaf inclination classes when the host derived them from LIDFa/LIDFb,
// otherwise the constant user G. direction need not be normalized.
VL_CANOPY_FN float CanopyProjection(VL_CANOPY canopy, vec3 direction)
{
    if (canopy.lidfValid == 0) return canopy.G;
    float length2 = dot(direction, direction);
    float mu = length2 > 1.0e-24 ? abs(direction.y) * inversesqrt(length2) : 1.0;
    return lidfProjection(canopy.lidf, mu);
}

// 模块：Ross (1981) 双朗伯球形叶散射相函数（论文形式）。输出 x = GammaR/(ρ+τ) 的系数形式
//       (sin a - a cos a)/(3π)，y = cos a/3（带符号，使后向散射只含 ρ/3，见下方原注释）。
//       其中 a 为入射与散射传播方向的夹角（a=π 为后向散射）。
//-- leaf scattering phase function
///----------------------------------------------
vec2 scattering_phase_function_direct_XZY_paper(vec3 directioni,vec3 directionj)
{
     vec2 Gamma;
    //入射方向与出射方向的夹角余弦值; Cosine value of scattering angle between incident direction and exit direction
    // 2026-12-05：原先由 acos(y)、atan2 重建球面坐标再用球面三角公式求 cosa，浮点舍入会让 |cosa| 略大于 1，
    // 观测方向与太阳方向重合或相反（热点/逆热点）时 acos(cosa) 得 NaN 并污染像元。
    // 改为单位向量点积并钳位到 [-1, 1]；对单位向量与原公式在舍入误差内相同。
    float cosa = clamp(dot(normalize(directioni), normalize(directionj)), -1.0, 1.0);
    // scattering angle
    float a = acos(cosa);
    float sina = sqrt(max(1.0 - cosa * cosa, 0.0));
    // Ross (1981) bi-Lambertian spherical leaves; a is the angle between the
    // incident and scattered propagation directions (a = pi: backscatter):
    //   Gamma = (rho+tau)/(3 pi) (sin a - a cos a) + tau/3 cos a
    // Gamma.y is signed so that backscatter carries rho/3 only.
    Gamma.x = (sina - a * cosa) / (3 * VL_PI);
    Gamma.y = cosa / 3.0;
    return Gamma;
}

// 模块：CanopyPhase —— 冠层面积散射相函数，输出 vec2(GammaR, GammaT-GammaR)。
//       有 LIDF 时精确积分 SAIL 各类（lidf_common.h）；否则用球形形状乘 G/0.5 缩放，保证能量守恒。
// Area scattering phase function of a canopy with the arguments of
// scattering_phase_function_direct_XZY_paper: towardSource points to the
// source, rayDirection from the observer into the scene (the scattered light
// propagates along -rayDirection). Returns x = GammaR, y = GammaT - GammaR, so
// Gamma = x (rho + tau) + y tau, normalized as (1/pi) int Gamma = (rho+tau) G.
// With a LIDF the SAIL classes are integrated exactly (lidf_common.h);
// otherwise the spherical shape is scaled to the constant G (G/0.5), so that
// Gamma/G stays energy conserving for any G.
VL_CANOPY_FN vec2 CanopyPhase(VL_CANOPY canopy, vec3 towardSource, vec3 rayDirection)
{
    if (canopy.lidfValid == 0)
        return scattering_phase_function_direct_XZY_paper(towardSource, rayDirection)
            * (max(canopy.G, 0.0) / 0.5f);
    vec3 s = normalize(towardSource);
    vec3 o = -normalize(rayDirection);
    float gammaR = 0.0;
    float gammaT = 0.0;
    lidfGamma(canopy.lidf, s.x, s.y, s.z, o.x, o.y, o.z, gammaR, gammaT);
    return vec2(gammaR, gammaT - gammaR);
}


// 模块：Hotspot_Kuusk —— 太阳路径与观测路径的双向空隙概率 P（含热点相关项），公式见下方原注释。
// 输入：directioni/directionj（均指向场景外，y 向上）、pl_from/pl_to（两路径长度）、density、
//       hs（叶片尺寸，m）、gFrom/gTo（两方向叶片投影 G）；输出：P（无相关时等于 Ts·Tv）。
// 步骤 1：求太阳/观测天顶角正切 tans/tanv（cos 下限 1e-3 防止掠射发散）与相对方位 cosphi，
//         得到 dso；水平投影过短时视为同方位（cosphi=1）。
// 步骤 2：a = ks = dso·z/hs（z 为竖直深度）；(1-e^-a)/a 在 a≤0.1 时用一阶展开避免舍入。
// 步骤 3：组装指数项 xx，G 相等时用原先的化简式（保持旧结果），输出 exp(xx·density)。
// Kuusk (1991, 1995) bidirectional gap probability of the sun and view paths
// from a scattering point, both directions pointing away from the scene:
//   P = exp(-rho (Gs ls + Gv lv) + rho sqrt(Gs Gv ls lv) (1 - exp(-a)) / a)
// with a = z * dso / hs, z the vertical depth, hs the leaf size in metres and
//   dso = sqrt(tan^2 ts + tan^2 tv - 2 tan ts tan tv cos(phi_s - phi_v)),
// so a vanishes in the exact backscatter direction (full correlation).
// gFrom/gTo are the leaf projections G of the sun and view directions, the
// same ones used for the extinction that defined pl_from/pl_to (SAIL uses
// sqrt(ks ko) for the correlated term); without correlation P = Ts * Tv.
float Hotspot_Kuusk(vec3 directioni,vec3 directionj, float pl_from, float pl_to, float density, float hs,
                    float gFrom, float gTo)
{
    float mus = max(directioni.y, 1.0e-3);
    float muv = max(directionj.y, 1.0e-3);
    float tans = sqrt(max(1.0 - mus * mus, 0.0)) / mus;
    float tanv = sqrt(max(1.0 - muv * muv, 0.0)) / muv;
    vec2 sunAzimuth = vec2(directioni.x, directioni.z);
    vec2 viewAzimuth = vec2(directionj.x, directionj.z);
    float cosphi = (dot(sunAzimuth, sunAzimuth) > 1.0e-12 && dot(viewAzimuth, viewAzimuth) > 1.0e-12)
        ? dot(normalize(sunAzimuth), normalize(viewAzimuth)) : 1.0;
    float dso = sqrt(max(tans * tans + tanv * tanv - 2.0 * tans * tanv * cosphi, 0.0));
    float depth = sqrt(max(pl_from * mus, 0.0) * max(pl_to * muv, 0.0));
    float ks = dso * depth / max(hs, 1.0e-6);
    float xtemp = ks <= 0.1 ? 1.0 - ks * 0.5 : (1.0 - exp(-ks)) / ks;
    float chs = sqrt(max(pl_from * pl_to, 0.0)) * xtemp;
    float gs = max(gFrom, 0.0);
    float gv = max(gTo, 0.0);
    float xx = gs == gv ? (chs - pl_from - pl_to) * gs // constant G: the former expression
        : sqrt(gs * gv) * chs - gs * pl_from - gv * pl_to;
    float hotspot = exp(xx * density);
    return hotspot;
}



// 由非负叶面积指数估算冠层再碰撞概率，供体元短波多次散射计算使用。
// 经验式 0.88·(1−exp(−0.7·LAI^0.75)) 的原始标定出处未注明。
float calReCor(float lai)
{
    float reCor = 0.88 * (1 - exp(-0.7 * pow(lai, 0.75)));
    return reCor;
}

#undef VL_CANOPY_FN
#undef VL_CANOPY
#undef VL_PI
#endif
