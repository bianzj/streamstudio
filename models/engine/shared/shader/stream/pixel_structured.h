// ==========================================================================
// 文件：pixel_structured.h
// 功能：像元引擎非均质冠层（垄行 row3、离散树冠 crown2）的标准闭合——GLSL 4.50 / C++17 单源核（2026-12-11，
//   像元引擎完整 GPU 版本）。C++ 端由 physics/pixel_kernels.h 在 pxd（double）里包含，结构化冠层的原实现
//   （structured_canopy.cpp）与它逐位相同（tests/stream/pixel_kernel_check.cpp 守住）；GLSL 端由 pixel_imaging.comp 包含（float）。
//   只有 double / float 两种实例化（结构化冠层不做自动微分：同化与反演按均质冠层）。须先包含 pixel_canopy.h。
// 主要模块（与 TiRT canopy_closure / row_closure / crown_parametric / node_radiosity / gap 逐函数对应）：
//   1. 垄行间隙率 px_rowGap（六种条带情形）、树冠间隙率 px_crownGap
//   2. 两相替代 px_phases、补偿联合间隙 px_layer、条件土壤 px_conditionedSoil、树冠土壤两项 px_crownSoilFractions
//   3. 四组分比例 px_structuredFractions
//   4. 节点：半球间隙（px_soilGaps / px_hemisphericalGap / 查找表插值 px_catmullRom）、px_structuredNodes、px_splitDirection
//   5. 多次散射 px_structuredThermalScatter / px_structuredShortwaveMultiple，权重 px_structuredThermalWeights，
//      反射率 px_structuredReflectance
//   6. 坡面：px_slopeDirection、px_structuredSlopeThermalWeights、px_structuredSlopeReflectance
// 约定：角度为度；方位自北顺时针；kind 0 均质、1 垄行、2 树冠。float 下的数值改写用宏区分（PX_PHASE_*、PX_TINY2、
//   PX_BLOCK_SERIES），C++ 保持原常数。
// ==========================================================================
#ifndef PIXEL_STRUCTURED_H
#define PIXEL_STRUCTURED_H

#ifndef __cplusplus
// 单位区间上的 32 点 Gauss-Legendre（升序；structured_canopy.cpp UnitGauss<32> 同一算法）。
const float PX_GAUSS32_NODE[32] = float[32](0.00136806908, 0.00719424423, 0.0176188722, 0.0325469620, 0.0518394221, 0.0753161931, 0.102758102, 0.133908941, 0.168477867, 0.206142121, 0.246550046, 0.289324362, 0.334065699, 0.380356319, 0.427764019, 0.475846167, 0.524153833, 0.572235981, 0.619643681, 0.665934301, 0.710675638, 0.753449954, 0.793857879, 0.831522133, 0.866091059, 0.897241898, 0.924683807, 0.948160578, 0.967453038, 0.982381128, 0.992805756, 0.998631931);
const float PX_GAUSS32_WEIGHT[32] = float[32](0.00350930500, 0.00813719737, 0.0126960327, 0.0171369315, 0.0214179490, 0.0254990296, 0.0293420467, 0.0329111114, 0.0361728971, 0.0390969479, 0.0416559621, 0.0438260465, 0.0455869393, 0.0469221995, 0.0478193600, 0.0482700443, 0.0482700443, 0.0478193600, 0.0469221995, 0.0455869393, 0.0438260465, 0.0416559621, 0.0390969479, 0.0361728971, 0.0329111114, 0.0293420467, 0.0254990296, 0.0214179490, 0.0171369315, 0.0126960327, 0.00813719737, 0.00350930500);
#define PX_GAUSS32_NODE_AT(i) PX_GAUSS32_NODE[i]
#define PX_GAUSS32_WEIGHT_AT(i) PX_GAUSS32_WEIGHT[i]
#define PX_INF uintBitsToFloat(0x7f800000u)
#define PX_DATAN2(y, x) atan(y, x)
#define PX_DFLOOR(x) floor(x)
// float：两相替代的“几乎相等 / 几乎为 1”判据放宽到 float 可分辨的量级；树冠透过率的小参数级数用到 x⁵。
#define PX_PHASE_DEPTH_EPS 1e-12
#define PX_PHASE_EQUAL_EPS 1e-7
#define PX_PHASE_ONE (1.0 - 6e-8)
#define PX_TINY2 1e-12
#define PX_BLOCK_SERIES 0.1
#endif

#define PX_DEG (PX_D(PX_PI) / PX_D(180.0))
#define PX_PHASE_LAI 1.0e-4
#define PX_HEMI_AZIMUTHS 24
#define PX_S_NODES 3
#define PX_S_STATES 4

// 冠层结构（structured_canopy.h CanopyStructure）。
struct PxStructure {
    int kind;  // 0 均质，1 垄行，2 树冠
    PX_D rowWidth;
    PX_D rowBlank;
    PX_D rowHeight;
    PX_D rowAzimuth;
    PX_D crownDensity;
    PX_D crownVertical;
    PX_D crownHorizontal;
    PX_D crownBase;
};

// 垄行按空行宽度比例、树冠按泊松空隙概率求水平开敞份额。
PX_FN PX_D px_openFraction(PX_IN(PxStructure) s)
{
    if (s.kind == 1) return s.rowBlank / (s.rowWidth + s.rowBlank);
    if (s.kind == 2) return PX_DEXP(-s.crownDensity * PX_D(PX_PI) * s.crownHorizontal * s.crownHorizontal);
    return PX_D(0.0);
}

// 仅垄行使用显式行向，其他结构返回零方位。
PX_FN PX_D px_rowAzimuthOf(PX_IN(PxStructure) s) { return s.kind == 1 ? s.rowAzimuth : PX_D(0.0); }
// 取天顶角绝对值并限制到 89.999°，避免掠射奇异点。
PX_FN PX_D px_clampZenith(PX_D angle) { return PX_DMIN(PX_DABS(angle), PX_D(89.999)); }

// Python 的浮点取模（结果与除数同号）。
PX_FN PX_D px_pythonMod(PX_D value, PX_D modulus)
{
    PX_D result = PX_DFMOD(value, modulus);
    if (result != PX_D(0.0) && (result < PX_D(0.0)) != (modulus < PX_D(0.0))) result += modulus;
    return result;
}

// canopy_closure._relative：方位差折到 [0, 180]。
PX_FN PX_D px_relativeAzimuthDeg(PX_D viewAzimuth, PX_D sunAzimuth)
{
    return PX_DABS(px_pythonMod(viewAzimuth - sunAzimuth + PX_D(180.0), PX_D(360.0)) - PX_D(180.0));
}

// ---------------------------------------------------------------- 垄行间隙率
// gap._strip_pair：c1 e^−x1 + c2 e^−x2 + k (e^−x2 − e^−x1)，差值用 expm1 保精度。
PX_FN PX_D px_stripPair(PX_D c1, PX_D x1, PX_D c2, PX_D x2, PX_D k)
{
    return c1 * PX_DEXP(-x1) + c2 * PX_DEXP(-x2) - k * PX_DEXP(-x2) * PX_DEXPM1(x2 - x1);
}

// 垄行方向间隙率（gap.gap_probability_row_analytical）：行间不足行距 3% 时退化为 Beer 定律。
PX_FN PX_D px_rowGap(PX_D lai, PX_D width, PX_D blank, PX_D height, PX_D zenithDeg, PX_D relativeDeg)
{
    PX_D spacing = width + blank;
    PX_D cosine = PX_DCOS(zenithDeg * PX_DEG);
    if (blank / spacing < PX_D(0.03)) return PX_DEXP(-PX_D(PX_LEAF_G) * lai / cosine);
    PX_D density = lai * spacing / width / height;
    PX_D relative = px_pythonMod(PX_DABS(relativeDeg), PX_D(180.0));
    PX_D gap = PX_D(0.0);
    PX_D g = PX_D(PX_LEAF_G);
    if (relative == PX_D(0.0) || zenithDeg == PX_D(0.0)) {
        gap = (width * PX_DEXP(-g * height * density / cosine) + blank) / spacing;
    } else {
        PX_D sr = PX_DSIN(relative * PX_DEG);
        PX_D w = width / sr;
        PX_D b = blank / sr;
        PX_D s = w + b;
        PX_D tangent = PX_DTAN(zenithDeg * PX_DEG);
        PX_D sine = PX_DSIN(zenithDeg * PX_DEG);
        PX_D cotangent = PX_D(1.0) / tangent;
        PX_D projected = height * tangent;
        PX_D number = PX_DFLOOR(projected / s);
        PX_D k = PX_D(2.0) * sine / g / density;
        PX_D part14 = px_stripPair(number * s + w - projected, g * density * (height - number * b * cotangent) / cosine,
                                   number * s + b - projected, number * g * density * w * cotangent / cosine, k) / s;
        PX_D part2 = px_stripPair(-number * s - w + projected, (number + PX_D(1.0)) * g * density * w * cotangent / cosine,
                                  number * s + b - projected, number * g * density * w * cotangent / cosine, k) / s;
        PX_D part36 = px_stripPair(-number * s - w + projected, (number + PX_D(1.0)) * g * density * w * cotangent / cosine,
                                   -number * s - b + projected, g * density * (height - (number + PX_D(1.0)) * b * cotangent) / cosine, k) / s;
        PX_D part5 = px_stripPair(number * s + w - projected, g * density * (height - number * b * cotangent) / cosine,
                                  -number * s - b + projected, g * density * (height - (number + PX_D(1.0)) * b * cotangent) / cosine, k) / s;
        // 与 TiRT 相同的判断顺序：区间端点重合时后一种情形覆盖前一种。
        bool matched = false;
        PX_D base = number * s;
        if (w <= b) {
            if (base <= projected && projected <= base + w) { gap = part14; matched = true; }
            if (base + w <= projected && projected <= base + b) { gap = part2; matched = true; }
            if (base + b <= projected && projected <= base + s) { gap = part36; matched = true; }
        } else {
            if (base <= projected && projected <= base + b) { gap = part14; matched = true; }
            if (base + b <= projected && projected <= base + w) { gap = part5; matched = true; }
            if (base + w <= projected && projected <= base + s) { gap = part36; matched = true; }
        }
        if (!matched) gap = projected < base ? part14 : part36;
    }
    return PX_DCLAMP(gap, PX_D(0.0), PX_D(1.0));
}

// ---------------------------------------------------------------- 两相替代与补偿联合间隙（row_closure）
// 空相份额 clear 与覆盖相光学厚度 covered：(1 − c) t = depth、c + (1 − c) e^−t = gap（二分）。
PX_FN void px_phases(PX_D gap, PX_D depth, PX_OUT(PX_D) clear, PX_OUT(PX_D) covered)
{
    if (depth < PX_D(PX_PHASE_DEPTH_EPS)) { clear = PX_D(1.0); covered = PX_D(0.0); return; }
    gap = PX_DMIN(PX_DMAX(gap, PX_DEXP(-depth)), PX_D(PX_PHASE_ONE));
    if (gap - PX_DEXP(-depth) < PX_D(PX_PHASE_EQUAL_EPS)) { clear = PX_D(0.0); covered = depth; return; }
    PX_D low = depth;
    PX_D high = PX_D(2.0) * depth;
    for (int doubling = 0; doubling < 1100 && depth / high * -PX_DEXPM1(-high) > PX_D(1.0) - gap; ++doubling) high *= PX_D(2.0);
    for (int iteration = 0; iteration < 80; ++iteration) {
        PX_D middle = PX_D(0.5) * (low + high);
        if (depth / middle * -PX_DEXPM1(-middle) > PX_D(1.0) - gap) low = middle;
        else high = middle;
    }
    covered = PX_D(0.5) * (low + high);
    clear = PX_D(1.0) - depth / covered;
}

// 周期为 period 的两条带（长 a、b，中心相距 offset）的重叠长度。
PX_FN PX_D px_stripOverlap(PX_D a, PX_D b, PX_D offset, PX_D period)
{
    PX_D d = px_pythonMod(PX_DABS(offset), period);
    d = PX_DMIN(d, period - d);
    return PX_DMIN(PX_DMIN(a, b), PX_DMAX(PX_D(0.0), PX_D(0.5) * (a + b) - d) + PX_DMAX(PX_D(0.0), PX_D(0.5) * (a + b) - (period - d)));
}

struct PxLayer {
    PX_D joint;
    PX_D viewGap;
    PX_D sunPath;
};

// 垄行顶部 fraction 部分的补偿联合间隙、观测间隙与覆盖相内的太阳路径透过率。
PX_FN PxLayer px_layer(PX_D lai, PX_D width, PX_D blank, PX_D height, PX_D sunZenith, PX_D sunRelative,
                       PX_D viewZenith, PX_D viewRelative, PX_D correlation, PX_D fraction)
{
    PX_D layerLai = lai * fraction;
    PX_D layerHeight = height * fraction;
    PX_D gs = px_rowGap(layerLai, width, blank, layerHeight, sunZenith, sunRelative);
    PX_D gv = px_rowGap(layerLai, width, blank, layerHeight, viewZenith, viewRelative);
    PX_D cs;
    PX_D ts;
    PX_D cv;
    PX_D tv;
    px_phases(gs, PX_D(PX_LEAF_G) * layerLai / PX_DCOS(sunZenith * PX_DEG), cs, ts);
    px_phases(gv, PX_D(PX_LEAF_G) * layerLai / PX_DCOS(viewZenith * PX_DEG), cv, tv);
    PX_D period = width + blank;
    PX_D shiftSun = layerHeight * PX_DTAN(sunZenith * PX_DEG) * PX_DSIN(sunRelative * PX_DEG);
    PX_D shiftView = layerHeight * PX_DTAN(viewZenith * PX_DEG) * PX_DSIN(viewRelative * PX_DEG);
    PX_D a = PX_D(1.0) - cs;
    PX_D b = PX_D(1.0) - cv;
    PX_D both = px_stripOverlap(a * period, b * period, PX_D(0.5) * (shiftSun - shiftView), period) / period;
    PX_D leaf = correlation == PX_D(0.0) ? PX_D(1.0) : -PX_DEXPM1(-correlation * fraction) / (correlation * fraction);
    PX_D shared_ = PX_DMIN(PX_DMIN(ts, tv), PX_DSQRT(ts * tv) * leaf);
    PX_D joint = (PX_D(1.0) - a - b + both) + (a - both) * PX_DEXP(-ts) + (b - both) * PX_DEXP(-tv) +
                 both * PX_DEXP(-(ts + tv - shared_));
    PxLayer result;
    result.joint = PX_DMIN(PX_DMIN(joint, gs), gv);
    result.viewGap = gv;
    result.sunPath = PX_DEXP(-(ts - shared_));
    return result;
}

// tan 空间里太阳与观测方向的角距离。
PX_FN PX_D px_separation(PX_D viewZenith, PX_D viewAzimuth, PX_D sunZenith, PX_D sunAzimuth)
{
    PX_D tanSun = PX_DTAN(sunZenith * PX_DEG);
    PX_D tanView = PX_DTAN(viewZenith * PX_DEG);
    PX_D halfAngle = PX_DSIN((viewAzimuth - sunAzimuth) * PX_DEG / PX_D(2.0));
    return PX_DSQRT(PX_DMAX(PX_D(0.0), (tanView - tanSun) * (tanView - tanSun) + PX_D(4.0) * tanView * tanSun * halfAngle * halfAngle));
}

// row_closure.leaf_correlation（按绝对方位）：w = (1 − e^−a)/a。
PX_FN PX_D px_leafCorrelationAzimuth(PX_D hotspot, PX_D viewZenith, PX_D viewAzimuth, PX_D sunZenith, PX_D sunAzimuth)
{
    PX_D zs = px_clampZenith(sunZenith);
    PX_D zv = px_clampZenith(viewZenith);
    PX_D distance = px_separation(zv, viewAzimuth, zs, sunAzimuth);
    if (distance == PX_D(0.0)) return PX_D(1.0);
    if (hotspot <= PX_D(0.0)) return PX_D(0.0);
    PX_D a = distance * PX_D(2.0) / (PX_D(PX_LEAF_G) / PX_DCOS(zs * PX_DEG) + PX_D(PX_LEAF_G) / PX_DCOS(zv * PX_DEG)) / hotspot;
    return -PX_DEXPM1(-a) / a;
}

// row_closure.conditioned_soil：补偿（双尺度）热点下的光照土壤与阴影土壤。
PX_FN void px_conditionedSoil(PX_D lai, PX_D hotspot, PX_D width, PX_D blank, PX_D height, PX_D viewZenith,
                              PX_D viewAzimuth, PX_D sunZenith, PX_D sunAzimuth, PX_D rowAzimuth,
                              PX_OUT(PX_D) soilSun, PX_OUT(PX_D) soilShade)
{
    if (lai <= PX_D(0.0)) { soilSun = PX_D(1.0); soilShade = PX_D(0.0); return; }
    PX_D zs = px_clampZenith(sunZenith);
    PX_D zv = px_clampZenith(viewZenith);
    PX_D distance = px_separation(zv, viewAzimuth, zs, sunAzimuth);
    PX_D correction = PX_D(2.0) / (PX_D(PX_LEAF_G) / PX_DCOS(zs * PX_DEG) + PX_D(PX_LEAF_G) / PX_DCOS(zv * PX_DEG));
    PX_D correlation = hotspot <= PX_D(0.0)
        ? (distance == PX_D(0.0) ? PX_D(0.0) : PX_D(PX_INF))
        : distance * correction / hotspot;
    PxLayer result = px_layer(lai, width, blank, height, zs, sunAzimuth - rowAzimuth, zv, viewAzimuth - rowAzimuth, correlation, PX_D(1.0));
    PX_D soil = PX_DMIN(PX_DMAX(result.viewGap, PX_D(0.0)), PX_D(1.0));
    soilSun = PX_DMIN(PX_DMAX(result.joint, PX_D(0.0)), soil);
    soilShade = soil - soilSun;
}

// ---------------------------------------------------------------- 树冠（crown_parametric）
struct PxBlocking {
    PX_D blocked;
    PX_D area;
    PX_D transmittance;
    PX_D depth;
};

// 单个椭球树冠在方向 theta 上的遮挡面积、投影面积、平均透过率与光学厚度。
PX_FN PxBlocking px_blocking(PX_D k, PX_D radius, PX_D vertical, PX_D theta)
{
    PX_D projected = vertical * PX_DTAN(theta);
    PX_D area = PX_D(PX_PI) * radius * PX_DSQRT(radius * radius + projected * projected);
    PX_D volume = PX_D(4.0) / PX_D(3.0) * PX_D(PX_PI) * radius * radius * vertical;
    PX_D depth = k * volume / (area * PX_DCOS(theta));
    PX_D x = PX_DMAX(PX_D(1.5) * depth, PX_D(1.0e-12));
#ifdef PX_BLOCK_SERIES
    // float：2(1 − (1 + x)e^−x)/x² 在 x 小时相消，改用级数（截断误差 < 3e-8）。
    PX_D transmittance = x > PX_D(PX_BLOCK_SERIES) ? PX_D(2.0) * (PX_D(1.0) - (PX_D(1.0) + x) * PX_DEXP(-x)) / (x * x)
        : PX_D(1.0) + x * (PX_D(-2.0 / 3.0) + x * (PX_D(0.25) + x * (PX_D(-1.0 / 15.0) + x * (PX_D(1.0 / 72.0) + x * PX_D(-1.0 / 420.0)))));
#else
    PX_D transmittance = x > PX_D(1.0e-4) ? PX_D(2.0) * (PX_D(1.0) - (PX_D(1.0) + x) * PX_DEXP(-x)) / (x * x) : PX_D(1.0) - x * PX_D(2.0) / PX_D(3.0);
#endif
    PxBlocking result;
    result.blocked = area * (PX_D(1.0) - transmittance);
    result.area = area;
    result.transmittance = transmittance;
    result.depth = depth;
    return result;
}

// 半径 r1、r2、圆心距 d 的两圆重叠面积。
PX_FN PX_D px_lens(PX_D r1, PX_D r2, PX_D d)
{
    PX_D small_ = PX_DMIN(r1, r2);
    PX_D big = PX_DMAX(r1, r2);
    if (d <= big - small_) return PX_D(PX_PI) * small_ * small_;
    if (d >= big + small_) return PX_D(0.0);
    PX_D a1 = small_ * small_ * PX_DACOS(PX_DCLAMP((d * d + small_ * small_ - big * big) / (PX_D(2.0) * d * small_), PX_D(-1.0), PX_D(1.0)));
    PX_D a2 = big * big * PX_DACOS(PX_DCLAMP((d * d + big * big - small_ * small_) / (PX_D(2.0) * d * big), PX_D(-1.0), PX_D(1.0)));
    PX_D a3 = PX_D(0.5) * PX_DSQRT(PX_DMAX((-d + small_ + big) * (d + small_ - big) * (d - small_ + big) * (d + small_ + big), PX_D(0.0)));
    return a1 + a2 - a3;
}

// Poisson 椭球树冠下的 [光照土壤, 阴影土壤]（crown_parametric.crown_fractions 的土壤两项）。
PX_FN void px_crownSoilFractions(PX_D lai, PX_D density, PX_D hotspot, PX_D vertical, PX_D radius, PX_D base,
                                 PX_D viewZenith, PX_D sunZenith, PX_D relative, PX_OUT(PX_D) soilSunlit, PX_OUT(PX_D) soilShaded)
{
    if (lai <= PX_D(0.0) || density <= PX_D(0.0)) { soilSunlit = PX_D(1.0); soilShaded = PX_D(0.0); return; }
    PX_D tv = PX_DMIN(PX_DABS(viewZenith), PX_D(89.9)) * PX_DEG;
    PX_D ts = PX_DMIN(PX_DABS(sunZenith), PX_D(89.9)) * PX_DEG;
    PX_D phi = PX_DABS(px_pythonMod(relative + PX_D(180.0), PX_D(360.0)) - PX_D(180.0)) * PX_DEG;
    PX_D k = PX_D(PX_LEAF_G) * lai / (density * PX_D(4.0) / PX_D(3.0) * PX_D(PX_PI) * radius * radius * vertical);
    PxBlocking view = px_blocking(k, radius, vertical, tv);
    PxBlocking sun = px_blocking(k, radius, vertical, ts);
    PX_D centre = PX_DMAX(base, PX_D(0.0)) + vertical;
    PX_D tanView = PX_DTAN(tv);
    PX_D tanSun = PX_DTAN(ts);
    PX_D dtan = PX_DSQRT(PX_DMAX(tanView * tanView + tanSun * tanSun - PX_D(2.0) * tanView * tanSun * PX_DCOS(phi), PX_D(0.0)));
    PX_D cosView = PX_DCOS(tv);
    PX_D cosSun = PX_DCOS(ts);
    PX_D a = dtan * PX_D(2.0) / (PX_D(PX_LEAF_G) / cosView + PX_D(PX_LEAF_G) / cosSun) /
             PX_DMAX(hotspot * PX_D(2.0) * vertical, PX_D(1.0e-9)) * PX_D(4.0) / PX_D(3.0) * vertical;
    PX_D w = a > PX_D(1.0e-9) ? (PX_D(1.0) - PX_DEXP(-a)) / a : PX_D(1.0);
    PX_D logJoint = PX_DLOG(PX_DMAX(view.transmittance, PX_D(PX_TINY))) + PX_DLOG(PX_DMAX(sun.transmittance, PX_D(PX_TINY))) +
                    PX_DMIN(PX_DMIN(PX_DSQRT(view.depth * sun.depth) * w, view.depth), sun.depth);
    PX_D joint = PX_DMIN(PX_DMIN(PX_DEXP(PX_DMIN(logJoint, PX_D(0.0))), view.transmittance), sun.transmittance);
    PX_D shared_ = px_lens(PX_DSQRT(view.area / PX_D(PX_PI)), PX_DSQRT(sun.area / PX_D(PX_PI)), centre * dtan) *
                   PX_DMAX(PX_D(1.0) - view.transmittance - sun.transmittance + joint, PX_D(0.0));
    shared_ = PX_DMIN(PX_DMIN(shared_, view.blocked), sun.blocked);
    PX_D soil = PX_DEXP(-density * view.blocked);
    soilSunlit = soil * PX_DEXP(-density * (sun.blocked - shared_));
    soilShaded = soil - soilSunlit;
}

// 由 LAI、冠形尺度及密度求离散树冠的方向透隙率。
PX_FN PX_D px_crownGap(PX_D lai, PX_D density, PX_D vertical, PX_D horizontal, PX_D zenithDeg)
{
    if (lai <= PX_D(0.0) || density <= PX_D(0.0)) return PX_D(1.0);
    PX_D theta = PX_DMIN(PX_DABS(zenithDeg), PX_D(89.9)) * PX_DEG;
    PX_D k = PX_D(PX_LEAF_G) * lai / (density * PX_D(4.0) / PX_D(3.0) * PX_D(PX_PI) * horizontal * horizontal * vertical);
    return PX_DEXP(-density * px_blocking(k, horizontal, vertical, theta).blocked);
}

// hotspot.two_layer_sunlit_leaf_covered：叶片只在覆盖相里，空相只属于土壤。
PX_FN PX_D px_twoLayerSunlitLeafCovered(PX_D lai, PX_D viewGap, PX_D sunGap, PX_D muView, PX_D muSun, PX_D correlation)
{
    PX_D cv;
    PX_D tv;
    PX_D cs;
    PX_D ts;
    px_phases(viewGap, PX_D(PX_LEAF_G) * lai / muView, cv, tv);
    px_phases(sunGap, PX_D(PX_LEAF_G) * lai / muSun, cs, ts);
    if (tv <= PX_D(0.0)) return PX_D(0.0);
    PX_D shared_ = PX_DMIN(PX_DMIN(tv, ts), PX_DSQRT(tv * ts) * correlation);
    PX_D coveredLai = lai / PX_DMAX(PX_D(1.0) - cv, PX_D(1.0e-12));
    PX_D leaf = px_twoLayerSunlitLeaf(coveredLai, PX_DEXP(-tv), PX_DEXP(-ts), PX_DEXP(-(tv + ts - shared_)));
    return PX_DCLAMP((PX_D(1.0) - cv) * leaf, PX_D(0.0), PX_D(1.0) - viewGap);
}

// 四组分比例（canopy_closure.fractions，standard）。lai ≤ 0（或树冠密度 ≤ 0）时全部为光照土壤。
PX_FN PxFour px_structuredFractions(PX_IN(PxStructure) structure, PX_D lai, PX_D hotspot, PX_D viewZenith,
                                    PX_D viewAzimuth, PX_D sunZenith, PX_D sunAzimuth)
{
    PxFour result;
    result.soilSun = PX_R(0.0);
    result.soilShade = PX_R(0.0);
    result.leafSun = PX_R(0.0);
    result.leafShade = PX_R(0.0);
    bool crown = structure.kind == 2;
    if (!(lai > PX_D(0.0)) || (crown && structure.crownDensity <= PX_D(0.0))) { result.soilSun = PX_R(1.0); return result; }
    PX_D zv = PX_DMIN(PX_DABS(viewZenith), PX_D(89.9));
    PX_D zs = PX_DMIN(PX_DABS(sunZenith), PX_D(89.9));
    PX_D soilSun;
    PX_D soilShade;
    PX_D sunGap;
    if (crown) {
        px_crownSoilFractions(lai, structure.crownDensity, hotspot, structure.crownVertical, structure.crownHorizontal,
                              structure.crownBase, zv, zs, px_relativeAzimuthDeg(viewAzimuth, sunAzimuth), soilSun, soilShade);
        PX_D sun0;
        PX_D sun1;
        px_crownSoilFractions(lai, structure.crownDensity, hotspot, structure.crownVertical, structure.crownHorizontal,
                              structure.crownBase, zs, zs, PX_D(0.0), sun0, sun1);
        sunGap = sun0 + sun1;
    } else {
        bool row = structure.kind == 1;
        PX_D width = row ? structure.rowWidth : PX_D(0.5);
        PX_D blank = row ? structure.rowBlank : PX_D(0.0);
        PX_D height = row ? structure.rowHeight : PX_D(1.0);
        PX_D azimuth = px_rowAzimuthOf(structure);
        px_conditionedSoil(lai, hotspot, width, blank, height, viewZenith, viewAzimuth, sunZenith, sunAzimuth, azimuth, soilSun, soilShade);
        sunGap = px_rowGap(lai, width, blank, height, px_clampZenith(sunZenith), sunAzimuth - azimuth);
    }
    PX_D viewGap = soilSun + soilShade;
    PX_D leaf = px_twoLayerSunlitLeafCovered(lai, viewGap, sunGap, PX_DCOS(zv * PX_DEG), PX_DCOS(zs * PX_DEG),
                                             px_leafCorrelationAzimuth(hotspot, viewZenith, viewAzimuth, sunZenith, sunAzimuth));
    result.soilSun = soilSun;
    result.soilShade = soilShade;
    result.leafSun = leaf;
    result.leafShade = PX_D(1.0) - viewGap - leaf;
    return result;
}

// ---------------------------------------------------------------- 节点辐射度（node_radiosity）
// 结构的方向间隙率：垄行取与走向的夹角，树冠与方位无关。
PX_FN PX_D px_structureGap(PX_IN(PxStructure) s, PX_D lai, PX_D zenith, PX_D relative)
{
    return s.kind == 2 ? px_crownGap(lai, s.crownDensity, s.crownVertical, s.crownHorizontal, zenith)
                       : px_rowGap(lai, s.rowWidth, s.rowBlank, s.rowHeight, zenith, relative);
}

// 某方向上的空相份额与覆盖相光学厚度（LAI 很小时用 PX_PHASE_LAI 处的份额）。
PX_FN void px_directionPhases(PX_IN(PxStructure) s, PX_D lai, PX_D zenith, PX_D relative, PX_D mu,
                              PX_OUT(PX_D) clear, PX_OUT(PX_D) depth)
{
    if (lai >= PX_D(PX_PHASE_LAI)) {
        px_phases(px_structureGap(s, lai, zenith, relative), PX_D(PX_LEAF_G) * lai / mu, clear, depth);
        return;
    }
    PX_D unused;
    px_phases(px_structureGap(s, PX_D(PX_PHASE_LAI), zenith, relative), PX_D(PX_LEAF_G) * PX_D(PX_PHASE_LAI) / mu, clear, unused);
    if (clear < PX_D(1.0)) depth = PX_D(PX_LEAF_G) * lai / mu / (PX_D(1.0) - clear);
    else { clear = PX_D(1.0); depth = PX_D(0.0); }
}

// 返回指定半球积分方位分箱的中心角。
PX_FN PX_D px_hemisphereAzimuth(int index) { return (PX_D(index) + PX_D(0.5)) * (PX_D(90.0) / PX_D(PX_HEMI_AZIMUTHS)); }

// 覆盖土壤与开阔土壤的余弦加权半球间隙（32 × 24 方向）。
PX_FN void px_soilGaps(PX_IN(PxStructure) s, PX_D lai, PX_D openFraction, PX_OUT(PX_D) covered, PX_OUT(PX_D) opened)
{
    covered = PX_D(0.0);
    opened = PX_D(0.0);
    for (int i = 0; i < 32; ++i) {
        PX_D mu = PX_GAUSS32_NODE_AT(i);
        PX_D zenith = PX_DACOS(mu) / PX_DEG;
        PX_D u = PX_D(0.0);
        PX_D g = PX_D(0.0);
        for (int azimuth = 0; azimuth < PX_HEMI_AZIMUTHS; ++azimuth) {
            PX_D clear;
            PX_D depth;
            px_directionPhases(s, lai, zenith, px_hemisphereAzimuth(azimuth), mu, clear, depth);
            PX_D share = PX_DMIN(PX_D(1.0), clear / openFraction);
            u += PX_DEXP(-depth);
            g += share + (PX_D(1.0) - share) * PX_DEXP(-depth);
        }
        covered += PX_D(2.0) * PX_GAUSS32_WEIGHT_AT(i) * mu * u / PX_D(PX_HEMI_AZIMUTHS);
        opened += PX_D(2.0) * PX_GAUSS32_WEIGHT_AT(i) * mu * g / PX_D(PX_HEMI_AZIMUTHS);
    }
}

// 单一土壤节点时的半球间隙（树冠与方位无关，只取一个方位）。
PX_FN PX_D px_hemisphericalGap(PX_IN(PxStructure) s, PX_D lai)
{
    int azimuths = s.kind == 2 ? 1 : PX_HEMI_AZIMUTHS;
    PX_D hemi = PX_D(0.0);
    for (int i = 0; i < 32; ++i) {
        PX_D mu = PX_GAUSS32_NODE_AT(i);
        PX_D zenith = PX_DACOS(mu) / PX_DEG;
        PX_D mean = PX_D(0.0);
        for (int azimuth = 0; azimuth < azimuths; ++azimuth) mean += px_structureGap(s, lai, zenith, px_hemisphereAzimuth(azimuth));
        hemi += PX_D(2.0) * PX_GAUSS32_WEIGHT_AT(i) * mu * mean / PX_D(azimuths);
    }
    return hemi;
}

// 垄行半球间隙查找表（LAI 步长 0.05）的三次 Catmull-Rom 插值，两端缺的外侧点由调用方线性外推后传入。
PX_FN PX_D px_catmullRom(PX_D p0, PX_D p1, PX_D p2, PX_D p3, PX_D t)
{
    return p1 + PX_D(0.5) * t * (p2 - p0 + t * (PX_D(2.0) * p0 - PX_D(5.0) * p1 + PX_D(4.0) * p2 - p3 + t * (PX_D(3.0) * (p1 - p2) + p3 - p0)));
}

// 节点几何（row3 / crown2）：最多 3 个节点、4 个状态。节点 count−1 为冠层，其余为土壤；冠层下行状态为 count。
struct PxNodes {
    int count;
    int states;
    bool split;
    PX_D openFraction;
    PX_D capacity[PX_S_NODES];
    PX_D factors[PX_S_NODES][PX_S_NODES];
    PX_D escape[PX_S_NODES];
    PX_D arrive[PX_S_STATES][2 * PX_S_NODES];
    PX_D radiance[PX_S_STATES];
};

// 依据节点布局区分土壤与冠层节点。
PX_FN bool px_nodeSoil(PX_IN(PxNodes) n, int node) { return node != n.count - 1; }
// 将叶节点映射到向下传播状态，土壤不另设下行状态。
PX_FN int px_nodeDown(PX_IN(PxNodes) n, int node) { return node == n.count - 1 ? n.count : -1; }

// 由节点容量、交换因子填好逃逸概率、到达矩阵与辐亮度系数（node_radiosity.Nodes.__init__）。
PX_FN void px_finishNodes(PX_INOUT(PxNodes) nodes)
{
    int n = nodes.count;
    int canopy = n - 1;
    nodes.states = n + 1;
    for (int i = 0; i < n; ++i) {
        PX_D sum = PX_D(0.0);
        for (int j = 0; j < n; ++j) sum += nodes.factors[i][j];
        nodes.escape[i] = PX_DCLAMP(PX_D(1.0) - sum, PX_D(0.0), PX_D(1.0));
    }
    for (int r = 0; r < PX_S_STATES; ++r)
        for (int c = 0; c < 2 * PX_S_NODES; ++c) nodes.arrive[r][c] = PX_D(0.0);
    for (int i = 0; i < canopy; ++i)
        for (int j = 0; j < n; ++j) nodes.arrive[i][2 * j] = nodes.factors[i][j];
    nodes.arrive[canopy][2 * canopy] = PX_DMAX(PX_D(0.0), PX_D(1.0) - PX_D(2.0) * nodes.escape[canopy]);
    PX_D lower = PX_D(0.0);
    for (int j = 0; j < canopy; ++j) {
        nodes.arrive[n][2 * j + 1] = PX_D(2.0) * nodes.factors[canopy][j];
        lower += nodes.factors[canopy][j];
    }
    nodes.arrive[n][2 * canopy + 1] = PX_DMAX(PX_D(0.0), PX_D(1.0) - PX_D(2.0) * lower);
    for (int r = 0; r < PX_S_STATES; ++r) nodes.radiance[r] = PX_D(0.0);
    for (int i = 0; i < n; ++i)
        nodes.radiance[i] = nodes.capacity[i] > PX_D(0.0) ? (px_nodeSoil(nodes, i) ? PX_D(1.0) : PX_D(2.0)) / (PX_D(PX_PI) * nodes.capacity[i]) : PX_D(0.0);
}

// 节点构造（node_radiosity._covered_nodes）。垄行（split）用覆盖 / 开阔土壤的半球间隙 covered、opened（查找表或精确计算，
// 由调用方给出）；树冠与无行间的垄行用单一土壤节点（半球间隙在这里精确计算，covered/opened 不用）。
PX_FN PxNodes px_structuredNodes(PX_IN(PxStructure) structure, PX_D lai, PX_D coveredGap, PX_D openedGap)
{
    PxNodes nodes;
    PX_D canopy = PX_D(4.0) * PX_D(PX_LEAF_G) * lai;
    PX_D openFraction = px_openFraction(structure);
    nodes.openFraction = openFraction;
    nodes.split = structure.kind == 1 && openFraction > PX_D(0.0) && openFraction < PX_D(1.0);
    for (int i = 0; i < PX_S_NODES; ++i) {
        nodes.capacity[i] = PX_D(0.0);
        nodes.escape[i] = PX_D(0.0);
        for (int j = 0; j < PX_S_NODES; ++j) nodes.factors[i][j] = PX_D(0.0);
    }
    PX_D area[2];
    PX_D toCanopy[2];
    int soils;
    if (nodes.split) {
        area[0] = PX_D(1.0) - openFraction;
        area[1] = openFraction;
        toCanopy[0] = PX_D(1.0) - coveredGap;
        toCanopy[1] = PX_D(1.0) - openedGap;
        soils = 2;
    } else {
        area[0] = PX_D(1.0);
        area[1] = PX_D(0.0);
        toCanopy[0] = PX_D(1.0) - px_hemisphericalGap(structure, lai);
        toCanopy[1] = PX_D(0.0);
        soils = 1;
    }
    PX_D intercepted = PX_D(0.0);
    for (int i = 0; i < soils; ++i) intercepted += area[i] * toCanopy[i];
    nodes.count = soils + 1;
    for (int i = 0; i < soils; ++i) {
        nodes.capacity[i] = area[i];
        nodes.factors[i][soils] = toCanopy[i];
        nodes.factors[soils][i] = canopy > PX_D(0.0) ? area[i] * toCanopy[i] / canopy : PX_D(0.0);
    }
    nodes.capacity[soils] = canopy;
    nodes.factors[soils][soils] = lai > PX_D(0.0) ? PX_D(1.0) - intercepted / (PX_D(2.0) * PX_D(PX_LEAF_G) * lai) : PX_D(0.0);
    px_finishNodes(nodes);
    return nodes;
}

// 不用查找表的节点构造（structuredNodes(structure, lai, nullptr)：垄行的半球间隙逐次精确计算）。
PX_FN PxNodes px_structuredNodesExact(PX_IN(PxStructure) structure, PX_D lai)
{
    PX_D covered = PX_D(1.0);
    PX_D opened = PX_D(1.0);
    PX_D open = px_openFraction(structure);
    if (structure.kind == 1 && open > PX_D(0.0) && open < PX_D(1.0)) px_soilGaps(structure, lai, open, covered, opened);
    return px_structuredNodes(structure, lai, covered, opened);
}

// 某方向上到达各节点的份额（土壤节点为到地面的间隙，冠层为被截获部分）。
PX_FN void px_splitDirection(PX_IN(PxStructure) s, PX_IN(PxNodes) nodes, PX_D lai, PX_D zenith, PX_D relative,
                             PX_OUT_ARR(PX_D) parts[PX_S_NODES])
{
    for (int k = 0; k < PX_S_NODES; ++k) parts[k] = PX_D(0.0);
    PX_D p = px_structureGap(s, lai, zenith, relative);
    if (!nodes.split) {
        parts[0] = p;
        parts[1] = PX_D(1.0) - p;
        return;
    }
    PX_D clear;
    PX_D depth;
    px_directionPhases(s, lai, zenith, relative, PX_DCOS(zenith * PX_DEG), clear, depth);
    PX_D share = PX_DMIN(PX_D(1.0), clear / nodes.openFraction);
    PX_D covered = (PX_D(1.0) - nodes.openFraction) * PX_DEXP(-depth);
    PX_D opened = nodes.openFraction * (share + (PX_D(1.0) - share) * PX_DEXP(-depth));
    PX_D total = covered + opened;
    parts[0] = total > PX_D(0.0) ? covered * p / total : PX_D(0.0);
    parts[1] = total > PX_D(0.0) ? opened * p / total : PX_D(0.0);
    parts[2] = PX_D(1.0) - p;
}

// 到达通道 → 各状态出射（node_radiosity.Nodes._scatter）。
PX_FN void px_nodesScatter(PX_IN(PxNodes) nodes, PX_D soilAlbedo, PX_D back, PX_D forward,
                           PX_OUT_ARR(PX_D) scatter[PX_S_STATES][2 * PX_S_NODES])
{
    for (int state = 0; state < PX_S_STATES; ++state)
        for (int arrival = 0; arrival < 2 * PX_S_NODES; ++arrival) scatter[state][arrival] = PX_D(0.0);
    for (int node = 0; node < nodes.count; ++node) {
        if (px_nodeSoil(nodes, node)) {
            scatter[node][2 * node] = soilAlbedo;
            scatter[node][2 * node + 1] = soilAlbedo;
        } else {
            int down = px_nodeDown(nodes, node);
            scatter[node][2 * node] = forward;
            scatter[node][2 * node + 1] = back;
            scatter[down][2 * node] = back;
            scatter[down][2 * node + 1] = forward;
        }
    }
}

// I − scatter × arriveᵀ。
PX_FN void px_nodesSystem(PX_IN(PxNodes) nodes, PX_IN_ARR(PX_D) scatter[PX_S_STATES][2 * PX_S_NODES],
                          PX_OUT_ARR(PX_D) matrix[PX_S_STATES][PX_S_STATES])
{
    for (int row = 0; row < PX_S_STATES; ++row)
        for (int column = 0; column < PX_S_STATES; ++column) matrix[row][column] = PX_D(0.0);
    for (int row = 0; row < nodes.states; ++row)
        for (int column = 0; column < nodes.states; ++column) {
            PX_D transfer = PX_D(0.0);
            for (int arrival = 0; arrival < 2 * nodes.count; ++arrival) transfer += scatter[row][arrival] * nodes.arrive[column][arrival];
            matrix[row][column] = (row == column ? PX_D(1.0) : PX_D(0.0)) - transfer;
        }
}

// 列选主元高斯消元（n ≤ 4、columns ≤ 4），解写回 b；主元过小的列跳过。
PX_FN void px_solveSmall(PX_INOUT_ARR(PX_D) a[PX_S_STATES][PX_S_STATES], PX_INOUT_ARR(PX_D) b[PX_S_STATES][4], int n, int columns)
{
    for (int column = 0; column < n; ++column) {
        int pivot = column;
        for (int row = column + 1; row < n; ++row)
            if (PX_DABS(a[row][column]) > PX_DABS(a[pivot][column])) pivot = row;
        if (pivot != column) {
            for (int k = 0; k < n; ++k) { PX_D t = a[column][k]; a[column][k] = a[pivot][k]; a[pivot][k] = t; }
            for (int k = 0; k < columns; ++k) { PX_D t = b[column][k]; b[column][k] = b[pivot][k]; b[pivot][k] = t; }
        }
        PX_D diagonal = a[column][column];
        if (PX_DABS(diagonal) < PX_D(PX_TINY)) continue;
        for (int row = column + 1; row < n; ++row) {
            PX_D factor = a[row][column] / diagonal;
            if (factor == PX_D(0.0)) continue;
            for (int k = column; k < n; ++k) a[row][k] -= factor * a[column][k];
            for (int k = 0; k < columns; ++k) b[row][k] -= factor * b[column][k];
        }
    }
    for (int row = n - 1; row >= 0; --row) {
        PX_D diagonal = a[row][row];
        if (PX_DABS(diagonal) < PX_D(PX_TINY)) continue;
        for (int k = 0; k < columns; ++k) {
            PX_D value = b[row][k];
            for (int column = row + 1; column < n; ++column) value -= a[row][column] * b[column][k];
            b[row][k] = value / diagonal;
        }
    }
}

// 单位各向同性天空辐照的到达（node_radiosity.sky_arrivals）：按逃逸 × 容量分配到“从上方到达”通道。
PX_FN void px_nodesSkyArrivals(PX_IN(PxNodes) nodes, PX_OUT_ARR(PX_D) arrivals[2 * PX_S_NODES])
{
    for (int k = 0; k < 2 * PX_S_NODES; ++k) arrivals[k] = PX_D(0.0);
    PX_D sum = PX_D(0.0);
    for (int node = 0; node < nodes.count; ++node) sum += nodes.escape[node] * nodes.capacity[node];
    if (!(sum > PX_D(0.0))) return;
    for (int node = 0; node < nodes.count; ++node) arrivals[2 * node + 1] = nodes.escape[node] * nodes.capacity[node] / sum;
}

// 单组到达（可加各状态的离开功率源）的全阶吸收（node_radiosity.absorbed；structured_canopy.cpp absorbedColumns 的一列）：
// first = 外部到达的直接吸收，total = 散射场吸收（每单位地面）。scatter 由调用方按土壤反照率与叶片 back / forward 填好。
PX_FN void px_nodesAbsorbedScatter(PX_IN(PxNodes) nodes, PX_IN_ARR(PX_D) scatter[PX_S_STATES][2 * PX_S_NODES], PX_D soilAbsorptivity,
                                   PX_D leafAbsorptivity, PX_IN_ARR(PX_D) arrivals[2 * PX_S_NODES], PX_IN_ARR(PX_D) sources[PX_S_STATES],
                                   bool hasSources, PX_OUT_ARR(PX_D) first[PX_S_NODES], PX_OUT_ARR(PX_D) total[PX_S_NODES])
{
    PX_D rhs[PX_S_STATES][4];
    for (int state = 0; state < PX_S_STATES; ++state)
        for (int c = 0; c < 4; ++c) rhs[state][c] = PX_D(0.0);
    for (int state = 0; state < nodes.states; ++state) {
        PX_D value = hasSources ? sources[state] : PX_D(0.0);
        for (int arrival = 0; arrival < 2 * nodes.count; ++arrival) value += scatter[state][arrival] * arrivals[arrival];
        rhs[state][0] = value;
    }
    PX_D matrix[PX_S_STATES][PX_S_STATES];
    px_nodesSystem(nodes, scatter, matrix);
    px_solveSmall(matrix, rhs, nodes.states, 1);
    for (int node = 0; node < PX_S_NODES; ++node) { first[node] = PX_D(0.0); total[node] = PX_D(0.0); }
    for (int node = 0; node < nodes.count; ++node) {
        PX_D absorptivity = px_nodeSoil(nodes, node) ? soilAbsorptivity : leafAbsorptivity;
        first[node] = (arrivals[2 * node] + arrivals[2 * node + 1]) * absorptivity;
        PX_D incident = PX_D(0.0);
        for (int state = 0; state < nodes.states; ++state)
            incident += rhs[state][0] * (nodes.arrive[state][2 * node] + nodes.arrive[state][2 * node + 1]);
        total[node] = incident * absorptivity;
    }
}

// 短波（可加发射源）的全阶吸收（structured_canopy.cpp structuredAbsorbed）：叶片 back = (2ρ + τ)/3、forward = (ρ + 2τ)/3。
PX_FN void px_nodesAbsorbed(PX_IN(PxNodes) nodes, PX_D soilAlbedo, PX_D leafRho, PX_D leafTau, PX_IN_ARR(PX_D) arrivals[2 * PX_S_NODES],
                            PX_IN_ARR(PX_D) sources[PX_S_STATES], bool hasSources, PX_OUT_ARR(PX_D) first[PX_S_NODES],
                            PX_OUT_ARR(PX_D) total[PX_S_NODES])
{
    PX_D scatter[PX_S_STATES][2 * PX_S_NODES];
    px_nodesScatter(nodes, soilAlbedo, (PX_D(2.0) * leafRho + leafTau) / PX_D(3.0), (leafRho + PX_D(2.0) * leafTau) / PX_D(3.0), scatter);
    px_nodesAbsorbedScatter(nodes, scatter, PX_D(1.0) - soilAlbedo, PX_D(1.0) - leafRho - leafTau, arrivals, sources, hasSources, first, total);
}

// ---------------------------------------------------------------- 坡面局地坐标
struct PxSlopeDirection {
    PX_D zenith;
    PX_D azimuth;
    bool facing;
};

// 一个方向在坡面局地坐标系中的天顶角与方位角（physicsF.slope1；天顶角 > 90° 时按 TiRT 的 3.1415926 折回）。
PX_FN PxSlopeDirection px_slopeDirection(PX_D zenith, PX_D azimuth, PX_D slope, PX_D aspect)
{
    PX_D tirtPi = PX_D(3.1415926);
    PX_D rd = PX_D(PX_PI) / PX_D(180.0);
    PX_D sp = PX_DSIN(slope * rd);
    PX_D cp = PX_DCOS(slope * rd);
    PX_D phi = (azimuth - aspect) * rd;
    PX_D cosphi = PX_DCOS(phi);
    PX_D sinphi = PX_DSIN(phi);
    PX_D sv = PX_DSIN(zenith * rd);
    PX_D cv = PX_DCOS(zenith * rd);
    PX_D x = cosphi * sv * cp - cv * sp;
    PX_D y = sv * sinphi;
    PX_D z = sv * cosphi * sp + cp * cv;
    PX_D local = PX_DACOS(PX_DCLAMP(z, PX_D(-1.0), PX_D(1.0)));
    if (local > tirtPi / PX_D(2.0)) local = tirtPi - local;
    PxSlopeDirection result;
    result.zenith = local / rd;
    result.azimuth = x * x + y * y < PX_D(PX_TINY2) ? PX_D(0.0) : PX_DATAN2(y, x) / rd;
    PX_D incidence = cp * cv + sp * sv * PX_DCOS((azimuth - aspect) * rd);
    result.facing = incidence >= PX_D(0.0);
    return result;
}

// 垄行走向换到坡面局地坐标后的结构。
PX_FN PxStructure px_slopeLocalStructure(PX_IN(PxStructure) structure, PX_D slope, PX_D aspect)
{
    PxStructure local = structure;
    if (structure.kind == 1) local.rowAzimuth = px_slopeDirection(PX_D(90.0), structure.rowAzimuth, slope, aspect).azimuth;
    return local;
}

// ---------------------------------------------------------------- 一个观测 / 太阳方向对的几何（与波段、发射率无关）
// 2026-12-11：把四组分比例、观测与太阳方向的节点分配、一次散射系数从多次散射里拆出来，每个像元只算一次，
// 各波段（反射率）或各发射率（w 与 wf）只做与材料有关的散射矩阵与消元。拆分只改变调用结构，运算与原实现逐位相同；
// 也让 GPU 核里重函数的调用点从十几处减到一两处（驱动内联后的代码量随调用点成倍增长）。
struct PxStructGeom {
    PxStructure structure;
    PX_D lai;
    PX_D hotspot;
    PX_D viewZenith;
    PX_D viewAzimuth;
    PX_D sunZenith;
    PX_D sunAzimuth;
    PxFour parts;       // 四组分比例
    PX_D view[PX_S_NODES];
    PX_D sun[PX_S_NODES];
    PX_D sob;           // 一次散射系数（optical 为真时才算）
    PX_D sof;
    PX_D ko;
};

// 组合光源、视线与结构节点，为热散射和反射率求解准备共用几何。
PX_FN PxStructGeom px_structuredGeometry(PX_IN(PxStructure) structure, PX_IN(PxNodes) nodes, PX_D lai, PX_D hotspot, PX_D viewZenith,
                                         PX_D viewAzimuth, PX_D sunZenith, PX_D sunAzimuth, bool optical)
{
    PxStructGeom g;
    g.structure = structure;
    g.lai = lai;
    g.hotspot = hotspot;
    g.viewZenith = viewZenith;
    g.viewAzimuth = viewAzimuth;
    g.sunZenith = sunZenith;
    g.sunAzimuth = sunAzimuth;
    g.parts = px_structuredFractions(structure, lai, hotspot, viewZenith, viewAzimuth, sunZenith, sunAzimuth);
    for (int k = 0; k < PX_S_NODES; ++k) { g.view[k] = PX_D(0.0); g.sun[k] = PX_D(0.0); }
    if (lai > PX_D(0.0)) {
        PX_D azimuth = px_rowAzimuthOf(structure);
        px_splitDirection(structure, nodes, lai, px_clampZenith(viewZenith), viewAzimuth - azimuth, g.view);
        px_splitDirection(structure, nodes, lai, px_clampZenith(sunZenith), sunAzimuth - azimuth, g.sun);
    }
    g.sob = PX_D(0.0);
    g.sof = PX_D(0.0);
    g.ko = PX_D(1.0);
    if (optical) {
        PxSpherical c = px_sphericalCoefficients(PX_DMIN(sunZenith, PX_D(89.9)), PX_DMIN(viewZenith, PX_D(89.9)),
                                                 px_relativeAzimuthDeg(viewAzimuth, sunAzimuth));
        g.sob = c.sob;
        g.sof = c.sof;
        g.ko = c.ko;
    }
    return g;
}

// 热红外多次散射对四组分有效发射率的贡献（node_radiosity.thermal_scatter），观测 / 太阳分配取自几何。
PX_FN PxFour px_structuredThermalScatterGeom(PX_IN(PxStructGeom) g, PX_IN(PxNodes) nodes, PX_D leafEmissivity, PX_D soilEmissivity)
{
    PX_D result[4];
    for (int k = 0; k < 4; ++k) result[k] = PX_D(0.0);
    PxFour scattered;
    scattered.soilSun = PX_R(0.0);
    scattered.soilShade = PX_R(0.0);
    scattered.leafSun = PX_R(0.0);
    scattered.leafShade = PX_R(0.0);
    if (!(g.lai > PX_D(0.0))) return scattered;
    PX_D zs = px_clampZenith(g.sunZenith);
    PX_D kSun = PX_D(PX_LEAF_G) / PX_DCOS(zs * PX_DEG);
    PX_D emitted[PX_S_STATES][4];
    for (int r = 0; r < PX_S_STATES; ++r)
        for (int c = 0; c < 4; ++c) emitted[r][c] = PX_D(0.0);
    for (int node = 0; node < nodes.count; ++node) {
        PX_D sunlit;
        bool soilNode = px_nodeSoil(nodes, node);
        if (soilNode) sunlit = nodes.capacity[node] > PX_D(0.0) ? g.sun[node] / nodes.capacity[node] : PX_D(0.0);
        else {
            PX_D leafArea = nodes.capacity[node] / (PX_D(4.0) * PX_D(PX_LEAF_G));
            sunlit = leafArea > PX_D(0.0) ? g.sun[node] / (kSun * leafArea) : PX_D(0.0);
        }
        sunlit = PX_DCLAMP(sunlit, PX_D(0.0), PX_D(1.0));
        PX_D source[4];
        for (int c = 0; c < 4; ++c) source[c] = PX_D(0.0);
        if (soilNode) { source[0] = soilEmissivity * sunlit; source[1] = soilEmissivity * (PX_D(1.0) - sunlit); }
        else { source[2] = leafEmissivity * sunlit; source[3] = leafEmissivity * (PX_D(1.0) - sunlit); }
        for (int component = 0; component < 4; ++component) {
            PX_D power = PX_D(PX_PI) * nodes.capacity[node] * source[component];
            if (soilNode) emitted[node][component] = power;
            else {
                emitted[node][component] = PX_D(0.5) * power;
                emitted[px_nodeDown(nodes, node)][component] = PX_D(0.5) * power;
            }
        }
    }
    PX_D scatter[PX_S_STATES][2 * PX_S_NODES];
    px_nodesScatter(nodes, PX_D(1.0) - soilEmissivity, PX_D(2.0) * (PX_D(1.0) - leafEmissivity) / PX_D(3.0),
                    (PX_D(1.0) - leafEmissivity) / PX_D(3.0), scatter);
    PX_D matrix[PX_S_STATES][PX_S_STATES];
    PX_D solution[PX_S_STATES][4];
    px_nodesSystem(nodes, scatter, matrix);
    for (int r = 0; r < PX_S_STATES; ++r)
        for (int c = 0; c < 4; ++c) solution[r][c] = PX_D(0.0);
    for (int state = 0; state < nodes.states; ++state)
        for (int component = 0; component < 4; ++component) solution[state][component] = emitted[state][component];
    px_solveSmall(matrix, solution, nodes.states, 4);
    for (int component = 0; component < 4; ++component)
        for (int node = 0; node < nodes.count; ++node)
            result[component] += g.view[node] * nodes.radiance[node] * (solution[node][component] - emitted[node][component]);
    scattered.soilSun = result[0];
    scattered.soilShade = result[1];
    scattered.leafSun = result[2];
    scattered.leafShade = result[3];
    return scattered;
}

// 短波多次散射：直射的二阶及以上 + 天空漫射的全阶（node_radiosity.shortwave_multiple），观测 / 太阳分配取自几何。
PX_FN PX_D px_structuredShortwaveMultipleGeom(PX_IN(PxStructGeom) g, PX_IN(PxNodes) nodes, PX_D leafReflectance, PX_D leafTransmittance,
                                              PX_D soilReflectance, PX_D direct, PX_D diffuse)
{
    if (!(g.lai > PX_D(0.0))) return soilReflectance * diffuse;
    bool beam = direct > PX_D(0.0) && g.sunZenith < PX_D(90.0);
    bool sky = diffuse > PX_D(0.0);
    if (!beam && !sky) return PX_D(0.0);
    PX_D scatter[PX_S_STATES][2 * PX_S_NODES];
    px_nodesScatter(nodes, soilReflectance, (PX_D(2.0) * leafReflectance + leafTransmittance) / PX_D(3.0),
                    (leafReflectance + PX_D(2.0) * leafTransmittance) / PX_D(3.0), scatter);
    PX_D first[PX_S_STATES][4];
    PX_D solution[PX_S_STATES][4];
    for (int r = 0; r < PX_S_STATES; ++r)
        for (int c = 0; c < 4; ++c) { first[r][c] = PX_D(0.0); solution[r][c] = PX_D(0.0); }
    if (beam)
        for (int state = 0; state < nodes.states; ++state)
            for (int node = 0; node < nodes.count; ++node) first[state][0] += scatter[state][2 * node + 1] * g.sun[node];
    if (sky) {
        PX_D weights[PX_S_NODES];
        PX_D sum = PX_D(0.0);
        for (int node = 0; node < PX_S_NODES; ++node) weights[node] = PX_D(0.0);
        for (int node = 0; node < nodes.count; ++node) { weights[node] = nodes.escape[node] * nodes.capacity[node]; sum += weights[node]; }
        if (sum > PX_D(0.0))
            for (int state = 0; state < nodes.states; ++state)
                for (int node = 0; node < nodes.count; ++node) first[state][1] += scatter[state][2 * node + 1] * (weights[node] / sum);
    }
    PX_D matrix[PX_S_STATES][PX_S_STATES];
    px_nodesSystem(nodes, scatter, matrix);
    for (int state = 0; state < nodes.states; ++state) { solution[state][0] = first[state][0]; solution[state][1] = first[state][1]; }
    px_solveSmall(matrix, solution, nodes.states, 2);
    PX_D beamValue = PX_D(0.0);
    PX_D skyValue = PX_D(0.0);
    for (int node = 0; node < nodes.count; ++node) {
        PX_D seen = g.view[node] * nodes.radiance[node];
        beamValue += seen * (solution[node][0] - first[node][0]);
        skyValue += seen * solution[node][1];
    }
    PX_D total = PX_D(0.0);
    if (sky) total += diffuse * PX_D(PX_PI) * skyValue;
    if (beam) total += direct * PX_D(PX_PI) * beamValue;
    return total;
}

// 四组分有效发射率权重 = 比例 × 发射率 + 多次散射（canopy_closure.thermal_weights；非均质冠层）。
PX_FN PxFour px_structuredThermalWeightsGeom(PX_IN(PxStructGeom) g, PX_IN(PxNodes) nodes, PX_D leafEmissivity, PX_D soilEmissivity,
                                             PX_D soilDirect)
{
    PxFour weights;
    weights.soilSun = g.parts.soilSun * soilDirect;
    weights.soilShade = g.parts.soilShade * soilDirect;
    weights.leafSun = g.parts.leafSun * leafEmissivity;
    weights.leafShade = g.parts.leafShade * leafEmissivity;
    if (!(g.lai > PX_D(0.0))) return weights;
#ifdef __cplusplus
    // 均质结构（统计锥地形、城市街道的均质植被经此进入；只有 CPU）：多次散射用 hom3 节点，与 canopy.cpp 相同。
    if (g.structure.kind == 0) {
        PxFour hom = px_homThermalScatter(px_homBuild(g.lai), leafEmissivity, soilEmissivity, g.viewZenith, g.sunZenith);
        weights.soilSun += hom.soilSun;
        weights.soilShade += hom.soilShade;
        weights.leafSun += hom.leafSun;
        weights.leafShade += hom.leafShade;
        return weights;
    }
#endif
    PxFour scatter = px_structuredThermalScatterGeom(g, nodes, leafEmissivity, soilEmissivity);
    weights.soilSun += scatter.soilSun;
    weights.soilShade += scatter.soilShade;
    weights.leafSun += scatter.leafSun;
    weights.leafShade += scatter.leafShade;
    return weights;
}

// 冠层顶方向反射率（canopy_closure.reflectance；非均质冠层，kind ≠ 0）：一次散射 + 节点辐射度多次散射。几何须带 optical。
PX_FN PX_D px_structuredReflectanceGeom(PX_IN(PxStructGeom) g, PX_IN(PxNodes) nodes, PX_D leafReflectance, PX_D leafTransmittance,
                                        PX_D soilReflectance, PX_D diffuseFraction, bool sunlit)
{
#ifdef __cplusplus
    // 均质结构（只有 CPU）：冠层反射率（canopy.cpp），与 px_structuredReflectance 的 kind 0 分支相同。
    if (g.structure.kind == 0)
        return px_canopyReflectance(g.lai, g.hotspot, g.sunZenith, g.sunAzimuth, g.viewZenith, g.viewAzimuth, leafReflectance, leafTransmittance,
                                    soilReflectance, diffuseFraction, sunlit);
#endif
    PX_D direct = sunlit ? PX_D(1.0) - diffuseFraction : PX_D(0.0);
    if (!(g.lai > PX_D(0.0)) || (g.structure.kind == 2 && g.structure.crownDensity <= PX_D(0.0)))
        return direct * soilReflectance + diffuseFraction * soilReflectance;
    PxFour parts = g.parts;
    if (!sunlit) {
        PxFour merged;
        merged.soilSun = PX_R(0.0);
        merged.soilShade = parts.soilSun + parts.soilShade;
        merged.leafSun = PX_R(0.0);
        merged.leafShade = parts.leafSun + parts.leafShade;
        parts = merged;
    }
    PX_D single = direct * ((g.sob * leafReflectance + g.sof * leafTransmittance) / g.ko * parts.leafSun + soilReflectance * parts.soilSun);
    return single + px_structuredShortwaveMultipleGeom(g, nodes, leafReflectance, leafTransmittance, soilReflectance, direct, diffuseFraction);
}

// ---------------------------------------------------------------- 原接口（逐位对照用；GPU 核走上面的几何 + 材料两段）
PX_FN PxFour px_structuredThermalScatter(PX_IN(PxStructure) structure, PX_IN(PxNodes) nodes, PX_D lai, PX_D leafEmissivity,
                                         PX_D soilEmissivity, PX_D viewZenith, PX_D viewAzimuth, PX_D sunZenith, PX_D sunAzimuth)
{
    PxStructGeom g;
    g.structure = structure;
    g.lai = lai;
    g.viewZenith = viewZenith;
    g.sunZenith = sunZenith;
    for (int k = 0; k < PX_S_NODES; ++k) { g.view[k] = PX_D(0.0); g.sun[k] = PX_D(0.0); }
    if (lai > PX_D(0.0)) {
        PX_D azimuth = px_rowAzimuthOf(structure);
        px_splitDirection(structure, nodes, lai, px_clampZenith(viewZenith), viewAzimuth - azimuth, g.view);
        px_splitDirection(structure, nodes, lai, px_clampZenith(sunZenith), sunAzimuth - azimuth, g.sun);
    }
    return px_structuredThermalScatterGeom(g, nodes, leafEmissivity, soilEmissivity);
}

// 基于预计算结构几何求短波多次散射的方向贡献。
PX_FN PX_D px_structuredShortwaveMultiple(PX_IN(PxStructure) structure, PX_IN(PxNodes) nodes, PX_D lai, PX_D leafReflectance,
                                          PX_D leafTransmittance, PX_D soilReflectance, PX_D viewZenith, PX_D viewAzimuth,
                                          PX_D sunZenith, PX_D sunAzimuth, PX_D direct, PX_D diffuse)
{
    PxStructGeom g;
    g.structure = structure;
    g.lai = lai;
    g.viewZenith = viewZenith;
    g.sunZenith = sunZenith;
    for (int k = 0; k < PX_S_NODES; ++k) { g.view[k] = PX_D(0.0); g.sun[k] = PX_D(0.0); }
    if (lai > PX_D(0.0)) {
        PX_D azimuth = px_rowAzimuthOf(structure);
        px_splitDirection(structure, nodes, lai, px_clampZenith(viewZenith), viewAzimuth - azimuth, g.view);
        px_splitDirection(structure, nodes, lai, px_clampZenith(sunZenith), sunAzimuth - azimuth, g.sun);
    }
    return px_structuredShortwaveMultipleGeom(g, nodes, leafReflectance, leafTransmittance, soilReflectance, direct, diffuse);
}

// 由结构几何、叶土发射率和散射项生成四组分热权重。
PX_FN PxFour px_structuredThermalWeights(PX_IN(PxStructure) structure, PX_IN(PxNodes) nodes, PX_D lai, PX_D hotspot,
                                         PX_D leafEmissivity, PX_D soilEmissivity, PX_D soilDirect, PX_D viewZenith,
                                         PX_D viewAzimuth, PX_D sunZenith, PX_D sunAzimuth)
{
    PxStructGeom g = px_structuredGeometry(structure, nodes, lai, hotspot, viewZenith, viewAzimuth, sunZenith, sunAzimuth, false);
    return px_structuredThermalWeightsGeom(g, nodes, leafEmissivity, soilEmissivity, soilDirect);
}

// 组合结构冠层一次与多次散射得到方向反射率。
PX_FN PX_D px_structuredReflectance(PX_IN(PxStructure) structure, PX_IN(PxNodes) nodes, PX_D lai, PX_D hotspot,
                                    PX_D leafReflectance, PX_D leafTransmittance, PX_D soilReflectance, PX_D viewZenith,
                                    PX_D viewAzimuth, PX_D sunZenith, PX_D sunAzimuth, PX_D diffuseFraction, bool sunlit)
{
    if (structure.kind == 0)
        return px_canopyReflectance(lai, hotspot, sunZenith, sunAzimuth, viewZenith, viewAzimuth, leafReflectance, leafTransmittance,
                                    soilReflectance, diffuseFraction, sunlit);
    PxStructGeom g = px_structuredGeometry(structure, nodes, lai, hotspot, viewZenith, viewAzimuth, sunZenith, sunAzimuth, true);
    return px_structuredReflectanceGeom(g, nodes, leafReflectance, leafTransmittance, soilReflectance, diffuseFraction, sunlit);
}

// ---------------------------------------------------------------- 平地 / 坡面的组合（成像：thermal_view.cpp 与 image.cpp 的规则）
// 热红外：坡面（facetSlope > 0）在局地坐标中、观测天顶角用原始 vza（structuredSlopeThermalWeights）；平地用局地视角
// thermalView（structuredSceneWeights）。返回几何参数；后处理（各项下限 0、!facing 或夜间时光照并入阴影）见 px_structuredThermalFinish。
struct PxStructSetup {
    PxStructure structure;
    PX_D viewZenith;
    PX_D viewAzimuth;
    PX_D sunZenith;
    PX_D sunAzimuth;
    bool facing;      // 热红外：太阳在坡面之上；光学：观测方向在坡面之上
    PX_D weight[2];   // 光学：两次求值的权重（坡面：直射、天空；平地：1、0）
    PX_D diffuse[2];
    bool sunlit[2];
    int passes;
};

// 预计算坡面局地观测、受光条件与热红外求解几何。
PX_FN PxStructSetup px_structuredThermalSetup(PX_IN(PxStructure) structure, PX_D facetSlope, PX_D facetAspect, PX_D thermalView,
                                              PX_D vza, PX_D vaa, PX_D sza, PX_D saa)
{
    PxStructSetup s;
    s.passes = 1;
    s.weight[0] = PX_D(1.0);
    s.weight[1] = PX_D(0.0);
    s.diffuse[0] = PX_D(0.0);
    s.diffuse[1] = PX_D(0.0);
    s.sunlit[0] = true;
    s.sunlit[1] = true;
    if (facetSlope > PX_D(0.0)) {
        PxSlopeDirection view = px_slopeDirection(vza, vaa, facetSlope, facetAspect);
        PxSlopeDirection sun = px_slopeDirection(sza, saa, facetSlope, facetAspect);
        s.structure = px_slopeLocalStructure(structure, facetSlope, facetAspect);
        s.viewZenith = PX_DMIN(PX_DABS(view.zenith), PX_D(89.999));
        s.viewAzimuth = view.azimuth;
        s.sunZenith = PX_DMIN(PX_DABS(sun.zenith), PX_D(89.999));
        s.sunAzimuth = sun.azimuth;
        s.facing = sun.facing;
    } else {
        s.structure = structure;
        s.viewZenith = thermalView;
        s.viewAzimuth = vaa;
        s.sunZenith = sza;
        s.sunAzimuth = saa;
        s.facing = true;
    }
    return s;
}

// 根据坡面的朝向与光照条件完成四组分热权重调整。
PX_FN PxFour px_structuredThermalFinish(PxFour w, bool facing, PX_D sza)
{
    w.soilSun = PX_DMAX(PX_D(0.0), w.soilSun);
    w.soilShade = PX_DMAX(PX_D(0.0), w.soilShade);
    w.leafSun = PX_DMAX(PX_D(0.0), w.leafSun);
    w.leafShade = PX_DMAX(PX_D(0.0), w.leafShade);
    if (!facing || !(sza < PX_D(90.0))) {
        w.soilShade += w.soilSun;
        w.leafShade += w.leafSun;
        w.soilSun = PX_D(0.0);
        w.leafSun = PX_D(0.0);
    }
    return w;
}

// 光学：坡面按局地坐标求两次（直射权重 (1−f)·max(cos i, 0)/cos z、天空权重 f(1+cos β)/2，各自 diffuse = 0 / 1），
// 观测方向在坡面之下时 facing = false（结果 NaN）；平地一次（观测天顶角由调用方限到 89.9°）。
PX_FN PxStructSetup px_structuredOpticalSetup(PX_IN(PxStructure) structure, PX_D facetSlope, PX_D facetAspect, PX_D vza, PX_D vaa,
                                              PX_D sza, PX_D saa, PX_D diffuseFraction, bool sunlit)
{
    PxStructSetup s;
    if (facetSlope > PX_D(0.0)) {
        PxSlopeDirection view = px_slopeDirection(vza, vaa, facetSlope, facetAspect);
        PxSlopeDirection sun = px_slopeDirection(sza, saa, facetSlope, facetAspect);
        PX_D b = facetSlope * PX_DEG;
        PX_D z = sza * PX_DEG;
        PX_D incidence = PX_DCOS(b) * PX_DCOS(z) + PX_DSIN(b) * PX_DSIN(z) * PX_DCOS((saa - facetAspect) * PX_DEG);
        s.structure = px_slopeLocalStructure(structure, facetSlope, facetAspect);
        s.viewZenith = view.zenith;
        s.viewAzimuth = view.azimuth;
        s.sunZenith = PX_DMIN(sun.zenith, PX_D(89.9));
        s.sunAzimuth = sun.azimuth;
        s.facing = view.facing;
        // 2026-12-15：分母 cos z 取下限 cos 85°（px_slopeSunCosine，与均质 px_opticalPrepareSlope 同一常量）。
        s.weight[0] = sunlit && sza < PX_D(90.0) ? (PX_D(1.0) - diffuseFraction) * PX_DMAX(incidence, PX_D(0.0)) / px_slopeSunCosine(PX_DCOS(z)) : PX_D(0.0);
        s.weight[1] = diffuseFraction * (PX_D(1.0) + PX_DCOS(b)) / PX_D(2.0);
        s.diffuse[0] = PX_D(0.0);
        s.diffuse[1] = PX_D(1.0);
        s.sunlit[0] = true;
        s.sunlit[1] = true;
        s.passes = 2;
    } else {
        s.structure = structure;
        s.viewZenith = vza;
        s.viewAzimuth = vaa;
        s.sunZenith = sza;
        s.sunAzimuth = saa;
        s.facing = true;
        s.weight[0] = PX_D(1.0);
        s.weight[1] = PX_D(0.0);
        s.diffuse[0] = diffuseFraction;
        s.diffuse[1] = PX_D(0.0);
        s.sunlit[0] = sunlit;
        s.sunlit[1] = false;
        s.passes = 1;
    }
    return s;
}

// 由组合参数求反射率（坡面：直射 + 天空，权重为 0 的一项跳过；平地：权重 1 的一次，0 + 1·ρ = ρ 与 px_structuredReflectance 相同）。
// 只有一个调用点（GPU 核的代码量）。
PX_FN PX_D px_structuredOpticalValue(PX_IN(PxStructSetup) s, PX_IN(PxStructGeom) g, PX_IN(PxNodes) nodes, PX_D leafReflectance,
                                     PX_D leafTransmittance, PX_D soilReflectance)
{
    if (!s.facing) return PX_D(PX_NAN);
    PX_D value = PX_D(0.0);
    for (int pass = 0; pass < s.passes; ++pass)
        if (s.weight[pass] > PX_D(0.0))
            value += s.weight[pass] * px_structuredReflectanceGeom(g, nodes, leafReflectance, leafTransmittance, soilReflectance,
                                                                   s.diffuse[pass], s.sunlit[pass]);
    return value;
}

// 坡面上的四组分有效发射率权重（run._slope_result）：太阳在坡面之下或地平线以下时光照并入阴影。
PX_FN PxFour px_structuredSlopeThermalWeights(PX_IN(PxStructure) structure, PX_IN(PxNodes) nodes, PX_D lai, PX_D hotspot,
                                              PX_D leafEmissivity, PX_D soilEmissivity, PX_D soilDirect, PX_D viewZenith,
                                              PX_D viewAzimuth, PX_D sunZenith, PX_D sunAzimuth, PX_D slope, PX_D aspect)
{
    PxStructSetup s = px_structuredThermalSetup(structure, slope, aspect, viewZenith, viewZenith, viewAzimuth, sunZenith, sunAzimuth);
    PxStructGeom g = px_structuredGeometry(s.structure, nodes, lai, hotspot, s.viewZenith, s.viewAzimuth, s.sunZenith, s.sunAzimuth, false);
    return px_structuredThermalFinish(px_structuredThermalWeightsGeom(g, nodes, leafEmissivity, soilEmissivity, soilDirect), s.facing,
                                      sunZenith);
}

// 坡面方向反射率（以水平面总辐照为参照）；观测方向在坡面之下时 NaN。
PX_FN PX_D px_structuredSlopeReflectance(PX_IN(PxStructure) structure, PX_IN(PxNodes) nodes, PX_D lai, PX_D hotspot,
                                         PX_D leafReflectance, PX_D leafTransmittance, PX_D soilReflectance, PX_D viewZenith,
                                         PX_D viewAzimuth, PX_D sunZenith, PX_D sunAzimuth, PX_D slope, PX_D aspect,
                                         PX_D diffuseFraction, bool sunlit)
{
    PxStructSetup s = px_structuredOpticalSetup(structure, slope, aspect, viewZenith, viewAzimuth, sunZenith, sunAzimuth, diffuseFraction,
                                                sunlit);
    if (!s.facing) return PX_D(PX_NAN);
    PxStructGeom g = px_structuredGeometry(s.structure, nodes, lai, hotspot, s.viewZenith, s.viewAzimuth, s.sunZenith, s.sunAzimuth, true);
    return px_structuredOpticalValue(s, g, nodes, leafReflectance, leafTransmittance, soilReflectance);
}
#endif
