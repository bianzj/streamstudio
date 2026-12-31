// ==========================================================================
// 文件：facet_view_optics.h
// 功能：面元引擎（FacetRT/FacetEB）传感器成像的逐像元物理与几何——GLSL 4.60 / C++17 共用的单源核。
//   同一份源码：GPU 由 facetrt/shader/image.comp、faceteb/shader/image.comp 经 facet_image.glsl 包含；
//   CPU 回退由 shared/physics/facet_image.cpp 经 facet_view_optics_cpp.h 包含（2026-12-11，面元成像迁入引擎）。
//   水面光学（菲涅耳、Cox–Munk 耀斑、方向反射率）也是体元引擎 water_brdf.glsl 的唯一实现来源。
// 主要模块：
//   1. 语言适配宏：FVO_FN / FVO_IN / FVO_OUT / FVO_INOUT
//   2. 数学小工具：fvoHemisphere（方向折到法线半球）
//   3. 普朗克函数与反函数（波长 >50 视为 nm，否则 µm；常数 CODATA 2018，与引擎其余部分相同）
//   4. 水面光学：fvoWaterFresnel、fvoWaterSlopeVariance、fvoWaterCoxMunkWeight、fvoWaterDirectional
//   5. fvoWaterImageValue：由引擎的朗伯表面状态换算到观测方向（漫射乘 R_v/ρ，受光点直射改 Cox–Munk，
//      发射改 ε_v·B(T)）
//   6. 相机：FvoCamera 与 fvoOutputRay（输出像元 → 视线；平行投影先把天底地面格点映回倾斜观测像元，
//      与原服务端 JS 出图 server.mjs writeRadiosityTiffForAngle 的约定逐条相同）
// 约定：方向向量为单位向量，指向远离表面的一侧（太阳方向、传感器方向）；+Y 向上，+X 北，+Z 东。
// 子集约束：不用指针/递归/动态分配/异常；不写缓冲；循环有静态上界。
// ==========================================================================
#ifndef FACET_VIEW_OPTICS_H
#define FACET_VIEW_OPTICS_H

#ifdef __cplusplus
#define FVO_FN inline
#define FVO_IN(T) const T&
#define FVO_OUT(T) T&
#define FVO_INOUT(T) T&
#else
#define FVO_FN
#define FVO_IN(T) in T
#define FVO_OUT(T) out T
#define FVO_INOUT(T) inout T
#endif

// 普朗克常数（W µm^4 m^-2 sr^-1 与 µm K），与 atmosphere_lut.h、brightness.h、server.mjs 相同。
#define FVO_PLANCK_C1 1.19104297239718841e8
#define FVO_PLANCK_C2 14387.768775039338
#define FVO_PI 3.14159265358979323846

// 作用：把方向折到法线 n 所在半球（与 background_hapke.glsl surfaceHemisphereDirection 相同）。
FVO_FN vec3 fvoHemisphere(vec3 direction, vec3 n)
{
    vec3 d = normalize(direction);
    return dot(d, n) >= 0.0 ? d : -d;
}

// 作用：普朗克光谱辐亮度 W m-2 sr-1 µm-1。波长 >50 视为 nm。
FVO_FN float fvoPlanck(float wavelength, float temperature)
{
    float um = wavelength > 50.0 ? wavelength / 1000.0 : wavelength;
    um = max(um, 1.0e-6);
    float t = max(temperature, 1.0);
    return float(FVO_PLANCK_C1) / (um * um * um * um * um * (exp(float(FVO_PLANCK_C2) / (t * um)) - 1.0));
}

// 作用：普朗克反函数（亮温 K）；辐亮度非正返回 0。
FVO_FN float fvoInversePlanck(float wavelength, float radiance)
{
    if (!(radiance > 0.0)) return 0.0;
    float um = wavelength > 50.0 ? wavelength / 1000.0 : wavelength;
    um = max(um, 1.0e-6);
    return float(FVO_PLANCK_C2) / (um * log(float(FVO_PLANCK_C1) / (radiance * um * um * um * um * um) + 1.0));
}

// ---------------------------------------------------------------- 水面光学
// 作用：空气→水的非偏振菲涅耳反射率（s、p 偏振平均），全反射时为 1。
FVO_FN float fvoWaterFresnel(float cosIncident, float refractiveIndex)
{
    float eta = max(refractiveIndex, 1.0001);
    float cosI = clamp(cosIncident, 0.0, 1.0);
    float sinT2 = (1.0 - cosI * cosI) / (eta * eta);
    if (sinT2 >= 1.0) return 1.0;
    float cosT = sqrt(max(1.0 - sinT2, 0.0));
    float rs = (cosI - eta * cosT) / max(cosI + eta * cosT, 1.0e-6);
    float rp = (eta * cosI - cosT) / max(eta * cosI + cosT, 1.0e-6);
    return 0.5 * (rs * rs + rp * rp);
}

// 作用：Cox–Munk 各向同性均方斜率。configured > 0 时用它，否则 0.003 + 0.00512·U（U 限幅 0–30 m/s）；下限 1e-4。
FVO_FN float fvoWaterSlopeVariance(float configured, float windSpeed)
{
    float variance = configured > 0.0 ? configured : 0.003 + 0.00512 * clamp(windSpeed, 0.0, 30.0);
    return max(variance, 1.0e-4);
}

// 作用：Cox–Munk 水面反射权重 = diffuseFraction·R + (1 − diffuseFraction)·π·F·D/(4 μ0 μ)，限幅 [0, 16]（乘在辐照度上）。
// 2026-12-15：镜面项乘 (1 − d)，与 fvoWaterDirectional 的 (1 − d)·F + d·R 同一能量口径（原镜面项未乘，水面多约 d = 2%）。
// incoming 指向太阳，outgoing 指向传感器。
FVO_FN float fvoWaterCoxMunkWeight(float reflectance, vec3 incoming, vec3 outgoing, vec3 surfaceNormal,
                                   float refractiveIndex, float variance, float diffuseFraction)
{
    vec3 n = normalize(surfaceNormal);
    vec3 wi = fvoHemisphere(incoming, n);
    vec3 wo = fvoHemisphere(outgoing, n);
    float mu0 = max(dot(n, wi), 1.0e-4);
    float mu = max(dot(n, wo), 1.0e-4);
    // A7-6：wi 与 wo 恰巧切向反向时 wi+wo≈0，normalize 会产生 NaN；长度过小时退回法向避免除零。
    vec3 halfSum = wi + wo;
    float halfLen2 = dot(halfSum, halfSum);
    vec3 halfVector = halfLen2 > 1.0e-12 ? halfSum * (1.0 / sqrt(halfLen2)) : n;
    float muHalf = max(dot(n, halfVector), 1.0e-4);
    float tanHalf2 = max(1.0 - muHalf * muHalf, 0.0) / (muHalf * muHalf);
    float distribution = exp(-tanHalf2 / variance) / (float(FVO_PI) * variance * muHalf * muHalf * muHalf * muHalf);
    float fresnel = fvoWaterFresnel(max(dot(wi, halfVector), 0.0), refractiveIndex);
    float specular = fresnel * distribution / (4.0 * mu0 * mu);
    float d = clamp(diffuseFraction, 0.0, 1.0);
    float diffuse = d * max(reflectance, 0.0);
    return clamp(diffuse + (1.0 - d) * float(FVO_PI) * specular, 0.0, 16.0);
}

// 作用：水面方向反射率（各向同性入射下沿 outgoing 的反射率）：mix(F(|n·v|), R, diffuseFraction)，限幅 [0, 1]。
// 用途：天空漫射/环境多次散射的反射权重；热红外方向发射率 = 1 − 本值 − τ。
FVO_FN float fvoWaterDirectional(float reflectance, vec3 outgoing, vec3 surfaceNormal,
                                 float refractiveIndex, float diffuseFraction)
{
    float cosine = abs(dot(normalize(surfaceNormal), normalize(outgoing)));
    float fresnel = fvoWaterFresnel(cosine, refractiveIndex);
    return clamp(mix(fresnel, reflectance, clamp(diffuseFraction, 0.0, 1.0)), 0.0, 1.0);
}

// 作用：面元引擎水面像元在观测方向 view 下的值。引擎的表面状态是朗伯的：
//   阴影点 = S + ε·B(T阴)，受光点 = S + ρ·E + τ·E对侧 + ε·B(T光)，E = max(0, n·sun)·beam；
//   观测方向下：S_v = S·R_v/ρ，受光点直射反射 = W_cm(sun, v)·E，发射 = ε_v·B(T)，ε_v = 1 − R_v − τ。
// 输入：state 引擎状态值；lit 受光点；reflectance（光学已乘纹理）、transmittance；水面参数；
//   normal 被观测一侧单位法向；sun、view；beam 本波段法向直射 × 输出缩放；B(T光)、B(T阴)（光学为 0）。
FVO_FN float fvoWaterImageValue(float state, bool lit, float reflectance, float transmittance,
                                float refractiveIndex, float variance, float diffuseFraction,
                                vec3 normal, vec3 sun, vec3 view, float beam,
                                float blackbodyLit, float blackbodyShaded)
{
    float r = clamp(reflectance, 0.0, 1.0);
    float t = clamp(transmittance, 0.0, 1.0 - r);
    float emissivity = max(0.0, 1.0 - r - t);
    float directional = fvoWaterDirectional(r, view, normal, refractiveIndex, diffuseFraction);
    float viewEmissivity = clamp(1.0 - directional - t, 0.0, 1.0);
    float blackbody = lit ? blackbodyLit : blackbodyShaded;
    // 2026-12-15：与 fvoHapkeImageValue 同一结构——受光点先扣本侧直射 r·E 与对侧透射 τ·E对侧（原来 τ·E对侧 留在漫射场里
    // 被按 R_v/ρ 缩放，与注释不符），漫射场按 R_v/ρ 换算后再加回对侧透射与观测方向的 Cox–Munk 直射；
    // ρ 很小时 R_v/ρ 的分母取下限 1e-3（原 ρ ≤ 1e-6 时直接不换算，漫射退化为朗伯；ρ 略大于 1e-6 时放大浮点残差）。
    float ownDirect = max(0.0, dot(normal, sun)) * beam;
    float otherDirect = max(0.0, -dot(normal, sun)) * beam;
    float diffusePart = (lit ? state - r * ownDirect - t * otherDirect : state) - emissivity * blackbody;
    float scaledDiffuse = diffusePart * directional / max(r, 1.0e-3);
    float value = scaledDiffuse + viewEmissivity * blackbody;
    if (lit) value += t * otherDirect;
    if (lit && ownDirect > 0.0)
        value += fvoWaterCoxMunkWeight(r, sun, view, normal, refractiveIndex, variance, diffuseFraction) * ownDirect;
    return max(0.0, value);
}

// ---------------------------------------------------------------- 背景土壤 Hapke（面元引擎）
// 面元引擎的求解按能量守恒的半球反照率（漫射 = Lambert base，光束 = base·A(μ0)/A_bh），影像按观测方向取
// Hapke BRF 与方向发射率（2026-12-11 起用真实观测方向，原为固定天底视线）。facetrtcore.cpp 的
// facetHapkeH / facetHapkeKernel / hapkeClampedFactor / infraredHapkeShape 都调用这里，公式只有一份。
// 反照率表（HapkeAlbedoTable）：directional[base][μ]（FVO_HAPKE_BASES × FVO_HAPKE_MUS）、
//   bihemispherical[base]、thermalHemispherical[ε]，由主机预计算；取值的下标与权重用下面的 fvoHapkeTable*。
#define FVO_HAPKE_BASES 101
#define FVO_HAPKE_MUS 65
// 热红外 Hapke 粗糙度/孔隙参数 K（2026-12-08 规范 §1.22 统一为 1.0）。
#define FVO_HAPKE_THERMAL_K 1.0

// 作用：Hapke 多次散射 H 函数近似 (1+2μ)/(1+2μγ)，γ = sqrt(1−w)。
FVO_FN float fvoHapkeH(float mu, float singleScatteringAlbedo)
{
    float gamma = sqrt(max(1.0 - singleScatteringAlbedo, 1.0e-6));
    return (1.0 + 2.0 * mu) / (1.0 + 2.0 * mu * gamma);
}

// 作用：w/(4π)·μ0/(μ0+μ)·[1 + B(g) + H(μ0)H(μ) − 1]，相函数各向同性，反向散射峰幅度 1、宽度 0.1，g 为相位角（rad）。
FVO_FN float fvoHapkeKernel(float mu0, float mu, float phaseAngle, float singleScatteringAlbedo)
{
    float opposition = 1.0 / (1.0 + tan(0.5 * phaseAngle) / 0.1);
    float multiple = fvoHapkeH(mu0, singleScatteringAlbedo) * fvoHapkeH(mu, singleScatteringAlbedo) - 1.0;
    return singleScatteringAlbedo / (4.0 * float(FVO_PI)) * mu0 / max(mu0 + mu, 1.0e-5) * (1.0 + opposition + multiple);
}

// 作用：全强度 Hapke 反射因子（BRF，按光束投影到面元的辐照度），限幅 [0,1]；base 为已限幅的 Lambert 值。
//   单次散射反照率由 base = 半无限介质法向反射率 (1−γ)/(1+γ) 反解：w = 4·base/(1+base)²。
FVO_FN float fvoHapkeClampedFactor(float base, float mu0, float mu, float phaseAngle)
{
    float w = clamp(4.0 * base / ((1.0 + base) * (1.0 + base)), 1.0e-5, 0.999);
    float directional = fvoHapkeKernel(mu0, mu, phaseAngle, w);
    float referenceH = fvoHapkeH(1.0, w);
    float reference = w / (8.0 * float(FVO_PI)) * referenceH * referenceH;
    return clamp(base * directional / mu0 / max(reference, 1.0e-6), 0.0, 1.0);
}

// 作用：热红外背景的 Hapke 方向发射形状（未归一）。
FVO_FN float fvoInfraredHapkeShape(float base, float mu)
{
    float w = clamp(1.0 - base * base, 1.0e-5, 0.999);
    float root = sqrt(1.0 - w);
    float k = float(FVO_HAPKE_THERMAL_K);
    return root * (1.0 + 2.0 * mu / k) / (1.0 + 2.0 * mu / k * root);
}

// 反照率表的连续坐标：base 轴（directional、bihemispherical：base/0.999）、ε 轴（thermal）、μ 轴。
// 下标 = fvoTableIndex(坐标, 轴长)，权重 = 坐标 − 下标（与 HapkeAlbedoTable::sample* 相同）。
FVO_FN float fvoHapkeBaseCoord(float base) { return clamp(base / 0.999, 0.0, 1.0) * float(FVO_HAPKE_BASES - 1); }
// 将发射率换算为热红外查表坐标。
FVO_FN float fvoHapkeEmissivityCoord(float emissivity) { return clamp(emissivity, 0.0, 1.0) * float(FVO_HAPKE_BASES - 1); }
// 把方向余弦投影到 Hapke 角度采样轴。
FVO_FN float fvoHapkeMuCoord(float mu) { return clamp(mu, 0.0, 1.0) * float(FVO_HAPKE_MUS - 1); }
// 将基准参数与角度索引合并为一维表地址。
FVO_FN int fvoTableIndex(float coordinate, int count) { int index = int(coordinate); return index < count - 2 ? index : count - 2; }

// 作用：光学 Hapke 影像要查表的两个出射余弦（天底视线与观测方向，均折到面元法线半球，下限 1e-4）。
FVO_FN float fvoHapkeViewMu(vec3 normal, vec3 view)
{
    vec3 n = normalize(normal);
    return max(dot(n, fvoHemisphere(view, n)), 1.0e-4);
}

// 作用：背景（地面）面元 Hapke 影像值由天底视线换算到观测方向 view（strength > 0 时；= 0 时原样返回）。
//   引擎状态（appendSurfaceStates / spectral.comp，天底视线）：
//     光学：受光点 = X + beam_z·E + τ·E对侧，阴影点 = X，X = 漫射场 × imageDiffuse_z/base；
//     热红外：受光点 = X + beam_z·E + τ·E对侧 + ε_z·B(T光)，阴影点 = X + ε_z·B(T阴)，X = 漫射场 × beam_z/r；
//   观测方向下把 X 按 imageDiffuse_v/imageDiffuse_z（热红外 beam_v/beam_z）缩放，光束与发射换成 view 的值。
// 输入：base 光学为反射率（已乘纹理，限幅 [0,1]）、热红外为发射率 1−r−τ；normal 面元几何法线（单位）、
//   sideNormal 被观测一侧法线；beam 本波段法向直射 × 输出缩放；B(T光)、B(T阴)（光学为 0）；
//   bihemispherical = A_bh(base)，directionalView/Zenith = A(base, μ_v)/A(base, μ_z)（光学），
//   thermalHemispherical = 热红外形状的半球均值（热红外）。
FVO_FN float fvoHapkeImageValue(float state, bool lit, bool thermal, float base, float transmittance, float strength,
                                vec3 normal, vec3 sideNormal, vec3 sun, vec3 view, float beam,
                                float blackbodyLit, float blackbodyShaded, float bihemispherical,
                                float directionalView, float directionalZenith, float thermalHemispherical)
{
    float s = clamp(strength, 0.0, 1.0);
    if (!(s > 0.0)) return state;
    vec3 side = normalize(sideNormal);
    float ownDirect = max(0.0, dot(side, sun)) * beam;
    float otherDirect = max(0.0, -dot(side, sun)) * beam;
    if (!thermal) {
        float b = clamp(base, 0.0, 0.999);
        if (!(b > 0.0)) return state;
        float tau = clamp(transmittance, 0.0, 1.0 - clamp(base, 0.0, 1.0));
        vec3 n = normalize(normal);
        vec3 incoming = fvoHemisphere(sun, n);
        vec3 outView = fvoHemisphere(view, n);
        vec3 outZenith = fvoHemisphere(vec3(0.0, 1.0, 0.0), n);
        float mu0 = max(dot(n, incoming), 1.0e-4);
        float muView = max(dot(n, outView), 1.0e-4);
        float muZenith = max(dot(n, outZenith), 1.0e-4);
        float phaseView = acos(clamp(dot(incoming, outView), -1.0, 1.0));
        float phaseZenith = acos(clamp(dot(incoming, outZenith), -1.0, 1.0));
        float albedo = max(bihemispherical, 1.0e-6);
        float beamView = b + (fvoHapkeClampedFactor(b, mu0, muView, phaseView) * b / albedo - b) * s;
        float beamZenith = b + (fvoHapkeClampedFactor(b, mu0, muZenith, phaseZenith) * b / albedo - b) * s;
        float diffuseView = b + (b * directionalView / albedo - b) * s;
        float diffuseZenith = b + (b * directionalZenith / albedo - b) * s;
        float x = lit ? state - beamZenith * ownDirect - tau * otherDirect : state;
        float ratio = diffuseZenith > 1.0e-8 ? diffuseView / diffuseZenith : 1.0;
        return max(0.0, x * ratio + (lit ? beamView * ownDirect + tau * otherDirect : 0.0));
    }
    float e = clamp(base, 0.0, 1.0);
    float tau = clamp(transmittance, 0.0, 1.0);
    float hemisphere = max(thermalHemispherical, 1.0e-6);
    float cosineView = clamp(abs(dot(side, normalize(view))), 1.0e-4, 1.0);
    float cosineZenith = clamp(abs(side.y), 1.0e-4, 1.0);
    float emissivityView = e + (clamp(e * fvoInfraredHapkeShape(e, cosineView) / hemisphere, 0.0, 1.0) - e) * s;
    float emissivityZenith = e + (clamp(e * fvoInfraredHapkeShape(e, cosineZenith) / hemisphere, 0.0, 1.0) - e) * s;
    float beamView = clamp(1.0 - tau - emissivityView, 0.0, 1.0);
    float beamZenith = clamp(1.0 - tau - emissivityZenith, 0.0, 1.0);
    float blackbody = lit ? blackbodyLit : blackbodyShaded;
    float x = state - (lit ? beamZenith * ownDirect + tau * otherDirect : 0.0) - emissivityZenith * blackbody;
    float ratio = beamZenith > 1.0e-6 ? beamView / beamZenith : 1.0;
    return max(0.0, x * ratio + (lit ? beamView * ownDirect + tau * otherDirect : 0.0) + emissivityView * blackbody);
}

// ---------------------------------------------------------------- 相机
// 平行投影：像面基 right/up，toSensor 指向传感器（视线方向 = -toSensor），像面范围取场景地面四角在像面基上的投影包络
//   （宽高比补足并外扩半个像元）；输出为天底正射影像：每个地面格点 (x, y) 先投到倾斜观测像面，取其所在的
//   观测像元中心发射视线。透视投影：针孔相机，输出即观测影像。
struct FvoCamera {
    vec3 toSensor;
    vec3 forward;
    vec3 right;
    vec3 up;
    vec3 position;
    float viewMinX;
    float viewMaxY;
    float viewRangeX;
    float viewRangeY;
    float tanHalfFov;
    float halfWidth;
    float orthMaxX;
    float orthMinZ;
    float orthRangeNorth;
    float orthRangeEast;
    float sceneHalfWidth;
    float sceneHalfDepth;
    float rasterWidth;
    float rasterHeight;
    float rayFar;
    int width;
    int height;
    int perspective;
};

// 作用：输出像元 (x, y) 的视线；返回 false 表示该像元在场景范围外（平行投影的正射网格之外或映到观测像面外）。
FVO_FN bool fvoOutputRay(FVO_IN(FvoCamera) c, int x, int y, FVO_OUT(vec3) origin, FVO_OUT(vec3) direction)
{
    origin = c.position;
    direction = c.forward;
    if (c.perspective != 0) {
        float across = ((float(x) + 0.5) / float(c.width) - 0.5) * 2.0 * c.halfWidth;
        float upward = (0.5 - (float(y) + 0.5) / float(c.height)) * 2.0 * c.tanHalfFov;
        direction = normalize(c.forward + across * c.right + upward * c.up);
        return true;
    }
    float worldX = c.orthMaxX - float(y) / c.rasterHeight * c.orthRangeNorth;
    if (worldX < -c.sceneHalfWidth || worldX > c.sceneHalfWidth) return false;
    float worldZ = c.orthMinZ + float(x) / c.rasterWidth * c.orthRangeEast;
    if (worldZ < -c.sceneHalfDepth || worldZ > c.sceneHalfDepth) return false;
    vec3 ground = vec3(worldX, 0.0, worldZ);
    float sourceX = (dot(ground, c.right) - c.viewMinX) / c.viewRangeX * float(c.width);
    float sourceY = (c.viewMaxY - dot(ground, c.up)) / c.viewRangeY * float(c.height);
    int sx = int(trunc(sourceX));
    int sy = int(trunc(sourceY));
    if (sx < 0 || sx >= c.width || sy < 0 || sy >= c.height) return false;
    float across = c.viewMinX + (float(sx) + 0.5) / float(c.width) * c.viewRangeX;
    float upward = c.viewMaxY - (float(sy) + 0.5) / float(c.height) * c.viewRangeY;
    origin = across * c.right + upward * c.up + c.rayFar * c.toSensor;
    direction = -c.toSensor;
    return true;
}

// 作用：被观测的一侧（0 = 三角形几何法线一侧，1 = 背侧）。平行投影按 toSensor 判，透视投影按“质心→相机”判
//   （与原 JS 出图 observedSideIndices 相同）。geometricNormal 为 (b−a)×(c−a)（不必归一）。
FVO_FN int fvoObservedSide(FVO_IN(FvoCamera) c, vec3 geometricNormal, vec3 facetCenter)
{
    vec3 toward = c.perspective != 0 ? c.position - facetCenter : c.toSensor;
    return dot(geometricNormal, toward) >= 0.0 ? 0 : 1;
}

#endif
