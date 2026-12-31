// ==========================================================================
// 文件：pixel_cones.h
// 功能：像元引擎统计锥复合地形（TiRT terrain_type 2：Poisson 锥群 + 平地背景，锥面与平地上可有均质 / 垄行 / 树冠）的
//   四组分有效发射率与方向反射率——GLSL 4.50 / C++17 单源核（2026-12-11，像元引擎完整 GPU 版本）。
//   C++ 端由 physics/pixel_kernels.h 在 pxd（double）里包含，2026-12-12 起 physics/terrain_cones.cpp 直接调用本文件（原实现删除；
//   tests/stream/pixel_kernel_check.cpp 按删除前的指纹核对逐位不变）；GLSL 端由 pixel_imaging.comp 包含（float）。
//   须先包含 pixel_canopy.h、pixel_structured.h、pixel_urban.h。
// 锥群缓存（ConeTerrain 的形状、半球积分、受光份额方向积分）由主机打包成一维表（布局见下方 PX_CONE_* 偏移，
//   physics/pixel_kernels.h packConeTerrain），函数用 PX_CONE_PARAM 取得：C++ 为 const double* 指针，GLSL 为 coneData 缓冲里的偏移。
// 包含方须定义：PX_CONE_PARAM、PX_CONE_AT(i)、PX_CONE_NODES(structure, rowSlot, lai)（垄行有表时查表的节点构造）。
// ==========================================================================
#ifndef PIXEL_CONES_H
#define PIXEL_CONES_H

#ifndef __cplusplus
const float PX_GAUSS4_NODE[4] = float[4](0.0694318442, 0.330009478, 0.669990522, 0.930568156);
const float PX_GAUSS4_WEIGHT[4] = float[4](0.173927423, 0.326072577, 0.326072577, 0.173927423);
#define PX_GAUSS4_NODE_AT(i) PX_GAUSS4_NODE[i]
#define PX_GAUSS4_WEIGHT_AT(i) PX_GAUSS4_WEIGHT[i]
#define PX_DATAN(x) atan(x)
#define PX_DASIN(x) asin(x)
#endif

// 锥群表布局（每个锥类一段，长度 PX_CONE_STRIDE）：形状数、是否平地（全部密度为 0）、锥底覆盖、形状 [h, r, density]×4、
// 半球积分 up/down [m][3]、面元法向 [10m][3]、面元面积 [10m]、地面权重 [288]、面元权重 [m][288]、seenNorm [288][10m]、recvView [288][10m]（m 为锥类上限）。
// 2026-12-12：偏移由锥类上限 m 推出（*_FOR(m)）；GPU 取 m = 4（与原来写死的数字相同：15、27、39、159、199、487、1639、13159、24679），
// C++ 实例化取更大的上限（pixel_kernels.h 在包含前定义 PX_CONE_MAX_SHAPES；GPU 打包仍按 4，见 packConeTerrain 的 maxShapes）。
#ifndef PX_CONE_MAX_SHAPES
#define PX_CONE_MAX_SHAPES 4
#endif
#define PX_CONE_FACETS 10
#define PX_CONE_PARTS 3
#define PX_CONE_DIRECTIONS 288
#define PX_CONE_SHAPES 3
#define PX_CONE_UP_FOR(m) (PX_CONE_SHAPES + 3 * (m))
#define PX_CONE_DOWN_FOR(m) (PX_CONE_UP_FOR(m) + PX_CONE_PARTS * (m))
#define PX_CONE_NORMALS_FOR(m) (PX_CONE_DOWN_FOR(m) + PX_CONE_PARTS * (m))
#define PX_CONE_AREA_FOR(m) (PX_CONE_NORMALS_FOR(m) + 3 * PX_CONE_FACETS * (m))
#define PX_CONE_GROUND_FOR(m) (PX_CONE_AREA_FOR(m) + PX_CONE_FACETS * (m))
#define PX_CONE_FACETW_FOR(m) (PX_CONE_GROUND_FOR(m) + PX_CONE_DIRECTIONS)
#define PX_CONE_SEEN_FOR(m) (PX_CONE_FACETW_FOR(m) + (m) * PX_CONE_DIRECTIONS)
#define PX_CONE_RECV_FOR(m) (PX_CONE_SEEN_FOR(m) + PX_CONE_DIRECTIONS * PX_CONE_FACETS * (m))
#define PX_CONE_STRIDE_FOR(m) (PX_CONE_RECV_FOR(m) + PX_CONE_DIRECTIONS * PX_CONE_FACETS * (m))
#define PX_CONE_FACET_SLOTS (PX_CONE_FACETS * PX_CONE_MAX_SHAPES)
#define PX_CONE_UP PX_CONE_UP_FOR(PX_CONE_MAX_SHAPES)
#define PX_CONE_DOWN PX_CONE_DOWN_FOR(PX_CONE_MAX_SHAPES)
#define PX_CONE_NORMALS PX_CONE_NORMALS_FOR(PX_CONE_MAX_SHAPES)
#define PX_CONE_AREA PX_CONE_AREA_FOR(PX_CONE_MAX_SHAPES)
#define PX_CONE_GROUND PX_CONE_GROUND_FOR(PX_CONE_MAX_SHAPES)
#define PX_CONE_FACETW PX_CONE_FACETW_FOR(PX_CONE_MAX_SHAPES)
#define PX_CONE_SEEN PX_CONE_SEEN_FOR(PX_CONE_MAX_SHAPES)
#define PX_CONE_RECV PX_CONE_RECV_FOR(PX_CONE_MAX_SHAPES)
#define PX_CONE_STRIDE PX_CONE_STRIDE_FOR(PX_CONE_MAX_SHAPES)

// 从打包表首项还原锥形类别数量。
PX_FN int px_coneCount(PX_CONE_PARAM) { return int(PX_CONE_AT(0) + PX_D(0.5)); }
// 读取零密度平地标记，决定是否绕过锥群计算。
PX_FN bool px_coneFlat(PX_CONE_PARAM) { return PX_CONE_AT(1) > PX_D(0.5); }
// 从每类三个参数的记录中取锥高。
PX_FN PX_D px_coneH(PX_CONE_PARAM, int k) { return PX_CONE_AT(PX_CONE_SHAPES + 3 * k); }
// 从同一形状记录取锥底半径。
PX_FN PX_D px_coneR(PX_CONE_PARAM, int k) { return PX_CONE_AT(PX_CONE_SHAPES + 3 * k + 1); }
// 从同一形状记录取该类锥体的面密度。
PX_FN PX_D px_coneDensity(PX_CONE_PARAM, int k) { return PX_CONE_AT(PX_CONE_SHAPES + 3 * k + 2); }

// 从六个标量分量计算方向内积，供坡面投影使用。
PX_FN PX_D px_dot3(PX_D ax, PX_D ay, PX_D az, PX_D bx, PX_D by, PX_D bz) { return ax * bx + ay * by + az * bz; }

// terrain_exchange._mount_projection（标量版）。
PX_FN PX_D px_mountProjection(PX_D dh, PX_D radius, PX_D density, PX_D tangent, bool outside)
{
    if (dh <= PX_D(0.0)) return PX_D(0.0);
    PX_D length_ = dh * tangent;
    if (length_ < radius) length_ = radius;
    PX_D gamma = PX_DASIN(radius / length_);
    if (outside && length_ <= radius) return PX_D(0.0);
    return density * (PX_D(1.0) / PX_DTAN(gamma) + gamma + (outside ? -PX_D(PX_PI) / PX_D(2.0) : PX_D(PX_PI) / PX_D(2.0))) * radius * radius;
}

// projection_overlap：观测与太阳投影的重叠比，两者都竖直时为 0。
PX_FN PX_D px_projectionOverlap(PX_D tv, PX_D ts, PX_D up)
{
    PX_D den = tv + ts;
    PX_D num = PX_DSQRT(PX_DMAX(tv * tv + ts * ts - PX_D(2.0) * tv * ts * up, PX_D(0.0)));
    return den > PX_D(0.0) ? num / den : PX_D(0.0);
}

// ---------------------------------------------------------------- 冠层适配（canopy_closure 的钩子）
// 锥面 / 平地上的冠层：结构、LAI、热点、垄行半球表槽；均质时用 hom3，垄行 / 树冠时用节点。
struct PxConeCanopy {
    PxStructure structure;
    PX_D lai;
    PX_D hotspot;
    int rowSlot;
    bool homogeneous;  // present && 均质（C++ 的 hom 指针非空）
    PxNodes nodes;
    PxHom hom;
};

// 检查 LAI 和离散树冠密度，判断锥面是否存在有效植被。
PX_FN bool px_coneCanopyPresent(PX_IN(PxConeCanopy) c)
{
    return c.lai > PX_D(0.0) && !(c.structure.kind == 2 && !(c.structure.crownDensity > PX_D(0.0)));
}

// 面元上的冠层：LAI 与树冠密度乘 scale（cos β），节点按新参数重建。
PX_FN PxConeCanopy px_coneCanopyAt(PX_IN(PxConeCanopy) c, PX_D scale)
{
    PxConeCanopy a;
    a.structure = c.structure;
    a.lai = c.lai * scale;
    a.hotspot = c.hotspot;
    a.rowSlot = c.rowSlot;
    a.homogeneous = false;
    a.nodes.count = 0;
    a.nodes.states = 0;
    if (a.structure.kind == 2) a.structure.crownDensity *= scale;
    if (!px_coneCanopyPresent(a)) return a;
    if (a.structure.kind == 0) {
        a.homogeneous = true;
        a.hom = px_homBuild(a.lai);
    } else a.nodes = PX_CONE_NODES(a.structure, a.structure.kind == 1 ? c.rowSlot : -1, a.lai);
    return a;
}

// 只为垄行结构替换局地方位，其他类型保持不变。
PX_FN PxStructure px_rowed(PX_IN(PxStructure) s, PX_D rowAzimuth)
{
    PxStructure t = s;
    if (t.kind == 1) t.rowAzimuth = rowAzimuth;
    return t;
}

// 按裸地、均匀冠层或结构冠层求锥面四组分可见比例。
PX_FN PxFour px_coneFractions(PX_IN(PxConeCanopy) c, PX_D v, PX_D a, PX_D s, PX_D sa, PX_D rowAzimuth)
{
    if (!px_coneCanopyPresent(c)) {
        PxFour bare;
        bare.soilSun = PX_D(1.0);
        bare.soilShade = PX_D(0.0);
        bare.leafSun = PX_D(0.0);
        bare.leafShade = PX_D(0.0);
        return bare;
    }
    return px_structuredFractions(px_rowed(c.structure, rowAzimuth), c.lai, c.hotspot, v, a, s, sa);
}

// 计算冠层热散射贡献，裸地返回全零散射项。
PX_FN PxFour px_coneScatter(PX_IN(PxConeCanopy) c, PX_D el, PX_D es, PX_D v, PX_D a, PX_D s, PX_D sa, PX_D rowAzimuth)
{
    if (!px_coneCanopyPresent(c)) {
        PxFour none;
        none.soilSun = PX_D(0.0);
        none.soilShade = PX_D(0.0);
        none.leafSun = PX_D(0.0);
        none.leafShade = PX_D(0.0);
        return none;
    }
    if (c.homogeneous) return px_homThermalScatter(c.hom, el, es, v, s);
    return px_structuredThermalScatter(px_rowed(c.structure, rowAzimuth), c.nodes, c.lai, el, es, v, a, s, sa);
}

// 方向多次散射（单位光束二阶起 / 单位天空全阶）。
PX_FN PX_D px_coneBeamMultiple(PX_IN(PxConeCanopy) c, PX_D rho, PX_D tau, PX_D soil, PX_D v, PX_D va, PX_D s, PX_D sa, PX_D rowAzimuth)
{
    if (!px_coneCanopyPresent(c)) return PX_D(0.0);
    if (c.homogeneous) {
        PxMultiple m = px_homBeamMultiple(c.hom, soil, rho, tau, s, v);
        return m.canopy + m.soil;
    }
    return px_structuredShortwaveMultiple(px_rowed(c.structure, rowAzimuth), c.nodes, c.lai, rho, tau, soil, v, va, s, sa, PX_D(1.0), PX_D(0.0));
}

// 计算天空漫射的多次散射贡献，无冠层时直接采用土壤项。
PX_FN PX_D px_coneSkyMultiple(PX_IN(PxConeCanopy) c, PX_D rho, PX_D tau, PX_D soil, PX_D v, PX_D va, PX_D rowAzimuth)
{
    if (!px_coneCanopyPresent(c)) return soil;
    if (c.homogeneous) {
        PxMultiple m = px_homSkyMultiple(c.hom, soil, rho, tau, v);
        return m.canopy + m.soil;
    }
    return px_structuredShortwaveMultiple(px_rowed(c.structure, rowAzimuth), c.nodes, c.lai, rho, tau, soil, v, va, PX_D(0.0), PX_D(0.0),
                                          PX_D(0.0), PX_D(1.0));
}

// 把锥面冠层转换成城市核可读的结构，复用逃逸反照率计算。
PX_FN PxUrbanCanopy px_coneAsUrban(PX_IN(PxConeCanopy) c, PX_D rowAzimuth)
{
    PxUrbanCanopy u;
    u.lai = c.lai;
    u.hotspot = c.hotspot;
    u.hasStructure = true;
    u.structure = px_rowed(c.structure, rowAzimuth);
    u.nodes = c.nodes;
    return u;
}

// 全阶逃逸反照率（单位光束 / 单位天空）。
PX_FN PX_D px_coneBeamAlbedo(PX_IN(PxConeCanopy) c, PX_D rho, PX_D tau, PX_D soil, PX_D s, PX_D sa, PX_D rowAzimuth)
{
    if (!(c.lai > PX_D(1.0e-8)) || (c.structure.kind == 2 && !(c.structure.crownDensity > PX_D(0.0)))) return soil;
    return px_canopyBeamAlbedo(px_coneAsUrban(c, rowAzimuth), rho, tau, soil, s, sa);
}

// 计算天空漫射下的冠层反照率，低 LAI 或零密度时采用裸地值。
PX_FN PX_D px_coneSkyAlbedo(PX_IN(PxConeCanopy) c, PX_D rho, PX_D tau, PX_D soil, PX_D rowAzimuth)
{
    if (!(c.lai > PX_D(1.0e-8)) || (c.structure.kind == 2 && !(c.structure.crownDensity > PX_D(0.0)))) return soil;
    return px_canopySkyAlbedo(px_coneAsUrban(c, rowAzimuth), rho, tau, soil);
}

// ---------------------------------------------------------------- 地形一次交换项（TerrainExchange.scatter_terms）
struct PxConeTerms {
    PX_D i0v;
    PX_D eu;
    PX_D ed;
    PX_D p;
    PX_D ws;
    PX_D occupied;
    PX_D planeView;
    PX_D groundSunlit;
    PX_D sww;
    PX_D sws;
};

// 方向 d 上看到的锥面的受光份额（_terrain_sunlit_shares 的 lit[d]）。
PX_FN PX_D px_coneLitShare(PX_CONE_PARAM, int d, int facets, PX_D sx, PX_D sy, PX_D sz)
{
    PX_D value = PX_D(0.0);
    for (int f = 0; f < facets; ++f) {
        int nb = PX_CONE_NORMALS + 3 * f;
        PX_D litF = px_dot3(PX_CONE_AT(nb), PX_CONE_AT(nb + 1), PX_CONE_AT(nb + 2), sx, sy, sz) > PX_D(0.0) ? PX_D(1.0) : PX_D(0.0);
        value += PX_CONE_AT(PX_CONE_SEEN + d * PX_CONE_FACET_SLOTS + f) * litF;
    }
    return value;
}

// 结合太阳和观测方向计算锥群遮挡与散射几何项。
PX_FN PxConeTerms px_coneScatterTerms(PX_CONE_PARAM, PX_D vza, PX_D vaa, PX_D sza, PX_D saa)
{
    PxConeTerms t;
    int n = px_coneCount(cone);
    PX_D raa = PX_DFMOD(PX_DABS(vaa - saa), PX_D(360.0));
    if (raa > PX_D(180.0)) raa = PX_D(360.0) - raa;
    PX_D rd = PX_D(PX_PI) / PX_D(180.0);
    PX_D up = PX_DCOS(raa * rd);
    PX_D tantv = PX_DTAN(vza * rd);
    PX_D tants = PX_DTAN(sza * rd);
    PX_D pi = PX_D(PX_PI);
    PX_D projv = PX_D(0.0);
    PX_D projs = PX_D(0.0);
    PX_D poccupied = PX_D(0.0);
    for (int k = 0; k < n; ++k) {
        PX_D h = px_coneH(cone, k);
        PX_D r = px_coneR(cone, k);
        PX_D dens = px_coneDensity(cone, k);
        poccupied += dens * pi * r * r;
        PX_D dh = h;
        PX_D l = dh * tantv;
        if (l < r) l = r;
        PX_D gamma = PX_DASIN(r / l);
        if (dh > PX_D(0.0) && l > r) projv += dens * (PX_D(1.0) / PX_DTAN(gamma) + gamma - pi / PX_D(2.0)) * r * r;
        l = dh * tants;
        if (l < r) l = r;
        gamma = PX_DASIN(r / l);
        if (dh > PX_D(0.0) && l > r) projs += dens * (PX_D(1.0) / PX_DTAN(gamma) + gamma - pi / PX_D(2.0)) * r * r;
    }
    projv /= PX_D(1.0) - poccupied;
    projs /= PX_D(1.0) - poccupied;
    PX_D pPlaneV = PX_DEXP(-projv) * (PX_D(1.0) - poccupied);
    PX_D pPlaneS = PX_DEXP(-projs) * (PX_D(1.0) - poccupied);
    PX_D tempSv = PX_D(0.0);
    for (int k = 0; k < n; ++k) {
        PX_D h = px_coneH(cone, k);
        PX_D r = px_coneR(cone, k);
        PX_D l = h * tantv;
        if (l < r) l = r;
        PX_D gamma = PX_DASIN(r / l);
        tempSv += px_coneDensity(cone, k) * (PX_D(1.0) / PX_DTAN(gamma) + gamma + pi / PX_D(2.0)) * r * r;
    }
    PX_D i0v = PX_D(1.0) - PX_DEXP(-tempSv);
    PX_D logWeights[PX_CONE_MAX_SHAPES * PX_CONE_PARTS];
    PX_D upTerms[PX_CONE_MAX_SHAPES * PX_CONE_PARTS];
    PX_D downTerms[PX_CONE_MAX_SHAPES * PX_CONE_PARTS];
    int terms = 0;
    for (int k1 = 0; k1 < n; ++k1) {
        PX_D h1 = px_coneH(cone, k1);
        PX_D r1 = px_coneR(cone, k1);
        PX_D d1 = px_coneDensity(cone, k1);
        PX_D dheight = h1 / PX_D(PX_CONE_PARTS);
        PX_D alpha1 = PX_DATAN(r1 / h1);
        PX_D l1 = h1 * tantv;
        if (l1 < r1) l1 = r1;
        PX_D gamma1 = PX_DASIN(r1 / l1);
        PX_D proj1 = (PX_D(1.0) / PX_DTAN(gamma1) + gamma1 + pi / PX_D(2.0)) * r1 * r1;
        PX_D au = PX_D(0.5) * (PX_D(1.0) + PX_DSIN(alpha1));
        PX_D ad = PX_D(0.5) * (PX_D(1.0) - PX_DSIN(alpha1));
        for (int kh = 0; kh < PX_CONE_PARTS; ++kh) {
            PX_D ht = dheight * (PX_D(kh) + PX_D(0.5));
            PX_D dS = d1 * dheight * PX_D(2.0) * (PX_D(1.0) - ht / h1) / h1 * proj1;
            PX_D sv = PX_D(0.0);
            for (int k2 = 0; k2 < n; ++k2) {
                PX_D h2 = px_coneH(cone, k2);
                if (h2 - ht > PX_D(0.0)) {
                    PX_D dh = h2 - ht;
                    PX_D r2t = px_coneR(cone, k2) * dh / h2;
                    PX_D l = dh * tantv;
                    if (l < r2t) l = r2t;
                    PX_D gamma = PX_DASIN(r2t / l);
                    sv += px_coneDensity(cone, k2) * (PX_D(1.0) / PX_DTAN(gamma) + gamma + pi / PX_D(2.0)) * r2t * r2t;
                }
            }
            logWeights[terms] = PX_DLOG(dS) - sv;
            upTerms[terms] = au * PX_CONE_AT(PX_CONE_UP + 3 * k1 + kh);
            downTerms[terms] = ad * PX_CONE_AT(PX_CONE_DOWN + 3 * k1 + kh);
            ++terms;
        }
    }
    PX_D maxLog = logWeights[0];
    for (int k = 1; k < terms; ++k) if (logWeights[k] > maxLog) maxLog = logWeights[k];
    PX_D wSum = PX_D(0.0);
    PX_D euSum = PX_D(0.0);
    PX_D edSum = PX_D(0.0);
    for (int k = 0; k < terms; ++k) {
        PX_D w = PX_DEXP(logWeights[k] - maxLog);
        wSum += w;
        euSum += w * upTerms[k];
        edSum += w * downTerms[k];
    }
    PX_D eu = euSum / wSum;
    PX_D ed = edSum / wSum;
    if (eu + ed > PX_D(1.0)) { PX_D s = eu + ed; eu /= s; ed /= s; }
    PX_D p = PX_D(1.0) - eu - ed;
    if (i0v == PX_D(0.0)) { p = PX_D(0.0); eu = PX_D(0.0); ed = PX_D(0.0); }
    // ws：平地看到锥面的天空遮挡（9 个天顶角节点，_build_hemisphere(9)）。
    PX_D dangle = pi / PX_D(2.0) / PX_D(9.0);
    PX_D num = PX_D(0.0);
    PX_D den = PX_D(0.0);
    for (int i = 0; i < 9; ++i) {
        PX_D angle = (PX_D(i) + PX_D(0.5)) * PX_D(90.0) / PX_D(9.0);
        PX_D tangent = PX_DTAN(angle * (pi / PX_D(180.0)));
        PX_D weight = PX_DSIN(angle * (pi / PX_D(180.0))) * dangle;
        PX_D proj = PX_D(0.0);
        for (int k = 0; k < n; ++k)
            if (px_coneH(cone, k) > PX_D(0.0)) proj += px_mountProjection(px_coneH(cone, k), px_coneR(cone, k), px_coneDensity(cone, k), tangent, true);
        PX_D fv = PX_DEXP(-(proj / (PX_D(1.0) - poccupied)));
        PX_D cw = weight * PX_DCOS(PX_DATAN(tangent));
        num += fv * cw;
        den += cw;
    }
    PX_D ws = (PX_D(1.0) - num / den) * pPlaneV;
    // _terrain_sunlit_shares
    PX_D vx = PX_DSIN(vza * rd) * PX_DCOS(vaa * rd);
    PX_D vy = PX_DSIN(vza * rd) * PX_DSIN(vaa * rd);
    PX_D vz = PX_DCOS(vza * rd);
    PX_D sx = PX_DSIN(sza * rd) * PX_DCOS(saa * rd);
    PX_D sy = PX_DSIN(sza * rd) * PX_DSIN(saa * rd);
    PX_D sz = PX_DCOS(sza * rd);
    int facets = n * PX_CONE_FACETS;
    // A4-1（2026-12-14）：缓坡（β ≤ 7.5°）时 288 个离散方向上地面 / 面元都"看不到"锥面（terrain_cones.cpp 的 groundWeight、
    // facetWeight×recvView 全为 0），原来 gNum / gDen、numerator / denominator、sww / wTotal 为 0/0 → NaN，整个像元权重被下游清零。
    // 缓坡近似平地：受光份额退回平地等价值（法向竖直的面元，太阳在地平线上即受光，与 px_coneLitShare 的判据 n·s > 0 一致）。
    // 只在分母不为正（含 NaN）的分支生效，非缓坡情形逐位不变。
    PX_D flatLit = sz > PX_D(0.0) ? PX_D(1.0) : PX_D(0.0);
    PX_D sww = PX_D(0.0);
    PX_D wTotal = PX_D(0.0);
    for (int k = 0; k < n; ++k) {
        PX_D recv[PX_CONE_FACETS];
        PX_D recvSum = PX_D(0.0);
        for (int f = 0; f < PX_CONE_FACETS; ++f) {
            int index = k * PX_CONE_FACETS + f;
            int nb = PX_CONE_NORMALS + 3 * index;
            recv[f] = PX_CONE_AT(PX_CONE_AREA + index) * PX_DMAX(px_dot3(PX_CONE_AT(nb), PX_CONE_AT(nb + 1), PX_CONE_AT(nb + 2), vx, vy, vz), PX_D(0.0));
            recvSum += recv[f];
        }
        if (recvSum <= PX_D(0.0)) continue;
        PX_D numerator = PX_D(0.0);
        PX_D denominator = PX_D(0.0);
        for (int d = 0; d < PX_CONE_DIRECTIONS; ++d) {
            PX_D weight = PX_D(0.0);
            for (int f = 0; f < PX_CONE_FACETS; ++f) weight += PX_CONE_AT(PX_CONE_RECV + d * PX_CONE_FACET_SLOTS + k * PX_CONE_FACETS + f) * recv[f];
            weight *= PX_CONE_AT(PX_CONE_FACETW + k * PX_CONE_DIRECTIONS + d);
            numerator += weight * px_coneLitShare(cone, d, facets, sx, sy, sz);
            denominator += weight;
        }
        if (denominator > PX_D(0.0)) sww += recvSum * numerator / denominator;
        else sww += recvSum * flatLit;  // A4-1：缓坡回退（见上）
        wTotal += recvSum;
    }
    sww = wTotal > PX_D(0.0) ? sww / wTotal : flatLit;  // A4-1：没有可见面元时回退平地等价值
    PX_D gNum = PX_D(0.0);
    PX_D gDen = PX_D(0.0);
    for (int d = 0; d < PX_CONE_DIRECTIONS; ++d) {
        PX_D gw = PX_CONE_AT(PX_CONE_GROUND + d);
        gNum += gw * px_coneLitShare(cone, d, facets, sx, sy, sz);
        gDen += gw;
    }
    PX_D sws = gDen > PX_D(0.0) ? gNum / gDen : flatLit;  // A4-1：groundWeight 全 0（缓坡）时回退平地等价值
    PX_D a = PX_D(0.0);
    for (int k = 0; k < n; ++k) a += px_mountProjection(px_coneH(cone, k), px_coneR(cone, k), px_coneDensity(cone, k), PX_DTAN(sza * rd), true);
    PX_D mutualShare = a > PX_D(1e-12) ? (PX_D(1.0) - PX_DEXP(-a)) / a : PX_D(1.0);
    t.i0v = i0v;
    t.eu = eu;
    t.ed = ed;
    t.p = p;
    t.ws = ws;
    t.occupied = poccupied;
    t.planeView = pPlaneV;
    t.groundSunlit = pPlaneS / (PX_D(1.0) - poccupied);
    t.sww = sww * mutualShare;
    t.sws = sws * mutualShare;
    return t;
}

// ---------------------------------------------------------------- 每像元的两种冠层：平地（scale 1）与锥面平均（scale cos β̄）
PX_FN PX_D px_coneMeanBeta(PX_CONE_PARAM)
{
    int n = px_coneCount(cone);
    PX_D beta = PX_D(0.0);
    for (int k = 0; k < n; ++k) beta += PX_DATAN(px_coneH(cone, k) / px_coneR(cone, k));
    return beta / PX_D(n);
}

struct PxConePair {
    PxConeCanopy plane;
    PxConeCanopy facet;
    PX_D beta;
};

// 两种冠层只有一个 px_coneCanopyAt 调用点（GPU 核的代码量）。锥群须非平地。
PX_FN PxConePair px_coneCanopyPair(PX_CONE_PARAM, PX_IN(PxConeCanopy) canopy)
{
    PxConePair pair;
    pair.beta = px_coneMeanBeta(cone);
    for (int pass = 0; pass < 2; ++pass) {
        PxConeCanopy c = px_coneCanopyAt(canopy, pass == 0 ? PX_D(1.0) : PX_DCOS(pair.beta));
        if (pass == 0) pair.plane = c;
        else pair.facet = c;
    }
    return pair;
}

// ---------------------------------------------------------------- 一个部分（平地或锥面面元）的四组分比例与各发射率的热红外散射
struct PxConeEval {
    PxFour p;
    PxFour sc[2];
};

// 针对一组局地角度预计算冠层比例及方向散射所需的分量。
PX_FN PxConeEval px_coneEvaluate(PX_IN(PxConeCanopy) c, PX_D v, PX_D a, PX_D s, PX_D sa, PX_D ra, int passes, PX_IN_ARR(PX_D) Em[2],
                                 PX_IN_ARR(PX_D) Es[2])
{
    PxConeEval e;
    e.p = px_coneFractions(c, v, a, s, sa, ra);
    for (int k = 0; k < 2; ++k) {
        e.sc[k].soilSun = PX_D(0.0);
        e.sc[k].soilShade = PX_D(0.0);
        e.sc[k].leafSun = PX_D(0.0);
        e.sc[k].leafShade = PX_D(0.0);
    }
    for (int k = 0; k < passes; ++k) e.sc[k] = px_coneScatter(c, Em[k], Es[k], v, a, s, sa, ra);
    return e;
}

// ---------------------------------------------------------------- TerrainForest 的直接项（一次几何遍历：热红外 passes 组发射率 + 光学几何收集）
#define PX_CONE_MAX_PARTS (PX_CONE_FACET_SLOTS + 1)
struct PxConePart {
    PX_D litWeight;
    PX_D weight;
    bool facet;
    PX_D vza;
    PX_D sza;
    PX_D va;
    PX_D sa;
    PX_D ra;
};

struct PxConeDirect {
    PX_D w[2][4];
    PX_D leafViewGround;
    PX_D leafViewFacet;
    PX_D first[3];
    PxConePart parts[PX_CONE_MAX_PARTS];
    int partCount;
};

// plane 为 px_coneCanopyAt(canopy, 1)。passes 组发射率 (Em[k], Es[k]) 各得一组直接项权重 w[k]；optical 为真时同时收集
// 一次散射系数与各部分的权重 / 局地角（与 terrain_cones.cpp directEmissivity 逐位相同）。
PX_FN PxConeDirect px_coneDirect(PX_CONE_PARAM, PX_IN(PxConeCanopy) canopy, PX_IN(PxConeCanopy) plane, int passes,
                                 PX_IN_ARR(PX_D) Es[2], PX_IN_ARR(PX_D) Em[2], PX_D vza, PX_D vaa, PX_D sza, PX_D saa, bool optical)
{
    PxConeDirect res;
    for (int k = 0; k < 3; ++k) res.first[k] = PX_D(0.0);
    res.partCount = 0;
    int n = px_coneCount(cone);
    PX_D pi = PX_D(PX_PI);
    PX_D raa = PX_DABS(vaa - saa);
    if (raa > PX_D(180.0)) raa = PX_D(360.0) - raa;
    PX_D rd = pi / PX_D(180.0);
    PX_D ui = PX_DCOS(sza * rd);
    PX_D up = PX_DCOS(raa * rd);
    PX_D tantv = PX_DTAN(vza * rd);
    PX_D tants = PX_DTAN(sza * rd);
    // 平地
    PX_D projv = PX_D(0.0);
    PX_D projs = PX_D(0.0);
    PX_D poccupied = PX_D(0.0);
    for (int k = 0; k < n; ++k) {
        PX_D r = px_coneR(cone, k);
        PX_D dens = px_coneDensity(cone, k);
        poccupied += dens * pi * r * r;
        PX_D dh = px_coneH(cone, k);
        PX_D l = dh * tantv;
        if (l < r) l = r;
        PX_D gamma = PX_DASIN(r / l);
        if (dh > PX_D(0.0) || l > r) projv += dens * (PX_D(1.0) / PX_DTAN(gamma) + gamma - pi / PX_D(2.0)) * r * r;
        l = dh * tants;
        if (l < r) l = r;
        gamma = PX_DASIN(r / l);
        if (dh > PX_D(0.0) || l > r) projs += dens * (PX_D(1.0) / PX_DTAN(gamma) + gamma - pi / PX_D(2.0)) * r * r;
    }
    projv /= PX_D(1.0) - poccupied;
    projs /= PX_D(1.0) - poccupied;
    PX_D overlapping = px_projectionOverlap(tantv, tants, up);
    PX_D projvs = projv + projs * overlapping;
    PX_D pPlaneV = PX_DEXP(-projv) * (PX_D(1.0) - poccupied);
    PX_D pPlaneVSunlit = PX_DEXP(-projvs) * (PX_D(1.0) - poccupied);
    PX_D pPlaneVShaded = pPlaneV - pPlaneVSunlit;
    PX_D rowAz = canopy.structure.rowAzimuth;
    bool row = canopy.structure.kind == 1;
    // _forest_proportions / _canopy_azimuths：垄行用绝对方位，其余用相对方位与 0。
    PxConeEval pe = px_coneEvaluate(plane, vza, row ? vaa : raa, sza, row ? saa : PX_D(0.0), rowAz, passes, Em, Es);
    PxFour pf = pe.p;
    res.leafViewGround = pf.leafSun + pf.leafShade;
    PX_D vegSun = pPlaneVSunlit * pf.leafSun;
    PX_D vegShade = pPlaneVSunlit * pf.leafShade + pPlaneVShaded * (pf.leafSun + pf.leafShade);
    PX_D soilSun = pPlaneVSunlit * pf.soilSun;
    PX_D soilShade = pPlaneVSunlit * pf.soilShade + pPlaneVShaded * (pf.soilSun + pf.soilShade);
    PX_D opticalSlope[3];
    for (int k = 0; k < 3; ++k) opticalSlope[k] = PX_D(0.0);
    if (optical) {
        PxSpherical c = px_sphericalCoefficients(sza, vza, raa);
        res.first[0] = c.sob / c.ko * vegSun;
        res.first[1] = c.sof / c.ko * vegSun;
        res.first[2] = soilSun;
        res.parts[0].litWeight = pPlaneVSunlit;
        res.parts[0].weight = pPlaneV;
        res.parts[0].facet = false;
        res.parts[0].vza = vza;
        res.parts[0].sza = sza;
        res.parts[0].va = vaa;
        res.parts[0].sa = saa;
        res.parts[0].ra = rowAz;
        res.partCount = 1;
    }
    PX_D scatSun[2];
    PX_D scatShade[2];
    PX_D scatSoilSun[2];
    PX_D scatSoilShade[2];
    for (int k = 0; k < 2; ++k) {
        PxFour scat = pe.sc[k];
        scatSun[k] = pPlaneVSunlit * scat.leafSun;
        scatShade[k] = pPlaneVSunlit * scat.leafShade + pPlaneVShaded * (scat.leafSun + scat.leafShade);
        scatSoilSun[k] = pPlaneVSunlit * scat.soilSun;
        scatSoilShade[k] = pPlaneVSunlit * scat.soilShade + pPlaneVShaded * (scat.soilSun + scat.soilShade);
    }
    // 锥面
    PX_D pMountV = PX_D(0.0);
    PX_D pMountVSunlit = PX_D(0.0);
    PX_D pMountVeg = PX_D(0.0);
    PX_D pMountSoil = PX_D(0.0);
    PX_D pMountVegSunlit = PX_D(0.0);
    PX_D pMountSoilSunlit = PX_D(0.0);
    PX_D pMountScat[2];
    PX_D pMountScatSunlit[2];
    PX_D pMountScatSoil[2];
    PX_D pMountScatSoilSunlit[2];
    for (int k = 0; k < 2; ++k) {
        pMountScat[k] = PX_D(0.0);
        pMountScatSunlit[k] = PX_D(0.0);
        pMountScatSoil[k] = PX_D(0.0);
        pMountScatSoilSunlit[k] = PX_D(0.0);
    }
    PX_D gapShift = PX_D(0.0);
    PX_D vx = PX_DSIN(vza * rd) * PX_DCOS(vaa * rd);
    PX_D vy = PX_DSIN(vza * rd) * PX_DSIN(vaa * rd);
    PX_D vz = PX_DCOS(vza * rd);
    PX_D sx = PX_DSIN(sza * rd) * PX_DCOS(saa * rd);
    PX_D sy = PX_DSIN(sza * rd) * PX_DSIN(saa * rd);
    PX_D sz = PX_DCOS(sza * rd);
    for (int k1 = 0; k1 < n; ++k1) {
        PX_D radius1 = px_coneR(cone, k1);
        PX_D height1 = px_coneH(cone, k1);
        PX_D density1 = px_coneDensity(cone, k1);
        PX_D dheight = height1 / PX_D(PX_CONE_PARTS);
        projv = PX_D(0.0);
        projs = PX_D(0.0);
        PX_D alpha1 = PX_DATAN(radius1 / height1);
        PX_D l1v = height1 * tantv;
        if (l1v < radius1) l1v = radius1;
        PX_D gamma1v = PX_DASIN(radius1 / l1v);
        PX_D weight = PX_D(0.0);
        for (int kh = 0; kh < PX_CONE_PARTS; ++kh) {
            PX_D heightTemp = dheight * (PX_D(kh) + PX_D(0.5));
            PX_D r1 = (PX_D(1.0) - heightTemp / height1) * radius1;
            PX_D w = r1 * pi * dheight + r1 * PX_D(2.0) + dheight;
            PX_D sumV = PX_D(0.0);
            PX_D sumS = PX_D(0.0);
            for (int k2 = 0; k2 < n; ++k2) {
                PX_D r2 = px_coneR(cone, k2);
                PX_D d2 = px_coneDensity(cone, k2);
                PX_D dh = px_coneH(cone, k2) - heightTemp;
                PX_D l = dh * tantv;
                if (l < r2) l = r2;
                PX_D gamma = PX_DASIN(r2 / l);
                PX_D proj = d2 * (PX_D(1.0) / PX_DTAN(gamma) + gamma - pi / PX_D(2.0)) * r2 * r2;
                if (dh < PX_D(0.0) || l <= r2) proj = PX_D(0.0);
                sumV += proj;
                l = dh * tants;
                if (l < r2) l = r2;
                gamma = PX_DASIN(r2 / l);
                proj = d2 * (PX_D(1.0) / PX_DTAN(gamma) + gamma - pi / PX_D(2.0)) * r2 * r2;
                if (dh < PX_D(0.0) || l <= r2) proj = PX_D(0.0);
                sumS += proj;
            }
            projv += sumV * w;
            projs += sumS * w;
            weight += w;
        }
        projv = projv / PX_D(PX_CONE_PARTS) / weight / (PX_D(1.0) - poccupied);
        projs = projs / PX_D(PX_CONE_PARTS) / weight / (PX_D(1.0) - poccupied);
        overlapping = px_projectionOverlap(tantv, tants, up);
        projvs = projv + projs * overlapping;
        if (k1 == 0 || projv < gapShift) {
            PX_D rescale = k1 == 0 ? PX_D(1.0) : PX_DEXP(projv - gapShift);
            pMountV *= rescale; pMountVSunlit *= rescale;
            pMountVeg *= rescale; pMountSoil *= rescale;
            pMountVegSunlit *= rescale; pMountSoilSunlit *= rescale;
            for (int k = 0; k < 2; ++k) {
                pMountScat[k] *= rescale; pMountScatSunlit[k] *= rescale;
                pMountScatSoil[k] *= rescale; pMountScatSoilSunlit[k] *= rescale;
            }
            if (optical) {
                for (int k = 0; k < 3; ++k) opticalSlope[k] *= rescale;
                for (int part = 0; part < res.partCount; ++part)
                    if (res.parts[part].facet) { res.parts[part].litWeight *= rescale; res.parts[part].weight *= rescale; }
            }
            gapShift = projv;
        }
        PX_D gapvMount = PX_DEXP(-(projv - gapShift));
        PX_D pMountVTemp;
        if (l1v <= radius1) pMountVTemp = density1 * gapvMount * (pi * radius1 * radius1);
        else pMountVTemp = density1 * gapvMount * ((PX_D(1.0) / PX_DTAN(gamma1v) + gamma1v + pi / PX_D(2.0)) * radius1 * radius1);
        PX_D mutual = PX_DEXP(-projs * overlapping);
        PX_D beta1 = pi / PX_D(2.0) - alpha1;
        PX_D litNum = PX_D(0.0);
        PX_D litDen = PX_D(0.0);
        for (int f = 0; f < PX_CONE_FACETS; ++f) {
            PX_D az = PX_D(f) * PX_D(2.0) * pi / PX_D(PX_CONE_FACETS);
            PX_D nx = PX_DSIN(beta1) * PX_DCOS(az);
            PX_D ny = PX_DSIN(beta1) * PX_DSIN(az);
            PX_D nz = PX_DCOS(beta1);
            PX_D w = PX_DMAX(px_dot3(nx, ny, nz, vx, vy, vz), PX_D(0.0));
            litNum += w * (px_dot3(nx, ny, nz, sx, sy, sz) > PX_D(0.0) ? PX_D(1.0) : PX_D(0.0));
            litDen += w;
        }
        pMountV += pMountVTemp;
        pMountVSunlit += pMountVTemp * mutual * (litNum / litDen);
        // 面元：可见面元的 cos 之和（权重 = cos / Σcos）。
        PX_D cosSum = PX_D(0.0);
        for (int f = 0; f < PX_CONE_FACETS; ++f) {
            PX_D phi = PX_D(f) * (PX_D(2.0) * pi / PX_D(PX_CONE_FACETS));
            PX_D cosang = px_dot3(PX_DSIN(beta1) * PX_DCOS(phi), PX_DSIN(beta1) * PX_DSIN(phi), PX_DCOS(beta1), vx, vy, vz);
            if (!(cosang > PX_D(1e-9))) continue;
            cosSum += cosang;
        }
        PX_D cosBeta = PX_DCOS(beta1);
        PxConeCanopy facetCanopy = px_coneCanopyAt(canopy, cosBeta);
        PX_D pcom[4];
        for (int k = 0; k < 4; ++k) pcom[k] = PX_D(0.0);
        PX_D scatVeg[2];
        PX_D scatVegSun[2];
        PX_D scatSoil[2];
        PX_D scatSoilSunAcc[2];
        for (int k = 0; k < 2; ++k) { scatVeg[k] = PX_D(0.0); scatVegSun[k] = PX_D(0.0); scatSoil[k] = PX_D(0.0); scatSoilSunAcc[k] = PX_D(0.0); }
        for (int f = 0; f < PX_CONE_FACETS; ++f) {
            PX_D phi = PX_D(f) * (PX_D(2.0) * pi / PX_D(PX_CONE_FACETS));
            PX_D nx = PX_DSIN(beta1) * PX_DCOS(phi);
            PX_D ny = PX_DSIN(beta1) * PX_DSIN(phi);
            PX_D nz = PX_DCOS(beta1);
            PX_D cosang = px_dot3(nx, ny, nz, vx, vy, vz);
            PX_D coss = px_dot3(nx, ny, nz, sx, sy, sz);
            if (!(cosang > PX_D(1e-9))) continue;
            PX_D vtx = vx - cosang * nx;
            PX_D vty = vy - cosang * ny;
            PX_D vtz = vz - cosang * nz;
            PX_D stx = sx - coss * nx;
            PX_D sty = sy - coss * ny;
            PX_D stz = sz - coss * nz;
            PX_D cosRaa = px_dot3(vtx, vty, vtz, stx, sty, stz) /
                          PX_DMAX(PX_DSQRT(px_dot3(vtx, vty, vtz, vtx, vty, vtz)) * PX_DSQRT(px_dot3(stx, sty, stz, stx, sty, stz)), PX_D(1e-12));
            PX_D vzaLoc = PX_DMIN(PX_DACOS(PX_DCLAMP(cosang, PX_D(-1.0), PX_D(1.0))) / rd, PX_D(89.999));
            PX_D szaLoc = PX_DMIN(PX_DACOS(PX_DCLAMP(coss, PX_D(-1.0), PX_D(1.0))) / rd, PX_D(89.0));
            PX_D raaLoc = PX_DACOS(PX_DCLAMP(cosRaa, PX_D(-1.0), PX_D(1.0))) / rd;
            bool lit = coss > PX_D(0.0);
            PX_D va = raaLoc;
            PX_D sa = PX_D(0.0);
            PX_D ra = rowAz;
            if (row) {
                PX_D t1x = PX_DCOS(beta1) * PX_DCOS(phi);
                PX_D t1y = PX_DCOS(beta1) * PX_DSIN(phi);
                PX_D t1z = -PX_DSIN(beta1);
                PX_D t2x = -PX_DSIN(phi);
                PX_D t2y = PX_DCOS(phi);
                PX_D t2z = PX_D(0.0);
                PX_D rzen = pi / PX_D(2.0);
                PX_D rdx = PX_DSIN(rzen) * PX_DCOS(rowAz * rd);
                PX_D rdy = PX_DSIN(rzen) * PX_DSIN(rowAz * rd);
                PX_D rdz = PX_DCOS(rzen);
                PX_D rn = px_dot3(nx, ny, nz, rdx, rdy, rdz);
                PX_D rtx = rdx - rn * nx;
                PX_D rty = rdy - rn * ny;
                PX_D rtz = rdz - rn * nz;
                for (int which = 0; which < 3; ++which) {
                    PX_D wx = which == 0 ? vtx : (which == 1 ? stx : rtx);
                    PX_D wy = which == 0 ? vty : (which == 1 ? sty : rty);
                    PX_D wz = which == 0 ? vtz : (which == 1 ? stz : rtz);
                    PX_D angle = PX_DATAN2(px_dot3(wx, wy, wz, t2x, t2y, t2z), px_dot3(wx, wy, wz, t1x, t1y, t1z)) * PX_D(180.0) / pi;
                    PX_D m = PX_DFMOD(angle, PX_D(360.0));
                    if (m < PX_D(0.0)) m += PX_D(360.0);
                    if (which == 0) va = m;
                    else if (which == 1) sa = m;
                    else ra = m;
                }
            }
            PX_D gw = cosang / cosSum;
            PxConeEval fe = px_coneEvaluate(facetCanopy, vzaLoc, va, szaLoc, sa, ra, passes, Em, Es);
            PxFour p = fe.p;
            if (!lit) {
                p.soilShade += p.soilSun;
                p.leafShade += p.leafSun;
                p.soilSun = PX_D(0.0);
                p.leafSun = PX_D(0.0);
            }
            pcom[0] += p.soilSun * gw;
            pcom[1] += p.soilShade * gw;
            pcom[2] += p.leafSun * gw;
            pcom[3] += p.leafShade * gw;
            if (optical) {
                PX_D incident = PX_DMAX(coss, PX_D(0.0)) / ui;
                PxSpherical c = px_sphericalCoefficients(szaLoc, vzaLoc, raaLoc);
                opticalSlope[0] += pMountVTemp * mutual * gw * incident * p.leafSun * c.sob / c.ko;
                opticalSlope[1] += pMountVTemp * mutual * gw * incident * p.leafSun * c.sof / c.ko;
                opticalSlope[2] += pMountVTemp * mutual * gw * incident * p.soilSun;
                if (res.partCount < PX_CONE_MAX_PARTS) {
                    int at = res.partCount;
                    res.parts[at].litWeight = pMountVTemp * mutual * gw * (lit ? PX_D(1.0) : PX_D(0.0)) * incident;
                    res.parts[at].weight = pMountVTemp * gw;
                    res.parts[at].facet = true;
                    res.parts[at].vza = vzaLoc;
                    res.parts[at].sza = szaLoc;
                    res.parts[at].va = va;
                    res.parts[at].sa = sa;
                    res.parts[at].ra = ra;
                    res.partCount = at + 1;
                }
            }
            for (int k = 0; k < passes; ++k) {
                PxFour sc = fe.sc[k];
                scatVeg[k] += (sc.leafSun + sc.leafShade) * gw;
                scatVegSun[k] += sc.leafSun * (lit ? PX_D(1.0) : PX_D(0.0)) * gw;
                scatSoil[k] += (sc.soilSun + sc.soilShade) * gw;
                scatSoilSunAcc[k] += sc.soilSun * (lit ? PX_D(1.0) : PX_D(0.0)) * gw;
            }
        }
        pMountVeg += pMountVTemp * (pcom[2] + pcom[3]);
        pMountSoil += pMountVTemp * (pcom[0] + pcom[1]);
        pMountSoilSunlit += pMountVTemp * mutual * pcom[0];
        pMountVegSunlit += pMountVTemp * mutual * pcom[2];
        for (int k = 0; k < 2; ++k) {
            pMountScat[k] += pMountVTemp * scatVeg[k];
            pMountScatSunlit[k] += pMountVTemp * mutual * scatVegSun[k];
            pMountScatSoil[k] += pMountVTemp * scatSoil[k];
            pMountScatSoilSunlit[k] += pMountVTemp * mutual * scatSoilSunAcc[k];
        }
    }
    PX_D pMountVNew = PX_D(1.0) - pPlaneV;
    PX_D temp = pMountVNew / pMountV;
    PX_D mVegSun = pMountVegSunlit * temp;
    PX_D mVegShade = pMountVeg * temp - mVegSun;
    PX_D mSoilSun = pMountSoilSunlit * temp;
    PX_D mSoilShade = pMountSoil * temp - mSoilSun;
    res.leafViewFacet = pMountVeg / (pMountVeg + pMountSoil);
    if (optical) {
        for (int k = 0; k < 3; ++k) res.first[k] += temp * opticalSlope[k];
        for (int part = 0; part < res.partCount; ++part)
            if (res.parts[part].facet) { res.parts[part].litWeight *= temp; res.parts[part].weight *= temp; }
    }
    for (int k = 0; k < 2; ++k) {
        PX_D mScatSun = pMountScatSunlit[k] * temp;
        PX_D mScatShade = pMountScat[k] * temp - mScatSun;
        PX_D mScatSoilSun = pMountScatSoilSunlit[k] * temp;
        PX_D mScatSoilShade = pMountScatSoil[k] * temp - mScatSoilSun;
        res.w[k][0] = (soilSun + mSoilSun) * Es[k] + scatSoilSun[k] + mScatSoilSun;
        res.w[k][1] = (soilShade + mSoilShade) * Es[k] + scatSoilShade[k] + mScatSoilShade;
        res.w[k][2] = (vegSun + mVegSun) * Em[k] + scatSun[k] + mScatSun;
        res.w[k][3] = (vegShade + mVegShade) * Em[k] + scatShade[k] + mScatShade;
    }
    return res;
}

// ---------------------------------------------------------------- 热红外的半球项（与发射率无关，每像元一次）
struct PxConeHemi {
    PX_D Gg;
    PX_D sigS;
    PX_D sigL;
    PX_D Gf;
};

// 按锥面与平地冠层组合计算半球平均贡献。
PX_FN PxConeHemi px_coneHemispherical(PX_IN(PxConePair) pair, PX_IN(PxConeCanopy) canopy, PX_D sza, PX_D saa)
{
    bool row = canopy.structure.kind == 1;
    PX_D rowAz = canopy.structure.rowAzimuth;
    PX_D gap[2];
    PX_D soilLit[2];
    PX_D leafLit[2];
    for (int which = 0; which < 2; ++which) {
        PxConeCanopy cc;
        if (which == 0) cc = pair.plane;
        else cc = pair.facet;
        PX_D g = PX_D(0.0);
        PX_D s0 = PX_D(0.0);
        PX_D s1 = PX_D(0.0);
        PX_D l0 = PX_D(0.0);
        PX_D l1 = PX_D(0.0);
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 6; ++j) {
                PX_D rel = j == 0 ? PX_D(0.0) : (j == 1 || j == 5 ? PX_D(60.0) : (j == 2 || j == 4 ? PX_D(120.0) : PX_D(180.0)));
                PX_D wt = PX_GAUSS4_WEIGHT_AT(i) * PX_GAUSS4_NODE_AT(i) / PX_D(6.0) * PX_D(2.0);
                PX_D zen = PX_DACOS(PX_GAUSS4_NODE_AT(i)) * PX_D(180.0) / PX_D(PX_PI);
                PX_D szc = PX_DMIN(sza, PX_D(89.0));
                PxFour p = px_coneFractions(cc, zen, row ? saa + rel : rel, szc, row ? saa : PX_D(0.0), rowAz);
                g += wt * (p.soilSun + p.soilShade);
                s0 += wt * p.soilSun;
                s1 += wt * (p.soilSun + p.soilShade);
                l0 += wt * p.leafSun;
                l1 += wt * (p.leafSun + p.leafShade);
            }
        gap[which] = g;
        soilLit[which] = s0 / PX_DMAX(s1, PX_D(1e-12));
        leafLit[which] = l0 / PX_DMAX(l1, PX_D(1e-12));
    }
    PxConeHemi h;
    h.Gg = gap[0];
    h.sigS = soilLit[0];
    h.sigL = leafLit[0];
    h.Gf = gap[1];
    return h;
}

// 第 k 组发射率的四组分有效发射率（直接项 + 地形交换散射，能量预算截断；terrain_forest）。
PX_FN PxFour px_coneThermalFinish(PX_IN(PxConeDirect) direct, int k, PX_IN(PxConeTerms) t, PX_IN(PxConeHemi) h, PX_D Em, PX_D Es)
{
    PX_D rhoF = direct.leafViewFacet * (PX_D(1.0) - Em) + (PX_D(1.0) - direct.leafViewFacet) * (PX_D(1.0) - Es);
    PX_D rhoG = direct.leafViewGround * (PX_D(1.0) - Em) + (PX_D(1.0) - direct.leafViewGround) * (PX_D(1.0) - Es);
    PX_D xff = t.p * t.i0v * rhoF;
    PX_D xfg = t.ws * rhoG;
    PX_D xgf = t.ed * t.i0v * rhoF;
    PX_D litF = xff * t.sww + xfg * t.sws;
    PX_D litG = xgf * t.groundSunlit;
    PX_D soilAll = Es * (h.Gf * (xff + xfg) + h.Gg * xgf);
    PX_D soilSun = Es * h.sigS * (h.Gf * litF + h.Gg * litG);
    PX_D leafAll = Em * ((PX_D(1.0) - h.Gf) * (xff + xfg) + (PX_D(1.0) - h.Gg) * xgf);
    PX_D leafSun = Em * h.sigL * ((PX_D(1.0) - h.Gf) * litF + (PX_D(1.0) - h.Gg) * litG);
    PX_D scatter[4];
    scatter[0] = soilSun;
    scatter[1] = soilAll - soilSun;
    scatter[2] = leafSun;
    scatter[3] = leafAll - leafSun;
    PX_D directSum = direct.w[k][0] + direct.w[k][1] + direct.w[k][2] + direct.w[k][3];
    PX_D budget = PX_DMAX(PX_D(0.0), PX_D(1.0) - directSum);
    PX_D scatterSum = scatter[0] + scatter[1] + scatter[2] + scatter[3];
    if (scatterSum > budget)
        for (int m = 0; m < 4; ++m) scatter[m] *= budget / scatterSum;
    PxFour result;
    result.soilSun = direct.w[k][0] + scatter[0];
    result.soilShade = direct.w[k][1] + scatter[1];
    result.leafSun = direct.w[k][2] + scatter[2];
    result.leafShade = direct.w[k][3] + scatter[3];
    return result;
}

// ---------------------------------------------------------------- 光学：每像元准备 + 每波段求值（optical_terrain_standard）
struct PxConeOptics {
    PX_D beam;
    PX_D f;
    PX_D skyGround;
    PX_D sza;
    PX_D saa;
    PX_D litIncident[PX_CONE_FACETS];  // 被照亮的锥面方位：入射比、局地太阳天顶角（≤ 89°）、局地方位
    PX_D litZenith[PX_CONE_FACETS];
    PX_D litAzimuth[PX_CONE_FACETS];
    int litFacets;
};

// 预存直散份额和地形几何项，供多波段共用。
PX_FN PxConeOptics px_conePrepareOptics(PX_IN(PxConePair) pair, PX_IN(PxConeTerms) terms, PX_D sza, PX_D saa, PX_D diffuse, bool sunlit)
{
    PxConeOptics o;
    o.beam = sunlit ? PX_D(1.0) - diffuse : PX_D(0.0);
    o.f = diffuse;
    o.skyGround = terms.planeView > PX_D(0.0) ? PX_D(1.0) - terms.ws / terms.planeView : PX_D(0.0);
    o.sza = sza;
    o.saa = saa;
    o.litFacets = 0;
    PX_D slope = pair.beta * PX_D(180.0) / PX_D(PX_PI);
    for (int k = 0; k < PX_CONE_FACETS; ++k) {
        PX_D aspect = PX_D(k) * PX_D(360.0) / PX_D(PX_CONE_FACETS);
        PxSlopeDirection local = px_slopeDirection(sza, saa, slope, aspect);
        o.litIncident[k] = PX_D(0.0);
        o.litZenith[k] = PX_D(0.0);
        o.litAzimuth[k] = PX_D(0.0);
        if (!local.facing) continue;
        o.litIncident[o.litFacets] = PX_DCOS(local.zenith * PX_DEG) / PX_DCOS(sza * PX_DEG);
        o.litZenith[o.litFacets] = PX_DMIN(local.zenith, PX_D(89.0));
        o.litAzimuth[o.litFacets] = local.azimuth;
        ++o.litFacets;
    }
    return o;
}

// 把预计算几何与当前波段的叶片反射、透射及土壤反射合成为方向反射率。
PX_FN PX_D px_coneOpticalBand(PX_IN(PxConeOptics) o, PX_IN(PxConePair) pair, PX_IN(PxConeDirect) geometry, PX_IN(PxConeTerms) terms,
                              PX_D rowAz, PX_D rho, PX_D tau, PX_D soil)
{
    PX_D first = geometry.first[0] * rho + geometry.first[1] * tau + geometry.first[2] * soil;
    PX_D canopyTerm = PX_D(0.0);
    for (int part = 0; part < geometry.partCount; ++part) {
        PxConePart pt = geometry.parts[part];
        PxConeCanopy c;
        if (pt.facet) c = pair.facet;
        else c = pair.plane;
        if (o.beam != PX_D(0.0) && pt.litWeight > PX_D(0.0))
            canopyTerm += o.beam * pt.litWeight * px_coneBeamMultiple(c, rho, tau, soil, pt.vza, pt.va, pt.sza, pt.sa, pt.ra);
        if (o.f != PX_D(0.0) && pt.weight > PX_D(0.0))
            canopyTerm += o.f * pt.weight * (pt.facet ? terms.eu : o.skyGround) * px_coneSkyMultiple(c, rho, tau, soil, pt.vza, pt.va, pt.ra);
    }
    // _facet_sources：照亮的面元的平均光束反照率（未做方位旋转的垄行走向）与天空反照率；最后一次循环是平地的光束反照率。
    PX_D facetBeam = PX_D(0.0);
    PX_D groundBeam = PX_D(0.0);
    for (int k = 0; k <= o.litFacets; ++k) {
        bool ground = k == o.litFacets;
        PxConeCanopy c;
        if (ground) c = pair.plane;
        else c = pair.facet;
        PX_D albedo = px_coneBeamAlbedo(c, rho, tau, soil, ground ? PX_DMIN(o.sza, PX_D(89.0)) : o.litZenith[k],
                                        ground ? o.saa : o.litAzimuth[k], rowAz);
        if (ground) groundBeam = albedo;
        else facetBeam += o.litIncident[k] * albedo;
    }
    facetBeam = o.litFacets != 0 ? facetBeam / PX_D(o.litFacets) : PX_D(0.0);
    PX_D skyAlbedos[2];
    for (int which = 0; which < 2; ++which) {
        PxConeCanopy c;
        if (which == 0) c = pair.facet;
        else c = pair.plane;
        skyAlbedos[which] = px_coneSkyAlbedo(c, rho, tau, soil, rowAz);
    }
    PX_D facetAlbedo = skyAlbedos[0];
    PX_D groundAlbedo = skyAlbedos[1];
    PX_D xff = terms.p * terms.i0v * facetAlbedo;
    PX_D xfg = terms.ws * groundAlbedo;
    PX_D xgf = terms.ed * terms.i0v * facetAlbedo;
    PX_D terrainTerm = o.beam * ((xff * terms.sww + xfg * terms.sws) * facetBeam + xgf * terms.groundSunlit * groundBeam);
    terrainTerm += o.f * ((xff + xfg) * terms.eu * facetAlbedo + xgf * o.skyGround * groundAlbedo);
    return o.beam * first + canopyTerm + terrainTerm;
}

// ---------------------------------------------------------------- 原接口（逐位对照用；GPU 核直接用上面的分段）
// 四组分有效发射率（黑天空，terrain_forest）。
PX_FN PxFour px_coneThermalWeights(PX_CONE_PARAM, PX_IN(PxConeCanopy) canopy, PX_D Em, PX_D Es, PX_D vza, PX_D vaa, PX_D sza, PX_D saa)
{
    PX_D view = PX_DMIN(PX_DMAX(PX_DABS(vza), PX_D(1.0e-3)), PX_D(89.999));
    PX_D viewAzimuth = PX_DABS(vza) <= PX_D(1.0e-8) ? saa : vaa;
    PX_D rowAz = canopy.structure.rowAzimuth;
    if (px_coneFlat(cone)) {
        PxConeCanopy plane = px_coneCanopyAt(canopy, PX_D(1.0));
        PxFour f = px_coneFractions(plane, view, viewAzimuth, sza, saa, rowAz);
        PxFour sc = px_coneScatter(plane, Em, Es, view, viewAzimuth, sza, saa, rowAz);
        PxFour result;
        result.soilSun = f.soilSun * Es + sc.soilSun;
        result.soilShade = f.soilShade * Es + sc.soilShade;
        result.leafSun = f.leafSun * Em + sc.leafSun;
        result.leafShade = f.leafShade * Em + sc.leafShade;
        return result;
    }
    PxConePair pair = px_coneCanopyPair(cone, canopy);
    PX_D EsA[2];
    PX_D EmA[2];
    EsA[0] = Es;
    EsA[1] = Es;
    EmA[0] = Em;
    EmA[1] = Em;
    PxConeDirect direct = px_coneDirect(cone, canopy, pair.plane, 1, EsA, EmA, view, viewAzimuth, sza, saa, false);
    PxConeTerms t = px_coneScatterTerms(cone, view, viewAzimuth, sza, saa);
    PxConeHemi h = px_coneHemispherical(pair, canopy, sza, saa);
    return px_coneThermalFinish(direct, 0, t, h, Em, Es);
}

// 方向反射率（水平面辐照为参照）。
PX_FN PX_D px_coneReflectance(PX_CONE_PARAM, PX_IN(PxConeCanopy) canopy, PX_D rho, PX_D tau, PX_D soil, PX_D vza, PX_D vaa, PX_D sza,
                              PX_D saa, PX_D diffuse, bool sunlit)
{
    if (px_coneFlat(cone)) {
        PxConeCanopy plane = px_coneCanopyAt(canopy, PX_D(1.0));
        return px_structuredReflectance(canopy.structure, plane.nodes, canopy.lai, canopy.hotspot, rho, tau, soil, vza, vaa, sza, saa,
                                        diffuse, sunlit);
    }
    PX_D view = PX_DMIN(PX_DMAX(PX_DABS(vza), PX_D(1.0e-3)), PX_D(89.999));
    PX_D viewAzimuth = PX_DABS(vza) <= PX_D(1.0e-8) ? saa : vaa;
    PxConePair pair = px_coneCanopyPair(cone, canopy);
    PX_D ones[2];
    ones[0] = PX_D(1.0);
    ones[1] = PX_D(1.0);
    PxConeDirect geometry = px_coneDirect(cone, canopy, pair.plane, 0, ones, ones, view, viewAzimuth, sza, saa, true);
    PxConeTerms terms = px_coneScatterTerms(cone, view, viewAzimuth, sza, saa);
    PxConeOptics o = px_conePrepareOptics(pair, terms, sza, saa, diffuse, sunlit);
    return px_coneOpticalBand(o, pair, geometry, terms, canopy.structure.rowAzimuth, rho, tau, soil);
}

#endif