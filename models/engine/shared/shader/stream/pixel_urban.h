// ==========================================================================
// 文件：pixel_urban.h
// 功能：像元引擎城市像元（建筑 + 街道 + 墙面 + 屋顶，可带街道植被）的光学方向反射率与热红外 8 组分有效发射率——
//   GLSL 4.50 / C++17 单源核（2026-12-11，像元引擎完整 GPU 版本）。C++ 端由 physics/pixel_kernels.h 在 pxd（double）里包含，
//   原实现 physics/urban.cpp 与它逐位相同（tests/stream/pixel_kernel_check.cpp 守住）；GLSL 端由 pixel_imaging.comp 包含（float）。
//   须先包含 pixel_canopy.h、pixel_structured.h。只有 double / float 实例化（城市不做自动微分）。
// 主要模块（与 TiRT urban / urban_veg / urban_radiosity / optical_urban / optical_urban_layer 逐函数对应）：
//   1. 工具：px_fold、px_urbanOverlap、px_solveDense（≤ 5 阶、≤ 8 列）
//   2. 街道植被适配：PxUrbanCanopy、px_urbanCanopyParts / Scatter / Brf、节点系统与全阶逃逸反照率
//   3. 几何：px_obstruction、px_jointObstruction、px_urbanDirect（一次项）、px_urbanWallExchange（街道—墙面视角因子）
//   4. px_urbanThermalWeights（8 组分有效发射率）、px_urbanReflectance（方向反射率）、px_urbanThermalPixel（观测合成）
// 约定：角度为度；建筑朝向 = 长边法向方位；8 组分顺序 [墙光照, 墙阴影, 街道光照, 街道阴影, 屋顶光照, 屋顶阴影, 叶片光照, 叶片阴影]；
//   产品温度顺序 [屋顶光照, 屋顶阴影, 墙光照, 墙阴影, 街道光照, 街道阴影, 叶片光照, 叶片阴影]（urban_scene.h urbanWeightIndex）。
// ==========================================================================
#ifndef PIXEL_URBAN_H
#define PIXEL_URBAN_H

#ifndef __cplusplus
// 单位区间 20 点 Gauss-Legendre（urban.cpp unitGauss：节点升序，权重 1/((1−x²)P'²)）。
const float PX_GAUSS20_NODE[20] = float[20](0.00343570041, 0.0180140364, 0.0438827859, 0.0804415141, 0.126834047, 0.181973160, 0.244566499, 0.313146956, 0.386107074, 0.461736739, 0.538263261, 0.613892926, 0.686853044, 0.755433501, 0.818026840, 0.873165953, 0.919558486, 0.956117214, 0.981985964, 0.996564300);
const float PX_GAUSS20_WEIGHT[20] = float[20](0.00880700357, 0.0203007149, 0.0313360242, 0.0416383708, 0.0509650599, 0.0590972660, 0.0658443192, 0.0710480547, 0.0745864932, 0.0763766936, 0.0763766936, 0.0745864932, 0.0710480547, 0.0658443192, 0.0590972660, 0.0509650599, 0.0416383708, 0.0313360242, 0.0203007149, 0.00880700357);
#define PX_GAUSS20_NODE_AT(i) PX_GAUSS20_NODE[i]
#define PX_GAUSS20_WEIGHT_AT(i) PX_GAUSS20_WEIGHT[i]
#endif

struct PxBuilding {
    PX_D lengthSide;  // 建筑长度（GLSL 里 length 是数组方法名，不能作字段名）
    PX_D width;
    PX_D height;
    PX_D density;
    PX_D azimuth;
};

// 以单栋建筑底面积乘单位面积栋数，得到屋顶投影覆盖率。
PX_FN PX_D px_footprint(PX_IN(PxBuilding) b) { return b.lengthSide * b.width * b.density; }
// 密度、长宽或高度不足时按无建筑处理。
PX_FN bool px_buildingEmpty(PX_IN(PxBuilding) b)
{
    return !(b.density > PX_D(0.0)) || !(b.height > PX_D(0.0)) || !(b.lengthSide > PX_D(0.0)) || !(b.width > PX_D(0.0));
}
// 检查几何量是否有限且非负，并限制建筑覆盖率。
PX_FN bool px_buildingValid(PX_IN(PxBuilding) b)
{
    return PX_ISFINITE(b.lengthSide) && PX_ISFINITE(b.width) && PX_ISFINITE(b.height) && PX_ISFINITE(b.density) &&
           PX_ISFINITE(b.azimuth) && b.lengthSide >= PX_D(0.0) && b.width >= PX_D(0.0) && b.height >= PX_D(0.0) &&
           b.density >= PX_D(0.0) && px_footprint(b) < PX_D(1.0);
}

// 街道（0）与四面墙（1–4）之间的视角因子、天空视角与墙面积（urban.h UrbanExchange）。
struct PxExchange {
    PX_D matrix[5][5];
    PX_D sky[5];
    PX_D wallAreas[4];
    bool ok;
};

// 街道植被（urban.h UrbanCanopy）：hasStructure 为真时是垄行 / 树冠（nodes 为 px_structuredNodes 的结果），否则 hom3。
struct PxUrbanCanopy {
    PX_D lai;
    PX_D hotspot;
    bool hasStructure;
    PxStructure structure;
    PxNodes nodes;
};

// 检查街道层是否具备参与辐射交换的植被。
PX_FN bool px_urbanCanopyPresent(PX_IN(PxUrbanCanopy) c)
{
    if (!(c.lai > PX_D(0.0))) return false;
    if (c.hasStructure && c.structure.kind == 2 && !(c.structure.crownDensity > PX_D(0.0))) return false;
    if (c.hasStructure && c.structure.kind != 0) return c.nodes.count >= 2;
    return true;
}
// 判断城市冠层是否使用显式垄行或树冠结构。
PX_FN bool px_urbanStructured(PX_IN(PxUrbanCanopy) c) { return c.hasStructure && c.structure.kind != 0 && c.nodes.count >= 2; }

// 将方向差折叠到几何对称区间，避免重复处理等价方位。
PX_FN PX_D px_fold(PX_D angle) { return PX_DABS(px_pythonMod(angle + PX_D(180.0), PX_D(360.0)) - PX_D(180.0)); }

// 根据观测与太阳方向的投影尺度计算遮挡重叠。
PX_FN PX_D px_urbanOverlap(PX_D tantv, PX_D tants, PX_D up)
{
    PX_D num = PX_DSQRT(PX_DMAX(tantv * tantv + tants * tants - PX_D(2.0) * tantv * tants * up, PX_D(0.0)));
    PX_D den = tantv + tants;
    return PX_DABS(den) > PX_D(1.0e-12) ? num / den : PX_D(0.0);
}

// 小型稠密线性方程组（列选主元，n ≤ 5、m ≤ 8），解写回 b；主元过小的列跳过（urban.cpp solveDense）。
PX_FN void px_solveDense(PX_INOUT_ARR(PX_D) a[5][5], PX_INOUT_ARR(PX_D) b[5][8], int n, int m)
{
    for (int column = 0; column < n; ++column) {
        int pivot = column;
        for (int row = column + 1; row < n; ++row)
            if (PX_DABS(a[row][column]) > PX_DABS(a[pivot][column])) pivot = row;
        if (pivot != column) {
            for (int k = 0; k < n; ++k) { PX_D t = a[column][k]; a[column][k] = a[pivot][k]; a[pivot][k] = t; }
            for (int k = 0; k < m; ++k) { PX_D t = b[column][k]; b[column][k] = b[pivot][k]; b[pivot][k] = t; }
        }
        PX_D diagonal = a[column][column];
        if (PX_DABS(diagonal) < PX_D(PX_TINY)) continue;
        for (int row = column + 1; row < n; ++row) {
            PX_D factor = a[row][column] / diagonal;
            if (factor == PX_D(0.0)) continue;
            for (int k = column; k < n; ++k) a[row][k] -= factor * a[column][k];
            for (int k = 0; k < m; ++k) b[row][k] -= factor * b[column][k];
        }
    }
    for (int row = n - 1; row >= 0; --row) {
        PX_D diagonal = a[row][row];
        if (PX_DABS(diagonal) < PX_D(PX_TINY)) continue;
        for (int k = 0; k < m; ++k) {
            PX_D value = b[row][k];
            for (int column = row + 1; column < n; ++column) value -= a[row][column] * b[column][k];
            b[row][k] = value / diagonal;
        }
    }
}

// ---------------------------------------------------------------- 街道植被适配
// canopy_closure.fractions（standard）：均质按退化垄行，垄行 / 树冠按各自闭合。
PX_FN PxFour px_urbanCanopyParts(PX_IN(PxUrbanCanopy) c, PX_D vza, PX_D vaa, PX_D sza, PX_D saa)
{
    if (!px_urbanCanopyPresent(c)) {
        PxFour bare;
        bare.soilSun = PX_D(1.0);
        bare.soilShade = PX_D(0.0);
        bare.leafSun = PX_D(0.0);
        bare.leafShade = PX_D(0.0);
        return bare;
    }
    PxStructure shape = c.structure;
    if (!c.hasStructure) shape.kind = 0;
    return px_structuredFractions(shape, c.lai, c.hotspot, vza, vaa, sza, saa);
}

// 按裸地、均匀或结构冠层求街道层的热散射贡献。
PX_FN PxFour px_urbanCanopyScatter(PX_IN(PxUrbanCanopy) c, PX_D el, PX_D es, PX_D vza, PX_D vaa, PX_D sza, PX_D saa)
{
    if (!px_urbanCanopyPresent(c)) {
        PxFour none;
        none.soilSun = PX_D(0.0);
        none.soilShade = PX_D(0.0);
        none.leafSun = PX_D(0.0);
        none.leafShade = PX_D(0.0);
        return none;
    }
    if (px_urbanStructured(c)) return px_structuredThermalScatter(c.structure, c.nodes, c.lai, el, es, vza, vaa, sza, saa);
    PxHom nodes = px_homBuild(c.lai);
    return px_homThermalScatter(nodes, el, es, vza, sza);
}

// canopy_closure.reflectance（sunlit = True）。
PX_FN PX_D px_urbanCanopyBrf(PX_IN(PxUrbanCanopy) c, PX_D rho, PX_D tau, PX_D soil, PX_D vza, PX_D vaa, PX_D sza, PX_D saa, PX_D diffuse)
{
    if (!px_urbanCanopyPresent(c)) return (PX_D(1.0) - diffuse) * soil + diffuse * soil;
    if (px_urbanStructured(c))
        return px_structuredReflectance(c.structure, c.nodes, c.lai, c.hotspot, rho, tau, soil, vza, vaa, sza, saa, diffuse, true);
    return px_canopyReflectance(c.lai, c.hotspot, sza, saa, vza, vaa, rho, tau, soil, diffuse, true);
}

// 通用节点系统（hom3：3 节点 5 状态；row3：3 节点 4 状态；crown2：2 节点 3 状态）。
struct PxNodeSystem {
    int n;
    int s;
    PX_D capacity[3];
    PX_D escape[3];
    bool soil[3];
    int down[3];
    PX_D arrive[5][6];
};

// 将冠层节点组织为城市辐射交换所需的线性系统。
PX_FN PxNodeSystem px_urbanNodeSystem(PX_IN(PxUrbanCanopy) c, PX_IN(PxHom) hom)
{
    PxNodeSystem system;
    for (int i = 0; i < 3; ++i) { system.capacity[i] = PX_D(0.0); system.escape[i] = PX_D(0.0); system.soil[i] = false; system.down[i] = 0; }
    for (int r = 0; r < 5; ++r)
        for (int k = 0; k < 6; ++k) system.arrive[r][k] = PX_D(0.0);
    if (px_urbanStructured(c)) {
        system.n = c.nodes.count;
        system.s = c.nodes.states;
        for (int i = 0; i < c.nodes.count; ++i) {
            system.capacity[i] = c.nodes.capacity[i];
            system.escape[i] = c.nodes.escape[i];
            system.soil[i] = px_nodeSoil(c.nodes, i);
            system.down[i] = px_nodeDown(c.nodes, i);
        }
        for (int state = 0; state < c.nodes.states; ++state)
            for (int k = 0; k < 2 * c.nodes.count; ++k) system.arrive[state][k] = c.nodes.arrive[state][k];
        return system;
    }
    system.n = PX_HOM_NODES;
    system.s = PX_HOM_STATES;
    for (int i = 0; i < PX_HOM_NODES; ++i) {
        system.capacity[i] = hom.capacity[i];
        system.escape[i] = hom.escape[i];
        system.soil[i] = px_homSoil(i);
        system.down[i] = px_homDown(i);
    }
    for (int state = 0; state < PX_HOM_STATES; ++state)
        for (int k = 0; k < 2 * PX_HOM_NODES; ++k) system.arrive[state][k] = hom.arrive[state][k];
    return system;
}

// node_radiosity：单位从上方到达 power 的全阶逃逸反照率。
PX_FN PX_D px_escapedAlbedo(PX_IN(PxNodeSystem) system, PX_D soilAlbedo, PX_D rho, PX_D tau, PX_IN_ARR(PX_D) power[3])
{
    PX_D back = (PX_D(2.0) * rho + tau) / PX_D(3.0);
    PX_D forward = (rho + PX_D(2.0) * tau) / PX_D(3.0);
    PX_D scatter[5][6];
    for (int r = 0; r < 5; ++r)
        for (int k = 0; k < 6; ++k) scatter[r][k] = PX_D(0.0);
    for (int i = 0; i < system.n; ++i) {
        if (system.soil[i]) { scatter[i][2 * i] = soilAlbedo; scatter[i][2 * i + 1] = soilAlbedo; }
        else {
            scatter[i][2 * i] = forward;
            scatter[i][2 * i + 1] = back;
            scatter[system.down[i]][2 * i] = back;
            scatter[system.down[i]][2 * i + 1] = forward;
        }
    }
    PX_D matrix[5][5];
    PX_D rhs[5][8];
    for (int r = 0; r < 5; ++r) {
        for (int c = 0; c < 5; ++c) matrix[r][c] = PX_D(0.0);
        for (int c = 0; c < 8; ++c) rhs[r][c] = PX_D(0.0);
    }
    for (int row = 0; row < system.s; ++row) {
        PX_D first = PX_D(0.0);
        for (int i = 0; i < system.n; ++i) first += scatter[row][2 * i + 1] * power[i];
        rhs[row][0] = first;
        for (int column = 0; column < system.s; ++column) {
            PX_D transfer = PX_D(0.0);
            for (int k = 0; k < 2 * system.n; ++k) transfer += scatter[row][k] * system.arrive[column][k];
            matrix[row][column] = (row == column ? PX_D(1.0) : PX_D(0.0)) - transfer;
        }
    }
    px_solveDense(matrix, rhs, system.s, 1);
    PX_D escaped = PX_D(0.0);
    for (int i = 0; i < system.n; ++i) escaped += (system.soil[i] ? PX_D(1.0) : PX_D(2.0)) * system.escape[i] * rhs[i][0];
    return escaped;
}

// 冠层的单位光束 / 单位天空全阶逃逸反照率（canopy_closure.beam_albedo / sky_albedo）。
PX_FN PX_D px_canopyBeamAlbedo(PX_IN(PxUrbanCanopy) c, PX_D rho, PX_D tau, PX_D soil, PX_D sza, PX_D saa)
{
    if (!px_urbanCanopyPresent(c)) return soil;
    bool structured = px_urbanStructured(c);
    PxHom hom = px_homBuild(structured ? PX_D(0.0) : c.lai);
    PxNodeSystem system = px_urbanNodeSystem(c, hom);
    PX_D power[3];
    for (int k = 0; k < 3; ++k) power[k] = PX_D(0.0);
    if (structured) {
        if (c.lai > PX_D(0.0) && c.nodes.count >= 2)
            px_splitDirection(c.structure, c.nodes, c.lai, px_clampZenith(sza), saa - px_rowAzimuthOf(c.structure), power);
    } else px_homSplit(hom, sza, power);
    return px_escapedAlbedo(system, soil, rho, tau, power);
}

// 求天空漫射条件下街道层向外逃逸的反照率。
PX_FN PX_D px_canopySkyAlbedo(PX_IN(PxUrbanCanopy) c, PX_D rho, PX_D tau, PX_D soil)
{
    if (!px_urbanCanopyPresent(c)) return soil;
    bool structured = px_urbanStructured(c);
    PxHom hom = px_homBuild(structured ? PX_D(0.0) : c.lai);
    PxNodeSystem system = px_urbanNodeSystem(c, hom);
    PX_D power[3];
    PX_D sum = PX_D(0.0);
    for (int k = 0; k < 3; ++k) power[k] = PX_D(0.0);
    for (int i = 0; i < system.n; ++i) { power[i] = system.escape[i] * system.capacity[i]; sum += power[i]; }
    if (!(sum > PX_D(0.0))) return soil;
    for (int i = 0; i < system.n; ++i) power[i] /= sum;
    return px_escapedAlbedo(system, soil, rho, tau, power);
}

// ---------------------------------------------------------------- 几何（optical_urban）
PX_FN PX_D px_obstruction(PX_IN(PxBuilding) b, PX_D zenith, PX_D azimuth, PX_D origin)
{
    PX_D relative = (azimuth - b.azimuth) * PX_DEG;
    PX_D crossLength = b.lengthSide * PX_DABS(PX_DCOS(relative)) + b.width * PX_DABS(PX_DSIN(relative));
    return b.density * PX_DMAX(b.height - origin, PX_D(0.0)) * PX_DTAN(zenith * PX_DEG) * crossLength;
}

// 用投影重叠修正太阳与视线遮挡，避免重复计入共同区域。
PX_FN PX_D px_jointObstruction(PX_D view, PX_D solar, PX_D relative, PX_D viewDepth, PX_D solarDepth)
{
    PX_D tv = PX_DTAN(view * PX_DEG);
    PX_D ts = PX_DTAN(solar * PX_DEG);
    PX_D den = tv + ts;
    PX_D distance = PX_DSQRT(PX_DMAX(PX_D(0.0), tv * tv + ts * ts - PX_D(2.0) * tv * ts * PX_DCOS(relative * PX_DEG)));
    PX_D over = den > PX_D(1e-12) ? distance / den : PX_D(0.0);
    return PX_DMAX(viewDepth, solarDepth) + PX_DMIN(viewDepth, solarDepth) * over;
}

struct PxUrbanDirect {
    PX_D wallSun;
    PX_D wallShade;
    PX_D streetSun;
    PX_D streetShade;
    PX_D roofSun;
    PX_D roofShade;
    PX_D leafSun;
    PX_D leafShade;
    PX_D streetViewSunlit;
    PX_D streetViewShaded;
};

// 墙面是否同时被太阳照射且被看到（urban_veg 的 lit 判据）。
PX_FN bool px_wallLit(PX_D normal, PX_D saa, PX_D vaa)
{
    return (px_fold(PX_DABS(normal - saa)) < PX_D(90.0) && px_fold(PX_DABS(normal - vaa)) < PX_D(90.0)) ||
           (px_fold(PX_DABS(normal + PX_D(180.0) - saa)) < PX_D(90.0) && px_fold(PX_DABS(normal + PX_D(180.0) - vaa)) < PX_D(90.0));
}

// 几何光学一次项（urban_veg.calculate_direct_emissivity，ifP = 2，单一建筑类）。p 为街道植被在 (vza, vaa, sza, saa) 的四组分比例。
PX_FN PxUrbanDirect px_urbanDirect(PX_IN(PxBuilding) b, PX_IN(PxFour) p, PX_D vza, PX_D vaa, PX_D sza, PX_D saa)
{
    PxUrbanDirect result;
    PX_D raa = px_fold(vaa - saa);
    PX_D up = PX_DCOS(raa * PX_DEG);
    PX_D tv = PX_DTAN(vza * PX_DEG);
    PX_D ts = PX_DTAN(sza * PX_DEG);
    PX_D laa = b.azimuth;
    PX_D waa = b.azimuth + PX_D(90.0);
    PX_D L = b.lengthSide;
    PX_D W = b.width;
    PX_D H = b.height;
    PX_D a = b.density;
    PX_D cvl = PX_DABS(PX_DCOS((vaa - laa) * PX_DEG));
    PX_D cvw = PX_DABS(PX_DCOS((vaa - waa) * PX_DEG));
    PX_D csl = PX_DABS(PX_DCOS((saa - laa) * PX_DEG));
    PX_D csw = PX_DABS(PX_DCOS((saa - waa) * PX_DEG));
    PX_D projv = PX_D(0.0);
    PX_D projs = PX_D(0.0);
    PX_D proof = PX_D(0.0);
    if (H > PX_D(0.0)) {
        projv = a * (H * L * tv * cvl + H * W * tv * cvw);
        projs = a * (H * L * ts * csl + H * W * ts * csw);
        proof = a * L * W;
    }
    PX_D over = px_urbanOverlap(tv, ts, up);
    PX_D projvs = PX_DMAX(projv, projs) + PX_DMIN(projv, projs) * over;
    PX_D streetV = PX_DEXP(-projv) * (PX_D(1.0) - proof);
    PX_D streetSunlit = PX_DEXP(-projvs) * (PX_D(1.0) - proof);
    PX_D streetShaded = streetV - streetSunlit;
    result.streetViewSunlit = streetSunlit;
    result.streetViewShaded = streetShaded;
    result.streetSun = streetSunlit * p.soilSun;
    result.streetShade = streetSunlit * p.soilShade + streetShaded * (p.soilSun + p.soilShade);
    result.leafSun = streetSunlit * p.leafSun;
    result.leafShade = streetV * (p.leafSun + p.leafShade) - result.leafSun;
    PX_D roofV = a * L * W;
    result.roofSun = roofV;
    result.roofShade = roofV - roofV;
    projv = PX_D(0.0);
    projs = PX_D(0.0);
    for (int kh = 0; kh < 3; ++kh) {
        PX_D heightTemp = H / PX_D(3.0) * (PX_D(kh) + PX_D(0.5));
        PX_D proj = (H - heightTemp) * a * tv;
        PX_D roof = a * W * L;
        if (proj < PX_D(0.0)) { proj = PX_D(0.0); roof = PX_D(0.0); }
        projv += proj * L * cvl + proj * W * cvw + roof;
        proj = (H - heightTemp) * a * ts;
        roof = a * W * L;
        if (proj < PX_D(0.0)) { proj = PX_D(0.0); roof = PX_D(0.0); }
        projs += proj * L * csl + proj * W * csw + roof;
    }
    projv /= PX_D(3.0);
    projs /= PX_D(3.0);
    over = px_urbanOverlap(tv, ts, up);
    projvs = PX_DMAX(projv, projs) + PX_DMIN(projv, projs) * over;
    PX_D gapv = PX_DEXP(-projv);
    PX_D gapvs = PX_DEXP(-projvs);
    PX_D lsunlit = px_wallLit(laa, saa, vaa) ? PX_D(1.0) : PX_D(0.0);
    PX_D wsunlit = px_wallLit(waa, saa, vaa) ? PX_D(1.0) : PX_D(0.0);
    PX_D sunlitPart = a * gapvs * ((H * L * tv * cvl) * lsunlit + (H * W * tv * cvw * wsunlit));
    PX_D weight = a * gapv * ((H * L * tv * cvl) + (H * W * tv * cvw));
    PX_D fraction = weight != PX_D(0.0) ? sunlitPart / weight : PX_D(0.0);
    PX_D wallV = PX_D(1.0) - streetV - roofV;
    result.wallSun = wallV * fraction;
    result.wallShade = wallV - result.wallSun;
    return result;
}

// 街道与四面墙的互易视角因子（optical_urban.wall_exchange）。
PX_FN PxExchange px_urbanWallExchange(PX_IN(PxBuilding) b, PX_D sourceHeight)
{
    PxExchange result;
    for (int i = 0; i < 5; ++i) {
        result.sky[i] = PX_D(0.0);
        for (int j = 0; j < 5; ++j) result.matrix[i][j] = PX_D(0.0);
    }
    for (int k = 0; k < 4; ++k) result.wallAreas[k] = PX_D(0.0);
    result.ok = false;
    if (!px_buildingValid(b) || px_buildingEmpty(b)) return result;
    PX_D groundArea = PX_D(1.0) - px_footprint(b);
    PX_D sides[4];
    sides[0] = b.lengthSide;
    sides[1] = b.width;
    sides[2] = b.lengthSide;
    sides[3] = b.width;
    PX_D wallSum = PX_D(0.0);
    for (int k = 0; k < 4; ++k) { result.wallAreas[k] = b.density * b.height * sides[k]; wallSum += result.wallAreas[k]; }
    PX_D groundSky = PX_D(0.0);
    for (int i = 0; i < 20; ++i) {
        PX_D zenith = PX_DACOS(PX_GAUSS20_NODE_AT(i)) / PX_DEG;
        PX_D mean = PX_D(0.0);
        for (int k = 0; k < 72; ++k) mean += PX_DEXP(-px_obstruction(b, zenith, (PX_D(k) + PX_D(0.5)) * PX_D(5.0) + b.azimuth, sourceHeight));
        groundSky += PX_D(2.0) * PX_GAUSS20_NODE_AT(i) * PX_GAUSS20_WEIGHT_AT(i) * mean / PX_D(72.0);
    }
    PX_D groundToWall[4];
    PX_D wallToGround[4];
    for (int k = 0; k < 4; ++k) {
        groundToWall[k] = (PX_D(1.0) - groundSky) * result.wallAreas[k] / wallSum;
        wallToGround[k] = groundArea * groundToWall[k] / result.wallAreas[k];
    }
    PX_D kernel[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) kernel[i][j] = PX_D(0.0);
    for (int d = 0; d < 720; ++d) {
        PX_D direction = (PX_D(d) + PX_D(0.5)) * PX_D(2.0) * PX_D(PX_PI) / PX_D(720.0) + b.azimuth * PX_DEG;
        PX_D incoming[4];
        PX_D outgoing[4];
        for (int k = 0; k < 4; ++k) {
            PX_D c = PX_DCOS(direction - (b.azimuth + PX_D(90.0) * PX_D(k)) * PX_DEG);
            incoming[k] = PX_DMAX(c, PX_D(0.0));
            outgoing[k] = PX_DMAX(-c, PX_D(0.0));
        }
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) kernel[i][j] += incoming[i] * outgoing[j];
    }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) kernel[i][j] *= result.wallAreas[i] * result.wallAreas[j];
    PX_D symmetric[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) symmetric[i][j] = (kernel[i][j] + kernel[j][i]) / PX_D(2.0);
    PX_D target[4];
    PX_D scale[4];
    for (int k = 0; k < 4; ++k) {
        scale[k] = PX_D(1.0);
        target[k] = result.wallAreas[k] * (PX_D(1.0) - PX_D(2.0) * wallToGround[k]);
        if (target[k] < PX_D(-1e-10)) return result;
    }
    for (int iteration = 0; iteration < 400; ++iteration) {
        PX_D totals[4];
        PX_D worst = PX_D(0.0);
        for (int i = 0; i < 4; ++i) {
            PX_D sum = PX_D(0.0);
            for (int j = 0; j < 4; ++j) sum += symmetric[i][j] * scale[j];
            totals[i] = scale[i] * sum;
            worst = PX_DMAX(worst, PX_DABS(totals[i] - target[i]));
        }
        if (worst < PX_D(PX_EXCHANGE_EPS)) break;
        for (int i = 0; i < 4; ++i) scale[i] *= PX_DSQRT(PX_DMAX(target[i], PX_D(0.0)) / PX_DMAX(totals[i], PX_D(PX_TINY)));
    }
    for (int k = 0; k < 4; ++k) { result.matrix[0][1 + k] = groundToWall[k]; result.matrix[1 + k][0] = wallToGround[k]; }
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) result.matrix[1 + i][1 + j] = scale[i] * symmetric[i][j] * scale[j] / result.wallAreas[i];
    bool ok = true;
    for (int i = 0; i < 5; ++i) {
        PX_D sum = PX_D(0.0);
        for (int j = 0; j < 5; ++j) { sum += result.matrix[i][j]; if (result.matrix[i][j] < PX_D(-1e-10)) ok = false; }
        result.sky[i] = PX_D(1.0) - sum;
        if (result.sky[i] < PX_D(-1e-10)) ok = false;
    }
    result.ok = ok;
    return result;
}

// ---------------------------------------------------------------- 热红外 8 组分有效发射率（黑天空）
// 调用方给出 exchange（缓存的 px_urbanWallExchange(b, 0)；haveExchange 为假或 !ok 时这里重算）。非法建筑返回全 NaN。
PX_FN void px_urbanThermalWeights(PX_IN(PxBuilding) b, PX_IN(PxUrbanCanopy) c, PX_D el, PX_D es, PX_D ew, PX_D er,
                                  PX_D vza, PX_D vaa, PX_D sza, PX_D saa, PX_IN(PxExchange) cached, bool haveExchange,
                                  PX_OUT_ARR(PX_D) result[8])
{
    for (int k = 0; k < 8; ++k) result[k] = PX_D(PX_NAN);
    if (!px_buildingValid(b)) return;
    if (PX_DABS(vza) <= PX_D(1.0e-8)) vaa = saa;
    vza = PX_DMIN(PX_DABS(vza), PX_D(89.999));
    bool vegetated = px_urbanCanopyPresent(c);
    // 街道植被在观测 / 太阳方向的四组分比例与热红外散射：两个分支共用，各只算一次（GPU 核的调用点）。
    PxFour parts = px_urbanCanopyParts(c, vza, vaa, sza, saa);
    PxFour scatter;
    scatter.soilSun = PX_D(0.0);
    scatter.soilShade = PX_D(0.0);
    scatter.leafSun = PX_D(0.0);
    scatter.leafShade = PX_D(0.0);
    if (vegetated) scatter = px_urbanCanopyScatter(c, el, es, vza, vaa, sza, saa);
    if (px_buildingEmpty(b)) {
        for (int k = 0; k < 8; ++k) result[k] = PX_D(0.0);
        result[2] = parts.soilSun * es + scatter.soilSun;
        result[3] = parts.soilShade * es + scatter.soilShade;
        result[6] = parts.leafSun * el + scatter.leafSun;
        result[7] = parts.leafShade * el + scatter.leafShade;
        return;
    }
    PxExchange exchange = cached;
    if (!(haveExchange && cached.ok)) exchange = px_urbanWallExchange(b, PX_D(0.0));
    if (!exchange.ok) return;
    PxUrbanDirect d = px_urbanDirect(b, parts, vza, vaa, sza, saa);
    PX_D direct[8];
    direct[0] = d.wallSun * ew;
    direct[1] = d.wallShade * ew;
    direct[2] = d.streetSun * es;
    direct[3] = d.streetShade * es;
    direct[4] = d.roofSun * er;
    direct[5] = d.roofShade * er;
    direct[6] = d.leafSun * el;
    direct[7] = d.leafShade * el;
    PX_D emissivity[8];
    emissivity[0] = ew;
    emissivity[1] = ew;
    emissivity[2] = es;
    emissivity[3] = es;
    emissivity[4] = er;
    emissivity[5] = er;
    emissivity[6] = el;
    emissivity[7] = el;
    PX_D streetSun = PX_D(0.0);
    PX_D wallSun[4];
    for (int k = 0; k < 4; ++k) wallSun[k] = PX_D(0.0);
    if (sza < PX_D(90.0)) {
        PX_D depth = px_obstruction(b, sza, saa, PX_D(0.0));
        streetSun = PX_DEXP(-depth);
        PX_D wall = depth < PX_D(1.0e-12) ? PX_D(1.0) : -PX_DEXPM1(-depth) / depth;
        for (int k = 0; k < 4; ++k) wallSun[k] = PX_DCOS((saa - (b.azimuth + PX_D(90.0) * PX_D(k))) * PX_DEG) > PX_D(0.0) ? wall : PX_D(0.0);
    }
    PX_D source[5][8];
    for (int r = 0; r < 5; ++r)
        for (int k = 0; k < 8; ++k) source[r][k] = PX_D(0.0);
    PX_D streetE = es;
    source[0][2] = es * streetSun;
    source[0][3] = es * (PX_D(1.0) - streetSun);
    if (vegetated) {
        PX_D leafSum = PX_D(0.0);
        PX_D litSum = PX_D(0.0);
        PX_D weightSum = PX_D(0.0);
        for (int j = 0; j < 12; ++j)
            for (int i = 0; i < 9; ++i) {
                PX_D zenith = (PX_D(i) + PX_D(0.5)) * PX_D(10.0);
                PX_D azimuth = PX_D(j) * PX_D(30.0);
                PX_D weight = PX_DCOS(zenith * PX_DEG) * PX_DSIN(zenith * PX_DEG);
                PxFour f = px_urbanCanopyParts(c, zenith, azimuth, sza, saa);
                leafSum += weight * (f.leafSun + f.leafShade);
                litSum += weight * f.leafSun;
                weightSum += weight;
            }
        PX_D cover = leafSum / weightSum;
        PX_D leafLit = cover > PX_D(0.0) ? (litSum / weightSum) / cover : PX_D(0.0);
        source[0][2] *= PX_D(1.0) - cover;
        source[0][3] *= PX_D(1.0) - cover;
        PX_D lit = streetSun * leafLit;
        source[0][6] = cover * el * lit;
        source[0][7] = cover * el * (PX_D(1.0) - lit);
        streetE = (PX_D(1.0) - cover) * es + cover * el;
    }
    for (int k = 0; k < 4; ++k) {
        source[1 + k][0] = ew * wallSun[k];
        source[1 + k][1] = ew * (PX_D(1.0) - wallSun[k]);
    }
    PX_D reflectance[5];
    reflectance[0] = PX_D(1.0) - streetE;
    for (int k = 1; k < 5; ++k) reflectance[k] = PX_D(1.0) - ew;
    PX_D matrix[5][5];
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j) matrix[i][j] = (i == j ? PX_D(1.0) : PX_D(0.0)) - reflectance[i] * exchange.matrix[i][j];
    PX_D radiosity[5][8];
    for (int r = 0; r < 5; ++r)
        for (int k = 0; k < 8; ++k) radiosity[r][k] = source[r][k];
    px_solveDense(matrix, radiosity, 5, 8);
    PX_D reflected[5][8];
    for (int i = 0; i < 5; ++i)
        for (int k = 0; k < 8; ++k) {
            PX_D incoming = PX_D(0.0);
            for (int j = 0; j < 5; ++j) incoming += exchange.matrix[i][j] * radiosity[j][k];
            reflected[i][k] = reflectance[i] * incoming;
        }
    PX_D visible[8];
    for (int k = 0; k < 8; ++k) visible[k] = emissivity[k] > PX_D(0.0) ? direct[k] / emissivity[k] : PX_D(0.0);
    PX_D street = visible[2] + visible[3] + (vegetated ? visible[6] + visible[7] : PX_D(0.0));
    PX_D viewWeights[4];
    PX_D viewSum = PX_D(0.0);
    PX_D sides[4];
    sides[0] = b.lengthSide;
    sides[1] = b.width;
    sides[2] = b.lengthSide;
    sides[3] = b.width;
    for (int k = 0; k < 4; ++k) {
        viewWeights[k] = sides[k] * PX_DMAX(PX_DCOS((vaa - (b.azimuth + PX_D(90.0) * PX_D(k))) * PX_DEG), PX_D(0.0));
        viewSum += viewWeights[k];
    }
    for (int k = 0; k < 4; ++k) viewWeights[k] = viewSum > PX_D(0.0) ? viewWeights[k] / viewSum : PX_D(0.25);
    PX_D walls = visible[0] + visible[1];
    PX_D sum = PX_D(0.0);
    for (int k = 0; k < 8; ++k) {
        PX_D value = direct[k] + street * reflected[0][k];
        for (int wall = 0; wall < 4; ++wall) value += walls * viewWeights[wall] * reflected[1 + wall][k];
        result[k] = value;
        sum += value;
    }
    if (vegetated) {
        PxFour scat = scatter;
        PX_D canopy[8];
        for (int k = 0; k < 8; ++k) canopy[k] = PX_D(0.0);
        canopy[2] = d.streetViewSunlit * scat.soilSun;
        canopy[3] = d.streetViewSunlit * scat.soilShade + d.streetViewShaded * (scat.soilSun + scat.soilShade);
        canopy[6] = d.streetViewSunlit * scat.leafSun;
        canopy[7] = d.streetViewSunlit * scat.leafShade + d.streetViewShaded * (scat.leafSun + scat.leafShade);
        PX_D budget = PX_DMAX(PX_D(0.0), PX_D(1.0) - sum);
        PX_D canopySum = canopy[2] + canopy[3] + canopy[6] + canopy[7];
        PX_D factor = canopySum > budget ? budget / canopySum : PX_D(1.0);
        for (int k = 0; k < 8; ++k) result[k] += canopy[k] * factor;
    }
}

// 街道植被的光学（optical_urban_layer 用到的四个量）：responses = [光束, 天空] 方向反射率（canopy_closure.reflectance，
// diffuse = 0 / 1），albedos = [光束, 天空] 全阶逃逸反照率（beam_albedo / sky_albedo）。与分别调用 px_urbanCanopyBrf、
// px_canopyBeamAlbedo、px_canopySkyAlbedo 逐位相同：结构化冠层的光束分配就是几何里的太阳方向分配（同一 splitDirection 参数）。
PX_FN void px_urbanCanopyOptics(PX_IN(PxUrbanCanopy) c, PX_D rho, PX_D tau, PX_D soil, PX_D vza, PX_D vaa, PX_D sza, PX_D saa,
                                PX_OUT_ARR(PX_D) responses[2], PX_OUT_ARR(PX_D) albedos[2])
{
    bool present = px_urbanCanopyPresent(c);
    bool structured = px_urbanStructured(c);
    PxStructGeom g;
    g.lai = PX_D(0.0);
    for (int k = 0; k < PX_S_NODES; ++k) g.sun[k] = PX_D(0.0);
    if (present && structured) g = px_structuredGeometry(c.structure, c.nodes, c.lai, c.hotspot, vza, vaa, sza, saa, true);
    for (int pass = 0; pass < 2; ++pass) {
        PX_D diffuse = pass == 0 ? PX_D(0.0) : PX_D(1.0);
        if (!present) responses[pass] = (PX_D(1.0) - diffuse) * soil + diffuse * soil;
        else if (structured) responses[pass] = px_structuredReflectanceGeom(g, c.nodes, rho, tau, soil, diffuse, true);
        else responses[pass] = px_canopyReflectance(c.lai, c.hotspot, sza, saa, vza, vaa, rho, tau, soil, diffuse, true);
    }
    if (!present) { albedos[0] = soil; albedos[1] = soil; return; }
    PxHom hom = px_homBuild(structured ? PX_D(0.0) : c.lai);
    PxNodeSystem system = px_urbanNodeSystem(c, hom);
    PX_D beamPower[3];
    PX_D skyPower[3];
    PX_D sum = PX_D(0.0);
    for (int k = 0; k < 3; ++k) { beamPower[k] = PX_D(0.0); skyPower[k] = PX_D(0.0); }
    if (structured) {
        for (int k = 0; k < PX_S_NODES; ++k) beamPower[k] = g.sun[k];
    } else px_homSplit(hom, sza, beamPower);
    for (int i = 0; i < system.n; ++i) { skyPower[i] = system.escape[i] * system.capacity[i]; sum += skyPower[i]; }
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1 && !(sum > PX_D(0.0))) { albedos[1] = soil; continue; }
        PX_D power[3];
        for (int k = 0; k < 3; ++k) power[k] = pass == 0 ? beamPower[k] : (k < system.n ? skyPower[k] / sum : PX_D(0.0));
        albedos[pass] = px_escapedAlbedo(system, soil, rho, tau, power);
    }
}

// ---------------------------------------------------------------- 方向反射率（水平面总辐照为参照）
PX_FN PX_D px_urbanReflectance(PX_IN(PxBuilding) b, PX_IN(PxUrbanCanopy) c, PX_D rhoRoof, PX_D rhoWall, PX_D rhoStreet,
                               PX_D rhoLeaf, PX_D tauLeaf, PX_D vza, PX_D vaa, PX_D sza, PX_D saa, PX_D diffuse, bool sunlit,
                               PX_IN(PxExchange) cached, bool haveExchange)
{
    if (!px_buildingValid(b) || !(diffuse >= PX_D(0.0) && diffuse <= PX_D(1.0))) return PX_D(PX_NAN);
    PX_D lit = sunlit ? PX_D(1.0) : PX_D(0.0);
    PX_D footprint = px_footprint(b);
    PX_D ground = PX_D(1.0) - footprint;
    PX_D relative = PX_DABS(px_pythonMod(vaa - saa + PX_D(180.0), PX_D(360.0)) - PX_D(180.0));
    bool vegetated = px_urbanCanopyPresent(c);
    PX_D sides[4];
    sides[0] = b.lengthSide;
    sides[1] = b.width;
    sides[2] = b.lengthSide;
    sides[3] = b.width;
    // 视角因子只在一处求（缓存不可用时重算；空建筑返回 ok = false，下面的分支在用到之前已返回）。
    bool needExchange = !(haveExchange && cached.ok) && !px_buildingEmpty(b) &&
                        (vegetated ? (sza >= PX_D(0.0) && sza < PX_D(90.0) && vza >= PX_D(0.0) && vza < PX_D(90.0))
                                   : !(footprint == PX_D(0.0) || b.height == PX_D(0.0)));
    PxExchange exchange = cached;
    if (needExchange) exchange = px_urbanWallExchange(b, PX_D(0.0));
    if (vegetated) {
        if (!(sza >= PX_D(0.0) && sza < PX_D(90.0) && vza >= PX_D(0.0) && vza < PX_D(90.0))) return PX_D(PX_NAN);
        // 街道植被：光束 / 天空两种照明的方向反射率与全阶逃逸反照率，几何（四组分、节点分配、一次散射系数）只求一次。
        PX_D responses[2];
        PX_D albedos[2];
        px_urbanCanopyOptics(c, rhoLeaf, tauLeaf, rhoStreet, vza, vaa, sza, saa, responses, albedos);
        PX_D beam = responses[0];
        PX_D skyResponse = responses[1];
        if (px_buildingEmpty(b)) return (PX_D(1.0) - diffuse) * lit * beam + diffuse * skyResponse;
        if (!exchange.ok) return PX_D(PX_NAN);
        PX_D beamAlbedo = albedos[0];
        PX_D skyAlbedo = albedos[1];
        PX_D viewDepth = px_obstruction(b, vza, vaa, PX_D(0.0));
        PX_D solarDepth = px_obstruction(b, sza, saa, PX_D(0.0));
        PX_D joint = px_jointObstruction(vza, sza, relative, viewDepth, solarDepth);
        PX_D visible[4];
        PX_D incidence[4];
        PX_D visibleSum = PX_D(0.0);
        for (int k = 0; k < 4; ++k) {
            PX_D normal = b.azimuth + PX_D(90.0) * PX_D(k);
            visible[k] = sides[k] * PX_DMAX(PX_DCOS((vaa - normal) * PX_DEG), PX_D(0.0));
            visibleSum += visible[k];
            incidence[k] = PX_DMAX(PX_DCOS((saa - normal) * PX_DEG), PX_D(0.0)) * PX_DTAN(sza * PX_DEG);
        }
        for (int k = 0; k < 4; ++k) visible[k] /= PX_DMAX(visibleSum, PX_D(PX_TINY));
        PX_D wallEnergy = ground * (-PX_DEXPM1(-solarDepth));
        PX_D projected = PX_D(0.0);
        for (int k = 0; k < 4; ++k) projected += exchange.wallAreas[k] * incidence[k];
        PX_D wallSources[4];
        for (int k = 0; k < 4; ++k) wallSources[k] = projected > PX_D(0.0) ? wallEnergy * incidence[k] / projected : PX_D(0.0);
        PX_D reflectances[5];
        reflectances[0] = skyAlbedo;
        for (int k = 1; k < 5; ++k) reflectances[k] = rhoWall;
        PX_D radiosity[5][8];
        for (int r = 0; r < 5; ++r)
            for (int k = 0; k < 8; ++k) radiosity[r][k] = PX_D(0.0);
        radiosity[0][0] = (PX_D(1.0) - diffuse) * beamAlbedo * PX_DEXP(-solarDepth) * lit + diffuse * reflectances[0] * exchange.sky[0];
        for (int k = 0; k < 4; ++k)
            radiosity[1 + k][0] = (PX_D(1.0) - diffuse) * rhoWall * wallSources[k] * lit + diffuse * reflectances[1 + k] * exchange.sky[1 + k];
        PX_D matrix[5][5];
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 5; ++j) matrix[i][j] = (i == j ? PX_D(1.0) : PX_D(0.0)) - reflectances[i] * exchange.matrix[i][j];
        px_solveDense(matrix, radiosity, 5, 1);
        PX_D higher[5];
        for (int i = 0; i < 5; ++i) {
            higher[i] = PX_D(0.0);
            for (int j = 0; j < 5; ++j) higher[i] += exchange.matrix[i][j] * radiosity[j][0];
        }
        PX_D wallMutual = PX_DEXP(-px_jointObstruction(vza, sza, relative, footprint + PX_D(0.5) * viewDepth,
                                                       footprint + PX_D(0.5) * solarDepth) + footprint + PX_D(0.5) * viewDepth);
        PX_D wallResponse = PX_D(0.0);
        for (int k = 0; k < 4; ++k)
            wallResponse += visible[k] * ((PX_D(1.0) - diffuse) * lit * rhoWall * wallMutual * incidence[k] +
                                          rhoWall * (diffuse * exchange.sky[1 + k] + higher[1 + k]));
        PX_D streetVisible = ground * PX_DEXP(-viewDepth);
        PX_D wallVisible = PX_DMAX(PX_D(0.0), PX_D(1.0) - footprint - streetVisible);
        PX_D streetResponse = (PX_D(1.0) - diffuse) * lit * ground * PX_DEXP(-joint) * beam +
                              streetVisible * skyResponse * (diffuse * exchange.sky[0] + higher[0]);
        return footprint * rhoRoof * ((PX_D(1.0) - diffuse) * lit + diffuse) + wallVisible * wallResponse + streetResponse;
    }
    if (footprint == PX_D(0.0) || b.height == PX_D(0.0) || px_buildingEmpty(b)) return rhoStreet * ((PX_D(1.0) - diffuse) * lit + diffuse);
    if (!exchange.ok) return PX_D(PX_NAN);
    PX_D viewGround = px_obstruction(b, vza, vaa, PX_D(0.0));
    PX_D solarGround = px_obstruction(b, sza, saa, PX_D(0.0));
    PX_D jointGround = px_jointObstruction(vza, sza, relative, viewGround, solarGround);
    PX_D streetVisible = ground * PX_DEXP(-viewGround);
    PX_D viewWeights[4];
    PX_D incidence[4];
    PX_D viewSum = PX_D(0.0);
    for (int k = 0; k < 4; ++k) {
        PX_D normal = b.azimuth + PX_D(90.0) * PX_D(k);
        viewWeights[k] = sides[k] * PX_DMAX(PX_DCOS((vaa - normal) * PX_DEG), PX_D(0.0));
        viewSum += viewWeights[k];
        incidence[k] = PX_DMAX(PX_DCOS((saa - normal) * PX_DEG), PX_D(0.0)) * PX_DTAN(sza * PX_DEG);
    }
    for (int k = 0; k < 4; ++k) viewWeights[k] /= PX_DMAX(viewSum, PX_D(PX_TINY));
    PX_D wallVisible = PX_DMAX(PX_D(0.0), PX_D(1.0) - footprint - streetVisible);
    PX_D wallMutual = PX_DEXP(-px_jointObstruction(vza, sza, relative, footprint + PX_D(0.5) * viewGround,
                                                   footprint + PX_D(0.5) * solarGround) + footprint + PX_D(0.5) * viewGround);
    PX_D incomingGround = PX_DEXP(-solarGround);
    PX_D wallEnergy = ground * (PX_D(1.0) - incomingGround);
    PX_D projected = PX_D(0.0);
    for (int k = 0; k < 4; ++k) projected += exchange.wallAreas[k] * incidence[k];
    PX_D wallSources[4];
    for (int k = 0; k < 4; ++k) wallSources[k] = projected > PX_D(0.0) ? wallEnergy * incidence[k] / projected : PX_D(0.0);
    PX_D bareWallEnergy = ground * (-PX_DEXPM1(-solarGround));
    PX_D treeShade = bareWallEnergy > PX_D(0.0) ? wallEnergy / bareWallEnergy : PX_D(1.0);
    PX_D albedos[5];
    albedos[0] = rhoStreet;
    for (int k = 1; k < 5; ++k) albedos[k] = rhoWall;
    PX_D radiosity[5][8];
    for (int r = 0; r < 5; ++r)
        for (int k = 0; k < 8; ++k) radiosity[r][k] = PX_D(0.0);
    radiosity[0][0] = (PX_D(1.0) - diffuse) * rhoStreet * PX_DEXP(-solarGround) * lit + diffuse * albedos[0] * exchange.sky[0];
    for (int k = 0; k < 4; ++k)
        radiosity[1 + k][0] = (PX_D(1.0) - diffuse) * rhoWall * wallSources[k] * lit + diffuse * albedos[1 + k] * exchange.sky[1 + k];
    PX_D matrix[5][5];
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j) matrix[i][j] = (i == j ? PX_D(1.0) : PX_D(0.0)) - albedos[i] * exchange.matrix[i][j];
    px_solveDense(matrix, radiosity, 5, 1);
    PX_D multiple[5];
    for (int i = 0; i < 5; ++i) {
        multiple[i] = PX_D(0.0);
        for (int j = 0; j < 5; ++j) multiple[i] += exchange.matrix[i][j] * radiosity[j][0];
    }
    PX_D wallResponse = PX_D(0.0);
    for (int k = 0; k < 4; ++k)
        wallResponse += viewWeights[k] * ((PX_D(1.0) - diffuse) * lit * rhoWall * wallMutual * incidence[k] * treeShade +
                                          rhoWall * (diffuse * exchange.sky[1 + k] + multiple[1 + k]));
    PX_D groundResponse = (PX_D(1.0) - diffuse) * lit * ground * rhoStreet * PX_DEXP(-jointGround) +
                          (diffuse * exchange.sky[0] + multiple[0]) * streetVisible * rhoStreet;
    return footprint * rhoRoof * ((PX_D(1.0) - diffuse) * lit + diffuse) + wallVisible * wallResponse + groundResponse;
}

// ---------------------------------------------------------------- 城市观测合成（urban_scene.cpp urbanThermalPixel）
// weights 为 8 组分权重（权重顺序），temperatures 为产品顺序的 8 个温度；产品 k 取权重 urbanWeightIndex[k] = {4,5,0,1,2,3,6,7}。
PX_FN int px_urbanWeightIndex(int k) { return k < 2 ? k + 4 : (k < 6 ? k - 2 : k); }

// 逐项检查八组分权重及有效温度，合计非负权重得到发射率。
PX_FN bool px_urbanPrepare(PX_IN_ARR(PX_D) weights[8], PX_IN_ARR(PX_D) temperatures[8], PX_OUT(PX_D) emissivity)
{
    emissivity = PX_D(0.0);
    for (int band = 0; band < 8; ++band) {
        PX_D w = weights[px_urbanWeightIndex(band)];
        if (!PX_ISFINITE(w)) return false;
        if (w > PX_D(0.0) && !(PX_ISFINITE(temperatures[band]) && temperatures[band] > PX_D(0.0))) return false;
        emissivity += PX_DMAX(w, PX_D(0.0));
    }
    return emissivity > PX_D(0.0);
}

// 合成八组分辐亮度，分别反演含反射天空的亮温和发射率归一化表温。
PX_FN bool px_urbanBand(PX_IN_ARR(PX_D) weights[8], PX_IN_ARR(PX_D) temperatures[8], PX_D emissivity, PX_D wavelength,
                        PX_D skyTemperature, PX_OUT(PX_D) brightness, PX_OUT(PX_D) surface)
{
    brightness = PX_D(PX_NAN);
    surface = PX_D(PX_NAN);
    PX_D reflectivity = PX_DCLAMP(PX_D(1.0) - emissivity, PX_D(0.0), PX_D(1.0));
    PX_D radiance = PX_D(0.0);
    for (int band = 0; band < 8; ++band) {
        PX_D w = weights[px_urbanWeightIndex(band)];
        if (w > PX_D(0.0)) radiance += w * px_planck(temperatures[band], wavelength);
    }
    if (!(radiance > PX_D(0.0))) return false;
    PX_D sky = PX_ISFINITE(skyTemperature) && skyTemperature > PX_D(0.0) ? px_planck(skyTemperature, wavelength) : PX_D(0.0);
    brightness = px_inversePlanck(radiance + reflectivity * sky, wavelength);
    surface = px_inversePlanck(radiance / PX_DCLAMP(emissivity, PX_D(1e-6), PX_D(1.0)), wavelength);
    return true;
}

#endif
