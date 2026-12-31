// ==========================================================================
// 文件：pixel_shortwave.h
// 功能：像元能量平衡的短波吸收（逐光谱组的节点辐射度）——GLSL / C++17 单源核（2026-12-12，像元引擎完整 GPU 版本，方案步 6）。
//   C++ 端在 physics/pixel_kernels.h 的 pxd（double）里实例化，与原实现逐位相同（tests/stream/pixel_shortwave_check.cpp 守住）：
//     pxs_components 的均质分支  ↔ pixeleb/shortwave.cpp shortwaveComponents<double>
//     pxs_components 的结构分支  ↔ pixeleb/structured_shortwave.cpp structuredShortwaveComponents
//     pxs_conePatches / pxs_coneShortwave ↔ pixeleb/cone_energy.cpp buildConeRadiation / coneShortwave（及 terrain_cones.cpp
//                                         coneEnergyGeometry 中与太阳有关的部分）
//   GLSL 端由 pixel_energy_prep.comp 包含（float）。须先包含 pixel_canopy.h、pixel_structured.h。
// 光谱由包含方以宏给出（C++ 读 std::vector，GLSL 读缓冲）：
//   PXS_PARAM（函数形参里的光谱句柄）、PXS_ARG（传递该句柄的实参）、PXS_DIRECT(b)、PXS_DIFFUSE(b)、PXS_PHOTON(b)（太阳分组）、
//   PXS_RHO(b)、PXS_TAU(b)（叶片）、PXS_SOIL(b)（土壤）；锥形表 PXS_SHAPE_PARAM、PXS_SHAPE_ARG、PXS_SHAPE(i)（布局见 PXS_SHAPE_*）。
// 约定：吸收按每单位组分面积（土壤按土壤面积、叶片按叶面积），W m-2；PAR 为 μmol m-2 s-1；角度为度。
// 与原实现的对应在每个函数前注明；数值表达式逐字照搬（运算顺序决定舍入，改写会破坏逐位相同）。
// ==========================================================================
#ifndef PIXEL_SHORTWAVE_H
#define PIXEL_SHORTWAVE_H
// （pixel_kernels.h 在 pxad 里 #undef PIXEL_SHORTWAVE_H 后带 PXS_HOM_ONLY 再包含一次：Ad 只用均质分支。）

// 太阳分组的规模与归一（SolarBins.size / directTotal / diffuseTotal）。
struct PxsSun {
    int bins;
    PX_D directTotal;
    PX_D diffuseTotal;
};

// ShortwaveComponentsT<double> 的同名字段。
struct PxsComponents {
    PX_R soilDirect;
    PX_R leafDirect;
    PX_R soilDiffuseSun;
    PX_R soilDiffuseShade;
    PX_R leafDiffuseSun;
    PX_R leafDiffuseShade;
    PX_R soilMean;
    PX_R leafMean;
    PX_R parLeafDirect;
    PX_R parLeafDiffuse;
    PX_R parLeafDiffuseSun;
    PX_R parLeafDiffuseShade;
    PX_R soilSunlitFraction;
    PX_R laiSunlit;
    PX_R absorbed;
    PX_R incident;
};

// 构造各直射与漫射分量均为零的吸收记录。
PX_FN PxsComponents pxs_zero()
{
    PxsComponents c;
    c.soilDirect = PX_R(0.0);
    c.leafDirect = PX_R(0.0);
    c.soilDiffuseSun = PX_R(0.0);
    c.soilDiffuseShade = PX_R(0.0);
    c.leafDiffuseSun = PX_R(0.0);
    c.leafDiffuseShade = PX_R(0.0);
    c.soilMean = PX_R(0.0);
    c.leafMean = PX_R(0.0);
    c.parLeafDirect = PX_R(0.0);
    c.parLeafDiffuse = PX_R(0.0);
    c.parLeafDiffuseSun = PX_R(0.0);
    c.parLeafDiffuseShade = PX_R(0.0);
    c.soilSunlitFraction = PX_R(0.0);
    c.laiSunlit = PX_R(0.0);
    c.absorbed = PX_R(0.0);
    c.incident = PX_R(0.0);
    return c;
}

#ifndef PXS_HOM_ONLY
// 结构化节点的光照布局（structured_canopy.cpp structuredLayout / StructuredLayout）。
struct PxsLayout {
    PX_D beam[PX_S_NODES];
    PX_D soilArea[PX_S_NODES];
    PX_D leafArea[PX_S_NODES];
    PX_D sunlitArea[PX_S_NODES];
    PX_D soilSunlit;
    PX_D laiSunlit;
    PX_D soilTotal;
    PX_D leafTotal;
};

// 把结构节点映射为受光比例、面积权重和能量组分布局。
PX_FN PxsLayout pxs_layout(PX_IN(PxStructure) structure, PX_IN(PxNodes) nodes, PX_D lai, PX_D sunZenith, PX_D sunAzimuth, bool sunlit)
{
    PxsLayout nodeLayout;
    for (int k = 0; k < PX_S_NODES; ++k) {
        nodeLayout.beam[k] = PX_D(0.0);
        nodeLayout.soilArea[k] = PX_D(0.0);
        nodeLayout.leafArea[k] = PX_D(0.0);
        nodeLayout.sunlitArea[k] = PX_D(0.0);
    }
    nodeLayout.soilSunlit = PX_D(0.0);
    nodeLayout.laiSunlit = PX_D(0.0);
    nodeLayout.soilTotal = PX_D(0.0);
    nodeLayout.leafTotal = PX_D(0.0);
    if (sunlit && sunZenith < PX_D(90.0) && lai > PX_D(0.0)) {
        PX_D zenith = PX_DMIN(PX_DABS(PX_DMIN(sunZenith, PX_D(89.9))), PX_D(89.999));  // clampZenith(min(SZA, 89.9))
        PX_D rowAzimuth = structure.kind == 1 ? structure.rowAzimuth : PX_D(0.0);   // rowAzimuthOf
        px_splitDirection(structure, nodes, lai, zenith, sunAzimuth - rowAzimuth, nodeLayout.beam);
    }
    PX_D extinction = PX_D(PX_LEAF_G) / PX_DCOS(PX_DMIN(sunZenith, PX_D(85.0)) * PX_DEG);
    for (int node = 0; node < nodes.count; ++node) {
        if (px_nodeSoil(nodes, node)) {
            nodeLayout.soilArea[node] = nodes.capacity[node];
            nodeLayout.sunlitArea[node] = PX_DMIN(nodeLayout.beam[node], nodeLayout.soilArea[node]);
            nodeLayout.soilSunlit += nodeLayout.sunlitArea[node];
            nodeLayout.soilTotal += nodeLayout.soilArea[node];
        } else {
            nodeLayout.leafArea[node] = nodes.capacity[node] / (PX_D(4.0) * PX_D(PX_LEAF_G));
            nodeLayout.sunlitArea[node] = PX_DMIN(nodeLayout.beam[node] / extinction, nodeLayout.leafArea[node]);
            nodeLayout.laiSunlit += nodeLayout.sunlitArea[node];
            nodeLayout.leafTotal += nodeLayout.leafArea[node];
        }
    }
    return nodeLayout;
}

// structuredComponentMeans：各节点的值除以面积，按光照 / 阴影面积加权平均到土壤或叶片。
PX_FN PX_D pxs_structuredMean(PX_IN(PxNodes) nodes, PX_IN(PxsLayout) nodeLayout, PX_IN_ARR(PX_D) perNode[PX_S_NODES], bool soil, bool sunlitPart)
{
    PX_D weights[PX_S_NODES];
    for (int k = 0; k < PX_S_NODES; ++k) weights[k] = PX_D(0.0);
    PX_D sum = PX_D(0.0);
    for (int node = 0; node < nodes.count; ++node) {
        if (px_nodeSoil(nodes, node) != soil) continue;
        PX_D area = soil ? nodeLayout.soilArea[node] : nodeLayout.leafArea[node];
        weights[node] = sunlitPart ? nodeLayout.sunlitArea[node] : area - nodeLayout.sunlitArea[node];
        sum += weights[node];
    }
    if (sum <= PX_D(1.0e-12)) {
        sum = PX_D(0.0);
        for (int node = 0; node < nodes.count; ++node) {
            PX_D area = soil ? nodeLayout.soilArea[node] : nodeLayout.leafArea[node];
            weights[node] = px_nodeSoil(nodes, node) == soil ? area : PX_D(0.0);
            sum += weights[node];
        }
    }
    PX_D value = PX_D(0.0);
    if (!(sum > PX_D(0.0))) return value;
    for (int node = 0; node < nodes.count; ++node) {
        PX_D area = soil ? nodeLayout.soilArea[node] : nodeLayout.leafArea[node];
        if (px_nodeSoil(nodes, node) == soil && area > PX_D(0.0)) value += perNode[node] / area * (weights[node] / sum);
    }
    return value;
}

#endif  // PXS_HOM_ONLY

// 均质冠层 mean lambda（shortwave.cpp），T = PX_R。
PX_FN PX_R pxs_homMean(PX_IN_ARR(PX_R) values[PX_HOM_NODES], bool soilMask, bool sunlitPart, PX_IN_ARR(PX_R) soilArea[PX_HOM_NODES],
                       PX_IN_ARR(PX_R) leafArea[PX_HOM_NODES], PX_IN_ARR(PX_R) sunlitArea[PX_HOM_NODES], PX_IN(PX_R) soilAreaTotal,
                       PX_IN(PX_R) leafAreaTotal)
{
    PX_R weightSum = PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        if (px_homSoil(node) != soilMask || !((soilMask ? soilArea[node] : leafArea[node]) > 0.0)) continue;
        weightSum += sunlitPart ? sunlitArea[node] : ((soilMask ? soilArea[node] : leafArea[node]) - sunlitArea[node]);
    }
    bool fallback = !(weightSum > 1e-12);
    PX_R total = PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        if (px_homSoil(node) != soilMask || !((soilMask ? soilArea[node] : leafArea[node]) > 0.0)) continue;
        PX_R area = soilMask ? soilArea[node] : leafArea[node];
        PX_R weight = fallback ? area : (sunlitPart ? sunlitArea[node] : (area - sunlitArea[node]));
        total += values[node] / area * weight;
    }
    PX_R normalizer = fallback ? (soilMask ? soilAreaTotal : leafAreaTotal) : weightSum;
    return normalizer > 0.0 ? total / normalizer : PX_R(0.0);
}

// 均质 hom3 的逐光谱组组分吸收（shortwave.cpp shortwaveComponents<T>，LAI = 0 为裸土）。T = PX_R：C++ double 与 Ad（同化对 LAI、
// 土壤光谱求导）、GLSL float 共用；PXS_SOIL 返回 PX_R 可转换的值。表达式与原模板逐字相同。
PX_FN PxsComponents pxs_homComponents(PXS_PARAM, PX_IN(PxsSun) sun, PX_IN(PX_R) lai, PX_D globalShortwave, PX_D diffuseFraction, PX_D szaDeg,
                                      bool sunlit)
{
    PxsComponents res = pxs_zero();
    if (!(globalShortwave > PX_D(0.0)) || sun.bins == 0 || !(sun.directTotal > PX_D(0.0)) || !(sun.diffuseTotal > PX_D(0.0))) return res;
    bool lit = sunlit && szaDeg < PX_D(90.0);
    PX_D fraction = diffuseFraction;
    if (!lit) fraction = PX_D(1.0);
    PX_D extinction = PX_D(PX_LEAF_G) / PX_DMAX(PX_DCOS(PX_DMIN(szaDeg, PX_D(85.0)) * PX_D(PX_PI) / PX_D(180.0)), PX_D(1e-6));
    PX_D directScale = globalShortwave * (PX_D(1.0) - fraction) / sun.directTotal;
    PX_D diffuseScale = globalShortwave * fraction / sun.diffuseTotal;
    if (!(lai > 0.0)) {
        // 裸地：只有土壤吸收。
        PX_R directSoil = PX_R(0.0);
        PX_R diffuseSoil = PX_R(0.0);
        PX_R absorbed = PX_R(0.0);
        PX_D incident = PX_D(0.0);
        for (int bin = 0; bin < sun.bins; ++bin) {
            PX_D esun = lit ? directScale * PXS_DIRECT(bin) : PX_D(0.0);
            PX_D esky = diffuseScale * PXS_DIFFUSE(bin);
            PX_R soil = PX_CLAMP(PX_R(PXS_SOIL(bin)), 0.0, 1.0);
            PX_R direct = esun * (PX_R(1.0) - soil);
            PX_R diffuse = esky * (PX_R(1.0) - soil);
            directSoil += direct;
            diffuseSoil += diffuse;
            absorbed += direct + diffuse;
            incident += esun + esky;
        }
        res.soilDirect = directSoil;
        res.soilDiffuseSun = diffuseSoil;
        res.soilDiffuseShade = diffuseSoil;
        res.soilMean = diffuseSoil;
        res.soilSunlitFraction = PX_R(lit ? 1.0 : 0.0);
        res.absorbed = absorbed;
        res.incident = PX_R(incident);
        return res;
    }
    PxHom nodes = px_homBuild(PX_MAX(lai, 0.0));
    PX_R beam[PX_HOM_NODES];
    PX_R sky[PX_HOM_NODES];
    for (int node = 0; node < PX_HOM_NODES; ++node) { beam[node] = PX_R(0.0); sky[node] = PX_R(0.0); }
    if (lit) px_homSplit(nodes, szaDeg, beam);
    PX_R skySum = PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        sky[node] = nodes.escape[node] * nodes.capacity[node];
        skySum += sky[node];
    }
    PX_R beamArrivals[2 * PX_HOM_NODES];
    PX_R skyArrivals[2 * PX_HOM_NODES];
    for (int k = 0; k < 2 * PX_HOM_NODES; ++k) { beamArrivals[k] = PX_R(0.0); skyArrivals[k] = PX_R(0.0); }
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        beamArrivals[2 * node + 1] = beam[node];
        if (skySum > 0.0) skyArrivals[2 * node + 1] = sky[node] / skySum;
    }
    PX_R soilArea[PX_HOM_NODES];
    PX_R leafArea[PX_HOM_NODES];
    PX_R sunlitArea[PX_HOM_NODES];
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        soilArea[node] = PX_R(0.0);
        leafArea[node] = PX_R(0.0);
        sunlitArea[node] = PX_R(0.0);
        if (px_homSoil(node)) {
            soilArea[node] = nodes.capacity[node];
            sunlitArea[node] = lit ? PX_MIN(beam[node], soilArea[node]) : PX_R(0.0);
        } else {
            leafArea[node] = nodes.capacity[node] / (4.0 * PX_LEAF_G);
            sunlitArea[node] = lit ? PX_MIN(beam[node] / extinction, leafArea[node]) : PX_R(0.0);
        }
    }
    PX_R soilSunlit = PX_R(0.0);
    PX_R laiSunlit = PX_R(0.0);
    PX_R soilAreaTotal = PX_R(0.0);
    PX_R leafAreaTotal = PX_R(0.0);
    for (int node = 0; node < PX_HOM_NODES; ++node) {
        if (px_homSoil(node)) { soilSunlit += sunlitArea[node]; soilAreaTotal += soilArea[node]; }
        else { laiSunlit += sunlitArea[node]; leafAreaTotal += leafArea[node]; }
    }
    res.soilSunlitFraction = soilSunlit;
    res.laiSunlit = laiSunlit;
    PX_D incident = PX_D(0.0);
    for (int bin = 0; bin < sun.bins; ++bin) {
        PX_D esun = lit ? directScale * PXS_DIRECT(bin) : PX_D(0.0);
        PX_D esky = diffuseScale * PXS_DIFFUSE(bin);
        PX_D rho = PX_DCLAMP(PXS_RHO(bin), PX_D(0.0), PX_D(1.0));
        PX_D tau = PX_DMIN(PX_DCLAMP(PXS_TAU(bin), PX_D(0.0), PX_D(1.0)), PX_D(1.0) - rho);
        PX_R soil = PX_CLAMP(PX_R(PXS_SOIL(bin)), 0.0, 1.0);
        // homAbsorbedPair（radiosity.cpp）：一次消元、两列右端项（光束、天空）。
        PX_R scatter[PX_HOM_STATES][2 * PX_HOM_NODES];
        px_homScatter(soil, PX_R((PX_D(2.0) * rho + tau) / PX_D(3.0)), PX_R((rho + PX_D(2.0) * tau) / PX_D(3.0)), scatter);
        PX_R rhs[PX_HOM_STATES][4];
        for (int state = 0; state < PX_HOM_STATES; ++state)
            for (int c = 0; c < 4; ++c) rhs[state][c] = PX_R(0.0);
        for (int state = 0; state < PX_HOM_STATES; ++state)
            for (int arrival = 0; arrival < 2 * PX_HOM_NODES; ++arrival) {
                rhs[state][0] += scatter[state][arrival] * beamArrivals[arrival];
                rhs[state][1] += scatter[state][arrival] * skyArrivals[arrival];
            }
        PX_R matrix[PX_HOM_STATES][PX_HOM_STATES];
        px_homSystem(nodes, scatter, matrix);
        px_solve5(matrix, rhs, 2);
        PX_R beamFirst[PX_HOM_NODES];
        PX_R beamTotal[PX_HOM_NODES];
        PX_R skyFirst[PX_HOM_NODES];
        PX_R skyTotal[PX_HOM_NODES];
        for (int node = 0; node < PX_HOM_NODES; ++node) {
            PX_R absorptivity = px_homSoil(node) ? PX_R(1.0) - soil : PX_R(PX_D(1.0) - rho - tau);
            beamFirst[node] = (beamArrivals[2 * node] + beamArrivals[2 * node + 1]) * absorptivity;
            skyFirst[node] = (skyArrivals[2 * node] + skyArrivals[2 * node + 1]) * absorptivity;
            PX_R incidentA = PX_R(0.0);
            PX_R incidentB = PX_R(0.0);
            for (int state = 0; state < PX_HOM_STATES; ++state) {
                PX_R weight = nodes.arrive[state][2 * node] + nodes.arrive[state][2 * node + 1];
                incidentA += rhs[state][0] * weight;
                incidentB += rhs[state][1] * weight;
            }
            beamTotal[node] = incidentA * absorptivity;
            skyTotal[node] = incidentB * absorptivity;
        }
        PX_R direct[PX_HOM_NODES];
        PX_R diffuse[PX_HOM_NODES];
        PX_R directSoilBand = PX_R(0.0);
        PX_R directLeafBand = PX_R(0.0);
        for (int node = 0; node < PX_HOM_NODES; ++node) {
            direct[node] = esun * beamFirst[node];
            diffuse[node] = esun * beamTotal[node] + esky * (skyFirst[node] + skyTotal[node]);
            res.absorbed += direct[node] + diffuse[node];
            if (px_homSoil(node)) directSoilBand += direct[node];
            else directLeafBand += direct[node];
        }
        incident += esun + esky;
        res.soilDirect += soilSunlit > 1e-12 ? directSoilBand / soilSunlit : PX_R(0.0);
        res.leafDirect += laiSunlit > 1e-12 ? directLeafBand / laiSunlit : PX_R(0.0);
        PX_R soilSunBand = pxs_homMean(diffuse, true, true, soilArea, leafArea, sunlitArea, soilAreaTotal, leafAreaTotal);
        PX_R soilShadeBand = pxs_homMean(diffuse, true, false, soilArea, leafArea, sunlitArea, soilAreaTotal, leafAreaTotal);
        PX_R leafSunBand = pxs_homMean(diffuse, false, true, soilArea, leafArea, sunlitArea, soilAreaTotal, leafAreaTotal);
        PX_R leafShadeBand = pxs_homMean(diffuse, false, false, soilArea, leafArea, sunlitArea, soilAreaTotal, leafAreaTotal);
        res.soilDiffuseSun += soilSunBand;
        res.soilDiffuseShade += soilShadeBand;
        res.leafDiffuseSun += leafSunBand;
        res.leafDiffuseShade += leafShadeBand;
        PX_R soilSum = PX_R(0.0);
        PX_R leafSum = PX_R(0.0);
        for (int node = 0; node < PX_HOM_NODES; ++node) {
            if (px_homSoil(node)) soilSum += diffuse[node];
            else leafSum += diffuse[node];
        }
        PX_R soilMeanBand = soilAreaTotal > 0.0 ? soilSum / soilAreaTotal : PX_R(0.0);
        PX_R leafMeanBand = leafAreaTotal > 0.0 ? leafSum / leafAreaTotal : PX_R(0.0);
        res.soilMean += soilMeanBand;
        res.leafMean += leafMeanBand;
        PX_D photons = PXS_PHOTON(bin);
        if (photons > PX_D(0.0)) {
            res.parLeafDirect += (laiSunlit > 1e-12 ? directLeafBand / laiSunlit : PX_R(0.0)) * photons;
            res.parLeafDiffuse += leafMeanBand * photons;
            res.parLeafDiffuseSun += leafSunBand * photons;
            res.parLeafDiffuseShade += leafShadeBand * photons;
        }
    }
    res.incident = PX_R(incident);
    return res;
}

#ifndef PXS_HOM_ONLY
// 逐光谱组的组分吸收。structured = false：均质 hom3（shortwaveComponents<double>，LAI = 0 为裸土）；
// structured = true：垄行 row3 / 树冠 crown2（structuredShortwaveComponents；LAI = 0 或节点不足时与均质相同）。
PX_FN PxsComponents pxs_components(PXS_PARAM, PX_IN(PxsSun) sun, bool structured, PX_IN(PxStructure) structure, PX_IN(PxNodes) structuredNodes,
                                   PX_D lai, PX_D globalShortwave, PX_D diffuseFraction, PX_D szaDeg, PX_D saaDeg, bool sunlit)
{
    PxsComponents res = pxs_zero();
    if (!(globalShortwave > PX_D(0.0)) || sun.bins == 0 || !(sun.directTotal > PX_D(0.0)) || !(sun.diffuseTotal > PX_D(0.0))) return res;
    bool useNodes = structured && lai > PX_D(0.0) && structuredNodes.count >= 2;
    if (!useNodes) return pxs_homComponents(PXS_ARG, sun, PX_R(lai), globalShortwave, diffuseFraction, szaDeg, sunlit);
    bool lit = sunlit && szaDeg < PX_D(90.0);
    PX_D fraction = diffuseFraction;
    if (!lit) fraction = PX_D(1.0);
    PX_D directScale = globalShortwave * (PX_D(1.0) - fraction) / sun.directTotal;
    PX_D diffuseScale = globalShortwave * fraction / sun.diffuseTotal;
    PX_D incident = PX_D(0.0);
    // ---- 垄行 / 树冠（structured_shortwave.cpp）
    PxsLayout nodeLayout = pxs_layout(structure, structuredNodes, lai, szaDeg, saaDeg, lit);
    PX_D beamArrivals[2 * PX_S_NODES];
    PX_D skyArrivals[2 * PX_S_NODES];
    for (int k = 0; k < 2 * PX_S_NODES; ++k) { beamArrivals[k] = PX_D(0.0); skyArrivals[k] = PX_D(0.0); }
    for (int node = 0; node < structuredNodes.count; ++node) beamArrivals[2 * node + 1] = nodeLayout.beam[node];
    {
        // structuredSkyArrivals
        PX_D sum = PX_D(0.0);
        for (int node = 0; node < structuredNodes.count; ++node) sum += structuredNodes.escape[node] * structuredNodes.capacity[node];
        if (sum > PX_D(0.0))
            for (int node = 0; node < structuredNodes.count; ++node)
                skyArrivals[2 * node + 1] = structuredNodes.escape[node] * structuredNodes.capacity[node] / sum;
    }
    res.soilSunlitFraction = nodeLayout.soilSunlit;
    res.laiSunlit = nodeLayout.laiSunlit;
    for (int bin = 0; bin < sun.bins; ++bin) {
        PX_D esun = lit ? directScale * PXS_DIRECT(bin) : PX_D(0.0);
        PX_D esky = diffuseScale * PXS_DIFFUSE(bin);
        PX_D rho = PX_DCLAMP(PXS_RHO(bin), PX_D(0.0), PX_D(1.0));
        PX_D tau = PX_DMIN(PX_DCLAMP(PXS_TAU(bin), PX_D(0.0), PX_D(1.0)), PX_D(1.0) - rho);
        PX_D soil = PX_DCLAMP(PXS_SOIL(bin), PX_D(0.0), PX_D(1.0));
        // structuredAbsorbedPair → absorbedColumns（两列）
        PX_D scatter[PX_S_STATES][2 * PX_S_NODES];
        px_nodesScatter(structuredNodes, soil, (PX_D(2.0) * rho + tau) / PX_D(3.0), (rho + PX_D(2.0) * tau) / PX_D(3.0), scatter);
        PX_D rhs[PX_S_STATES][4];
        for (int state = 0; state < PX_S_STATES; ++state)
            for (int c = 0; c < 4; ++c) rhs[state][c] = PX_D(0.0);
        for (int state = 0; state < structuredNodes.states; ++state) {
            PX_D valueA = PX_D(0.0);
            PX_D valueB = PX_D(0.0);
            for (int arrival = 0; arrival < 2 * structuredNodes.count; ++arrival) {
                valueA += scatter[state][arrival] * beamArrivals[arrival];
                valueB += scatter[state][arrival] * skyArrivals[arrival];
            }
            rhs[state][0] = valueA;
            rhs[state][1] = valueB;
        }
        PX_D matrix[PX_S_STATES][PX_S_STATES];
        px_nodesSystem(structuredNodes, scatter, matrix);
        px_solveSmall(matrix, rhs, structuredNodes.states, 2);
        PX_D soilAbsorptivity = PX_D(1.0) - soil;
        PX_D leafAbsorptivity = PX_D(1.0) - rho - tau;
        PX_D diffuse[PX_S_NODES];
        for (int node = 0; node < PX_S_NODES; ++node) diffuse[node] = PX_D(0.0);
        PX_D directSoil = PX_D(0.0);
        PX_D directLeaf = PX_D(0.0);
        PX_D soilSum = PX_D(0.0);
        PX_D leafSum = PX_D(0.0);
        for (int node = 0; node < structuredNodes.count; ++node) {
            PX_D absorptivity = px_nodeSoil(structuredNodes, node) ? soilAbsorptivity : leafAbsorptivity;
            PX_D beamFirst = (beamArrivals[2 * node] + beamArrivals[2 * node + 1]) * absorptivity;
            PX_D skyFirst = (skyArrivals[2 * node] + skyArrivals[2 * node + 1]) * absorptivity;
            PX_D incidentA = PX_D(0.0);
            PX_D incidentB = PX_D(0.0);
            for (int state = 0; state < structuredNodes.states; ++state) {
                incidentA += rhs[state][0] * (structuredNodes.arrive[state][2 * node] + structuredNodes.arrive[state][2 * node + 1]);
                incidentB += rhs[state][1] * (structuredNodes.arrive[state][2 * node] + structuredNodes.arrive[state][2 * node + 1]);
            }
            PX_D beamTotal = incidentA * absorptivity;
            PX_D skyTotal = incidentB * absorptivity;
            PX_D direct = esun * beamFirst;
            diffuse[node] = esun * beamTotal + esky * (skyFirst + skyTotal);
            res.absorbed += direct + diffuse[node];
            if (px_nodeSoil(structuredNodes, node)) { directSoil += direct; soilSum += diffuse[node]; }
            else { directLeaf += direct; leafSum += diffuse[node]; }
        }
        incident += esun + esky;
        PX_D leafDirectBand = nodeLayout.laiSunlit > PX_D(1e-12) ? directLeaf / nodeLayout.laiSunlit : PX_D(0.0);
        res.soilDirect += nodeLayout.soilSunlit > PX_D(1e-12) ? directSoil / nodeLayout.soilSunlit : PX_D(0.0);
        res.leafDirect += leafDirectBand;
        PX_D soilSun = pxs_structuredMean(structuredNodes, nodeLayout, diffuse, true, true);
        PX_D soilShade = pxs_structuredMean(structuredNodes, nodeLayout, diffuse, true, false);
        PX_D leafSun = pxs_structuredMean(structuredNodes, nodeLayout, diffuse, false, true);
        PX_D leafShade = pxs_structuredMean(structuredNodes, nodeLayout, diffuse, false, false);
        res.soilDiffuseSun += soilSun;
        res.soilDiffuseShade += soilShade;
        res.leafDiffuseSun += leafSun;
        res.leafDiffuseShade += leafShade;
        PX_D soilMean = nodeLayout.soilTotal > PX_D(0.0) ? soilSum / nodeLayout.soilTotal : PX_D(0.0);
        PX_D leafMean = nodeLayout.leafTotal > PX_D(0.0) ? leafSum / nodeLayout.leafTotal : PX_D(0.0);
        res.soilMean += soilMean;
        res.leafMean += leafMean;
        PX_D photons = PXS_PHOTON(bin);
        if (photons > PX_D(0.0)) {
            res.parLeafDirect += leafDirectBand * photons;
            res.parLeafDiffuse += leafMean * photons;
            res.parLeafDiffuseSun += leafSun * photons;
            res.parLeafDiffuseShade += leafShade * photons;
        }
    }
    res.incident = incident;
    return res;
}

// ==========================================================================
// 统计锥复合地形（cone_energy.cpp）
// ==========================================================================
// 锥形表（与太阳无关，按锥形缓存，terrain_cones.cpp coneShapePart）：
#define PXS_SHAPE_COMPOUND 0
#define PXS_SHAPE_HEIGHT 1
#define PXS_SHAPE_RADIUS 2
#define PXS_SHAPE_DENSITY 3
#define PXS_SHAPE_AREA 4
#define PXS_SHAPE_SLOPE 17
#define PXS_SHAPE_ASPECT 30
#define PXS_SHAPE_SKY 43
#define PXS_SHAPE_FACTORS 56
#define PXS_SHAPE_STRIDE 225
#define PXS_PATCHES 13
#define PXS_FACTOR(i, j) PXS_SHAPE(PXS_SHAPE_FACTORS + (i) * PXS_PATCHES + (j))

// 一个时次的面元群（ConeRadiation 的数值部分；节点集 0 = 平地，1 = 锥面）。
struct PxsCone {
    bool compound;
    int count;
    bool present;          // 有冠层（ConePatch hasCanopy）
    bool structured;       // 垄行 / 树冠（否则 hom3）
    PX_D area[PXS_PATCHES];
    PX_D direct[PXS_PATCHES];
    PX_D sky[PXS_PATCHES];
    PX_D lai[PXS_PATCHES];
    PX_D zenith[PXS_PATCHES];
    PX_D azimuth[PXS_PATCHES];
    PX_D visibility[PXS_PATCHES];
    PX_D rowAzimuth[PXS_PATCHES];
    PX_D crownDensity[PXS_PATCHES];   // 锥面树冠密度乘 cos β
    PX_D full[PXS_PATCHES][4];
    PX_D dark[PXS_PATCHES][4];
    PX_D weights[4];
};

// terrain_exchange._mount_projection（outside = true 的标量版）。
PX_FN PX_D pxs_mountProjection(PX_D dh, PX_D radius, PX_D density, PX_D tangent)
{
    if (dh <= PX_D(0.0)) return PX_D(0.0);
    PX_D length = dh * tangent;
    if (length < radius) length = radius;
    PX_D gamma = PX_DASIN(radius / length);
    if (length <= radius) return PX_D(0.0);
    return density * (PX_D(1.0) / PX_DTAN(gamma) + gamma + (-PX_D(PX_PI) / PX_D(2.0))) * radius * radius;
}

// 面元群的平面通量权重（cone_energy.cpp planeWeights，lit 时 nodeLayout 可用于长波）。
PX_FN void pxs_planeWeights(bool present, bool structured, PX_IN(PxStructure) structure, PX_IN(PxNodes) nodes, PX_D lai, PX_D zenith,
                            PX_D azimuth, bool sunlit, PX_OUT_ARR(PX_D) res[4])
{
    bool lit = sunlit && zenith < PX_D(90.0);
    if (!present) {
        res[0] = lit ? PX_D(1.0) : PX_D(0.0);
        res[1] = lit ? PX_D(0.0) : PX_D(1.0);
        res[2] = PX_D(0.0);
        res[3] = PX_D(0.0);
        return;
    }
    if (structured) {
        PxsLayout l = pxs_layout(structure, nodes, lai, zenith, azimuth, lit);
        res[0] = l.soilSunlit;
        res[1] = PX_D(1.0) - l.soilSunlit;
        res[2] = l.laiSunlit;
        res[3] = l.leafTotal - l.laiSunlit;
        return;
    }
    PxHom hom = px_homBuild(lai);
    PX_D beam[PX_HOM_NODES];
    for (int i = 0; i < PX_HOM_NODES; ++i) beam[i] = PX_D(0.0);
    if (lit) px_homSplit(hom, PX_DMIN(zenith, PX_D(89.9)), beam);
    PX_D extinction = PX_D(PX_LEAF_G) / PX_DCOS(PX_DMIN(zenith, PX_D(85.0)) * PX_DEG);
    PX_D soil = PX_D(0.0);
    PX_D leaf = PX_D(0.0);
    PX_D total = PX_D(0.0);
    for (int i = 0; i < PX_HOM_NODES; ++i) {
        if (px_homSoil(i)) soil += PX_DMIN(beam[i], hom.capacity[i]);
        else {
            PX_D area = hom.capacity[i] / (PX_D(4.0) * PX_D(PX_LEAF_G));
            leaf += PX_DMIN(beam[i] / extinction, area);
            total += area;
        }
    }
    res[0] = soil;
    res[1] = PX_D(1.0) - soil;
    res[2] = leaf;
    res[3] = total - leaf;
}

// 一个时次的面元群：coneEnergyGeometry 中与太阳有关的部分 + buildConeRadiation（锥面冠层按 cos β 折算）。
// structure 为地类冠层结构（均质 kind = 0），planeNodes / facetNodes 为平地 / 锥面的结构化节点（均质时不用）。
PX_FN PxsCone pxs_conePatches(PXS_SHAPE_PARAM, PX_IN(PxStructure) structure, PX_IN(PxNodes) planeNodes, PX_IN(PxNodes) facetNodes,
                              PX_D lai, PX_D sza, PX_D saa)
{
    PxsCone c;
    c.compound = PXS_SHAPE(PXS_SHAPE_COMPOUND) != PX_D(0.0);
    c.count = c.compound ? PXS_PATCHES : 1;
    PX_D cosine = PX_DMAX(PX_DCOS(sza * PX_DEG), PX_D(0.0));
    PX_D slope[PXS_PATCHES];
    PX_D aspect[PXS_PATCHES];
    for (int k = 0; k < PXS_PATCHES; ++k) {
        c.area[k] = PX_D(0.0);
        c.direct[k] = PX_D(0.0);
        c.sky[k] = PX_D(0.0);
        c.visibility[k] = PX_D(0.0);
        slope[k] = PX_D(0.0);
        aspect[k] = PX_D(0.0);
        c.lai[k] = PX_D(0.0);
        c.zenith[k] = PX_D(0.0);
        c.azimuth[k] = PX_D(0.0);
        c.rowAzimuth[k] = structure.rowAzimuth;
        c.crownDensity[k] = structure.crownDensity;
        for (int j = 0; j < 4; ++j) { c.full[k][j] = PX_D(0.0); c.dark[k][j] = PX_D(0.0); }
    }
    if (!c.compound) {
        c.area[0] = PX_D(1.0);
        c.visibility[0] = PX_D(1.0);
        c.sky[0] = PX_D(1.0);
    } else {
        PX_D height = PXS_SHAPE(PXS_SHAPE_HEIGHT);
        PX_D radius = PXS_SHAPE(PXS_SHAPE_RADIUS);
        PX_D density = PXS_SHAPE(PXS_SHAPE_DENSITY);
        PX_D occupied = density * PX_D(PX_PI) * radius * radius;
        for (int k = 0; k < PXS_PATCHES; ++k) {
            c.area[k] = PXS_SHAPE(PXS_SHAPE_AREA + k);
            slope[k] = PXS_SHAPE(PXS_SHAPE_SLOPE + k);
            aspect[k] = PXS_SHAPE(PXS_SHAPE_ASPECT + k);
            c.sky[k] = PXS_SHAPE(PXS_SHAPE_SKY + k);
        }
        PX_D tangent = PX_DTAN(PX_DMIN(PX_DMAX(sza, PX_D(0.0)), PX_D(89.99)) * PX_DEG);
        PX_D shadow = pxs_mountProjection(height, radius, density, tangent);
        c.visibility[0] = PX_DEXP(-shadow / (PX_D(1.0) - occupied));
        for (int k = 1; k < PXS_PATCHES; ++k) c.visibility[k] = shadow > PX_D(1e-12) ? -PX_DEXPM1(-shadow) / shadow : PX_D(1.0);
    }
    PX_D localZenith[PXS_PATCHES];
    for (int k = 0; k < c.count; ++k) {
        PxSlopeDirection local = px_slopeDirection(sza, saa, slope[k], aspect[k]);
        localZenith[k] = local.zenith;
        c.azimuth[k] = local.azimuth;
        c.visibility[k] *= local.facing && sza < PX_D(90.0) ? PX_D(1.0) : PX_D(0.0);
        // 2026-12-15 已核对：这里的 cos i / cos z 不加 px_slopeSunCosine 下限——复合坡面下方按面积加权和归一（比值自洽、不发散），
        // 非复合为平地（比值恒为 1，加下限反而在 sza > 85° 时把平地直射压低）。
        c.direct[k] = PX_DMAX(PX_DCOS(local.zenith * PX_DEG), PX_D(0.0)) * c.visibility[k] / PX_DMAX(cosine, PX_D(1e-8));
    }
    if (cosine <= PX_D(0.0)) {
        for (int k = 0; k < c.count; ++k) c.direct[k] = PX_D(0.0);
    } else if (c.compound) {
        PX_D sum = PX_D(0.0);
        for (int k = 0; k < c.count; ++k) sum += c.area[k] * c.direct[k];
        for (int k = 0; k < c.count; ++k) c.direct[k] /= PX_DMAX(sum, PX_D(1e-12));
    }
    // buildConeRadiation
    PX_D cb = c.compound ? PX_DCOS(slope[1] * PX_DEG) : PX_D(1.0);
    c.present = lai > PX_D(0.0) && !(structure.kind == 2 && !(structure.crownDensity > PX_D(0.0)));
    c.structured = structure.kind != 0;
    for (int k = 0; k < 4; ++k) c.weights[k] = PX_D(0.0);
    for (int k = 0; k < c.count; ++k) {
        bool facet = c.compound && k > 0;
        PxStructure s = structure;
        if (facet && s.kind == 2) s.crownDensity *= cb;
        c.lai[k] = facet ? lai * cb : lai;
        if (structure.kind == 1) s.rowAzimuth = px_slopeDirection(PX_D(90.0), structure.rowAzimuth, slope[k], aspect[k]).azimuth;
        c.rowAzimuth[k] = s.rowAzimuth;
        c.crownDensity[k] = s.crownDensity;
        c.zenith[k] = PX_DMIN(localZenith[k], PX_D(89.0));
        pxs_planeWeights(c.present, c.structured, s, facet ? facetNodes : planeNodes, c.lai[k], c.zenith[k], c.azimuth[k],
                         c.visibility[k] > PX_D(0.0), c.full[k]);
        c.dark[k][0] = PX_D(0.0);
        c.dark[k][1] = c.full[k][0] + c.full[k][1];
        c.dark[k][2] = PX_D(0.0);
        c.dark[k][3] = c.full[k][2] + c.full[k][3];
        for (int j = 0; j < 4; ++j)
            c.weights[j] += c.area[k] * (c.visibility[k] * c.full[k][j] + (PX_D(1.0) - c.visibility[k]) * c.dark[k][j]);
    }
    return c;
}

// 按日照与阴影土叶的面积权重合计直射和漫射吸收。
PX_FN PX_D pxs_absorption(PX_IN(PxsComponents) r, PX_IN_ARR(PX_D) w[4])
{
    return w[0] * (r.soilDirect + r.soilDiffuseSun) + w[1] * r.soilDiffuseShade + w[2] * (r.leafDirect + r.leafDiffuseSun) +
           w[3] * r.leafDiffuseShade;
}

// terrain_energy._densities：零面积的组分取同一材料的平均。
PX_FN void pxs_densities(PX_IN_ARR(PX_D) power[4], PX_IN_ARR(PX_D) weights[4], PX_OUT_ARR(PX_D) res[4])
{
    for (int k = 0; k < 4; ++k) res[k] = weights[k] > PX_D(1e-12) ? power[k] / weights[k] : PX_D(0.0);
    for (int start = 0; start < 4; start += 2) {
        PX_D area = weights[start] + weights[start + 1];
        if (area > PX_D(1e-12)) {
            PX_D mean = (power[start] + power[start + 1]) / area;
            for (int k = start; k < start + 2; ++k)
                if (weights[k] <= PX_D(1e-12)) res[k] = mean;
        }
    }
}

// 锥群短波吸收的结果（ShortwaveAbsorption 中能量平衡用到的字段 + 反照率）。
struct PxsConeShortwave {
    PX_D soilDirect;
    PX_D leafDirect;
    PX_D soilDiffuseSun;
    PX_D soilDiffuseShade;
    PX_D leafDiffuseSun;
    PX_D leafDiffuseShade;
    PX_D soilMean;
    PX_D leafMean;
    PX_D parLeafDirect;
    PX_D parLeafDiffuse;
    PX_D parLeafDiffuseSun;
    PX_D parLeafDiffuseShade;
    PX_D soilSunlitFraction;
    PX_D laiSunlit;
    PX_D albedo;
};

// coneShortwave：各面元按平面闭合求短波（base），复合时加面元群之间的互易漫射交换（unit = 单位漫射响应），按面积合成。
// 面元的平面闭合两遍（base、unit）共用一个调用点（GPU 驱动按调用点内联）。
PX_FN PxsConeShortwave pxs_coneShortwave(PXS_PARAM, PXS_SHAPE_PARAM, PX_IN(PxsSun) sun, PX_IN(PxsCone) r, PX_IN(PxStructure) structure,
                                         PX_IN(PxNodes) planeNodes, PX_IN(PxNodes) facetNodes, PX_D global, PX_D fraction, PX_D sza)
{
    PxsConeShortwave res;
    res.soilDirect = PX_D(0.0);
    res.leafDirect = PX_D(0.0);
    res.soilDiffuseSun = PX_D(0.0);
    res.soilDiffuseShade = PX_D(0.0);
    res.leafDiffuseSun = PX_D(0.0);
    res.leafDiffuseShade = PX_D(0.0);
    res.soilMean = PX_D(0.0);
    res.leafMean = PX_D(0.0);
    res.parLeafDirect = PX_D(0.0);
    res.parLeafDiffuse = PX_D(0.0);
    res.parLeafDiffuseSun = PX_D(0.0);
    res.parLeafDiffuseShade = PX_D(0.0);
    res.albedo = PX_D(0.0);
    int n = r.count;
    PX_D rin = PX_DMAX(global, PX_D(0.0));
    res.soilSunlitFraction = r.weights[0] + r.weights[1] > PX_D(0.0) ? r.weights[0] / (r.weights[0] + r.weights[1]) : PX_D(0.0);
    PX_D laiTotal = r.lai[0];
    res.laiSunlit = r.weights[2] + r.weights[3] > PX_D(0.0) ? laiTotal * r.weights[2] / (r.weights[2] + r.weights[3]) : PX_D(0.0);
    if (!(rin > PX_D(0.0))) return res;
    PX_D horizontalDirect = sza < PX_D(90.0) ? rin * (PX_D(1.0) - fraction) : PX_D(0.0);
    PX_D direct[PXS_PATCHES];
    PX_D diffuse[PXS_PATCHES];
    PxsComponents base[PXS_PATCHES];
    PxsComponents unit[PXS_PATCHES];
    for (int k = 0; k < PXS_PATCHES; ++k) {
        direct[k] = PX_D(0.0);
        diffuse[k] = PX_D(0.0);
        base[k] = pxs_zero();
        unit[k] = pxs_zero();
    }
    for (int k = 0; k < n; ++k) {
        direct[k] = horizontalDirect * r.direct[k];
        diffuse[k] = rin * fraction * r.sky[k];
    }
    int passes = r.compound ? 2 : 1;
    for (int job = 0; job < passes * n; ++job) {
        int k = job % n;
        bool unitPass = job >= n;
        PX_D incoming = PX_DMAX(direct[k] + diffuse[k], PX_D(0.0));
        PX_D share = incoming > PX_D(0.0) ? diffuse[k] / incoming : PX_D(1.0);
        PxStructure s = structure;
        s.rowAzimuth = r.rowAzimuth[k];
        s.crownDensity = r.crownDensity[k];
        bool useNodes = r.present && r.structured;
        PxsComponents result = pxs_components(PXS_ARG, sun, useNodes, s, (r.compound && k > 0) ? facetNodes : planeNodes,
                                              useNodes ? r.lai[k] : (r.present ? r.lai[k] : PX_D(0.0)),
                                              unitPass ? PX_D(1.0) : incoming, unitPass ? PX_D(1.0) : share, r.zenith[k], r.azimuth[k],
                                              r.visibility[k] > PX_D(0.0));
        if (unitPass) unit[k] = result;
        else base[k] = result;
    }
    if (r.compound) {
        PX_D matrix[PXS_PATCHES][PXS_PATCHES];
        PX_D first[PXS_PATCHES];
        for (int k = 0; k < n; ++k) {
            PX_D reflectivity = PX_D(1.0) - pxs_absorption(unit[k], r.full[k]);
            first[k] = direct[k] + diffuse[k] - pxs_absorption(base[k], r.full[k]);
            for (int j = 0; j < n; ++j) matrix[k][j] = (k == j ? PX_D(1.0) : PX_D(0.0)) - reflectivity * PXS_FACTOR(k, j);
        }
        // 13×13 列选主元消元（cone_energy.cpp solve）
        for (int col = 0; col < n; ++col) {
            int p = col;
            for (int i = col + 1; i < n; ++i)
                if (PX_DABS(matrix[i][col]) > PX_DABS(matrix[p][col])) p = i;
            if (p != col) {
                for (int k = 0; k < n; ++k) { PX_D t = matrix[col][k]; matrix[col][k] = matrix[p][k]; matrix[p][k] = t; }
                PX_D t = first[col]; first[col] = first[p]; first[p] = t;
            }
            if (PX_DABS(matrix[col][col]) < PX_D(PX_TINY)) continue;
            for (int i = col + 1; i < n; ++i) {
                PX_D m = matrix[i][col] / matrix[col][col];
                for (int k = col; k < n; ++k) matrix[i][k] -= m * matrix[col][k];
                first[i] -= m * first[col];
            }
        }
        for (int i = n - 1; i >= 0; --i) {
            if (PX_DABS(matrix[i][i]) < PX_D(PX_TINY)) continue;
            PX_D v = first[i];
            for (int k = i + 1; k < n; ++k) v -= matrix[i][k] * first[k];
            first[i] = v / matrix[i][i];
        }
        for (int k = 0; k < n; ++k) {
            PX_D extra = PX_D(0.0);
            for (int j = 0; j < n; ++j) extra += PXS_FACTOR(k, j) * first[j];
            // addScaled
            base[k].soilDirect += extra * unit[k].soilDirect;
            base[k].leafDirect += extra * unit[k].leafDirect;
            base[k].soilDiffuseSun += extra * unit[k].soilDiffuseSun;
            base[k].soilDiffuseShade += extra * unit[k].soilDiffuseShade;
            base[k].leafDiffuseSun += extra * unit[k].leafDiffuseSun;
            base[k].leafDiffuseShade += extra * unit[k].leafDiffuseShade;
            base[k].soilMean += extra * unit[k].soilMean;
            base[k].leafMean += extra * unit[k].leafMean;
            base[k].parLeafDirect += extra * unit[k].parLeafDirect;
            base[k].parLeafDiffuse += extra * unit[k].parLeafDiffuse;
            base[k].parLeafDiffuseSun += extra * unit[k].parLeafDiffuseSun;
            base[k].parLeafDiffuseShade += extra * unit[k].parLeafDiffuseShade;
            base[k].absorbed += extra * unit[k].absorbed;
            base[k].incident += extra * unit[k].incident;
        }
    }
    PX_D directPower[4];
    PX_D diffusePower[4];
    PX_D parDiffuse[4];
    for (int k = 0; k < 4; ++k) { directPower[k] = PX_D(0.0); diffusePower[k] = PX_D(0.0); parDiffuse[k] = PX_D(0.0); }
    PX_D parDirect = PX_D(0.0);
    for (int k = 0; k < n; ++k) {
        PX_D area = r.area[k];
        PX_D vis = r.visibility[k];
        directPower[0] += area * r.full[k][0] * base[k].soilDirect;
        directPower[2] += area * r.full[k][2] * base[k].leafDirect;
        diffusePower[0] += area * vis * r.full[k][0] * base[k].soilDiffuseSun;
        diffusePower[1] += area * (r.full[k][1] * base[k].soilDiffuseShade + (PX_D(1.0) - vis) * r.full[k][0] * base[k].soilDiffuseSun);
        diffusePower[2] += area * vis * r.full[k][2] * base[k].leafDiffuseSun;
        diffusePower[3] += area * (r.full[k][3] * base[k].leafDiffuseShade + (PX_D(1.0) - vis) * r.full[k][2] * base[k].leafDiffuseSun);
        parDirect += area * r.full[k][2] * base[k].parLeafDirect;
        parDiffuse[2] += area * vis * r.full[k][2] * base[k].parLeafDiffuseSun;
        parDiffuse[3] += area * (r.full[k][3] * base[k].parLeafDiffuseShade + (PX_D(1.0) - vis) * r.full[k][2] * base[k].parLeafDiffuseSun);
    }
    PX_D diffuseDensity[4];
    PX_D parDensity[4];
    pxs_densities(diffusePower, r.weights, diffuseDensity);
    pxs_densities(parDiffuse, r.weights, parDensity);
    res.soilDirect = r.weights[0] > PX_D(1e-12) ? directPower[0] / r.weights[0] : PX_D(0.0);
    res.leafDirect = r.weights[2] > PX_D(1e-12) ? directPower[2] / r.weights[2] : PX_D(0.0);
    res.soilDiffuseSun = diffuseDensity[0];
    res.soilDiffuseShade = diffuseDensity[1];
    res.leafDiffuseSun = diffuseDensity[2];
    res.leafDiffuseShade = diffuseDensity[3];
    res.soilMean = (diffusePower[0] + diffusePower[1]) / PX_DMAX(r.weights[0] + r.weights[1], PX_D(1e-12));
    res.leafMean = (diffusePower[2] + diffusePower[3]) / PX_DMAX(r.weights[2] + r.weights[3], PX_D(1e-12));
    res.parLeafDirect = parDirect / PX_DMAX(r.weights[2], PX_D(1e-12));
    res.parLeafDiffuseSun = parDensity[2];
    res.parLeafDiffuseShade = parDensity[3];
    res.parLeafDiffuse = (parDiffuse[0] + parDiffuse[1] + parDiffuse[2] + parDiffuse[3]) / PX_DMAX(r.weights[2] + r.weights[3], PX_D(1e-12));
    PX_D directIncident = PX_D(0.0);
    PX_D externalDiffuse = PX_D(0.0);
    for (int k = 0; k < n; ++k) {
        directIncident += r.area[k] * direct[k];
        externalDiffuse += r.area[k] * diffuse[k];
    }
    PX_D absorbed = directPower[0] + directPower[2] + diffusePower[0] + diffusePower[1] + diffusePower[2] + diffusePower[3];
    PX_D externalTotal = directIncident + externalDiffuse;
    res.albedo = externalTotal > PX_D(0.0) ? PX_D(1.0) - absorbed / PX_DMAX(externalTotal, PX_D(1e-12)) : PX_D(0.0);
    return res;
}

// ==========================================================================
// 统计锥的长波 4×5 线性算子（cone_energy.cpp coneLongwave / ConeLongwaveLinear，2026-12-12）
// 吸收 = A · [max(L↓, 0), σTss⁴, σTsh⁴, σTls⁴, σTlh⁴]。各面元的平面闭合与面元群交换都是线性方程组，按单位输入逐列求出。
// 这里直接以 x = σT⁴ 为输入（不经过温度与 σ 的往返），与 ConeLongwaveLinear 的矩阵只差舍入（pixel_shortwave_check 比较相对差）。
// ==========================================================================

// 垄行 / 树冠平面闭合的长波吸收（structured_canopy.cpp structuredLongwave，tirteb_radiation.longwave）：各向同性下行长波 sky 与
// 各节点在四组分温度下的发射，返回每单位组分面积的吸收 [光照土壤, 阴影土壤, 光照叶片, 阴影叶片]。运算顺序与原实现相同。
PX_FN void pxs_structuredLongwave(PX_IN(PxNodes) nodes, PX_IN(PxsLayout) nodeLayout, PX_D leafEmissivity, PX_D soilEmissivity, PX_D sky,
                                  PX_D soilSunlitTemperature, PX_D soilShadedTemperature, PX_D leafSunlitTemperature,
                                  PX_D leafShadedTemperature, PX_D sigma, PX_OUT_ARR(PX_D) res[4])
{
    PX_D es = PX_DMAX(soilEmissivity, PX_D(0.0));
    PX_D el = PX_DMAX(leafEmissivity, PX_D(0.0));
    PX_D tss = PX_POW4(soilSunlitTemperature);
    PX_D tsh = PX_POW4(soilShadedTemperature);
    PX_D tls = PX_POW4(leafSunlitTemperature);
    PX_D tlh = PX_POW4(leafShadedTemperature);
    PX_D sources[PX_S_STATES];
    for (int k = 0; k < PX_S_STATES; ++k) sources[k] = PX_D(0.0);
    for (int node = 0; node < nodes.count; ++node) {
        PX_D area = nodeLayout.soilArea[node] + nodeLayout.leafArea[node];
        PX_D share = area > PX_D(0.0) ? nodeLayout.sunlitArea[node] / area : PX_D(0.0);
        PX_D exitance = (px_nodeSoil(nodes, node) ? es * (share * tss + (PX_D(1.0) - share) * tsh)
                                                   : el * (share * tls + (PX_D(1.0) - share) * tlh)) * sigma / PX_D(PX_PI);
        PX_D power = PX_D(PX_PI) * nodes.capacity[node] * exitance;
        if (px_nodeSoil(nodes, node)) sources[node] += power;
        else {
            sources[node] += PX_D(0.5) * power;
            sources[px_nodeDown(nodes, node)] += PX_D(0.5) * power;
        }
    }
    PX_D arrivals[2 * PX_S_NODES];
    px_nodesSkyArrivals(nodes, arrivals);
    for (int k = 0; k < 2 * PX_S_NODES; ++k) arrivals[k] *= sky;
    PX_D scatter[PX_S_STATES][2 * PX_S_NODES];
    px_nodesScatter(nodes, PX_D(1.0) - es, PX_D(2.0) * (PX_D(1.0) - el) / PX_D(3.0), (PX_D(1.0) - el) / PX_D(3.0), scatter);
    PX_D first[PX_S_NODES];
    PX_D total[PX_S_NODES];
    px_nodesAbsorbedScatter(nodes, scatter, es, el, arrivals, sources, true, first, total);
    PX_D absorbed[PX_S_NODES];
    for (int node = 0; node < PX_S_NODES; ++node) absorbed[node] = PX_D(0.0);
    for (int node = 0; node < nodes.count; ++node) absorbed[node] = first[node] + total[node];
    res[0] = pxs_structuredMean(nodes, nodeLayout, absorbed, true, true);
    res[1] = pxs_structuredMean(nodes, nodeLayout, absorbed, true, false);
    res[2] = pxs_structuredMean(nodes, nodeLayout, absorbed, false, true);
    res[3] = pxs_structuredMean(nodes, nodeLayout, absorbed, false, false);
}

// 锥群长波算子用（x[0..3] 取 0 / 1 的单位输入）：温度取 x、σ = 1（x⁴ = x，运算与 pxs_structuredLongwave 相同）。
PX_FN void pxs_structuredLongwaveX(PX_IN(PxNodes) nodes, PX_IN(PxsLayout) nodeLayout, PX_D leafEmissivity, PX_D soilEmissivity, PX_D sky,
                                   PX_IN_ARR(PX_D) x[4], PX_OUT_ARR(PX_D) res[4])
{
    pxs_structuredLongwave(nodes, nodeLayout, leafEmissivity, soilEmissivity, sky, x[0], x[1], x[2], x[3], PX_D(1.0), res);
}

// 均质 hom3 的长波（单位输入：温度取 0 / 1、σ = 1，即逐列的单位 σT⁴；pixel_canopy.h px_homLongwave）。
PX_FN void pxs_homLongwaveX(PX_D lai, PX_D leafEmissivity, PX_D soilEmissivity, PX_D sky, PX_IN_ARR(PX_D) x[4], PX_D sunZenithDeg, bool sunlit,
                            PX_OUT_ARR(PX_D) res[4])
{
    PxFour f = px_homLongwave(px_homBuild(lai), leafEmissivity, soilEmissivity, sky, x[0], x[1], x[2], x[3], sunZenithDeg, sunlit, PX_D(1.0));
    res[0] = f.soilSun;
    res[1] = f.soilShade;
    res[2] = f.leafSun;
    res[3] = f.leafShade;
}

// coneLongwave（cone_energy.cpp，CPU 正向与 GPU 前置核共用；每个面元按光照 / 阴影、下行 0 / 1 四次平面闭合，共用一个调用点）。
// 温度 t[4] 与 σ：垄行 / 树冠与发射项用 sigma；hom3 用 homSigma 与温度缩放 homScale（CPU：引擎 σ，TiRT 对照的 σ 经缩放温度
// 实现；GPU 的 σT⁴ 输入版本三者都取 1）。
PX_FN void pxs_coneLongwave(PXS_SHAPE_PARAM, PX_IN(PxsCone) r, PX_IN(PxStructure) structure, PX_IN(PxNodes) planeNodes,
                            PX_IN(PxNodes) facetNodes, PX_D leafEmissivity, PX_D soilEmissivity, PX_D skyIrradiance, PX_IN_ARR(PX_D) t[4],
                            PX_D sigma, PX_D homSigma, PX_D homScale, PX_OUT_ARR(PX_D) res[4])
{
    int n = r.count;
    PX_D sky = PX_DMAX(skyIrradiance, PX_D(0.0));
    PX_D emission[4];
    emission[0] = sigma * soilEmissivity * PX_POW4(t[0]);
    emission[1] = sigma * soilEmissivity * PX_POW4(t[1]);
    emission[2] = sigma * PX_D(2.0) * leafEmissivity * PX_POW4(t[2]);
    emission[3] = sigma * PX_D(2.0) * leafEmissivity * PX_POW4(t[3]);
    PX_D p0[PXS_PATCHES][4];
    PX_D p1[PXS_PATCHES][4];
    PX_D source[PXS_PATCHES];
    PX_D reflection[PXS_PATCHES];
    for (int k = 0; k < PXS_PATCHES; ++k) {
        source[k] = PX_D(0.0);
        reflection[k] = PX_D(0.0);
        for (int c = 0; c < 4; ++c) { p0[k][c] = PX_D(0.0); p1[k][c] = PX_D(0.0); }
    }
    // 4 个变体：0 光照 / 下行 0，1 光照 / 下行 1，2 阴影 / 下行 0，3 阴影 / 下行 1；p0 为下行 0 的响应，p1 为单位下行的增量。
    for (int job = 0; job < 4 * n; ++job) {
        int k = job / 4;
        int variant = job % 4;
        bool lit = variant < 2;
        PX_D irradiance = (variant % 2 == 1) ? PX_D(1.0) : PX_D(0.0);
        PX_D weight = lit ? r.visibility[k] : PX_D(1.0) - r.visibility[k];
        bool evaluated = lit ? r.visibility[k] > PX_D(0.0) : r.visibility[k] < PX_D(1.0);
        PX_D a[4];
        for (int c = 0; c < 4; ++c) a[c] = PX_D(0.0);
        if (evaluated) {
            if (!r.present) {
                a[0] = soilEmissivity * irradiance;
                a[1] = soilEmissivity * irradiance;
            } else if (r.structured) {
                PxStructure s = structure;
                s.rowAzimuth = r.rowAzimuth[k];
                s.crownDensity = r.crownDensity[k];
                bool facet = r.compound && k > 0;
                PxsLayout nodeLayout = pxs_layout(s, facet ? facetNodes : planeNodes, r.lai[k], r.zenith[k], r.azimuth[k], lit);
                pxs_structuredLongwave(facet ? facetNodes : planeNodes, nodeLayout, leafEmissivity, soilEmissivity, irradiance, t[0], t[1], t[2],
                                       t[3], sigma, a);
            } else {
                PxFour f = px_homLongwave(px_homBuild(r.lai[k]), leafEmissivity, soilEmissivity, irradiance, homScale * t[0], homScale * t[1],
                                          homScale * t[2], homScale * t[3], r.zenith[k], lit, homSigma);
                a[0] = f.soilSun;
                a[1] = f.soilShade;
                a[2] = f.leafSun;
                a[3] = f.leafShade;
            }
        }
        for (int c = 0; c < 4; ++c) {
            PX_D term = evaluated ? weight * (lit ? r.full[k][c] : r.dark[k][c]) * a[c] : PX_D(0.0);
            if (variant % 2 == 0) p0[k][c] += term;
            else p1[k][c] += term;
        }
    }
    for (int k = 0; k < n; ++k) {
        PX_D emitted = PX_D(0.0);
        PX_D sum0 = PX_D(0.0);
        PX_D sum1 = PX_D(0.0);
        for (int c = 0; c < 4; ++c) {
            p1[k][c] = p1[k][c] - p0[k][c];
            emitted += (r.visibility[k] * r.full[k][c] + (PX_D(1.0) - r.visibility[k]) * r.dark[k][c]) * emission[c];
            sum0 += p0[k][c];
            sum1 += p1[k][c];
        }
        source[k] = emitted - sum0;
        reflection[k] = PX_D(1.0) - sum1;
    }
    PX_D incident[PXS_PATCHES];
    for (int k = 0; k < PXS_PATCHES; ++k) incident[k] = PX_D(0.0);
    if (r.compound) {
        PX_D matrix[PXS_PATCHES][PXS_PATCHES];
        PX_D rhs[PXS_PATCHES];
        for (int k = 0; k < n; ++k) {
            rhs[k] = source[k] + reflection[k] * r.sky[k] * sky;
            for (int j = 0; j < n; ++j) matrix[k][j] = (k == j ? PX_D(1.0) : PX_D(0.0)) - reflection[k] * PXS_FACTOR(k, j);
        }
        for (int col = 0; col < n; ++col) {
            int p = col;
            for (int i = col + 1; i < n; ++i)
                if (PX_DABS(matrix[i][col]) > PX_DABS(matrix[p][col])) p = i;
            if (p != col) {
                for (int k = 0; k < n; ++k) { PX_D t = matrix[col][k]; matrix[col][k] = matrix[p][k]; matrix[p][k] = t; }
                PX_D t = rhs[col]; rhs[col] = rhs[p]; rhs[p] = t;
            }
            if (PX_DABS(matrix[col][col]) < PX_D(PX_TINY)) continue;
            for (int i = col + 1; i < n; ++i) {
                PX_D m = matrix[i][col] / matrix[col][col];
                for (int k = col; k < n; ++k) matrix[i][k] -= m * matrix[col][k];
                rhs[i] -= m * rhs[col];
            }
        }
        for (int i = n - 1; i >= 0; --i) {
            if (PX_DABS(matrix[i][i]) < PX_D(PX_TINY)) continue;
            PX_D v = rhs[i];
            for (int k = i + 1; k < n; ++k) v -= matrix[i][k] * rhs[k];
            rhs[i] = v / matrix[i][i];
        }
        for (int k = 0; k < n; ++k) {
            incident[k] = r.sky[k] * sky;
            for (int j = 0; j < n; ++j) incident[k] += PXS_FACTOR(k, j) * rhs[j];
        }
    } else {
        incident[0] = sky;
    }
    PX_D power[4];
    for (int c = 0; c < 4; ++c) power[c] = PX_D(0.0);
    for (int k = 0; k < n; ++k)
        for (int c = 0; c < 4; ++c) power[c] += r.area[k] * (p0[k][c] + p1[k][c] * incident[k]);
    pxs_densities(power, r.weights, res);
}

// x = σT⁴ 为输入（GPU 前置核的算子：温度取 x、σ = 1，x 为 0 / 1 时 x⁴ = x 无舍入）。
PX_FN void pxs_coneLongwaveX(PXS_SHAPE_PARAM, PX_IN(PxsCone) r, PX_IN(PxStructure) structure, PX_IN(PxNodes) planeNodes,
                             PX_IN(PxNodes) facetNodes, PX_D leafEmissivity, PX_D soilEmissivity, PX_D skyIrradiance, PX_IN_ARR(PX_D) x[4],
                             PX_OUT_ARR(PX_D) res[4])
{
    pxs_coneLongwave(PXS_SHAPE_ARG, r, structure, planeNodes, facetNodes, leafEmissivity, soilEmissivity, skyIrradiance, x, PX_D(1.0), PX_D(1.0),
                     PX_D(1.0), res);
}

// 4×5 算子：列 0 为单位 L↓，列 1–4 为单位 σT⁴（每列一次完整求解，共用一个调用点）。
PX_FN void pxs_coneLongwaveOperator(PXS_SHAPE_PARAM, PX_IN(PxsCone) r, PX_IN(PxStructure) structure, PX_IN(PxNodes) planeNodes,
                                    PX_IN(PxNodes) facetNodes, PX_D leafEmissivity, PX_D soilEmissivity, PX_OUT_ARR(PX_D) op[4][5])
{
    for (int column = 0; column < 5; ++column) {
        PX_D x[4];
        for (int k = 0; k < 4; ++k) x[k] = column == k + 1 ? PX_D(1.0) : PX_D(0.0);
        PX_D a[4];
        pxs_coneLongwaveX(PXS_SHAPE_ARG, r, structure, planeNodes, facetNodes, leafEmissivity, soilEmissivity,
                          column == 0 ? PX_D(1.0) : PX_D(0.0), x, a);
        for (int c = 0; c < 4; ++c) op[c][column] = a[c];
    }
}

#endif  // PXS_HOM_ONLY

#endif
