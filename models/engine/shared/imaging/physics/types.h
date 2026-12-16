// ==========================================================================
// 文件：types.h
// 功能：STREAM 物理核心共用的简单数据结构（冠层、叶片/土壤光学参数、PROSPECT/BSM 系数表）。
// 主要模块：
//   1. Canopy：冠层参数（LAI、高度、叶片投影 G、热点、叶宽、IGBP 类型）
//   2. LeafOptics：PROSPECT 叶片参数与热红外反射/透射
//   3. SoilOptics：BSM 土壤参数
//   4. OptCoeff：400–2400 nm、1 nm 网格上的 PROSPECT/BSM 系数（来自 defined/optipar_new.csv）
// 关系：classes.cpp 解析地类表填充这些结构；optics / canopy / energy 等模块读取。
//       垄行、离散树冠的结构参数在 structured_canopy.h 的 CanopyStructure（ClassParameters::structure）。
// 约定：长度 m，LAI m2 m-2，光谱网格 400–2400 nm、1 nm。
// ==========================================================================

#pragma once
#include <vector>

namespace stream {

// 结构体 Canopy：一个像元的冠层输入。lai（m2 m-2）、height（空气动力学冠层高度，m）、
// leafProjection（叶片投影系数 G，缺省 0.5）、hotspot（热点参数，缺省 0.2）、leafWidth（m）、type（IGBP 地类码）。
// 2026-12-06（审计 A6）：删去只供已删除的 physics/effective_lai.cpp 使用的 treeStand / canopyHeight / crownShape 字段与
// CropRows 结构。地类表里的 canopy.treeStand/canopyHeight/crownShape 三元组照旧由 classes.cpp readClassStructure 解析成
// 树冠结构（CanopyStructure），不受影响。
struct Canopy {
    float lai = 0.0f;
    float height = 1.0f;          // m, aerodynamic canopy height
    float leafProjection = 0.5f;  // G
    float hotspot = 0.2f;
    float leafWidth = 0.05f;      // m
    int type = 0;                 // IGBP code
};

// 结构体 LeafOptics：PROSPECT-D 叶片参数（cab 叶绿素 μg cm⁻²、cw 等效水厚 cm、cdm 干物质 g cm⁻²、
// cs 棕色素、n 结构参数、car 类胡萝卜素 μg cm⁻²、anth 花青素 μg cm⁻²）与热红外叶片反射 reflTir / 透射 transTir。
struct LeafOptics {
    float cab = 40.0f, cw = 0.015f, cdm = 0.005f, cs = 0.0f, n = 1.5f;
    float car = 0.0f, anth = 0.0f;
    float reflTir = 0.025f, transTir = 0.0f;
};

// 结构体 SoilOptics：BSM 土壤参数（brightness 亮度；latitude / longitude 为 BSM 光谱形状参数，非地理坐标，待核对）。
struct SoilOptics {
    float brightness = 0.25f, latitude = 25.0f, longitude = 45.0f;
};

// PROSPECT and BSM coefficients on the 400-2400 nm, 1 nm grid (optipar_new.csv).
struct OptCoeff {
    std::vector<float> wl, nr, kab, kca, kdm, ks, kw, phiI, phiII, kcaV, kcaV2, kcaZ, kcant, gsv1, gsv2, gsv3, nw, phi;
};

}  // namespace stream
