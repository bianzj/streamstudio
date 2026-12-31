// ==========================================================================
// 文件：fluid_coupling.glsl
// 功能：VoxelEB 体元（稀疏辐射体元）与流体网格（LBM 风场/温度场/水汽场）之间的耦合辅助函数库，
//       也包含船体、地表自由对流和 Monin–Obukhov（MOST）相似函数。仅被 include，不含 main。
// 主要模块：
//   1. 局部大气量：局部 CO2、地形背景气温/水汽、土壤含水量、土壤表面阻抗（Sellers）与热物性（Johansen）
//   2. 流体网格索引 fluidLinearIndex，及从流体格取体元邻近的气温、水汽压、风速
//   3. 船体：吃水线判断、水侧交换阻抗、钢板隐式多层导热（线性通量 G(Ts)）
//   4. 固体外表面 DOE-2 对流（surfaceExchangeRaa / surfaceSensibleSlope；2026-12-08 起替换 Kondo–Ishida 自由对流）
//   5. 场景 1/L 开关 stabilityCorrectionEnabled（ψ 函数统一用共用库 ue_psim/ue_psih）
// 数据流：体元坐标 voxelId → 流体网格格点（按两套网格间距换算）→ 读 fluidScalarA/fluidVelocityA；
//         固体格（fluidMeta.kind == 1）取其六邻居非固体格的平均；越界/非有限值回退到背景值。
// 与其他文件：被 biochemical_m12/budget/evapo 等体元着色器与 fluid_common.glsl 包含；
//         参数来自 fluidParameters（grid、couplingSpacing、spacingTime、heightProfile、localExchange）。
// 约定：fluidScalarA.x 为温度（K）、.z 为水汽压（hPa）；fluidVelocityA.xyz 为风速（m/s）；
//         网格线性索引 = x + nx·(z + nz·y)（y 为竖直方向）；EB 着色器取气温时返回 °C。
// ==========================================================================

#ifndef HISTREAM_FLUID_COUPLING_GLSL
#define HISTREAM_FLUID_COUPLING_GLSL

// 2026-12-08 公式统一（规范 §0）：共用公式库（GLSL 版，与 C++ unified_exchange.h 逐式对应）。
#include "../unified_exchange.glsl"

// 局部环境 CO2（ppm）= 气象背景 Ca + 体元所在位置的 CO2 超额（流体输运得到）。
float localAmbientCo2Ppm(uint sparseIndex)
{
    return ubom.meteo.Ca + voxelAirs[sparseIndex].co2ExcessPpm;
}

// 地形背景气温（°C）：打开 heightProfile 时按直减率 y 从参考高度 z 外推，否则取气象站 Ta。
// terrainSaturationHpa 为 Magnus 式饱和水汽压（hPa），温度限幅到统一的 175–380 K
// （−98.15–106.85 °C；2026-12-08 参数统一，原 ±80 °C）。
// terrainBackgroundVaporHpa 让水汽压随高度按标高 w 指数衰减，并不超过饱和值。
float terrainBackgroundTemperatureC(float heightM)
{
    return ubom.meteo.Ta - (fluidParameters.heightProfile.x > 0.5
        ? fluidParameters.heightProfile.y * (heightM - fluidParameters.heightProfile.z) : 0.0);
}

// 根据限幅后的摄氏气温计算地形背景饱和水汽压（hPa）。
float terrainSaturationHpa(float temperatureC)
{
    float t = clamp(temperatureC, 175.0 - 273.15, 380.0 - 273.15);
    return 6.107 * pow(10.0, 7.5 * t / (237.3 + t));
}

// 开启高度廓线时按高度差指数调整水汽压并限制到饱和值，否则沿用气象值。
float terrainBackgroundVaporHpa(float heightM, float temperatureC)
{
    if (fluidParameters.heightProfile.x < 0.5) return ubom.meteo.ea;
    float exponent = -(heightM - fluidParameters.heightProfile.z)
        / max(fluidParameters.heightProfile.w, 0.001);
    return clamp(ubom.meteo.ea * exp(clamp(exponent, -80.0, 80.0)),
        0.0, terrainSaturationHpa(temperatureC));
}

// 土壤体积含水量：体元无局部值（<0）时用材质 SMC，均为 m³/m³。
float localSoilMoisture(uint sparseIndex, uint bioId)
{
    float local = voxelAirs[sparseIndex].soilMoisture;
    float material = soilSets[bioId].SMC;
    if (local < 0.0) return material;
    return local;
}

// 饱和含水量 θs（体积分数）。
float localSaturatedMoisture(uint bioId)
{
    float saturated = soilSets[bioId].SatWater;
    return clamp(saturated, 0.0, 1.0); // 与 CPU 一致：Sellers 自行保护分母，Johansen 自行限制孔隙度。
}

// 2026-12-08 公式统一（规范 §1.14）：缺省（rssMethod = 1）为 Sellers 1992 rss = exp(8.206 − 4.255·θ/θs)
// （共用库 ue_sellersSoilResistance，与 FacetEB、STREAM 同一函数），θ 为局部（或材质）含水量、θs 为 SatWater；
// rssMethod = 0（constant，可选方法）：材质常数 rss（与 FacetEB、STREAM 的 constant 相同；原“参考 rss × 参考SMC / 局部SMC”
// 缩放删除，含水量依赖统一由 Sellers 给出）。
float localSoilResistance(uint sparseIndex, uint bioId)
{
    // 2026-12-15：逐体元土壤水柱的地表积水（soilWater.ponding = fill-spill）：voxelAirs.wetFraction > 0 的土壤体元按自由水面
    // 蒸发，rss = 0（两种 rss 方法相同），与 CPU soilAtMoisture(ponded) 同一规则；未启用时 wetFraction = -1，逐位不变。
    if (voxelAirs[sparseIndex].wetFraction > 0.0) return 0.0;
    if (soilSets[bioId].rssMethod != 0)
        return ue_sellersSoilResistance(localSoilMoisture(sparseIndex, bioId), localSaturatedMoisture(bioId));
    return soilSets[bioId].rss;
}

// 2026-12-08 公式统一（规范 §1.16）：土壤热物性。thermalMethod = 1（缺省，仅 TYPE_SOIL）时用 Johansen
// （共用库 ue_johansenSoilThermal(θs, θ)，水的体积热容 4.186e6），返回 lambdas = k，并保持材质比热 cs、
// 令 rhos = C/cs（所有使用点都只用乘积 cs·rhos）；referenceMoisture 返回局部含水量本身，使 Soilheatflux 不再叠加
// 偏离参考含水量的孔隙水热容（Johansen 的 C 已含水）。thermalMethod = 0 或非土壤：材质常数原样返回。
void localSoilThermal(uint sparseIndex, uint bioId, uint typeId,
                      out float cs, out float rhos, out float lambdas, out float referenceMoisture)
{
    cs = soilSets[bioId].cs;
    rhos = soilSets[bioId].rhos;
    lambdas = soilSets[bioId].lambdas;
    referenceMoisture = soilSets[bioId].SMC;
    if (typeId != TYPE_SOIL) return;
    float moisture = localSoilMoisture(sparseIndex, bioId);
    // 2026-12-08 参数统一：constant 与 CPU 一样固定 c·ρ；不再叠加 θ 与初始材质之差的孔隙水热容。
    referenceMoisture = moisture;
    if (soilSets[bioId].thermalMethod == 0) return;
    vec2 thermal = ue_johansenSoilThermal(localSaturatedMoisture(bioId), moisture);
    if (!(ue_finite(thermal.x) && ue_finite(thermal.y) && thermal.x > 0.0 && thermal.y > 0.0)) return;
    cs = max(cs, 1.0);
    rhos = thermal.y / cs;
    lambdas = thermal.x;
}

// 流体网格线性索引（越界返回 -1）；与 fluid_common.glsl 的 fluidCellFromLinear 互逆。
int fluidLinearIndex(ivec3 cell)
{
    ivec3 size = fluidParameters.grid.xyz;
    if (cell.x < 0 || cell.y < 0 || cell.z < 0 ||
        cell.x >= size.x || cell.y >= size.y || cell.z >= size.z) return -1;
    return cell.x + size.x * (cell.z + size.z * cell.y);
}

// 以下三个 local* 函数的共同做法：
//   步骤 1：体元中心（voxelId+0.5）×辐射网格间距 → 流体网格格点（voxelId.y<0 的地下体元取第一层中心）；
//   步骤 2：若该格为流体格，直接读取；若为固体格，取六邻居中非固体、值有效者的平均；
//   步骤 3：都失败则回退到背景/气象值。
// Air temperature adjacent to a sparse radiative voxel. Solid cells use
// their surrounding air. The return value is Celsius for EB shaders.
float localAirTemperatureC(uint sparseIndex, out bool sampledAir)
{
    sampledAir = false;
    float background = terrainBackgroundTemperatureC(voxelAirs[sparseIndex].heightM);
    if (fluidParameters.grid.w == 0) return background;
    ivec3 sparseCell = voxelLinks[sparseIndex].voxelId;
    vec3 radiativeSpacing = max(
        fluidParameters.couplingSpacing.xyz, vec3(0.001));
    vec3 fluidSpacing = max(fluidParameters.spacingTime.xyz, vec3(0.001));
    vec3 position = (vec3(max(sparseCell, ivec3(0))) + vec3(0.5))
        * radiativeSpacing;
    if (sparseCell.y < 0) position.y = 0.5 * fluidSpacing.y;
    ivec3 cell = ivec3(floor(position / fluidSpacing));
    int center = fluidLinearIndex(cell);
    if (center < 0) return background;
    if (fluidMeta[center].kind != 1) {
        float temperature = fluidScalarA[center].x;
        sampledAir = !isnan(temperature) && !isinf(temperature);
        return sampledAir ? temperature - 273.15 : background;
    }
    const ivec3 offsets[6] = ivec3[6](
        ivec3(1,0,0), ivec3(-1,0,0), ivec3(0,1,0),
        ivec3(0,-1,0), ivec3(0,0,1), ivec3(0,0,-1));
    float sum = 0.0;
    float count = 0.0;
    for (int i = 0; i < 6; ++i) {
        int neighbour = fluidLinearIndex(cell + offsets[i]);
        if (neighbour >= 0 && fluidMeta[neighbour].kind != 1) {
            float temperature = fluidScalarA[neighbour].x;
            if (!isnan(temperature) && !isinf(temperature)) {
                sum += temperature;
                count += 1.0;
            }
        }
    }
    sampledAir = count > 0.0;
    return sampledAir ? sum / count - 273.15 : background;
}

float localAirTemperatureC(uint sparseIndex)
{
    bool sampledAir;
    return localAirTemperatureC(sparseIndex, sampledAir);
}

// 局部水汽压（hPa）：未启用 heightProfile 时用气象 ea；否则在中心格及其六邻居中取有效水汽，
// 中心格有效则直接返回，否则邻居平均，结果不超过当地饱和水汽压。
float localVaporPressureHpa(uint sparseIndex)
{
    if (fluidParameters.heightProfile.x < 0.5) return ubom.meteo.ea;
    float temperature = localAirTemperatureC(sparseIndex);
    float background = terrainBackgroundVaporHpa(voxelAirs[sparseIndex].heightM, temperature);
    if (fluidParameters.grid.w == 0) return background;
    vec3 position = (vec3(max(voxelLinks[sparseIndex].voxelId, ivec3(0))) + vec3(0.5))
        * fluidParameters.couplingSpacing.xyz;
    if (voxelLinks[sparseIndex].voxelId.y < 0) position.y = 0.5 * fluidParameters.spacingTime.y;
    ivec3 cell = ivec3(floor(position / max(fluidParameters.spacingTime.xyz, vec3(0.001))));
    const ivec3 offsets[7] = ivec3[7](ivec3(0), ivec3(1,0,0), ivec3(-1,0,0),
        ivec3(0,1,0), ivec3(0,-1,0), ivec3(0,0,1), ivec3(0,0,-1));
    float sum = 0.0, count = 0.0;
    for (int i = 0; i < 7; ++i) {
        int index = fluidLinearIndex(cell + offsets[i]);
        if (index < 0 || fluidMeta[index].kind == 1) continue;
        float vapor = fluidScalarA[index].z;
        if (isnan(vapor) || isinf(vapor) || vapor < 0.0) continue;
        if (i == 0) return min(vapor, terrainSaturationHpa(temperature));
        sum += vapor; count += 1.0;
    }
    return count > 0.0 ? min(sum / count, terrainSaturationHpa(temperature)) : background;
}

// 2026-12-30 增强流体风（fluid.model = enhanced，fluid_lbm_periodic.comp）。
bool enhancedFlow()
{
    return fluidParameters.grid.w != 0 && fluidParameters.flowModel.x > 0.5;
}

// 周期增强风只写背景气温，不是独立求得的贴面温度。屋面不在街谷内。
float sensibleReferenceC(int role, float airC, bool sampledAir)
{
    if (sampledAir && !enhancedFlow()) return airC;
    vec4 canyon = fluidParameters.urbanExchange;
    if ((role == 1 || role == 2 || role == 4) && canyon.x > 0.5 && ue_finite(canyon.w) && canyon.w > 0.0)
        return canyon.w - 273.15;
    return airC;
}

// 增强流体风：体元贴面空气格的时间平均风速与参考高度风速之比（fluidScalarA.y）。固体格先取六邻居平均，没有时在 2 格内
// 找空气格，仍没有则为 0（封闭处无风）。
float enhancedWindRatio(uint sparseIndex)
{
    ivec3 sparseCell = voxelLinks[sparseIndex].voxelId;
    vec3 fluidSpacing = max(fluidParameters.spacingTime.xyz, vec3(0.001));
    vec3 position = (vec3(max(sparseCell, ivec3(0))) + vec3(0.5))
        * max(fluidParameters.couplingSpacing.xyz, vec3(0.001));
    if (sparseCell.y < 0) position.y = 0.5 * fluidSpacing.y;
    ivec3 cell = ivec3(floor(position / fluidSpacing));
    int center = fluidLinearIndex(cell);
    if (center < 0) return 1.0;
    if (fluidMeta[center].kind != 1) return max(fluidScalarA[center].y, 0.0);
    const ivec3 offsets[6] = ivec3[6](
        ivec3(1,0,0), ivec3(-1,0,0), ivec3(0,1,0),
        ivec3(0,-1,0), ivec3(0,0,1), ivec3(0,0,-1));
    float sum = 0.0, count = 0.0;
    for (int i = 0; i < 6; ++i) {
        int neighbour = fluidLinearIndex(cell + offsets[i]);
        if (neighbour < 0 || fluidMeta[neighbour].kind == 1) continue;
        sum += fluidScalarA[neighbour].y;
        count += 1.0;
    }
    for (int r = 1; r <= 2 && count == 0.0; ++r)
        for (int dy = 0; dy <= 1; ++dy) for (int dz = -r; dz <= r; ++dz) for (int dx = -r; dx <= r; ++dx) {
            int neighbour = fluidLinearIndex(cell + ivec3(dx, dy, dz));
            if (neighbour < 0 || fluidMeta[neighbour].kind == 1) continue;
            sum += fluidScalarA[neighbour].y;
            count += 1.0;
        }
    return count > 0.0 ? sum / count : 0.0;
}

// Local resolved air speed used by aerodynamic, sensible-heat and latent-heat
// resistance calculations. Solid surfaces sample their adjacent air cells.
float localWindSpeed(uint sparseIndex)
{
    if (fluidParameters.grid.w == 0) return ubom.meteo.u;
    if (enhancedFlow()) return enhancedWindRatio(sparseIndex) * ubom.meteo.u;
    ivec3 sparseCell = voxelLinks[sparseIndex].voxelId;
    vec3 radiativeSpacing = max(
        fluidParameters.couplingSpacing.xyz, vec3(0.001));
    vec3 fluidSpacing = max(fluidParameters.spacingTime.xyz, vec3(0.001));
    vec3 position = (vec3(max(sparseCell, ivec3(0))) + vec3(0.5))
        * radiativeSpacing;
    if (sparseCell.y < 0) position.y = 0.5 * fluidSpacing.y;
    ivec3 cell = ivec3(floor(position / fluidSpacing));
    int center = fluidLinearIndex(cell);
    if (center < 0) return ubom.meteo.u;
    if (fluidMeta[center].kind != 1) {
        float speed = length(fluidVelocityA[center].xyz);
        return (isnan(speed) || isinf(speed)) ? ubom.meteo.u : speed;
    }
    const ivec3 offsets[6] = ivec3[6](
        ivec3(1,0,0), ivec3(-1,0,0), ivec3(0,1,0),
        ivec3(0,-1,0), ivec3(0,0,1), ivec3(0,0,-1));
    float sum = 0.0;
    float count = 0.0;
    for (int i = 0; i < 6; ++i) {
        int neighbour = fluidLinearIndex(cell + offsets[i]);
        if (neighbour >= 0 && fluidMeta[neighbour].kind != 1) {
            float speed = length(fluidVelocityA[neighbour].xyz);
            if (!isnan(speed) && !isinf(speed)) {
                sum += speed;
                count += 1.0;
            }
        }
    }
    return count > 0.0 ? sum / count : ubom.meteo.u;
}

// 模块：船体（BUILDING 类型的 Ship 材质）。吃水线判断 → 水侧/风侧换热阻抗 → 钢板导热。
// Ship hull (BUILDING voxels of a Ship material; SoilSet ship* fields, all 0
// = off and the code below returns its input unchanged).
// Voxels whose centre lies below the material waterline exchange heat with
// the scene water temperature (host: FluidParameters.localExchange.w, K;
// 0 = not set, then the air) at waterHeatTransferCoefficient.
bool shipSubmerged(uint sparseIndex, uint bioId)
{
    if (!(soilSets[bioId].waterHeatTransferCoefficient > 0.0)) return false;
    return (float(voxelLinks[sparseIndex].voxelId.y) + 0.5) * setting.scale
        < soilSets[bioId].waterlineHeight;
}

// 场景水温（°C）：宿主未设置（<=1 K）时退回气温。
float shipWaterTemperatureC(float airTemperatureC)
{
    float kelvin = fluidParameters.localExchange.w;
    return kelvin > 1.0 ? kelvin - 273.15 : airTemperatureC;
}

// Aerodynamic resistance of a ship hull voxel: wetted voxels use the water coefficient.
// 2026-12-08 公式统一（规范 §1.7）：水线以上的船体与其他固体一样走 DOE-2（aeresist.comp 已把相对风
// |u_wind − v_ship| 作为局地风 V 编码进 raa），这里不再用 8.3 + 4.1·U_rel 与场景阻抗竞争。
float shipHullRaa(uint sparseIndex, uint bioId, float raa)
{
    if (shipSubmerged(sparseIndex, bioId))
        return max(RHOA * CP / soilSets[bioId].waterHeatTransferCoefficient, 1.0);
    return raa;
}

// 船体相对风：|u_wind − v_ship| = √(u² + v² + 2uv·cos)（航速 0 时返回 wind）。
float shipRelativeWind(uint bioId, float wind)
{
    float speed = soilSets[bioId].shipSpeed;
    if (!(speed > 0.0)) return wind;
    return sqrt(max(wind * wind + speed * speed
        + 2.0 * wind * speed * soilSets[bioId].shipWindCosine, 0.0));
}

// Ship hull steel plate (SoilSet plate* fields; plateThickness 0 = off).
// TLASTNUM equal implicit (backward Euler) layers; cell k holds T_k in degC
// in the Tlast profile (both sunlit and shaded slots carry the same column,
// like soil method 2). The surface node sits half a layer from the outer
// face; the inner layer exchanges with the indoor temperature through the
// half layer plus plateIndoorH, and takes the internal heat source.
// Eliminating from the inner side gives T_1 = e_0 + (1 - h_0) Ts, so the
// flux into the plate is linear in the new surface temperature:
//   G(Ts) = gs (h_0 Ts - e_0),  dG/dTs = gs h_0,  gs = 2 lambda / dx.
bool shipPlateOn(uint bioId)
{
    return soilSets[bioId].plateThickness > 0.0;
}

// 钢板隐式导热的追赶（消元）：从内侧向外表面消元，得到系数 e_k、h_k，使表面通量线性于表面温度，
// k=0 层半格距外表面，故用 2g（半格导热）；a 为热容项，gin 为内侧总换热导纳。
void shipPlateElimination(uint bioId, in float Told[TLASTNUM], float dtime,
                          out float e[TLASTNUM], out float h[TLASTNUM])
{
    float dx = soilSets[bioId].plateThickness / float(TLASTNUM);
    float lambdaPlate = max(soilSets[bioId].plateLambda, 1.0e-6);
    float a = soilSets[bioId].plateCapacity * dx / max(dtime, 1.0);
    float g = lambdaPlate / dx;
    float gin = 1.0 / (dx / (2.0 * lambdaPlate) + 1.0 / max(soilSets[bioId].plateIndoorH, 1.0e-6));
    float denominator = a + g + gin;
    e[TLASTNUM - 1] = (a * Told[TLASTNUM - 1] + gin * soilSets[bioId].plateIndoorC
                       + soilSets[bioId].internalHeatFlux) / denominator;
    h[TLASTNUM - 1] = (a + gin) / denominator;
    for (int k = TLASTNUM - 2; k >= 0; k--)
    {
        float gl = k == 0 ? 2.0 * g : g;
        float d = a + gl + g * h[k + 1];
        e[k] = (a * Told[k] + g * e[k + 1]) / d;
        h[k] = (a + g * h[k + 1]) / d;
    }
}

// Heat flux (W m-2) from the surface into the plate for surface temperature
// Ts (degC), and its slope with Ts.
float shipPlateSurfaceFlux(uint bioId, float Ts, float e0, float h0)
{
    float gs = 2.0 * max(soilSets[bioId].plateLambda, 1.0e-6) * float(TLASTNUM)
               / soilSets[bioId].plateThickness;
    return gs * (h0 * Ts - e0);
}

// 由船板导热率、分层厚度和 h0 求表面热通量对温度的斜率。
float shipPlateSurfaceSlope(uint bioId, float h0)
{
    float gs = 2.0 * max(soilSets[bioId].plateLambda, 1.0e-6) * float(TLASTNUM)
               / soilSets[bioId].plateThickness;
    return gs * h0;
}

// 2026-12-08 公式统一（规范 §1.3、§1.7）：删除 Kondo & Ishida (1997) 地面自由对流（groundExchangeRaa /
// groundFreeConductance 等）。低风与对流增强改为所有组分统一的 Deardorff w* 有效风速 U_eff = hypot(U, w*)
// （主机由场景平均显热算出，fluidParameters.unifiedExchange.x，已在 aeresist.comp 中并入参考风）。
// 固体外表面（建筑、一般物体、船体水线以上）的显热换热改为 DOE-2（EnergyPlus 默认），随表面温度变化，
// 因此由 aeresist.comp 把面心局地风 V 以负数编码进 voxelRaas.raa（raa = −V），evapo/budget 按每个
// 受阳/阴状态的 ΔT 求 h：h = h_n + R_f(√(h_n² + (aV^b)²) − h_n)（水平屋面朝上侧迎风，其余平均），h_n 为 TARP 自然对流；
// R_f：船体（thermalClass 2）金属 1.11，其余 MediumRough 1.52；再乘材质 convectiveScale。
bool doe2Encoded(float raa)
{
    return raa < 0.0;
}

// 换热面法向与竖直向上夹角的余弦 cosΣ（与 functions.glsl solidSurfaceNormal 同一约定：faceId 1..4 立面、
// 5 顶面，其余用体元存储的面元法线，太短视为水平向上）。本文件也被不含 functions.glsl 的 fluid_lbm 引用，故独立实现。
float voxelSurfaceCosTilt(uint sparseIndex)
{
    int face = voxelLinks[sparseIndex].faceId;
    if (face >= 1 && face <= 4) return 0.0;
    if (face == 5) return 1.0;
    vec3 n = vec3(voxelLinks[sparseIndex].normalX, voxelLinks[sparseIndex].normalY, voxelLinks[sparseIndex].normalZ);
    float len = length(n);
    return len > 0.5 ? n.y / len : 1.0;
}

// 作用：DOE-2 换热系数 h（W m-2 K-1）与显热斜率 d(h·ΔT)/dT。deltaT = T_surf − T_ref（K），V = −raa。
float voxelDoe2Coefficient(uint sparseIndex, uint bioId, float wind, float deltaT, out float slope)
{
    float cosTilt = voxelSurfaceCosTilt(sparseIndex);
    float rf = soilSets[bioId].thermalClass == 2 ? UE_ROUGHNESS_SMOOTH : UE_ROUGHNESS_MEDIUM_ROUGH;
    float scale = max(soilSets[bioId].convectiveScale, 0.1);
    float v = max(wind, UE_MIN_WIND);
    // 2026-12-08 参数统一：同 FacetEB；仅已标为城市屋面的水平朝上侧按迎风。
    int exposure = ue_urbanExposure(voxelRaas[sparseIndex].urbanSurface == 3, cosTilt);
    float h = ue_doe2Convection(deltaT, cosTilt, v, rf, exposure, slope);
    slope *= scale;
    if (!(ue_finite(h) && h > 0.0)) { slope = 1.0; return 1.0; }
    return scale * h;
}

// 作用：某个状态（表面温度 surfaceTemperatureK、参考气温 referenceC）的有效空气动力阻抗（s m-1，≥1）。
//   DOE-2 编码（raa < 0）→ ρcp/h；否则原值（下限 1）。
float surfaceExchangeRaa(uint sparseIndex, uint bioId, float raa, float surfaceTemperatureK, float referenceC)
{
    if (!doe2Encoded(raa)) return max(raa, 1.0);
    float slope;
    float h = voxelDoe2Coefficient(sparseIndex, bioId, -raa, surfaceTemperatureK - 273.15 - referenceC, slope);
    return max(RHOA * CP / max(h, 1.0e-3), 1.0);
}

// 作用：显热对表面温度的斜率 dH/dT（W m-2 K-1）：DOE-2 含 h_n 随 ΔT 的变化，其余为 ρcp/raa。
float surfaceSensibleSlope(uint sparseIndex, uint bioId, float raa, float surfaceTemperatureK, float referenceC)
{
    if (!doe2Encoded(raa)) return RHOA * CP / max(raa, 1.0);
    float slope;
    float h = voxelDoe2Coefficient(sparseIndex, bioId, -raa, surfaceTemperatureK - 273.15 - referenceC, slope);
    // 强迫对流占优时，准确的 d(h·ΔT)/dT 可以小于 h。
    return ue_finite(slope) && slope > 0.0 ? slope : h;
}

// 2026-12-08 公式统一（规范 §1.1、§1.23）：ψ 函数统一为共用库 ue_psim/ue_psih/ue_phih（ζ 夹到 [−5, 1]）；
// 原 mostPsiM/mostPsiH/mostPhiH 删除。MOST 管线（-DVOXELEB_MOST，缺省开）用主机迭代的场景 1/L；
// 显式关闭 MOST 的旧工程（legacy 管线）只取 XML 的 L（0 < |L| < 500 m），其余中性。
#ifdef VOXELEB_MOST
// y lane: MOST active for this node (cleared when the scene has no ground
// column to define a surface layer); z lane: scene 1/L [m-1].
bool stabilityCorrectionEnabled()
{
    return fluidParameters.localExchange.y > 0.5;
}
#else
// 未编入稳定度修正的变体固定返回关闭状态。
bool stabilityCorrectionEnabled()
{
    return false;
}
#endif

#endif
