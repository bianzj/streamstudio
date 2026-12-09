// ==========================================================================
// 文件：src/renderer/src/param-defaults.js
// 功能：2026-12-08 参数统一——界面与服务端共用的参数缺省（单一 JS 定义）。数值取自
//       C:\work\streamsim\scratch\param-audit\canonical.md（用户规则：同一个变量在各模块、各语言里用同一个参数值），
//       并与引擎 models/engine/resources/stream/classes.json、models/engine/shared/io/fileio_json.cpp 的回退值一致。
// 与其他文件：server/stream/config.mjs（反演缺省）、src/renderer/src/stream/workspace.js（反演缺省）、
//       src/renderer/src/main.js / project-schema.js / project-unified.js（三维新建工程与缺字段回退）引用。
// ==========================================================================

// 组分温度 / LST 反演缺省（canonical「反演 / 同化缺省」，以界面为准）。
// σ 按观测类型取：LST 1 K、亮温 0.5 K（与同化 sigmaLstK / sigmaBrightnessK 相同）；σ 下限 0.01 K（JS 校验，引擎只要求 > 0）。
export const LSCT_DEFAULTS = Object.freeze({
  priorSdK: 5,
  priorCorrelation: 0.25,
  window: 3,
  sigmaLstK: 1,
  sigmaBrightnessK: 0.5,
  sigmaMinK: 0.01,
  lstWavelengthUm: 10.5
})

// 天空等效温度（canonical「取值范围」）：有效范围 100–400 K，缺省 250 K。
// 2026-12-08 公式统一（规范 §1.11）：只在没有气象的 RT 模式使用（L↓ = σT_sky⁴）；EB 模式的天空温度由气象 L↓ 推出
// T_sky = (L↓/σ)^¼，L↓ 缺测时按晴空 Prata 1996 / Swinbank 回退，不再用这里的值。
export const SKY_TEMPERATURE = Object.freeze({ min: 100, max: 400, default: 250 })

// 热点参数 hotspot：不知道地类时回退 0.2（canonical；与引擎 shared/imaging/physics/constants.h kDefaultHotspot 相同，
// 分裂窗 TiRT 发射率 inversion.tirt.hotspot 缺省即用它）。
export const DEFAULT_HOTSPOT = 0.2

// 三维面元反演（server/facet-inversion.mjs 与 facet-inversion-panel.js 共用）：先验倍数缺省 2、下限 1.05、上限 10。
// 下限取服务端原有的 1.05（面板原为 1.1），以免拒收已有请求。
export const FACET_INVERSION_PRIOR = Object.freeze({ default: 2, min: 1.05, max: 10 })

// 三维工程新建 / 缺字段回退值（canonical「地类 / 材料参数」「光照缺省」，与 classes.json、fileio_json.cpp 相同；
// 2026-12-08 与 unify-3d 代理核对：fileio_json.cpp / facetrtcore.cpp 的缺键回退用同一组值）。
export const SCENE_FALLBACKS = Object.freeze({
  directFraction: 0.8,
  diffuseFraction: 0.2,
  referenceHeight: 15,         // 气象参考高度 m
  co2: 380,                    // ppm
  saturatedMoisture: 0.45,     // m³ m⁻³
  initialSoilTemperature: 300, // Tsold K
  soilTemperatureMin: 175,     // Tsold 有效范围（能量平衡组分温度括号 175–380 K）
  soilTemperatureMax: 380,
  soilBrightness: 0.25,        // BSM brightness
  soilLatitude: 25,            // BSM latitude
  soilLongitude: 45,           // BSM longitude
  soilMoisturePercent: 25,     // BSM / soilSet SMC（%）
  soilResistance: 200,         // 土壤表面阻抗 rss s m⁻¹
  soilConductivity: 1.55,      // W m⁻¹ K⁻¹
  soilSpecificHeat: 1180,      // cs J kg⁻¹ K⁻¹
  soilDensity: 1100,           // rhos kg m⁻³（cs × rhos = 1.298e6 J m⁻³ K⁻¹，热惯量 1418.4）
  tirReflectance: 0.025,       // 光谱 refTir 缺键回退（叶片、custom、file、Liberty 等非 BSM 光谱）
  soilTirReflectance: 0.045,   // BSM 土壤光谱 refTir 缺键回退（= 1 − 土壤干端发射率 0.955）
  tirTransmittance: 0,
  vcmax25: 60,
  ballBerryM: 8,
  darkRespiration: 0.015,      // Rdparam
  tcor: 1,
  waterMixingDepth: 2,         // m
  wallThickness: 0.5,          // FacetEB 墙体回退 m
  wallConductivity: 1.5,       // W m⁻¹ K⁻¹
  wallDensity: 1000,           // rhos（ρ·cp = 1.0e6 J m⁻³ K⁻¹）
  wallSpecificHeat: 1000,      // cs
  wallIndoorTemperature: 24,   // ℃（297.15 K）
  // 2026-12-08 公式统一（规范 §1.18）：墙体/船体钢板室内侧换热系数 8 → 7.69 W m⁻² K⁻¹（ISO 6946 Rsi = 0.13 m² K/W，
  // 与引擎 unified_exchange.h kIndoorConvection、facetrtcore.cpp 缺键回退相同）。
  wallIndoorHeatTransferCoefficient: 7.69
})

// 2026-12-08 公式统一（scratch/param-audit/formula-spec.md）：同一物理关系在 STREAM / FacetEB / VoxelEB 只有一种做法，
// 界面的新建缺省、缺字段回退与说明文字取这里的值（与引擎 shared/physics/unified_exchange.h 及各引擎读入缺省一致）。
export const FORMULA_DEFAULTS = Object.freeze({
  // 规范 §1.23：Monin–Obukhov 稳定度修正三个引擎缺省都开；旧工程缺字段也按开（与引擎缺键行为一致），显式 false 仍为中性。
  stabilityCorrection: true,
  // 规范 §1.14：土壤表面阻抗方法 sellers（Sellers 1992，rss = exp(8.206 − 4.255·θ/θs)）| constant（材质 rss 常数）。
  rssMethod: 'sellers',
  rssMethods: Object.freeze(['sellers', 'constant']),
  // 规范 §1.16：土壤热物性方法 johansen（λ、C 随含水量）| constant（材质 lambdas、cs·rhos 常数）。
  thermalMethod: 'johansen',
  thermalMethods: Object.freeze(['johansen', 'constant']),
  // 规范 §1.7：DOE-2 外表面粗糙度系数 R_f；0 = 按材质类别（一般/混凝土 1.52、玻璃/光伏 1.00、金属/车辆/船体 1.11）。
  roughnessMultiplier: 0,
  roughnessByCategory: Object.freeze({ general: 1.52, glass: 1.0, metal: 1.11 }),
  // 规范 §1.6：城市 Macdonald 形态参数（可选）。λp 未给出时引擎取 0.3（FacetEB 由几何推算），λf 未给出时取 λp。
  urbanPlanAreaIndex: 0.3,
  // 规范 §1.4：裸土 kB⁻¹，0 = 按公式（Yang 2008 / Kanda 2007 / Brutsaert），> 0 为显式覆盖（上限 STREAM 20、FacetEB/VoxelEB 25）。
  heatRoughnessKb: 0,
  // 规范 §1.17：深层土柱（STREAM depth、FacetEB/VoxelEB 方法 2）顶层 1 cm、逐层 ×1.3 加厚到 3 m，共 17 层，下边界零通量。
  soilColumnLayers: 17,
  soilColumnDepth: 3
})

// 光谱缺 refTir 时的回退：BSM（土壤）0.045，其余 0.025（与引擎 fileio_json.cpp / facetrtcore.cpp / fileio.cpp 相同）。
export const tirReflectanceFallback = (model) =>
  model === 'BSM' ? SCENE_FALLBACKS.soilTirReflectance : SCENE_FALLBACKS.tirReflectance
