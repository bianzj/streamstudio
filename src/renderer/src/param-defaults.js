// ==========================================================================
// 文件：src/renderer/src/param-defaults.js
// 功能：2026-12-08 参数统一——界面与服务端共用的参数缺省（单一 JS 定义）。数值取自
//       docs/param-audit/canonical.md（用户规则：同一个变量在各模块、各语言里用同一个参数值），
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
  // 三维控制项：新建工程、缺字段和标准画质取同一组值（引擎 shared/io/scene_defaults.h）。
  voxelCollisionOrders: 3,
  shortwaveScatteringOrders: 2,
  soilInertiaHistory: 'full',
  radiationSolver: 'accelerated',
  directFraction: 0.8,
  // 2026-12-09 方法选项（决定 #12）：0.2 只是 diffuseSplit = fixed（备选）时的固定散射比例；缺省直散拆分为 erbs
  //   （逐节点：有实测直散列时用实测，否则 Erbs 1982），见 METHOD_OPTIONS.diffuseSplit。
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
  soilMoistureFraction: 0.25,  // BSM / soilSet SMC，体积含水量 m³/m³
  drySoilMoisture: 0.10,
  wetSoilMoisture: 0.35,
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
  wallThickness: 0.5,          // 面元、体元均质墙回退 m
  wallConductivity: 1.5,       // W m⁻¹ K⁻¹
  wallDensity: 1000,           // rhos（ρ·cp = 1.0e6 J m⁻³ K⁻¹）
  wallSpecificHeat: 1000,      // cs
  wallIndoorTemperature: 22,   // ℃（295.15 K，建筑供暖）
  // 2026-12-08 公式统一（规范 §1.18）：墙体/船体钢板室内侧换热系数 8 → 7.69 W m⁻² K⁻¹（ISO 6946 Rsi = 0.13 m² K/W，
  // 与引擎 unified_exchange.h kIndoorConvection、facetrtcore.cpp 缺键回退相同）。
  wallIndoorHeatTransferCoefficient: 7.69
})

// 船体和车辆等材料的舱内边界不跟随建筑供暖设定。显式材料参数优先。
export const wallIndoorFallback = (type) => type === 'Building' || type === 'building' ? SCENE_FALLBACKS.wallIndoorTemperature : 24

// 已有建筑的缺键值来自引擎，不从新建分层预设补齐。未指定层时保持均质墙。
export function buildingWallParams(item) {
  const p = item?.params || {}
  if (!['Building', 'building'].includes(item?.type) || item.energyModel || p.wallMode !== 'wall') return p
  const f = SCENE_FALLBACKS
  return { ...p, thickness: p.thickness ?? f.wallThickness, lambdas: p.lambdas ?? f.wallConductivity,
    rhos: p.rhos ?? f.wallDensity, cs: p.cs ?? f.wallSpecificHeat, indoorTemperature: p.indoorTemperature ?? f.wallIndoorTemperature,
    indoorHeatTransferCoefficient: p.indoorHeatTransferCoefficient ?? f.wallIndoorHeatTransferCoefficient }
}

// 新输入、序列化和物理计算只接受体积分数。旧工程迁移只在项目导入边界执行。
export function soilVolumeFraction(value, fallback, label = '土壤体积含水量') {
  if (value === undefined || value === null || (typeof value === 'string' && !value.trim())) return fallback
  const fraction = typeof value === 'number' || typeof value === 'string' ? Number(value) : NaN
  if (!Number.isFinite(fraction) || fraction < 0 || fraction > 1) {
    throw new RangeError(`${label}只接受 0..1 m³/m³ 的体积分数（例如 0.25），请勿填写百分数`)
  }
  return fraction
}

// 按背景的实际绑定取静态状态，不把材质值写入可能由多个对象共用的光谱。
export function backgroundSoilState(c) {
  const bg = c.scene?.background
  const material = bg?.materialName && c.materials?.findLast(m => m.name === bg.materialName)
  const spectrum = bg?.spectralName && c.spectra?.findLast(s => s.name === bg.spectralName)
  const isSoil = type => type === 'Soil' || type === 'soil'
  const soil = material && isSoil(material.type ?? 'Soil') && isSoil(bg.materialType ?? 'Soil') &&
    !['wood', 'photovoltaic'].includes(material.energyModel) && !['wood', 'photovoltaic'].includes(bg.energyModel)
    ? material : undefined
  const materialSMC = soilVolumeFraction(soil?.params?.SMC, undefined, 'Soil SMC')
  const spectrumSMC = spectrum?.model === 'BSM' ? soilVolumeFraction(spectrum.params?.SMC, undefined, 'BSM SMC') : undefined
  return {
    smc: materialSMC ?? spectrumSMC ?? SCENE_FALLBACKS.soilMoistureFraction,
    saturation: soilVolumeFraction(soil?.params?.Satwater, SCENE_FALLBACKS.saturatedMoisture, 'Satwater'),
    sourceMaterial: materialSMC === undefined ? undefined : soil
  }
}

// 2026-12-08 公式统一（docs/param-audit/formula-spec.md）：同一物理关系在 STREAM / FacetEB / VoxelEB 只有一种做法，
// 界面的新建缺省、缺字段回退与说明文字取这里的值（与引擎 shared/physics/unified_exchange.h 及各引擎读入缺省一致）。
export const FORMULA_DEFAULTS = Object.freeze({
  // 规范 §1.23：Monin–Obukhov 稳定度修正三个引擎缺省都开；旧工程缺字段也按开（与引擎缺键行为一致），显式 false 仍为中性。
  stabilityCorrection: true,
  // 2026-12-09 方法选项（决定 #8、#9）：土壤表面阻抗 / 热物性方法的键名统一为 soilResistanceMethod / soilThermalMethod，
  //   取值与缺省见下方 METHOD_OPTIONS（旧键 rssMethod、thermalMethod、soilResistance.method、soilThermal 只作别名读取）。
  // 规范 §1.7：DOE-2 外表面粗糙度系数 R_f；0 = 按材质类别（一般/混凝土 1.52、玻璃/光伏 1.00、金属/车辆/船体 1.11）。
  roughnessMultiplier: 0,
  roughnessByCategory: Object.freeze({ general: 1.52, glass: 1.0, metal: 1.11 }),
  // 规范 §1.6：城市 Macdonald 形态参数（可选）。λp 未给出时引擎取 0.3（FacetEB 由几何推算），λf 未给出时取 λp。
  urbanPlanAreaIndex: 0.3,
  // 规范 §1.4：裸土 kB⁻¹。2026-12-09 方法选项（决定 #2）：由 heatRoughnessMethod（formula | constant）决定；
  //   constant 的值为 heatRoughnessKb，三个引擎上限统一 25（超出夹到 25 并警告），constant 未给值时用 ln 10 = 2.302585092994046（与引擎共用库 kKbConstantDefault 相同）。
  heatRoughnessKb: 0,
  heatRoughnessKbMax: 25,
  heatRoughnessKbConstant: 2.302585092994046,
  // 规范 §1.17：深层土柱（STREAM depth、FacetEB/VoxelEB 方法 2）顶层 1 cm、逐层 ×1.3 加厚到 3 m，共 17 层，下边界零通量。
  soilColumnLayers: 17,
  soilColumnDepth: 3
})

// 2026-12-09 方法选项（docs/param-audit/method-options-decisions.md）：三个引擎与界面共用的
//   方法键、取值与默认。values 的第一个为推荐值（新工程与缺字段时的默认）；ui 为界面下拉里出现的取值（推荐 + 备选），
//   其余取值为隐藏项（只在配置里，读旧工程时保留不丢）。各引擎的容器：STREAM temperature.energy.*，
//   FacetEB/VoxelEB configuration.control.*（diffuseSplit 在 light，soilEmissivityModel 在 scene.background，
//   soilResistanceMethod / soilThermalMethod 在 Soil 材质 params）。别名转换见 method-options.js。
export const METHOD_OPTIONS = Object.freeze({
  stabilityCorrection: Object.freeze({ values: Object.freeze([true, false, 'prescribedL']), ui: Object.freeze([true]) }),          // 决定 #1
  heatRoughnessMethod: Object.freeze({ values: Object.freeze(['formula', 'constant']), ui: Object.freeze(['formula', 'constant']) }), // #2
  urbanRoughnessMethod: Object.freeze({ values: Object.freeze(['macdonald', 'ruleOfThumb']), ui: Object.freeze(['macdonald', 'ruleOfThumb']) }), // #3
  longwaveFallback: Object.freeze({ values: Object.freeze(['prata', 'brutsaert', 'swinbank', 'none']), ui: Object.freeze(['prata', 'brutsaert']) }), // #4
  skyAngularModel: Object.freeze({ values: Object.freeze(['isotropic', 'angular']), ui: Object.freeze(['isotropic', 'angular']) }),   // #5
  canopyResistanceNetwork: Object.freeze({ values: Object.freeze(['ground', 'scope']), ui: Object.freeze(['ground']) }),             // #6
  soilBottomBoundary: Object.freeze({ values: Object.freeze(['zeroFlux', 'fixedTemperature']), ui: Object.freeze(['zeroFlux']) }),    // #7
  soilResistanceMethod: Object.freeze({ values: Object.freeze(['sellers', 'constant']), ui: Object.freeze(['sellers', 'constant']) }), // #8
  soilThermalMethod: Object.freeze({ values: Object.freeze(['johansen', 'constant']), ui: Object.freeze(['johansen', 'constant']) }),  // #9
  soilHeatMethod: Object.freeze({ values: Object.freeze(['surface', 'depth', 'direct']), ui: Object.freeze(['surface', 'depth']) }),   // #10
  // #11：md12 只有三维引擎实现，cb6f（2026-12-27，Johnson & Berry 2021）只有 STREAM 实现；两边界面各列什么见 PHOTOSYNTHESIS_CHOICES。
  photosynthesisModel: Object.freeze({ values: Object.freeze(['collatz', 'md12', 'cb6f']), ui: Object.freeze(['collatz', 'md12', 'cb6f']) }),
  diffuseSplit: Object.freeze({ values: Object.freeze(['erbs', 'fixed']), ui: Object.freeze(['erbs', 'fixed']) }),                    // #12
  soilEmissivityModel: Object.freeze({ values: Object.freeze(['hapke', 'constant']), ui: Object.freeze(['hapke', 'constant']) }),      // #13
  // #15（2026-12-20）：土壤水分胁迫作用对象。vcmaxG0 推荐（β 同时乘 Vcmax 与 g0）；vcmax 为原做法，隐藏（只在配置里）。
  leafStressTarget: Object.freeze({ values: Object.freeze(['vcmaxG0', 'vcmax']), ui: Object.freeze(['vcmaxG0']) }),
  // 2026-12-24：VoxelEB 土壤水柱（configuration.scene.soilWater）的方法，取值与 voxeleb/cpu_water_input.h 相同。
  infiltration: Object.freeze({ values: Object.freeze(['green-ampt', 'constant']), ui: Object.freeze(['green-ampt', 'constant']) }),
  percolation: Object.freeze({ values: Object.freeze(['campbell', 'capped']), ui: Object.freeze(['campbell', 'capped']) }),
  lateralFlow: Object.freeze({ values: Object.freeze(['routing', 'none']), ui: Object.freeze(['routing', 'none']) }),
  ponding: Object.freeze({ values: Object.freeze(['fill-spill', 'none']), ui: Object.freeze(['fill-spill', 'none']) }),
  boundary: Object.freeze({ values: Object.freeze(['open', 'closed']), ui: Object.freeze(['open', 'closed']) }),
  interception: Object.freeze({ values: Object.freeze(['bucket', 'none']), ui: Object.freeze(['bucket', 'none']) }),
  wetCanopy: Object.freeze({ values: Object.freeze(['deardorff', 'none']), ui: Object.freeze(['deardorff', 'none']) }),
  overlandFlow: Object.freeze({ values: Object.freeze(['kinematic', 'instant']), ui: Object.freeze(['kinematic']) }),
  soilSpectrum: Object.freeze({ values: Object.freeze(['per-column', 'field-mean']), ui: Object.freeze(['per-column']) })
})
// 土壤水柱的方法键（都在 configuration.scene.soilWater 下）。
export const SOIL_WATER_METHOD_KEYS = Object.freeze(['infiltration', 'percolation', 'lateralFlow', 'ponding', 'boundary',
  'overlandFlow', 'interception', 'wetCanopy', 'soilSpectrum'])
// 土壤水柱数值参数：[引擎缺省, 下限, 上限]，与 cpu_water_column.h / cpu_water_input.h 相同。工程没写的键由引擎取缺省。
//   saturatedConductivityMmDay 与 lateralConductivityMmDay 的缺省跟随其他键，记为 null。
export const SOIL_WATER_NUMBERS = Object.freeze({
  rootDepthM: Object.freeze([1.0, 0.001, 100]),
  wiltingPoint: Object.freeze([0.10, 0, 1]),
  fieldCapacity: Object.freeze([0.32, 0, 1]),
  saturation: Object.freeze([SCENE_FALLBACKS.saturatedMoisture, 0.01, 1]),
  infiltrationMmDay: Object.freeze([100, 0, 1e6]),
  drainageMmDay: Object.freeze([100, 0, 1e6]),
  saturatedConductivityMmDay: Object.freeze([null, 0, 1e6]),
  wettingFrontSuctionMm: Object.freeze([110, 0, 1e5]),
  campbellB: Object.freeze([5.39, 1, 30]),
  lateralConductivityMmDay: Object.freeze([null, 0, 1e6]),
  stressCriticalWetness: Object.freeze([0.6, 0, 1]),
  stressWiltingWetness: Object.freeze([0.2, 0, 1]),
  interceptionPerLai: Object.freeze([0.2, 0, 10]),
  depressionStorageMm: Object.freeze([2, 0, 1000]),
  pondSpectrumMm: Object.freeze([1, 0, 1000]),
  manningN: Object.freeze([0.1, 0.005, 2]),
  soilSpectrumStep: Object.freeze([0.01, 0.001, 0.1])
})
export const SOIL_WATER_THICKNESS = Object.freeze([0.10, 0.90, 2.00])
// 光合模型下拉在两类引擎里的可选值（推荐在前）。
export const PHOTOSYNTHESIS_CHOICES = Object.freeze({ scene: Object.freeze(['collatz', 'md12']), stream: Object.freeze(['collatz', 'cb6f']) })
// 方法键的推荐（默认）值：values 的第一个。
export const methodDefault = (key) => METHOD_OPTIONS[key].values[0]

// 光谱缺 refTir 时的回退：BSM（土壤）0.045，其余 0.025（与引擎 fileio_json.cpp / facetrtcore.cpp / fileio.cpp 相同）。
export const tirReflectanceFallback = (model) =>
  model === 'BSM' ? SCENE_FALLBACKS.soilTirReflectance : SCENE_FALLBACKS.tirReflectance

// 2026-12-15：大气参数取值范围统一（三维与像元同值；此前三维 waterVapor 0.5–5、visibility 10–50，像元 0–20、0.5–200）。
//   waterVapor：柱状水汽 g cm⁻²（≈ cm 可降水），visibility：能见度 km；default 为缺省值。
//   C++ / Python 侧由各自模块改为同值；超出 MODTRAN LUT 节点范围时由 LUT 插值端夹到边界节点。
export const ATMOSPHERE_RANGES = Object.freeze({
  waterVapor: Object.freeze({ min: 0, max: 20, default: 2 }),
  visibility: Object.freeze({ min: 0.5, max: 200, default: 23 })
})

// 2026-12-15：按 ATMOSPHERE_RANGES 规整大气参数：null / 空串 / 非数字取缺省（0 是有效水汽，不再被 `|| 2` 改掉），再夹到范围内。
export function clampAtmosphereValue(key, value) {
  const range = ATMOSPHERE_RANGES[key]
  const missing = value === null || value === undefined || (typeof value === 'string' && value.trim() === '')
  const parsed = missing ? NaN : Number(value)
  const finite = Number.isFinite(parsed) ? parsed : range.default
  return Math.max(range.min, Math.min(range.max, finite))
}

// 仅在兼容两种单位的波段入口调用一次：正值 ≤ 50 视作 µm，其余按 nm 传递。
export function bandToNm(value) {
  const v = Number(value)
  return v > 0 && v <= 50 ? v * 1000 : v
}

// 光学上界含 2500 nm；与三维引擎相同，超过边界才按热辐射处理。
export const OPTICAL_MAX_NM = 2500
export function isThermalBand(value) {
  return bandToNm(value) > OPTICAL_MAX_NM
}

// 成像、反演与三尺度汇总共用的 Planck 常数（CODATA 2018；W m⁻² sr⁻¹ µm⁻¹，λ 用 µm）。
export const PLANCK_C1 = 1.19104297239718841e8
export const PLANCK_C2 = 14387.768775039338
// 由温度（K）和波长（µm）计算单色黑体辐亮度；非正输入返回 NaN。
export function planckRadiance(temperatureK, wavelengthUm) {
  if (!(temperatureK > 0) || !(wavelengthUm > 0)) return NaN
  return PLANCK_C1 / (wavelengthUm ** 5 * Math.expm1(PLANCK_C2 / (wavelengthUm * temperatureK)))
}
// 反解同一波长的亮温（K）；用 log1p 减小小比值下的精度损失。
export function brightnessTemperature(radiance, wavelengthUm) {
  if (!(radiance > 0) || !(wavelengthUm > 0)) return NaN
  return PLANCK_C2 / (wavelengthUm * Math.log1p(PLANCK_C1 / (radiance * wavelengthUm ** 5)))
}
