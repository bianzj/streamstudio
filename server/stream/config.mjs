// ==========================================================================
// 文件：config.mjs
// 功能：STREAM 影像模拟（stream-image-project v2）的工程文件读写，以及由工作台的 scene
//   生成并校验引擎配置（stream-image-config v2）。校验在提交时完成，避免任务出队、输出目录
//   建好之后才由引擎报错
// 主要模块：
//   1. 基础常量与小工具：PROJECT_FILE、OVERPASS/validUtcParts（过境时刻）、spinupNodes、
//      iterationCount、hasNumber
//   2. 能量平衡参数校验：ENERGY_KEYS、validateEnergy、unknownEnergyFields
//   3. 旧版工程迁移：localToUtc、migrateScene（v1 stream-scene-project → v2）
//   4. 路径映射：filePaths、mapStreamScenePaths（读工程转绝对路径，存工程转相对路径）
//   5. createProjectStore 工厂：readProjectFile / saveProjectFile、输入字段与波段校验
//      （inputField、bands、existingFile）、buildInversion、buildAssimilation、
//      buildEngineConfig、sceneWarnings
// 数据流：界面 scene → migrateScene → buildEngineConfig（校验 + 规整）→ 引擎 JSON 配置，
//   由 server/stream/index.mjs 写盘并启动 stream-engine.exe；气象强迫块来自 forcing.mjs
// 与其他文件的关系：校验范围与 models/engine/shared/imaging/config.cpp 保持一致；
//   字段含义见 models/engine/docs/stream.md 的 stream-image-config v2 一节
// 约定：过境时刻为 UTC（ISO，以 Z 结尾）；温度 K；角度度；波长光学 nm、热红外 μm；
//   路径在引擎配置中为 Windows 绝对路径，在工程文件中尽量用相对工程目录的写法
// ==========================================================================

// STREAM image project (stream-image-project v2) and engine configuration (stream-image-config v2).
// STREAM projects are independent of HiStream: inputs are never merged into the 3D project.json.
import { existsSync, mkdirSync, readFileSync, renameSync, statSync, unlinkSync, writeFileSync } from 'node:fs'
import { basename, dirname, extname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { isUnifiedProject } from '../../src/renderer/src/project-unified.js'
import { DEFAULT_MAX_UNCONVERGED_FRACTION, isMaxUnconvergedFraction } from '../../src/renderer/src/energy-convergence.js'
import { LSCT_DEFAULTS, METHOD_OPTIONS, clampAtmosphereValue, soilVolumeFraction } from '../../src/renderer/src/param-defaults.js'
// 2026-12-09 方法选项（决定 #1–#14）：temperature.energy / surface.urban[] 旧键与旧取值的别名转换（与界面同源）。
import { streamEnergyMethods, streamUrbanMethods } from '../../src/renderer/src/method-options.js'
import { createForcingRules, looksLikeMetadataPath } from './forcing.mjs'

// STREAM 工程文件名；COMPONENT_KEYS/LABELS 为四组分温度（光照/阴影土壤、光照/阴影叶片）
// 的键名与界面显示名；OVERPASS 为过境时刻的严格 ISO UTC 格式（秒可省略，必须以 Z 结尾）。
export const PROJECT_FILE = 'stream-project.json'
// 2026-12-08：逐像元植被参数（surface 下的栅格或常数字段），缺省按地类参数；2026-12-14 补齐 PROSPECT-D car/anth。
export const MAX_OPTICAL_BANDS = 512
export const MAX_THERMAL_BANDS = 64
export const MAX_MICROWAVE_BANDS = 64
export const MAX_RADAR_BANDS = 64
export const VEGETATION_FIELDS = [['cab', '叶绿素 Cab（μg cm⁻²）'], ['car', '类胡萝卜素 Car（μg cm⁻²）'], ['anth', '花青素 Anth（μg cm⁻²）'],
  ['cw', '等效水厚 Cw（cm）'], ['cdm', '干物质 Cdm（g cm⁻²）'], ['leafN', '叶片结构参数 N'],
  ['vcmax', 'Vcmax25（μmol m⁻² s⁻¹）'], ['vegetationHeight', '植被（冠层）高度（m）']]
const SPLIT_WINDOW_FIELDS = [
  ['btShort', '短波段亮温', false], ['btLong', '长波段亮温', false],
  ['waterVapour', '柱水汽', true], ['vza', '观测天顶角', true], ['mask', '云/无效掩膜', false]
]
const SPLIT_WINDOW_EMISSIVITY = [['emissivityShort', '短波段有效发射率'], ['emissivityLong', '长波段有效发射率']]
const SPLIT_WINDOW_TIRT = [
  ['lai', 'LAI'], ['soilShort', '短波段土壤发射率'], ['soilLong', '长波段土壤发射率'],
  ['leafShort', '短波段叶片发射率'], ['leafLong', '长波段叶片发射率'],
  ['sza', '太阳天顶角'], ['saa', '太阳方位角'], ['vaa', '观测方位角']
]

const COMPONENT_KEYS = ['soilSunlit', 'soilShaded', 'leafSunlit', 'leafShaded']
const COMPONENT_LABELS = { soilSunlit: '光照土壤温度', soilShaded: '阴影土壤温度', leafSunlit: '光照叶片温度', leafShaded: '阴影叶片温度' }
const OVERPASS = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})(?::(\d{2}))?Z$/
// 作用：对 OVERPASS 匹配结果做日历有效性校验（下面两行英文注释说明了原因）。
// 输入：正则 match；输出：布尔值。年份限制 1900–2200 与引擎 forcing/utc.cpp 一致。
// Strict calendar check of an OVERPASS match: Date.parse accepts 2019-02-30, 2019-04-31 and T24:00:00Z (rolled over by V8),
// which the engine rejects, so round-trip the parts through Date.UTC and reject any that change.
function validUtcParts(match) {
  const [year, month, day, hour, minute] = match.slice(1, 6).map(Number)
  const second = match[6] === undefined ? 0 : Number(match[6])
  if (year < 1900 || year > 2200) return false  // the engine (forcing/utc.cpp) accepts 1900–2200 only
  if (hour > 23 || minute > 59 || second > 59 || month < 1 || month > 12 || day < 1) return false
  const date = new Date(Date.UTC(year, month - 1, day, hour, minute, second))
  date.setUTCFullYear(year)  // years 0–99 are mapped to 1900+ by Date.UTC
  return date.getUTCFullYear() === year && date.getUTCMonth() === month - 1 && date.getUTCDate() === day
}
// 空串/空白/null 视为“未提供”，避免 Number('') === 0 被当成有效取值。
const hasNumber = (value) => value !== null && value !== undefined && String(value).trim() !== '' && Number.isFinite(Number(value))
// 作用：校验起转节点数 temperature.spinupHours 并取整，返回整数个“时次”（不是小时数）。
// 范围 0–240，与引擎一致；向上取整，减 1e-9 是为了吸收浮点误差（7.0000000001 仍得 7）。
function spinupNodes(value) {
  const number = Number(value)
  if (!Number.isFinite(number) || number < 0 || number > 240) throw new Error('起转节点数（temperature.spinupHours）须在 0–240 之间，缺省 7')
  return Math.ceil(number - 1e-9)
}

// 作用：校验能量平衡迭代次数 maxIterations：1–10000 的整数，否则报错。
function iterationCount(value) {
  const number = Number(value)
  if (!Number.isInteger(number) || number < 1 || number > 10000) throw new Error('能量平衡迭代次数 maxIterations 须为 1–10000 的整数')
  return number
}

// 模块：temperature.energy 的键白名单 ENERGY_KEYS 与数值校验 validateEnergy。
// validateEnergy 只拒绝引擎本身会拒绝的取值；空串/null/undefined 视为未给出，
// true/[]/{} 等不会被 Number() 悄悄转成 1/0/NaN。
// FIX(2026-11-24 S1): the engine's temperature.energy rules (config.cpp), checked at submission so a bad value fails here and
// not after the job has left the queue and its output folder exists. Only values the engine rejects are rejected.
export const ENERGY_KEYS = ['scheme', 'soilHeatMethod', 'temperatureMethod', 'diffuseFraction', 'enforceSolarLimit', 'iceMelt',
  'soilResistance', 'stomatalG0', 'minWindSpeed', 'maxAerodynamicResistance', 'referenceHeight', 'heatRoughnessKb',
  'soilEmissivity', 'soilEmissivityWet', 'soilEmissivityModel', 'soilEmissivityK', 'surfaceTemperatureNormalisation',
  'leafEmissivity', 'soilConductivity', 'soilVolumetricCapacity', 'soilThermal', 'soilHeatFraction', 'spectralBinNm',
  'maxIterations', 'maxUnconvergedFraction', 'outputEcoFluxes',
  'leafWaterStress', 'stressWiltingWetness', 'stressCriticalWetness',
  // 2026-12-09 方法选项（决定 #1–#13）：统一的方法键（soilThermal、soilResistance.method、diffuseFraction = −1 为旧别名，
  //   读入时由 streamEnergyMethods 转换；写给引擎只用新键）。deepSoilTemperature（K）为 soilBottomBoundary = fixedTemperature 的给定值。
  'stabilityCorrection', 'heatRoughnessMethod', 'urbanRoughnessMethod', 'longwaveFallback', 'skyAngularModel',
  'canopyResistanceNetwork', 'soilBottomBoundary', 'deepSoilTemperature', 'soilResistanceMethod', 'soilThermalMethod',
  'photosynthesisModel', 'diffuseSplit',
  // 2026-12-27：photosynthesisModel = cb6f 的 Vqmax25 / Vcmax25（缺省 3.5，界面不显示；超出 0.1–50 由引擎警告并取缺省）。
  'cb6fVqmaxRatio',
  // 2026-12-20 方法选项 #15：土壤水分胁迫作用对象（vcmaxG0 推荐 | vcmax 原做法）；逐像元土壤发射率栅格走 surface.soilEmissivity。
  'leafStressTarget']
// 2026-12-09 方法选项（决定 #8）：土壤表面阻抗方法 soilResistanceMethod（sellers 推荐 | constant），常数值仍为 soilResistance.value。
// 旧写法 soilResistance.method 为别名；只给 value 不给方法时按旧义视为 constant（与引擎 config.cpp 一致）。
export function soilResistanceMethod(energy) {
  const normalized = streamEnergyMethods(energy && typeof energy === 'object' ? energy : {})
  return normalized.soilResistanceMethod ?? METHOD_OPTIONS.soilResistanceMethod.values[0]
}
// 2026-12-08：只转写工程里实际给出的部分。只给 value（不给方法）按旧义写成 constant + value；
// 只给方法时不写 value（value 由地类表 soil.surfaceResistance 提供）；都没给时返回 {}，引擎按地类表。
// 2026-12-09：输入为（已做别名转换的）energy，输出新键 soilResistanceMethod 与 soilResistance.value。
export function soilResistanceOverride(energy) {
  const normalized = streamEnergyMethods(energy && typeof energy === 'object' ? energy : {})
  const value = hasNumber(normalized.soilResistance?.value) ? Number(normalized.soilResistance.value) : undefined
  return {
    ...(normalized.soilResistanceMethod ? { soilResistanceMethod: normalized.soilResistanceMethod } : {}),
    ...(value !== undefined ? { soilResistance: { value } } : {})
  }
}
// 区分数值输入和空白等非数值字段。
const isNumeric = (value) => typeof value === 'number' || (typeof value === 'string' && value.trim() !== '')
// 在任务排队前验证能量参数类型、方法和约束。
export function validateEnergy(energy) {
  if (!energy || typeof energy !== 'object') return
  // 只校验已提供的能量字段，错误附带具体参数名。
  const check = (key, ok, message) => {
    const value = energy[key]
    if (value === undefined || value === null || String(value).trim() === '') return
    // true / [] / {} would turn into 1 / 0 / NaN through Number(); only real numbers (or numeric text) count.
    if (!isNumeric(value) || !Number.isFinite(Number(value)) || !ok(Number(value))) throw new Error(`${key}：${message}`)
  }
  // 限制枚举字段为支持的方法选项。
  const choice = (key, allowed) => {
    if (energy[key] !== undefined && energy[key] !== null && energy[key] !== '' && !allowed.includes(energy[key]))
      throw new Error(`${key} 须为 ${allowed.join('、')} 之一`)
  }
  choice('soilHeatMethod', METHOD_OPTIONS.soilHeatMethod.values)
  choice('temperatureMethod', ['robust', 'direct'])
  check('diffuseFraction', (v) => v === -1 || (v >= 0 && v <= 1), '须为 0 到 1 之间的数（缺省 0.2）或 -1（Erbs）')
  check('maxUnconvergedFraction', isMaxUnconvergedFraction, '须在 1%–100% 之间')
  check('spectralBinNm', (v) => Number.isInteger(v) && v >= 1 && v <= 100, '须为 1–100 的整数（nm）')
  // 2026-12-08 公式统一（规范 §4）：≤0 表示按公式（Yang 2008 / Kanda 2007 / Brutsaert，按地类 ground.surface 选），>0 为显式覆盖；
  // 不写时服务端不转发，引擎按公式（config.cpp 缺省 −1）。
  // 2026-12-09 方法选项（决定 #2）：方法由 heatRoughnessMethod 给出；上限统一 25（sanitizeScene 先夹到 25 并警告，这里只拒绝非数）。
  check('heatRoughnessKb', (v) => v <= 25, '须不大于 25（heatRoughnessMethod = constant 时的 kB⁻¹）')
  // 2026-12-09 方法选项（决定 #1–#13）：方法键只接受统一取值（旧取值在 streamEnergyMethods 中按别名转换）。
  for (const key of ['heatRoughnessMethod', 'urbanRoughnessMethod', 'longwaveFallback', 'skyAngularModel', 'canopyResistanceNetwork',
    'soilBottomBoundary', 'soilResistanceMethod', 'soilThermalMethod', 'photosynthesisModel', 'diffuseSplit', 'soilEmissivityModel',
    'leafStressTarget']) {
    choice(key, METHOD_OPTIONS[key].values)
  }
  for (const key of ['stabilityCorrection', 'outputEcoFluxes']) {
    if (energy[key] !== undefined && energy[key] !== null && energy[key] !== '' && typeof energy[key] !== 'boolean')
      throw new Error(`${key} 须为 true 或 false`)
  }
  check('deepSoilTemperature', (v) => v > 200 && v < 350, '须在 200–350 K 之间（固定深层温度下边界）')
  check('soilEmissivityK', (v) => v > 0, '须大于 0')
  check('soilEmissivity', (v) => v > 0 && v <= 1, '须在 (0, 1] 之间')
  // 原生以 0.955 校验未给全局干端时的湿端下限；不据此覆盖地类表或逐像元干端。
  check('soilEmissivityWet', (v) => v < 0 || (v >= (hasNumber(energy.soilEmissivity) ? Number(energy.soilEmissivity) : 0.955) && v <= 1),
    '须不小于 soilEmissivity（缺省 0.955）且不大于 1，负数表示使用内置增量')
  check('soilHeatFraction', (v) => v >= 0 && v <= 1, '须在 0 与 1 之间')
  check('leafEmissivity', (v) => v > 0 && v <= 1, '须在 (0, 1] 之间')
  check('stomatalG0', (v) => v > 0, '须大于 0')
  check('minWindSpeed', (v) => v >= 0, '须不小于 0')
  check('referenceHeight', (v) => v > 0, '须大于 0')
  check('soilConductivity', (v) => v > 0, '须大于 0')
  check('soilVolumetricCapacity', (v) => v > 0, '须大于 0')
  choice('soilThermal', ['moisture', 'constant'])  // 默认在前（2026-12-06）
  choice('leafWaterStress', ['moisture', 'constant'])
  check('stressWiltingWetness', (v) => v >= 0 && v + 1e-6 < (hasNumber(energy.stressCriticalWetness) ? Number(energy.stressCriticalWetness) : 0.6),
    '须不小于 0 且比 stressCriticalWetness（缺省 0.6）低超过 1e-6')
  check('stressCriticalWetness', (v) => v <= 1 && v > (hasNumber(energy.stressWiltingWetness) ? Number(energy.stressWiltingWetness) : 0.2) + 1e-6,
    '须比 stressWiltingWetness（缺省 0.2）高超过 1e-6 且不大于 1')
}
// Fields of temperature.energy that are not known to the engine mapping; they are ignored (never an error, so old
// projects keep running) and reported back to the user as warnings.
export function unknownEnergyFields(scene) {
  const energy = scene?.temperature?.energy
  if (!energy || typeof energy !== 'object' || Array.isArray(energy)) return []
  return Object.keys(energy).filter((key) => !ENERGY_KEYS.includes(key) && !RETIRED_ENERGY_KEYS.includes(key))
}
// 2026-12-06（单一参考原则：每项能力只放一个参考实现）已取消的选项。旧工程里还写着这些键时不报错：
// sanitizeScene 把它们从拷贝里去掉并登记一条 warning（见该函数第 5 步）。
//   temperature.energy.jointSolver：联合求解后备固定为只对主求解未闭合的像元 / 时次启用，没有开关；
//   temperature.energy.maxStabilityIterations（2026-12-06 审计 A10）：早已不用（温度与 1/L 共用 maxIterations），不再转给引擎；
//   temperature.energy.scheme 只有 tirt（服务端总是写 tirt；旧值 tirt-analytic 等登记 warning）；
//   surface.terrain.mode = composite：facet（DEM 面元法）的旧名，映射为 facet 并登记 warning；
//   surface.canopyClosure 与冠层结构条目的 closure：冠层闭合只有 standard（upgrade 级别已去掉）；
//   surface.terrain.mode = hill / ridge：复合地形只留统计锥群 cones，引擎把旧模式换算成同坡度、同覆盖度的锥群。
export const RETIRED_ENERGY_KEYS = ['jointSolver', 'maxStabilityIterations']
const RETIRED_ENERGY_REASONS = {
  jointSolver: '联合求解后备固定为只对主求解未闭合的像元/时次启用',
  maxStabilityIterations: '已不使用，温度与稳定度 1/L 共用 maxIterations'
}
export const RETIRED_TERRAIN_MODES = ['hill', 'ridge']

// 作用：把旧版（v1）工程的本地日期、时钟、时区（相对 UTC 的小时数）换算成 ISO UTC 过境时刻。
// 时区缺省或无效时按 +8（北京时间）处理，保持旧工程行为；格式不合法返回空串。
// Local date + clock + UTC offset (v1 projects) -> ISO UTC overpass.
export function localToUtc(date, time, timezone) {
  const day = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(date || ''))
  const clock = /^(\d{1,2}):(\d{2})(?::(\d{2}))?$/.exec(String(time || ''))
  if (!day || !clock) return ''
  if (!validUtcParts([null, ...day.slice(1), ...clock.slice(1)])) return ''
  const offset = timezone === null || timezone === undefined || String(timezone).trim() === '' || !Number.isFinite(Number(timezone)) ? 8 : Number(timezone)
  const ms = Date.UTC(Number(day[1]), Number(day[2]) - 1, Number(day[3]), Number(clock[1]), Number(clock[2]), Number(clock[3] || 0)) - offset * 3600000
  const converted = new Date(ms)
  return Number.isFinite(converted.getTime()) ? converted.toISOString().replace(/\.\d{3}Z$/, 'Z') : ''
}

// 作用：把 v1 单景工程的 scene 迁移为 v2 形态（surface/view/temperature 等分块）。
// v1 没有能量平衡，温度一律按 RT 模式并以 components.source='fields' 读取组分温度。
// v1 (stream-scene-project) form -> v2 form. v2 forms pass through unchanged.
export function migrateScene(scene) {
  if (!scene || typeof scene !== 'object') return null
  if (scene.surface || scene.overpass) return scene
  const inputs = scene.inputs || {}
  const thermal = scene.thermal || {}
  return {
    name: scene.name, outputRoot: scene.outputRoot,
    overpass: localToUtc(scene.time?.date, scene.time?.time, scene.time?.timezone),
    surface: { type: inputs.type, lai: inputs.lai, soilMoisture: inputs.soilMoisture, dem: inputs.dem, latitude: inputs.latitude, longitude: inputs.longitude },
    locationSource: scene.locationSource,
    view: { vza: inputs.vza, vaa: inputs.vaa },
    region: scene.region,
    optical: scene.optical,
    thermal: { enabled: thermal.enabled, preset: thermal.preset, bands: thermal.bands },
    temperature: { mode: 'rt', components: { source: 'fields', ...(thermal.components || {}) } }
  }
}

// 作用：2026-12-09 方法选项（决定 #1–#14）：读写工程时把 temperature.energy 与 surface.urban[] 的旧键 / 旧取值换成统一新键
//   （原地修改 scene）。读：工作台下拉显示的就是新键；写：新保存的工程只含新键。别名规则见 method-options.js。
export function migrateMethodKeys(scene) {
  if (!scene || typeof scene !== 'object') return scene
  const energy = scene.temperature?.energy
  if (energy && typeof energy === 'object' && !Array.isArray(energy)) scene.temperature.energy = streamEnergyMethods(energy)
  const urban = scene.surface?.urban
  if (urban && typeof urban === 'object') scene.surface.urban = Array.isArray(urban) ? urban.map(streamUrbanMethods) : streamUrbanMethods(urban)
  return scene
}

// 作用：收集 scene 中所有“栅格输入字段”对象（地表、观测几何、组分、反演观测与掩膜、
// 同化视角几何、天空长波），只保留带 file 路径的字段，供 mapStreamScenePaths 批量改写路径。
function filePaths(scene) {
  const inversion = scene.inversion || {}
  const observationFields = (Array.isArray(inversion.observations) ? inversion.observations : [])
    .flatMap((item) => [item?.value, item?.vza, item?.vaa])
  const viewFields = (Array.isArray(scene.assimilation?.views) ? scene.assimilation.views : []).flatMap((item) => [item?.vza, item?.vaa])
  const terrain = scene.surface?.terrain
  const mw = scene.microwave
  const mwFields = mw && typeof mw === 'object' ? [mw.clayFraction, mw.clay_fraction, mw.roughnessRmsMm, mw.roughness_rms_mm, mw.correlationLengthMm, mw.correlation_length_mm] : []
  const rd = scene.radar
  const rdFields = rd && typeof rd === 'object' ? [rd.roughnessRmsMm, rd.roughness_rms_mm] : []
  const fields = [...Object.values(scene.surface || {}), terrain?.slope, terrain?.aspect, terrain?.density, ...Object.values(scene.view || {}),
    ...COMPONENT_KEYS.map((key) => scene.temperature?.components?.[key]), ...observationFields, inversion.mask, ...viewFields,
    ...[...SPLIT_WINDOW_FIELDS, ...SPLIT_WINDOW_EMISSIVITY].filter(([key]) => key !== 'mask').map(([key]) => inversion[key]),
    ...SPLIT_WINDOW_TIRT.map(([key]) => inversion.tirt?.[key]), inversion.laiMask, scene.skyLongwave, ...mwFields, ...rdFields]
  return fields.filter((field) => field && typeof field === 'object' && String(field.file || '').trim())
}

// 作用：就地把 scene 里出现的所有路径用 convert(path[, 'output']) 改写，并返回 scene。
// 覆盖：栅格字段、组分文件、ERA5/气象强迫数据包与站点文件及元数据路径（仅当看起来是路径时）、
// 同化的数据/误差/QA 文件与各视角文件、outputRoot（第二参数 'output'）。
// 用途：读工程时相对路径 → 绝对路径；保存时绝对路径 → 工程目录内的相对路径。
export function mapStreamScenePaths(scene, convert) {
  for (const field of filePaths(scene)) field.file = convert(field.file)
  for (const key of ['coefficients', 'reflectance'])
    if (String(scene.inversion?.[key] || '').trim()) scene.inversion[key] = convert(scene.inversion[key])
  const components = scene.temperature?.components
  if (components && String(components.file || '').trim()) components.file = convert(components.file)
  const era5 = scene.temperature?.era5
  if (era5 && String(era5.pack || '').trim()) era5.pack = convert(era5.pack)
  const forcing = scene.temperature?.forcing
  if (forcing && typeof forcing === 'object') {
    if (String(forcing.pack || '').trim()) forcing.pack = convert(forcing.pack)
    if (Array.isArray(forcing.files)) forcing.files = forcing.files.map((file) => String(file || '').trim() ? convert(file) : file)
    if (looksLikeMetadataPath(forcing.metadata)) forcing.metadata = convert(forcing.metadata)
  }
  if (looksLikeMetadataPath(scene.temperature?.forcingMetadata)) scene.temperature.forcingMetadata = convert(scene.temperature.forcingMetadata)
  const assimilation = scene.assimilation
  if (assimilation && typeof assimilation === 'object') {
    for (const key of ['data', 'optical', 'uncertainty', 'covariance', 'qa', 'opticalUncertainty', 'opticalQa'])
      if (String(assimilation[key] || '').trim()) assimilation[key] = convert(assimilation[key])
    for (const view of Array.isArray(assimilation.views) ? assimilation.views : [])
      for (const key of ['data', 'uncertainty', 'qa'])
        if (view && String(view[key] || '').trim()) view[key] = convert(view[key])
  }
  // 2026-12-08：用户地类参数文件（classTable 为路径字符串或 {file, entries}）。
  if (typeof scene.classTable === 'string' && scene.classTable.trim()) scene.classTable = convert(scene.classTable)
  else if (scene.classTable && typeof scene.classTable === 'object' && String(scene.classTable.file || '').trim())
    scene.classTable.file = convert(scene.classTable.file)
  if (scene.atmosphere && typeof scene.atmosphere === 'object' && String(scene.atmosphere.lutFile || '').trim())
    scene.atmosphere.lutFile = convert(scene.atmosphere.lutFile)
  if (String(scene.outputRoot || '').trim()) scene.outputRoot = convert(scene.outputRoot, 'output')
  return scene
}

// 模块：STREAM 工程存取与引擎配置生成的工厂。注入主机路径换算 normalizeHostPath 和
// Windows 路径显示 windowsPath；内部包含工程读写（readProjectFile/saveProjectFile）、
// 各输入块校验与组装（inputField/bands/buildInversion 等）以及运行配置生成。
// 2026-12-15：projectAssetPath 由 server.mjs 注入（资源路径解析规则只此一份）。
export function createProjectStore({ normalizeHostPath, windowsPath, forcingDirectories = () => [], projectAssetPath = null }) {
  const forcingRules = createForcingRules({ normalizeHostPath, windowsPath })
  // 按 UTF-8 解析工程 JSON 并处理文件头标记。
  const readDocument = (path) => {
    try { return JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, '')) } catch { return null }
  }

  // 作用：读取 STREAM 工程文件（目录则依次找 stream-project.json 与 project.json）。
  // 步骤：解析 JSON → 统一工程直接返回 null（STREAM 不通过它打开）→ 校验 kind 与版本
  // （v1 stream-scene-project 或 v2 stream-image-project）→ 迁移为 v2 → 把相对路径转成绝对路径。
  // 输出：{ path, name, description, migrated, scene } 或 null（不是 STREAM 工程时）。
  // 统一工程（project.json，format: stream-studio-project）里 STREAM 的输入在 engines.stream，
  // 地理/时间/观测几何等共享输入在 shared；这里编译成工作台认识的 scene。
  function readProjectFile(value) {
    let path = resolve(normalizeHostPath(String(value || '').replace(/^"|"$/g, '')))
    if (existsSync(path) && statSync(path).isDirectory()) {
      path = [join(path, PROJECT_FILE), join(path, 'project.json')].find((candidate) => existsSync(candidate)) || join(path, PROJECT_FILE)
    }
    if (!existsSync(path) || !statSync(path).isFile() || extname(path).toLowerCase() !== '.json') return null
    const source = readDocument(path)
    if (!source) return null
    const baseDir = dirname(path)
    // STREAM 工程与三维工程独立：统一 project.json 不作为 STREAM 工程打开。
    if (isUnifiedProject(source)) return null
    if (source?.kind === 'stream-scene-project') {
      if (source.schemaVersion !== 1) throw new Error(`不支持的 STREAM 单景工程版本：${source.schemaVersion}`)
    } else if (source?.kind === 'stream-image-project') {
      if (source.schemaVersion !== 2) throw new Error(`不支持的 STREAM 影像模拟工程版本：${source.schemaVersion}`)
    } else return null
    const scene = migrateScene(structuredClone(source.scene))
    if (!scene) throw new Error('STREAM 工程缺少 scene 配置')
    migrateMethodKeys(scene)
    mapStreamScenePaths(scene, (file) => windowsPath(resolve(baseDir, normalizeHostPath(String(file).trim()))))
    return { path: windowsPath(path), name: String(source.name || basename(baseDir)), description: String(source.description || ''),
      migrated: source.kind === 'stream-scene-project', scene }
  }

  // 作用：保存 STREAM 工程文件（kind=stream-image-project, schemaVersion=2），返回重新读取的结果。
  // 步骤：确定目标路径 → 迁移 scene → 路径换成相对工程目录的写法（目录外保持绝对路径）
  // → 已存在的文件必须本身是 STREAM 工程才允许覆盖（overwrite=false 时一律拒绝）→ 写盘。
  // Paths inside the project folder are stored relative to it.
  function saveProjectFile(data) {
    const target = data.path
      ? resolve(normalizeHostPath(String(data.path).trim()))
      : join(resolve(normalizeHostPath(String(data.directory || '').trim())), PROJECT_FILE)
    if (!isAbsolute(target) || extname(target).toLowerCase() !== '.json') throw new Error('工程文件须为 .json 的绝对路径')
    const scene = data.scene && typeof data.scene === 'object' ? migrateScene(structuredClone(data.scene)) : null
    if (!scene) throw new Error('缺少影像模拟配置')
    migrateMethodKeys(scene)
    const baseDir = dirname(target)
    const stored = structuredClone(scene)
    mapStreamScenePaths(stored, (file) => {
      const absolute = resolve(normalizeHostPath(String(file).trim()))
      const inside = relative(baseDir, absolute)
      return inside && inside !== '..' && !inside.startsWith(`..${sep}`) && !isAbsolute(inside) ? inside.replaceAll('\\', '/') : windowsPath(absolute)
    })

    // STREAM 工程独立保存：不与同目录的 project.json 合并。
    if (existsSync(target)) {
      const existing = readDocument(target)
      if (!['stream-image-project', 'stream-scene-project'].includes(existing?.kind))
        throw new Error(`${windowsPath(target)} 不是 STREAM 影像模拟工程，不能覆盖；请选择其他目录`)
      if (data.overwrite === false) {
        const error = new Error(`${windowsPath(target)} 已存在`)
        error.code = 'EEXIST'
        throw error
      }
    }
    mkdirSync(baseDir, { recursive: true })
    const project = { kind: 'stream-image-project', schemaVersion: 2, name: String(data.name || basename(baseDir)), description: String(data.description || ''), scene: stored }
    // Atomic replace: a crash/ENOSPC must not leave a half-written project.
    const temporary = `${target}.${process.pid}.tmp`
    try {
      writeFileSync(temporary, JSON.stringify(project, null, 2) + '\n', 'utf8')
      renameSync(temporary, target)
    } catch (error) {
      try { if (existsSync(temporary)) unlinkSync(temporary) } catch {}
      throw error
    }
    return readProjectFile(target)
  }

  // 作用：把界面传来的“栅格输入字段”规整为引擎格式：{ file, band? } 或 { value }。
  // 规则：给了文件（且 mode 不是 'value'）必须是存在的绝对路径，band 为 0 起的整数，0 不写出；
  // 否则取常数 value（constant=false 时不允许常数）；都没有时 required 报错，否则返回 undefined。
  function inputField(value, label, { constant = true, required = false } = {}) {
    const source = value && typeof value === 'object' ? value : {}
    const file = normalizeHostPath(String(source.file || '').trim().replace(/^"|"$/g, ''))
    if (file && source.mode !== 'value') {
      if (!isAbsolute(file)) throw new Error(`${label}须填写绝对路径`)
      const path = resolve(file)
      if (!existsSync(path) || !statSync(path).isFile()) throw new Error(`${label}文件不存在：${windowsPath(path)}`)
      const band = source.band === undefined || source.band === '' ? 0 : Number(source.band)
      if (!Number.isInteger(band) || band < 0 || band > 100000) throw new Error(`${label}的波段序号无效`)
      return { file: windowsPath(path), ...(band ? { band } : {}) }
    }
    if (source.value !== undefined && source.value !== null && String(source.value).trim() !== '') {
      if (!constant) throw new Error(`${label}必须提供栅格文件`)
      const number = Number(source.value)
      if (!Number.isFinite(number)) throw new Error(`${label}常数无效`)
      return { value: number }
    }
    if (required) throw new Error(`缺少${label}`)
    return undefined
  }

  // 作用：规整用户地类参数 classTable：路径字符串或 {file, entries}。file 须为存在的文件；entries 为地类条目数组
  // （或带 classes / soil / atmosphere / aerodynamics 的对象），原样交给引擎。都没有时返回 undefined。
  function buildClassTable(value) {
    if (value === undefined || value === null || value === '') return undefined
    const source = typeof value === 'string' ? { file: value } : value
    if (typeof source !== 'object' || Array.isArray(source)) throw new Error('classTable 须为地类参数文件路径或 {file, entries}')
    const result = {}
    if (String(source.file || '').trim()) result.file = existingFile(source.file, '地类参数文件 classTable.file')
    if (source.entries !== undefined && source.entries !== null) {
      if (typeof source.entries !== 'object') throw new Error('classTable.entries 须为地类条目数组或对象')
      result.entries = source.entries
    }
    return Object.keys(result).length ? result : undefined
  }

  // 作用：校验并规整波段列表（光学最多 512 个、400–2500 nm；热红外最多 64 个、3–20 μm）。
  // 光学波段支持可选实测光谱响应曲线 srf（[[wl_nm, weight], ...] 或 {wavelengths, weights}）。
  function bands(list, label, low, high, maxCount = MAX_THERMAL_BANDS) {
    if (!Array.isArray(list)) return []
    if (list.length > maxCount) throw new Error(`${label}波段不能超过 ${maxCount} 个`)
    return list.map((item, index) => {
      const name = String(item?.name || `B${index + 1}`).replace(/[,{}\r\n]/g, ' ').trim().slice(0, 40) || `B${index + 1}`
      // 识别仅含空白的字符串。
      const blank = (value) => typeof value === 'string' && value.trim() === ''
      const center = blank(item?.center) ? NaN : Number(item?.center)
      const fwhm = blank(item?.fwhm) ? NaN : Number(item?.fwhm ?? 0)
      if (!Number.isFinite(center) || center < low || center > high) throw new Error(`${label}波段 ${name} 的中心波长须在 ${low}–${high} 之间`)
      if (!Number.isFinite(fwhm) || fwhm < 0 || fwhm > (high - low)) throw new Error(`${label}波段 ${name} 的带宽无效`)
      if (label === '热红外' && fwhm > 2 * (center - 0.1)) throw new Error(`${label}波段 ${name} 的带宽不能超过 ${Number((2 * (center - 0.1)).toFixed(3))} μm`)
      const out = { name, center, fwhm }
      // 2026-12-15：srf 结构校验（[[波长nm, 权重], ...] 或 {wavelengths, weights}；有限数、至少 2 点、权重非负且不全为 0），
      //   不合格时报校验错误给前端，而不是原样透传给引擎。
      if (label === '光学' && item?.srf) out.srf = validSrf(item.srf, name)
      return out
    })
  }

  // 作用：校验光学波段的光谱响应曲线 srf，返回原样结构（数值转为 Number）。
  function validSrf(srf, name) {
    // 把当前光学波段名附到光谱响应曲线错误中。
    const problem = (text) => new Error(`光学波段 ${name} 的光谱响应曲线 srf ${text}`)
    let pairs
    if (Array.isArray(srf)) {
      pairs = srf.map((point) => {
        if (!Array.isArray(point) || point.length < 2) throw problem('每项须为 [波长nm, 权重]')
        return [point[0], point[1]]
      })
    } else if (srf && typeof srf === 'object' && Array.isArray(srf.wavelengths) && Array.isArray(srf.weights)) {
      if (srf.wavelengths.length !== srf.weights.length) throw problem('的 wavelengths 与 weights 长度须相同')
      pairs = srf.wavelengths.map((wavelength, index) => [wavelength, srf.weights[index]])
    } else throw problem('须为 [[波长nm, 权重], ...] 或 {wavelengths, weights}')
    // 区分有效数值与会被隐式转换成零的空值。
    const numeric = (value) => (typeof value === 'number' || (typeof value === 'string' && value.trim() !== '')) && Number.isFinite(Number(value))
    if (pairs.length < 2) throw problem('至少需要 2 个点')
    if (!pairs.every(([wavelength, weight]) => numeric(wavelength) && numeric(weight))) throw problem('含非数值或非有限值')
    const values = pairs.map(([wavelength, weight]) => [Number(wavelength), Number(weight)])
    if (values.some(([wavelength]) => wavelength <= 0)) throw problem('的波长须为正数（nm）')
    if (values.some(([, weight]) => weight < 0)) throw problem('的权重不能为负')
    if (!values.some(([, weight]) => weight > 0)) throw problem('的权重不能全为 0')
    return Array.isArray(srf) ? values : { ...srf, wavelengths: values.map(([wavelength]) => wavelength), weights: values.map(([, weight]) => weight) }
  }

  // 作用：要求 value 是已存在文件的绝对路径，返回 Windows 形式路径，否则抛出带 label 的错误。
  function existingFile(value, label) {
    const path = resolve(normalizeHostPath(String(value || '').trim().replace(/^"|"$/g, '')))
    if (!String(value || '').trim() || !isAbsolute(path)) throw new Error(`请选择${label}`)
    if (!existsSync(path) || !statSync(path).isFile()) throw new Error(`${label}不存在：${windowsPath(path)}`)
    return windowsPath(path)
  }

  // 作用：组装反演配置块（inversion）：观测列表（1–32 个）、各观测的波长（3–20 μm；kind=lst 未给出时取代表波长 10.5 μm）、
  // σ（缺省按观测类型：lst 1 K、brightness 0.5 K，与同化 sigmaLstK / sigmaBrightnessK 相同；范围 0.01–10 K）以及可选的观测几何；
  // 背景场 sd 缺省 5 K、相关系数 0.25、同地类窗口 3（2026-12-08 参数统一：与界面 workspace.js 新建工程的缺省一致）。
  // LST / LSCT retrieval block, validated with the same ranges as the engine (models/engine/shared/imaging/config.cpp).
  function buildInversion(input, target) {
    const source = input && typeof input === 'object' ? input : {}
    const list = Array.isArray(source.observations) ? source.observations : []
    if (!list.length) throw new Error('反演至少需要一个热红外观测')
    if (list.length > 32) throw new Error('反演观测不能超过 32 个')
    // 为缺省值提供回退，并校验给定数值的范围。
    const range = (value, fallback, low, high, label) => {
      const number = hasNumber(value) ? Number(value) : fallback
      if (!(number >= low && number <= high)) throw new Error(`${label}须在 ${low}–${high} 之间`)
      return number
    }
    const observations = list.map((item, index) => {
      const name = String(item?.name || `obs${index + 1}`).replace(/[,{}\r\n]/g, ' ').trim().slice(0, 40) || `obs${index + 1}`
      const label = `观测 ${name}`
      const kind = item?.kind === 'lst' ? 'lst' : 'brightness'
      // 2026-12-08 参数统一：σ 缺省按观测类型（lst 1 K / brightness 0.5 K）；lst 的代表波长缺省 10.5 μm，亮温观测仍须给出波段波长。
      const observation = {
        name, kind,
        value: inputField(item?.value, `${label}（K）`, { required: true }),
        wavelength: range(item?.wavelength, kind === 'lst' ? LSCT_DEFAULTS.lstWavelengthUm : NaN, 3, 20, `${label}的波长（μm）`),
        sigma: range(item?.sigma, kind === 'lst' ? LSCT_DEFAULTS.sigmaLstK : LSCT_DEFAULTS.sigmaBrightnessK, LSCT_DEFAULTS.sigmaMinK, 10,
          `${label}的误差 σ（K，缺省 lst ${LSCT_DEFAULTS.sigmaLstK} / 亮温 ${LSCT_DEFAULTS.sigmaBrightnessK}）`)
      }
      const vza = inputField(item?.vza, `${label}的天顶角`)
      const vaa = inputField(item?.vaa, `${label}的方位角`)
      if (vza) observation.vza = vza
      if (vaa) observation.vaa = vaa
      return observation
    })
    const block = { target, observations,
      prior: { sd: range(source.prior?.sd, LSCT_DEFAULTS.priorSdK, 0.1, 100, `背景场误差（K，缺省 ${LSCT_DEFAULTS.priorSdK}）`),
        correlation: range(source.prior?.correlation, LSCT_DEFAULTS.priorCorrelation, 0, 0.95, `背景场相关系数（缺省 ${LSCT_DEFAULTS.priorCorrelation}）`) },
      emissivitySd: range(source.emissivitySd, 0.01, 0, 0.1, '发射率误差'),
      maxIterations: Math.trunc(range(source.maxIterations, 20, 1, 100, '反演迭代次数')) }
    const window = Math.trunc(range(source.window, LSCT_DEFAULTS.window, 1, 9, `反演窗口（缺省 ${LSCT_DEFAULTS.window}）`))
    if (window % 2 === 0) throw new Error('反演窗口须为奇数')
    block.window = window
    const mask = inputField(source.mask, '反演云/无效掩膜', { constant: false })
    if (mask) block.mask = mask
    return block
  }

  // 作用：判断是否同化。scene.assimilation.mode 为 'assimilate' 时返回观测类型
  // （brightness/lst/components，非法值按 brightness），否则返回 'none'（直接模拟）。
  // Run mode: 直接模拟 or 同化. Only the data and the observation kind are user choices; observation and background
  // Explicit observation errors/QA override engine defaults; controls remain engine-managed.
  function assimilationKind(scene) {
    const source = scene.assimilation
    if (!source || typeof source !== 'object' || source.mode !== 'assimilate') return 'none'
    return ['brightness', 'lst', 'components'].includes(source.observation) ? source.observation : 'brightness'
  }

  // 确定同化观测所处的辐射层级。
  function assimilationObservationLevel(source, observation) {
    const expectedLevel = observation === 'brightness' ? 'canopy' : 'surface'
    if (source.observationLevel !== undefined && source.observationLevel !== expectedLevel)
      throw new Error(`observationLevel 须为 ${expectedLevel}；尚无 TOA 大气算子`)
    for (const key of ['sourceIds', 'priorSourceIds']) {
      if (source[key] !== undefined && (!Array.isArray(source[key]) || source[key].some(id => typeof id !== 'string' || !id.trim())))
        throw new Error(`${key} 须为非空来源 ID 数组`)
    }
    if ((source.sourceIds || []).some(id => (source.priorSourceIds || []).includes(id)))
      throw new Error('观测与先验 source IDs 重叠，不能假设误差独立')
    return expectedLevel
  }

  // 作用：生成引擎配置的 assimilation 块并做提交时校验。
  // 输入：界面 assimilation、观测类型、热红外/光学是否启用；输出：块对象，不合法时抛错。
  // 要点：数据文件必须存在；uncertainty 与 covariance 二选一；σ 与 LST 波长（3–25 μm）须为
  // 正数；rejectQaBits 为 uint16；观测层级固定（亮温 canopy，其余 surface），暂无 TOA 大气算子；
  // 观测/先验 sourceIds 不得重叠（否则无法假设误差独立）；附加视角最多 16 个且同一文件不得重复。
  function buildAssimilation(source, observation, { thermalEnabled, opticalEnabled }) {
    const label = observation === 'brightness' ? '亮温观测文件' : observation === 'lst' ? '地表温度观测文件' : '组分温度观测文件'
    const block = { observation, data: existingFile(source.data, label) }
    for (const key of ['uncertainty', 'covariance', 'qa', 'opticalUncertainty', 'opticalQa'])
      if (String(source[key] || '').trim()) block[key] = existingFile(source[key], `同化 ${key}`)
    if (block.uncertainty && block.covariance) throw new Error('uncertainty 与 covariance 只能选一个')
    for (const key of ['sigmaBrightnessK', 'sigmaLstK', 'sigmaComponentK', 'sigmaReflectance', 'lstWavelengthUm']) {
      if (source[key] === undefined) continue
      const value = source[key]
      if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0)
        throw new Error(`assimilation.${key} 须为正数`)
      if (key === 'lstWavelengthUm' && (value < 3 || value > 25)) throw new Error('LST 波长须在 3–25 μm')
      block[key] = value
    }
    if (source.rejectQaBits !== undefined) {
      if (!Number.isInteger(source.rejectQaBits) || source.rejectQaBits < 0 || source.rejectQaBits > 65535)
        throw new Error('rejectQaBits 须为 uint16 位掩码')
      block.rejectQaBits = source.rejectQaBits
    }
    if (source.adoptRejectBits !== undefined) {
      if (!Number.isInteger(source.adoptRejectBits) || source.adoptRejectBits < 0 || source.adoptRejectBits > 65535)
        throw new Error('adoptRejectBits 须为 uint16 位掩码')
      block.adoptRejectBits = source.adoptRejectBits
    }
    block.observationLevel = assimilationObservationLevel(source, observation)
    for (const key of ['sourceIds', 'priorSourceIds']) {
      if (source[key] !== undefined) block[key] = source[key]
    }
    if (observation === 'brightness' && !thermalEnabled) throw new Error('同化亮温需要启用热红外波段（观测文件每个波段对应一个热红外波段）')
    if (String(source.optical || '').trim()) {
      if (!opticalEnabled) throw new Error('光学反射率观测需要启用光学波段（文件每个波段对应一个光学波段）')
      block.optical = existingFile(source.optical, '光学反射率观测文件')
    }
    if (source.joint === true) {
      if (!block.optical) throw new Error('协同同化需要光学反射率观测')
      block.joint = true
    }
    const views = observation === 'brightness' && Array.isArray(source.views) ? source.views : []
    if (views.length > 16) throw new Error('附加观测视角不能超过 16 个')
    const used = views.filter((item) => String(item?.data || '').trim())
    if (used.length) block.views = used.map((item, index) => ({
      data: existingFile(item.data, `附加视角 ${index + 1} 亮温文件`),
      ...Object.fromEntries(['uncertainty', 'qa'].filter(key => String(item[key] || '').trim())
        .map(key => [key, existingFile(item[key], `附加视角 ${index + 1} ${key}`)])),
      vza: inputField(item.vza, `附加视角 ${index + 1} 天顶角 VZA`, { required: true }),
      vaa: inputField(item.vaa, `附加视角 ${index + 1} 方位角 VAA`, { required: true })
    }))
    const observationFiles = [block.data, ...(block.views || []).map(view => view.data)]
    if (new Set(observationFiles.map(path => path.toLowerCase())).size !== observationFiles.length)
      throw new Error('同一个亮温文件不能作为多个独立视角重复使用')
    return block
  }

  // 模块：由 scene 生成引擎配置 stream-image-config v2（本文件的核心函数）。
  // 输入：scene（可为 v1 旧工程）与输出目录、引擎数据目录；输出：可直接序列化的配置对象。
  // 步骤 1：迁移与过境时刻校验 → 2：模拟类型与波段 → 3：地表栅格、地形、土壤亮度 →
  // 4：观测几何与位置范围 → 5：温度来源（EB 或 RT）→ 6：线程、反演、同化、天空长波、区域。
  function buildSplitWindow(input) {
    const config = { target: 'split-window', coefficients: existingFile(input.coefficients, '分裂窗系数') }
    for (const [key, label, constant] of SPLIT_WINDOW_FIELDS) {
      const field = inputField(input[key], label, { constant, required: key !== 'mask' })
      if (field) config[key] = field
    }
    if (config.waterVapour.value < 0) throw new Error('柱水汽须为非负值，单位 cm')
    if (config.vza.value !== undefined && !(config.vza.value >= 0 && config.vza.value < 90))
      throw new Error('观测天顶角须在 [0, 90)°')
    // 解析发射率常量或栅格并执行物理约束。
    const emissivity = (source, label) => {
      const field = inputField(source, label, { required: true })
      if (field.value !== undefined && !(field.value > 0 && field.value <= 1))
        throw new Error(`${label}须在 (0, 1] 内`)
      return field
    }
    if (input.tirt) {
      if (SPLIT_WINDOW_EMISSIVITY.some(([key]) => input[key]?.file || input[key]?.value !== undefined))
        throw new Error('请选择 TiRT 计算或导入发射率')
      config.tirt = {}
      for (const [key, label] of SPLIT_WINDOW_TIRT)
        config.tirt[key] = /^(soil|leaf)/.test(key)
          ? emissivity(input.tirt[key], label) : inputField(input.tirt[key], label, { required: true })
      if (input.tirt.hotspot !== undefined) {
        const hotspot = Number(input.tirt.hotspot)
        if (!(hotspot > 0 && hotspot <= 1)) throw new Error('TiRT 热点参数须在 (0, 1] 内')
        config.tirt.hotspot = hotspot
      }
    } else {
      for (const [key, label] of SPLIT_WINDOW_EMISSIVITY) config[key] = emissivity(input[key], label)
    }
    return config
  }

  // 2026-12-01 健壮优先：可恢复的输入问题（取值越界、可选文件缺失、互斥选项同时给出）不再拒绝整次提交，
  // 而是在一份拷贝上钳位/回缺省/忽略并登记 warning，由 sceneWarnings 带回给用户（回复与任务日志）；
  // 不可恢复的问题（过境时刻、必需的地表栅格、没有任何任务等）仍由 buildEngineConfig 报错。
  // Robust-first: recoverable input problems are repaired on a copy and reported as warnings instead of rejecting the run.
  function sanitizeScene(input) {
    const warnings = []
    if (!input || typeof input !== 'object') return { scene: input, warnings }
    const scene = structuredClone(input)
    // 收集可降级的配置问题，保留后续检查。
    const warn = (text) => warnings.push(text)
    // 同时识别缺字段、空值和空白文本。
    const blank = (value) => value === undefined || value === null || String(value).trim() === ''
    // 尝试解析输入引用，失败时按不可用处理。
    const usable = (value) => {
      const text = String(value ?? '').trim()
      try { return Boolean(text) && isAbsolute(text) && existsSync(resolve(text)) && statSync(resolve(text)).isFile() } catch { return false }
    }
    // 检查输入是否给出了文件或常量。
    const present = (field) => Boolean(field) && (!blank(field.file) || !blank(field.value))

    // 1) temperature.energy：引擎会拒绝的取值 → 忽略该项，使用缺省值
    if (scene.temperature?.energy === null) delete scene.temperature.energy
    // 2026-12-09 方法选项：先把旧键 / 旧取值按别名转换为统一方法键（无效取值回退推荐值并登记 warning；kB⁻¹ 超过 25 夹到 25）。
    if (scene.temperature?.energy && typeof scene.temperature.energy === 'object' && !Array.isArray(scene.temperature.energy))
      scene.temperature.energy = streamEnergyMethods(scene.temperature.energy, warn)
    const energy = scene.temperature?.energy
    if (energy && typeof energy === 'object' && !Array.isArray(energy)) {
      const stressPairKeys = ['stressWiltingWetness', 'stressCriticalWetness']
      for (const key of ENERGY_KEYS) {
        if (!(key in energy) || stressPairKeys.includes(key) || key === 'soilEmissivityWet') continue
        try { validateEnergy({ [key]: energy[key] }) } catch (error) {
          warn(`temperature.energy.${error.message}，已忽略并使用缺省值`)
          delete energy[key]
        }
      }
      // 在干端校验后再按实际干端检查湿端；湿端无效时保留有效的干端覆盖。
      if ('soilEmissivityWet' in energy) {
        try { validateEnergy({ soilEmissivity: energy.soilEmissivity, soilEmissivityWet: energy.soilEmissivityWet }) } catch (error) {
          warn(`temperature.energy.${error.message}，已忽略并使用缺省值`)
          delete energy.soilEmissivityWet
        }
      }
      // stressWiltingWetness 与 stressCriticalWetness 互为上下界约束，必须成对校验；
      // 否则合法组合（如 0.7 / 0.9）在单键校验时会与另一方缺省（0.6 / 0.2）比较而被误删。
      if ('stressWiltingWetness' in energy || 'stressCriticalWetness' in energy) {
        const pair = {}
        if ('stressWiltingWetness' in energy) pair.stressWiltingWetness = energy.stressWiltingWetness
        if ('stressCriticalWetness' in energy) pair.stressCriticalWetness = energy.stressCriticalWetness
        try { validateEnergy(pair) } catch (error) {
          warn(`temperature.energy.${error.message}，已忽略并使用缺省值`)
          delete energy.stressWiltingWetness
          delete energy.stressCriticalWetness
        }
      }
      if (scene.temperature?.mode === 'rt' && hasNumber(energy.diffuseFraction) && !(Number(energy.diffuseFraction) >= 0 && Number(energy.diffuseFraction) <= 1)) {
        warn('RT 模式的 diffuseFraction 须为 0–1（-1/Erbs 仅 EB 可用），已忽略并使用缺省 0.2')
        delete energy.diffuseFraction
      }
    }
    // 2026-12-09 方法选项（决定 #14）：城市参数 indoorConvection（旧键）→ indoorHeatTransferCoefficient。
    if (scene.surface?.urban && typeof scene.surface.urban === 'object')
      scene.surface.urban = Array.isArray(scene.surface.urban) ? scene.surface.urban.map(streamUrbanMethods) : streamUrbanMethods(scene.surface.urban)
    // 2) 起转节点数
    if (scene.temperature && !blank(scene.temperature.spinupHours)) {
      const number = Number(scene.temperature.spinupHours)
      if (!Number.isFinite(number) || number < 0 || number > 240) {
        warn('temperature.spinupHours 须在 0–240 之间，已忽略并使用缺省 7')
        delete scene.temperature.spinupHours
      }
    }
    // 3) 同化块
    const source = scene.assimilation
    if (source && typeof source === 'object' && source.mode === 'assimilate') {
      assimilationObservationLevel(source, assimilationKind(scene))
      if (!usable(source.data)) {
        warn(`同化观测文件不可用（${String(source.data || '').trim() || '未填写'}），已退回直接模拟`)
        source.mode = 'simulate'
      } else if (source.observation === 'brightness' && !scene.thermal?.enabled) {
        warn('同化亮温需要启用热红外波段，已退回直接模拟')
        source.mode = 'simulate'
      }
    }
    if (source && typeof source === 'object' && source.mode === 'assimilate') {
      for (const key of ['sigmaBrightnessK', 'sigmaLstK', 'sigmaComponentK', 'sigmaReflectance', 'lstWavelengthUm']) {
        if (source[key] === undefined) continue
        const value = source[key]
        const bad = typeof value !== 'number' || !Number.isFinite(value) || value <= 0 || (key === 'lstWavelengthUm' && (value < 3 || value > 25))
        if (bad) { warn(`assimilation.${key} 无效，已忽略并使用缺省值`); delete source[key] }
      }
      for (const key of ['rejectQaBits', 'adoptRejectBits']) {
        if (source[key] !== undefined && (!Number.isInteger(source[key]) || source[key] < 0 || source[key] > 65535)) {
          warn(`assimilation.${key} 须为 uint16 位掩码，已忽略并使用缺省值`)
          delete source[key]
        }
      }
      for (const key of ['uncertainty', 'covariance', 'qa', 'opticalUncertainty', 'opticalQa', 'optical']) {
        if (!blank(source[key]) && !usable(source[key])) { warn(`assimilation.${key} 文件不可用，已忽略`); delete source[key] }
      }
      if (!blank(source.uncertainty) && !blank(source.covariance)) {
        warn('uncertainty 与 covariance 同时给出，已只用 uncertainty')
        delete source.covariance
      }
      if (!blank(source.optical) && !scene.optical?.enabled) {
        warn('光学反射率观测需要启用光学波段，已忽略该观测')
        delete source.optical
      }
      if (source.joint === true && (blank(source.optical) || scene.temperature?.mode !== 'eb')) {
        warn('协同同化需要 PixelEB 背景与光学反射率观测，已改为普通同化')
        source.joint = false
      }
      if (Array.isArray(source.views)) {
        const seen = new Set([String(source.data).trim().toLowerCase()])
        const kept = []
        for (const [index, view] of source.views.entries()) {
          const label = `附加视角 ${index + 1}`
          if (blank(view?.data)) continue
          if (!usable(view.data)) { warn(`${label} 亮温文件不可用，已忽略该视角`); continue }
          if (!present(view.vza) || !present(view.vaa)) { warn(`${label} 缺少 VZA/VAA，已忽略该视角`); continue }
          const key = String(view.data).trim().toLowerCase()
          if (seen.has(key)) { warn(`${label} 重复使用了同一个亮温文件，已忽略该视角`); continue }
          if (kept.length >= 16) { warn('附加视角最多 16 个，多余的已忽略'); break }
          seen.add(key)
          for (const optionalKey of ['uncertainty', 'qa'])
            if (!blank(view[optionalKey]) && !usable(view[optionalKey])) { warn(`${label} 的 ${optionalKey} 文件不可用，已忽略`); delete view[optionalKey] }
          kept.push(view)
        }
        source.views = kept
      }
      // 4) 独立 LST/LSCT 反演与同化同时给出：以同化为准，反演忽略（此前静默丢弃，现在登记 warning）
      if (['lst', 'lsct'].includes(scene.inversion?.target)) {
        warn('LST/LSCT 反演与同化同时给出，本次只做同化，反演已忽略')
        scene.inversion.target = 'none'
      }
    }
    // 5) 2026-12-06 单一参考原则：已取消的选项（见 RETIRED_ENERGY_KEYS 处的说明）。忽略并登记 warning，不报错。
    if (energy && typeof energy === 'object' && !Array.isArray(energy)) {
      for (const key of RETIRED_ENERGY_KEYS) {
        if (!(key in energy)) continue
        warn(`temperature.energy.${key}（${JSON.stringify(energy[key])}）已取消：${RETIRED_ENERGY_REASONS[key]}，该键已忽略`)
        delete energy[key]
      }
      // energy.scheme 只有 tirt（buildEngineConfig 总是写 tirt）；tirt-analytic 是旧名，其他值也不再使用。
      if (!blank(energy.scheme) && energy.scheme !== 'tirt') {
        warn(`temperature.energy.scheme（${JSON.stringify(energy.scheme)}）已忽略：能量平衡方案只有 tirt` +
          `${energy.scheme === 'tirt-analytic' ? '（tirt-analytic 是它的旧名）' : ''}`)
        delete energy.scheme
      }
    }
    const surface = scene.surface
    if (surface && typeof surface === 'object' && !Array.isArray(surface)) {
      if (!blank(surface.canopyClosure)) warn(`surface.canopyClosure（${JSON.stringify(surface.canopyClosure)}）已取消：冠层闭合只有 standard，该键已忽略`)
      delete surface.canopyClosure
      const closureKeys = []
      // 识别并处理已淘汰的闭合选项，记录受影响配置。
      const dropClosure = (item, label) => {
        if (!item || typeof item !== 'object' || Array.isArray(item) || !('closure' in item)) return
        closureKeys.push(label)
        delete item.closure
      }
      if (Array.isArray(surface.canopyStructure)) surface.canopyStructure.forEach((item, index) => dropClosure(item, `canopyStructure[${index}]`))
      else dropClosure(surface.canopyStructure, 'canopyStructure')
      for (const key of ['rows', 'cropRows', 'crown']) dropClosure(surface[key], key)
      if (closureKeys.length) warn(`surface.${closureKeys.join('、')} 的 closure 已取消：冠层闭合只有 standard，该键已忽略`)
      // 2026-12-08 参数统一（健壮优先）：土壤亮度越界或不是数字时不再拒绝整次提交，忽略并沿用 classes.json 的 0.25。
      const brightnessInput = surface.soilBrightness?.value ?? surface.soilBrightness
      if (!blank(brightnessInput)) {
        const brightness = typeof brightnessInput === 'object' ? NaN : Number(brightnessInput)
        if (!Number.isFinite(brightness) || brightness < 0.05 || brightness > 1) {
          warn(`surface.soilBrightness（${JSON.stringify(brightnessInput)}）须为 0.05–1 之间的数，已忽略并使用地类表缺省 0.25`)
          delete surface.soilBrightness
        }
      }
      // 旧的山包 / 山脊复合坡：交给引擎换算成统计锥群（同坡度、同覆盖度；栅格取有效像元平均）。坡度、覆盖度缺失或
      // 文件不可用时按平地。走向 aspect、端面比例 endFraction 不再使用。
      const terrain = surface.terrain
      const legacyMode = terrain && typeof terrain === 'object' ? String(terrain.mode ?? '').trim() : ''
      // composite 是 facet（DEM 面元法）的旧名：映射为 facet 并登记 warning（2026-12-06 审计 A10）。
      if (legacyMode === 'composite') {
        warn('surface.terrain.mode = composite 是 facet（DEM 面元法）的旧名，已按 facet 计算；请把工程改为 mode = facet')
        terrain.mode = 'facet'
      }
      if (RETIRED_TERRAIN_MODES.includes(legacyMode)) {
        const label = legacyMode === 'hill' ? '山包' : '山脊'
        // 将有限数字转换为统一的常量字段结构。
        const fieldOf = (value) => (typeof value === 'number' && Number.isFinite(value) ? { value }
          : typeof value === 'string' && value.trim() !== '' && Number.isFinite(Number(value)) ? { value: Number(value) } : value)
        const problems = []
        const kept = {}
        for (const [key, name] of [['slope', '坡度'], ['density', '覆盖度']]) {
          const field = fieldOf(terrain[key])
          if (!field || typeof field !== 'object' || !present(field)) { problems.push(`缺少${name} ${key}`); continue }
          if (!blank(field.file) && field.mode !== 'value' && !usable(normalizeHostPath(String(field.file).trim().replace(/^"|"$/g, '')))) { problems.push(`${name}文件不可用`); continue }
          kept[key] = field
        }
        if (problems.length) {
          warn(`surface.terrain.mode = ${legacyMode}（${label}复合坡）已取消，且其参数不可用（${problems.join('，')}），已按平地处理`)
          surface.terrain = { mode: 'none' }
        } else {
          warn(`surface.terrain.mode = ${legacyMode}（${label}复合坡）已取消，复合地形只留统计锥群（cones）：引擎按` +
            `${legacyMode === 'hill' ? '等价锥群（锥面坡度相同、锥底覆盖度相同）' : '同坡度、同覆盖度的锥群近似（走向与端面比例不再使用）'}` +
            '计算，坡度/覆盖度栅格取有效像元的平均值；结果与原模型不同，请把工程改为 mode = cones')
          surface.terrain = { mode: legacyMode, ...kept }
        }
      }
    }
    // 2026-12-08：用户地类参数文件读不到时不阻断运行：去掉文件、沿用内置地类表并提示（entries 照常交给引擎）。
    const classTable = scene.classTable
    const classFile = typeof classTable === 'string' ? classTable : classTable && typeof classTable === 'object' ? classTable.file : undefined
    if (!blank(classFile) && !usable(classFile)) {
      warn(`地类参数文件 classTable.file 不存在或不是绝对路径（${classFile}），已忽略，沿用内置地类参数`)
      if (typeof classTable === 'string') delete scene.classTable
      else delete classTable.file
    }
    // 2026-12-15：PROSPECT-D 色素别名 surface.cca / surface.cant（引擎也接受）归一化为 car / anth 再转发；
    //   两者都给时以 car / anth 为准并提示。
    if (scene.surface && typeof scene.surface === 'object') {
      for (const [alias, key] of [['cca', 'car'], ['cant', 'anth']]) {
        if (!(alias in scene.surface)) continue
        if (scene.surface[key] === undefined || scene.surface[key] === null || scene.surface[key] === '') scene.surface[key] = scene.surface[alias]
        else warn(`surface.${alias} 与 surface.${key} 同时给出，已按 surface.${key} 计算（${alias} 是 ${key} 的别名）`)
        delete scene.surface[alias]
      }
    }
    // 2026-12-15：大气查找表 lutFile 相对路径按工程目录解析，再回落资源根 assets，.csv 不存在时回落同名 .bin
    //   （与 server.mjs projectAssetPath 同一规则，注入复用）；仍找不到时忽略并写 warning（引擎用内置大气）。
    const atmosphere = scene.atmosphere
    if (atmosphere && typeof atmosphere === 'object' && atmosphere.enabled && !blank(atmosphere.lutFile)) {
      const raw = String(atmosphere.lutFile).trim().replace(/^"|"$/g, '')
      const baseDir = blank(scene.projectPath) ? '' : dirname(resolve(normalizeHostPath(String(scene.projectPath).trim())))
      let resolved = ''
      try {
        resolved = projectAssetPath ? projectAssetPath(raw, baseDir || process.cwd()) : (isAbsolute(normalizeHostPath(raw)) ? resolve(normalizeHostPath(raw)) : '')
      } catch { resolved = '' }
      if (resolved && usable(resolved)) atmosphere.lutFile = windowsPath(resolve(resolved))
      else {
        warn(`大气查找表 atmosphere.lutFile 找不到（${raw}${baseDir ? `，按工程目录 ${windowsPath(baseDir)} 与资源库 assets 查找` : ''}），已忽略，使用内置大气参数`)
        delete atmosphere.lutFile
      }
    }
    return { scene, warnings }
  }

  // 校验并转换影像工作台输入，注入本次输出和资源目录。
  function buildEngineConfig(input, { outputDir, dataDir }) {
    const scene = sanitizeScene(migrateScene(input)).scene
    if (!scene) throw new Error('缺少影像模拟配置')
    // 步骤 1：过境时刻须为真实存在的 UTC 时刻；无秒时补 :00（见后面 config 的 overpass）。
    const overpass = String(scene.overpass || '').trim()
    const match = OVERPASS.exec(overpass)
    if (!match || !validUtcParts(match)) throw new Error('过境时刻须为存在的 UTC 日期时间，格式 YYYY-MM-DDTHH:MM:SSZ，年份 1900–2200（不接受 2019-02-30、T24:00 等）')
    if (scene.inversion?.target === 'split-window') {
      if (assimilationKind(scene) !== 'none') throw new Error('分裂窗反演和同化请分开运行')
      return {
        kind: 'stream-image-config', schemaVersion: 2,
        outputDir: windowsPath(outputDir), dataDir: windowsPath(dataDir),
        overpass: match[6] ? overpass : overpass.replace(/Z$/, ':00Z'),
        temperature: { mode: 'rt' },
        threads: Math.max(0, Math.min(256, Math.trunc(Number(scene.threads) || 0))),
        inversion: buildSplitWindow(scene.inversion)
      }
    }
    // 步骤 2：确定启用哪些模拟。光学、热红外、反演、同化至少启用一个；反演与同化互斥
    // （同化时 inversionTarget 一律为 none）。波段范围：光学 400–2500 nm，热红外 3–20 μm。
    const target = scene.inversion?.target
    // 与原生解析保持一致，不能将未实现的联合反演悄悄降级成正演。
    if (target === 'biochem') throw new Error('inversion.target = biochem：当前引擎不支持联合生化反演。单参数光学反演请明确选择 lai 或 cab。')
    const laiRetrieval = target === 'lai'
    const opticalRetrieval = laiRetrieval || target === 'cab'
    const opticalEnabled = opticalRetrieval || Boolean(scene.optical?.enabled)
    const thermalEnabled = !opticalRetrieval && Boolean(scene.thermal?.enabled)
    const microwaveEnabled = !opticalRetrieval && Boolean(scene.microwave?.enabled)
    const radarEnabled = !opticalRetrieval && Boolean(scene.radar?.enabled)
    const assimilation = assimilationKind(scene)
    if (opticalRetrieval && assimilation !== 'none') throw new Error('光学反演和同化请分开运行')
    // The standalone LST / LSCT retrieval stays engine-accessible but is not combined with assimilation.
    // 2026-12-01: sanitizeScene already dropped the retrieval (with a warning) when both were requested.
    const inversionTarget = assimilation === 'none' && ['lst', 'lsct'].includes(scene.inversion?.target) ? scene.inversion.target : 'none'
    if (!opticalEnabled && !thermalEnabled && !microwaveEnabled && !radarEnabled && inversionTarget === 'none' && assimilation === 'none') throw new Error('请至少启用光学、热红外模拟或同化')
    const opticalBands = opticalEnabled ? bands(scene.optical?.bands, '光学', 400, 2500, MAX_OPTICAL_BANDS) : []
    const thermalBands = thermalEnabled ? bands(scene.thermal?.bands, '热红外', 3, 20, MAX_THERMAL_BANDS) : []
    const microwaveSection = (() => {
      if (!microwaveEnabled) return null
      const mw = scene.microwave || {}
      const list = Array.isArray(mw.bands) ? mw.bands : []
      // 没有显式 bands 时透传传感器预设 preset（预设表在引擎 microwave_presets.h 唯一定义；缺省/未知由引擎回退并写 warning）。
      if (list.length > MAX_MICROWAVE_BANDS) throw new Error(`微波波段不能超过 ${MAX_MICROWAVE_BANDS} 个`)
      const out = { enabled: true }
      if (!list.length && typeof mw.preset === 'string' && mw.preset.trim()) out.preset = mw.preset.trim()
      for (const [key, alias, label] of [
        ['clayFraction', 'clay_fraction', '微波土壤黏粒比例'],
        ['roughnessRmsMm', 'roughness_rms_mm', '微波粗糙度 RMS（mm）'],
        ['correlationLengthMm', 'correlation_length_mm', '微波相关长度（mm）']
      ]) {
        const raw = mw[key] ?? mw[alias]
        if (raw === undefined || raw === null || raw === '') continue
        if (typeof raw === 'object') {
          const field = inputField(raw, label)
          if (field) out[key] = field
        } else if (hasNumber(raw)) out[key] = Number(raw)
      }
      for (const [key, alias] of [['omega', null], ['bFactor', 'b_factor'], ['vwcPerLai', 'vwc_per_lai'], ['maxVwc', 'max_vwc'],
        ['waterWindMs', 'water_wind_ms'], ['waterSalinityPsu', 'water_salinity_psu']]) {
        const raw = mw[key] ?? (alias ? mw[alias] : undefined)
        if (hasNumber(raw)) out[key] = Number(raw)
      }
      out.bands = list.map((item, index) => {
        const name = String(item?.name || `MW${index + 1}`).trim() || `MW${index + 1}`
        const freq = Number(item?.frequencyGHz ?? item?.center_frequency_ghz ?? item?.center ?? item?.frequency)
        if (!Number.isFinite(freq) || freq < 0.5 || freq > 100) throw new Error(`微波波段 ${name} 的中心频率须在 0.5–100 GHz`)
        const entry = { name, frequencyGHz: freq }
        for (const [key, alias] of [
          ['clayFraction', 'clay_fraction'], ['roughnessRmsMm', 'roughness_rms_mm'],
          ['correlationLengthMm', 'correlation_length_mm'], ['omega', null],
          ['bFactor', 'b_factor'], ['vwcPerLai', 'vwc_per_lai'], ['maxVwc', 'max_vwc'], ['q', null]
        ]) {
          const raw = item?.[key] ?? (alias ? item?.[alias] : undefined)
          if (hasNumber(raw)) entry[key] = Number(raw)
        }
        return entry
      })
      return out
    })()
    const radarSection = (() => {
      if (!radarEnabled) return null
      const rd = scene.radar || {}
      const list = Array.isArray(rd.bands) ? rd.bands : []
      if (list.length > MAX_RADAR_BANDS) throw new Error(`主动微波波段不能超过 ${MAX_RADAR_BANDS} 个`)
      const out = { enabled: true }
      if (!list.length && typeof rd.preset === 'string' && rd.preset.trim()) out.preset = rd.preset.trim()
      const rawRms = rd.roughnessRmsMm ?? rd.roughness_rms_mm
      if (rawRms !== undefined && rawRms !== null && rawRms !== '') {
        if (typeof rawRms === 'object') {
          const field = inputField(rawRms, '主动微波粗糙度 RMS（mm）')
          if (field) out.roughnessRmsMm = field
        } else if (hasNumber(rawRms)) out.roughnessRmsMm = Number(rawRms)
      }
      for (const [key, alias] of [
        ['wcmACo', 'wcm_a_co'], ['wcmACross', 'wcm_a_cross'], ['wcmB', 'wcm_b'],
        ['vwcPerLai', 'vwc_per_lai'], ['maxVwc', 'max_vwc'], ['waterWindMs', 'water_wind_ms'],
        ['waterSalinityPsu', 'water_salinity_psu'], ['looks', null]
      ]) {
        const raw = rd[key] ?? (alias ? rd[alias] : undefined)
        if (hasNumber(raw)) out[key] = Number(raw)
      }
      out.bands = list.map((item, index) => {
        const name = String(item?.name || `SAR${index + 1}`).trim() || `SAR${index + 1}`
        const freq = Number(item?.frequencyGHz ?? item?.center_frequency_ghz ?? item?.center ?? item?.frequency)
        // 2026-12-15：上限 40 → 100 GHz，与引擎 radar.h kRadarFreqMaxGHz 一致（>40 GHz 为外推，引擎写 warning）。
        if (!Number.isFinite(freq) || freq < 0.3 || freq > 100) throw new Error(`主动微波波段 ${name} 的中心频率须在 0.3–100 GHz`)
        const entry = { name, frequencyGHz: freq }
        for (const [key, alias] of [
          ['roughnessRmsMm', 'roughness_rms_mm'], ['wcmACo', 'wcm_a_co'], ['wcmACross', 'wcm_a_cross'],
          ['wcmB', 'wcm_b'], ['vwcPerLai', 'vwc_per_lai'], ['maxVwc', 'max_vwc'], ['waterWindMs', 'water_wind_ms']
        ]) {
          const raw = item?.[key] ?? (alias ? item?.[alias] : undefined)
          if (hasNumber(raw)) entry[key] = Number(raw)
        }
        return entry
      })
      return out
    })()
    if (opticalRetrieval && opticalBands.length < 2) throw new Error('反演至少需要两个光学波段')
    if (target === 'cab' && !opticalBands.some(band => band.center >= 500 && band.center <= 750))
      throw new Error('叶绿素反演至少需要一个 500–750 nm 光学波段')
    if (opticalEnabled && !opticalBands.length) throw new Error('请至少添加一个光学波段')
    if (thermalEnabled && !thermalBands.length) throw new Error('请至少添加一个热红外波段')

    // 步骤 3：类型栅格必填；反演 LAI 时跳过 LAI，否则必填。EB 仅在来源为 'user' 时读取并要求土壤水分，
    // RT 的土壤水分可选。DEM 可选；纬度/经度仅在 locationSource 为 'input' 时必填，
    // 否则引擎由地表类型栅格的地理参考换算（见 README）。
    const surfaceInput = scene.surface || {}
    const temperatureInput = scene.temperature || {}
    const mode = !opticalRetrieval && temperatureInput.mode === 'eb' ? 'eb' : 'rt'
    const surface = { type: inputField(surfaceInput.type, '地表类型（IGBP）栅格', { constant: false, required: true }) }
    if (Object.hasOwn(surfaceInput, 'needleLeafModel')) {
      if (!['Prospect', 'Liberty'].includes(surfaceInput.needleLeafModel)) throw new Error('surface.needleLeafModel 必须为 Prospect 或 Liberty')
      surface.needleLeafModel = surfaceInput.needleLeafModel
    }
    if (target === 'cab') surface.needleLeafModel = 'Prospect'
    for (const [key, label, required] of [['lai', '叶面积指数 LAI', true], ['soilMoisture', '土壤水分 SM', false], ['dem', '高程 DEM', false]]) {
      if (laiRetrieval && key === 'lai') continue
      if (key === 'soilMoisture' && mode === 'eb' && temperatureInput.soilMoisture?.source !== 'user') continue
      // EB + source=user means the raster is the actual driver; do not let the
      // engine silently fall back to 0.25 when it is missing.
      const requiredForField = key === 'soilMoisture' && mode === 'eb' && temperatureInput.soilMoisture?.source === 'user' ? true : required
      const raw = surfaceInput[key]
      const source = key === 'soilMoisture' && isNumeric(raw) ? { value: raw } : raw
      if (key === 'soilMoisture' && source != null && typeof source !== 'object' && String(source).trim()) {
        throw new Error('surface.soilMoisture 须为 0..1 m³/m³ 的常数或栅格字段')
      }
      const field = inputField(source, label, { required: requiredForField })
      if (key === 'soilMoisture' && field?.value !== undefined) soilVolumeFraction(source.value, undefined, 'surface.soilMoisture')
      if (field) surface[key] = field
    }
    // 2026-12-08：逐像元植被参数（可选，常数或栅格；NaN 像元由引擎按地类参数）。
    for (const [key, label] of VEGETATION_FIELDS) {
      const field = inputField(surfaceInput[key], label)
      if (field) surface[key] = field
    }
    // 逐像元干土属性均为无量纲比例，不与全局发射率或 BSM 亮度合并。栅格由引擎逐像元判定。
    for (const [key, label, valid, range] of [
      ['soilEmissivity', '土壤干端发射率', (v) => v > 0.8 && v <= 1, '(0.8, 1]'],
      ['soilAlbedo', '干土短波反照率', (v) => v >= 0.02 && v <= 0.8, '[0.02, 0.8]']
    ]) {
      const raw = surfaceInput[key]
      if (raw === undefined || raw === null || (typeof raw === 'string' && !raw.trim())) continue
      const source = isNumeric(raw) ? { value: raw } : raw
      if (typeof source !== 'object' || Array.isArray(source)) throw new Error(`surface.${key} 须为常数或栅格字段`)
      const field = inputField(source, `surface.${key}（${label}）`)
      if (field?.value !== undefined && (!isNumeric(source.value) || !valid(field.value)))
        throw new Error(`surface.${key}（${label}）常数须在 ${range} 之间`)
      if (field) surface[key] = field
    }
    if (scene.locationSource === 'input') {
      surface.latitude = inputField(surfaceInput.latitude, '纬度', { required: true })
      surface.longitude = inputField(surfaceInput.longitude, '经度', { required: true })
    }
    // 地形模式：single 单一坡面（坡度、坡向可为常数）；facet 面元法（旧名 composite 已在 sanitizeScene 第 5 步映射为
    // facet 并登记 warning）；cones 统计锥复合地形。2026-12-06 起复合地形只留 cones：旧工程的 hill 山包 /
    // ridge 山脊不报错，原样把模式名与坡度、覆盖度（常数或栅格）交给引擎，由引擎换算成同坡度、同覆盖度的
    // 锥群并写 warning（sanitizeScene 第 5 步已检查参数并登记提示；参数不可用时那里已改成平地）。
    // Optional receiving-surface orientation for the shortwave: one plane for the scene (single) or a
    // per-pixel slope/aspect field from the DEM (composite).
    const terrainInput = surfaceInput.terrain
    if (terrainInput && typeof terrainInput === 'object' && String(terrainInput.mode || 'none').trim() !== 'none') {
      const terrainMode = String(terrainInput.mode).trim()
      if (terrainMode === 'single') {
        const slope = inputField(terrainInput.slope, '单一坡坡度', { constant: true, required: true })
        const aspect = inputField(terrainInput.aspect, '单一坡坡向', { constant: true, required: true })
        surface.terrain = { mode: 'single', slope, aspect }
      } else if (terrainMode === 'facet') {
        surface.terrain = { mode: 'facet' }
      } else if (RETIRED_TERRAIN_MODES.includes(terrainMode)) {
        // 旧模式兼容（见上）：只转模式名、坡度与覆盖度；引擎换算成 cones。
        const slope = inputField(terrainInput.slope, '旧复合地形的坡度')
        const density = inputField(terrainInput.density, '旧复合地形的覆盖度')
        surface.terrain = { mode: terrainMode, ...(slope ? { slope } : {}), ...(density ? { density } : {}) }
      } else if (terrainMode === 'cones') {
        // 统计锥复合地形（2026-12-06，TiRT 移植 T3b，terrain_type 2）：全局 height / radius / density 或 shapes（多类锥），
        // classes 数组按地类覆盖（{classes: [地类码…], height, radius, density | shapes, enabled}）。这里只整理类型：
        // 数值（含数字字符串）转成数，其他值转 null 交给引擎；参数是否可用由引擎判断，不可用的地类按平地并写入 warnings。
        const coneNumber = (value) => {
          const number = typeof value === 'string' && value.trim() !== '' ? Number(value) : value
          return typeof number === 'number' && Number.isFinite(number) ? number : null
        }
        // 从地形配置中提取单个锥体的形状字段。
        const coneShape = (item) => {
          const shape = {}
          if (!item || typeof item !== 'object' || Array.isArray(item)) return shape
          for (const key of ['height', 'radius', 'density'])
            if (item[key] !== undefined) shape[key] = coneNumber(item[key]?.value ?? item[key])
          return shape
        }
        // 在形状参数之外整理锥群条目的附加数据。
        const coneEntry = (item) => {
          const entry = coneShape(item)
          if (Array.isArray(item?.shapes)) entry.shapes = item.shapes.map(coneShape)
          return entry
        }
        surface.terrain = { mode: 'cones', ...coneEntry(terrainInput) }
        if (Array.isArray(terrainInput.classes)) {
          surface.terrain.classes = terrainInput.classes.filter((item) => item && typeof item === 'object' && !Array.isArray(item)).map((item) => {
            const entry = coneEntry(item)
            entry.classes = (Array.isArray(item.classes) ? item.classes : []).map(Number).filter((code) => Number.isInteger(code) && code >= 0 && code <= 255)
            if (typeof item.enabled === 'boolean') entry.enabled = item.enabled
            return entry
          })
        }
      } else {
        throw new Error('地形辐射模式须为 none、single、facet 或 cones')
      }
    }
    // 土壤亮度（BSM 参数）：给出时限制在 0.05–1，省略则沿用 classes.json 的 0.25。
    // Optional BSM soil brightness of the scene; omitted keeps classes.json (0.25).
    // FIX(2026-11-24 S3): a given value must be valid; 0 / negative / non-numeric used to be dropped silently (default 0.25).
    // 2026-12-08 参数统一（健壮优先）：越界值由 sanitizeScene 忽略并登记 warning（与 energy 项相同），这里不再报错；
    // 仍无效的值（未经 sanitizeScene 的调用）同样不写，引擎沿用 classes.json 的 0.25。
    const brightnessInput = surfaceInput.soilBrightness?.value ?? surfaceInput.soilBrightness
    if (brightnessInput !== undefined && brightnessInput !== null && String(brightnessInput).trim() !== '') {
      const brightness = Number(brightnessInput)
      if (Number.isFinite(brightness) && brightness >= 0.05 && brightness <= 1) surface.soilBrightness = brightness
    }
    // 冠层结构（2026-12-06，TiRT 移植 T1）：垄行 / 离散树冠。界面暂不提供入口；工程文件或接口请求里给出
    // surface.canopyStructure（对象或数组）、surface.rows / cropRows、surface.crown 时转给引擎。
    // 这里只保留 type、classes 和数值参数；参数是否可用由引擎判断，不可用的条目引擎按均质冠层继续，
    // 并在 scene_summary.json 的 warnings 与 canopyStructure 里说明（健壮优先，不在此处报错）。
    const structureEntry = (item) => {
      if (!item || typeof item !== 'object' || Array.isArray(item)) return null
      const entry = {}
      for (const [key, value] of Object.entries(item)) {
        if (key === 'type' && typeof value === 'string') entry.type = value.trim()
        else if (key === 'classes' && Array.isArray(value)) entry.classes = value.map(Number).filter((code) => Number.isInteger(code) && code >= 0 && code <= 255)
        else if (typeof value === 'number' && Number.isFinite(value)) entry[key] = value
      }
      return Object.keys(entry).length ? entry : null
    }
    if (surfaceInput.canopyStructure !== undefined && surfaceInput.canopyStructure !== null) {
      const list = (Array.isArray(surfaceInput.canopyStructure) ? surfaceInput.canopyStructure : [surfaceInput.canopyStructure]).map(structureEntry).filter(Boolean)
      if (list.length) surface.canopyStructure = list
    }
    for (const key of ['rows', 'cropRows', 'crown']) {
      const entry = structureEntry(surfaceInput[key])
      if (entry) surface[key] = entry
    }
    // 冠层闭合只有 standard（2026-12-06 精简）：surface.canopyClosure 与条目的 closure 不再转给引擎
    // （sanitizeScene 第 5 步已从拷贝里去掉并登记 warning）。
    // 城市（2026-12-06，TiRT 移植 T4）：surface.urban（对象或数组）转给引擎：classes、enabled、数值参数、
    // 反射率数组，以及建筑参数的栅格字段 {file, band}。参数是否可用由引擎判断（不可用时按原模型继续并标注）。
    const urbanEntry = (item, index) => {
      if (!item || typeof item !== 'object' || Array.isArray(item)) return null
      const entry = {}
      for (const [key, value] of Object.entries(item)) {
        if (key === 'classes' && Array.isArray(value)) entry.classes = value.map(Number).filter((code) => Number.isInteger(code) && code >= 0 && code <= 255)
        else if (key === 'enabled' && typeof value === 'boolean') entry.enabled = value
        else if (typeof value === 'number' && Number.isFinite(value)) entry[key] = value
        else if (Array.isArray(value) && value.every((v) => typeof v === 'number' && Number.isFinite(v))) entry[key] = value
        else if (['length', 'width', 'height', 'density', 'azimuth'].includes(key) && value && typeof value === 'object') {
          const field = inputField(value, `城市建筑参数 ${key}${index === undefined ? '' : `（第 ${index + 1} 项）`}`)
          if (field) entry[key] = field
        }
      }
      return Object.keys(entry).length ? entry : null
    }
    if (surfaceInput.urban !== undefined && surfaceInput.urban !== null) {
      const list = (Array.isArray(surfaceInput.urban) ? surfaceInput.urban : [surfaceInput.urban]).map((item, index) => urbanEntry(item, index)).filter(Boolean)
      if (list.length) surface.urban = list
    }
    // 步骤 4：观测几何与位置的常数范围检查（栅格由引擎逐像元检查）：VZA ∈ [0, 90)、
    // VAA ∈ [−360, 360]、纬度 ∈ [−90, 90]、经度 ∈ [−180, 360]，与 README 一致。
    // Constant view geometry and location must be physical (the engine checks the same ranges; rasters are
    // checked per pixel by the engine).
    const constantInRange = (field, low, high, label, { includeHigh = true } = {}) => {
      if (!field || field.file !== undefined || field.value === undefined) return field
      const ok = field.value >= low && (includeHigh ? field.value <= high : field.value < high)
      if (!ok) throw new Error(`${label}须在 ${low}–${high}${includeHigh ? '' : '（不含）'} 度之间`)
      return field
    }
    if (surface.latitude) constantInRange(surface.latitude, -90, 90, '纬度')
    if (surface.longitude) constantInRange(surface.longitude, -180, 360, '经度')
    const view = {
      vza: constantInRange(inputField(scene.view?.vza, '观测天顶角 VZA', { required: true }), 0, 90, '观测天顶角 VZA', { includeHigh: false }),
      vaa: constantInRange(inputField(scene.view?.vaa, '观测方位角 VAA', { required: true }), -360, 360, '观测方位角 VAA')
    }
    // Thermal emission settings shared by EB and RT (the engine reads them from temperature.energy in both modes).
    // 2026-12-09 方法选项（决定 #5）：天空亮温角度分布只影响方向成像的反射天空项，EB 与 RT 都转发（工程写了才转）。
    const emission = (energy = {}) => ({
      soilEmissivityModel: energy.soilEmissivityModel === 'constant' ? 'constant' : 'hapke',
      ...(hasNumber(energy.soilEmissivityK) ? { soilEmissivityK: Number(energy.soilEmissivityK) } : {}),
      surfaceTemperatureNormalisation: energy.surfaceTemperatureNormalisation === 'directional' ? 'directional' : 'retrieval',
      ...Object.fromEntries(['leafEmissivity', 'soilEmissivity', 'soilEmissivityWet'].filter((key) => hasNumber(energy[key])).map((key) => [key, Number(energy[key])])),
      ...(METHOD_OPTIONS.skyAngularModel.values.includes(energy.skyAngularModel) ? { skyAngularModel: energy.skyAngularModel } : {})
    })
    // EB 的方法键只在工程写了时转给引擎（未写的由引擎缺省 = 推荐值决定），
    //   一律用统一新键名；旧键已在 sanitizeScene 中由 streamEnergyMethods 转换。
    const energyMethods = (energy = {}) => ({
      ...(typeof energy.stabilityCorrection === 'boolean' ? { stabilityCorrection: energy.stabilityCorrection } : {}),
      ...Object.fromEntries(['urbanRoughnessMethod', 'longwaveFallback', 'canopyResistanceNetwork', 'soilBottomBoundary', 'photosynthesisModel', 'diffuseSplit', 'leafStressTarget']
        .filter((key) => METHOD_OPTIONS[key].values.includes(energy[key])).map((key) => [key, energy[key]])),
      ...(energy.photosynthesisModel === 'cb6f' && hasNumber(energy.cb6fVqmaxRatio) ? { cb6fVqmaxRatio: Number(energy.cb6fVqmaxRatio) } : {}),
      ...(energy.soilBottomBoundary === 'fixedTemperature' && hasNumber(energy.deepSoilTemperature) ? { deepSoilTemperature: Number(energy.deepSoilTemperature) } : {}),
      // kB⁻¹ constant：工程给了值才写 heatRoughnessKb（上限 25）；没给值时由引擎按地类常数表（classes.json heatRoughnessKbConstant）取值。
      ...(energy.heatRoughnessMethod === 'constant'
        ? { heatRoughnessMethod: 'constant', ...(hasNumber(energy.heatRoughnessKb) && Number(energy.heatRoughnessKb) > 0 ? { heatRoughnessKb: Math.min(25, Number(energy.heatRoughnessKb)) } : {}) }
        : energy.heatRoughnessMethod === 'formula' ? { heatRoughnessMethod: 'formula' } : {})
    })

    // 步骤 5：温度来源。mode='eb'：由逐小时气象强迫做能量平衡，需要气象强迫块、起转节点数
    // （缺省由引擎取 7）与 energy 参数；否则 'rt'：直接给定四组分温度（或 components.tif）。
    // 两种模式都带 emission（叶片与土壤发射率设置），因为引擎在两种模式下都从 temperature.energy 读取。
    let temperature
    if (mode === 'eb') {
      validateEnergy(temperatureInput.energy)
      // EB：土壤水分来源只有 'user'（取自上面的栅格）或 'era5'（取自强迫数据）两种。
      // energy 中数值型覆盖项只在界面给出有效数字时才写入，未写的字段由引擎采用其缺省值。
      const source = temperatureInput.soilMoisture?.source === 'user' ? 'user' : 'era5'
      // 提交时按 validateEnergy 校验引擎会拒绝的取值；未知字段不阻断旧工程，只由 sceneWarnings 报告。
      temperature = { mode: 'eb', ...forcingRules.buildForcing(temperatureInput, { projectPath: input.projectPath, directories: forcingDirectories() }), soilMoisture: { source },
        elevationCorrection: temperatureInput.elevationCorrection !== false,
        // EB spin-up = number of whole-hour ERA5 nodes before the overpass (engine default 7 when omitted; 0–240; the
        // engine rounds non-integers up).
        ...(temperatureInput.spinupHours !== undefined && temperatureInput.spinupHours !== null && String(temperatureInput.spinupHours).trim() !== ''
          ? { spinupHours: spinupNodes(temperatureInput.spinupHours) } : {}),
        energy: {
          scheme: 'tirt',
          // Preserve supported overrides; omitted fields keep the native engine's existing defaults.
          ...(typeof temperatureInput.energy?.outputEcoFluxes === 'boolean' ? { outputEcoFluxes: temperatureInput.energy.outputEcoFluxes } : {}),
          ...Object.fromEntries(['stomatalG0', 'minWindSpeed',
            'soilConductivity', 'soilVolumetricCapacity', 'soilHeatFraction']
            .filter((key) => hasNumber(temperatureInput.energy?.[key]))
            .map((key) => [key, Number(temperatureInput.energy[key])])),
          // 2026-12-08：方法、直散比、光谱分组只在工程写了时才转给引擎，未写的由引擎缺省（config.cpp）决定，
          // 引擎缺省以后调整时界面发起的运行也随之生效（此前这里总写 surface / robust / 0.2 / 50）。
          ...(temperatureInput.energy?.soilHeatMethod ? { soilHeatMethod: temperatureInput.energy.soilHeatMethod } : {}),
          ...(temperatureInput.energy?.temperatureMethod ? { temperatureMethod: temperatureInput.energy.temperatureMethod } : {}),
          // 2026-12-09 方法选项（决定 #12）：直散拆分写 diffuseSplit（erbs | fixed）；固定比例值仍为 diffuseFraction（0–1，旧的 −1 已转换）。
          ...(hasNumber(temperatureInput.energy?.diffuseFraction) && Number(temperatureInput.energy.diffuseFraction) >= 0
            ? { diffuseFraction: Number(temperatureInput.energy.diffuseFraction) } : {}),
          ...energyMethods(temperatureInput.energy),
          enforceSolarLimit: temperatureInput.energy?.enforceSolarLimit !== false,
          maxUnconvergedFraction: hasNumber(temperatureInput.energy?.maxUnconvergedFraction)
            ? Number(temperatureInput.energy.maxUnconvergedFraction) : DEFAULT_MAX_UNCONVERGED_FRACTION,
          // FIX(2026-11-24): snow / ice classes are capped at 273.15 K by default; only an explicit false is sent.
          ...(temperatureInput.energy?.iceMelt === false ? { iceMelt: false } : {}),
          ...(hasNumber(temperatureInput.energy?.spectralBinNm) ? { spectralBinNm: Number(temperatureInput.energy.spectralBinNm) } : {}),
          // 2026-12-09 方法选项（决定 #9）：土壤热物性写 soilThermalMethod（johansen 推荐 | constant；旧 soilThermal = moisture 为别名）。
          soilThermalMethod: temperatureInput.energy?.soilThermalMethod === 'constant' ? 'constant' : 'johansen',
          leafWaterStress: temperatureInput.energy?.leafWaterStress === 'constant' ? 'constant' : 'moisture',
          ...Object.fromEntries(['stressWiltingWetness', 'stressCriticalWetness']
            .filter((key) => hasNumber(temperatureInput.energy?.[key]))
            .map((key) => [key, Number(temperatureInput.energy[key])])),
          // Soil directional emissivity and the aerodynamic heat-roughness of the bare-soil path（kB⁻¹ 见 energyMethods）.
          ...emission(temperatureInput.energy),
          ...(hasNumber(temperatureInput.energy?.referenceHeight)
            ? { referenceHeight: Number(temperatureInput.energy.referenceHeight) } : {}),
          ...(hasNumber(temperatureInput.energy?.maxAerodynamicResistance)
            ? { maxAerodynamicResistance: Number(temperatureInput.energy.maxAerodynamicResistance) } : {}),
          // FIX(2026-11-24 S4): an invalid maxIterations is an error, not silently the engine default.
          ...(temperatureInput.energy?.maxIterations !== undefined && temperatureInput.energy?.maxIterations !== null && String(temperatureInput.energy.maxIterations).trim() !== ''
            ? { maxIterations: iterationCount(temperatureInput.energy.maxIterations) } : {}),
          // 联合求解后备（TiRT 移植 T6）没有开关：引擎固定为只对主求解未闭合的像元/时次启用；旧工程的
          // energy.jointSolver 不转给引擎（sanitizeScene 第 5 步登记 warning）。
          // 2026-12-08：土壤表面阻抗只在工程写了 method 或 value 时转给引擎；都没写时引擎按地类表
          // （classes.json soil.resistance / surfaceResistance，可由 classTable 覆盖）。此前总写 {method, value: 200}，
          // 地类表与 classTable 的这两项永远不生效。
          // 2026-12-09 方法选项（决定 #8）：写 soilResistanceMethod 与 soilResistance.value（旧 soilResistance.method 不再写出）。
          ...soilResistanceOverride(temperatureInput.energy)
        } }
    } else {
      // RT：组分温度（K）。source 为 'package' 时用 4 波段 components.tif，否则四个组分逐项给出
      // （常数或栅格）。不需要热红外成像、反演或同化时不要求组分温度。
      const components = {}
      // LSCT inversion, microwave forward and the RT assimilation need the component temperatures even without thermal imaging.
      if (thermalEnabled || microwaveEnabled || inversionTarget === 'lsct' || assimilation !== 'none') {
        const input = temperatureInput.components || {}
        // 组分温度常数按 K 校验（150–400 K）；见下列循环。
        if (input.source === 'package') components.file = existingFile(input.file, '组分温度文件（components.tif）')
        else for (const key of COMPONENT_KEYS) {
          const field = inputField(input[key], `${COMPONENT_LABELS[key]}（K）`, { required: true })
          // 常数必须按开尔文给出；25 之类的摄氏度输入会让热红外结果完全错误。
          if (field && field.value !== undefined && (field.value < 150 || field.value > 400)) {
            throw new Error(`${COMPONENT_LABELS[key]}常数须在 150–400 K 之间（请确认没有把 ℃ 当 K 填写）`)
          }
          components[key] = field
        }
      }
      // RT 模式没有短波辐射输入，只接受固定直散比（-1/Erbs 仅 EB 可用）。
      // 之前完全没把 energy.diffuseFraction 传给引擎，工作台的 C5 修复不可达。
      const rtEnergy = emission(temperatureInput.energy)
      // 原生 RT 只用固定比例；保留显式 Erbs 请求（含旧 -1），由引擎记录降级警告。
      if (METHOD_OPTIONS.diffuseSplit.values.includes(temperatureInput.energy?.diffuseSplit)) rtEnergy.diffuseSplit = temperatureInput.energy.diffuseSplit
      if (hasNumber(temperatureInput.energy?.diffuseFraction)) {
        const diffuseFraction = Number(temperatureInput.energy.diffuseFraction)
        if (!(diffuseFraction >= 0 && diffuseFraction <= 1)) throw new Error('RT 模式的 diffuseFraction 须为 0–1（-1/Erbs 仅 EB 模式可用）')
        rtEnergy.diffuseFraction = diffuseFraction
      }
      temperature = { mode: 'rt', components, energy: rtEnergy }
      // 城市 8 组分温度（T4，可选）：8 波段文件 {file} 或逐个字段；省略时引擎由 4 组分映射。
      const urbanInput = temperatureInput.urban
      if (urbanInput && typeof urbanInput === 'object') {
        const urban = {}
        if (String(urbanInput.file || '').trim()) urban.file = existingFile(urbanInput.file, '城市组分温度文件（8 波段）')
        for (const key of ['roofSunlit', 'roofShaded', 'wallSunlit', 'wallShaded', 'streetSunlit', 'streetShaded', 'leafSunlit', 'leafShaded']) {
          const field = inputField(urbanInput[key], `城市组分温度 ${key}（K）`)
          if (field) urban[key] = field
        }
        if (Object.keys(urban).length) temperature.urban = urban
      }
    }

    // 步骤 6：汇总配置。threads 限制在 0–256 的整数（0 不主动设置 OpenMP 线程数，正的 CLI 参数优先）；
    // overpass 无秒时补 ':00'，保证引擎收到统一格式。
    const opticalSection = {
      enabled: opticalEnabled,
      bands: opticalBands,
      ...(typeof scene.optical?.nonVegetationSpectra === 'boolean' ? { nonVegetationSpectra: scene.optical.nonVegetationSpectra } : {}),
      ...(typeof scene.optical?.terrainSlope === 'boolean' ? { terrainSlope: scene.optical.terrainSlope } : {})
    }
    const config = {
      kind: 'stream-image-config', schemaVersion: 2,
      outputDir: windowsPath(outputDir), dataDir: windowsPath(dataDir),
      overpass: match[6] ? overpass : overpass.replace(/Z$/, ':00Z'),
      surface, view,
      optical: opticalSection,
      thermal: { enabled: thermalEnabled, bands: thermalBands },
      ...(microwaveSection ? { microwave: microwaveSection } : {}),
      ...(radarSection ? { radar: radarSection } : {}),
      temperature,
      threads: Math.max(0, Math.min(256, Math.trunc(Number(scene.threads) || 0)))
    }
    if (scene.atmosphere && typeof scene.atmosphere === 'object' && scene.atmosphere.enabled) {
      const atm = {
        enabled: true,
        model: String(scene.atmosphere.model || 'midlatitude-summer'),
        aerosol: String(scene.atmosphere.aerosol || 'rural'),
        // 2026-12-15：范围与缺省取共用 ATMOSPHERE_RANGES（clampAtmosphereValue，三维 / 像元同值）。
        waterVapor: clampAtmosphereValue('waterVapor', scene.atmosphere.waterVapor),
        visibility: clampAtmosphereValue('visibility', scene.atmosphere.visibility),
        sensorAltitude: hasNumber(scene.atmosphere.sensorAltitude) ? Math.max(0, Number(scene.atmosphere.sensorAltitude)) : 705000
      }
      // 微波大气专有键（被动 TOA 亮温 / 主动双程衰减；不在界面体现）：只在配置里给出时原样透传，范围由引擎校验。
      for (const key of ['surfaceTemperatureK', 'surfacePressureHpa', 'surfaceAltitudeM', 'cloudLiquidWater', 'cloudBaseKm', 'cloudTopKm']) {
        if (hasNumber(scene.atmosphere[key])) atm[key] = Number(scene.atmosphere[key])
      }
      if (String(scene.atmosphere.lutFile || '').trim()) {
        const lut = normalizeHostPath(String(scene.atmosphere.lutFile).trim().replace(/^"|"$/g, ''))
        if (isAbsolute(lut) && existsSync(resolve(lut))) atm.lutFile = windowsPath(resolve(lut))
      }
      config.atmosphere = atm
    }
    // 2026-12-08：用户地类参数（写在引擎外：按地类码深度合并到内置 classes.json；不可用的条目由引擎跳过并标注）。
    const classTable = buildClassTable(scene.classTable)
    if (classTable) config.classTable = classTable
    if (opticalRetrieval) {
      config.inversion = { target, reflectance: existingFile(scene.inversion.reflectance, '地表反射率栅格') }
      const mask = inputField(scene.inversion.laiMask, '云与无效像元掩膜', { constant: false })
      if (mask) config.inversion.laiMask = mask
    } else if (inversionTarget !== 'none') config.inversion = buildInversion(scene.inversion, inversionTarget)
    if (assimilation !== 'none') {
      if (scene.assimilation.joint === true && mode !== 'eb') throw new Error('协同同化需要 PixelEB 能量平衡背景场')
      config.assimilation = buildAssimilation(scene.assimilation, assimilation, { thermalEnabled, opticalEnabled })
    }
    // Reflected sky of the thermal brightness: omitted = engine "auto" (EB: ERA5 strd; RT: Swinbank clear sky of the
    // shaded component temperature); { mode: 'none' } = legacy; { value } W m-2 or { file, band } overrides.
    const skyInput = scene.skyLongwave
    if (skyInput && typeof skyInput === 'object') {
      if (skyInput.mode === 'none') config.skyLongwave = { mode: 'none' }
      else {
        const field = inputField(skyInput, '下行长波 skyLongwave（W m⁻²）')
        if (field?.value !== undefined && !(field.value >= 0 && field.value <= 700)) throw new Error('下行长波 skyLongwave 常数须在 0–700 W m⁻²')
        if (field) config.skyLongwave = field
      }
    }
    // 处理区域（可选）：行列号 0 起，终点不含；缺项或非整数、起点 ≥ 终点都会报错。
    const region = scene.region
    if (region && region.enabled) {
      const values = ['startRow', 'endRow', 'startColumn', 'endColumn'].map((key) => (String(region[key] ?? '').trim() === '' ? NaN : Number(region[key])))
      if (!values.every((value) => Number.isInteger(value) && value >= 0)) throw new Error('行列范围须为非负整数')
      const [startRow, endRow, startColumn, endColumn] = values
      if (startRow >= endRow || startColumn >= endColumn) throw new Error('行列范围的终点须大于起点（终点不包含）')
      config.region = { startRow, endRow, startColumn, endColumn }
    }
    return config
  }

  // Non-blocking findings about a scene: fields the engine mapping does not know and therefore drops silently, plus every
  // recoverable input problem that sanitizeScene repaired (2026-12-01, robust-first).
  function sceneWarnings(input) {
    const scene = input?.scene && typeof input.scene === 'object' ? input.scene : input
    const unknown = unknownEnergyFields(scene)
    const warnings = unknown.length ? [`temperature.energy 中的 ${unknown.join('、')} 不是引擎支持的字段，已忽略（请检查拼写）`] : []
    try { warnings.push(...sanitizeScene(migrateScene(input)).warnings) } catch { /* unmigratable scenes fail in buildEngineConfig */ }
    return warnings
  }
  // 对外接口：读/写工程、生成引擎配置、生成非阻断性警告。
  return { readProjectFile, saveProjectFile, buildEngineConfig, sceneWarnings }
}
