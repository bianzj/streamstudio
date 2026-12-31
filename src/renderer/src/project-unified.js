// ==========================================================================
// 文件：project-unified.js
// 功能：统一工程（stream-studio-project）的数据模型与格式转换：一个 project.json 同时承载
//   三维场景（三维）与 STREAM（遥感影像）两个引擎的输入，两侧在读写边界上互相转换。
// 主要模块：
//   1. 常量、通用小工具与格式识别（projectFormatOf）
//   2. 缺省结构与规范化（defaultStreamScene、defaultSceneEngine、normalizeUnified、merge*）
//   3. 三维场景 旧工程 <-> 统一工程（sceneProjectToUnified / unifiedToSceneProject）
//   4. STREAM 影像工程 <-> 统一工程（streamProjectToUnified / unifiedToStreamScene）
//   5. 便捷入口：createUnifiedProject、parseUnifiedProject、stringifyUnifiedProject
// 数据流：旧工程 → *ToUnified（shared 层 + engines.*）→ 保存；读取时 unifiedTo* → 旧结构 → 引擎/GUI。
// 与其他文件：依赖 project-schema.js（三维场景 工程缺省与规范化）；被 GUI、server.mjs、
//   server/stream 引用。
// 重要约定：纯函数，不引入 fs 或 DOM（浏览器与 Node 共用）；共享层只放两个引擎语义一致的字段，
//   光谱波段刻意留在各自引擎段中（详见下方原有说明）。
// ==========================================================================

// Unified Stream Studio project file ("stream-studio-project").
//
// 一个 project.json 同时承载两个引擎的输入：
//
//   shared            地理 / DEM / 时间 / 天空与大气 / 观测几何 / 输出 / 计算设备 —— 两个引擎共读
//   engines.scene  三维场景（stream-engine.exe）独有输入
//   engines.stream    遥感影像（stream-engine.exe）独有输入
//
// 引擎二进制和既有运行链路不认识这个格式：读写两侧各自在边界上编译/合并，
// 参见 unifiedToSceneProject / sceneProjectToUnified 与
// unifiedToStreamScene / streamProjectToUnified。因此 GUI 仍然只看到旧的
// project.json / stream-project.json 结构，不需要跟着改。
//
// 光谱波段刻意没有放进共享层：三维场景 的 sensor.bands 是渲染波长列表（nm，含热红外的
// 10500），STREAM 的 optical/thermal.bands 是带半高宽的传感器响应函数（nm / µm）。
// 两者语义不同，强行合并会在任一侧保存时互相覆盖，所以各自留在 engines.* 里。
//
// 本模块是纯函数，既被浏览器（gui）引用，也被 server.mjs / server/stream 引用，不要引入 fs 或 DOM。

import { createDefaultProject, isProjectFormat, normalizeComputeBackend, normalizeProject, normalizeProjectMode, normalizeMeteoPath, normalizeSoilMoisture, PROJECT_FORMAT, PROJECT_SCHEMA_VERSION } from './project-schema.js'
import { METHOD_OPTIONS, SCENE_FALLBACKS, SKY_TEMPERATURE, methodDefault } from './param-defaults.js'

// 统一工程格式常量：UNIFIED_FORMAT 为 format 字段取值，IMAGE_FOLDER 为 STREAM 影像子目录名。
export const UNIFIED_FORMAT = 'stream-studio-project'
export const UNIFIED_SCHEMA_VERSION = 2
export const IMAGE_FOLDER = 'images'

// STREAM 温度分量的四个键：受光土壤、阴影土壤、受光叶片、阴影叶片。
const COMPONENT_KEYS = ['soilSunlit', 'soilShaded', 'leafSunlit', 'leafShaded']

// 通用小工具：object/array 把非对象/非数组值替换为空对象/空数组；clone 做 JSON 深拷贝；
//   numeric/text 把 null、空串视为缺失并取 fallback；cleanNumber 保留 6 位小数；trimPath 去首尾空白与引号。
const object = (value) => (value && typeof value === 'object' && !Array.isArray(value) ? value : {})
// 非数组输入按空列表处理，已有数组沿用原引用。
const array = (value) => (Array.isArray(value) ? value : [])
// 深拷贝可序列化的工程数据，单独保留未定义值。
const clone = (value) => (value === undefined ? undefined : JSON.parse(JSON.stringify(value)))
// 将非空输入转换为有限数值；无有效数值时回退。
const numeric = (value, fallback) => {
  if (value === null || value === undefined || (typeof value === 'string' && value.trim() === '')) return fallback
  const parsed = Number(value)
  return Number.isFinite(parsed) ? parsed : fallback
}
// 空串及空值采用默认文本，保留零值的字符串表示。
const text = (value, fallback = '') => (value === null || value === undefined || value === '' ? fallback : String(value))
// 工程数值统一舍入至六位小数后以数值类型保存。
const cleanNumber = (value, fallback) => Number(numeric(value, fallback).toFixed(6))
// 经纬度保留 9 位小数（约 0.1 mm）；原先与其他量一样截到 6 位（约 0.1 m），每次保存都会改动用户输入（2026-12-05）。
const cleanCoordinate = (value, fallback) => Number(numeric(value, fallback).toFixed(9))
// 移除路径两端空白及外层双引号，不改写目录分隔符。
const trimPath = (value) => String(value ?? '').trim().replace(/^"|"$/g, '')
// 2026-12-09 方法选项（决定 #12）：天空 / 光照节的直散拆分：新键 diffuseSplit，旧键 diffuseFractionMode（fixed | erbs）为别名，
//   都缺时取 fallback（缺省 erbs）。
const skyDiffuseSplit = (sky, fallback = methodDefault('diffuseSplit')) => {
  const value = METHOD_OPTIONS.diffuseSplit.values.includes(sky?.diffuseSplit) ? sky.diffuseSplit
    : sky?.diffuseFractionMode === 'erbs' || sky?.diffuseFractionMode === 'fixed' ? sky.diffuseFractionMode : fallback
  return METHOD_OPTIONS.diffuseSplit.values.includes(value) ? value : methodDefault('diffuseSplit')
}

// 保存时保留不认识的字段（2026-12-05）：脚本或新版本写进工程的自定义顶层键、配置节（如 voxelization）、
// folders 的额外目录，原先在“旧工程 ↔ 统一工程”转换里被静默丢掉。
// TOP_LEVEL_KNOWN：两种格式各自由转换函数显式生成的顶层键；其余顶层键原样往返。
// SCENE_ENGINE_KNOWN：engines.scene 段由 sceneEngineSection 显式生成的键；其余键是旧工程 configuration 里
//   不认识的配置节，写回 configuration。CONFIGURATION_KNOWN：configuration 里由共享层或引擎段显式承载的节。
const TOP_LEVEL_KNOWN = new Set(['format', 'schemaVersion', 'name', 'description', 'mode', 'createdAt', 'updatedAt',
  'folders', 'shared', 'engines', 'configuration', 'inputFile', 'kind'])
const SCENE_ENGINE_KNOWN = new Set(['enabled', 'mode', 'scene', 'sensor', 'control', 'meteo', 'fluid', 'objects',
  'spectra', 'canopies', 'thermals', 'materials'])
const CONFIGURATION_KNOWN = new Set([...SCENE_ENGINE_KNOWN, 'outDir', 'light', 'atmosphere'])
// 克隆未被当前转换规则接管的字段，避免往返编辑丢失扩展信息。
const extraKeys = (value, known) => Object.fromEntries(Object.entries(object(value)).filter(([key]) => !known.has(key)).map(([key, item]) => [key, clone(item)]))

// 判断对象是否为统一工程（format === UNIFIED_FORMAT）。
export const isUnifiedProject = (value) =>
  Boolean(value) && typeof value === 'object' && !Array.isArray(value) && value.format === UNIFIED_FORMAT

// 拒绝高于本工作台支持版本的统一工程，防止按旧结构改写。
export function validateUnifiedVersion(value) {
  if (isUnifiedProject(value) && Number(value.schemaVersion) > UNIFIED_SCHEMA_VERSION)
    throw new Error(`工程版本 ${value.schemaVersion} 高于当前支持的 ${UNIFIED_SCHEMA_VERSION}，请使用更新版本的 Stream Studio 打开`)
}

// 作用：识别工程文件格式，返回值见下一行；无法识别返回空串。
// 说明：旧 三维场景 工程以 format 或存在 configuration 字段判断。
// 'unified' | 'scene' | 'stream-image' | 'stream-scene' | ''
export function projectFormatOf(value) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return ''
  if (isUnifiedProject(value)) return 'unified'
  if (value.kind === 'stream-image-project') return 'stream-image'
  if (value.kind === 'stream-scene-project') return 'stream-scene'
  // 引擎输入 seproject.json 与场景工程同名，但没有 configuration、只有 modes，不是可编辑的场景工程。
  if (value.modes && typeof value.modes === 'object' && !value.configuration) return ''
  if (isProjectFormat(value.format) || value.configuration) return 'scene'
  return ''
}

// ---------------------------------------------------------------------------
// STREAM 影像工程（scene）默认值。与 src/stream/workspace.js 的 defaults() 保持一致，
// 差别只在于这里两个波段开关默认关闭（未配置时不要伪造波段）。
// ---------------------------------------------------------------------------
// 作用：生成 STREAM 影像工程（scene）的缺省对象；过境时刻缺省为今天 03:00 UTC，显示时区 8。
// 输入：options.name 工程名；输出：含 surface/view/region/optical/thermal/temperature 的对象。
export function defaultStreamScene(options = {}) {
  const today = new Date().toISOString().slice(0, 10)
  return {
    name: text(options.name, 'image01'),
    outputRoot: '',
    overpass: `${today}T03:00:00Z`,
    displayTimezone: 8,
    threads: 0,
    surface: { type: {}, lai: {}, soilMoisture: {}, dem: {}, latitude: {}, longitude: {} },
    locationSource: 'georef',
    view: { vza: { value: 0 }, vaa: { value: 0 } },
    region: { enabled: false, startRow: 0, endRow: 1, startColumn: 0, endColumn: 1 },
    optical: { enabled: false, preset: 'landsat', bands: [] },
    thermal: { enabled: false, preset: 'landsat', bands: [] },
    temperature: {
      mode: 'rt',
      components: { source: 'fields', soilSunlit: { value: 315 }, soilShaded: { value: 303 }, leafSunlit: { value: 305 }, leafShaded: { value: 300 } },
      era5: { pack: '' },
      soilMoisture: { source: 'era5' },
      elevationCorrection: true
    }
  }
}

// ---------------------------------------------------------------------------
// 默认结构
// ---------------------------------------------------------------------------
// 作用：由 三维场景 新工程缺省生成 engines.scene 的缺省段。
// 说明：地理/观测/计算设备/气象站位置等字段属共享层，这里从引擎段中删除（见 normalizeUnified 的 shared）。
function defaultSceneEngine(mode) {
  const configuration = createDefaultProject(mode ? { mode } : {}).configuration
  const scene = { ...configuration.scene }
  delete scene.demFile
  delete scene.demInfo
  const sensor = { ...configuration.sensor }
  delete sensor.vza
  delete sensor.vaa
  const control = { ...configuration.control }
  delete control.cpuThreads
  delete control.gpu
  delete control.computeBackend
  const meteo = { ...configuration.meteo }
  delete meteo.latitude
  delete meteo.longitude
  delete meteo.year
  delete meteo.timezone
  return {
    enabled: true,
    mode: 'eVoxelEB',
    scene,
    sensor,
    control,
    fluid: { ...configuration.fluid },
    objects: { ...configuration.objects },
    spectra: clone(configuration.spectra),
    canopies: clone(configuration.canopies),
    thermals: clone(configuration.thermals),
    materials: clone(configuration.materials),
    meteo
  }
}

// 作用：把任意输入规范化为完整的统一工程：shared（两个引擎共读）+ engines.scene + engines.stream。
// 输入：value 解析后的统一工程（可缺字段）；输出：补全缺省值后的新对象。
// 步骤：1) 取各子对象并生成两个引擎的缺省；2) 逐项规范化 shared；3) 合并两个引擎段（mergeXxxEngine）。
// 说明：缺省值取自 三维场景 新工程缺省（经纬度、时区、年份、天空、传感器角度等）。
export function normalizeUnified(value = {}) {
  validateUnifiedVersion(value)
  const source = object(value)
  const defaults = createDefaultProject()
  const configuration = defaults.configuration
  const shared = object(source.shared)
  const engines = object(source.engines)
  const location = object(shared.location)
  const time = object(shared.time)
  const sky = object(shared.sky)
  const observation = object(shared.observation)
  const output = object(shared.output)
  const compute = object(shared.compute)
  const dem = object(location.dem)

  // 步骤 1：生成两个引擎的缺省，作为合并的底（按 sourceScene.mode 取缺省，防止旧统一 FacetEB 工程缺 couplingIterations 时被写成 20）。
  const sourceScene = object(engines.scene ?? engines.histream)
  const sceneDefaults = defaultSceneEngine(sourceScene.mode)
  const streamDefaults = defaultStreamScene({ name: text(source.name, defaults.name) })
  const sourceStream = object(engines.stream)

  return {
    ...extraKeys(source, TOP_LEVEL_KNOWN),
    format: UNIFIED_FORMAT,
    schemaVersion: UNIFIED_SCHEMA_VERSION,
    name: text(source.name, defaults.name),
    description: text(source.description),
    createdAt: text(source.createdAt, defaults.createdAt),
    updatedAt: text(source.updatedAt, new Date().toISOString()),
    folders: { ...defaults.folders, images: IMAGE_FOLDER, ...object(source.folders) },
    // 步骤 2：共享层。location 地理（°、DEM）、time 过境时刻与年份、sky 天空/太阳几何、
    //   atmosphere 大气、observation 观测角 vza/vaa（°）、output 输出根目录、compute 计算设备、bands 共享波段。
    shared: {
      location: {
        latitude: cleanCoordinate(location.latitude, configuration.meteo.latitude),
        longitude: cleanCoordinate(location.longitude, configuration.meteo.longitude),
        timezone: cleanNumber(location.timezone, configuration.meteo.timezone),
        dem: { file: trimPath(dem.file), band: Math.max(0, Math.trunc(numeric(dem.band, 0))) },
        demInfo: location.demInfo ?? null
      },
      time: {
        overpass: text(time.overpass, streamDefaults.overpass),
        year: Math.trunc(numeric(time.year, configuration.meteo.year))
      },
      sky: {
        mode: sky.mode === 'from-time' ? 'from-time' : 'manual',
        zenith: cleanNumber(sky.zenith, configuration.light.zenith),
        azimuth: cleanNumber(sky.azimuth, configuration.light.azimuth),
        direct: cleanNumber(sky.direct, configuration.light.direct),
        diffuse: cleanNumber(sky.diffuse, configuration.light.diffuse),
        skyTemperature: cleanNumber(sky.skyTemperature, configuration.light.skyTemperature),
        shortwaveIrradiance: cleanNumber(sky.shortwaveIrradiance, configuration.light.shortwaveIrradiance ?? 0),
        // 2026-12-09 方法选项（决定 #12）：共享层天空的直散拆分键名改为 diffuseSplit（erbs | fixed，缺省 erbs）；
        //   旧键 diffuseFractionMode 只作别名读取，不再写出。
        diffuseSplit: skyDiffuseSplit(sky, configuration.light.diffuseSplit)
      },
      atmosphere: { ...configuration.atmosphere, ...object(shared.atmosphere) },
      observation: {
        vza: cleanNumber(observation.vza, configuration.sensor.vza),
        vaa: cleanNumber(observation.vaa, configuration.sensor.vaa)
      },
      output: { root: trimPath(output.root) || configuration.outDir },
      compute: {
        cpuThreads: Math.max(1, Math.min(1024, Math.round(numeric(compute.cpuThreads, configuration.control.cpuThreads)))),
        device: Math.max(0, Math.trunc(numeric(compute.device, configuration.control.gpu))),
        backend: normalizeComputeBackend(compute.backend ?? configuration.control.computeBackend)
      },
      bands: { optical: clone(array(object(shared.bands).optical)), thermal: clone(array(object(shared.bands).thermal)) }
    },
    // 步骤 3：引擎段：用缺省值打底，再叠加输入。
    engines: {
      scene: mergeSceneEngine(sceneDefaults, sourceScene),
      stream: mergeStreamEngine(streamDefaults, sourceStream)
    }
  }
}

// 作用：把输入的 三维场景 引擎段合并到缺省上；非法 mode 回退缺省，spectra/canopies/thermals/materials
//   整个数组替换（输入不是数组时取缺省），其余各节浅合并。
function mergeSceneEngine(base, source) {
  // 保留非有限数的原值交给含水量校验；JSON 往返会先把它们抹成 null。
  const input = typeof structuredClone === 'function' ? structuredClone(object(source)) : clone(object(source))
  const next = { ...base, ...input }
  next.enabled = input.enabled === undefined ? base.enabled : Boolean(input.enabled)
  // 2026-12-15：协议标准名 / 别名先归一为 e* 形式再判断（normalizeProjectMode，只此一份实现），不再静默回落。
  next.mode = normalizeProjectMode(input.mode) || base.mode
  next.scene = { ...base.scene, ...object(input.scene) }
  next.sensor = { ...base.sensor, ...object(input.sensor) }
  // 2026-12-09 方法选项：缺省底里的方法键（soilHeatMethod 等）不参与合并——否则旧工程的旧键（soilTemperatureMethod = 2 等）
  //   会被缺省的新键盖掉；方法键由随后的 normalizeProject（sceneMethodSettings）按“新键 > 旧键别名 > 推荐值”统一给出。
  const baseControl = Object.fromEntries(Object.entries(base.control).filter(([key]) => !(key in METHOD_OPTIONS) && key !== 'heatRoughnessKb'))
  next.control = { ...baseControl, ...object(input.control) }
  next.meteo = { ...base.meteo, ...object(input.meteo) }
  next.meteo.path = normalizeMeteoPath(next.meteo.path)
  next.fluid = { ...base.fluid, ...object(input.fluid) }
  next.objects = { ...base.objects, ...object(input.objects) }
  for (const key of ['spectra', 'canopies', 'thermals', 'materials']) {
    next[key] = Array.isArray(input[key]) ? input[key] : base[key]
  }
  // 在此处处理未标记的旧统一工程，避免仅编辑像元端就把三维百分数原样保存回去。
  return normalizeSoilMoisture(next)
}

// 作用：把输入的 STREAM 引擎段合并到缺省上；enabled 缺省为 false；temperature 下三个子对象各自合并。
function mergeStreamEngine(base, source) {
  const next = { ...base, ...source }
  next.enabled = source.enabled === undefined ? false : Boolean(source.enabled)
  next.surface = { ...base.surface, ...object(source.surface) }
  next.view = { ...base.view, ...object(source.view) }
  next.region = { ...base.region, ...object(source.region) }
  next.optical = { ...base.optical, ...object(source.optical) }
  next.thermal = { ...base.thermal, ...object(source.thermal) }
  const temperature = object(source.temperature)
  next.temperature = {
    ...base.temperature,
    ...temperature,
    components: { ...base.temperature.components, ...object(temperature.components) },
    era5: { ...base.temperature.era5, ...object(temperature.era5) },
    soilMoisture: { ...base.temperature.soilMoisture, ...object(temperature.soilMoisture) }
  }
  return next
}

// ---------------------------------------------------------------------------
// 三维场景 旧工程  <->  统一工程
// ---------------------------------------------------------------------------
// 作用：由 三维场景 旧工程取出 engines.scene 段（与 defaultSceneEngine 相同地删去共享层字段）。
// 输入：project 旧工程；输出：{ enabled, mode, scene, sensor, control, fluid, objects, spectra, ... }。
function sceneEngineSection(project) {
  const configuration = clone(object(project.configuration))
  const scene = { ...object(configuration.scene) }
  delete scene.demFile
  delete scene.demInfo
  const sensor = { ...object(configuration.sensor) }
  delete sensor.vza
  delete sensor.vaa
  const control = { ...object(configuration.control) }
  delete control.cpuThreads
  delete control.gpu
  delete control.computeBackend
  const meteo = { ...object(configuration.meteo) }
  delete meteo.latitude
  delete meteo.longitude
  delete meteo.year
  delete meteo.timezone
  return {
    // 旧工程 configuration 里不认识的配置节（如 voxelization）放进引擎段，unifiedToSceneProject 再写回。
    ...extraKeys(configuration, CONFIGURATION_KNOWN),
    enabled: true,
    mode: project.mode,
    scene, sensor, control,
    fluid: object(configuration.fluid),
    objects: object(configuration.objects),
    spectra: clone(array(configuration.spectra)),
    canopies: clone(array(configuration.canopies)),
    thermals: clone(array(configuration.thermals)),
    materials: clone(array(configuration.materials)),
    meteo
  }
}

// 作用：由 三维场景 旧工程生成统一工程的 shared 层；previous 为之前的统一工程，
//   用于保留 三维场景 没有对应字段的内容（STREAM 侧写入的过境时刻等）。
function sharedFromScene(project, previous, suppliedScene) {
  const configuration = object(project.configuration)
  const meteo = object(configuration.meteo)
  const scene = object(configuration.scene)
  const light = object(configuration.light)
  const sensor = object(configuration.sensor)
  const control = object(configuration.control)
  const previousShared = object(previous.shared)
  const previousLocation = object(previousShared.location)
  const previousDem = object(previousLocation.dem)
  const demFile = trimPath(suppliedScene.demFile === undefined ? previousDem.file : scene.demFile)
  const sameDem = demFile.replaceAll('\\', '/') === trimPath(previousDem.file).replaceAll('\\', '/')
  const band = sameDem ? Math.max(0, Math.trunc(numeric(previousDem.band, 0))) : 0
  const demInfo = !demFile || (!sameDem && previousDem.file) ? null
    : suppliedScene.demInfo === undefined ? previousLocation.demInfo ?? null : scene.demInfo ?? null
  return {
    // 保留上一份工程里由 STREAM 侧写入、三维场景 没有对应字段的内容（过境时刻等）。
    ...previousShared,
    location: {
      latitude: cleanCoordinate(meteo.latitude, 40),
      longitude: cleanCoordinate(meteo.longitude, 116),
      timezone: cleanNumber(meteo.timezone, 8),
      dem: { file: demFile, band },
      demInfo
    },
    time: { ...object(previousShared.time), year: Math.trunc(numeric(meteo.year, 2024)) },
    sky: {
      ...object(previousShared.sky),
      mode: object(previousShared.sky).mode === 'from-time' ? 'from-time' : 'manual',
      zenith: cleanNumber(light.zenith, 30),
      azimuth: cleanNumber(light.azimuth, 135),
      // 2026-12-08 参数统一：直射/漫射 0.8/0.2、天空温度 250 K 取 param-defaults.js（与 project-schema.js、引擎同源）。
      direct: cleanNumber(light.direct, SCENE_FALLBACKS.directFraction),
      diffuse: cleanNumber(light.diffuse, SCENE_FALLBACKS.diffuseFraction),
      skyTemperature: cleanNumber(light.skyTemperature, SKY_TEMPERATURE.default),
      shortwaveIrradiance: cleanNumber(light.shortwaveIrradiance, 0),
      diffuseSplit: skyDiffuseSplit(light),
      diffuseFractionMode: undefined
    },
    atmosphere: { ...object(configuration.atmosphere) },
    observation: {
      ...object(previousShared.observation),
      vza: cleanNumber(sensor.vza, 0),
      vaa: cleanNumber(sensor.vaa, 0)
    },
    output: { ...object(previousShared.output), root: trimPath(configuration.outDir) || 'output' },
    compute: {
      ...object(previousShared.compute),
      cpuThreads: Math.max(1, Math.min(1024, Math.round(numeric(control.cpuThreads, 32)))),
      device: Math.max(0, Math.trunc(numeric(control.gpu, 0))),
      backend: normalizeComputeBackend(control.computeBackend)
    },
    bands: object(previousShared.bands)
  }
}

// 步骤：1) normalizeProject 规范化旧工程；2) sharedFromScene 生成共享层；
//   3) sceneEngineSection 生成 histream 段；4) STREAM 段沿用 previous；最后统一 normalizeUnified。
// 旧 三维场景 工程 -> 统一工程。previous 用于保留另一个引擎的内容（保存时合并）。
export function sceneProjectToUnified(legacy, previous = {}) {
  validateUnifiedVersion(previous)
  const suppliedScene = object(legacy?.configuration?.scene)
  const project = normalizeProject(legacy || {})
  const previousSource = object(previous)
  return normalizeUnified({
    // 旧工程里不认识的顶层键（脚本写入的自定义键等）原样带入统一工程（三维侧打开时它们已由
    // unifiedToSceneProject 带回旧工程，所以以旧工程为准，用户删掉的键不会被上一份工程复活）。
    ...extraKeys(project, TOP_LEVEL_KNOWN),
    format: UNIFIED_FORMAT,
    schemaVersion: UNIFIED_SCHEMA_VERSION,
    name: project.name,
    description: text(previousSource.description),
    createdAt: project.createdAt,
    updatedAt: new Date().toISOString(),
    folders: { ...project.folders, images: text(object(previousSource.folders).images, IMAGE_FOLDER) },
    shared: sharedFromScene(project, previousSource, suppliedScene),
    engines: {
      scene: sceneEngineSection(project),
      stream: object(previousSource.engines).stream
    }
  })
}

// 已有统一工程被 三维场景 侧保存时调用：只更新共享层里 三维场景 拥有的字段和 engines.scene。
export const applySceneToUnified = (unified, legacy) => sceneProjectToUnified(legacy, unified)

// 步骤：1) normalizeUnified 补全；2) 以 engines.scene 为底，把共享层字段写回旧工程对应节：
//   输出根目录 → outDir，DEM → scene，天空 → light，观测角 → sensor.vza/vaa，计算设备 → control，
//   经纬度/年份/时区 → meteo，大气 → atmosphere；3) 交给 normalizeProject 补全旧工程缺省。
// 统一工程 -> 旧 三维场景 工程（交给引擎与现有 GUI 代码的形态）。
export function unifiedToSceneProject(unified) {
  const project = normalizeUnified(unified)
  const shared = project.shared
  const engine = project.engines.scene
  return normalizeProject({
    ...extraKeys(project, TOP_LEVEL_KNOWN),
    format: PROJECT_FORMAT,
    schemaVersion: PROJECT_SCHEMA_VERSION,
    name: project.name,
    mode: engine.mode,
    createdAt: project.createdAt,
    updatedAt: project.updatedAt,
    // folders：除 STREAM 专用的 images 外全部带回（含用户/脚本加的额外目录键）。
    folders: (({ images: _images, ...rest }) => rest)(project.folders),
    configuration: {
      ...extraKeys(engine, SCENE_ENGINE_KNOWN),
      outDir: shared.output.root,
      scene: {
        ...engine.scene,
        demFile: shared.location.dem.file,
        demInfo: shared.location.demInfo ?? null
      },
      // DEFERRED[低] 数据一致性: shared.sky.mode 为 'from-time' 时仍把存储的手动 zenith/azimuth 交给 三维场景，三维场景的太阳位置与 STREAM 按过境时刻计算的不一致且无提示；未修复：按 overpass+经纬度计算太阳角属物理/产品语义，需先确认 from-time 下的预期行为
      light: {
        zenith: shared.sky.zenith,
        azimuth: shared.sky.azimuth,
        direct: shared.sky.direct,
        diffuse: shared.sky.diffuse,
        skyTemperature: shared.sky.skyTemperature,
        shortwaveIrradiance: shared.sky.shortwaveIrradiance ?? 0,
        diffuseSplit: skyDiffuseSplit(shared.sky)
      },
      sensor: { ...engine.sensor, vza: shared.observation.vza, vaa: shared.observation.vaa },
      control: {
        ...engine.control,
        cpuThreads: shared.compute.cpuThreads,
        gpu: shared.compute.device,
        computeBackend: shared.compute.backend
      },
      fluid: engine.fluid,
      objects: engine.objects,
      spectra: engine.spectra,
      canopies: engine.canopies,
      thermals: engine.thermals,
      materials: engine.materials,
      meteo: {
        ...engine.meteo,
        latitude: shared.location.latitude,
        longitude: shared.location.longitude,
        year: shared.time.year,
        timezone: shared.location.timezone
      },
      atmosphere: shared.atmosphere
    }
  })
}

// ---------------------------------------------------------------------------
// STREAM 影像工程（scene）  <->  统一工程
// ---------------------------------------------------------------------------
// STREAM 影像字段（surface.*、view.*）有两种形态：常数 { value } 或栅格文件 { file, band }。
//   hasValue/hasFile 判断是哪一种，fieldValue 读取常数（缺失时取 fallback）。
const hasValue = (field) => {
  const source = object(field)
  return source.value !== undefined && source.value !== null && String(source.value).trim() !== ''
}
// 去掉路径空白和引号后判断是否有栅格文件绑定。
const hasFile = (field) => Boolean(trimPath(object(field).file))
// 提取字段中的常量数值，无有效常量时用调用方提供的缺省值。
const fieldValue = (field, fallback) => (hasValue(field) ? numeric(object(field).value, fallback) : fallback)

// 统一工程里的 STREAM 段：scene 去掉已经提升到共享层的字段。
// 只有常数经纬度、常数观测角和 DEM 文件进共享层；栅格经纬度/观测角和常数高程没有共享层对应字段，留在这一段。
// outputRoot / threads 刻意留在这一段：STREAM 的影像输出根目录（默认在“文档”下）
// 与三维工程的 output/runs 不是同一个概念，线程数 0 也表示“用满全部核心”，
// 合并进共享层会静默改掉三维工程的输出位置与线程数。
// （上方说明的补充）输出的 engines.stream 段：surface 中 DEM 为文件或空时删除（已提升到共享层）、
//   经纬度非栅格文件时删除；view 只保留栅格文件形态的 vza/vaa。
export function streamSceneToEngine(scene) {
  const source = normalizeStreamScene(scene)
  const surface = { ...source.surface }
  if (!hasValue(surface.dem) || hasFile(surface.dem)) delete surface.dem
  if (!hasFile(surface.latitude)) delete surface.latitude
  if (!hasFile(surface.longitude)) delete surface.longitude
  // 2026-12-15：view 里 vza/vaa 以外的键也原样保留（只有常数 vza/vaa 提升到共享层）。
  const { vza: _vza, vaa: _vaa, ...viewRest } = object(source.view)
  const view = clone(viewRest)
  for (const key of ['vza', 'vaa']) if (hasFile(source.view[key])) view[key] = clone(source.view[key])
  // 2026-12-15：由白名单改为“未知字段原样保留”：atmosphere、microwave、radar、classTable、skyLongwave 等
  //   以及今后新增的像元场景字段都随 engines.stream 往返；只去掉已提升到共享层的过境时刻、显示时区，
  //   以及运行时附带的 projectPath。像元段 atmosphere（stream-image-config 的大气，取值范围与三维不同）
  //   存在 engines.stream.atmosphere，不写入 shared.atmosphere（那是三维 configuration.atmosphere），两者互不覆盖。
  const { overpass: _overpass, displayTimezone: _timezone, projectPath: _projectPath, ...rest } = source
  return {
    ...clone(rest),
    enabled: true,
    name: source.name,
    outputRoot: source.outputRoot,
    threads: source.threads,
    surface,
    view,
    locationSource: source.locationSource,
    region: source.region,
    optical: source.optical,
    thermal: source.thermal,
    temperature: source.temperature,
    // 2026-12-01：反演与同化设置属于 STREAM 段，此前这里漏带，统一工程一经接通就会把它们丢掉。
    // The retrieval / assimilation settings belong to the STREAM section; they used to be dropped here.
    ...(source.inversion !== undefined ? { inversion: clone(source.inversion) } : {}),
    ...(source.assimilation !== undefined ? { assimilation: clone(source.assimilation) } : {})
  }
}

// 作用：规范化 STREAM 影像工程（scene）：补全缺省，波段数组深拷贝；
//   兼容旧字段 temperature.componentsPackage.file，迁移为 temperature.components.file。
export function normalizeStreamScene(value = {}) {
  const scene = object(value)
  const base = defaultStreamScene({ name: text(scene.name, 'image01') })
  const temperature = object(scene.temperature)
  const { componentsPackage: legacyComponentsPackage, ...temperatureRest } = temperature
  const components = { ...base.temperature.components, ...object(temperature.components) }
  const componentsPackage = object(legacyComponentsPackage)
  if (trimPath(componentsPackage.file)) components.file = trimPath(componentsPackage.file)
  return {
    ...base,
    ...scene,
    name: text(scene.name, base.name),
    surface: { ...base.surface, ...object(scene.surface) },
    view: { ...base.view, ...object(scene.view) },
    region: { ...base.region, ...object(scene.region) },
    optical: { ...base.optical, ...object(scene.optical), bands: clone(array(object(scene.optical).bands ?? base.optical.bands)) },
    thermal: { ...base.thermal, ...object(scene.thermal), bands: clone(array(object(scene.thermal).bands ?? base.thermal.bands)) },
    temperature: {
      ...base.temperature,
      ...temperatureRest,
      components,
      era5: { ...base.temperature.era5, ...object(temperature.era5) },
      soilMoisture: { ...base.temperature.soilMoisture, ...object(temperature.soilMoisture) }
    }
  }
}

// 作用：由 STREAM scene 生成统一工程的 shared 层；previous 提供 STREAM 没有对应字段的共享内容。
// 说明：只有 DEM 文件、常数经纬度、常数观测角、过境时刻和显示时区进入共享层；
//   DEM 文件变化时清空 demInfo（三维侧重新读取）。
function sharedFromStream(scene, previous, suppliedDem) {
  const previousShared = object(previous.shared)
  const previousLocation = object(previousShared.location)
  const previousDem = object(previousLocation.dem)
  const demField = object(suppliedDem)
  const latitude = object(scene.surface.latitude)
  const longitude = object(scene.surface.longitude)
  const dem = suppliedDem === undefined || hasValue(demField) ? previousDem
    : { file: trimPath(demField.file), band: Math.max(0, Math.trunc(numeric(demField.band, 0))) }
  const demUnchanged = trimPath(dem.file) === trimPath(previousDem.file) && numeric(dem.band, 0) === numeric(previousDem.band, 0)
  return {
    ...previousShared,
    location: {
      // 只有常数经纬度能进共享层；栅格逐像元经纬度留在 engines.stream.surface。
      latitude: hasValue(latitude) ? cleanNumber(latitude.value, 40) : cleanNumber(previousLocation.latitude, 40),
      longitude: hasValue(longitude) ? cleanNumber(longitude.value, 116) : cleanNumber(previousLocation.longitude, 116),
      // DEFERRED[中] 数据一致性: scene 已经过 normalizeStreamScene，默认值 displayTimezone=8、overpass=今天 03:00Z、view.vza/vaa={value:0} 总是存在，因此这里与下方 overpass、observation 的 previous 回退分支永远不会生效；旧 STREAM 工程缺这些字段时，会用 8 / 今天 / 0° 覆盖统一工程中 三维场景 侧设置的时区和观测角；未修复：是否用默认值覆盖既有共享值属产品决策，需原始 legacyScene 字段存在性判断
      timezone: cleanNumber(scene.displayTimezone, numeric(previousLocation.timezone, 8)),
      dem,
      // demInfo 是三维侧对旧 DEM 的解析结果；换了文件就清空，三维侧打开时会重新读取。
      demInfo: demUnchanged ? previousLocation.demInfo ?? null : null
    },
    time: {
      ...object(previousShared.time),
      overpass: text(scene.overpass, object(previousShared.time).overpass || '')
    },
    sky: object(previousShared.sky),
    // 2026-12-15：shared.atmosphere 是三维 configuration.atmosphere；像元场景的 scene.atmosphere 字段含义/范围不同，
    //   存在 engines.stream.atmosphere（见 streamSceneToEngine），这里刻意不用它覆盖三维大气。
    atmosphere: object(previousShared.atmosphere),
    observation: {
      ...object(previousShared.observation),
      vza: cleanNumber(fieldValue(scene.view.vza, numeric(object(previousShared.observation).vza, 0)), 0),
      vaa: cleanNumber(fieldValue(scene.view.vaa, numeric(object(previousShared.observation).vaa, 0)), 0)
    },
    output: object(previousShared.output),
    compute: object(previousShared.compute),
    bands: object(previousShared.bands)
  }
}

// 旧 STREAM 影像工程（scene）-> 统一工程。previous 用于保留 三维场景 侧内容。
export function streamProjectToUnified(legacyScene, previous = {}) {
  validateUnifiedVersion(previous)
  const scene = normalizeStreamScene(legacyScene)
  const previousSource = object(previous)
  const project = normalizeUnified({
    format: UNIFIED_FORMAT,
    schemaVersion: UNIFIED_SCHEMA_VERSION,
    name: text(previousSource.name, scene.name),
    description: text(previousSource.description),
    createdAt: text(previousSource.createdAt, new Date().toISOString()),
    updatedAt: new Date().toISOString(),
    folders: object(previousSource.folders),
    shared: sharedFromStream(scene, previousSource, legacyScene?.surface?.dem),
    engines: {
      scene: object(previousSource.engines).scene ?? object(previousSource.engines).histream,
      stream: streamSceneToEngine(scene)
    }
  })
  // 共享层里 STREAM 拥有的字段回写到 scene 侧（surface.dem / 经纬度 / view / outputRoot / threads）
  return project
}

// 以现有统一工程为基底合入影像编辑结果，保留另一工作台的数据。
export const applyStreamToUnified = (unified, legacyScene) => streamProjectToUnified(legacyScene, unified)

// 步骤：1) 规范化统一工程；2) 共享层的 DEM、经纬度、观测角、过境时刻、时区写回 scene；
//   3) 引擎段里已有栅格文件的字段优先于共享层常数；4) normalizeStreamScene 补全。
// 统一工程 -> 旧 STREAM 影像工程（scene），交给 buildEngineConfig 与 STREAM 工作台。
export function unifiedToStreamScene(unified) {
  const project = normalizeUnified(unified)
  const shared = project.shared
  const engine = project.engines.stream
  const sharedDem = shared.location.dem.file ? { file: shared.location.dem.file, ...(shared.location.dem.band ? { band: shared.location.dem.band } : {}) } : {}
  // 规范化栅格路径与波段，缺省波段0不显式写出。
  const rasterField = (field) => {
    const next = { ...field, file: trimPath(field.file) }
    const band = numeric(field.band, 0)
    if (band) next.band = band
    else delete next.band
    return next
  }
  // 引擎段中该字段是栅格文件时沿用栅格（去掉 band = 0），否则退回共享层的常数值。
  const surfaceField = (field, sharedValue) => (hasFile(field) ? rasterField(field) : sharedValue)
  const scene = normalizeStreamScene({
    ...engine,
    name: engine.name || project.name,
    outputRoot: engine.outputRoot,
    overpass: shared.time.overpass,
    displayTimezone: shared.location.timezone,
    threads: engine.threads,
    surface: {
      ...engine.surface,
      // 常数高程只存在 engines.stream 里，优先于共享 DEM 文件。
      dem: hasValue(engine.surface.dem) ? { value: numeric(engine.surface.dem.value, 0) } : sharedDem,
      latitude: surfaceField(object(engine.surface.latitude), { value: shared.location.latitude }),
      longitude: surfaceField(object(engine.surface.longitude), { value: shared.location.longitude })
    },
    locationSource: engine.locationSource,
    // 2026-12-15：engines.stream.view 中 vza/vaa 以外的键原样恢复（与 streamSceneToEngine 对称）。
    view: {
      ...object(engine.view),
      vza: surfaceField(object(engine.view.vza), { value: shared.observation.vza }),
      vaa: surfaceField(object(engine.view.vaa), { value: shared.observation.vaa })
    },
    optical: engine.optical,
    thermal: engine.thermal,
    temperature: engine.temperature
  })
  return scene
}

// ---------------------------------------------------------------------------
// 便捷入口
// ---------------------------------------------------------------------------
// 作用：新建统一工程；options.scene === false 关闭三维引擎段，options.stream 为真时启用 STREAM 段。
export function createUnifiedProject(options = {}) {
  const scene = (options.scene ?? options.histream) === false ? { enabled: false } : {}
  const stream = options.stream ? { enabled: true, name: text(options.name, 'image01') } : { enabled: false }
  return normalizeUnified({
    format: UNIFIED_FORMAT,
    schemaVersion: UNIFIED_SCHEMA_VERSION,
    name: text(options.name, '未命名工程'),
    createdAt: options.createdAt,
    engines: { scene, stream }
  })
}

// 作用：规范化后序列化为 2 空格缩进、末尾换行的 JSON 文本。
export function stringifyUnifiedProject(value) {
  return `${JSON.stringify(normalizeUnified(value), null, 2)}\n`
}

// 作用：解析统一工程 JSON 文本；非 JSON 或缺少 format: stream-studio-project 时抛错。
export function parseUnifiedProject(content) {
  let value
  try {
    value = JSON.parse(String(content || ''))
  } catch (error) {
    throw new Error(`project.json 格式错误：${error.message}`)
  }
  if (!isUnifiedProject(value)) throw new Error('不是 Stream Studio 统一工程（缺少 format: stream-studio-project）')
  return normalizeUnified(value)
}

// Compatibility exports for tools using the previous helper names.
export { sceneProjectToUnified as histreamProjectToUnified, applySceneToUnified as applyHistreamToUnified, unifiedToSceneProject as unifiedToHistreamProject }
