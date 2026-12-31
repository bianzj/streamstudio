// ==========================================================================
// 文件：tools/regression/run.mjs
// 功能：StreamStudio 的最小回归入口（2026-12-10 恢复；tools/regression 曾在 2026-12-06 精简中删除）。
//   1. 静态检查：所有 JS/MJS 语法；服务端 import 的前端共享模块必须在 electron-builder.yml 的 files 里；
//      files 里列出的文件必须存在。
//   2. 动态算例：内置工程真实跑引擎（001 crop eVoxelEB 及其 Hapke 变体、003 urban_block eVoxelRT、005 MODIS EB、
//      001 crop 换成 FacetRT、001 玉米 FacetEB），
//      与 tools/regression/baseline.json 比较退出码、产品文件与 scene_summary 的计数/温度。
// 用法：
//   node tools/regression/run.mjs                 # 全部检查并与基线比较
//   node tools/regression/run.mjs --update-baseline   # 跑完写新基线（改动是预期的才用）
//   node tools/regression/run.mjs --static-only   # 只做静态检查（不跑引擎）
//   node tools/regression/run.mjs --cases crop,urban
//   node tools/regression/run.mjs --facet-checks  # 仅面元双后端、故障恢复与敏感度，需要支持 FP64 的 GPU，不写基线
//   npm test                                      # 同 node tools/regression/run.mjs
// 约定：
//   - 引擎取 models/bin_x64/Release/stream-engine.exe（npm run build:engine 的产物）；缺失时直接报错。
//   - 算例输出写到 .test/regression/<case>/（.test/ 已被 .gitignore 忽略），不污染 tests/ 与用户工程。
//   - 基线只记录"能跑出什么"：退出码、产品文件名与字节数、scene_summary 的 counts/temperature。
//     数值变化（如物理公式调整）会让比较失败，这是有意的；确认变化合理后用 --update-baseline 更新。
//   - 不动 git、不构建、不打包；引擎与着色器需已构建。
// ==========================================================================

import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'

import { createMaterialPresets, normalizeProject } from '../../src/renderer/src/project-schema.js'
import { createProjectStore } from '../../server/stream/config.mjs'
import { normalizeSolverMode } from '../../server/engine-project.mjs'
import { prepareRuntimeSceneProject } from '../runtime-scene.mjs'
import { readFloatTiff } from './tiff.mjs'
import { runUnitChecks } from './unit-checks.mjs'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..')
const engineArg = (() => {
  for (const arg of process.argv.slice(2)) if (arg.startsWith('--engine=')) return arg.slice('--engine='.length)
  return ''
})()
const ENGINE = engineArg ? resolve(engineArg) : join(ROOT, 'models', 'bin_x64', 'Release', 'stream-engine.exe')
const BASELINE_FILE = join(ROOT, 'tools', 'regression', 'baseline.json')
const WORK_ROOT = join(ROOT, '.test', 'regression')
const CASE_TIMEOUT_MS = 30 * 60 * 1000

// 算例：覆盖体元能量平衡（GPU，Hapke 关）、体元辐射传输（GPU）、像元能量平衡（CPU+Vulkan），
// 以及一个把背景土壤改成 Hapke 的体元能量平衡变体（GPU 的 Hapke 方向发射率路径）。
const PIXELRT_OPTICAL = Object.freeze({ enabled: true, bands: [
  { name: 'red', center: 655, fwhm: 30 }, { name: 'nir', center: 865, fwhm: 30 },
  { name: 'swir1', center: 1610, fwhm: 80 }, { name: 'swir2', center: 2200, fwhm: 180 }] })
// 将像元回归场景改为垄行冠层。
const PIXELRT_ROWS = (config) => {
  config.surface.canopyStructure = { type: 'row', classes: Array.from({ length: 17 }, (_, i) => i + 1), width: 0.5, blank: 0.5, height: 1, azimuth: 30 }
  config.surface.terrain = { mode: 'facet' }
}
// 为城市地类指定建筑和街道参数。
const PIXELRT_URBAN = (config) => {
  config.surface.urban = { classes: [13], length: 20, width: 15, height: 18, density: 0.0012, azimuth: 20 }
}
const URBAN_SNOW = config => {
  PIXELRT_URBAN(config)
  config.classTable = { entries: [{ code: 13, ground: { surface: 'snow' } }] }
  config.temperature.energy.iceMelt = true
}
// 使用统计锥群地形覆盖原影像配置。
const PIXELRT_CONES = (config) => {
  config.surface.terrain = { mode: 'cones', height: 20, radius: 10, density: 0.001 }
  config.surface.canopyStructure = { type: 'crown', classes: Array.from({ length: 17 }, (_, i) => i + 1), density: 0.02, radius: 3, halfHeight: 3, baseHeight: 3 }
}
const PIXELRT_HYPER = Object.freeze({ enabled: true, bands: Array.from({ length: 40 }, (_, i) =>
  ({ name: `h${String(i + 1).padStart(2, '0')}`, center: 405 + 52.8 * i, fwhm: 20 })) })
// CPU 和 GPU 变体共用相同的多光谱输入，确保只比较后端差异。
const useOpticalBands = (scene) => { scene.optical = PIXELRT_OPTICAL }
// 大气顶对照使用同一套高光谱波段。
const useHyperBands = (scene) => { scene.optical = PIXELRT_HYPER }
// 开启大气传输以验证顶层辐射输出。
const PIXELRT_TOA = (config) => {
  config.atmosphere = { enabled: true, model: 'midlatitude-summer', aerosol: 'rural', waterVapor: 2.0, visibility: 23.0, sensorAltitude: 705000 }
}
// 2026-12-15：逐体元土壤水柱：把 001 的 water.json 写进工程键 configuration.scene.soilWater（不走环境变量），
// 只算节点 12–19（含 13 降雨、16/17 灌溉），单视角。
const SOIL_WATER = (project) => {
  const water = JSON.parse(readFileSync(join(ROOT, 'tests/001-maize/crop_gpp_npp/water.json'), 'utf8').replace(/^\uFEFF/, ''))
  delete water.description
  project.configuration.scene.soilWater = water
  Object.assign(project.configuration.meteo, { start: 12, end: 20 })
}
// 2026-12-15：土壤水方法选项的自检算例（不进基线）。
// 平地 lateralFlow = none：与 crop-water（缺省 routing，平地汇流为 0）的水量诊断数值与逐柱产品栅格逐位相同。
const SOIL_WATER_NONE = (project) => {
  SOIL_WATER(project)
  project.configuration.scene.soilWater.lateralFlow = 'none'
}
// 地形 + 土壤水：004 山地（DEM、16 株松树、LBM 流场，节点 20–23），GPU。terrain = true 保留工程的地形经验场
// （terrainEnvironment.soilEnabled 给表层初值）；false 时关掉经验场、全场统一偏湿初值（高于田间持水量，便于看壤中流）。
// 节点 20、21 各降雨 12 / 8 mm（超过 30 min 入渗上限 100 mm/d × 1800 s ≈ 2.1 mm，产生超渗径流）。
const MOUNTAIN_WATER = (lateralFlow, terrain) => (project) => {
  const scene = project.configuration.scene
  scene.soilWater = {
    thicknessM: [0.1, 0.9, 2.0], rootDepthM: 1.0, wiltingPoint: 0.10, fieldCapacity: 0.32, saturation: 0.45,
    initialTheta: terrain ? [0.30, 0.36, 0.38] : [0.40, 0.40, 0.40],
    inputs: [{ node: 20, rainMm: 12 }, { node: 21, rainMm: 8 }],
    lateralFlow
  }
  if (!terrain) scene.terrainEnvironment.soilEnabled = false
  Object.assign(project.configuration.meteo, { start: 20, end: 24 })
}
// 毫米波 + 土壤水：001 玉米 VoxelEB 开一个小的车载毫米波（2 帧、粗射线），节点 12–13（含 13 降雨）。
const SOIL_WATER_MMWAVE = (project) => {
  SOIL_WATER(project)
  Object.assign(project.configuration.meteo, { start: 12, end: 14 })
  project.configuration.mmwave = {
    enabled: true, platform: 'vehicle', frequencyGHz: 77, bandwidthGHz: 1, polarization: 'VV', maxRangeM: 30,
    fovAzimuthDeg: 30, fovElevationDeg: 10, azimuthResolutionDeg: 3, elevationResolutionDeg: 5, raySpacingDeg: 0.5,
    path: [[1, 10], [10, 10]], heightM: 1.5, tiltDeg: -15, speedMs: 10, frameRateHz: 2, maxFrames: 2
  }
}
// 2026-12-15（第三批）：积水 / Green–Ampt / 湿叶的方法选项全取原行为（逐位复现上一批结果的对照）。
// 2026-12-15（第四批）：再加地表漫流 instant 与层间下渗 capped（第四批的两个新选项也取原方法）。
const LEGACY_WATER = { infiltration: 'constant', ponding: 'none', wetCanopy: 'none', overlandFlow: 'instant', percolation: 'capped' }
// 第三批缺省（瞬时汇流 + 上限下渗）：与第三批的 mountain-storm-gpu 逐位相同的对照。
const INSTANT_WATER = { overlandFlow: 'instant', percolation: 'capped' }
// 基于水循环配置构造旧字段兼容用例。
const SOIL_WATER_LEGACY = (project) => {
  SOIL_WATER(project)
  Object.assign(project.configuration.scene.soilWater, LEGACY_WATER)
}
// 湿叶对照：001 玉米 wetCanopy = none（与缺省 deardorff 的 crop-water / crop-water-gpu 比较雨后冠层温度与湿叶蒸发）。
const SOIL_WATER_DRY_LEAF = (project) => {
  SOIL_WATER(project)
  project.configuration.scene.soilWater.wetCanopy = 'none'
}
// 山地暴雨：004 山地，GPU，节点 18–31（09:00–16:00，14 个节点），节点 19、20 各降雨 15 mm，之后雨停 11 个节点。
// 统一初值（关掉地形经验场，低于田间持水量），坡脚—坡顶差只来自本次降雨的再分配。options 覆盖缺省方法选项。
// 2026-12-15（第四批）：end 可给（退水算例 mountain-recession 用到 004 气象的最后一个节点 47）。
const MOUNTAIN_STORM = (options = {}, end = 32) => (project) => {
  const scene = project.configuration.scene
  scene.soilWater = {
    thicknessM: [0.1, 0.9, 2.0], rootDepthM: 1.0, wiltingPoint: 0.10, fieldCapacity: 0.32, saturation: 0.45,
    initialTheta: [0.22, 0.26, 0.28],
    inputs: [{ node: 19, rainMm: 15 }, { node: 20, rainMm: 15 }],
    ...options
  }
  scene.terrainEnvironment.soilEnabled = false
  Object.assign(project.configuration.meteo, { start: 18, end })
}
// 2026-12-15：三维栅格参数（configuration.scene.soilMoisture / lai / vegetationHeight，surface_raster.h）的自检算例，不进基线。
//   001 crop（20 m、0.5 m 体元 → 40 × 40 地面列），测试栅格由本脚本写在 .test/regression/<算例>/inputs（无地理参考、
//   与列网格同尺寸，俯视北上：影像列 = x，影像第 0 行 = 最大 z）。
//   soil：裸土，左半（x < 10 m）θ = 0.35、右半 0.12，一个 nodata 像元（回落到材质 0.25）；两个波段 + times（节点 22 与 24，
//     第 2 波段各值 +0.02），走时间插值路径；节点 22–24（11:20–12:20）。
//   lai：覆盖全场的 2 m 草层（湍流植被立方体），LAI 沿 x 从 0 到 4 线性渐变，冠层高 1 m（常数）。
const RASTER_NX = 40, RASTER_NZ = 40
// 写出已知数值的浮点测试栅格，供引擎读入。
function writeFloatTiff(path, width, height, bands, noData = null) {
  // 最小 float32 GeoTIFF：无压缩、按波段（PlanarConfiguration 2）每波段一个条带、无地理参考；noData 写 GDAL_NODATA 标签。
  const n = bands.length
  const entries = []
  // 将短整型标签数组按小端序编码。
  const shorts = (tag, values) => { const b = Buffer.alloc(2 * values.length); values.forEach((x, i) => b.writeUInt16LE(x, 2 * i)); entries.push([tag, 3, values.length, b]) }
  // 将长整型标签数组按小端序编码。
  const longs = (tag, values) => { const b = Buffer.alloc(4 * values.length); values.forEach((x, i) => b.writeUInt32LE(x, 4 * i)); entries.push([tag, 4, values.length, b]) }
  const ifdSize = 2 + (noData === null ? 12 : 13) * 12 + 4
  // 计算不能内联在目录项中的额外字节数。
  const extraSize = (values, size) => (values * size > 4 ? values * size + ((values * size) % 2) : 0)
  const ascii = noData === null ? null : Buffer.from(`${noData}\0`, 'ascii')
  const extras = extraSize(n, 2) * 2 + extraSize(n, 4) * 2 + (ascii ? extraSize(ascii.length, 1) : 0)
  const dataStart = 8 + ifdSize + extras + 16
  const plane = width * height * 4
  longs(256, [width]); longs(257, [height]); shorts(258, Array(n).fill(32)); shorts(259, [1]); shorts(262, [1])
  longs(273, bands.map((_, i) => dataStart + i * plane)); shorts(277, [n]); longs(278, [height])
  longs(279, Array(n).fill(plane)); shorts(284, [2]); shorts(339, Array(n).fill(3))
  if (ascii) entries.push([42113, 2, ascii.length, ascii])
  const out = Buffer.alloc(dataStart + n * plane)
  out.write('II', 0, 'ascii'); out.writeUInt16LE(42, 2); out.writeUInt32LE(8, 4)
  out.writeUInt16LE(entries.length, 8)
  let extra = 8 + ifdSize
  entries.forEach(([tag, type, count, value], i) => {
    const at = 10 + i * 12
    out.writeUInt16LE(tag, at); out.writeUInt16LE(type, at + 2); out.writeUInt32LE(count, at + 4)
    if (value.length <= 4) value.copy(out, at + 8)
    else { out.writeUInt32LE(extra, at + 8); value.copy(out, extra); extra += value.length + (value.length % 2) }
  })
  out.writeUInt32LE(0, 10 + entries.length * 12)
  bands.forEach((band, b) => { for (let i = 0; i < width * height; i += 1) out.writeFloatLE(band[i], dataStart + b * plane + 4 * i) })
  writeFileSync(path, out)
}
// 从玉米案例气象表提取阶段时间。
const meteoTimes = () => readFileSync(join(ROOT, 'tests/001-maize/crop_gpp_npp/meteorology/meteo_crop_48.txt'), 'utf8')
  .split(/\r?\n/).slice(1).map((line) => Number(line.trim().split(/\s+/)[0])).filter(Number.isFinite)
// 在本次回归工作目录准备栅格输入。
const rasterInputs = (name) => { const dir = join(WORK_ROOT, name, 'inputs'); mkdirSync(dir, { recursive: true }); return dir.replaceAll('\\', '/') }
// 为栅格用例设置公共传感器和气象节点区间。
const RASTER_BASE = (project, start = 22, end = 25) => {
  const { sensor, meteo, control } = project.configuration
  Object.assign(sensor, { bands: '668 842 10500', x: 64, y: 64, vza: 0, vaa: 0, principalPlane: false, hemisphere: false, image: true,
    temperature: true, process: false, radiationProcess: false, energyProcess: false })
  Object.assign(meteo, { start, end })
  Object.assign(control, { samples: 4 })
}
// 用左右两个不同含水量构造可识别的空间对比。
const RASTER_SOIL_VALUE = (column) => (column < RASTER_NX / 2 ? 0.35 : 0.12)
const RASTER_NODATA_PIXEL = 5 * RASTER_NX + 30
// 将分区土壤水分栅格注入指定测试工程。
const RASTER_SOIL = (name) => (project) => {
  RASTER_BASE(project)
  project.configuration.objects = { count: 0, names: [], items: [] }
  const times = meteoTimes()
  const first = new Float32Array(RASTER_NX * RASTER_NZ), second = new Float32Array(RASTER_NX * RASTER_NZ)
  for (let i = 0; i < first.length; i += 1) { first[i] = RASTER_SOIL_VALUE(i % RASTER_NX); second[i] = first[i] + 0.02 }
  first[RASTER_NODATA_PIXEL] = second[RASTER_NODATA_PIXEL] = -9999
  const file = `${rasterInputs(name)}/soil_moisture.tif`
  writeFloatTiff(file, RASTER_NX, RASTER_NZ, [first, second], -9999)
  project.configuration.scene.soilMoisture = { source: 'raster', file, band: 1, times: [times[22], times[24]] }
}
// 让 LAI 沿列方向从零线性增至四。
const RASTER_LAI_VALUE = (column) => 4 * column / (RASTER_NX - 1)
// 为指定用例注入 LAI 梯度栅格。
const RASTER_LAI = (name) => (project) => {
  RASTER_BASE(project, 24, 26)
  project.configuration.control.shortwaveScatteringOrders = 3  // 近红外多次散射（1 阶时高 LAI 的近红外被截断而偏低）
  const dir = rasterInputs(name)
  const positions = `${dir}/grass_position.txt`
  writeFileSync(positions, '0 0 0 1 0\n')
  project.configuration.objects = { count: 1, names: ['grass layer'], items: [{ name: 'grass layer', type: 'Vegetation',
    materialName: 'leaf_c3', canopyName: 'canopy_default', spectralName: 'green_leaf', thermalName: 'vegetation_temperature',
    fileName: '', positionFile: positions, shape: 'cube', dimensions: [20, 2, 20], instanceCount: 1 }] }
  const lai = new Float32Array(RASTER_NX * RASTER_NZ)
  for (let i = 0; i < lai.length; i += 1) lai[i] = RASTER_LAI_VALUE(i % RASTER_NX)
  const file = `${dir}/lai.tif`
  writeFloatTiff(file, RASTER_NX, RASTER_NZ, [lai])
  Object.assign(project.configuration.scene, { lai: { source: 'raster', file }, vegetationHeight: { source: 'constant', value: 1 } })
}
const CASES = Object.freeze([
  { name: 'crop', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelEB' },
  {
    name: 'crop-hapke',
    project: 'tests/001-maize/crop_gpp_npp/project.json',
    kind: 'scene',
    mode: 'eVoxelEB',
    // 2026-12-10：内置算例把背景土壤写成 constant；这里改成 Hapke（不写 angularEffectStrength，
    // 用缺省 1.0），覆盖 GPU 与 CPU 统一后的方向发射率路径。
    override: (project) => {
      const background = project.configuration.scene.background
      background.soilEmissivityModel = 'hapke'
      delete background.heterogeneityEnabled
      delete background.angularEffectStrength
    }
  },
  { name: 'urban', project: 'tests/003-urban/urban_block/project.json', kind: 'scene', mode: 'eVoxelRT' },
  { name: 'modis', project: 'tests/005-modis-beijing-eb/project.json', kind: 'image' },
  ...['cpu', 'gpu'].map(backend => ({ name: `modis-urban-snow-${backend}`, backend, kind: 'image',
    project: 'tests/005-modis-beijing-eb/project.json', config: URBAN_SNOW, urbanSnow: true,
    env: backend === 'gpu' ? { STREAM_PIXELEB_VALIDATE: '1' } : {} })),
  { name: 'modis-urban-snow-off', backend: 'cpu', kind: 'image', project: 'tests/005-modis-beijing-eb/project.json',
    config(c) { URBAN_SNOW(c); c.temperature.energy.iceMelt = false }, urbanSnow: true, meltOff: true },
  // 2026-12-11 面元引擎（成像迁入引擎前补的基线；迁移后产品里会多出引擎写的 TIFF）。
  {
    name: 'facetrt',
    project: 'tests/001-maize/crop_gpp_npp/project.json',
    kind: 'scene',
    mode: 'eFacetRT',
    forceMode: true,
    // 固定面元 RT 的四个波段、相机与土壤发射率模型。
    override: (project) => {
      Object.assign(project.configuration.sensor, { bands: '560 842 3800 10500', x: 128, y: 128, vza: 30, vaa: 90,
        principalPlane: false, hemisphere: false, temperature: false, process: false, radiationProcess: false, energyProcess: false })
      project.configuration.scene.background.soilEmissivityModel = 'constant'
    }
  },
  {
    name: 'faceteb',
    project: 'tests/001-maize/maize_faceteb/project.json',
    kind: 'scene',
    mode: 'eFacetEB',
    // 用相同四个波段检查面元 EB，限制气象节点范围。
    override: (project) => {
      Object.assign(project.configuration.sensor, { bands: '560 842 3800 10500', x: 128, y: 64, vza: 30, vaa: 90,
        principalPlane: false, hemisphere: false, temperature: false, process: false, radiationProcess: false, energyProcess: false })
      Object.assign(project.configuration.meteo, { start: 12, end: 15 })
    }
  },
  // 2026-12-11 像元引擎完整 GPU 版本：PixelRT（007 北京 MODIS B31 斜视 40°，加 4 个光学波段），CPU 与 GPU 各一个。
  // pixelrt-gpu 不与自己的基线逐字节比（float 结果随 GPU 型号变化），而是与同一次运行里的 pixelrt（CPU）逐像元比较：
  // counts 必须相同、NaN 掩膜相同，亮温 / 表面温度差 ≤ 2e-3 K，反射率差 ≤ 5e-5 + 1e-4·ρ（见 crossBackend）。
  { name: 'pixelrt', project: 'tests/007-beijing-multisensor/variants/angles_modis_b31_vza40_fwd.json', kind: 'image',
    backend: 'cpu', scene: useOpticalBands },
  { name: 'pixelrt-gpu', project: 'tests/007-beijing-multisensor/variants/angles_modis_b31_vza40_fwd.json', kind: 'image',
    backend: 'gpu', scene: useOpticalBands, crossBackend: 'pixelrt' },
  // 故障注入（方案步 8）：GPU 成像第 1 次 render 抛出 → 本分块及其后改用 CPU 并写 warning；结果须与 CPU 算例 pixelrt 逐像元相同。
  { name: 'pixelrt-gpu-fault', project: 'tests/007-beijing-multisensor/variants/angles_modis_b31_vza40_fwd.json', kind: 'image',
    backend: 'gpu', scene: useOpticalBands, crossBackend: 'pixelrt',
    env: { STREAM_ENGINE_PIXEL_GPU_FAIL: '1' }, fault: 'GPU 成像故障注入：已改用 CPU 并标注，结果与 CPU 一致',
    expectLog: [/GPU 成像在运行中失败/, /"gpuFallback"/] },
  // 垄行冠层 + DEM 面元（结构化闭合与坡面局地坐标的 GPU 路径）。float 下垄行条带情形的分段边界可让个别像元差到 ~4e-3 K，容差 1e-2 K。
  { name: 'pixelrt-rows', project: 'tests/007-beijing-multisensor/variants/angles_modis_b31_vza40_fwd.json', kind: 'image',
    backend: 'cpu', scene: useOpticalBands, config: PIXELRT_ROWS },
  { name: 'pixelrt-rows-gpu', project: 'tests/007-beijing-multisensor/variants/angles_modis_b31_vza40_fwd.json', kind: 'image',
    backend: 'gpu', scene: useOpticalBands, config: PIXELRT_ROWS, crossBackend: 'pixelrt-rows',
    thermalTolerance: 1e-2 },
  // 城市地类（建筑 + 街道植被，8 组分）的 GPU 路径。
  { name: 'pixelrt-urban', project: 'tests/007-beijing-multisensor/variants/angles_modis_b31_vza40_fwd.json', kind: 'image',
    backend: 'cpu', scene: useOpticalBands, config: PIXELRT_URBAN },
  { name: 'pixelrt-urban-gpu', project: 'tests/007-beijing-multisensor/variants/angles_modis_b31_vza40_fwd.json', kind: 'image',
    backend: 'gpu', scene: useOpticalBands, config: PIXELRT_URBAN, crossBackend: 'pixelrt-urban' },
  // 统计锥复合地形 + 树冠（锥群直接项、地形交换与结构化冠层的 GPU 路径）。
  { name: 'pixelrt-cones', project: 'tests/007-beijing-multisensor/variants/angles_modis_b31_vza40_fwd.json', kind: 'image',
    backend: 'cpu', scene: useOpticalBands, config: PIXELRT_CONES },
  { name: 'pixelrt-cones-gpu', project: 'tests/007-beijing-multisensor/variants/angles_modis_b31_vza40_fwd.json', kind: 'image',
    backend: 'gpu', scene: useOpticalBands, config: PIXELRT_CONES, crossBackend: 'pixelrt-cones',
    thermalTolerance: 1e-2 },
  // 2026-12-12 像元 EB 的 GPU 版本（单精度）：能量平衡与成像都在 GPU 上，与同次运行的 CPU 算例 modis 按统计判据比较
  // （见 crossBackendProblems 的 energyBalance 分支：float 与 double 在长尾像元上可能收敛到不同的根，不比逐像元最大差）。
  // 同时开影子校验（STREAM_PIXELEB_VALIDATE=1：每个时次抽样，同一输入在 CPU 上用 double 单源核重解对照），日志须给出全部时次的统计。
  { name: 'modis-gpu', project: 'tests/005-modis-beijing-eb/project.json', kind: 'image', backend: 'gpu', crossBackend: 'modis',
    energyBalance: true, env: { STREAM_PIXELEB_VALIDATE: '1' }, expectLog: [/影子校验（单节点，全部时次）/, /"energyBalanceGpuValidation"/] },
  // 故障注入（方案步 8）：能量平衡的 GPU 第 2 个时次抛出 → 整次改用 CPU 重算并写 warning；结果须与 CPU 算例 modis 相同。
  { name: 'modis-gpu-fault', project: 'tests/005-modis-beijing-eb/project.json', kind: 'image', backend: 'gpu', crossBackend: 'modis',
    env: { STREAM_ENGINE_PIXEL_EB_GPU_FAIL: '2' }, fault: '能量平衡 GPU 故障注入：已整次回退 CPU 并标注，结果与 CPU 一致',
    expectLog: [/"energyBalance":"cpu"/, /"energyBalanceGpuFallback"/, /整次改用 CPU 重算/] },
  // 城市 8 组分能量平衡与统计锥 + 树冠（长波 4×5 线性算子）的 EB：CPU 进基线，GPU 与之按统计判据比较。
  { name: 'modis-urban', project: 'tests/005-modis-beijing-eb/project.json', kind: 'image', config: PIXELRT_URBAN },
  { name: 'modis-urban-gpu', project: 'tests/005-modis-beijing-eb/project.json', kind: 'image', backend: 'gpu', config: PIXELRT_URBAN,
    crossBackend: 'modis-urban', energyBalance: true },
  { name: 'modis-cones', project: 'tests/005-modis-beijing-eb/project.json', kind: 'image', config: PIXELRT_CONES },
  { name: 'modis-cones-gpu', project: 'tests/005-modis-beijing-eb/project.json', kind: 'image', backend: 'gpu', config: PIXELRT_CONES,
    crossBackend: 'modis-cones', energyBalance: true },
  // 2026-12-15：高光谱（40 波段 405–2465 nm，> 24 波段时按波段存储）+ 像元大气 TOA（内置 SMLUT001）在 CPU 上的基线；
  // GPU 与之逐像元比较。
  { name: 'pixelrt-hyper-toa', project: 'tests/007-beijing-multisensor/variants/angles_modis_b31_vza40_fwd.json', kind: 'image',
    backend: 'cpu', scene: useHyperBands, config: PIXELRT_TOA },
  { name: 'pixelrt-hyper-toa-gpu', project: 'tests/007-beijing-multisensor/variants/angles_modis_b31_vza40_fwd.json', kind: 'image',
    backend: 'gpu', scene: useHyperBands, config: PIXELRT_TOA, crossBackend: 'pixelrt-hyper-toa' },
  // 2026-12-15：配置级主动传感器（界面暂不显示）：RayTracing 的激光雷达（无人机）与毫米波（车载），产品含 LAS / CSV / 摘要。
  { name: 'lidar-airborne', project: 'tests/011-lidar-forest/airborne/project.json', kind: 'scene', mode: 'eRaytracing' },
  { name: 'mmwave-vehicle', project: 'tests/012-mmwave-road/vehicle/project.json', kind: 'scene', mode: 'eRaytracing' },
  // 2026-12-15：逐体元土壤水柱（VoxelEB）。CPU 算例自检（每节点全场水量闭合 ≤ 1e-6 mm、逐柱产品、冠层下与裸地不同）；
  // GPU 算例同样自检，并与同次运行的 CPU 算例按统计判据比较（见 soilWaterProblems）。不进基线。
  { name: 'crop-water', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'cpu',
    override: SOIL_WATER, soilWater: true },
  { name: 'crop-water-gpu', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: SOIL_WATER, soilWater: true, soilWaterCross: 'crop-water' },
  // θ₀=0.49 超过通用 θs=0.45。显式覆盖与继承背景土壤均须按 0.52 启用水柱，逐柱结果相同。
  ...['explicit', 'inherited'].map(source => ({
    name: `crop-water-${source}`, project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'cpu',
    soilWater: true, soilWaterNodes: 2, soilWaterSame: source === 'inherited' ? 'crop-water-explicit' : undefined,
    override(project) {
      SOIL_WATER(project)
      const { materials, scene, meteo } = project.configuration
      Object.assign(meteo, { start: 24, end: 26 })
      scene.soilWater.initialTheta = [0.49, 0.31, 0.28]
      if (source === 'explicit') scene.soilWater.saturation = 0.52
      else {
        delete scene.soilWater.saturation
        materials.find(m => m.name === scene.background.materialName).params.Satwater = 0.52
      }
    }
  })),
  // 2026-12-15：土壤水方法选项自检（不进基线，见 soilWaterExtraProblems）。
  { name: 'crop-water-none', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'cpu',
    override: SOIL_WATER_NONE, soilWater: true, soilWaterSame: 'crop-water' },
  { name: 'mountain-water-gpu', project: 'tests/004-mountain-wind/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: MOUNTAIN_WATER('routing', true), soilWater: true, soilWaterNodes: 4, terrainWater: { routing: true } },
  { name: 'mountain-water-uniform-none-gpu', project: 'tests/004-mountain-wind/project.json', kind: 'scene', mode: 'eVoxelEB',
    backend: 'gpu', override: MOUNTAIN_WATER('none', false), soilWater: true, soilWaterNodes: 4, terrainWater: { routing: false } },
  { name: 'mountain-water-uniform-gpu', project: 'tests/004-mountain-wind/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: MOUNTAIN_WATER('routing', false), soilWater: true, soilWaterNodes: 4,
    terrainWater: { routing: true, compare: 'mountain-water-uniform-none-gpu' } },
  { name: 'crop-water-mmwave', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'cpu',
    override: SOIL_WATER_MMWAVE, soilWater: true, soilWaterNodes: 2, mmwaveSoil: {} },
  { name: 'crop-water-mmwave-gpu', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: SOIL_WATER_MMWAVE, soilWater: true, soilWaterNodes: 2, mmwaveSoil: { cross: 'crop-water-mmwave' } },
  // 2026-12-15（第三批）：积水、Green–Ampt、湿叶的自检算例（不进基线，见 soilWaterExtraProblems 的 legacy / wetLeaf / storm）。
  { name: 'crop-water-legacy', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'cpu',
    override: SOIL_WATER_LEGACY, soilWater: true },
  { name: 'crop-wetleaf', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'cpu',
    override: SOIL_WATER_DRY_LEAF, soilWater: true, wetLeaf: { wet: 'crop-water' } },
  { name: 'crop-wetleaf-gpu', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: SOIL_WATER_DRY_LEAF, soilWater: true, soilWaterCross: 'crop-wetleaf',
    wetLeaf: { wet: 'crop-water-gpu', cpu: { wet: 'crop-water', dry: 'crop-wetleaf' } } },
  { name: 'mountain-storm-legacy-gpu', project: 'tests/004-mountain-wind/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: MOUNTAIN_STORM(LEGACY_WATER), soilWater: true, soilWaterNodes: 14, storm: { rainNodes: [19, 20], legacy: true } },
  { name: 'mountain-storm-none-gpu', project: 'tests/004-mountain-wind/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: MOUNTAIN_STORM({ lateralFlow: 'none' }), soilWater: true, soilWaterNodes: 14, storm: { rainNodes: [19, 20] } },
  // 闭合边界：平原与边缘相连的台面没有出口，形成洼地积水（fill-spill 的湖），看积水随时间入渗与蒸发减少。
  { name: 'mountain-storm-closed-gpu', project: 'tests/004-mountain-wind/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: MOUNTAIN_STORM({ boundary: 'closed' }), soilWater: true, soilWaterNodes: 14, storm: { rainNodes: [19, 20], lakes: true } },
  // 2026-12-15（第四批）：instant = 第三批缺省（瞬时汇流 + capped 下渗），数值与第三批的 mountain-storm-gpu 相同（对照过）；
  //   capped = 新缺省漫流 + 原下渗上限，单看 percolation 的影响。
  { name: 'mountain-storm-instant-gpu', project: 'tests/004-mountain-wind/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: MOUNTAIN_STORM(INSTANT_WATER), soilWater: true, soilWaterNodes: 14, storm: { rainNodes: [19, 20] } },
  { name: 'mountain-storm-capped-gpu', project: 'tests/004-mountain-wind/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: MOUNTAIN_STORM({ percolation: 'capped' }), soilWater: true, soilWaterNodes: 14, storm: { rainNodes: [19, 20], kinematic: true } },
  { name: 'mountain-storm-gpu', project: 'tests/004-mountain-wind/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: MOUNTAIN_STORM(), soilWater: true, soilWaterNodes: 14,
    storm: { rainNodes: [19, 20], kinematic: true, compare: { instant: 'mountain-storm-instant-gpu', capped: 'mountain-storm-capped-gpu',
      none: 'mountain-storm-none-gpu', legacy: 'mountain-storm-legacy-gpu', closed: 'mountain-storm-closed-gpu' } } },
  // 2026-12-15（第四批）：退水。同一降雨后算到 004 气象的最后一个节点（18–47，雨停后 27 个节点；气象只有 48 个节点，达不到
  //   雨后 48 个节点），逐节点报告坡脚 / 坡顶根区与 routing − none 的差随时间的变化。
  { name: 'mountain-recession-none-gpu', project: 'tests/004-mountain-wind/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: MOUNTAIN_STORM({ lateralFlow: 'none' }, 48), soilWater: true, soilWaterNodes: 30, storm: { rainNodes: [19, 20], recession: true } },
  { name: 'mountain-recession-gpu', project: 'tests/004-mountain-wind/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: MOUNTAIN_STORM({}, 48), soilWater: true, soilWaterNodes: 30,
    storm: { rainNodes: [19, 20], kinematic: true, recession: true, compare: { none: 'mountain-recession-none-gpu' } } },
  // 2026-12-15：三维栅格参数（土壤含水量、LAI + 冠层高度）。原生 CPU 与 GPU 各一次，自检并按统计判据互比（见 rasterProblems）。
  { name: 'raster-soil', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'cpu',
    override: RASTER_SOIL('raster-soil'), raster: { kind: 'soil' } },
  { name: 'raster-soil-gpu', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: RASTER_SOIL('raster-soil-gpu'), raster: { kind: 'soil', cross: 'raster-soil' } },
  { name: 'raster-lai', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'cpu',
    override: RASTER_LAI('raster-lai'), raster: { kind: 'lai' } },
  { name: 'raster-lai-gpu', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelEB', backend: 'gpu',
    override: RASTER_LAI('raster-lai-gpu'), raster: { kind: 'lai', cross: 'raster-lai' } },
  { name: 'raster-soil-rt', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelRT', forceMode: true,
    backend: 'cpu', override: RASTER_SOIL('raster-soil-rt'), raster: { kind: 'soil', rt: true } },
  { name: 'raster-soil-rt-gpu', project: 'tests/001-maize/crop_gpp_npp/project.json', kind: 'scene', mode: 'eVoxelRT', forceMode: true,
    backend: 'gpu', override: RASTER_SOIL('raster-soil-rt-gpu'), raster: { kind: 'soil', rt: true, cross: 'raster-soil-rt' } }
])

const args = new Set(process.argv.slice(2))
const updateBaseline = args.has('--update-baseline')
const staticOnly = args.has('--static-only')
const caseFilter = (() => {
  for (const arg of args) {
    if (arg.startsWith('--cases=')) return new Set(arg.slice('--cases='.length).split(',').map((item) => item.trim()).filter(Boolean))
  }
  const index = process.argv.indexOf('--cases')
  if (index >= 0 && process.argv[index + 1]) return new Set(process.argv[index + 1].split(',').map((item) => item.trim()).filter(Boolean))
  return null
})()

const results = { static: [], cases: [] }
let failures = 0
// 记录检查分组、名称、通过状态和失败详情。
const record = (scope, name, ok, detail = '') => {
  results[scope].push({ name, ok, detail })
  if (!ok) failures += 1
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${scope === 'static' ? '静态' : '算例'}  ${name}${detail ? `  — ${detail}` : ''}`)
}

// 递归收集满足谓词的文件用于静态检查。
function walkFiles(directory, predicate, output = []) {
  if (!existsSync(directory)) return output
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const path = join(directory, entry.name)
    if (entry.isDirectory()) {
      if (['node_modules', 'gui', 'build', 'release', '.packaging', '__pycache__', '.pytest_cache', '.ruff_cache'].includes(entry.name)) continue
      walkFiles(path, predicate, output)
    } else if (predicate(path)) output.push(path)
  }
  return output
}

// 把平台路径转成正斜杠以匹配打包配置。
const posix = (path) => path.split(sep).join('/')

// --------------------------------------------------------------------------
// 静态检查 1：所有 JS/MJS 语法（node --check）。
// --------------------------------------------------------------------------
function checkSyntax() {
  const files = [
    ...walkFiles(join(ROOT, 'server'), (path) => path.endsWith('.mjs')),
    ...walkFiles(join(ROOT, 'tools'), (path) => path.endsWith('.mjs')),
    ...walkFiles(join(ROOT, 'desktop'), (path) => path.endsWith('.mjs') || path.endsWith('.cjs')),
    ...walkFiles(join(ROOT, 'src', 'renderer', 'src'), (path) => path.endsWith('.js')),
    join(ROOT, 'server.mjs'),
    join(ROOT, 'dev.mjs'),
    join(ROOT, 'vite.config.js')
  ]
  const failed = []
  for (const file of files) {
    const check = spawnSync(process.execPath, ['--check', file], { encoding: 'utf8', timeout: 60_000 })
    if (check.status !== 0) failed.push(`${posix(relative(ROOT, file))}: ${(check.stderr || check.error?.message || '').trim().split('\n').slice(0, 3).join(' | ')}`)
  }
  record('static', `JS 语法（${files.length} 个文件）`, failed.length === 0, failed.slice(0, 5).join('；'))
}

// --------------------------------------------------------------------------
// 静态检查 2：服务端 import 的前端共享模块必须随包（electron-builder.yml files）。
//   2.3.0 就因为漏列 method-options.js 而在安装包里崩溃（见 docs/development-and-release.md）。
// --------------------------------------------------------------------------
function packagingConfig() {
  const text = readFileSync(join(ROOT, 'electron-builder.yml'), 'utf8').replace(/\r\n/g, '\n')
  const lines = text.split('\n')
  // 从打包清单中截取指定配置段。
  const section = (name) => {
    const start = lines.findIndex((line) => line.trim() === `${name}:`)
    if (start < 0) return []
    const indent = lines[start].match(/^\s*/)[0].length
    const entries = []
    for (let index = start + 1; index < lines.length; index += 1) {
      const line = lines[index]
      if (!line.trim() || line.trim().startsWith('#')) continue
      if (line.match(/^\s*/)[0].length <= indent) break
      const item = line.match(/^\s*-\s*(\S.*)$/)
      if (item) entries.push(item[1].replace(/\s+#.*$/, '').replace(/^['"]|['"]$/g, '').trim())
    }
    return entries
  }
  return { files: section('files'), extraResources: section('extraResources') }
}

// 检查服务端依赖的共享模块是否随安装包部署。
function checkSharedModules() {
  const { files } = packagingConfig()
  const listed = new Set(files.filter((entry) => !entry.includes('*')))
  const problems = []
  const serverFiles = [
    ...walkFiles(join(ROOT, 'server'), (path) => path.endsWith('.mjs')),
    join(ROOT, 'server.mjs'),
    join(ROOT, 'tools', 'runtime-scene.mjs')
  ]
  const seen = new Set()
  for (const file of serverFiles) {
    const source = readFileSync(file, 'utf8')
    for (const match of source.matchAll(/from\s+['"]([^'"]+)['"]/g)) {
      const specifier = match[1]
      if (!specifier.startsWith('.')) continue
      const target = resolve(dirname(file), specifier)
      if (!target.startsWith(join(ROOT, 'src', 'renderer', 'src'))) continue
      const rel = posix(relative(ROOT, target))
      if (seen.has(rel)) continue
      seen.add(rel)
      if (!existsSync(target)) problems.push(`${rel} 不存在（${posix(relative(ROOT, file))} 引用）`)
      else if (!listed.has(rel)) problems.push(`${rel} 未列在 electron-builder.yml 的 files 里（${posix(relative(ROOT, file))} 引用）`)
    }
  }
  record('static', `服务端共享模块随包（${seen.size} 个）`, problems.length === 0, problems.slice(0, 5).join('；'))
}

// --------------------------------------------------------------------------
// 静态检查 3：electron-builder.yml 的 files 条目必须存在（glob 条目跳过）。
// --------------------------------------------------------------------------
function checkPackagingEntries() {
  const { files } = packagingConfig()
  const problems = []
  for (const entry of files) {
    if (!entry || entry.includes('*')) continue
    if (!existsSync(join(ROOT, entry))) problems.push(`${entry} 不存在`)
  }
  record('static', `打包清单条目（${files.length} 条）`, problems.length === 0, problems.slice(0, 5).join('；'))
}

// --------------------------------------------------------------------------
// 动态算例：准备运行时工程 → 跑引擎 → 收集结果。
// --------------------------------------------------------------------------
const store = createProjectStore({ normalizeHostPath: (value) => value, windowsPath: (value) => value.replaceAll('\\', '/') })

// 为三维用例生成运行工程和资产引用。
function prepareSceneCase(entry, workDir) {
  const inputPath = join(ROOT, entry.project)
  if (!existsSync(inputPath)) throw new Error(`找不到工程：${entry.project}`)
  const project = normalizeProject(JSON.parse(readFileSync(inputPath, 'utf8').replace(/^\uFEFF/, '')))
  // forceMode：同一个内置工程换一种模式跑（如 crop 工程跑 FacetRT）。
  if (entry.forceMode) project.mode = entry.mode
  if (project.mode !== entry.mode) throw new Error(`工程 mode=${project.mode} 与回归定义 ${entry.mode} 不一致`)
  if (entry.override) entry.override(project)
  const outputDir = join(workDir, 'output').replaceAll('\\', '/')
  project.configuration.outDir = outputDir
  mkdirSync(outputDir, { recursive: true })
  // 输入不复制（freezeAssets: false）：算例目录内的相对路径由 prepare 绝对化，共享库保持原路径。
  // 资源解析与 server.mjs 的 projectAssetPath 同规则：assets/… 是仓库/安装包资源库，其余相对工程目录。
  const resolveAssetPath = (value, baseDir) => {
    const host = String(value || '').trim()
    if (!host) return ''
    if (isAbsolute(host)) return resolve(host)
    const shared = /^assets[\\/]/i.test(host) ? resolve(ROOT, host) : ''
    if (shared && existsSync(shared)) return shared
    if (shared && /\.csv$/i.test(shared)) {
      const sharedBin = shared.replace(/\.csv$/i, '.bin')
      if (existsSync(sharedBin)) return sharedBin
    }
    return resolve(baseDir, host)
  }
  const prepared = prepareRuntimeSceneProject(inputPath, project, { engineMode: normalizeSolverMode(entry.mode), freezeAssets: false, resolveAssetPath })
  const argv = [prepared.inputPath]
  if (!entry.projectBackend) {
    argv.push('--backend', entry.backend || 'auto')
    if (entry.threads) argv.push('--threads', String(entry.threads))
  }
  return { prepared, outputDir, cwd: dirname(prepared.inputPath), argv }
}

// 从影像工程生成本次运行的引擎配置。
function prepareImageCase(entry, workDir) {
  const inputPath = join(ROOT, entry.project)
  if (!existsSync(inputPath)) throw new Error(`找不到工程：${entry.project}`)
  const parsed = store.readProjectFile(inputPath)
  if (entry.scene) entry.scene(parsed.scene)
  const outputDir = join(workDir, 'output').replaceAll('\\', '/')
  mkdirSync(outputDir, { recursive: true })
  const config = store.buildEngineConfig(parsed.scene, {
    outputDir,
    dataDir: join(dirname(ENGINE), 'stream-defined').replaceAll('\\', '/')
  })
  if (entry.config) entry.config(config)
  const configPath = join(workDir, 'config.json')
  writeFileSync(configPath, JSON.stringify(config, null, 2) + '\n', 'utf8')
  return { prepared: null, outputDir, cwd: workDir, argv: ['run', configPath, ...(entry.backend ? ['--backend', entry.backend] : [])] }
}

// 跨后端比较（像元 GPU 成像）：GPU 算例的产品与同次运行的 CPU 算例逐像元比较。返回问题列表。
// energyBalance（像元 EB 的 GPU 版本，单精度）：EB 的数值诊断波段（迭代次数、收敛标志、残差等，eb_fluxes 第 5 波段起）不比；
// 温度类产品（组分温度、亮温、地表温度）|Δ| > 0.05 K 的像元 ≤ 1%、p99.9 ≤ 0.5 K；通量（eb_fluxes 前 4 波段）|Δ| > 1 W m-2 + 1e-3·|x| 的像元 ≤ 1%。
function crossBackendProblems(reference, actual, thermalTolerance = 2e-3, energyBalance = false) {
  const problems = []
  const refDir = join(WORK_ROOT, reference, 'output'), dir = join(WORK_ROOT, actual.name, 'output')
  const refCounts = summaryNumbers(join(refDir, 'scene_summary.json'))
  for (const [key, value] of Object.entries(refCounts))
    if (key.startsWith('counts.') && actual.summary[key] !== value) problems.push(`${key} CPU ${value} / GPU ${actual.summary[key]}`)
  for (const name of readdirSync(refDir).filter((item) => /\.tif$/i.test(item))) {
    if (!existsSync(join(dir, name))) { problems.push(`GPU 缺少 ${name}`); continue }
    const a = readFloatTiff(join(refDir, name)), b = readFloatTiff(join(dir, name))
    if (a.data.length !== b.data.length) { problems.push(`${name} 尺寸不同`); continue }
    const optical = /optical/i.test(name)
    if (energyBalance && !optical) {
      const fluxes = /eb_fluxes/i.test(name)
      const plane = a.data.length / (a.bands || 1)
      const limit = fluxes ? 4 * plane : a.data.length
      let mask = 0, over = 0, count = 0
      const differences = []
      for (let i = 0; i < limit; i += 1) {
        const x = a.data[i], y = b.data[i]
        if (Number.isFinite(x) !== Number.isFinite(y)) { mask += 1; continue }
        if (!Number.isFinite(x)) continue
        const d = Math.abs(x - y)
        count += 1
        differences.push(d)
        if (d > (fluxes ? 1 + 1e-3 * Math.abs(x) : 0.05)) over += 1
      }
      differences.sort((p, q) => p - q)
      const p999 = differences.length ? differences[Math.min(differences.length - 1, Math.floor(0.999 * differences.length))] : 0
      const fraction = count ? over / count : 0
      const bad = mask > 0 || fraction > 0.01 || (!fluxes && p999 > 0.5)
      const text = `${name}：超阈值 ${over}/${count}（${(100 * fraction).toFixed(2)}%），p99.9 ${p999.toExponential(2)}` +
        (mask ? `，掩膜不同 ${mask}` : '')
      if (bad) problems.push(text)
      else console.log(`     ${text}`)
      continue
    }
    let mask = 0, over = 0, worst = 0
    for (let i = 0; i < a.data.length; i += 1) {
      const x = a.data[i], y = b.data[i]
      if (Number.isFinite(x) !== Number.isFinite(y)) { mask += 1; continue }
      if (!Number.isFinite(x)) continue
      const d = Math.abs(x - y)
      worst = Math.max(worst, d)
      if (d > (optical ? 5e-5 + 1e-4 * Math.abs(x) : thermalTolerance)) over += 1
    }
    if (mask || over) problems.push(`${name}：掩膜不同 ${mask}，超容差 ${over}（最大差 ${worst.toExponential(2)}）`)
    else console.log(`     ${name} 与 CPU 最大差 ${worst.toExponential(2)}`)
  }
  return problems
}

// 2026-12-15：逐体元土壤水柱算例的自检与跨后端比较。返回 { problems, text }。
// 自检：每个节点都有 diagnostics/water_node=N.json，全场闭合 |balanceResidualMm| 与 |residualMm| ≤ 1e-6 mm、
//   柱数 > 0、产品 soil_water_T=*.tif 存在；末节点表层含水量 min < max（冠层下与裸地不同）。
// 跨后端（GPU 对同次运行的 CPU）：柱数相同；每节点全场平均表层含水量 |Δ| ≤ 0.005；末节点逐柱表层含水量（产品第 2 波段）
//   |Δ| > 0.01 的柱 ≤ 1%、p99 ≤ 0.02（单精度着色器与双精度 CPU、射线求交不同，不比逐柱最大差）。
function soilWaterRecords(name) {
  const dir = join(WORK_ROOT, name, 'output', 'diagnostics')
  if (!existsSync(dir)) return []
  return readdirSync(dir).filter((f) => /^water_node=\d+\.json$/.test(f))
    .map((f) => JSON.parse(readFileSync(join(dir, f), 'utf8')))
    .sort((a, b) => a.node - b.node)
}
// 定位最后时次的土壤水量栅格。
function soilWaterFinalTiff(name) {
  const dir = join(WORK_ROOT, name, 'output')
  const files = existsSync(dir) ? readdirSync(dir).filter((f) => /^soil_water_T=.*\.tif$/.test(f)).sort() : []
  return files.length ? { file: files.at(-1), count: files.length, tiff: readFloatTiff(join(dir, files.at(-1))) } : null
}
// 按节点检查水量平衡和案例约束。
function soilWaterProblems(entry, nodes) {
  const problems = []
  const records = soilWaterRecords(entry.name)
  if (records.length !== nodes) problems.push(`water_node 诊断 ${records.length}/${nodes} 个`)
  let worst = 0
  for (const r of records) {
    worst = Math.max(worst, Math.abs(r.balanceResidualMm ?? Infinity), Math.abs(r.residualMm ?? Infinity))
    if (!(r.columnCount > 0)) problems.push(`node ${r.node} 柱数 ${r.columnCount}`)
  }
  if (!(worst <= 1e-6)) problems.push(`全场水量闭合残差 ${worst}`)
  const last = records.at(-1)
  const product = soilWaterFinalTiff(entry.name)
  if (!product || product.count !== nodes) problems.push(`逐柱产品 ${product?.count || 0}/${nodes}`)
  const stats = last?.surfaceMoistureEndStats
  if (!(stats && stats.max > stats.min)) problems.push('末节点各柱表层含水量没有差异')
  let text = last ? `${records.length} 节点，${last.columnCount} 柱，闭合残差 ≤ ${worst.toExponential(1)} mm，末节点表层 θ ` +
    `${stats?.min?.toFixed(4)}–${stats?.max?.toFixed(4)}（均值 ${stats?.mean?.toFixed(4)}）` : ''
  if (entry.soilWaterCross) {
    const reference = soilWaterRecords(entry.soilWaterCross)
    const refProduct = soilWaterFinalTiff(entry.soilWaterCross)
    if (reference.length !== records.length) problems.push(`CPU 诊断 ${reference.length} 个`)
    let meanDelta = 0
    for (let i = 0; i < Math.min(reference.length, records.length); i += 1) {
      if (reference[i].columnCount !== records[i].columnCount) problems.push(`node ${records[i].node} 柱数 CPU ${reference[i].columnCount} / GPU ${records[i].columnCount}`)
      meanDelta = Math.max(meanDelta, Math.abs(reference[i].surfaceMoisture - records[i].surfaceMoisture))
    }
    if (meanDelta > 0.005) problems.push(`全场平均表层含水量最大差 ${meanDelta.toFixed(5)}`)
    if (product && refProduct) {
      const a = refProduct.tiff, b = product.tiff
      const plane = a.width * a.height
      if (a.data.length !== b.data.length) problems.push('逐柱产品尺寸不同')
      else {
        const diff = []
        let mask = 0
        for (let i = plane; i < 2 * plane; i += 1) {
          if (Number.isFinite(a.data[i]) !== Number.isFinite(b.data[i])) { mask += 1; continue }
          if (Number.isFinite(a.data[i])) diff.push(Math.abs(a.data[i] - b.data[i]))
        }
        diff.sort((p, q) => p - q)
        const p99 = diff.length ? diff[Math.min(diff.length - 1, Math.floor(0.99 * diff.length))] : 0
        const over = diff.filter((d) => d > 0.01).length
        const mean = diff.length ? diff.reduce((s, d) => s + d, 0) / diff.length : 0
        if (mask || over > 0.01 * diff.length || p99 > 0.02) problems.push(`逐柱表层含水量：掩膜不同 ${mask}，超 0.01 的柱 ${over}/${diff.length}，p99 ${p99.toExponential(2)}`)
        text += `；与 CPU：全场均值最大差 ${meanDelta.toExponential(2)}，逐柱 |Δθ| 均值 ${mean.toExponential(2)}、p99 ${p99.toExponential(2)}、最大 ${(diff.at(-1) ?? 0).toExponential(2)}`
      }
    }
  }
  return { problems, text }
}

// 2026-12-15：土壤水方法选项的附加自检。返回 { problems, text }。
//   soilWaterSame：与参照算例的水量诊断（数值叶子，跳过方法名与 routing / fillSpill 拓扑计数）及逐柱产品各波段栅格逐位相同。
//   terrainWater：末节点按地表高程取最低 20% 柱（坡脚）与最高 20% 柱（坡顶）比较根区 / 表层含水量；routing 时侧向流入 > 0、
//     none 时侧向流入与壤中流为 0；compare 给出 none 算例时要求 Δ = routing − none 在坡脚大于坡顶。
//   mmwaveSoil：毫米波摘要 sceneDiagnostics.soilMoisture 来源为逐体元水柱、各值有差异；cross 时与 CPU 的范围差 ≤ 0.01。
function numericLeaves(value, prefix = '', out = {}) {
  if (typeof value === 'number') out[prefix] = value
  else if (Array.isArray(value)) value.forEach((item, i) => numericLeaves(item, `${prefix}[${i}]`, out))
  else if (value && typeof value === 'object')
    // 2026-12-15（第四批）：overland（kinematic 漫流的子步与时段序列）与 routing / fillSpill 一样是方法专有的诊断，不参与逐位比较。
    for (const [key, item] of Object.entries(value)) if (!['routing', 'fillSpill', 'overland'].includes(key)) numericLeaves(item, prefix ? `${prefix}.${key}` : key, out)
  return out
}
// 2026-12-15（第三批）：坡脚 / 坡顶取样。按高程排序；高程相同的柱（平原、台面）按到更高柱的水平距离从近到远（坡脚取紧挨
//   坡面的平原柱，而不是栅格序里任意的平原柱）。columns：{ i, z, x, y }。
function rankByElevation(columns) {
  for (const c of columns) {
    let best = Infinity
    for (const o of columns) if (o.z > c.z) best = Math.min(best, (o.x - c.x) ** 2 + (o.y - c.y) ** 2)
    c.distance = best
  }
  return columns.sort((a, b) => a.z - b.z || a.distance - b.distance || a.i - b.i)
}
// 把最终水量栅格转换为地形列统计。
function terrainColumns(name) {
  const product = soilWaterFinalTiff(name)
  if (!product) return null
  const { tiff } = product
  const plane = tiff.width * tiff.height
  if (tiff.bands < 10) return null
  const columns = []
  for (let i = 0; i < plane; i += 1) {
    const z = tiff.data[9 * plane + i]
    if (Number.isFinite(z)) columns.push({ i, z, x: i % tiff.width, y: Math.floor(i / tiff.width),
      surface: tiff.data[plane + i], root: tiff.data[2 * plane + i] })
  }
  rankByElevation(columns)
  const n = Math.max(1, Math.floor(columns.length * 0.2))
  return { foot: columns.slice(0, n), top: columns.slice(-n), all: columns }
}
// 对指定列集合中的字段求均值。
const meanOf = (list, key) => list.reduce((s, c) => s + c[key], 0) / Math.max(list.length, 1)
// 补充检查水量实验的空间差异与跨用例关系。
function soilWaterExtraProblems(entry) {
  const problems = []
  const texts = []
  if (entry.soilWaterSame) {
    const a = soilWaterRecords(entry.soilWaterSame), b = soilWaterRecords(entry.name)
    let differences = 0, compared = 0
    if (a.length !== b.length) problems.push(`诊断个数 ${a.length} / ${b.length}`)
    for (let k = 0; k < Math.min(a.length, b.length); k += 1) {
      const x = numericLeaves(a[k]), y = numericLeaves(b[k])
      for (const [key, value] of Object.entries(x)) {
        compared += 1
        if (y[key] !== value) { differences += 1; if (differences <= 3) problems.push(`node ${a[k].node} ${key} ${value} / ${y[key]}`) }
      }
    }
    const pa = soilWaterFinalTiff(entry.soilWaterSame), pb = soilWaterFinalTiff(entry.name)
    let raster = 0
    if (!pa || !pb || pa.tiff.data.length !== pb.tiff.data.length) problems.push('逐柱产品缺失或尺寸不同')
    else for (let i = 0; i < pa.tiff.data.length; i += 1) {
      const x = pa.tiff.data[i], y = pb.tiff.data[i]
      if (!(x === y || (Number.isNaN(x) && Number.isNaN(y)))) raster += 1
    }
    if (raster) problems.push(`逐柱产品栅格不同 ${raster} 处`)
    texts.push(`与 ${entry.soilWaterSame} 逐位比较：诊断数值 ${compared} 项不同 ${differences}，产品栅格不同 ${raster}`)
  }
  if (entry.terrainWater) {
    const records = soilWaterRecords(entry.name)
    const inflow = records.reduce((s, r) => s + (r.lateralInflowMm ?? 0), 0)
    const subsurface = records.reduce((s, r) => s + (r.subsurfaceLateralMm ?? 0), 0)
    const boundary = records.reduce((s, r) => s + (r.boundaryOutflowMm ?? 0), 0)
    const intercepted = records.reduce((s, r) => s + (r.interceptionMm ?? 0), 0)
    if (entry.terrainWater.routing && !(inflow > 0)) problems.push(`侧向流入 ${inflow}`)
    if (!entry.terrainWater.routing && (inflow !== 0 || subsurface !== 0)) problems.push(`none 时侧向流入 ${inflow}、壤中流 ${subsurface}`)
    const columns = terrainColumns(entry.name)
    if (!columns) problems.push('逐柱产品缺少高程波段')
    else {
      const foot = { surface: meanOf(columns.foot, 'surface'), root: meanOf(columns.foot, 'root') }
      const top = { surface: meanOf(columns.top, 'surface'), root: meanOf(columns.top, 'root') }
      const zFoot = meanOf(columns.foot, 'z'), zTop = meanOf(columns.top, 'z')
      texts.push(`坡脚（高程 ${zFoot.toFixed(1)} m）表层/根区 θ ${foot.surface.toFixed(4)}/${foot.root.toFixed(4)}，` +
        `坡顶（${zTop.toFixed(1)} m）${top.surface.toFixed(4)}/${top.root.toFixed(4)}；累计侧向流入 ${inflow.toExponential(3)} mm、` +
        `壤中流 ${subsurface.toExponential(3)} mm、边界出流 ${boundary.toFixed(3)} mm、截留 ${intercepted.toFixed(3)} mm（全场平均）`)
      if (entry.terrainWater.routing && !(foot.root > top.root)) problems.push(`坡脚根区 θ ${foot.root} 不大于坡顶 ${top.root}`)
      if (entry.terrainWater.compare) {
        const reference = terrainColumns(entry.terrainWater.compare)
        if (!reference) problems.push(`缺少 ${entry.terrainWater.compare} 的产品`)
        else {
          const byIndex = new Map(reference.all.map((c) => [c.i, c]))
          // 按列配对后累计相对参照组的变化。
          const delta = (list, key) => list.reduce((s, c) => s + (c[key] - (byIndex.get(c.i)?.[key] ?? NaN)), 0) / Math.max(list.length, 1)
          const dFoot = delta(columns.foot, 'root'), dTop = delta(columns.top, 'root')
          const dFootS = delta(columns.foot, 'surface'), dTopS = delta(columns.top, 'surface')
          texts.push(`routing − none：坡脚根区/表层 Δθ ${dFoot.toExponential(3)}/${dFootS.toExponential(3)}，坡顶 ${dTop.toExponential(3)}/${dTopS.toExponential(3)}`)
          if (!(dFoot > dTop)) problems.push(`汇流后坡脚 Δθ ${dFoot} 不大于坡顶 ${dTop}`)
        }
      }
    }
  }
  if (entry.mmwaveSoil) {
    // 读取指定用例输出目录中的待比较产品。
    const read = (name) => {
      const path = join(WORK_ROOT, name, 'output', 'mmwave_summary.json')
      return existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')).sceneDiagnostics?.soilMoisture : null
    }
    const soil = read(entry.name)
    if (!soil) problems.push('毫米波摘要缺少 sceneDiagnostics.soilMoisture')
    else {
      if (!/^per-voxel/.test(soil.source) || !(soil.perVoxelValues > 0)) problems.push(`毫米波土壤含水量来源 ${soil.source}`)
      if (!(soil.max > soil.min)) problems.push('毫米波土壤含水量各体元无差异')
      texts.push(`毫米波土壤含水量 ${soil.source}，${soil.perVoxelValues}/${soil.soilVoxels} 体元，θ ${soil.min?.toFixed(4)}–${soil.max?.toFixed(4)}（均值 ${soil.mean?.toFixed(4)}）`)
      if (entry.mmwaveSoil.cross) {
        const reference = read(entry.mmwaveSoil.cross)
        if (!reference) problems.push(`缺少 ${entry.mmwaveSoil.cross} 的毫米波摘要`)
        else {
          const d = Math.max(...['min', 'max', 'mean'].map((k) => Math.abs(soil[k] - reference[k])))
          if (!(d <= 0.01)) problems.push(`与 CPU 毫米波土壤含水量范围差 ${d}`)
          texts.push(`与 CPU 范围最大差 ${d.toExponential(2)}`)
        }
      }
    }
  }
  return { problems, text: texts.join('；') }
}

// 2026-12-15（第三批）：积水 / 湿叶自检（不进基线）。
// storm：逐节点逐柱产品（第 2/3/11 波段：节点末表层、根区、积水）按高程取坡脚（最低 20%）与坡顶（最高 20%）的时间序列。
//   硬判据：fill-spill 时降雨节点有积水、雨停后全场积水单调不增；lakes 时出现洼地湖且末节点积水小于峰值。
//   坡脚−坡顶 ≥ 0.02 m³/m³ 的目标、与 none / legacy 的差只报告数值（物理参数决定能否达到，不为判据调物理）。
// 2026-12-15（第四批）：kinematic 时硬判据加“未降级、有漫流诊断”；雨停后积水增量允许到该节点凝结量（夜间露水超渗留作积水）；
//   compare 给出各对照（instant / capped / none / legacy / closed）的末节点差，recession 时逐节点报告与对照的根区差。
function soilWaterSeries(name) {
  const dir = join(WORK_ROOT, name, 'output')
  const files = existsSync(dir) ? readdirSync(dir).filter((f) => /^soil_water_T=.*\.tif$/.test(f)).sort() : []
  if (!files.length) return null
  const tiffs = files.map((f) => readFloatTiff(join(dir, f)))
  const plane = tiffs[0].width * tiffs[0].height
  const columns = []
  for (let i = 0; i < plane; i += 1) if (Number.isFinite(tiffs[0].data[9 * plane + i]))
    columns.push({ i, z: tiffs[0].data[9 * plane + i], x: i % tiffs[0].width, y: Math.floor(i / tiffs[0].width) })
  rankByElevation(columns)
  const n = Math.max(1, Math.floor(columns.length * 0.2))
  const foot = columns.slice(0, n), top = columns.slice(-n)
  // 按列集合读取目标波段并计算均值。
  const mean = (t, list, band) => list.reduce((s, c) => s + t.data[band * plane + c.i], 0) / list.length
  return tiffs.map((t) => ({
    foot: { surface: mean(t, foot, 1), root: mean(t, foot, 2), pond: t.bands > 10 ? mean(t, foot, 10) : 0 },
    top: { surface: mean(t, top, 1), root: mean(t, top, 2), pond: t.bands > 10 ? mean(t, top, 10) : 0 },
    zFoot: foot.reduce((s, c) => s + c.z, 0) / n, zTop: top.reduce((s, c) => s + c.z, 0) / n
  }))
}
// 核验降雨事件的收支和坡面响应。
function stormProblems(entry) {
  const problems = []
  const texts = []
  const storm = entry.storm
  const records = soilWaterRecords(entry.name)
  const series = soilWaterSeries(entry.name)
  if (!series || series.length !== records.length) return { problems: ['逐柱产品与诊断个数不符'], text: '' }
  const lastRain = Math.max(...storm.rainNodes)
  const after = records.findIndex((r) => r.node > lastRain)
  // 累计各节点的指定水量，缺项按零计。
  const sum = (key) => records.reduce((s, r) => s + (r[key] ?? 0), 0)
  const pond = records.map((r) => r.pondAfterMm ?? 0)
  if (storm.legacy !== true) {
    const rainPond = Math.max(...records.filter((r) => storm.rainNodes.includes(r.node)).map((r) => r.pondAtSolveMm ?? 0))
    if (!(rainPond > 0)) problems.push(`降雨节点没有积水（${rainPond}）`)
    // 2026-12-15（第四批）：雨停后积水只能因节点末凝露超渗而增加（夜间表层饱和的柱，露水留作积水），增量不超过该节点凝结量。
    for (let k = Math.max(after, 1); k < records.length; k += 1)
      if (pond[k] > pond[k - 1] + (records[k].condensationMm ?? 0) + 1e-9) problems.push(`雨停后 node ${records[k].node} 积水增加 ${pond[k - 1]} → ${pond[k]}`)
    texts.push(`积水（全场平均 mm，节点末）${records.map((r, k) => `${r.node}:${pond[k].toFixed(3)}`).join(' ')}；积水蒸发 ${sum('pondEvaporationMm').toFixed(3)} mm`)
  }
  // 2026-12-15（第四批）：地表漫流（kinematic）：有积水流动的节点须按 kinematic 求解（未降级）并给出子步、最大流速与节点内
  //   边界出流序列。
  if (storm.kinematic) {
    const degraded = records.filter((r) => r.overlandDegraded)
    if (degraded.length) problems.push(`漫流降级为 instant 的节点 ${degraded.map((r) => r.node).join(',')}`)
    const flowing = records.filter((r) => r.overland)
    if (!flowing.length || flowing.some((r) => r.overlandFlowEffective !== 'kinematic' || !(r.overland.substeps > 0)))
      problems.push('缺少 kinematic 漫流诊断')
    texts.push(`漫流子步/最大流速（m/s）：${flowing.filter((r) => r.overland.substeps > Math.ceil(r.stepSeconds / 150))
      .map((r) => `${r.node}:${r.overland.substeps}/${r.overland.maxVelocityMs.toFixed(3)}`).join(' ') || '无'}`)
    for (const r of flowing.filter((x) => storm.rainNodes.includes(x.node) || x.node === lastRain + 1))
      texts.push(`node ${r.node} 每 ${r.overland.binSeconds} s 边界出流 ${r.overland.boundaryOutflowSeriesMm.map((x) => x.toFixed(3)).join(' ')} mm、` +
        `积水 ${r.overland.pondSeriesMm.map((x) => x.toFixed(2)).join(' ')} mm（全场平均）`)
  }
  texts.push(`逐节点边界出流 ${records.map((r) => `${r.node}:${(r.boundaryOutflowMm ?? 0).toFixed(3)}`).filter((s) => !s.endsWith(':0.000')).join(' ')} mm`)
  if (storm.lakes) {
    const lakes = Math.max(...records.map((r) => r.lakeCount ?? 0))
    const lakeColumns = Math.max(...records.map((r) => r.lakeColumnCount ?? 0))
    if (!(lakes > 0)) problems.push('没有形成洼地湖')
    if (!(pond.at(-1) < Math.max(...pond))) problems.push(`末节点积水 ${pond.at(-1)} 未小于峰值`)
    texts.push(`洼地湖 ${lakes} 个、${lakeColumns} 柱；坡脚积水 ${series.map((s) => s.foot.pond.toFixed(2)).join(' ')} mm`)
  }
  // 限制时次下标，取最接近的有效记录。
  const at = (k) => series[Math.min(Math.max(k, 0), series.length - 1)]
  // 并排列出坡脚等区域的表层和根区统计。
  const fmt = (s) => `坡脚 ${s.foot.surface.toFixed(4)}/${s.foot.root.toFixed(4)}、坡顶 ${s.top.surface.toFixed(4)}/${s.top.root.toFixed(4)}` +
    `（Δ ${(s.foot.surface - s.top.surface).toFixed(4)}/${(s.foot.root - s.top.root).toFixed(4)}）`
  const end = series.at(-1)
  const dSurface = end.foot.surface - end.top.surface, dRoot = end.foot.root - end.top.root
  texts.push(`表层/根区 θ：雨停后首节点 ${fmt(at(after))}；末节点 ${fmt(end)}（坡脚高程 ${end.zFoot.toFixed(1)} m、坡顶 ${end.zTop.toFixed(1)} m）`)
  texts.push(`坡脚−坡顶 ≥ 0.02 目标：表层 ${dSurface >= 0.02 ? '达到' : '未达到'}、根区 ${dRoot >= 0.02 ? '达到' : '未达到'}`)
  texts.push(`累计：入渗 ${sum('infiltrationMm').toFixed(3)}、边界出流 ${sum('boundaryOutflowMm').toFixed(3)}、侧向流入 ${sum('lateralInflowMm').toFixed(3)}、` +
    `湿叶蒸发 ${sum('interceptionEvaporationMm').toFixed(3)} mm（全场平均）`)
  // 2026-12-15（第四批）：坡脚 / 坡顶逐节点时间序列（表层/根区/积水）。
  texts.push(`逐节点 坡脚 表层/根区/积水 | 坡顶 表层/根区：${series.map((s, k) => `${records[k].node}:` +
    `${s.foot.surface.toFixed(3)}/${s.foot.root.toFixed(4)}/${s.foot.pond.toFixed(1)}|${s.top.surface.toFixed(3)}/${s.top.root.toFixed(4)}`).join(' ')}`)
  const compare = { ...(storm.compare ?? {}) }
  if (storm.none) compare.none = storm.none
  if (typeof storm.legacy === 'string') compare.legacy = storm.legacy
  for (const [label, reference] of Object.entries(compare)) {
    const other = soilWaterSeries(reference)
    if (!other) { problems.push(`缺少 ${reference} 的产品`); continue }
    const o = other.at(-1)
    const oa = other[Math.min(Math.max(after, 0), other.length - 1)]
    texts.push(`与 ${label}（${reference}）末节点坡脚−坡顶 Δθ 表层/根区：${dSurface.toFixed(4)}/${dRoot.toFixed(4)} vs ` +
      `${(o.foot.surface - o.top.surface).toFixed(4)}/${(o.foot.root - o.top.root).toFixed(4)}；雨停后首节点 ` +
      `${(at(after).foot.surface - at(after).top.surface).toFixed(4)}/${(at(after).foot.root - at(after).top.root).toFixed(4)} vs ` +
      `${(oa.foot.surface - oa.top.surface).toFixed(4)}/${(oa.foot.root - oa.top.root).toFixed(4)}；本算例 − ${label} 末节点坡脚根区 ` +
      `${(end.foot.root - o.foot.root).toFixed(4)}、坡顶根区 ${(end.top.root - o.top.root).toFixed(4)}；` +
      `累计边界出流 ${sum('boundaryOutflowMm').toFixed(3)} vs ${soilWaterRecords(reference).reduce((s, r) => s + (r.boundaryOutflowMm ?? 0), 0).toFixed(3)} mm`)
    if (storm.recession && other.length === series.length)
      texts.push(`本算例 − ${label} 逐节点 坡脚/坡顶 根区 Δθ：${series.map((s, k) => `${records[k].node}:` +
        `${(s.foot.root - other[k].foot.root).toFixed(4)}/${(s.top.root - other[k].top.root).toFixed(4)}`).join(' ')}`)
  }
  return { problems, text: texts.join('；') }
}
// wetLeaf：本算例 wetCanopy = none，与 wet（deardorff）算例逐节点比较冠层温度、湿叶蒸发。
//   硬判据：雨后至少一个节点 deardorff 冠层更凉（ΔT < 0）且湿叶蒸发 > 0。cpu 给出时再比较 GPU 与 CPU 的 ΔT（同号、
//   最大 |ΔT| 节点差 ≤ max(0.05 K, 0.3·|ΔT_cpu|)）与逐节点冠层温度差。
function wetLeafDelta(wetName, dryName) {
  const wet = soilWaterRecords(wetName), dry = soilWaterRecords(dryName)
  return wet.map((w, k) => ({ node: w.node, dT: (w.canopyTemperatureK ?? NaN) - (dry[k]?.canopyTemperatureK ?? NaN),
    dSoil: (w.soilTemperatureK ?? NaN) - (dry[k]?.soilTemperatureK ?? NaN),
    wet: w.wetLeafLatentMm ?? 0, share: w.wetLeafShareOfLeafLatent ?? 0, fwet: w.wetLeafFractionMean ?? 0,
    storeWet: w.canopyStorageAfterMm ?? 0, storeDry: dry[k]?.canopyStorageAfterMm ?? 0,
    transpWet: w.transpirationMm ?? 0, transpDry: dry[k]?.transpirationMm ?? 0 }))
}
// 检查叶片湿润条件下的预期响应。
function wetLeafProblems(entry) {
  const problems = []
  const rows = wetLeafDelta(entry.wetLeaf.wet, entry.name)
  if (!rows.length) return { problems: [`缺少 ${entry.wetLeaf.wet} 的诊断`], text: '' }
  const cooler = rows.filter((r) => r.dT < 0 && r.wet > 0)
  if (!cooler.length) problems.push('没有节点出现湿叶冷却（ΔT < 0 且湿叶蒸发 > 0）')
  const texts = [`deardorff − none 冠层温度 ΔT（K）/湿叶蒸发（mm）/湿叶占叶片潜热/fwet：` +
    rows.map((r) => `${r.node}:${r.dT.toFixed(3)}/${r.wet.toFixed(4)}/${(100 * r.share).toFixed(0)}%/${r.fwet.toFixed(2)}`).join(' ')]
  texts.push(`截留库节点末（deardorff/none）${rows.map((r) => `${r.storeWet.toFixed(3)}/${r.storeDry.toFixed(3)}`).join(' ')} mm`)
  if (entry.wetLeaf.cpu) {
    const cpu = wetLeafDelta(entry.wetLeaf.cpu.wet, entry.wetLeaf.cpu.dry)
    let worst = 0, index = 0
    cpu.forEach((r, k) => { if (Math.abs(r.dT) > worst) { worst = Math.abs(r.dT); index = k } })
    const g = rows[index]?.dT, c = cpu[index]?.dT
    const tolerance = Math.max(0.05, 0.3 * Math.abs(c))
    if (!(Math.sign(g) === Math.sign(c) && Math.abs(g - c) <= tolerance))
      problems.push(`GPU 与 CPU 湿叶 ΔT 不一致：node ${cpu[index]?.node} GPU ${g} / CPU ${c}`)
    const wetCpu = soilWaterRecords(entry.wetLeaf.cpu.wet), wetGpu = soilWaterRecords(entry.wetLeaf.wet)
    const tDiff = Math.max(...wetGpu.map((r, k) => Math.abs((r.canopyTemperatureK ?? NaN) - (wetCpu[k]?.canopyTemperatureK ?? NaN))))
    const wDiff = Math.max(...wetGpu.map((r, k) => Math.abs((r.interceptionEvaporationMm ?? 0) - (wetCpu[k]?.interceptionEvaporationMm ?? 0))))
    texts.push(`GPU 与 CPU：最大 |ΔT| 节点 ${cpu[index]?.node} 的 ΔT ${g?.toFixed(3)} / ${c?.toFixed(3)} K；deardorff 逐节点冠层温度差最大 ` +
      `${tDiff.toExponential(2)} K、湿叶蒸发差最大 ${wDiff.toExponential(2)} mm`)
  }
  return { problems, text: texts.join('；') }
}

// 从 scene_summary.json 取 counts 与 temperature 的数值叶子（用 "counts.opticalPixels" 这类扁平键）。
// 2026-12-15：三维栅格参数算例的分析（rasterProblems 用）。
//   诊断：output/surface_rasters.tif 与输入逐列比较（土壤：输入波段 = 栅格、作用值 = 栅格或 nodata 处材质 0.25；
//     LAI：输入 = 栅格，作用（Σ LAD·层厚）= 输入，冠层高 1 m、底 0）。
//   影像（最后一个时次）：土壤——按影像左右 / 上下两种对半取近红外差更大的一种，近红外较暗的一半为湿，报告两半亮温差
//     （干 − 湿，VoxelEB 须 > 0）；LAI——沿近红外变化更大的轴分 4 段，段均值须单调。
function rasterAnalysis(entry) {
  const dir = join(WORK_ROOT, entry.name, 'output')
  const out = { problems: [], product: null, image: null }
  const productPath = join(dir, 'surface_rasters.tif')
  if (!existsSync(productPath)) { out.problems.push('缺少 surface_rasters.tif'); return out }
  const product = readFloatTiff(productPath)
  out.product = product
  const plane = RASTER_NX * RASTER_NZ
  if (product.width !== RASTER_NX || product.height !== RASTER_NZ) out.problems.push(`诊断栅格 ${product.width}×${product.height}`)
  let worst = 0
  // 逐像元核对波段与预期输入的对应关系。
  const check = (band, expected) => {
    for (let i = 0; i < plane; i += 1) {
      const a = product.data[band * plane + i], e = expected(i)
      if (Number.isNaN(e)) { if (!Number.isNaN(a)) worst = Infinity; continue }
      worst = Math.max(worst, Math.abs(a - e))
    }
  }
  if (entry.raster.kind === 'soil') {
    if (product.bands !== 2) out.problems.push(`诊断栅格波段 ${product.bands}`)
    else {
      check(0, (i) => (i === RASTER_NODATA_PIXEL ? NaN : Math.fround(RASTER_SOIL_VALUE(i % RASTER_NX))))
      check(1, (i) => (i === RASTER_NODATA_PIXEL ? 0.25 : Math.fround(RASTER_SOIL_VALUE(i % RASTER_NX))))
    }
    if (!(worst <= 1e-6)) out.problems.push(`逐列土壤含水量诊断与输入不一致（最大差 ${worst}）`)
  } else {
    if (product.bands !== 4) out.problems.push(`诊断栅格波段 ${product.bands}`)
    else {
      check(0, (i) => Math.fround(RASTER_LAI_VALUE(i % RASTER_NX)))
      const input = worst
      worst = 0
      check(1, (i) => Math.fround(RASTER_LAI_VALUE(i % RASTER_NX)))
      check(2, () => 1)
      check(3, () => 0)
      if (!(input <= 1e-6)) out.problems.push(`LAI 输入诊断与栅格不一致（最大差 ${input}）`)
      if (!(worst <= 1e-4)) out.problems.push(`逐列作用 LAI / 冠层高度与输入不一致（最大差 ${worst}）`)
    }
  }
  out.diagnosticError = worst
  const images = readdirSync(dir).filter((f) => /\.tif$/i.test(f) && !/^(surface_rasters|soil_water)/.test(f)).sort()
  if (!images.length) { out.problems.push('没有影像'); return out }
  const image = readFloatTiff(join(dir, images.at(-1)))
  out.imageName = images.at(-1)
  const { width, height } = image
  const px = width * height
  // 按波段平面和行列坐标读取栅格。
  const at = (band, x, y) => image.data[band * px + y * width + x]
  // 用第三个波段的取值筛选有效采样位置。
  const valid = (x, y) => Number.isFinite(at(2, x, y)) && at(2, x, y) > 0 && Number.isFinite(at(1, x, y))
  // 仅在选定区域内对有效像元求波段均值。
  const meanOf = (band, pick) => {
    let s = 0, n = 0
    for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) if (valid(x, y) && pick(x, y)) { s += at(band, x, y); n += 1 }
    return n ? s / n : NaN
  }
  if (entry.raster.kind === 'soil') {
    const splits = [
      // 横向比较避开中间过渡带，选取左侧；右侧从宽度的 55% 处开始。
      { axis: 'x', a: (x) => x < 0.45 * width, b: (x) => x >= 0.55 * width },
      // 纵向比较避开中间过渡带，选取上侧；下侧从高度的 55% 处开始。
      { axis: 'y', a: (x, y) => y < 0.45 * height, b: (x, y) => y >= 0.55 * height }
    ].map((s) => ({ ...s, nirA: meanOf(1, s.a), nirB: meanOf(1, s.b), tA: meanOf(2, s.a), tB: meanOf(2, s.b),
      redA: meanOf(0, s.a), redB: meanOf(0, s.b) }))
    const split = splits.sort((p, q) => Math.abs(q.nirA - q.nirB) - Math.abs(p.nirA - p.nirB))[0]
    const wetIsA = split.nirA < split.nirB
    const wet = { nir: wetIsA ? split.nirA : split.nirB, red: wetIsA ? split.redA : split.redB, t: wetIsA ? split.tA : split.tB }
    const dry = { nir: wetIsA ? split.nirB : split.nirA, red: wetIsA ? split.redB : split.redA, t: wetIsA ? split.tB : split.tA }
    out.image = { axis: split.axis, wet, dry, deltaT: dry.t - wet.t, deltaNir: dry.nir - wet.nir }
    if (!(out.image.deltaNir > 0.005)) out.problems.push(`湿 / 干半边近红外差 ${out.image.deltaNir}（湿土应更暗）`)
    if (!entry.raster.rt && !(out.image.deltaT > 0)) out.problems.push(`热红外湿半边不比干半边凉（干 − 湿 = ${out.image.deltaT} K）`)
  } else {
    // 沿指定坐标轴分段统计空间响应。
    const segments = (axis) => {
      const size = axis === 'x' ? width : height
      return [0, 1, 2, 3].map((k) => meanOf(1, (x, y) => {
        const v = axis === 'x' ? x : y
        return v >= (k * size) / 4 + 1 && v < ((k + 1) * size) / 4 - 1
      }))
    }
    const candidates = ['x', 'y'].map((axis) => ({ axis, means: segments(axis) }))
    // 以极差量化分段均值的变化。
    const range = (m) => Math.max(...m) - Math.min(...m)
    const pick = candidates.sort((p, q) => range(q.means) - range(p.means))[0]
    const means = pick.means
    const increasing = means.every((v, k) => k === 0 || v > means[k - 1])
    const decreasing = means.every((v, k) => k === 0 || v < means[k - 1])
    // 沿 LAI 增大的方向排列（影像轴可能与场景 x 反向）。
    out.image = { axis: pick.axis, nir: decreasing ? [...means].reverse() : means }
    if (!(increasing || decreasing)) out.problems.push(`近红外分段均值不单调：${means.map((v) => v.toFixed(4)).join(' / ')}`)
  }
  return out
}
const rasterCache = new Map()
// 检查栅格输入的空间响应及对照差异。
function rasterProblems(entry) {
  const own = rasterAnalysis(entry)
  rasterCache.set(entry.name, own)
  const problems = [...own.problems]
  let text = ''
  if (own.image && entry.raster.kind === 'soil') {
    const { wet, dry } = own.image
    text = `诊断最大差 ${own.diagnosticError?.toExponential(1)}；影像（${own.imageName}，沿 ${own.image.axis}）湿 / 干半边：` +
      `近红外 ${wet.nir.toFixed(4)} / ${dry.nir.toFixed(4)}、红 ${wet.red.toFixed(4)} / ${dry.red.toFixed(4)}、` +
      `亮温 ${wet.t.toFixed(2)} / ${dry.t.toFixed(2)} K（干 − 湿 ${own.image.deltaT.toFixed(2)} K）`
  } else if (own.image) {
    text = `诊断最大差 ${own.diagnosticError?.toExponential(1)}；近红外 4 段（LAI 0→4）：${own.image.nir.map((v) => v.toFixed(4)).join(' / ')}`
  }
  if (entry.raster.cross) {
    const ref = rasterCache.get(entry.raster.cross)
    if (!ref?.image || !own.image) problems.push(`无法与 ${entry.raster.cross} 比较`)
    else {
      let product = 0
      for (let i = 0; i < Math.min(ref.product.data.length, own.product.data.length); i += 1) {
        const a = ref.product.data[i], b = own.product.data[i]
        if (Number.isNaN(a) !== Number.isNaN(b)) product = Infinity
        else if (!Number.isNaN(a)) product = Math.max(product, Math.abs(a - b))
      }
      if (!(product <= 1e-6)) problems.push(`与 CPU 的逐列诊断不同（最大差 ${product}）`)
      if (entry.raster.kind === 'soil') {
        const dT = Math.abs(own.image.deltaT - ref.image.deltaT)
        const dNir = Math.max(Math.abs(own.image.wet.nir - ref.image.wet.nir), Math.abs(own.image.dry.nir - ref.image.dry.nir))
        const dWet = Math.abs(own.image.wet.t - ref.image.wet.t), dDry = Math.abs(own.image.dry.t - ref.image.dry.t)
        text += `；与 CPU：湿 / 干半边亮温差 ${dWet.toFixed(3)} / ${dDry.toFixed(3)} K，干 − 湿之差 ${dT.toFixed(3)} K，近红外最大差 ${dNir.toExponential(2)}`
        if (dNir > 0.01) problems.push(`与 CPU 的近红外半边均值差 ${dNir}`)
        if (!entry.raster.rt && (dWet > 1.0 || dDry > 1.0)) problems.push(`与 CPU 的半边亮温差 ${dWet.toFixed(3)} / ${dDry.toFixed(3)} K`)
      } else {
        const d = Math.max(...own.image.nir.map((v, k) => Math.abs(v - ref.image.nir[k])))
        text += `；与 CPU：分段近红外最大差 ${d.toExponential(2)}`
        if (d > 0.02) problems.push(`与 CPU 的分段近红外差 ${d}`)
      }
    }
  }
  return { problems, text }
}

// 读取适合与基线比较的场景摘要数值。
function summaryNumbers(path) {
  if (!existsSync(path)) return {}
  let document
  try { document = JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, '')) } catch { return {} }
  const flat = {}
  // 递归提取限定深度内带路径的数值键。
  const walk = (value, prefix, depth) => {
    if (!value || typeof value !== 'object' || Array.isArray(value) || depth > 2) return
    for (const [key, item] of Object.entries(value)) {
      if (typeof item === 'number' && Number.isFinite(item)) flat[`${prefix}${key}`] = item
      else if (item && typeof item === 'object' && !Array.isArray(item)) walk(item, `${prefix}${key}.`, depth + 1)
    }
  }
  for (const section of ['counts', 'temperature']) if (document[section]) walk(document[section], `${section}.`, 0)
  return flat
}

// 产品内容摘要：JSON 先去掉运行计时这类每次都会变的键，再算 sha256；其余文件按原字节。
// LAS（内容以 'LASF' 开头）：头字节 90–93（文件创建年积日 uint16 + 年份 uint16）每天都会变，清零后再算（2026-12-17）。
// 面元引擎的耗时字段统一以 Ms / Seconds 结尾（setupMs、wallMs 等），以及 bandTimings 里的 ms。
// input：引擎运行索引里的输入路径（含每次不同的 .stream-runtime-<token> 临时目录）。
// pack：强迫数据包绝对路径（F-3：换机器/目录路径变化不应导致 scene_summary.json 误报）。
const VOLATILE_KEYS = /^(elapsedSeconds|elapsedMs|durationSeconds|durationMs|generatedAt|createdAt|updatedAt|finishedAt|startedAt|ms|seconds|input|pack)$|(Ms|Seconds)$/
// 剔除不稳定信息后计算可比较的产品摘要。
function stableDigest(path) {
  const raw = readFileSync(path)
  if (raw.length >= 94 && raw.toString('latin1', 0, 4) === 'LASF') {
    const bytes = Buffer.from(raw)
    bytes.fill(0, 90, 94)
    return createHash('sha256').update(bytes).digest('hex')
  }
  if (!/\.json$/i.test(path)) return createHash('sha256').update(raw).digest('hex')
  try {
    // 保留数组结构，递归清理不参与比较的字段。
    const strip = (value) => {
      if (Array.isArray(value)) return value.map(strip)
      if (value && typeof value === 'object') {
        const output = {}
        for (const [key, item] of Object.entries(value)) if (!VOLATILE_KEYS.test(key)) output[key] = strip(item)
        return output
      }
      return value
    }
    return createHash('sha256').update(JSON.stringify(strip(JSON.parse(raw.toString('utf8').replace(/^\uFEFF/, ''))))).digest('hex')
  } catch {
    return createHash('sha256').update(raw).digest('hex')
  }
}

// 枚举本次输出的产品及其文件属性。
function productFiles(outputDir) {
  if (!existsSync(outputDir)) return []
  return readdirSync(outputDir, { withFileTypes: true })
    .filter((entry) => entry.isFile())
    .map((entry) => {
      const path = join(outputDir, entry.name)
      return { name: entry.name, bytes: statSync(path).size, sha256: stableDigest(path) }
    })
    .sort((left, right) => left.name.localeCompare(right.name))
}

// 在独立目录执行单个案例并收集检查结果。
function runCase(entry) {
  const workDir = join(WORK_ROOT, entry.name)
  rmSync(workDir, { recursive: true, force: true })
  mkdirSync(workDir, { recursive: true })
  let prepared = null
  try {
    const start = Date.now()
    prepared = entry.kind === 'scene' ? prepareSceneCase(entry, workDir) : prepareImageCase(entry, workDir)
    const run = spawnSync(ENGINE, prepared.argv, {
      cwd: prepared.cwd,
      windowsHide: true,
      encoding: 'utf8',
      timeout: CASE_TIMEOUT_MS,
      maxBuffer: 64 * 1024 * 1024,
      env: { ...process.env, ...(entry.env || {}) }
    })
    const seconds = Math.round((Date.now() - start) / 100) / 10
    const log = `${run.stdout || ''}\n${run.stderr || ''}${run.error ? `\n${run.error.message}` : ''}`
    writeFileSync(join(workDir, 'run.log'), log, 'utf8')
    const summaryPath = join(prepared.outputDir, 'scene_summary.json')
    return {
      name: entry.name,
      mode: entry.mode || 'stream-image',
      exitCode: run.status,
      timedOut: Boolean(run.error && /ETIMEDOUT|timed? ?out/i.test(run.error.message || '')),
      seconds,
      backend: (log.match(/STREAM_ENGINE_BACKEND[:\t ]+(\w+)/i) || [])[1] || '',
      products: productFiles(prepared.outputDir).filter((item) => !/^run-manifest\.json$/i.test(item.name)),
      summary: summaryNumbers(summaryPath),
      logTail: log.trim().split('\n').slice(-6).join(' | ')
    }
  } finally {
    if (prepared?.prepared?.cleanup) prepared.prepared.cleanup()
  }
}

// 比较：退出码与产品文件名必须一致；产品字节数与 summary 数值按容差比较。
function compareCase(expected, actual) {
  const problems = []
  if (expected.exitCode !== actual.exitCode) problems.push(`退出码 ${expected.exitCode} → ${actual.exitCode}`)
  // 提取产品名称以比较两组文件清单。
  const names = (list) => list.map((item) => item.name)
  const missing = names(expected.products).filter((name) => !names(actual.products).includes(name))
  const added = names(actual.products).filter((name) => !names(expected.products).includes(name))
  if (missing.length) problems.push(`缺少产品：${missing.join('、')}`)
  if (added.length) problems.push(`新增产品：${added.join('、')}`)
  for (const product of expected.products) {
    const found = actual.products.find((item) => item.name === product.name)
    if (!found) continue
    if (product.sha256 && found.sha256 !== product.sha256) problems.push(`${product.name} 内容变化`)
    else if (!product.sha256 && found.bytes !== product.bytes) problems.push(`${product.name} 字节 ${product.bytes} → ${found.bytes}`)
  }
  const expectedKeys = Object.keys(expected.summary || {})
  for (const key of expectedKeys) {
    const before = expected.summary[key]
    const after = actual.summary[key]
    if (typeof after !== 'number') { problems.push(`${key} 缺失`) ; continue }
    const tolerance = Number.isInteger(before) && Number.isInteger(after) ? 0 : 1e-4
    const delta = Math.abs(after - before)
    const scale = Math.max(Math.abs(before), 1)
    if (delta > tolerance * scale) problems.push(`${key} ${before} → ${after}`)
  }
  return problems
}

// 定向物理检查必须实际命中指定后端，不能把自动回退计为该后端通过。
function requireSceneBackend(id, backend, facet = false) {
  const log = readFileSync(join(WORK_ROOT, id, 'run.log'), 'utf8')
  const report = [...log.matchAll(/^STREAM_ENGINE_BACKEND\t(.+)$/gm)].map(m => JSON.parse(m[1])).at(-1)
  const expected = facet ? backend : backend === 'cpu' ? 'native-cpu' : 'vulkan'
  const actual = facet ? report?.energy : report?.implementation
  if (actual !== expected) throw new Error(`${id}：实际后端 ${actual}，应为 ${expected}`)
}

// 003 单时次街谷：固定气象、几何和中性层结，增大路面 kB⁻¹ 应使显热交换系数减小。
// 003 原始建筑绑定干土，009 原始模式为光线追踪。只替换运行副本，显式绑定受测物性。
function checkThermalMaterial(facet, backend, water) {
  const name = `${facet ? 'faceteb' : 'voxeleb'}-${water ? 'water-capacity' : 'building-wall'}-${backend}`
  if (caseFilter && !caseFilter.has(name)) return
  try {
    const [base, same, changed] = (water ? [4186000, -1, 418600] : [null, 22, 36]).map(value => {
      const id = `${name}-${value ?? 'default'}`
      const actual = runCase({ name: id, kind: 'scene', mode: facet ? 'eFacetEB' : 'eVoxelEB', forceMode: true,
        project: water ? 'tests/009-ship-sea/project.json' : 'tests/003-urban/urban_block/project.json', backend, threads: 4,
        override({ configuration: c }) {
          const items = c.objects.items.filter(item => item.type === (water ? 'Water' : 'Building'))
          c.objects = { count: items.length, names: items.map(item => item.name), items }
          if (water) {
            c.atmosphere.enabled = false
            c.materials.find(m => m.name === items[0].materialName).params.heatCapacity = value
          } else {
            const wall = createMaterialPresets().materials.find(m => m.name === 'building_surface')
            if (value == null) delete wall.params.indoorTemperature
            else wall.params.indoorTemperature = value
            c.materials = [...c.materials.filter(m => m.name !== wall.name), wall]
            for (const item of items) {
              item.materialName = wall.name
              for (const mesh of item.meshes) mesh.materialName = wall.name
            }
          }
          c.fluid.enabled = false
          Object.assign(c.control, { stabilityCorrection: false, samples: 4, periodicTraversalCount: 0, radiationSolver: 'traditional' })
          Object.assign(c.meteo, { start: 20, end: 21 })
          Object.assign(c.sensor, { bands: '10500', x: 32, y: 32, principalPlane: false, hemisphere: false, temperature: true,
            image: true, process: true, energyProcess: true })
        } })
      if (![0, 2].includes(actual.exitCode)) throw new Error(`${id}：${actual.logTail.slice(-320)}`)
      requireSceneBackend(id, backend, facet)
      if (water && value < 0 && !readFileSync(join(WORK_ROOT, id, 'run.log'), 'utf8').includes('heatCapacity must be finite and positive'))
        throw new Error('未报告水体热容回退')
      const product = actual.products.find(p => /_[fv]\.tif$/i.test(p.name))
      if (!product) throw new Error(`${id}：缺少热影像`)
      const { data } = readFloatTiff(join(WORK_ROOT, id, 'output', product.name))
      const valid = data.filter(v => v >= 175 && v <= 380)
      return valid.reduce((sum, v) => sum + v, 0) / valid.length
    })
    const ok = Math.abs(base - same) < 0.002 && (water ? Math.abs(changed - base) : changed - base) > 0.002
    record('cases', name, ok, `基准/等价/改变边界亮温 ${base}/${same}/${changed} K`)
  } catch (e) { record('cases', name, false, e.message) }
}

// 003 只保留建筑。过程产品为 X、竖直、Z；同一水平格有建筑时，地面不属于道路。
function readVoxelRoad(dir) {
  const folder = join(dir, 'process')
  const meta = JSON.parse(readFileSync(join(folder, readdirSync(folder).find(f => /^voxeleb_T=.*\.json$/.test(f)))))
  const data = readFileSync(join(folder, meta.dataFile))
  const links = readFileSync(join(folder, meta.sceneLinks.dataFile))
  const thermal = readFileSync(join(folder, meta.thermalState.dataFile))
  const mesh = meta.sceneLinks.fields.indexOf('meshId')
  const h = meta.fields.find(f => f.id === 'sensibleHeat').offset
  const at = (i, k) => data.readFloatLE(4 * (i * meta.recordFloats + k))
  const column = i => `${at(i, meta.positionOffsets[0])}:${at(i, meta.positionOffsets[2])}`
  const covered = new Set()
  for (let i = 0; i < meta.voxelCount; i++) {
    if (links.readInt32LE(4 * (i * meta.sceneLinks.recordInts + mesh)) !== 0) covered.add(column(i))
  }
  const roads = []
  for (let i = 0; i < meta.voxelCount; i++) {
    if (covered.has(column(i))) continue
    const offset = 4 * i * meta.thermalState.recordFloats
    roads.push({ i, x: at(i, meta.positionOffsets[0]), y: at(i, meta.positionOffsets[1]), z: at(i, meta.positionOffsets[2]),
      H: at(i, h), sun: thermal.readFloatLE(offset), shade: thermal.readFloatLE(offset + 4), fraction: thermal.readFloatLE(offset + 8) })
  }
  return { meta, roads }
}

function checkRoadSensible(dir, node) {
  const { roads } = readVoxelRoad(dir)
  let worst = 0
  for (const r of roads) {
    const temperature = r.fraction * r.sun + (1 - r.fraction) * r.shade
    worst = Math.max(worst, Math.abs(r.H - node.urbanRoadCoefficient_W_m2_K * (temperature - node.urbanCanyonAirTemperature_K)))
  }
  if (!roads.length || !(worst < 0.001)) throw new Error(`道路 ${roads.length} 格，H 与 g(Troad−Tcan) 最大差 ${worst} W/m²`)
}

function checkUrbanRoad(facet, backend) {
  const name = `${facet ? 'faceteb' : 'voxeleb'}-road-kb-${backend}`
  if (caseFilter && !caseFilter.has(name)) return
  try {
    const [low, high] = [1, 25].map(kb => {
      const id = `${name}-${kb}`
      const actual = runCase({ name: id, kind: 'scene', mode: facet ? 'eFacetEB' : 'eVoxelEB', forceMode: true,
        project: 'tests/003-urban/urban_block/project.json', backend, threads: 4,
        override({ configuration: c }) {
          const items = c.objects.items.filter(item => item.type === 'Building')
          c.objects = { count: items.length, names: items.map(item => item.name), items }
          c.fluid.enabled = false
          Object.assign(c.control, { heatRoughnessMethod: 'constant', heatRoughnessKb: kb, stabilityCorrection: false,
            samples: 4, periodicTraversalCount: 0, radiationSolver: 'traditional' })
          Object.assign(c.meteo, { start: 20, end: 21 })
          Object.assign(c.sensor, { bands: '10500', x: 32, y: 32, principalPlane: false, hemisphere: false,
            image: true, process: true, energyProcess: true })
        } })
      if (![0, 2].includes(actual.exitCode)) throw new Error(`${id}：${actual.logTail.slice(-340)}`)
      requireSceneBackend(id, backend, facet)
      const dir = join(WORK_ROOT, id, 'output')
      const diagnostic = join(dir, 'diagnostics')
      const file = !facet && readdirSync(diagnostic).find(f => /^energy_balance_node=20_T=.*\.json$/.test(f))
      if (!facet && !file) throw new Error(`${id}：缺少逐时能量诊断`)
      const node = facet ? JSON.parse(readFileSync(join(dir, 'faceteb_run.json'))).completed[0]
        : JSON.parse(readFileSync(join(diagnostic, file)))
      if (!facet) checkRoadSensible(dir, node)
      return node.urbanRoadCoefficient_W_m2_K
    })
    record('cases', name, Number.isFinite(low) && low > high && high > 0, `路面交换系数 kB⁻¹=1/25：${low}/${high} W m⁻² K⁻¹`)
  } catch (error) { record('cases', name, false, error.message) }
}

// 003 开流体：普通流场需用实际贴面气温；增强风在街谷路径仍使用街谷气温。
function checkUrbanRoadFlow(variant) {
  const name = `voxeleb-road-${variant === 'enhanced' ? 'enhanced' : 'fluid'}-gpu`
  if (caseFilter && !caseFilter.has(name)) return
  try {
    const actual = runCase({ name, kind: 'scene', mode: 'eVoxelEB', backend: 'gpu', threads: 4,
      project: 'tests/003-urban/urban_block/project.json', forceMode: true,
      override({ configuration: c }) {
        const items = c.objects.items.filter(item => item.type === 'Building')
        c.objects = { count: items.length, names: items.map(item => item.name), items }
        Object.assign(c.fluid, { enabled: true, model: variant, localExchange: false })
        Object.assign(c.control, { stabilityCorrection: false, samples: 4, periodicTraversalCount: 0, radiationSolver: 'traditional' })
        // 夜间降低地表初温，让一部分路面位于背景气温与街谷气温之间，可直接判别显热参考。
        Object.assign(c.meteo, variant === 'enhanced' ? { start: 0, end: 1, Tsold: 288.5 } : { start: 20, end: 21 })
        Object.assign(c.sensor, { bands: '10500', x: 32, y: 32, principalPlane: false, hemisphere: false,
          image: true, process: true, energyProcess: true })
      } })
    if (![0, 2].includes(actual.exitCode)) throw new Error(actual.logTail.slice(-380))
    requireSceneBackend(name, 'gpu')
    const dir = join(WORK_ROOT, name, 'output'), folder = join(dir, 'process')
    const file = readdirSync(join(dir, 'diagnostics')).find(f => /^energy_balance_node=.*_T=.*\.json$/.test(f))
    if (!file) throw new Error('缺少逐时能量诊断')
    const node = JSON.parse(readFileSync(join(dir, 'diagnostics', file)))
    if (node.methodOptions?.windMethod !== `fluid-${variant}`) throw new Error(`未执行 ${variant} 流场：${node.methodOptions?.windMethod}`)
    const voxel = readVoxelRoad(dir)
    const fname = readdirSync(folder).filter(f => /^voxelfluid_T=.*\.json$/.test(f)).at(-1)
    if (!fname) throw new Error('缺少流体过程输出')
    const fmeta = JSON.parse(readFileSync(join(folder, fname)))
    const fluid = readFileSync(join(folder, fmeta.dataFile))
    const [nx, , nz] = fmeta.gridSize
    const p0 = [0, 1, 2].map(k => fluid.readFloatLE(4 * (fmeta.positionOffsets[k] || k)))
    const [dx, dy, dz] = p0.map(x => 2 * x)
    const rad = voxel.meta.voxelSize
    const airOffset = fmeta.fields.find(f => f.id === 'airTemperature').offset
    const velocityOffsets = ['windX', 'windVertical', 'windY'].map(id => fmeta.fields.find(f => f.id === id).offset)
    const recordAt = ([x, y, z]) => fmeta.recordFloats * (x + nx * (z + nz * y))
    const map = (x, y, z) => {
      const fx = Math.floor((Math.max(Math.floor(x / rad), 0) + 0.5) * rad / dx)
      const fy = y < 0 ? 0 : Math.floor((Math.max(Math.floor(y / rad), 0) + 0.5) * rad / dy)
      const fz = Math.floor((Math.max(Math.floor(z / rad), 0) + 0.5) * rad / dz)
      return [fx, fy, fz]
    }
    const atAir = cell => fluid.readFloatLE(4 * (airOffset + recordAt(cell)))
    const isSolid = cell => velocityOffsets.every(k => fluid.readFloatLE(4 * (k + recordAt(cell))) === 0)
    const offsets = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    const referenceC = (cell, fallbackC) => {
      if (!isSolid(cell)) return atAir(cell) - 273.15
      let sum = 0, count = 0
      for (const o of offsets) {
        const c = cell.map((v, k) => v + o[k])
        if (c[0] < 0 || c[0] >= nx || c[1] < 0 || c[1] >= fmeta.gridSize[1] || c[2] < 0 || c[2] >= nz || isSolid(c)) continue
        const value = atAir(c)
        if (Number.isFinite(value)) { sum += value; count++ }
      }
      return count ? sum / count - 273.15 : fallbackC
    }
    const tcanC = node.urbanCanyonAirTemperature_K - 273.15
    let tested = 0, worst = 0, discriminating = 0, wrongSign = 0, maxGap = 0, fromCanyon = 0
    for (const r of voxel.roads) {
      const cell = map(r.x, r.y, r.z)
      const airC = referenceC(cell, tcanC)
      const road = r.fraction * r.sun + (1 - r.fraction) * r.shade - 273.15
      if (![airC, road, tcanC].every(Number.isFinite)) continue
      if (variant !== 'enhanced') {
        worst = Math.max(worst, Math.abs(r.H - node.urbanRoadCoefficient_W_m2_K * (road - airC)))
        tested++
        if (Math.abs(airC - tcanC) > 0.1) fromCanyon++
      } else if (Math.abs(airC - tcanC) > 0.05 && Math.abs(road - tcanC) > 0.03 && (road - tcanC) * (road - airC) < 0) {
        discriminating++
        maxGap = Math.max(maxGap, Math.abs(airC - tcanC))
        if (r.H * (road - tcanC) <= 0) wrongSign++
      }
    }
    const ok = variant === 'enhanced' ? discriminating > 0 && wrongSign === 0
      : tested > 0 && worst < 0.002
    record('cases', name, ok, variant === 'enhanced'
      ? `增强风判别道路 ${discriminating}，温差最大 ${maxGap} K，错参考 ${wrongSign}`
      : `普通流场开放道路 ${tested}（局地异于街谷 ${fromCanyon}），H 与 g(Troad−Tlocal) 最大差 ${worst} W/m²`)
  } catch (e) { record('cases', name, false, e.message) }
}

// 复用 001 的配置和模型。单实例缩短 CPU 与敏感度测试；正常大场景仍用上面的逐产品基线。
function facetChecks() {
  for (const backend of ['cpu', 'gpu']) checkUrbanRoad(true, backend)
  for (const backend of ['cpu', 'gpu']) for (const water of [false, true]) checkThermalMaterial(true, backend, water)
  const parameters = ['leaf.vcmax', 'leaf.ballBerrySlope', 'ground.surfaceResistance', 'ground.thermalConductivity']
  const hashes = new Map()
  let cpuTemperatures
  // 对指定面元求解器验证后端、故障恢复及可选切线结果。
  const check = (solver, suffix, backend, fault = '', sensitivity = false) => {
    const name = `${solver}-${suffix}`
    if (caseFilter && !caseFilter.has(name)) return
    const base = CASES.find((item) => item.name === solver)
    const expected = fault && suffix !== 'hybrid' ? 'cpu' : backend
    // 断言未满足时抛出当前检查的诊断信息。
    const assert = (condition, message) => { if (!condition) throw new Error(message) }
    try {
      const actual = runCase({ ...base, name, backend, env: {
        STREAM_ENGINE_FACET_GPU_FAIL: fault, STREAM_ENGINE_FACET_SENSITIVITY: sensitivity ? parameters.join(',') : '',
        STREAM_ENGINE_FACET_ENERGY_BACKEND: '',
        STREAM_ENGINE_FACET_VALIDATE_ENERGY: solver === 'faceteb' && suffix === 'audit' ? '2' : '',
        STREAM_ENGINE_FACET_VALIDATE_SPECTRAL: solver === 'facetrt' && suffix === 'audit' ? '1' : '',
        STREAM_ENGINE_FACET_IMAGE_GPU_FAIL: suffix === 'image' ? '1' : ''
      // 在基础场景覆盖项之后设置面元检查条件。
      }, override(project) {
        base.override(project)
        const { objects, control } = project.configuration
        for (const item of objects.items) Object.assign(item, { positionFile: '', instanceCount: 1 })
        if (sensitivity) control.facetSensitivityIterations = 2
      } })
      const dir = join(WORK_ROOT, name, 'output')
      const log = readFileSync(join(WORK_ROOT, name, 'run.log'), 'utf8')
      assert([0, 2].includes(actual.exitCode), `退出码 ${actual.exitCode}，见 ${name}/run.log`)
      const reports = [...log.matchAll(/^STREAM_ENGINE_BACKEND\t(.+)$/gm)].map((m) => JSON.parse(m[1]))
      const last = reports.at(-1)
      assert(last?.requested === backend && last?.kind === expected, `实际后端不符：${JSON.stringify(last)}`)
      if (fault) assert(log.includes(`injected GPU failure: ${fault}`) && last.fallback, '没有触发或记录指定的故障')
      if (suffix === 'image') assert(log.includes('GPU facet imaging failed'), '未触发成像故障')
      const binary = actual.products.find((p) => p.name === `${solver}.bin`)
      assert(binary?.bytes && actual.products.some((p) => p.name.endsWith('.tif')), '缺少主产品或传感器影像')
      if (solver === 'faceteb') {
        const index = JSON.parse(readFileSync(join(dir, 'faceteb_run.json'), 'utf8'))
        assert(index.completed.map((item) => item.node).join() === '12,13,14', '节点丢失、重复或顺序错误')
        const energy = suffix === 'hybrid' ? 'cpu' : expected
        assert(index.execution.radiation === expected && index.execution.energyBalance === energy && last.energy === energy, '辐射或能量后端不符')
        if (suffix === 'audit') assert(index.energyVerification?.status === 'PASS' && index.energyVerification.updates > 0, '影子校验未通过')
        assert(actual.products.filter((p) => p.name.endsWith('.tif')).length === 3, '缺少节点影像')
        const { temperature, facetCount } = JSON.parse(readFileSync(join(dir, 'faceteb.json'), 'utf8'))
        const raw = readFileSync(join(dir, 'faceteb.bin'))
        const values = Array.from({ length: temperature.length }, (_, i) => raw.readFloatLE(temperature.offset + i * 4))
        assert(values.length === 2 * facetCount && values.every(Number.isFinite), '主结果温度缺失或非有限')
        if (suffix === 'cpu') cpuTemperatures = values
        // 001 单株：CPU 栅格和 GPU 光线查询的可见性不同；中途切换也要保持末节点温度连续。
        if (cpuTemperatures) assert(values.length === cpuTemperatures.length && values.every((t, i) => Math.abs(t - cpuTemperatures[i]) < 0.05), '与 CPU 的末节点温差超过 0.05 K')
        if (fault.endsWith(':2')) {
          assert(reports[0].energy === 'gpu' && index.backendHistory?.[0]?.node === 13, '未在第二个节点从 GPU 切换')
        }
        if (sensitivity) for (const item of index.completed) {
          const result = item.sensitivity
          assert(result?.backend === expected && result.parameters.map((p) => p.parameter).join() === parameters.join(), '缺少敏感度参数')
          const data = readFileSync(join(dir, result.file))
          const stride = item.energyTotalFacets * 2 * 7 * 4
          assert(data.length === stride * parameters.length, '敏感度记录布局不符')
          for (let i = 0; i < data.length; i += 4) assert(Number.isFinite(data.readFloatLE(i)), '敏感度含非有限值')
          assert(result.parameters.every((p) => p.perturbedFacets > 0) && data.some((x) => x !== 0), '未扰动有效面元')
        }
      }
      const key = `${solver}-${expected}`
      if (suffix === backend) hashes.set(key, binary.sha256)
      else if ((sensitivity || suffix === 'fallback' || suffix === 'audit') && hashes.has(key)) {
        assert(binary.sha256 === hashes.get(key), '主产品与同后端无扰动对照不同')
      }
      record('cases', name, true, `${actual.seconds} s，${expected}`)
    } catch (error) { record('cases', name, false, error.message) }
  }
  check('facetrt', 'cpu', 'cpu')
  check('facetrt', 'fallback', 'gpu', 'rt:1')
  check('facetrt', 'gpu', 'gpu')
  check('facetrt', 'audit', 'gpu')
  check('facetrt', 'image', 'gpu')
  check('faceteb', 'cpu', 'cpu')
  check('faceteb', 'fallback', 'gpu', 'eb-init:1')
  check('faceteb', 'recover', 'gpu', 'eb-energy:2')
  check('faceteb', 'sunlit', 'auto', 'eb-sunlit:2')
  check('faceteb', 'shortwave', 'gpu', 'eb-shortwave:2')
  check('faceteb', 'gpu', 'gpu')
  check('faceteb', 'hybrid', 'gpu', 'eb-kernel:1')
  check('faceteb', 'image', 'gpu')
  check('faceteb', 'audit', 'gpu')
  check('faceteb', 'cpu-sensitivity', 'cpu', '', true)
  check('faceteb', 'gpu-sensitivity', 'gpu', '', true)
}

// 固定表温和深层边界，仅改变 depth 首节点土温剖面。裸土和有冠层是两条原生初始化路径。
function checkSoilProfile(backend, canopy) {
  const name = `voxeleb-profile-${canopy ? 'canopy' : 'bare'}-${backend}`
  if (caseFilter && !caseFilter.has(name)) return
  try {
    const [cold, warm] = [280, 305].map(temperature => {
      const id = `${name}-${temperature}`
      const actual = runCase({ name: id, kind: 'scene', mode: 'eVoxelEB', backend, threads: 8,
        project: 'tests/001-maize/crop_gpp_npp/project.json', override(project) {
          RASTER_BASE(project, 24, 25)
          const c = project.configuration
          if (!canopy) c.objects = { count: 0, names: [], items: [] }
          Object.assign(c.control, { soilHeatMethod: 'depth', radiationSolver: 'traditional', periodicTraversalCount: 0 })
          Object.assign(c.meteo, { Tsold: 300, soilTemperatureProfile: [{ depth: 0.035, temperature }, { depth: 1.775, temperature: 295 }] })
        } })
      requireSceneBackend(id, backend)
      const files = actual.products.filter(p => /\.tif$/i.test(p.name))
      if (actual.exitCode !== 0 || files.length !== 1) throw new Error(`${id}：${actual.logTail.slice(-340)}`)
      const { width, height, bands, data } = readFloatTiff(join(WORK_ROOT, id, 'output', files[0].name))
      if (bands !== 3 || !width || !height) throw new Error(`${id}：三波段影像无效`)
      const thermal = data.subarray(2 * width * height)
      return thermal.reduce((sum, v) => sum + v, 0) / thermal.length
    })
    record('cases', name, cold > 175 && warm < 380 && warm - cold > 0.05, `冷/暖剖面平均亮温 ${cold}/${warm} K`)
  } catch (error) { record('cases', name, false, error.message) }
}

// 复用 001 场景，只改运行时配置。独立于普通基线，严格检查实际后端，不能用软件 Vulkan 冒充原生 CPU。
function voxelChecks() {
  for (const backend of ['cpu', 'gpu']) for (const canopy of [false, true]) checkSoilProfile(backend, canopy)
  checkUrbanRoad(false, 'gpu')
  checkUrbanRoadFlow('basic')
  checkUrbanRoadFlow('enhanced')
  for (const water of [false, true]) checkThermalMaterial(false, 'gpu', water)
  const refs = new Map()
  // 栅格初值应按水柱 θs 限幅，而不是先被较干的背景材质截断。
  for (const backend of ['cpu', 'gpu']) {
    const name = `voxeleb-water-saturation-${backend}`
    if (caseFilter && !caseFilter.has(name)) continue
    try {
      const actual = runCase({ name, kind: 'scene', mode: 'eVoxelEB', backend, threads: 4,
        project: 'tests/001-maize/crop_gpp_npp/project.json', override(project) {
          SOIL_WATER(project)
          RASTER_BASE(project, 24, 25)
          const c = project.configuration
          Object.assign(c.sensor, { process: true, energyProcess: true })
          Object.assign(c.scene.soilWater, { saturation: 0.6, initialTheta: [0.25, 0.20, 0.20], inputs: [] })
          c.scene.soilMoisture = { source: 'constant', value: 0.52 }
          c.materials.find(m => m.name === c.scene.background.materialName).params.Satwater = 0.4
        } })
      if (![0, 2].includes(actual.exitCode)) throw new Error(actual.logTail.slice(-340))
      requireSceneBackend(name, backend)
      const records = soilWaterRecords(name)
      const { data, width, height, bands } = readFloatTiff(join(WORK_ROOT, name, 'output', 'surface_rasters.tif'))
      const storage = records[0]?.storageBeforeMm
      const expected = 1000 * (0.52 * 0.1 + 0.52 * (0.20 / 0.25) * 2.9)
      const ok = records.length === 1 && Math.abs(storage - expected) < 0.001 && width * height > 0 && bands === 2 &&
        data.every(x => Math.abs(x - 0.52) < 1e-6)
      record('cases', name, ok, `实用 θ=${data[width * height]}，初始储水 ${storage} / ${expected} mm`)
    } catch (error) { record('cases', name, false, error.message) }
  }
  // 0.05 是 BSM 的光学限幅，不是栅格含水量的饱和下限。
  for (const backend of ['cpu', 'gpu']) {
    const name = `voxeleb-low-saturation-${backend}`
    if (caseFilter && !caseFilter.has(name)) continue
    try {
      const actual = runCase({ name, kind: 'scene', mode: 'eVoxelEB', backend, threads: 4,
        project: 'tests/001-maize/crop_gpp_npp/project.json',
        override(project) {
          RASTER_BASE(project, 22, 23)
          const c = project.configuration
          c.objects = { count: 0, names: [], items: [] }
          c.scene.soilMoisture = { source: 'constant', value: 0.04 }
          Object.assign(c.materials.find(m => m.name === c.scene.background.materialName).params, { SMC: 0.02, Satwater: 0.03 })
        } })
      if (![0, 2].includes(actual.exitCode)) throw new Error(actual.logTail.slice(-340))
      requireSceneBackend(name, backend)
      const { data, width, height, bands } = readFloatTiff(join(WORK_ROOT, name, 'output', 'surface_rasters.tif'))
      const plane = width * height
      const ok = bands === 2 && plane > 0 && data.every((x, i) => Math.abs(x - (i < plane ? 0.04 : 0.03)) < 1e-6)
      record('cases', name, ok, `输入 ${data[0]}，应用 ${data[plane]}，应为 0.03`)
    } catch (error) { record('cases', name, false, error.message) }
  }
  // 保持材质 stress=0，隔离根层 β 对 g0 的作用；完全干旱应接近阻抗上限而非仍按 g0=0.01 蒸腾。
  for (const backend of ['cpu', 'gpu']) {
    const name = `voxeleb-root-stress-${backend}`
    if (caseFilter && !caseFilter.has(name)) continue
    try {
      const [dry, wet] = [0.05, 0.30].map(theta => {
        const id = `${name}-${theta}`
        const actual = runCase({ name: id, kind: 'scene', mode: 'eVoxelEB', backend, threads: 4,
          project: 'tests/001-maize/crop_gpp_npp/project.json',
          override(project) {
            SOIL_WATER(project)
            const c = project.configuration
            Object.assign(c.scene.soilWater, { initialTheta: [theta, theta, theta], inputs: [] })
            Object.assign(c.meteo, { start: 24, end: 25 })
            Object.assign(c.control, { samples: 4, radiationSolver: 'traditional', photosynthesisModel: 'collatz' })
            Object.assign(c.sensor, { x: 32, y: 32, process: true, energyProcess: true })
            Object.assign(c.materials.find(m => m.name === 'leaf_c4').params, { stressfactor: 0, BallBerry: 0.01 })
          } })
        if (![0, 2].includes(actual.exitCode) || soilWaterRecords(id).length !== 1) throw new Error(`${id}：${actual.logTail.slice(-340)}`)
        requireSceneBackend(id, backend)
        const dir = join(WORK_ROOT, id, 'output', 'diagnostics')
        const file = readdirSync(dir).find(f => /^physiology_node=24.*\.json$/.test(f))
        if (!file) throw new Error(`${id}：缺少生理诊断`)
        const d = JSON.parse(readFileSync(join(dir, file)))
        const rs = d.fields.find(f => f.id === 'rssShaded')
        if (!d.valid || !d.vegetationCount || rs?.finiteCount !== d.vegetationCount) throw new Error(`${id}：无有效气孔阻抗`)
        return rs.mean
      })
      record('cases', name, dry > 5e5 && dry <= 625001 && wet > 3000 && wet < 6000, `阴叶气孔阻抗 β=0/1：${dry}/${wet} s m⁻¹`)
    } catch (error) { record('cases', name, false, error.message) }
  }
  // 同一裸土的 BSM 与材质给出不同 θ：影像应随材质，缺少材质 θ 才跟随光谱。
  for (const backend of ['cpu', 'gpu']) {
    const name = `voxelrt-soil-binding-${backend}`
    if (caseFilter && !caseFilter.has(name)) continue
    try {
      const [wet, conflict, dry, explicitDry] = [[0.35, 0.35], [0.35, 0.08], [undefined, 0.08], [0.08, 0.08]].map(([smc, bsm], index) => {
        const id = `${name}-${index}`
        const actual = runCase({ name: id, kind: 'scene', mode: 'eVoxelRT', forceMode: true,
          project: 'tests/001-maize/crop_gpp_npp/project.json', backend, threads: 4,
          override({ configuration: c }) {
            c.objects = { count: 0, names: [], items: [] }
            const bg = c.scene.background
            c.materials.find(m => m.name === bg.materialName).params.SMC = smc
            c.spectra.find(s => s.name === bg.spectralName).params.SMC = bsm
            Object.assign(c.sensor, { bands: '560 842 1610', x: 32, y: 32, principalPlane: false, hemisphere: false,
              image: true, process: false, radiationProcess: false, energyProcess: false })
            Object.assign(c.control, { samples: 4, periodicTraversalCount: 0, radiationSolver: 'traditional' })
          } })
        const files = actual.products.filter(p => /\.tif$/i.test(p.name))
        if (actual.exitCode !== 0 || files.length !== 1) throw new Error(`${id}：${actual.logTail.slice(-340)}`)
        requireSceneBackend(id, backend)
        return readFloatTiff(join(WORK_ROOT, id, 'output', files[0].name)).data
      })
      if (!wet.length || [conflict, dry, explicitDry].some(data => data.length !== wet.length)) throw new Error('土壤影像尺寸不一致')
      let contrast = 0, error = 0
      for (let i = 0; i < wet.length; ++i) {
        contrast = Math.max(contrast, Math.abs(wet[i] - dry[i]))
        error = Math.max(error, Math.abs(wet[i] - conflict[i]), Math.abs(dry[i] - explicitDry[i]))
      }
      record('cases', name, Number.isFinite(contrast) && contrast > 1e-3 && error < 1e-6, `干湿对比 ${contrast}，绑定误差 ${error}`)
    } catch (error) { record('cases', name, false, error.message) }
  }
  // 固定太阳天顶角 60°，用冠层阴影区分直射和天空响应。仅比对光学波段：
  // d=0.8 的水平面输入应等于两端影像按 80:20 线性叠加，而非按法向权重得到的 2:1。
  for (const backend of ['cpu', 'gpu']) {
    const name = `voxelrt-horizontal-${backend}`
    if (caseFilter && !caseFilter.has(name)) continue
    try {
      const [sky, beam, mixed] = [0, 1, 0.8].map(d => {
        const id = `${name}-${d}`
        const actual = runCase({ name: id, kind: 'scene', mode: 'eVoxelRT', forceMode: true,
          project: 'tests/001-maize/crop_gpp_npp/project.json', backend, threads: 4,
          override({ configuration: { light, sensor, control } }) {
            Object.assign(light, { zenith: 60, direct: d, diffuse: 1 - d })
            Object.assign(sensor, { bands: '560 842', x: 64, y: 64, principalPlane: false, hemisphere: false,
              image: true, process: false, radiationProcess: false, energyProcess: false })
            Object.assign(control, { samples: 4, periodicTraversalCount: 0, radiationSolver: 'accelerated' })
          } })
        const files = actual.products.filter(p => /\.tif$/i.test(p.name))
        if (actual.exitCode !== 0 || files.length !== 1) throw new Error(`${id}：${actual.logTail.slice(-340)}`)
        requireSceneBackend(id, backend)
        return readFloatTiff(join(WORK_ROOT, id, 'output', files[0].name)).data
      })
      if (mixed.length !== sky.length || mixed.length !== beam.length) throw new Error('直散影像尺寸不一致')
      let contrast = 0, error = 0
      for (let i = 0; i < mixed.length; ++i) {
        if (![sky[i], beam[i], mixed[i]].every(Number.isFinite)) throw new Error(`非有限值：${i}`)
        contrast = Math.max(contrast, Math.abs(beam[i] - sky[i]))
        error = Math.max(error, Math.abs(mixed[i] - (0.8 * beam[i] + 0.2 * sky[i])))
      }
      record('cases', name, contrast > 0.01 && error < 1e-4, `直散对比 ${contrast}，水平面混合最大误差 ${error}`)
    } catch (error) { record('cases', name, false, error.message) }
  }
  // 按模式、线程数及变体检查体元运行结果。
  const check = (mode, variant, backend, threads, { fault = '', views = false, method = 'surface', history = 'full', hapke = false, nodes = 1 } = {}) => {
    const rt = mode === 'voxelrt'
    const mixed = variant.startsWith('mixed')
    const buildings = mixed || variant.startsWith('buildings')
    const canopy = mixed || variant.startsWith('canopy')
    const rotated = variant.startsWith('canopy-rot') || mixed
    const fluid = variant.startsWith('fluid')
    const mesa = variant === 'software' || variant === 'software-retry'
    const projectBackend = variant.startsWith('project-')
    const name = `${mode}-${variant}`
    if (caseFilter && !caseFilter.has(name)) return
    // 未满足预期时中止当前检查并报告原因。
    const assert = (condition, message) => { if (!condition) throw new Error(message) }
    try {
      const actual = runCase({ name, kind: 'scene', mode: rt ? 'eVoxelRT' : 'eVoxelEB', forceMode: true,
        project: buildings ? 'tests/003-urban/urban_block/project.json' : 'tests/001-maize/crop_gpp_npp/project.json', backend, threads,
        projectBackend,
        env: { STREAM_ENGINE_VOXEL_GPU_FAIL: fault, STREAM_ENGINE_VOXEL_GROUPS_X: '7',
          STREAM_ENGINE_COMPUTE_BACKEND: '',
          STREAM_ENGINE_VOXEL_DIRROT: rotated ? 'rot' : 'legacy',
          STREAM_ENGINE_VOXEL_PATH_CACHE_MB: variant === 'canopy-no-cache' ? '0' : '512' },
        // 将选定体元变体写入场景、气象和控制配置。
        override(project) {
          const { scene, sensor, control, meteo } = project.configuration
          if (buildings) {
            const items = project.configuration.objects.items.filter((item) => mixed || item.type === 'Building')
            project.configuration.objects = { count: items.length, names: items.map((item) => item.name), items }
            Object.assign(control, { voxelCpuExperimentalOpaqueObjects: true, periodicTraversalCount: 0 })
          } else if (!canopy) project.configuration.objects = { count: 0, names: [], items: [] }
          if (canopy) Object.assign(control, { voxelCollisionOrders: 2, periodicTraversalCount: 0,
            photosynthesisModel: variant.startsWith('canopy-md12') ? 'md12' : 'collatz' })
          if (fluid) Object.assign(project.configuration.fluid, { enabled: true, localExchange: true, timeStep: 30, voxelSize: 2 })
          Object.assign(scene.background, { soilEmissivityModel: hapke ? 'hapke' : 'constant', angularEffectStrength: hapke ? 1 : 0 })
          Object.assign(sensor, { bands: '560 842 3800 10500', x: 64, y: 64, principalPlane: views, hemisphere: false,
            image: true, temperature: true, process: canopy && !rt, radiationProcess: canopy && !rt, energyProcess: canopy && !rt })
          Object.assign(control, { samples: 4, soilHeatMethod: method, soilInertiaHistory: history,
            radiationSolver: variant === 'project-accelerated' ? 'accelerated' : 'traditional' })
          // 原生 CPU 可降级求解器，但不得悄悄丢掉周期边界，后者必须拒绝或换用软件 Vulkan。
          if (variant === 'project-reject' || variant === 'software-retry') control.periodicTraversalCount = 1
          if (projectBackend) Object.assign(control, { computeBackend: backend === 'cpu' ? 'native-cpu' : backend, cpuThreads: threads })
          const start = canopy && !rt ? 24 : 12
          Object.assign(meteo, { start, end: start + nodes })
        } })
      const log = readFileSync(join(WORK_ROOT, name, 'run.log'), 'utf8')
      if (variant === 'project-reject') {
        assert(actual.exitCode === 4 && /periodic edges/i.test(log) && !log.includes('STREAM_ENGINE_BACKEND\t') &&
          !actual.products.some(p => /\.tif$/i.test(p.name)), `显式原生请求不应静默改后端：${actual.logTail.slice(-340)}`)
        record('cases', name, true, '显式原生不支持周期边界，未替换物理或设备')
        return
      }
      assert([0, 2].includes(actual.exitCode), `退出码 ${actual.exitCode}，见 ${name}/run.log：${actual.logTail.slice(-340)}`)
      const report = [...log.matchAll(/^STREAM_ENGINE_BACKEND\t(.+)$/gm)].map((m) => JSON.parse(m[1])).at(-1)
      const native = backend === 'cpu' || (!!fault && !mesa)
      assert(report?.implementation === (native ? 'native-cpu' : mesa ? 'vk-cpu' : 'vulkan'), `后端不符：${JSON.stringify(report)}`)
      assert(report.requested === backend && (!native || report.threads === threads), '计算请求或线程预算不符')
      if (variant === 'project-accelerated') {
        assert(report.fallback.includes('radiationSolver accelerated -> traditional'), '未标注原生 CPU 求解器降级')
        assert(log.includes('"radiationSolver":"traditional"'), '未记录实际执行的辐射求解器')
      }
      if (mesa && fault) assert(report.fallback.includes('native CPU unavailable'), '未记录原生 CPU 限制')
      if (fluid && native) assert(log.includes('fluid=D3Q19'), '未实际执行流场计算')
      if (native && !rt && !canopy && method === 'surface') assert(log.includes(`method=1`) && log.includes(`soilInertiaHistory=${history}`), '未实际执行指定热历史')
      if (fault) assert(report.fallback.includes('injected voxel GPU'), '注入故障未记录')
      const files = actual.products.filter((p) => /\.tif$/i.test(p.name))
      assert(files.length === (views ? 61 : 1) * nodes, `输出影像数 ${files.length} 不符`)
      if (native && canopy) {
        assert(log.includes('turbid canopy'), '没有求解植被体元')
        if (variant === 'canopy-no-cache') assert(log.includes('VOXEL_PATH_CACHE\tbytes=0\tlimit=0'), '未执行无缓存求解')
        if (!rt) assert(log.includes(`leafModel=${variant.startsWith('canopy-md12') ? 1 : 0}`) && log.includes('VOXELEB_CANOPY'), '叶片生理核或能量平衡未执行')
      }
      const key = [mode, views, method, history, hapke, nodes, buildings, fluid, canopy, rotated, variant.startsWith('canopy-md12')].join(':')
      const ref = refs.get(key)
      if (backend === 'cpu' && (threads === 1 || !ref)) refs.set(key, { name, files })
      if (canopy && !rt) {
        const diagnostic = join(WORK_ROOT, name, 'output', 'diagnostics')
        const physiology = readdirSync(diagnostic).filter(f => /^physiology_node=.*\.json$/.test(f))
        assert(physiology.length === nodes, '叶片生理诊断时次数量不符')
        for (const file of physiology) {
          const d = JSON.parse(readFileSync(join(diagnostic, file)))
          if (native) {
            for (const prefix of ['energy_balance', 'scattering']) {
              const summary = JSON.parse(readFileSync(join(diagnostic, `${prefix}_node=${d.node}.json`)))
              assert(summary.backend === 'native-cpu', `诊断仍引用其他后端 ${prefix} ${d.node}`)
            }
          }
          const gpp = d.fields.find(f => f.id === 'gppSunlit')
          assert(d.valid && d.vegetationCount > 0 && gpp.finiteCount === d.vegetationCount && gpp.mean > 0, `叶片生理无效 ${file}`)
          const eb = JSON.parse(readFileSync(join(diagnostic, file.replace('physiology_', 'energy_balance_'))))
          assert(eb.temperatureIterations > 0 && eb.finalStateRefreshed, '未完成温度迭代或最终状态刷新')
          if (!ref) continue
          const base = join(WORK_ROOT, ref.name, 'output', 'diagnostics')
          if (native) assert(readFileSync(join(base, d.dataFile)).equals(readFileSync(join(diagnostic, d.dataFile))), `跨线程生理结果不一致 ${file}`)
          else {
            const prior = JSON.parse(readFileSync(join(base, file)))
            const mean = prior.fields.find(f => f.id === 'gppSunlit').mean
            assert(Math.abs(mean - gpp.mean) < 0.05, `阳叶 GPP 平均值超差 ${mean} / ${gpp.mean}`)
          }
        }
      }
      const maxima = [0, 0, 0, 0]
      for (const file of files) {
        const a = readFloatTiff(join(WORK_ROOT, name, 'output', file.name))
        assert(a.bands === 4 && a.data.some((x) => x > 0), `无有效影像 ${file.name}`)
        if (!ref) continue
        const target = ref.files.find((x) => x.name === file.name)
        assert(target, `影像名不匹配 ${file.name}`)
        if (native) assert(file.sha256 === target.sha256, `与单线程影像不一致 ${file.name}`)
        else {
          const b = readFloatTiff(join(WORK_ROOT, ref.name, 'output', file.name))
          assert(a.width === b.width && a.height === b.height && a.bands === b.bands, '影像维度不符')
          for (let i = 0; i < a.data.length; i++) {
            assert(Number.isFinite(a.data[i]) === Number.isFinite(b.data[i]), '有效像元掩膜不一致')
            if (!Number.isFinite(a.data[i])) continue
            const band = Math.floor(i / (a.width * a.height))
            maxima[band] = Math.max(maxima[band], Math.abs(a.data[i] - b.data[i]))
          }
        }
      }
      // 仅用于这些固定的跨后端算例；不同射线求交与能量停止点不要求逐位一致。
      if (!native && ref) {
        // legacy 的正弦哈希依赖平台浮点实现；另以 rot 的整数哈希作严格的冠层对照。
        const optical = buildings ? 0.005 : canopy ? (rotated ? 0.0002 : 0.01) : hapke ? 0.005 : 1e-4
        const thermal = buildings ? 0.25 : canopy ? (rotated ? 0.01 : 0.1) : rt ? 0.02 : 0.1
        assert(maxima.every((delta, band) => delta <= (band < 2 ? optical : thermal)), `跨后端差异超过限值：${maxima.join('/')}`)
      }
      record('cases', name, true, `${report.implementation}，${files.length} 幅，${actual.seconds} s${!native && ref ? `，各波段最大差 ${maxima.join('/')}` : ''}`)
    } catch (error) { record('cases', name, false, error.message) }
  }
  for (const mode of ['voxelrt', 'voxeleb']) {
    check(mode, 'serial', 'cpu', 1)
    check(mode, 'parallel', 'cpu', 8)
    // Workbench/server launches the project without command-line backend or thread overrides.
    check(mode, 'project-native', 'cpu', 3)
    check(mode, 'project-accelerated', 'cpu', 3)
    check(mode, 'project-auto', 'auto', 3, { fault: 'init' })
    check(mode, 'project-reject', 'cpu', 3)
    check(mode, 'gpu', 'gpu', 8)
    check(mode, 'init', 'auto', 8, { fault: 'init' })
    check(mode, 'create', 'gpu', 8, { fault: 'create' })
    const multi = { views: true, hapke: true }
    check(mode, 'views1', 'cpu', 1, multi)
    check(mode, 'views8', 'cpu', 8, multi)
    check(mode, 'views-gpu', 'gpu', 8, multi)
  }
  check('voxelrt', 'recover', 'gpu', 8, { views: true, hapke: true, fault: 'rt:2' })
  for (const history of ['truncated', 'full']) {
    check('voxeleb', `${history}1`, 'cpu', 1, { nodes: 12, history })
    check('voxeleb', `${history}8`, 'cpu', 8, { nodes: 12, history })
    check('voxeleb', `${history}-gpu`, 'gpu', 8, { nodes: 12, history })
  }
  check('voxeleb', 'recover', 'gpu', 8, { nodes: 12, fault: 'eb:2' })
  for (const [backend, threads] of [['cpu', 1], ['cpu', 8], ['gpu', 8]]) {
    check('voxelrt', `buildings-${backend}${threads}`, backend, threads)
    check('voxelrt', `canopy-${backend}${threads}`, backend, threads)
    check('voxelrt', `canopy-rot-${backend}${threads}`, backend, threads)
    if (threads === 8) check('voxelrt', `mixed-${backend}${threads}`, backend, threads)
    check('voxeleb', `fluid-${backend}${threads}`, backend, threads, { method: 'depth' })
    check('voxeleb', `canopy-${backend}${threads}`, backend, threads, { nodes: 2 })
    check('voxeleb', `canopy-md12-${backend}${threads}`, backend, threads, { nodes: 2 })
  }
  check('voxeleb', 'canopy-recover', 'gpu', 8, { nodes: 2, fault: 'eb:2' })
  if (caseFilter?.has('voxeleb-canopy-no-cache')) check('voxeleb', 'canopy-no-cache', 'cpu', 16, { nodes: 2 })
  check('voxelrt', 'software', 'vk-cpu', 8)
  check('voxelrt', 'software-retry', 'gpu', 8, { fault: 'create' })
  // Explicit long check: 001 unchanged, 47 half-hour nodes, 16 samples, full process output.
  for (const day of ['voxeleb-canopy-day', 'voxeleb-canopy-day-neutral', 'voxeleb-canopy-sunset']) if (caseFilter?.has(day)) {
    const sunset = day.endsWith('-sunset')
    try {
      const results = ['cpu', 'gpu'].map((backend) => {
        const name = `${day}-${backend}`
        const actual = runCase({ ...CASES.find((c) => c.name === 'crop'), name, backend, threads: 16,
          // 根据日期变体选择中性条件等覆盖参数。
          override(project) {
            if (day.endsWith('-neutral')) project.configuration.control.stabilityCorrection = false
            if (sunset) Object.assign(project.configuration.meteo, { start: 38, end: 39 })
          } })
        const log = readFileSync(join(WORK_ROOT, name, 'run.log'), 'utf8')
        const report = [...log.matchAll(/^STREAM_ENGINE_BACKEND\t(.+)$/gm)].map(m => JSON.parse(m[1])).at(-1)
        if (![0, 2].includes(actual.exitCode) || report?.implementation !== (backend === 'cpu' ? 'native-cpu' : 'vulkan'))
          throw new Error(`${name} 后端或退出异常：${actual.logTail.slice(-360)}`)
        return { actual, path: join(WORK_ROOT, name, 'output') }
      })
      const products = results[0].actual.products.filter(p => /\.tif$/i.test(p.name))
      const delta = Array(6).fill(0)
      if (products.length !== (sunset ? 1 : 47) || products.length !== results[1].actual.products.filter(p => /\.tif$/i.test(p.name)).length)
        throw new Error(`完整时序产品数异常：${products.length}`)
      for (const file of products) {
        const [a, b] = results.map(r => readFloatTiff(join(r.path, file.name)))
        if (a.bands !== 6 || a.width !== 256 || a.height !== 256 || a.data.length !== b.data.length) throw new Error(file.name)
        for (let i = 0; i < a.data.length; ++i) {
          const k = Math.floor(i / (a.width * a.height))
          const error = Math.abs(a.data[i] - b.data[i])
          if (!Number.isFinite(error)) throw new Error(`非有限影像 ${file.name}`)
          delta[k] = Math.max(delta[k], error)
        }
      }
      record('cases', day, delta.every((x, k) => x <= (k === 5 ? 0.1 : 0.005)),
        `${products.length} 时次，CPU/GPU ${results.map(r => r.actual.seconds).join('/')} s，最大差 ${delta.join('/')}`)
    } catch (error) { record('cases', day, false, error.message) }
  }
}

// 按命令行选项分派专项检查或普通动态案例。
function dynamic() {
  if (args.has('--voxel-checks')) return voxelChecks()
  if (args.has('--facet-checks')) return facetChecks()
  if (!existsSync(ENGINE)) {
    record('cases', '引擎可执行', false, `找不到 ${posix(relative(ROOT, ENGINE))}，先运行 npm run build:engine`)
    return
  }
  const engineSha = createHash('sha256').update(readFileSync(ENGINE)).digest('hex')
  const baseline = existsSync(BASELINE_FILE) ? JSON.parse(readFileSync(BASELINE_FILE, 'utf8')) : null
  if (baseline && baseline.engine?.sha256 && baseline.engine.sha256 !== engineSha) {
    console.log(`NOTE  引擎已重建（sha256 ${baseline.engine.sha256.slice(0, 8)} → ${engineSha.slice(0, 8)}），数值变化需确认后用 --update-baseline 更新`)
  }
  if (caseFilter) {
    const validNames = new Set(CASES.map((entry) => entry.name))
    const unknown = [...caseFilter].filter((name) => !validNames.has(name))
    if (unknown.length) {
      record('cases', '--cases 参数', false, `未知算例：${unknown.join('、')}（可选：${[...validNames].join(', ')}）`)
      return
    }
  }
  const collected = {}
  let matchedCases = 0
  for (const entry of CASES) {
    if (caseFilter && !caseFilter.has(entry.name)) continue
    matchedCases += 1
    let actual
    try {
      console.log(`\n--- 运行 ${entry.name}（${entry.project}）---`)
      actual = runCase(entry)
    } catch (error) {
      record('cases', entry.name, false, error.message)
      continue
    }
    collected[entry.name] = actual
    console.log(`     退出码 ${actual.exitCode}，${actual.seconds} s，产品 ${actual.products.length} 个${actual.backend ? `，后端 ${actual.backend}` : ''}`)
    if (staticOnly) continue
    if (entry.urbanSnow) {
      try {
        const dir = join(WORK_ROOT, entry.name, 'output')
        const urban = readFloatTiff(join(dir, 'urban_components.tif'))
        const flux = readFloatTiff(join(dir, 'eb_fluxes.tif'))
        const summary = JSON.parse(readFileSync(join(dir, 'scene_summary.json'), 'utf8'))
        const n = urban.width * urban.height
        let count = 0, melted = 0, maxStreet = 0, maxRoof = 0, bad = 0, converged = 0, worst = 0
        for (let i = 0; i < n; i++) {
          if (!(urban.data[i] >= 175)) continue
          count++
          maxRoof = Math.max(maxRoof, urban.data[i])
          maxStreet = Math.max(maxStreet, urban.data[4 * n + i], urban.data[5 * n + i])
          if (entry.meltOff) continue
          const melt = flux.data[18 * n + i]
          if (!Number.isFinite(melt) || melt < 0) bad++
          if (melt > 0) melted++
          if (flux.data[5 * n + i] === 1) {
            converged++
            const balance = flux.data[i] - flux.data[n + i] - flux.data[2 * n + i] - flux.data[3 * n + i] - melt
            worst = Math.max(worst, Math.abs(balance))
          }
        }
        if (entry.meltOff) {
          const ok = [0, 2].includes(actual.exitCode) && urban.bands === 8 && flux.bands === 18 && count > 0 &&
            summary.temperature.iceMelt === false && maxStreet > 273.16
          record('cases', entry.name, ok, `关闭融雪：街道最高 ${maxStreet} K，通量 ${flux.bands} 波段`)
          continue
        }
        const ok = [0, 2].includes(actual.exitCode) && urban.bands === 8 && flux.bands === 19 && count > 0 && !bad &&
          melted > 0 && summary.temperature.iceMeltPixels >= melted && maxStreet <= 273.151 && maxRoof > 273.16 &&
          converged / count >= 0.999 && worst <= 2 && (summary.execution?.energyBalance ?? 'cpu') === entry.backend &&
          (entry.backend !== 'gpu' || summary.execution.energyBalanceGpuPixels >= count)
        record('cases', entry.name, ok, `城市 ${count}，融化 ${melted}，非法融热 ${bad}，收敛 ${converged}（最大收支差 ${worst} W/m²），街道/屋顶最高 ${maxStreet}/${maxRoof} K`)
      } catch (e) { record('cases', entry.name, false, `${e.message} ${actual.logTail.slice(-200)}`) }
      continue
    }
    if (entry.raster) {
      // 2026-12-15：三维栅格参数算例不进基线，按自检与跨后端统计判据判定（参照算例须在同次运行中）。
      if (entry.raster.cross && !collected[entry.raster.cross]) { record('cases', entry.name, false, `需要同时运行 ${entry.raster.cross}`); continue }
      let result
      try { result = rasterProblems(entry) } catch (error) { result = { problems: [error.message], text: '' } }
      const log = readFileSync(join(WORK_ROOT, entry.name, 'run.log'), 'utf8')
      const report = [...log.matchAll(/^STREAM_ENGINE_BACKEND\t(.+)$/gm)].map((m) => { try { return JSON.parse(m[1]) } catch { return {} } }).at(-1)
      const expected = entry.backend === 'cpu' ? 'native-cpu' : 'vulkan'
      if (report?.implementation && report.implementation !== expected) result.problems.unshift(`后端 ${report.implementation}（应为 ${expected}）`)
      if (![0, 2].includes(actual.exitCode)) result.problems.unshift(`退出码 ${actual.exitCode}：${actual.logTail.slice(-300)}`)
      record('cases', entry.name, result.problems.length === 0,
        result.problems.length ? result.problems.slice(0, 6).join('；') : `无基线；${report?.implementation || ''}；${result.text}`)
      continue
    }
    if (entry.soilWater) {
      // 2026-12-15：逐体元土壤水柱算例不进基线（数值随后端变化），按自检与跨后端统计判据判定。
      if (entry.soilWaterCross && !collected[entry.soilWaterCross]) { record('cases', entry.name, false, `需要同时运行 ${entry.soilWaterCross}`); continue }
      // 2026-12-15：参照算例（soilWaterSame / terrainWater.compare / mmwaveSoil.cross）须在同次运行中。
      const needed = [entry.soilWaterSame, entry.terrainWater?.compare, entry.mmwaveSoil?.cross,
        entry.wetLeaf?.wet, entry.wetLeaf?.cpu?.wet, entry.wetLeaf?.cpu?.dry, entry.storm?.none,
        typeof entry.storm?.legacy === 'string' ? entry.storm.legacy : null,
        ...Object.values(entry.storm?.compare ?? {})].filter(Boolean)  // 2026-12-15 第三、四批
      const missing = needed.filter((name) => !collected[name])
      if (missing.length) { record('cases', entry.name, false, `需要同时运行 ${missing.join('、')}`); continue }
      const { problems, text: baseText } = soilWaterProblems(entry, entry.soilWaterNodes ?? 8)
      const extras = [soilWaterExtraProblems(entry)]
      if (entry.storm) extras.push(stormProblems(entry))
      if (entry.wetLeaf) extras.push(wetLeafProblems(entry))
      for (const extra of extras) problems.push(...extra.problems)
      const text = [baseText, ...extras.map((extra) => extra.text)].filter(Boolean).join('；')
      if (![0, 2].includes(actual.exitCode)) problems.unshift(`退出码 ${actual.exitCode}：${actual.logTail.slice(-300)}`)
      record('cases', entry.name, problems.length === 0, problems.length ? problems.slice(0, 6).join('；') : `无基线；${text}`)
      continue
    }
    if (entry.crossBackend) {
      // 跨后端算例不进基线：与同次运行的 CPU 算例逐像元比较（GPU 不可用时引擎回退 CPU，结果相同也算通过）。
      if (!collected[entry.crossBackend]) { record('cases', entry.name, false, `需要同时运行 ${entry.crossBackend}`); continue }
      const log = readFileSync(join(WORK_ROOT, entry.name, 'run.log'), 'utf8')
      const gpuPixels = Number((log.match(/"gpuPixels":(\d+)/) || [])[1] || 0)
      const ebPixels = Number((log.match(/"energyBalanceGpuPixels":(\d+)/) || [])[1] || 0)
      // 故障注入算例：显式 gpu 的回退写 warning，退出码可为 2（警告）；其余按 CPU 算例的退出码。
      const exitOk = actual.exitCode === collected[entry.crossBackend].exitCode || (entry.fault && actual.exitCode === 2)
      const problems = exitOk
        ? crossBackendProblems(entry.crossBackend, actual, entry.thermalTolerance, entry.energyBalance) : [`退出码 ${actual.exitCode}`]
      for (const pattern of entry.expectLog || []) if (!pattern.test(log)) problems.push(`日志缺少 ${pattern}`)
      if (entry.energyBalance && !ebPixels && gpuPixels) problems.push('能量平衡没有在 GPU 上求解（见 run.log 的 energyBalanceGpuFallback）')
      record('cases', entry.name, problems.length === 0,
        problems.length ? problems.slice(0, 6).join('；')
          : entry.fault ? entry.fault
          : gpuPixels ? `GPU ${gpuPixels} 像元${entry.energyBalance ? `（能量平衡 ${ebPixels} 像元）` : ''}，与 CPU 一致${entry.env?.STREAM_PIXELEB_VALIDATE ? '，影子校验已运行' : ''}` : 'GPU 不可用，已回退 CPU')
      delete collected[entry.name]
      continue
    }
    if (updateBaseline) {
      const ok = [0, 2].includes(actual.exitCode)
      if (!ok) delete collected[entry.name]
      record('cases', entry.name, ok, ok ? '已运行（基线更新）' : `退出码 ${actual.exitCode}，不写入基线`)
      continue
    }
    const expected = baseline?.cases?.[entry.name]
    if (!expected) { record('cases', entry.name, actual.exitCode === 0, '无基线（用 --update-baseline 建立）'); continue }
    const problems = compareCase(expected, actual)
    record('cases', entry.name, problems.length === 0, problems.slice(0, 6).join('；'))
  }
  if (matchedCases === 0) {
    record('cases', '--cases 参数', false, '没有匹配到任何算例')
    return
  }
  if (updateBaseline && !staticOnly) {
    if (failures > 0) {
      console.error(`\n存在 ${failures} 项失败，已中止写入 ${posix(relative(ROOT, BASELINE_FILE))}（避免污染基线）`)
      return
    }
    // 2026-12-15：逐体元土壤水柱算例只做自检与跨后端比较，不写入基线。
    for (const entry of CASES) if (entry.soilWater || entry.raster || entry.urbanSnow) delete collected[entry.name]
    const next = {
      version: 1,
      updatedAt: new Date().toISOString(),
      engine: { sha256: engineSha, bytes: statSync(ENGINE).size, builtAt: statSync(ENGINE).mtime.toISOString() },
      cases: { ...(baseline?.cases || {}), ...collected }
    }
    mkdirSync(dirname(BASELINE_FILE), { recursive: true })
    writeFileSync(BASELINE_FILE, JSON.stringify(next, null, 2) + '\n', 'utf8')
    console.log(`\n基线已写入 ${posix(relative(ROOT, BASELINE_FILE))}`)
  }
}

// --------------------------------------------------------------------------
console.log('StreamStudio 最小回归（tools/regression/run.mjs）\n')
checkSyntax()
checkSharedModules()
checkPackagingEntries()
const unit = await runUnitChecks()
record('static', `单元防退化检查（${unit.total} 项）`, unit.failures.length === 0, unit.failures.slice(0, 5).join('；'))
if (staticOnly) {
  console.log('\n--static-only：跳过引擎算例')
} else {
  dynamic()
}
console.log(`\n合计 ${failures} 项失败`)
if (failures) process.exitCode = 1
