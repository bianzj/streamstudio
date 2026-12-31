// ==========================================================================
// 文件：tools/run-multiscale-rt.mjs
// 功能：单场景三尺度正向辐射传输（FacetRT / VoxelRT / PixelRT）统一调度器。
//       读取一个三维场景 project.json，统一物理口径后生成唯一一份多模式 seproject.json
//       （包含 modes.facetrt、modes.voxelrt、modes.pixelrt），依次调用同一个
//       stream-engine.exe 执行三尺度模拟，并按光学算术平均 / 热红外 Planck 辐亮度平均
//       输出三尺度对比表（multiscale-summary.json / multiscale-summary.csv）。
//       仅本对照工具将规范化 light.direct 视为水平直射份额，再按三端实际约定写入；不改变普通工程入口。
// 健壮优先：任一尺度失败或降级不会中止其余尺度，始终写出已完成尺度的产物与汇总。
//
// 用法：
//   node tools/run-multiscale-rt.mjs <project.json> [选项]
//     --out <dir>            输出目录（缺省 .test/multiscale-rt/<工程名>）
//     --scales <list>        逗号分隔尺度（缺省 facetrt,voxelrt,pixelrt；支持 eFacetRT/ePixelRT 等别名）
//     --backend <mode>       计算后端 auto|gpu|cpu（缺省 auto）
//     --threads <N>          CPU 线程数
//     --igbp <code|auto>     像元 IGBP 地类码（缺省 auto：按场景对象推断 12/4/13/16）
//     --lai <value|auto>     像元等效 LAI（缺省 auto：按植被对象聚合）
//     --vza <deg>            覆盖观测天顶角（缺省取工程 sensor.vza）
//     --vaa <deg>            覆盖观测方位角（缺省取工程 sensor.vaa）
//     --overpass <utc-iso>   指定过境 UTC 时刻（缺省按工程经纬度与 SZA 反推近似正午时刻）
//     --keep-3d-sun          不把 PixelRT SPA 算出的精确太阳角同步回 FacetRT/VoxelRT
//     --engine <path>        指定 stream-engine.exe（缺省 models/bin_x64/Release/stream-engine.exe）
// ==========================================================================

import { spawnSync } from 'node:child_process'
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { basename, dirname, isAbsolute, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { legacySolverMode, normalizeSolverMode, SEPROJECT_FILE, solverLabel, stringifyEngineProject } from '../server/engine-project.mjs'
import { normalizeProject, sensorBandValues } from '../src/renderer/src/project-schema.js'
import { isUnifiedProject, unifiedToSceneProject } from '../src/renderer/src/project-unified.js'
import { bandToNm, brightnessTemperature as inversePlanck, isThermalBand, OPTICAL_MAX_NM, planckRadiance as planck, SCENE_FALLBACKS, SKY_TEMPERATURE, backgroundSoilState, tirReflectanceFallback } from '../src/renderer/src/param-defaults.js'
export { bandToNm, isThermalBand }
import { prepareRuntimeSceneProject } from './runtime-scene.mjs'
import { readFloatTiff } from './regression/tiff.mjs'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const DEFAULT_ENGINE = join(ROOT, 'models', 'bin_x64', 'Release', 'stream-engine.exe')

const STEFAN_BOLTZMANN = 5.670374419e-8

// 2026-12-15：像元引擎 skyLongwave 常数允许范围（models/engine/shared/imaging/config.cpp “skyLongwave 常数须在 0–700 W m⁻²”）。
const SKY_LONGWAVE_MIN = 0
const SKY_LONGWAVE_MAX = 700
// 2026-12-15：像元引擎 surface.soilBrightness 允许范围 0.05–1.0（config.cpp 读取 soilBrightness 处）。
const SOIL_BRIGHTNESS_MIN = 0.05
const SOIL_BRIGHTNESS_MAX = 1.0
// 2026-12-15：spawnSync 输出缓冲上限（缺省 1 MiB，引擎日志多时会被截断并判失败）。
const ENGINE_MAX_BUFFER = 256 * 1024 * 1024

// 2026-12-15：null、空串、非数字都视为缺失（Number(null) === Number('') === 0 会被误当成有效 0）。
function finiteOrNull(value) {
  if (value === null || value === undefined || (typeof value === 'string' && value.trim() === '')) return null
  const parsed = Number(value)
  return Number.isFinite(parsed) ? parsed : null
}

// 2026-12-15：三尺度统一的“有效像元”判据。
//   kind = 'optical'：非有限值无效；zeroIsNoData 为真时恰为 0 也无效——VoxelRT 对未覆盖/越界像元写 0.0
//     （voxelrad_image.comp “Pixels with (almost) no coverage stay 0”），引擎不输出覆盖掩膜，只能按 0 判为未覆盖；
//     FacetRT 写 NaN，PixelRT 写 NaN，同一判据下都被排除。真实反射率恰为 0.0 的像元在物理上几乎不存在。
//   kind = 'radiance'：须为正；kind = 'bt'：须在 (50, 2000) K。
export function isValidPixel(value, kind, zeroIsNoData = false) {
  if (!Number.isFinite(value)) return false
  if (kind === 'radiance') return value > 0
  if (kind === 'bt') return value > 50 && value < 2000
  return !(zeroIsNoData && value === 0)
}

// 2026-12-15：从 TIFF 文件名解析观测角（引擎命名 ..._VZA=<2 位小数>_VAA=<2 位小数>...，见 shared/io/fileio.cpp）。
function tiffViewAngles(fileName) {
  const match = String(fileName).match(/_VZA=(-?[\d.]+)_VAA=(-?[\d.]+)/i)
  return match ? { vza: Number(match[1]), vaa: Number(match[2]) } : null
}

// 2026-12-15：观测角可写成多角度字符串（"0,30,60"）；取第一个有限数，并报告是否有多个。
function firstAngle(value) {
  const list = String(value ?? '').split(/[\s,;]+/).map((x) => finiteOrNull(x)).filter((x) => x !== null)
  return { value: list.length ? list[0] : null, multiple: list.length > 1 }
}

// 水平直射份额 d = w μ / (w μ + 1 − w)。VoxelRT 的 direct 是法向相对权重 w，
// CPU 与 GPU 在 μ < 0.01 都禁用光束，此时不能写 w=1（参考辐照度也会变为零）。
const VOXEL_MIN_SOLAR_COSINE = 0.01
export function rtShortwaveInputs(horizontalDirect, sza) {
  const horizontalDiffuse = 1 - horizontalDirect
  // Geometry::createLight 在 float 域避开体元退化方向。仅换算法向权重，
  // 不把偏移后的角写回工程，否则会误改面元几何。
  const inputSza = Math.fround(sza)
  const corrected = inputSza === 0 || inputSza === 45
  const voxelSza = corrected ? Math.fround(inputSza + 0.1) : inputSza
  const mu = Math.cos(voxelSza * Math.PI / 180)
  const beamEnabled = mu >= VOXEL_MIN_SOLAR_COSINE
  const normalWeight = beamEnabled ? horizontalDirect / (horizontalDirect + mu * horizontalDiffuse) : 0
  const projectedBeam = beamEnabled ? normalWeight * mu : 0
  return {
    horizontalDirect, horizontalDiffuse, sza, mu,
    facetrt: { direct: horizontalDirect, diffuse: horizontalDiffuse },
    voxelrt: {
      effectiveSza: voxelSza, zenithCorrected: corrected,
      direct: normalWeight, diffuse: 1 - normalWeight, beamEnabled, minSolarCosine: VOXEL_MIN_SOLAR_COSINE,
      projectedHorizontalDirect: projectedBeam / (projectedBeam + (1 - normalWeight))
    },
    pixelrt: { diffuseSplit: 'fixed', diffuseFraction: horizontalDiffuse }
  }
}

// 零依赖写出单波段未压缩 Float32 基线 GeoTIFF（供 GDAL / PixelRT 读取）
function writeFloat32Tiff(filePath, width, height, values) {
  const pixelBytes = width * height * 4
  const numEntries = 11
  const ifdOffset = 8
  const ifdSize = 2 + numEntries * 12 + 4
  const dataOffset = ifdOffset + ifdSize
  const buf = Buffer.alloc(dataOffset + pixelBytes)
  // Header: Little-Endian TIFF (II, 42)
  buf.write('II', 0, 'ascii')
  buf.writeUInt16LE(42, 2)
  buf.writeUInt32LE(ifdOffset, 4)

  let pos = ifdOffset
  buf.writeUInt16LE(numEntries, pos); pos += 2
  // 把一条小端目录项写入 TIFF 头。
  const entry = (tag, type, count, value) => {
    buf.writeUInt16LE(tag, pos)
    buf.writeUInt16LE(type, pos + 2)
    buf.writeUInt32LE(count, pos + 4)
    if (type === 3 && count === 1) {
      buf.writeUInt16LE(value, pos + 8)
      buf.writeUInt16LE(0, pos + 10)
    } else {
      buf.writeUInt32LE(value, pos + 8)
    }
    pos += 12
  }
  // Tags must be strictly ascending by tag ID
  entry(256, 4, 1, width)          // ImageWidth
  entry(257, 4, 1, height)         // ImageLength
  entry(258, 3, 1, 32)             // BitsPerSample = 32
  entry(259, 3, 1, 1)              // Compression = None
  entry(262, 3, 1, 1)              // Photometric = MinIsBlack
  entry(273, 4, 1, dataOffset)     // StripOffsets
  entry(277, 3, 1, 1)              // SamplesPerPixel = 1
  entry(278, 4, 1, height)         // RowsPerStrip
  entry(279, 4, 1, pixelBytes)     // StripByteCounts
  entry(284, 3, 1, 1)              // PlanarConfiguration = Chunky
  entry(339, 3, 1, 3)              // SampleFormat = IEEE Float
  buf.writeUInt32LE(0, pos)        // Next IFD = 0

  for (let i = 0; i < width * height; i += 1) {
    buf.writeFloatLE(values[i], dataOffset + i * 4)
  }
  mkdirSync(dirname(filePath), { recursive: true })
  writeFileSync(filePath, buf)
}

// 优先从共享资源库解析资产，否则以工程目录为基准。
function resolveAssetPath(value, baseDir) {
  const host = String(value || '').trim()
  if (!host) return ''
  if (isAbsolute(host)) {
    const abs = resolve(host)
    if (!existsSync(abs) && /\.csv$/i.test(abs)) {
      const bin = abs.replace(/\.csv$/i, '.bin')
      if (existsSync(bin)) return bin
    }
    return abs
  }
  const shared = /^assets[\\/]/i.test(host) ? resolve(ROOT, host) : ''
  if (shared && existsSync(shared)) return shared
  if (shared && /\.csv$/i.test(shared)) {
    const sharedBin = shared.replace(/\.csv$/i, '.bin')
    if (existsSync(sharedBin)) return sharedBin
  }
  return resolve(baseDir, host)
}

// 依据经纬度、目标太阳天顶角和目标方位角估算最近的 UTC 过境时刻（用于对齐 3D 与 PixelRT 太阳几何）。
// 2026-12-16：实现移到 server/solar-overpass.mjs（三维场景反演共用），这里转用。
import { estimateOverpassUtc } from '../server/solar-overpass.mjs'

// 从三维工程自动提取 PixelRT 所需聚合参数（地类 IGBP、等效 LAI、四组分温度、叶片/土壤光谱与发射率）
export function extractPixelParameters(project, options = {}, originalSpectra = project.configuration.spectra) {
  const c = project.configuration
  const items = c.objects?.items || []
  const canopiesByName = new Map((c.canopies || []).map((x) => [x.name, x]))
  const spectraByName = new Map((c.spectra || []).map((x) => [x.name, x]))
  const thermalsByName = new Map((c.thermals || []).map((x) => [x.name, x]))
  const warnings = []

  const vegItems = items.filter((it) => it.type === 'Vegetation')
  const bldItems = items.filter((it) => ['Building', 'Vehicle', 'Ship'].includes(it.type))
  const mediumItems = items.filter((it) => ['Fire', 'Fog'].includes(it.type) || it.medium)
  if (mediumItems.length) {
    warnings.push(`三维场景含参与介质（${mediumItems.map((x) => x.name).join('、')}），PixelRT 不模拟火焰/雾，像元级结果仅反映地表/冠层等效辐射`)
  }

  // 1) IGBP 地类推断
  let igbp = Number(options.igbp)
  if (!Number.isFinite(igbp)) {
    if (bldItems.length > 0) igbp = 13 // 城市/建筑
    else if (vegItems.length > 0) {
      const text = `${project.name || ''} ${vegItems.map((v) => `${v.name} ${v.fileName || ''}`).join(' ')}`.toLowerCase()
      if (/forest|tree|pine|rainforest|jacaranda|searsia|森林|雨林|松/.test(text)) igbp = 4
      else igbp = 12 // 农田/作物
    } else igbp = 16 // 裸土
  }

  // 2) 等效 LAI 聚合
  let lai = Number(options.lai)
  if (!Number.isFinite(lai)) {
    if (vegItems.length === 0) {
      lai = 0
    } else {
      let sum = 0
      let count = 0
      for (const item of vegItems) {
        const canopy = canopiesByName.get(item.canopyName) || canopiesByName.get(item.meshes?.[0]?.canopyName)
        const itemLai = Number(canopy?.lai)
        if (Number.isFinite(itemLai) && itemLai > 0) { sum += itemLai; count += 1 }
      }
      lai = count > 0 ? +(sum / count).toFixed(3) : 2.0
      if (igbp === 13) lai = Math.min(lai, 1.5)
    }
  }

  // 3) 四组分温度（Tss, Tsh, Tcs, Tch）
  const bgThermal = thermalsByName.get(c.scene?.background?.thermalName) || thermalsByName.get('soil_temperature')
  const firstVeg = vegItems[0]
  const vegThermalName = firstVeg?.meshes?.[0]?.thermalName || firstVeg?.thermalName || 'vegetation_temperature'
  const vegThermal = thermalsByName.get(vegThermalName) || thermalsByName.get('leaf_temperature') || thermalsByName.get('vegetation_temperature')

  const soilSunlit = Number(bgThermal?.sunlitTemperature) || 310
  const soilShaded = Number(bgThermal?.shadedTemperature) || 300
  const leafSunlit = Number(vegThermal?.sunlitTemperature) || 305
  const leafShaded = Number(vegThermal?.shadedTemperature) || 300

  // 4) 叶片与土壤发射率 + PROSPECT 参数
  const bgSpec = spectraByName.get(c.scene?.background?.spectralName)
  const vegSpecName = firstVeg?.meshes?.[0]?.spectralName || firstVeg?.spectralName
  const vegSpec = spectraByName.get(vegSpecName) || (c.spectra || []).find((s) => s.model === 'Prospect' || s.model === 'Liberty')

  // 2026-12-15：发射率 ε = 1 − refTir − tauTir（夹到 [0.5, 1]）。只有有限数才算给定（null / "" 不再被当成 0 得 ε = 1）；
  //   光谱缺 refTir 时按光谱模型取与引擎相同的回退（BSM 0.045 / 其余 0.025），缺 tauTir 取 0；
  //   整条光谱缺失时用像元引擎缺省：土壤 0.955、叶片 0.975（config.cpp temperature.energy 缺省，= 1 − SCENE_FALLBACKS 的 refTir 回退）。
  const emissivityOf = (spec, fallbackEmissivity) => {
    if (!spec) return fallbackEmissivity
    const refTir = finiteOrNull(spec.refTir) ?? tirReflectanceFallback(spec.model)
    const tauTir = finiteOrNull(spec.tauTir) ?? SCENE_FALLBACKS.tirTransmittance
    return +Math.max(0.5, Math.min(1, 1 - refTir - tauTir)).toFixed(4)
  }
  const soilEmissivity = emissivityOf(bgSpec, +(1 - SCENE_FALLBACKS.soilTirReflectance).toFixed(4))
  const leafEmissivity = emissivityOf(vegSpec, +(1 - SCENE_FALLBACKS.tirReflectance).toFixed(4))
  const prospect = vegSpec?.model === 'Prospect' ? (vegSpec.params || {}) : null
  const needleLeafModel = vegSpec?.model === 'Liberty' ? 'Liberty' : 'Prospect'
  // 普通三维 JSON 仅初始化 fp 的前五项（fileio_json.cpp）；Car、Anth 在 structs.h 中均为 0。
  // PixelRT 的逐像元覆盖接受 0；省略反而会使用地类色素，不能把原生未读取的非零值只交给像元。
  const leafInputs = prospect ? {
    cab: { value: finiteOrNull(prospect.Cab) ?? 40 },
    cw: { value: finiteOrNull(prospect.Cw) ?? 0.01 },
    cdm: { value: finiteOrNull(prospect.Cdm) ?? 0.01 },
    leafN: { value: finiteOrNull(prospect.N) ?? 1.5 },
    car: { value: 0 },
    anth: { value: 0 }
  } : null
  if (prospect) {
    const ignored = ['Car', 'Cca', 'Anth', 'Cant'].filter((key) => (finiteOrNull(prospect[key]) ?? 0) !== 0)
    if (ignored.length) warnings.push(`普通三维 PROSPECT 不读取 ${ignored.join('、')}，PixelRT 按普通三维谱实际值写入 Car=Anth=0`)
    if ((finiteOrNull(prospect.Cs) ?? 0) !== 0) warnings.push(`三维 PROSPECT 的 Cs=${prospect.Cs} 无对应逐像元输入，PixelRT 使用地类 Cs`)
  }
  if (needleLeafModel === 'Liberty') {
    warnings.push(`PixelRT 仅在针叶地类 1/3 启用 Liberty（本次 IGBP ${igbp}），未同步三维针叶结构参数`)
  }
  const columnKeys = ['cab', 'car', 'cca', 'anth', 'cant', 'cw', 'cdm', 'leafN'].filter((key) => c.scene?.[key] != null)
  if (columnKeys.length) warnings.push(`VoxelRT 逐列叶片参数 ${columnKeys.join('、')} 无法同步至 FacetRT 和单像元，不能视为同一叶片谱`)

  // 2026-12-15：BSM 土壤的亮度 / 含水量透传给像元引擎 surface.soilBrightness（0.05–1.0）与 surface.soilMoisture
  //   （只接受 m³/m³）；无法映射的光谱或城市参数写 warning，不再静默回落到 classes.json 缺省。
  let soilBrightness = null
  let soilMoisture = null
  let soilMoistureSource = null
  if (bgSpec?.model === 'BSM') {
    const params = bgSpec.params || {}
    const brightness = finiteOrNull(params.BSMBrightness) ?? SCENE_FALLBACKS.soilBrightness
    soilBrightness = Math.max(SOIL_BRIGHTNESS_MIN, Math.min(SOIL_BRIGHTNESS_MAX, brightness))
    if (soilBrightness !== brightness) {
      warnings.push(`BSM 土壤亮度 ${brightness} 超出像元引擎范围 ${SOIL_BRIGHTNESS_MIN}–${SOIL_BRIGHTNESS_MAX}，已夹到 ${soilBrightness}`)
    }
    // normalizeProject 在工程导入时完成旧值迁移。这里不再猜单位，也不提前套用 BSM 的光谱限幅。
    const { smc, sourceMaterial } = backgroundSoilState(c)
    soilMoisture = smc
    const original = Array.isArray(originalSpectra) ? originalSpectra.findLast((s) => s?.name === bgSpec.name) : null
    const defaulted = !sourceMaterial && finiteOrNull(original?.params?.SMC) === null
    const path = sourceMaterial ? `materials[${c.materials.indexOf(sourceMaterial)}].params.SMC` : `spectra[${c.spectra.indexOf(bgSpec)}].params.SMC`
    const migrated = c.soilMoistureMigration?.fields?.includes(path) === true
    soilMoistureSource = { projectValue: defaulted ? null : soilMoisture, bridgeValue: soilMoisture, unit: 'm³/m³', defaulted, migrated }
  } else if (bgSpec) {
    warnings.push(`背景土壤光谱“${bgSpec.name}”为 ${bgSpec.model || 'custom'} 模型，无法映射到 PixelRT 的 BSM 土壤参数；像元级土壤光谱使用 classes.json 地类缺省`)
  } else {
    warnings.push('三维场景未找到背景土壤光谱，PixelRT 土壤光谱使用 classes.json 地类缺省')
  }
  if (vegItems.length > 0 && !['Prospect', 'Liberty'].includes(vegSpec?.model)) {
    warnings.push(`植被光谱${vegSpec ? `“${vegSpec.name}”（${vegSpec.model || 'custom'}）` : '缺失'}无法映射到 PixelRT 的 PROSPECT 参数；像元级叶片光学使用缺省 PROSPECT 参数`)
  }
  if (bldItems.length > 0) {
    warnings.push(`三维场景含建筑/载具/船舶（${bldItems.length} 个），其几何与材质参数无法映射到 PixelRT；像元级按 IGBP ${igbp} 地类缺省参数计算`)
  }

  // 5) 土壤方向发射率模型、天空下行长波
  const soilEmissivityModel = c.scene?.background?.soilEmissivityModel
    || (c.scene?.background?.heterogeneityEnabled ? 'hapke' : 'constant')
  // 2026-12-15：天空温度缺失用共用缺省 SKY_TEMPERATURE.default；σT⁴ 夹到像元引擎允许的 0–700 W m⁻²，超出时 warning。
  const skyTemp = finiteOrNull(c.light?.skyTemperature) ?? SKY_TEMPERATURE.default
  const skyLongwaveRaw = STEFAN_BOLTZMANN * (skyTemp ** 4)
  const skyLongwave = +Math.max(SKY_LONGWAVE_MIN, Math.min(SKY_LONGWAVE_MAX, Number.isFinite(skyLongwaveRaw) ? skyLongwaveRaw : 0)).toFixed(3)
  if (!(skyLongwaveRaw >= SKY_LONGWAVE_MIN && skyLongwaveRaw <= SKY_LONGWAVE_MAX)) {
    warnings.push(`天空长波 σT⁴ = ${Number.isFinite(skyLongwaveRaw) ? skyLongwaveRaw.toFixed(1) : skyLongwaveRaw} W m⁻²（T_sky = ${skyTemp} K）超出像元引擎范围 ${SKY_LONGWAVE_MIN}–${SKY_LONGWAVE_MAX}，已夹到 ${skyLongwave}`)
  }

  return {
    igbp,
    lai,
    components: { soilSunlit, soilShaded, leafSunlit, leafShaded },
    soilEmissivity,
    leafEmissivity,
    soilBrightness,
    soilMoisture,
    soilMoistureSource,
    leafInputs,
    leafSpectrum: {
      name: vegSpec?.name ?? null, model: vegSpec?.model ?? null,
      source: spectraByName.has(vegSpecName) ? 'firstVegetation' : vegSpec ? 'firstLeafSpectrum' : 'class'
    },
    soilSpectrum: { name: bgSpec?.name ?? null, model: bgSpec?.model ?? null },
    needleLeafModel,
    soilEmissivityModel: soilEmissivityModel === 'hapke' ? 'hapke' : 'constant',
    skyLongwave,
    skyTemp,
    warnings
  }
}

// 从引擎写出的 result_statistics_*.csv 读取各波段的物理量名称（区分 Spectral radiance 与 Brightness temperature）
function readStatisticsBandNames(outDir, scale) {
  const csvPath = join(outDir, `result_statistics_${scale}.csv`)
  if (!existsSync(csvPath)) return new Map()
  const names = new Map()
  for (const line of readFileSync(csvPath, 'utf8').split(/\r?\n/).slice(1)) {
    if (!line.trim()) continue
    const match = line.match(/,(\d+),"([^"]+)"/)
    if (match) names.set(Number(match[1]), match[2])
  }
  return names
}

// 汇总三维高分辨率输出 TIFF（光学：算术平均；热红外：统一在辐亮度空间平均后经逆 Planck 转亮温 K）
// 2026-12-15：zeroIsNoData 为真（VoxelRT）时光学恰为 0 的像元按未覆盖排除，判据见 isValidPixel。
function aggregate3dTiff(tifPath, bandsNm, bandNames = new Map(), zeroIsNoData = false) {
  const img = readFloatTiff(tifPath)
  const nPixels = img.width * img.height
  const result = {}
  const count = Math.min(img.bands, bandsNm.length)
  for (let b = 0; b < count; b += 1) {
    // 2026-12-15：先 μm→nm 归一，热红外判据与引擎一致（> 2500 nm），见 isThermalBand。
    const nm = bandToNm(bandsNm[b])
    const isThermal = isThermalBand(nm)
    const waveUm = nm / 1000
    const label = String(bandNames.get(b) || '')
    const offset = b * nPixels
    let isRadiance = /radiance/i.test(label)
    if (isThermal && !label) {
      // 无统计表时按典型值域自动判断：亮温通常 > 120 K，热红外光谱辐亮度通常 < 120 W m-2 sr-1 um-1
      let sampleSum = 0, sampleCount = 0
      for (let i = 0; i < nPixels && sampleCount < 256; i += Math.max(1, Math.floor(nPixels / 256))) {
        const v = img.data[offset + i]
        if (Number.isFinite(v) && v > 0) { sampleSum += v; sampleCount += 1 }
      }
      isRadiance = sampleCount > 0 && (sampleSum / sampleCount) < 120
    }
    const kind = isThermal ? (isRadiance ? 'radiance' : 'bt') : 'optical'
    let sum = 0
    let valid = 0
    for (let i = 0; i < nPixels; i += 1) {
      const v = img.data[offset + i]
      if (!isValidPixel(v, kind, zeroIsNoData)) continue
      if (kind === 'bt') {
        const rad = planck(v, waveUm)
        if (!Number.isFinite(rad)) continue
        sum += rad
      } else {
        sum += v
      }
      valid += 1
    }
    const key = bandKey(nm)
    if (valid === 0) {
      result[key] = null
    } else if (isThermal) {
      result[key] = +inversePlanck(sum / valid, waveUm).toFixed(4)
    } else {
      result[key] = +(sum / valid).toFixed(6)
    }
  }
  return { width: img.width, height: img.height, bands: img.bands, values: result }
}

// 2026-12-15：三尺度对比表的波段键，统一由归一后的 nm 与 isThermalBand 生成（各处同一规则）。
function bandKey(value) {
  const nm = bandToNm(value)
  return isThermalBand(nm) ? `T_${nm / 1000}um` : `O_${nm}nm`
}

// 2026-12-15：按观测角匹配输出文件名（..._VZA=xx.xx_VAA=yy.yy..._f.tif），不再取字典序第一个——多角度时
//   字典序第一个未必是所比较的角度。找不到匹配角度时退回第一个并给出 warning。
function findSceneOutputTiff(outDir, suffix, view = null, warnings = []) {
  if (!existsSync(outDir)) return ''
  const files = readdirSync(outDir).filter((f) => f.toLowerCase().endsWith(`${suffix}.tif`)).sort()
  if (!files.length) return ''
  if (view && Number.isFinite(view.vza)) {
    // 取跨越零度时两个方位角之间的最小夹角。
    const azimuthDiff = (a, b) => { const d = Math.abs((((a - b) % 360) + 360) % 360); return Math.min(d, 360 - d) }
    const matched = files.find((f) => {
      const angles = tiffViewAngles(f)
      if (!angles) return false
      // 天底（VZA≈0）方位无意义，只比天顶角。
      const nadir = Math.abs(view.vza) < 0.01 && Math.abs(angles.vza) < 0.01
      return Math.abs(angles.vza - view.vza) < 0.01 && (nadir || !Number.isFinite(view.vaa) || azimuthDiff(angles.vaa, view.vaa) < 0.01)
    })
    if (matched) return join(outDir, matched)
    if (files.length > 1) warnings.push(`未找到观测角 VZA=${view.vza}° VAA=${view.vaa}° 对应的 *${suffix}.tif，改用 ${files[0]}`)
  }
  return join(outDir, files[0])
}

// 分别汇总像元光学和热红外产品，亮温经辐亮度平均后反算。
function aggregatePixelOutputs(outDir, opticalBands, thermalBands) {
  const values = {}
  const optPath = join(outDir, 'optical_reflectance.tif')
  if (opticalBands.length && existsSync(optPath)) {
    const img = readFloatTiff(optPath)
    const n = img.width * img.height
    for (let b = 0; b < Math.min(img.bands, opticalBands.length); b += 1) {
      let sum = 0, valid = 0
      for (let i = 0; i < n; i += 1) {
        const v = img.data[b * n + i]
        // 2026-12-15：与三维尺度同一有效像元判据（isValidPixel）。
        if (isValidPixel(v, 'optical')) { sum += v; valid += 1 }
      }
      values[bandKey(opticalBands[b].center)] = valid ? +(sum / valid).toFixed(6) : null
    }
  }
  const tirPath = join(outDir, 'tir_brightness_temperature.tif')
  if (thermalBands.length && existsSync(tirPath)) {
    const img = readFloatTiff(tirPath)
    const n = img.width * img.height
    for (let b = 0; b < Math.min(img.bands, thermalBands.length); b += 1) {
      const waveUm = thermalBands[b].center
      let sum = 0, valid = 0
      for (let i = 0; i < n; i += 1) {
        const v = img.data[b * n + i]
        // 2026-12-15：与三维尺度同一亮温有效判据（isValidPixel 'bt'）。
        if (isValidPixel(v, 'bt')) {
          const rad = planck(v, waveUm)
          if (Number.isFinite(rad)) { sum += rad; valid += 1 }
        }
      }
      values[bandKey(waveUm)] = valid ? +inversePlanck(sum / valid, waveUm).toFixed(4) : null
    }
  }
  return values
}

// 解析三尺度命令行选项并规范化求解器名称。
function parseCli(argv) {
  const args = argv.slice(2)
  const opts = {
    project: '',
    out: '',
    scales: ['facetrt', 'voxelrt', 'pixelrt'],
    backend: 'auto',
    threads: 0,
    igbp: 'auto',
    lai: 'auto',
    vza: null,
    vaa: null,
    overpass: '',
    keep3dSun: false,
    engine: DEFAULT_ENGINE
  }
  for (let i = 0; i < args.length; i += 1) {
    const a = args[i]
    // 取当前开关后的参数，缺失时返回空串。
    const next = () => (i + 1 < args.length ? args[++i] : '')
    if (a === '--help' || a === '-h') { opts.help = true; continue }
    if (a === '--keep-3d-sun') { opts.keep3dSun = true; continue }
    if (a.startsWith('--out=')) opts.out = a.slice(6)
    else if (a === '--out') opts.out = next()
    else if (a.startsWith('--scales=')) opts.scales = a.slice(9).split(',').map((s) => normalizeSolverMode(s)).filter(Boolean)
    else if (a === '--scales') opts.scales = next().split(',').map((s) => normalizeSolverMode(s)).filter(Boolean)
    else if (a.startsWith('--backend=')) opts.backend = a.slice(10)
    else if (a === '--backend') opts.backend = next()
    else if (a.startsWith('--threads=')) opts.threads = Number(a.slice(10)) || 0
    else if (a === '--threads') opts.threads = Number(next()) || 0
    else if (a.startsWith('--igbp=')) opts.igbp = a.slice(7)
    else if (a === '--igbp') opts.igbp = next()
    else if (a.startsWith('--lai=')) opts.lai = a.slice(6)
    else if (a === '--lai') opts.lai = next()
    else if (a.startsWith('--vza=')) opts.vza = Number(a.slice(6))
    else if (a === '--vza') opts.vza = Number(next())
    else if (a.startsWith('--vaa=')) opts.vaa = Number(a.slice(6))
    else if (a === '--vaa') opts.vaa = Number(next())
    else if (a.startsWith('--overpass=')) opts.overpass = a.slice(11)
    else if (a === '--overpass') opts.overpass = next()
    else if (a.startsWith('--engine=')) opts.engine = resolve(a.slice(9))
    else if (a === '--engine') opts.engine = resolve(next())
    else if (!a.startsWith('--') && !opts.project) opts.project = a
  }
  return opts
}

// 把同一场景转换为三种 RT 工程并按选定尺度运行、汇总。
export function runMultiscaleRt(options) {
  const inputPath = resolve(options.project)
  if (!existsSync(inputPath)) throw new Error(`找不到场景工程：${inputPath}`)
  if (!existsSync(options.engine)) throw new Error(`找不到引擎：${options.engine}`)

  const rawJson = JSON.parse(readFileSync(inputPath, 'utf8').replace(/^\uFEFF/, ''))
  const unified = isUnifiedProject(rawJson)
  const baseScene = normalizeProject(unified ? unifiedToSceneProject(rawJson) : rawJson)

  const safeName = String(baseScene.name || basename(dirname(inputPath)) || 'scene').replace(/[^\w.-]+/g, '_')
  const outDir = resolve(options.out || join(ROOT, '.test', 'multiscale-rt', safeName))
  rmSync(outDir, { recursive: true, force: true })
  mkdirSync(outDir, { recursive: true })

  // Step 0: 物理口径对齐
  const c = baseScene.configuration
  c.sensor.projection = 'parallel'
  c.sensor.principalPlane = false
  c.sensor.hemisphere = false
  c.sensor.cruiseEnabled = false
  c.sensor.image = true
  c.sensor.temperature = true
  c.atmosphere = { ...(c.atmosphere || {}), enabled: false }

  const bandsNm = sensorBandValues(c.sensor)
  const warnings = []
  const opticalBands = []
  const thermalBands = []
  for (const rawBand of bandsNm) {
    // 2026-12-15：先 μm→nm 归一，再用与引擎相同的 > 2500 nm 判热红外（isThermalBand）；
    //   光学 fwhm 由 20 改为 0（像元引擎 fwhm < 1 按中心波长单色，见 imaging/image.cpp），与 3D 单色中心波长同一响应；
    //   热红外引擎本就按中心单色计算，fwhm 同样写 0。
    const nm = bandToNm(rawBand)
    if (nm >= 400 && nm <= OPTICAL_MAX_NM) opticalBands.push({ name: bandKey(nm), center: nm, fwhm: 0 })
    else if (isThermalBand(nm) && nm >= 3000 && nm <= 20000) thermalBands.push({ name: bandKey(nm), center: nm / 1000, fwhm: 0 })
    else warnings.push(`波段 ${rawBand === nm ? `${nm} nm` : `${rawBand} μm（${nm} nm）`} 超出 PixelRT 范围（光学 400–2500 nm / 热红外 3–20 μm），像元级跳过该波段`)
  }
  // 2026-12-15：经纬度用 Number.isFinite 判定（此前 `Number(lat) || 40` 把 0° 改成北京）；缺失才用 40°N / 116°E 并 warning。
  const latInput = finiteOrNull(c.meteo?.latitude)
  const lonInput = finiteOrNull(c.meteo?.longitude)
  const lat = latInput ?? 40.0
  const lon = lonInput ?? 116.0
  if (latInput === null || lonInput === null) warnings.push(`工程缺少经纬度，PixelRT 使用缺省 ${lat}°N / ${lon}°E`)
  // 统一工程转换会把角度转成标量；先从原始多角列表选取本次对照方向，三端都显式写同一对角。
  const sky = unified ? rawJson.shared?.sky : c.light
  const szaPick = firstAngle(sky?.zenith ?? c.light.zenith)
  const saaPick = firstAngle(sky?.azimuth ?? c.light.azimuth)
  const projectSun = { sza: szaPick.value ?? 30, saa: saaPick.value ?? 135 }
  if (projectSun.sza < 0 || projectSun.sza > 180) projectSun.sza = 30
  if (szaPick.value !== projectSun.sza || saaPick.value !== projectSun.saa) warnings.push(`工程太阳角无效，缺失或越界项使用回退值：SZA=${projectSun.sza}° SAA=${projectSun.saa}°`)
  if (szaPick.multiple || saaPick.multiple) warnings.push(`工程有多组太阳角，只取首组 SZA=${projectSun.sza}° SAA=${projectSun.saa}° 作为过境估算和未同步时的三维太阳角`)
  const overpass = options.overpass || estimateOverpassUtc(lat, lon, projectSun.sza, projectSun.saa, finiteOrNull(c.meteo?.year) ?? 2019)
  const observation = unified ? rawJson.shared?.observation : c.sensor
  const vzaPick = firstAngle(Number.isFinite(options.vza) ? options.vza : observation?.vza ?? c.sensor.vza)
  const vaaPick = firstAngle(Number.isFinite(options.vaa) ? options.vaa : observation?.vaa ?? c.sensor.vaa)
  const viewVza = Math.max(0, Math.min(89.999, vzaPick.value ?? 0))
  const viewVaa = (((vaaPick.value ?? 0) % 360) + 360) % 360
  if (vzaPick.multiple || vaaPick.multiple) {
    warnings.push(`传感器为多观测角，三尺度对比只取第一个角度 VZA=${viewVza}° VAA=${viewVaa}°`)
  }
  c.sensor.vza = viewVza
  c.sensor.vaa = viewVaa
  c.light.zenith = projectSun.sza
  c.light.azimuth = projectSun.saa

  // Step 1: 准备三维运行时配置（路径解析 + 裁剪），将生成的中间文件放入 outDir
  const prepared = prepareRuntimeSceneProject(inputPath, structuredClone(baseScene), {
    engineMode: 'facetrt',
    freezeAssets: false,
    resolveAssetPath
  })
  const runtimeDir = dirname(prepared.inputPath)
  const sceneFiles = readdirSync(runtimeDir).filter((f) => f !== SEPROJECT_FILE)
  for (const file of sceneFiles) {
    copyFileSync(join(runtimeDir, file), join(outDir, file))
  }
  const preparedScene = structuredClone(prepared.project)
  prepared.cleanup()

  // Step 2: 3D → PixelRT 桥接参数 + 1×1 type.tif
  const originalSpectra = unified ? (rawJson.engines?.scene ?? rawJson.engines?.histream)?.spectra : rawJson.configuration?.spectra
  const pixelMeta = extractPixelParameters(baseScene, options, originalSpectra ?? [])
  warnings.push(...pixelMeta.warnings)
  const pixelInputDir = join(outDir, 'pixel-inputs')
  const typeTifPath = join(pixelInputDir, 'type.tif')
  writeFloat32Tiff(typeTifPath, 1, 1, [pixelMeta.igbp])

  const pixelConfig = (shortwave) => ({
    kind: 'stream-image-config',
    schemaVersion: 2,
    outputDir: 'output/pixelrt',
    dataDir: join(dirname(options.engine), 'stream-defined').replaceAll('\\', '/'),
    overpass,
    surface: {
      type: { file: 'pixel-inputs/type.tif' },
      lai: { value: pixelMeta.lai },
      latitude: { value: lat },
      longitude: { value: lon },
      needleLeafModel: pixelMeta.needleLeafModel,
      // 2026-12-15：BSM 土壤亮度 / 含水量透传（字段名见 models/engine/shared/imaging/config.cpp surface.soilBrightness / soilMoisture）。
      ...(pixelMeta.soilBrightness !== null ? { soilBrightness: pixelMeta.soilBrightness } : {}),
      ...(pixelMeta.soilMoisture !== null ? { soilMoisture: { value: pixelMeta.soilMoisture } } : {}),
      ...pixelMeta.leafInputs
    },
    view: {
      // 2026-12-15：多角度字符串取第一个角度（viewVza / viewVaa），不再得 NaN。
      vza: { value: viewVza },
      vaa: { value: viewVaa }
    },
    optical: { enabled: opticalBands.length > 0, bands: opticalBands },
    thermal: { enabled: thermalBands.length > 0, bands: thermalBands },
    skyLongwave: { value: pixelMeta.skyLongwave },
    temperature: {
      mode: 'rt',
      components: {
        soilSunlit: { value: pixelMeta.components.soilSunlit },
        soilShaded: { value: pixelMeta.components.soilShaded },
        leafSunlit: { value: pixelMeta.components.leafSunlit },
        leafShaded: { value: pixelMeta.components.leafShaded }
      },
      energy: {
        ...shortwave.pixelrt,
        soilEmissivity: pixelMeta.soilEmissivity,
        leafEmissivity: pixelMeta.leafEmissivity,
        soilEmissivityModel: pixelMeta.soilEmissivityModel
      }
    },
    threads: options.threads || 0
  })

  // 同一运行时场景按求解器分配独立副本和输出目录；两种三维配置总是使用相同的太阳角。
  const buildSceneBlock = (id, sun, shortwave) => {
    const p = structuredClone(preparedScene)
    p.mode = legacySolverMode(id)
    p.configuration.outDir = `output/${id}`
    const { direct, diffuse } = shortwave[id]
    Object.assign(p.configuration.light, { zenith: sun.sza, azimuth: sun.saa, diffuseSplit: 'fixed', direct, diffuse })
    return normalizeProject(p)
  }

  // 先写统一 seproject.json（包含三尺度区块）
  const seprojectPath = join(outDir, SEPROJECT_FILE)
  // 每次写入都按本次三维太阳角换算，不能沿用 SPA 同步前的法向权重。水平请求与过境角无关。
  const writeUnifiedSeproject = (activeMode, sun, sunSource) => {
    const shortwave = rtShortwaveInputs(c.light.direct, sun.sza)
    const modes = {
      facetrt: buildSceneBlock('facetrt', sun, shortwave),
      voxelrt: buildSceneBlock('voxelrt', sun, shortwave),
      pixelrt: pixelConfig(shortwave)
    }
    writeFileSync(seprojectPath, stringifyEngineProject(activeMode, modes), 'utf8')
    return { sun, sunSource, shortwave }
  }

  const allowed = new Set(['facetrt', 'voxelrt', 'pixelrt'])
  const requestedScales = options.scales.filter((s) => allowed.has(s))
  if (!requestedScales.length) throw new Error('请至少指定一个有效尺度：facetrt、voxelrt 或 pixelrt')

  // 若包含 pixelrt 且未指定 --keep-3d-sun，先跑 pixelrt (~0.1s)，取其 SPA 精确太阳角同步给 3D
  const executionOrder = requestedScales.includes('pixelrt')
    ? ['pixelrt', ...requestedScales.filter((s) => s !== 'pixelrt')]
    : requestedScales

  // 2026-12-15：记录统一工程当前的活动 mode；同步 SPA 太阳角回写时保持它不变（此前硬编码 'facetrt'）。
  const activeMode = executionOrder[0]
  let sceneInputs = writeUnifiedSeproject(activeMode, projectSun, 'project')

  const scaleResults = {}

  for (const scale of executionOrder) {
    const scaleOut = join(outDir, 'output', scale)
    mkdirSync(scaleOut, { recursive: true })
    const argv = [scale, seprojectPath, '--backend', options.backend || 'auto']
    if (options.threads > 0) argv.push('--threads', String(options.threads))

    const t0 = Date.now()
    // 2026-12-15：maxBuffer 放到 256 MiB（缺省 1 MiB，引擎日志超出时会 ENOBUFS 并被杀掉）。
    const proc = spawnSync(options.engine, argv, {
      cwd: outDir,
      encoding: 'utf8',
      timeout: 15 * 60 * 1000,
      maxBuffer: ENGINE_MAX_BUFFER
    })
    const elapsedSec = +((Date.now() - t0) / 1000).toFixed(2)
    const ok = proc.status === 0

    let values = {}
    let detail = {}
    if (ok) {
      try {
        if (scale === 'pixelrt') {
          const solarPath = join(scaleOut, 'solar_geometry.tif')
          // 角度产品与光学/热红外产品独立，任一缺损不应阻止其余产品的汇总或同步。
          try {
            if (existsSync(solarPath)) {
              const solar = readFloatTiff(solarPath)
              const [sza, saa] = solar.data
              if (solar.width === 1 && solar.height === 1 && solar.bands >= 2 && sza >= 0 && sza <= 180 && saa >= 0 && saa <= 360) {
                detail.spaSun = { sza, saa }
                if (!options.keep3dSun) sceneInputs = writeUnifiedSeproject(activeMode, detail.spaSun, 'pixelrt.spa')
              }
            }
          } catch (err) {
            warnings.push(`PixelRT 太阳角读取或同步异常：${err.message}`)
          }
          values = aggregatePixelOutputs(scaleOut, opticalBands, thermalBands)
        } else {
          const suffix = scale === 'facetrt' ? '_f' : '_v'
          // 2026-12-15：按观测角匹配 TIFF（多角度时取第一个角度对应的文件）。
          const tifPath = findSceneOutputTiff(scaleOut, suffix, { vza: viewVza, vaa: viewVaa }, warnings)
          if (tifPath) {
            // 2026-12-15：VoxelRT 未覆盖像元写 0.0，光学按无效排除（zeroIsNoData）。
            const agg = aggregate3dTiff(tifPath, bandsNm, readStatisticsBandNames(scaleOut, scale), scale === 'voxelrt')
            values = agg.values
            detail = { imageWidth: agg.width, imageHeight: agg.height, tiff: basename(tifPath) }
          } else {
            warnings.push(`${solverLabel(scale)} 未找到输出影像 (*${suffix}.tif)`)
          }
        }
      } catch (err) {
        warnings.push(`${solverLabel(scale)} 结果汇总异常（已保留原始输出）：${err.message}`)
      }
    } else {
      const tail = `${proc.stderr || ''}\n${proc.stdout || ''}`.trim().split(/\r?\n/).slice(-5).join(' | ')
      // 2026-12-15：失败时附上 spawn 错误码与信号（超时 / ENOBUFS / ENOENT 时 status 为 null，此前看不出原因）。
      const reason = [proc.error?.code ? `error=${proc.error.code}` : '', proc.signal ? `signal=${proc.signal}` : ''].filter(Boolean).join(' ')
      const message = `${solverLabel(scale)} 运行失败（exit=${proc.status}${reason ? ` ${reason}` : ''}），其余尺度照常继续：${tail}`
      console.error(message)
      warnings.push(message)
    }

    scaleResults[scale] = {
      solver: scale,
      label: solverLabel(scale),
      status: ok ? 'completed' : 'failed',
      exitCode: proc.status,
      ...(proc.error?.code ? { errorCode: proc.error.code } : {}),
      ...(proc.signal ? { signal: proc.signal } : {}),
      elapsedSec,
      outputDir: scaleOut,
      values,
      detail
    }
  }

  // Step 3: 组织统一三尺度对比汇总
  const { sun, sunSource, shortwave } = sceneInputs
  const pixelSun = scaleResults.pixelrt?.detail.spaSun ?? null
  if (scaleResults.pixelrt && !pixelSun) warnings.push('未取得有效的 PixelRT 太阳角，三维使用工程角度，无法确认太阳几何对齐')
  if (pixelSun && sunSource === 'project') {
    warnings.push(`${options.keep3dSun ? '--keep-3d-sun 保留工程角度' : '太阳角同步失败'}，三维 SZA=${sun.sza}° SAA=${sun.saa}°，PixelRT SZA=${pixelSun.sza}° SAA=${pixelSun.saa}°，不能假定太阳几何一致`)
  }
  if (requestedScales.includes('voxelrt') && shortwave.voxelrt.zenithCorrected) {
    warnings.push(`VoxelRT 为避开退化方向将 SZA 增加 0.1°，按实际天顶角换算水平份额；三端几何并非完全相同`)
  }
  if (requestedScales.includes('voxelrt') && !shortwave.voxelrt.beamEnabled && shortwave.horizontalDirect > 0) {
    warnings.push(`VoxelRT cos(SZA)=${shortwave.mu} < ${VOXEL_MIN_SOLAR_COSINE}，禁用光束并改为全散，无法对齐水平直射请求 ${shortwave.horizontalDirect}；FacetRT 和 PixelRT 保留原请求`)
  }
  if (sun.sza >= 90 || pixelSun?.sza >= 90) warnings.push('太阳位于地平线或以下，不能将固定直散请求解释为有效日照或比较日间光学反射率')
  // 2026-12-15：波段键与热红外判据统一走 bandKey / isThermalBand（此前 nm >= 3000）。
  const bandKeys = bandsNm.map((nm) => bandKey(nm))
  const comparison = bandKeys.map((band) => {
    const row = {
      band,
      quantity: band.startsWith('T_') ? 'BT (K)' : 'Reflectance',
      facetrt: scaleResults.facetrt?.values?.[band] ?? null,
      voxelrt: scaleResults.voxelrt?.values?.[band] ?? null,
      pixelrt: scaleResults.pixelrt?.values?.[band] ?? null
    }
    if (row.facetrt !== null && row.voxelrt !== null) row.diff_facet_voxel = +(row.facetrt - row.voxelrt).toFixed(4)
    if (row.voxelrt !== null && row.pixelrt !== null) row.diff_voxel_pixel = +(row.voxelrt - row.pixelrt).toFixed(4)
    if (row.facetrt !== null && row.pixelrt !== null) row.diff_facet_pixel = +(row.facetrt - row.pixelrt).toFixed(4)
    return row
  })

  const summary = {
    kind: 'stream-multiscale-rt-summary',
    schemaVersion: 1,
    generatedAt: new Date().toISOString(),
    sourceProject: inputPath,
    unifiedSeproject: seprojectPath,
    alignment: {
      projection: 'parallel',
      level: 'TOC (atmosphere disabled)',
      sun,
      sunSource,
      projectSun,
      pixelSun,
      view: { vza: viewVza, vaa: viewVaa },
      overpass,
      overpassSource: options.overpass ? 'cli' : 'estimatedFromProjectSun',
      latitude: lat,
      longitude: lon,
      diffuseFraction: shortwave.horizontalDiffuse,
      shortwave: {
        source: '仅本对照工具将规范化的 light.direct 解释为水平直射份额 d，水平漫射为 1−d；不复用普通 VoxelRT 工程的法向含义。',
        conversion: 'FacetRT direct=d；VoxelRT direct=d/(d+μ·(1−d))，μ=cos(effectiveSza)，低于光束阈值时 direct=0；PixelRT diffuseFraction=1−d。',
        scope: '固定光学输入份额；不统一绝对辐照度、入射光谱、方向天空、地形投影或中波红外太阳项。',
        ...shortwave
      },
      skyTemperatureK: pixelMeta.skyTemp,
      skyLongwaveWm2: pixelMeta.skyLongwave,
      soilEmissivityModel: pixelMeta.soilEmissivityModel,
      soilEmissivity: pixelMeta.soilEmissivity,
      leafEmissivity: pixelMeta.leafEmissivity,
      pixelBridge: {
        igbp: pixelMeta.igbp,
        igbpSource: Number.isFinite(Number(options.igbp)) ? 'cli' : '按对象类型及名称推断，单一地类不表达混合地表',
        lai: pixelMeta.lai,
        laiSource: Number.isFinite(Number(options.lai)) ? 'cli' : '按植被对象正 LAI 均值，无有效值取 2，无植被取 0；城市封顶 1.5，非叶面积加权',
        components: pixelMeta.components,
        componentSource: '背景和首株植被首网格优先，缺失回退；非空间或辐亮度加权温度。',
        needleLeafModel: pixelMeta.needleLeafModel,
        leafSpectrum: pixelMeta.leafSpectrum,
        prospectInputs: pixelMeta.leafInputs,
        leafLimit: '普通三维 PROSPECT 的 Car/Anth 默认零；PixelRT 仅在植被 PROSPECT 路径应用覆盖并量化，Cs 仍由地类提供。',
        soilSpectrum: pixelMeta.soilSpectrum,
        soilLimit: 'BSM 仅传亮度及体积含水量（m³/m³）；不传形状角，地类供谱可能覆盖 BSM。',
        soilMoistureSource: pixelMeta.soilMoistureSource,
        thermalLimit: '按 1−refTir−tauTir 估算标量发射率，天空长波用 σT⁴；不等同于完整方向光谱或干湿响应。',
        // 2026-12-15：记录 BSM 土壤透传值（null 表示未映射，用 classes.json 缺省）。
        soilBrightness: pixelMeta.soilBrightness,
        soilMoisture: pixelMeta.soilMoisture
      }
    },
    scales: scaleResults,
    comparison,
    warnings
  }

  writeFileSync(join(outDir, 'multiscale-summary.json'), `${JSON.stringify(summary, null, 2)}\n`, 'utf8')
  const csvLines = [
    'band,quantity,facetrt,voxelrt,pixelrt,diff_facet_voxel,diff_voxel_pixel,diff_facet_pixel',
    ...comparison.map((r) => [
      r.band, r.quantity, r.facetrt ?? '', r.voxelrt ?? '', r.pixelrt ?? '',
      r.diff_facet_voxel ?? '', r.diff_voxel_pixel ?? '', r.diff_facet_pixel ?? ''
    ].join(','))
  ]
  writeFileSync(join(outDir, 'multiscale-summary.csv'), `${csvLines.join('\n')}\n`, 'utf8')

  return summary
}

if (process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url))) {
  const opts = parseCli(process.argv)
  if (opts.help || !opts.project) {
    console.log([
      '用法：node tools/run-multiscale-rt.mjs <project.json> [选项]',
      '  对照约定：light.direct 作为水平直射份额，VoxelRT 按三维实际太阳角换算法向权重。',
      '  --out <dir>           输出目录（缺省 .test/multiscale-rt/<工程名>）',
      '  --scales <list>       逗号分隔尺度（缺省 facetrt,voxelrt,pixelrt；支持 eFacetRT/ePixelRT 别名）',
      '  --backend <mode>      auto|gpu|cpu（缺省 auto）',
      '  --threads <N>         CPU 线程数',
      '  --igbp <code|auto>    像元 IGBP 地类码（缺省 auto）',
      '  --lai <value|auto>    像元等效 LAI（缺省 auto）',
      '  --vza <deg> --vaa <deg>  覆盖观测角',
      '  --overpass <utc-iso>  过境 UTC 时刻',
      '  --keep-3d-sun         不将 PixelRT SPA 太阳角同步到 3D'
    ].join('\n'))
    process.exit(opts.help ? 0 : 2)
  }
  const summary = runMultiscaleRt(opts)
  console.log(`\n统一工程：${summary.unifiedSeproject}`)
  console.log(`对齐口径：SZA=${summary.alignment.sun.sza}° SAA=${summary.alignment.sun.saa}° | VZA=${summary.alignment.view.vza}° VAA=${summary.alignment.view.vaa}° | IGBP=${summary.alignment.pixelBridge.igbp} LAI=${summary.alignment.pixelBridge.lai}`)
  for (const s of Object.values(summary.scales)) {
    console.log(`  [${s.label}] status=${s.status} exit=${s.exitCode} elapsed=${s.elapsedSec}s`)
  }
  console.log('\n三尺度对比：')
  console.log('band         | quantity    | FacetRT    | VoxelRT    | PixelRT    | F-V       | V-P       | F-P')
  console.log('-------------|-------------|------------|------------|------------|-----------|-----------|----------')
  for (const r of summary.comparison) {
    // 为控制台结果表格对齐列宽并标记缺失值。
    const fmt = (v) => (v === null || v === undefined ? '—' : String(v)).padStart(10)
    console.log(`${r.band.padEnd(12)} | ${r.quantity.padEnd(11)} | ${fmt(r.facetrt)} | ${fmt(r.voxelrt)} | ${fmt(r.pixelrt)} | ${fmt(r.diff_facet_voxel)} | ${fmt(r.diff_voxel_pixel)} | ${fmt(r.diff_facet_pixel)}`)
  }
  if (summary.warnings.length) {
    console.log('\n警告：')
    for (const w of summary.warnings) console.log(`  - ${w}`)
  }
}
