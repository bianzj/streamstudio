// ==========================================================================
// 文件：rasters.mjs
// 功能：STREAM 影像工作台的栅格辅助：只读 GeoTIFF 头部的检查、查看器用的波段采样与统计、
//   按地表类型（IGBP）分类的产品统计
// 主要模块：
//   1. tiffTypeSize / readTiffHeader：不解码像元，只读 IFD 取尺寸、波段、数据类型、CRS、
//      像元大小与左上角原点、NoData、波段名（来自 ImageDescription 的 band names = {…}）
//   2. createRasterTools 工厂：注入 server 里的 readTiff（完整解码）与路径换算
//      - inspectRasters：批量检查栅格（最多 32 个）
//      - rasterBand：取某波段供显示（大图块采样）并给出统计与 96 档直方图
//      - classStatistics：按类型栅格逐类统计运行产品各波段的均值、标准差与面积
// 数据流：路由层传入路径 → 本文件读头/调 readTiff → 返回 JSON（values 为 Float32 的 base64）
// 与其他文件的关系：readTiff 由 server.mjs 提供（本文件的头部解析与它部分重复，见下方
//   DEFERRED 说明）；产品文件名与 STREAM 引擎输出一致（optical_reflectance.tif 等）
// 约定：沿用原栅格单位；米制用仿射行列式、无旋转经纬网按行估算面积（km²），不对未知单位强行换算；
//   NaN 表示无效值，统计忽略非有限值
// ==========================================================================

// Raster inspection, display sampling and per-class statistics for the STREAM image workspace.
import { existsSync, statSync } from 'node:fs'
import { extname, isAbsolute, join, resolve } from 'node:path'
import { MANY_BANDS, rasterGridOffset } from '../../src/renderer/src/stream/raster-grid.js'
import { openFileReader, readTiffDirectory } from '../tiff-ifd.mjs'

// 2026-12-15：头部检查只解析下列标签（其余标签不读数据）；字段类型与 BigTIFF 由 tiff-ifd.mjs 处理。
const HEADER_TAGS = new Set([256, 257, 258, 274, 277, 339, 33550, 33922, 34264, 34735, 34736, 34737, 42113, 270])

// 说明：支持经典 TIFF（魔数 42）与 BigTIFF（魔数 43，2026-12-15）；只读取 HEADER_TAGS 中的标签：
// 256 宽、257 高、258 位深、277 每像元样本数（波段数）、339 样本格式、
// 33550 像元大小、33922 控制点、34735 GeoKey 目录、34737 GeoASCII、42113 NoData、270 描述。
// 原点 = 控制点坐标 − 控制点像元号 × 像元大小；CRS 取 ProjectedCSType(3072) 或
// GeographicType(2048)，32767（用户自定义）视为未知。
// Header-only GeoTIFF probe: grid size, bands and CRS without decoding pixels.
export function readTiffHeader(path, includeRegistration = false) {
  // 2026-12-15：IFD 解析改用 server/tiff-ifd.mjs（与 server.mjs readTiff 同一份实现）：支持 BigTIFF，
  //   SSHORT/SLONG/RATIONAL 等类型按规范解析（修正原先按单字节读取的问题）。
  const reader = openFileReader(path)
  try {
    const { tags } = readTiffDirectory(reader, { tags: HEADER_TAGS, maxFieldBytes: 1024 * 1024 })
    // GeoKey 目录：前 4 个值是头，之后每 4 个值为一项 [键, 位置, 个数, 值]；
    // 这里只取位置为 0（值直接存在项内）的键。
    const geoKeys = tags.get(34735) || []
    // 按 GeoKey 目录的四元组查找指定地理键。
    const geoKey = (key) => { for (let i = 4; i + 3 < geoKeys.length; i += 4) if (geoKeys[i] === key && geoKeys[i + 1] === 0) return geoKeys[i + 3]; return null }
    const projected = geoKey(3072), geographic = geoKey(2048)
    const bits = (tags.get(258) || [8])[0], format = (tags.get(339) || [1])[0]
    const scale = tags.get(33550) || [], tie = tags.get(33922) || []
    const description = typeof tags.get(270) === 'string' ? tags.get(270) : ''
    const names = description.match(/(?:band names|image bands|metrics)\s*[:=]\s*\{([^}]*)\}/i)?.[1]
    const modelType = geoKey(1024)
    const crsCode = modelType === 1 ? projected : modelType === 2 ? geographic : null
    const orientation = (tags.get(274) || [1])[0]
    const rasterType = geoKey(1025)
    const matrix = tags.get(34264) || []
    let affine = null
    if (matrix.length === 16 && matrix.every(Number.isFinite) && matrix[12] === 0 && matrix[13] === 0 && matrix[15] === 1) {
      affine = [matrix[3], matrix[0], matrix[1], matrix[7], matrix[4], matrix[5]]
    } else if (!tags.has(34264) && scale.length === 3 && tie.length === 6 && scale.every(Number.isFinite) && tie.every(Number.isFinite) && scale[0] > 0 && scale[1] > 0) {
      affine = [tie[3] - tie[0] * scale[0], scale[0], 0, tie[4] + tie[1] * scale[1], 0, -scale[1]]
    }
    if (affine && rasterType === 2) {
      // Convert PixelIsPoint coordinates to the corner convention used by the area grid.
      affine[0] -= (affine[1] + affine[2]) / 2
      affine[3] -= (affine[4] + affine[5]) / 2
    }
    const registration = orientation === 1 && crsCode && crsCode !== 32767 && affine &&
      (rasterType === null || rasterType === 1 || rasterType === 2) ? { crs: `EPSG:${crsCode}`, affine } : null
    const grid = orientation === 1 && !tags.has(34264) && scale.length === 3 && tie.length === 6 &&
      scale.every(Number.isFinite) && tie.every(Number.isFinite) && scale[0] > 0 && scale[1] > 0 &&
      crsCode && crsCode !== 32767 ? { crs: `EPSG:${crsCode}`, scale, tie, geoKeys,
        geoParameters: tags.get(34736) || [], geoAscii: tags.get(34737) || '' } : null
    return {
      ...(includeRegistration ? { grid, registration, orientation, hasSpatialTags: [33550, 33922, 34264, 34735].some(tag => tags.has(tag)) } : {}),
      width: (tags.get(256) || [0])[0], height: (tags.get(257) || [0])[0], bands: (tags.get(277) || [1])[0],
      dataType: `${format === 3 ? 'Float' : format === 2 ? 'Int' : 'UInt'}${bits}`,
      crs: projected && projected !== 32767 ? `EPSG:${projected}` : geographic && geographic !== 32767 ? `EPSG:${geographic}` : '',
      pixelSizeX: scale[0] ?? null, pixelSizeY: scale[1] ?? null,
      originX: tie.length >= 6 && scale.length >= 2 ? tie[3] - tie[0] * scale[0] : tie[3] ?? null,
      originY: tie.length >= 6 && scale.length >= 2 ? tie[4] + tie[1] * scale[1] : tie[4] ?? null,
      noData: tags.has(42113) ? String(tags.get(42113)).trim() : null,
      bandNames: names ? names.split(',').map((value) => value.trim()) : null
    }
  } finally { reader.close() }
}

// 模块：栅格工具工厂。readTiff(path, band, includeValues) 返回完整解码结果
// （width/height/bands/values/crs/unit/pixelSize/origin…）；normalizeHostPath 与 windowsPath
// 负责主机路径与 Windows 路径互换。
// 2026-12-15：readTiffBands(path, bands) 为 server.mjs 注入的轻量多波段取值（一次解码，只返回数值）；
//   未注入时分地类统计退回逐波段 readTiff。
// 分地类统计全算的波段数上限；超过时只算代表波段与前端请求的波段。
export const CLASS_STATS_FULL_BANDS = MANY_BANDS
// 作用：在 0…count-1 中等间距取 8 个代表波段（含首尾）。
export function representativeBands(count, samples = 8) {
  if (count <= samples) return Array.from({ length: count }, (_, band) => band)
  return [...new Set(Array.from({ length: samples }, (_, index) => Math.round(index * (count - 1) / (samples - 1))))]
}

// 将读取和路径依赖绑定到影像浏览及统计工具。
export function createRasterTools({ readTiff, readTiffBands = null, normalizeHostPath, windowsPath }) {
  // 作用：逐个检查路径对应的文件（最多 32 个），不抛异常，把问题写进每项的 error。
  // 输出：{ path, exists, bytes, format, … }；.tif/.tiff 额外带 readTiffHeader 的头信息。
  function inspectRasters(paths) {
    return (Array.isArray(paths) ? paths.slice(0, 32) : []).map((value) => {
      const source = normalizeHostPath(String(value || '').trim().replace(/^"|"$/g, ''))
      if (!source) return { path: '', exists: false }
      if (!isAbsolute(source)) return { path: source, exists: false, error: '须为绝对路径' }
      const path = resolve(source)
      let fileStat
      try { fileStat = statSync(path) } catch { return { path: windowsPath(path), exists: false, error: '文件不存在' } }
      if (!fileStat.isFile()) return { path: windowsPath(path), exists: false, error: '文件不存在' }
      const info = { path: windowsPath(path), exists: true, bytes: fileStat.size,
        stamp: { mtimeMs: fileStat.mtimeMs, size: fileStat.size } }
      if (!/\.tiff?$/i.test(path)) return { ...info, format: extname(path).slice(1).toUpperCase() }
      try { return { ...info, format: 'GeoTIFF', ...readTiffHeader(path) } }
      catch (error) { return { ...info, format: 'TIFF', error: error.message } }
    })
  }

  // 作用：取一个波段给查看器显示。输出尺寸、CRS、像元大小、原点、Float32 值（base64）、
  // 统计量与 96 档直方图。
  // 步骤：1) 解码；2) step = ceil(max(宽, 高) / 2048)，每 step 个像元取一个样本；
  // 3) 对样本求分位数（1/2/98/99 %）与直方图；4) step > 1 时，count/最值/均值/标准差改用
  // 全部像元重新计算（stats.sampled 标记分位数基于样本）。
  // Float32 band values for the viewer; large grids are block-sampled to keep the payload bounded.
  function rasterBand(value, band) {
    const path = resolve(normalizeHostPath(String(value || '').trim()))
    let fileStat
    try { fileStat = statSync(path) } catch { throw new Error(`找不到栅格：${windowsPath(path)}`) }
    if (!/\.tiff?$/i.test(path) || !fileStat.isFile()) throw new Error(`找不到栅格：${windowsPath(path)}`)
    const tiff = readTiff(path, band, true)
    let registration = null
    try { registration = readTiffHeader(path, true).registration } catch { /* leave unverified grids unregistered */ }
    if (Number(band) >= tiff.bands) throw new Error(`波段序号 ${band} 超出范围：该栅格只有 ${tiff.bands} 个波段`)
    const step = Math.max(1, Math.ceil(Math.max(tiff.width, tiff.height) / 2048))
    const width = Math.ceil(tiff.width / step), height = Math.ceil(tiff.height / step)
    const output = new Float32Array(width * height)
    const finite = []
    let sum = 0, squares = 0
    for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) {
      const sample = tiff.values[Math.min(tiff.height - 1, y * step) * tiff.width + Math.min(tiff.width - 1, x * step)]
      output[y * width + x] = Number.isFinite(sample) ? sample : Number.NaN
      if (Number.isFinite(sample)) { finite.push(sample); sum += sample; squares += sample * sample }
    }
    const sorted = Float64Array.from(finite).sort()
    // 按分位位置取排序样本，索引限制在有效范围内。
    const quantile = (fraction) => sorted.length ? sorted[Math.min(sorted.length - 1, Math.max(0, Math.round((sorted.length - 1) * fraction)))] : null
    // FIX(2026-11-24 S11): count / minimum / maximum / mean / std come from every source pixel, not from the display sample
    // (a skipped extreme would otherwise be missing); the quantiles and the histogram stay on the sample (stats.sampled).
    let count = sorted.length
    let minimum = count ? sorted[0] : null, maximum = count ? sorted[count - 1] : null
    let mean = count ? sum / count : null, std = count ? Math.sqrt(Math.max(0, squares / count - (sum / count) ** 2)) : null
    if (step > 1) {
      let n = 0, lo = Infinity, hi = -Infinity, total = 0, totalSquares = 0, shift = null
      for (let index = 0; index < tiff.values.length; index += 1) {
        const sample = tiff.values[index]
        if (!Number.isFinite(sample)) continue
        // 数值处理：先减去首个有效值再累加平方和，避免大偏置（如开尔文温度）造成方差相消误差。
        if (shift === null) shift = sample   // shifted sums keep the variance stable for large offsets (e.g. Kelvin)
        n += 1
        if (sample < lo) lo = sample
        if (sample > hi) hi = sample
        total += sample - shift; totalSquares += (sample - shift) ** 2
      }
      if (n) {
        count = n; minimum = lo; maximum = hi
        mean = shift + total / n; std = Math.sqrt(Math.max(0, totalSquares / n - (total / n) ** 2))
      }
    }
    // 直方图：样本落在 [最小值, 最大值] 的 96 个等宽格内（最大值等于最小值时不统计）。
    const histogram = new Array(96).fill(0)
    if (sorted.length && maximum > minimum) for (const sample of sorted) histogram[Math.max(0, Math.min(95, Math.floor((sample - minimum) / (maximum - minimum) * 96)))] += 1
    return {
      path: windowsPath(path), band: tiff.band, bands: tiff.bands, bandNames: tiff.bandNames,
      width, height, sourceWidth: tiff.width, sourceHeight: tiff.height, step,
      crs: tiff.crs, unit: tiff.unit, pixelSizeX: tiff.pixelSizeX, pixelSizeY: tiff.pixelSizeY, originX: tiff.originX, originY: tiff.originY,
      registration,
      // 文件身份：前端用它做缓存键，输入栅格被改写后不会继续显示旧数据。
      stamp: { mtimeMs: fileStat.mtimeMs, size: fileStat.size },
      values: Buffer.from(output.buffer).toString('base64'),
      stats: { count, minimum, maximum, mean, std, sampled: step > 1,
        p1: quantile(.01), p2: quantile(.02), p98: quantile(.98), p99: quantile(.99) },
      histogram
    }
  }

  // 作用：按地表类型栅格逐类统计本次运行各产品每个波段的像元数、均值、标准差（及面积 km2）。
  // 输入：输出目录、类型栅格路径与波段（1 起）；输出：{ pixelAreaKm2, classes, products }。
  // 只统计同 CRS、同像元轴线及步长且网格对齐的重叠区域；类型码非有限值的像元不计。
  // Per-IGBP-class mean and standard deviation of every band of the run's products.
  function classStatistics(outputDir, typeFile, typeBand = 1, requestedBands = []) {
    typeFile = typeFile && normalizeHostPath(typeFile)
    if (!typeFile || !existsSync(typeFile)) throw new Error('找不到本次运行的地表类型栅格')
    if (!Number.isInteger(typeBand) || typeBand < 1) throw new Error('本次运行的地表类型波段无效')
    const type = readTiff(resolve(typeFile), typeBand - 1, true)
    if (type.band !== typeBand - 1) throw new Error('本次运行的地表类型波段不存在')
    const { registration } = readTiffHeader(resolve(typeFile), true)
    // 经纬度栅格的像元面积随纬度变化，逐行按球面计算；投影栅格按米制像元面积。
    // 球面面积只在 unit 为 '°' 时启用；米制只接受 'm'（以及旧服务端/测试约定的空单位），
    // 已知英尺/未知投影返回 null，由前端显示“—”。
    const [, xx, xy, originY, yx, yy] = registration?.affine || []
    const geographic = type.unit === '°' && xy === 0 && yx === 0
    // Empty unit is the legacy fixture/old-server contract and has always been
    // treated as metres; known feet are rejected below.
    const metric = type.unit === 'm' || type.unit === ''
    const area = metric && registration ? Math.abs(xx * yy - xy * yx) / 1e6 : null
    // 面积：经纬度栅格按球面逐行计算 R²·Δλ·Δφ·cos φ（φ 取该行中心纬度）；
    // 其他栅格每像元面积固定 = |dx·dy| / 1e6 km2。球面面积只在 unit 为 '°' 时启用。
    const radians = Math.PI / 180, earthRadiusKm = 6371.0088
    const rowArea = geographic
      ? Array.from({ length: type.height }, (_, row) => earthRadiusKm ** 2 * Math.abs(xx * radians) * Math.abs(yy * radians)
        * Math.abs(Math.cos((originY + (row + 0.5) * yy) * radians)))
      : null
    // 遍历运行输出里可能存在的产品文件；不存在的跳过。
    // 2026-12-15：加入大气层顶产品 optical_toa_reflectance.tif / tir_toa_brightness_temperature.tif；
    //   每个产品只解码一次（readTiffBands 一次取全部所需波段），不再逐波段调用 readTiff（512 次重复解析/预览/排序）；
    //   波段数 > CLASS_STATS_FULL_BANDS 时只算代表波段与 requestedBands（前端当前显示的波段），并在响应里注明。
    const products = {}
    const unmatched = []
    const notes = []
    const requested = (Array.isArray(requestedBands) ? requestedBands : []).map(Number).filter((band) => Number.isInteger(band) && band >= 0)
    for (const file of ['optical_reflectance.tif', 'optical_toa_reflectance.tif', 'tir_brightness_temperature.tif', 'tir_toa_brightness_temperature.tif', 'tir_surface_temperature.tif', 'components.tif', 'eb_forcing.tif', 'eb_fluxes.tif', 'lst.tif', 'lsct.tif', 'lai.tif', 'cab.tif']) {
      const path = join(outputDir, file)
      if (!existsSync(path)) continue
      const first = readTiffHeader(path, true)
      const offset = rasterGridOffset(registration, first.registration)
      if (!offset) { unmatched.push(file); continue }
      const left = Math.max(0, -offset.column), right = Math.min(first.width, type.width - offset.column)
      const top = Math.max(0, -offset.row), bottom = Math.min(first.height, type.height - offset.row)
      if (left >= right || top >= bottom) { unmatched.push(file); continue }
      const partial = first.bands > CLASS_STATS_FULL_BANDS
      const selected = partial
        ? [...new Set([...representativeBands(first.bands), ...requested.filter((band) => band < first.bands)])].sort((a, b) => a - b)
        : Array.from({ length: first.bands }, (_, band) => band)
      if (partial) notes.push(`${file} 共 ${first.bands} 个波段，分地类统计只计算了 ${selected.length} 个波段（代表波段与当前显示波段）`)
      // 有 readTiffBands 时一次解码取全部所需波段；否则（旧注入）退回逐波段 readTiff。
      const loaded = readTiffBands ? readTiffBands(path, selected) : null
      const bands = new Array(first.bands).fill(null)
      let bandNames = first.bandNames || loaded?.bandNames || null
      for (const band of selected) {
        let values = loaded?.values.get(band)
        if (!values) {
          if (loaded) continue
          const raster = readTiff(path, band, true)
          bandNames ||= raster.bandNames
          values = raster.values
        }
        // 以每类首个有效值为原点累计，避免温度偏置造成方差相消。
        const accumulator = new Map()
        for (let row = top; row < bottom; row += 1) {
          const typeRow = row + offset.row
          const valueStart = row * first.width, typeStart = typeRow * type.width + offset.column
          for (let column = left; column < right; column += 1) {
            const value = values[valueStart + column], code = type.values[typeStart + column]
            if (!Number.isFinite(value) || !Number.isFinite(code)) continue
            const entry = accumulator.get(code) || { count: 0, first: value, sum: 0, squares: 0, areaKm2: 0 }
            const centered = value - entry.first
            entry.count += 1; entry.sum += centered; entry.squares += centered * centered
            if (rowArea) entry.areaKm2 += rowArea[typeRow]
            accumulator.set(code, entry)
          }
        }
        bands[band] = Object.fromEntries([...accumulator].map(([code, entry]) => {
          const centeredMean = entry.sum / entry.count
          return [code, { count: entry.count, mean: entry.first + centeredMean,
            std: Math.sqrt(Math.max(0, entry.squares / entry.count - centeredMean ** 2)), ...(rowArea ? { areaKm2: entry.areaKm2 } : {}) }]
        }))
      }
      products[file] = { bandNames, bands, ...(partial ? { partial: true, computedBands: selected, totalBands: first.bands } : {}) }
    }
    const classes = new Map()
    for (const code of type.values) if (Number.isFinite(code)) classes.set(code, (classes.get(code) || 0) + 1)
    return { outputDir: windowsPath(outputDir), pixelAreaKm2: area || null,
      classes: [...classes].sort((a, b) => a[0] - b[0]).map(([code, pixels]) => ({ code, pixels })), products, unmatched,
      ...(notes.length ? { notes } : {}) }
  }

  // 对外接口。
  return { inspectRasters, rasterBand, classStatistics }
}
