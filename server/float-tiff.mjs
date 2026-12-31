// ==========================================================================
// 文件：server/float-tiff.mjs
// 功能：float32 GeoTIFF 的最小读写（2026-12-16，三维场景反演 server/scene-retrieval 用；回归工具 tools/regression/tiff.mjs
//   改为从这里转出，读取只保留这一份实现）。
// 读取 readFloatTiff(path)：支持引擎与 GDAL 常见写法——条带或分块、无压缩或 DEFLATE、无预测器、
//   像素交错（PlanarConfiguration 1）或按波段（2），TIFF 与 BigTIFF。按 SampleFormat（339：1 无符号整数、2 有符号整数、
//   3 浮点，缺省 1）与 BitsPerSample 解码：整数 8/16/32 位、浮点 32/64 位，其余组合抛出明确错误（2026-12-17：原先不看
//   SampleFormat，GDAL 写的 Int32 instance_id.tif 被当 float 读成 0）。data 布局 [band][row][column]：float32 与 ≤ 16 位整数
//   为 Float32Array（精确），32 位整数与 float64 为 Float64Array（精确）。
//   字节数为 0 的稀疏块（GDAL SPARSE_OK）不解压，按 noData（没有时 0）填充。
//   geoTransform 为像元外角的 GDAL 六元组（含 PixelIsPoint 的半像元修正，无仿射时为 null）；
//   crs 为 GeoKey 水平 CRS（无声明时为 null），epsg 为水平 CRS 编号，rasterType 为 GeoTIFF 像元类型码（默认 1）。
//   noData 来自 GDAL_NODATA 标签（没有时为 null）；与 data 比较请用 noDataMatcher（float32 数据须与 Math.fround(noData) 比）。
// 写出 writeFloatTiff(path, { width, height, bands, geoTransform?, epsg?, linearUnit?, noData?, description? })：bands 为每波段一个
//   长度 width·height 的数组（行优先，第 0 行在上 = 北），按波段存储、无压缩。geoTransform 只支持北上（无旋转）。
//   epsg 给出时写 GeoKeyDirectory（投影坐标系 ProjectedCSTypeGeoKey，4326 等地理坐标系写 GeographicTypeGeoKey）。
// ==========================================================================
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import { inflateSync } from 'node:zlib'

const TYPE_SIZE = { 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 16: 8 }
const GEOGRAPHIC_EPSG = new Set([4258, 4267, 4269, 4326, 4490, 4610])
const METRIC_PROJECTED_EPSG = new Set([2154, 27700, 3031, 3035, 3395, 3413, 3857, 6933])

// 作用：noData 判定。values 为将要比较的数组（Float32Array 时按 float32 精度比较）；noData 为 NaN 时用 Number.isNaN；
//   noData 为 null/undefined 或不是有限数/NaN 时永远为 false。
export function noDataMatcher(noData, values = null) {
  if (noData === null || noData === undefined) return () => false
  const value = Number(noData)
  if (Number.isNaN(value)) return (v) => Number.isNaN(v)
  const target = values instanceof Float32Array ? Math.fround(value) : value
  return (v) => v === target
}

// 未给投影单位 GeoKey 时，仅对明确知道单位的 EPSG 回退；不把未知 EPSG 默认为米。
export function geoTiffCrsFromEpsg(epsg) {
  // 判断 EPSG 编号是否落入闭区间。
  const inRange = (lo, hi) => epsg >= lo && epsg <= hi
  const metres = METRIC_PROJECTED_EPSG.has(epsg) || inRange(32601, 32660) || inRange(32701, 32760) // WGS 84 UTM
    || inRange(26901, 26923) || inRange(25828, 25838) || inRange(4491, 4554) // NAD83 UTM、ETRS89 UTM、CGCS2000 高斯-克吕格
  return { type: metres ? 'projected' : GEOGRAPHIC_EPSG.has(epsg) ? 'geographic' : 'unknown', epsg,
    linearUnit: metres ? 9001 : null, metersPerUnit: metres ? 1 : null }
}

// 从 GeoKey 目录提取坐标参考与栅格定位信息。
function readGeoKeys(tags, path) {
  const dir = tags.get(34735)
  if (!dir) return { crs: null, rasterType: 1 }
  // 报告带文件路径的 GeoKey 目录错误。
  const invalid = () => { throw new Error(`GeoKeyDirectory 无效：${path}`) }
  if (dir.length < 4 || dir[0] !== 1 || dir[1] !== 1 || ![0, 1].includes(dir[2]) || dir.length < 4 + 4 * dir[3]) invalid()
  const keys = new Map()
  for (let i = 0; i < dir[3]; i += 1) {
    const [key, location, count, offset] = dir.slice(4 + 4 * i, 8 + 4 * i)
    if (keys.has(key)) invalid()
    keys.set(key, { location, count, offset })
  }
  // 从指定标签读取单个键值，缺键时返回空。
  const scalar = (key, source = 34735) => {
    if (!keys.has(key)) return null
    const { location, count, offset } = keys.get(key)
    if (!location && source === 34735 && count === 1) return offset
    if (location === source && count === 1 && tags.get(location)?.[offset] !== undefined) return tags.get(location)[offset]
    return invalid()
  }
  const model = scalar(1024), rasterType = scalar(1025) ?? 1
  if (rasterType !== 1 && rasterType !== 2) throw new Error(`不支持 GeoTIFF RasterType ${rasterType}：${path}`)
  const projected = scalar(3072), geographic = scalar(2048)
  // 排除未指定和用户自定义的 EPSG 保留值。
  const validEpsg = (code) => code > 0 && code < 32767 ? code : null
  // 投影 CRS 的 2048 是底层地理 CRS，不能把它误作水平 EPSG。
  const type = model === 1 || (model === null && projected !== null) ? 'projected'
    : model === 2 || (model === null && geographic !== null) ? 'geographic'
      : model === 3 ? 'geocentric' : 'unknown'
  if ((type === 'geographic' || type === 'geocentric') && projected !== null) invalid()
  const epsg = validEpsg(type === 'projected' ? projected : type === 'unknown' ? null : geographic)
  const declaredUnit = scalar(3076), customUnitSize = scalar(3077, 34736)
  if (customUnitSize !== null && (!Number.isFinite(customUnitSize) || customUnitSize <= 0)) invalid()
  const fallback = epsg === null ? null : geoTiffCrsFromEpsg(epsg)
  if (type === 'projected' && fallback?.type === 'geographic') invalid()
  const linearUnit = type === 'projected' ? (declaredUnit ?? fallback?.linearUnit ?? null) : null
  const metersPerUnit = linearUnit === 9001 ? 1 : linearUnit === 9002 ? 0.3048 : linearUnit === 9003 ? 1200 / 3937
    : linearUnit === 32767 ? customUnitSize : null
  // 仅标记 PixelIsArea/Point 的目录不是 CRS；用户自定义投影或不完整 CRS 则不可当作无 CRS。
  const hasCrs = [...keys.keys()].some((key) => key !== 1025 && (key === 1024 || key === 1026 || key >= 2048 && key < 4096))
  return { crs: hasCrs ? { type, epsg, linearUnit, metersPerUnit } : null, rasterType }
}

// 按矩阵或比例与控制点恢复栅格仿射变换。
function readGeoTransform(tags, rasterType, path) {
  const matrix = tags.get(34264), scale = tags.get(33550), tie = tags.get(33922)
  // 拒绝不能确定有效仿射关系的数据。
  const invalid = () => { throw new Error(`GeoTIFF 仿射无效或不受支持（需要仿射而非仅控制点）：${path}`) }
  let gt
  if (tie && (!tie.length || tie.length % 6 !== 0 || !tie.every(Number.isFinite))) invalid()
  if (matrix) {
    // ModelTransformation 是按行排列的 4×4 齐次矩阵；这里只取 2D 仿射，不允许透视项或 X/Y 依赖高程。
    if (scale || matrix.length !== 16 || !matrix.every(Number.isFinite) || matrix[2] !== 0 || matrix[6] !== 0
      || matrix[12] !== 0 || matrix[13] !== 0 || matrix[14] !== 0 || matrix[15] !== 1) invalid()
    gt = [matrix[3], matrix[0], matrix[1], matrix[7], matrix[4], matrix[5]]
  } else if (scale || tie) {
    if (scale?.length !== 3 || !scale.every(Number.isFinite) || scale[0] === 0 || scale[1] === 0 || !tie) invalid()
    // 北向坐标与向下递增的栅格行相反；保留符号，让上层发现南上或镜像栅格。
    gt = [tie[3] - tie[0] * scale[0], scale[0], 0, tie[4] + tie[1] * scale[1], 0, -scale[1]]
  } else return null
  if (tie) for (let i = matrix ? 0 : 6; i < tie.length; i += 6) {
    if (Math.abs(gt[0] + tie[i] * gt[1] + tie[i + 1] * gt[2] - tie[i + 3]) > 1e-6 * Math.hypot(gt[1], gt[2])
      || Math.abs(gt[3] + tie[i] * gt[4] + tie[i + 1] * gt[5] - tie[i + 4]) > 1e-6 * Math.hypot(gt[4], gt[5])) invalid()
  }
  if (rasterType === 2) {  // PixelIsPoint 的 (0,0) 是中心；对齐统一使用像元外角。
    gt[0] -= (gt[1] + gt[2]) / 2
    gt[3] -= (gt[4] + gt[5]) / 2
  }
  const determinant = gt[1] * gt[5] - gt[2] * gt[4]
  if (!gt.every(Number.isFinite) || !Number.isFinite(determinant) || determinant === 0) invalid()
  return gt
}

// 按字节序、分块和交错方式解码多波段 TIFF。
export function readFloatTiff(path) {
  const buffer = readFileSync(path)
  const little = buffer.toString('ascii', 0, 2) === 'II'
  // 按文件字节序读无符号 16 位值。
  const u16 = (o) => (little ? buffer.readUInt16LE(o) : buffer.readUInt16BE(o))
  // 按文件字节序读无符号 32 位值。
  const u32 = (o) => (little ? buffer.readUInt32LE(o) : buffer.readUInt32BE(o))
  // 读取 BigTIFF 的 64 位字段并转为 JS 数值。
  const u64 = (o) => Number(little ? buffer.readBigUInt64LE(o) : buffer.readBigUInt64BE(o))
  // 按文件字节序读双精度标签。
  const f64 = (o) => (little ? buffer.readDoubleLE(o) : buffer.readDoubleBE(o))
  const big = u16(2) === 43
  const ifd = big ? u64(8) : u32(4)
  const count = big ? u64(ifd) : u16(ifd)
  const entrySize = big ? 20 : 12
  const tags = new Map()
  for (let i = 0; i < count; i += 1) {
    const at = ifd + (big ? 8 : 2) + i * entrySize
    const tag = u16(at), type = u16(at + 2), n = big ? u64(at + 4) : u32(at + 4)
    if ((tag === 34735 && type !== 3) || ([33550, 33922, 34264, 34736].includes(tag) && type !== 12))
      throw new Error(`GeoTIFF 标签 ${tag} 类型无效：${path}`)
    const bytes = (TYPE_SIZE[type] || 1) * n
    const inline = big ? 8 : 4
    const offset = bytes <= inline ? at + (big ? 12 : 8) : (big ? u64(at + 12) : u32(at + 8))
    const values = []
    for (let k = 0; k < n && k < 1 << 22; k += 1) {
      if (type === 3) values.push(u16(offset + 2 * k))
      else if (type === 4) values.push(u32(offset + 4 * k))
      else if (type === 16) values.push(u64(offset + 8 * k))
      else if (type === 12) values.push(f64(offset + 8 * k))
      else values.push(buffer[offset + k])
    }
    tags.set(tag, values)
  }
  const { crs, rasterType } = readGeoKeys(tags, path)
  const geoTransform = readGeoTransform(tags, rasterType, path)
  if ((tags.get(274) || [1])[0] !== 1) throw new Error(`只支持左上起始的 TIFF Orientation：${path}`)
  const width = tags.get(256)[0], height = tags.get(257)[0]
  const bands = (tags.get(277) || [1])[0]
  const compression = (tags.get(259) || [1])[0]
  const planar = (tags.get(284) || [1])[0]
  const predictor = (tags.get(317) || [1])[0]
  const samplesPerPixel = planar === 2 ? 1 : bands
  const bitsList = tags.get(258) || [1]
  const formatList = tags.get(339) || [1]
  const bits = bitsList[0], format = formatList[0]
  if (bitsList.some((b) => b !== bits) || formatList.some((f) => f !== format))
    throw new Error(`各波段 BitsPerSample / SampleFormat 不一致，不支持：${path}`)
  // 每种（SampleFormat, BitsPerSample）组合的读取函数与输出数组类型。
  const readers = {
    '1:8': [1, (b, i) => b.readUInt8(i), Float32Array],
    '1:16': [2, (b, i) => (little ? b.readUInt16LE(i) : b.readUInt16BE(i)), Float32Array],
    '1:32': [4, (b, i) => (little ? b.readUInt32LE(i) : b.readUInt32BE(i)), Float64Array],
    '2:8': [1, (b, i) => b.readInt8(i), Float32Array],
    '2:16': [2, (b, i) => (little ? b.readInt16LE(i) : b.readInt16BE(i)), Float32Array],
    '2:32': [4, (b, i) => (little ? b.readInt32LE(i) : b.readInt32BE(i)), Float64Array],
    '3:32': [4, (b, i) => (little ? b.readFloatLE(i) : b.readFloatBE(i)), Float32Array],
    '3:64': [8, (b, i) => (little ? b.readDoubleLE(i) : b.readDoubleBE(i)), Float64Array]
  }
  const reader = readers[`${format}:${bits}`]
  if (!reader) throw new Error(`不支持的样本类型 SampleFormat ${format}（1 无符号整数、2 有符号整数、3 浮点）× BitsPerSample ${bits}`
    + `（整数只支持 8/16/32 位，浮点只支持 32/64 位）：${path}`)
  const [sampleBytes, read, ArrayType] = reader
  if (predictor !== 1) throw new Error(`不支持预测器 ${predictor}：${path}`)
  // 按压缩标记选择原始数据或解压缩分支。
  const decode = (chunk) => (compression === 1 ? chunk : compression === 8 || compression === 32946 ? inflateSync(chunk) : (() => { throw new Error(`不支持压缩 ${compression}：${path}`) })())
  let noData = null
  const noDataTag = tags.get(42113)
  if (noDataTag) {
    const text = String.fromCharCode(...noDataTag).replace(/\0+$/, '').trim()
    const value = Number(text)
    // GDAL 对 NaN nodata 写 "nan"；保留为 NaN（比较时用 noDataMatcher → Number.isNaN）。
    if (text && (Number.isFinite(value) || /^[+-]?nan$/i.test(text))) noData = Number.isFinite(value) ? value : NaN
  }
  const data = new ArrayType(width * height * bands)
  const tiled = tags.has(322)
  const offsets = tiled ? tags.get(324) : tags.get(273)
  const counts = tiled ? tags.get(325) : tags.get(279)
  const blockWidth = tiled ? tags.get(322)[0] : width
  const blockHeight = tiled ? tags.get(323)[0] : (tags.get(278) || [height])[0]
  const across = Math.ceil(width / blockWidth), down = Math.ceil(height / blockHeight)
  const perBand = across * down
  for (let block = 0; block < offsets.length; block += 1) {
    const band0 = planar === 2 ? Math.floor(block / perBand) : 0
    const index = planar === 2 ? block % perBand : block
    const bx = (index % across) * blockWidth, by = Math.floor(index / across) * blockHeight
    const samples = samplesPerPixel
    // 稀疏块（字节数 0，GDAL SPARSE_OK）：不解压（空 DEFLATE 流会抛错），按 noData（没有时 0）填充。
    if (!counts[block]) {
      const fill = noData ?? 0
      if (fill !== 0) for (let y = 0; y < blockHeight && by + y < height; y += 1)
        for (let x = 0; x < blockWidth && bx + x < width; x += 1)
          for (let s = 0; s < samples; s += 1) data[(planar === 2 ? band0 : s) * width * height + (by + y) * width + bx + x] = fill
      continue
    }
    const raw = decode(buffer.subarray(offsets[block], offsets[block] + counts[block]))
    for (let y = 0; y < blockHeight && by + y < height; y += 1)
      for (let x = 0; x < blockWidth; x += 1) {
        if (bx + x >= width) continue
        for (let s = 0; s < samples; s += 1) {
          const at = ((y * blockWidth + x) * samples + s) * sampleBytes
          if (at + sampleBytes > raw.length) continue
          const band = planar === 2 ? band0 : s
          data[band * width * height + (by + y) * width + bx + x] = read(raw, at)
        }
      }
  }
  return { width, height, bands, data, geoTransform, crs, epsg: crs?.epsg ?? null, rasterType, noData }
}

// 作用：取一个波段（与 data 同类型的视图，不复制）。
export function tiffBand(image, band) {
  const n = image.width * image.height
  return image.data.subarray(band * n, (band + 1) * n)
}

// 写入浮点栅格及可选的地理参考和无数据标记。
export function writeFloatTiff(path, { width, height, bands, geoTransform = null, epsg = null, linearUnit = null, noData = null, description = '' }) {
  const n = bands.length
  if (!(width > 0 && height > 0 && n > 0)) throw new Error(`TIFF 尺寸无效：${width}×${height}×${n}`)
  const entries = []
  // 保存待写的目录项及其字节载荷。
  const push = (tag, type, count, buffer) => entries.push({ tag, type, count, buffer })
  // 按小端序编码 SHORT 数组标签。
  const shorts = (tag, values) => { const b = Buffer.alloc(2 * values.length); values.forEach((x, i) => b.writeUInt16LE(x, 2 * i)); push(tag, 3, values.length, b) }
  // 按小端序编码 LONG 数组标签。
  const longs = (tag, values) => { const b = Buffer.alloc(4 * values.length); values.forEach((x, i) => b.writeUInt32LE(x >>> 0, 4 * i)); push(tag, 4, values.length, b) }
  // 按小端序编码双精度数组标签。
  const doubles = (tag, values) => { const b = Buffer.alloc(8 * values.length); values.forEach((x, i) => b.writeDoubleLE(x, 8 * i)); push(tag, 12, values.length, b) }
  // 为文本补零终止符并按字节数登记长度。
  const ascii = (tag, text) => { const b = Buffer.from(`${text}\0`, 'utf8'); push(tag, 2, b.length, b) }
  const plane = width * height * 4
  // 先占位 StripOffsets，排版后回填。
  longs(256, [width]); longs(257, [height]); shorts(258, Array(n).fill(32)); shorts(259, [1]); shorts(262, [1])
  if (description) ascii(270, description)
  longs(273, Array(n).fill(0)); shorts(277, [n]); longs(278, [height]); longs(279, Array(n).fill(plane))
  shorts(284, [2]); shorts(339, Array(n).fill(3))
  if (geoTransform) {
    if (geoTransform[2] !== 0 || geoTransform[4] !== 0) throw new Error('只支持北上（无旋转）的地理变换')
    doubles(33550, [geoTransform[1], -geoTransform[5], 0])
    doubles(33922, [0, 0, 0, geoTransform[0], geoTransform[3], 0])
    if (Number.isInteger(epsg) && epsg > 0) {
      const geographic = GEOGRAPHIC_EPSG.has(epsg)
      const projectedUnit = !geographic && linearUnit != null
      // GeoKeyDirectory：版本 1.1.0；GTModelType（1 投影 / 2 地理）、GTRasterType = 1（PixelIsArea）、坐标系键。
      shorts(34735, [1, 1, 0, projectedUnit ? 4 : 3, 1024, 0, 1, geographic ? 2 : 1, 1025, 0, 1, 1,
        geographic ? 2048 : 3072, 0, 1, epsg, ...(projectedUnit ? [3076, 0, 1, linearUnit] : [])])
    }
  }
  if (noData !== null && noData !== undefined) ascii(42113, String(noData))
  entries.sort((a, b) => a.tag - b.tag)
  const ifdSize = 2 + entries.length * 12 + 4
  let cursor = 8 + ifdSize
  const placed = entries.map((entry) => {
    if (entry.buffer.length <= 4) return { ...entry, offset: null }
    const offset = cursor
    cursor += entry.buffer.length + (entry.buffer.length % 2)
    return { ...entry, offset }
  })
  const dataStart = cursor + ((8 - (cursor % 8)) % 8)
  const strips = placed.find((entry) => entry.tag === 273)
  for (let b = 0; b < n; b += 1) strips.buffer.writeUInt32LE(dataStart + b * plane, 4 * b)
  const out = Buffer.alloc(dataStart + n * plane)
  out.write('II', 0, 'ascii'); out.writeUInt16LE(42, 2); out.writeUInt32LE(8, 4)
  out.writeUInt16LE(placed.length, 8)
  placed.forEach((entry, i) => {
    const at = 10 + i * 12
    out.writeUInt16LE(entry.tag, at); out.writeUInt16LE(entry.type, at + 2); out.writeUInt32LE(entry.count, at + 4)
    if (entry.offset === null) entry.buffer.copy(out, at + 8)
    else { out.writeUInt32LE(entry.offset, at + 8); entry.buffer.copy(out, entry.offset) }
  })
  out.writeUInt32LE(0, 10 + placed.length * 12)
  bands.forEach((band, b) => {
    if (band.length !== width * height) throw new Error(`第 ${b + 1} 波段长度 ${band.length} ≠ ${width}×${height}`)
    const base = dataStart + b * plane
    for (let i = 0; i < width * height; i += 1) out.writeFloatLE(Number.isFinite(band[i]) ? band[i] : (noData ?? NaN), base + 4 * i)
  })
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, out)
}
