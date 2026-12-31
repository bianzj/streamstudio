// ==========================================================================
// 文件：server/scene-retrieval/csm.mjs
// 功能：场景底座 CSM（Canonical Scene Model）的读取、校验与合成（OSSE 用）。CSM 是三维场景反演的几何输入：
//   csm.json（清单）+ 栅格（chm 必需；class、instance、dtm 可选）+ objects.json（可选）。格式见 docs/scene-retrieval.md。
//   {
//     "version": 1,
//     "grid": { "resolution": 0.5, "epsg": 32650 },            // 优先使用 CHM 的仿射和 CRS；清单用于核对或补充缺失信息
//     "rasters": { "chm": "chm.tif", "class": "class.tif", "instance": "instance_id.tif", "dtm": "dtm.tif" },
//     "classMap": { "1": { "name": "maize", "kind": "crop", "spectralName": "maize_leaf", "canopyName": "maize_crop_canopy",
//                          "crownRatio": 1.0, "laiPrior": 3.0 } },
//     "objects": "objects.json",
//     "background": { "patch": 5 }
//   }
//   kind ∈ tree / crop / grass / soil（其余值按 soil 处理并 warning）。instance 栅格 0 = 不属于任何对象。
// 健壮优先：缺 class 栅格时 CHM > 0 的像元都按第一个植被类别（没有则 crop）；缺 instance 时没有对象（反演退为 pixel /
//   背景斑块支撑域）；objects.json 里找不到的对象号照样建立对象（字段取缺省）并 warning。
// ==========================================================================
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, isAbsolute, join, resolve } from 'node:path'
import { geoTiffCrsFromEpsg, noDataMatcher, readFloatTiff, tiffBand, writeFloatTiff } from '../float-tiff.mjs'
import { CLASS_KIND_DEFAULTS } from './voxel-scene.mjs'

const KINDS = new Set(['tree', 'crop', 'grass', 'soil'])

// CSM 与观测共用同一网格约束：无 CRS 只作为局部坐标；已声明 CRS 则必须有可核对的米制投影和仿射。
export function metresPerPixel({ geoTransform: gt, crs, epsg }, label) {
  const ref = crs ?? (epsg == null ? null : geoTiffCrsFromEpsg(epsg))
  if (ref && (ref.type !== 'projected' || !Number.isInteger(ref.epsg) || ref.epsg <= 0 || ref.metersPerUnit !== 1))
    throw new Error(`${label}：CRS 不是可确认的米制投影${ref.epsg ? `（EPSG:${ref.epsg}）` : ''}；请先重投影到统一的米制北上网格`)
  if (gt == null) {
    if (ref) throw new Error(`${label}：声明了 CRS 但没有仿射，无法配准`)
    return null
  }
  if (gt.length !== 6 || !gt.every(Number.isFinite) || gt[1] <= 0 || gt[5] >= 0 || gt[2] !== 0 || gt[4] !== 0
    || Math.abs(gt[1] + gt[5]) > 1e-9 * gt[1])
    throw new Error(`${label}：需要北上方格（正东列、正南行、无旋转或剪切、x/y 分辨率相同）`)
  return gt[1]
}

// 作用：由数组与类别表组装内存中的 CSM（文件读取与合成都走这里）。
export function makeCsm({ width, height, resolution, geoTransform = null, crs = null, epsg = crs?.epsg ?? null, chm, classes = null, instance = null,
  dtm = null, classMap = {}, objects = [], background = {} }, warnings = []) {
  const n = width * height
  if (!(Number.isInteger(width) && Number.isInteger(height) && width > 0 && height > 0 && Number.isFinite(resolution) && resolution > 0))
    throw new Error(`CSM 网格无效：${width}×${height}，分辨率 ${resolution}`)
  if (!chm || chm.length !== n) throw new Error('CSM 缺少 chm 栅格或尺寸不符')
  const map = new Map()
  for (const [code, raw] of Object.entries(classMap || {})) {
    let kind = String(raw?.kind || '').toLowerCase()
    if (!KINDS.has(kind)) { warnings.push(`类别 ${code}（${raw?.name || ''}）的 kind “${raw?.kind}” 无效，按 soil 处理`); kind = 'soil' }
    map.set(Number(code), { ...CLASS_KIND_DEFAULTS[kind], ...raw, code: Number(code), kind, name: raw?.name || `class-${code}` })
  }
  let classArray = classes
  if (!classArray || classArray.length !== n) {
    if (classes) warnings.push('class 栅格尺寸与 chm 不符，已忽略')
    let veg = [...map.values()].find((c) => c.kind !== 'soil')
    if (!veg) { veg = { ...CLASS_KIND_DEFAULTS.crop, code: 1, kind: 'crop', name: 'vegetation' }; map.set(1, veg) }
    if (!map.has(0)) map.set(0, { ...CLASS_KIND_DEFAULTS.soil, code: 0, kind: 'soil', name: 'soil' })
    classArray = new Float32Array(n)
    for (let i = 0; i < n; i += 1) classArray[i] = chm[i] > 0 ? veg.code : 0
    warnings.push(`没有 class 栅格：CHM > 0 的像元按类别“${veg.name}”（${veg.kind}），其余为裸土`)
  }
  const instanceArray = instance && instance.length === n ? Int32Array.from(instance, (v) => (Number.isFinite(v) && v > 0 ? Math.round(v) : 0)) : new Int32Array(n)
  if (instance && instance.length !== n) warnings.push('instance 栅格尺寸与 chm 不符，已忽略（没有对象）')
  let dtmRelief = 0
  if (dtm && dtm.length === n) {
    let lo = Infinity, hi = -Infinity
    for (const v of dtm) if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v) }
    dtmRelief = Number.isFinite(hi - lo) ? hi - lo : 0
  }
  // 对象：instance 栅格里出现的编号；属性来自 objects 列表（按 id 匹配）。
  const given = new Map((Array.isArray(objects) ? objects : []).map((o) => [Number(o.id), o]))
  const pixels = new Map()
  for (let i = 0; i < n; i += 1) {
    const id = instanceArray[i]
    if (!id) continue
    let entry = pixels.get(id)
    if (!entry) { entry = { count: 0, classVotes: new Map(), sumX: 0, sumY: 0, maxChm: 0 }; pixels.set(id, entry) }
    entry.count += 1
    entry.classVotes.set(classArray[i], (entry.classVotes.get(classArray[i]) || 0) + 1)
    entry.sumX += i % width; entry.sumY += Math.floor(i / width)
    entry.maxChm = Math.max(entry.maxChm, Number(chm[i]) || 0)
  }
  const list = []
  let missing = 0
  for (const [id, entry] of [...pixels.entries()].sort((a, b) => a[0] - b[0])) {
    const meta = given.get(id) || {}
    if (!given.has(id) && given.size) missing += 1
    const votedClass = [...entry.classVotes.entries()].sort((a, b) => b[1] - a[1])[0][0]
    const cls = Number.isFinite(Number(meta.class)) && map.has(Number(meta.class)) ? Number(meta.class) : votedClass
    list.push({
      id, class: cls, pixels: entry.count, area: entry.count * resolution * resolution,
      centroid: [(entry.sumX / entry.count + 0.5) * resolution, (entry.sumY / entry.count + 0.5) * resolution],
      height: Number(meta.height) > 0 ? Number(meta.height) : entry.maxChm,
      confidence: Number.isFinite(Number(meta.confidence)) ? Number(meta.confidence) : 1,
      segmentation: ['ok', 'merged', 'fragment'].includes(meta.segmentation) ? meta.segmentation : 'ok',
      ...(meta.species ? { species: meta.species } : {}), ...(meta.prior ? { prior: meta.prior } : {}),
      ...(meta.name ? { name: meta.name } : {})
    })
  }
  if (missing) warnings.push(`${missing} 个对象在 objects.json 里没有记录，字段取缺省`)
  return {
    grid: { width, height, resolution, geoTransform, epsg, crs },
    chm: Float32Array.from(chm, (v) => (Number.isFinite(v) && v > 0 ? v : 0)),
    classes: classArray, instance: instanceArray, dtm: dtm && dtm.length === n ? dtm : null, dtmRelief,
    // 把栅格类别码映射成类别定义，未知码返回空。
    classMap: map, classOf: (code) => map.get(Number(code)) || null,
    objects: list, objectIndex: new Map(list.map((o, i) => [o.id, i])),
    background: { patch: Number(background?.patch) > 0 ? Number(background.patch) : 5 }
  }
}

// 作用：读取 csm.json（相对路径相对清单所在目录）。
export function loadCsm(manifestPath, warnings = []) {
  const text = readFileSync(manifestPath, 'utf8').replace(/^\uFEFF/, '')
  const manifest = JSON.parse(text)
  if (Number(manifest.version) !== 1) warnings.push(`csm.json version ${manifest.version} 未知，按 1 读取`)
  const base = dirname(manifestPath)
  // 按清单目录展开相对路径，保留绝对路径。
  const file = (value) => (value ? (isAbsolute(value) ? value : resolve(base, value)) : '')
  const rasters = manifest.rasters || {}
  if (!rasters.chm) throw new Error('csm.json 缺少 rasters.chm')
  const chmImage = readFloatTiff(file(rasters.chm))
  const { width, height, geoTransform } = chmImage
  if (chmImage.bands !== 1) throw new Error('chm.tif 必须为单波段')
  const declared = manifest.grid?.epsg == null ? null : Number(manifest.grid.epsg)
  if (declared !== null && (!Number.isInteger(declared) || declared <= 0 || declared >= 32767)) throw new Error('csm.json 的 grid.epsg 无效')
  if (chmImage.crs && declared !== null && chmImage.epsg !== declared)
    throw new Error(`csm.json 的 grid.epsg（${declared}）与 chm.tif 的 CRS（${chmImage.epsg ?? '无可识别 EPSG'}）不符`)
  const crs = chmImage.crs ?? (declared === null ? null : geoTiffCrsFromEpsg(declared))
  const epsg = crs?.epsg ?? null
  const resolution = metresPerPixel({ geoTransform, crs }, 'chm.tif') ?? Number(manifest.grid?.resolution)
  if (!Number.isFinite(resolution) || resolution <= 0) throw new Error('chm.tif 没有仿射，csm.json 须给有效的 grid.resolution（m）')
  if (!chmImage.crs && crs) warnings.push(`chm.tif 未声明 CRS，按 csm.json 的 EPSG:${epsg} 解读`)
  if (geoTransform && manifest.grid?.resolution != null && Math.abs(Number(manifest.grid.resolution) - resolution) > 1e-6 * resolution)
    warnings.push(`csm.json 的 grid.resolution ${manifest.grid.resolution} 与 chm.tif 的 ${resolution} 不同，按 chm.tif`)
  // 只在声明了对应输入时读取可选栅格。
  const readOptional = (key) => {
    const path = file(rasters[key])
    if (!path) return null
    if (!existsSync(path)) { warnings.push(`找不到 ${key} 栅格 ${path}，已忽略`); return null }
    try {
      const image = readFloatTiff(path)
      if (image.width !== width || image.height !== height) throw new Error(`尺寸 ${image.width}×${image.height} 与 chm 不同`)
      if (image.bands !== 1) throw new Error('须为单波段')
      metresPerPixel(image, key)
      // 与 chm 同一规则：栅格无 CRS 时按清单 / chm 的 EPSG 解读（并 warning），有 CRS 时须与 chm 一致。
      if (!image.crs && epsg !== null) warnings.push(`${key} 栅格未声明 CRS，按 chm / csm.json 的 EPSG:${epsg} 解读`)
      else if (image.epsg !== epsg) throw new Error(`CRS 与 chm 不同（${image.epsg ?? '无可识别 EPSG'} 与 ${epsg ?? '未声明'}）`)
      if (Boolean(image.geoTransform) !== Boolean(geoTransform)
        || (geoTransform && geoTransform.some((v, i) => Math.abs(image.geoTransform[i] - v) > 1e-6 * resolution)))
        throw new Error('像元仿射或原点与 chm 不同')
      // 先在读取精度上判 noData（float32 栅格比 Math.fround(noData)），再转 Float32Array。
      const raw = tiffBand(image, 0)
      const isNoData = noDataMatcher(image.noData, raw)
      // instance 可能是 Int32/UInt32（GDAL 常见）：用 Float64Array 保留 > 2^24 的对象号，makeCsm 再转 Int32Array。
      const Type = key === 'instance' ? Float64Array : Float32Array
      return Type.from(raw, (v) => (isNoData(v) ? NaN : v))
    } catch (error) { warnings.push(`${key} 栅格读不了（${error.message}），已忽略`); return null }
  }
  const chmRaw = tiffBand(chmImage, 0)
  const chmNoData = noDataMatcher(chmImage.noData, chmRaw)
  const chm = Float32Array.from(chmRaw, (v) => (chmNoData(v) ? 0 : v))
  let objects = []
  if (manifest.objects) {
    const objectsPath = typeof manifest.objects === 'string' ? file(manifest.objects) : ''
    try {
      const raw = objectsPath ? JSON.parse(readFileSync(objectsPath, 'utf8').replace(/^\uFEFF/, '')) : manifest.objects
      objects = Array.isArray(raw) ? raw : Array.isArray(raw?.objects) ? raw.objects : []
    } catch (error) { warnings.push(`objects.json 读不了（${error.message}），对象字段取缺省`) }
  }
  return makeCsm({ width, height, resolution, geoTransform, crs, epsg, chm,
    classes: readOptional('class'), instance: readOptional('instance'), dtm: readOptional('dtm'),
    classMap: manifest.classMap || {}, objects, background: manifest.background }, warnings)
}

// 作用：补成正方形（在东侧、南侧补裸土，栅格左上角不动）。体元平行投影的影像只在正方形计算域上与场景逐像元对齐
//   （2026-12-16 实测：长方形计算域的平行投影影像按包围球拟合，场景只占影像中部且两轴比例不同），所以反演一律用正方形域。
export function padCsmToSquare(csm) {
  const { width, height } = csm.grid
  if (width === height) return csm
  const size = Math.max(width, height)
  // 把已有栅格扩展到目标正方形，用指定值填充外圈。
  const grow = (src, fill, Type = Float32Array) => {
    const out = new Type(size * size).fill(fill)
    for (let r = 0; r < height; r += 1) out.set(src.subarray(r * width, (r + 1) * width), r * size)
    return out
  }
  const soilCode = [...csm.classMap.values()].find((c) => c.kind === 'soil')?.code ?? 0
  const classMap = Object.fromEntries([...csm.classMap.values()].map((c) => [c.code, c]))
  if (!csm.classMap.has(soilCode)) classMap[soilCode] = { name: 'soil', kind: 'soil' }
  const padded = makeCsm({ width: size, height: size, resolution: csm.grid.resolution, geoTransform: csm.grid.geoTransform, crs: csm.grid.crs, epsg: csm.grid.epsg,
    chm: grow(csm.chm, 0), classes: grow(csm.classes, soilCode), instance: grow(Float32Array.from(csm.instance), 0),
    dtm: csm.dtm ? grow(csm.dtm, NaN) : null, classMap, objects: csm.objects, background: csm.background })
  padded.padded = { width, height }
  return padded
}

// 作用：把内存中的 CSM 写成磁盘格式（csm.json + chm/class/instance(+dtm) GeoTIFF + objects.json），供示例与外部工具使用。
export function writeCsm(csm, dir, { epsg = csm.grid.epsg } = {}) {
  mkdirSync(dir, { recursive: true })
  const { width, height, resolution } = csm.grid
  const geoTransform = csm.grid.geoTransform || [0, resolution, 0, 0, 0, -resolution]
  const linearUnit = epsg === csm.grid.epsg && csm.grid.crs?.metersPerUnit === 1 ? 9001 : null
  // 按场景宽高写出单层浮点栅格。
  const write = (name, band) => writeFloatTiff(join(dir, name), { width, height, bands: [band], geoTransform, epsg, linearUnit, noData: -9999 })
  write('chm.tif', csm.chm)
  write('class.tif', csm.classes)
  write('instance_id.tif', Float32Array.from(csm.instance))
  if (csm.dtm) write('dtm.tif', csm.dtm)
  writeFileSync(join(dir, 'objects.json'), JSON.stringify(csm.objects.map((o) => ({ id: o.id, class: o.class, height: +o.height.toFixed(3),
    confidence: o.confidence, segmentation: o.segmentation, ...(o.name ? { name: o.name } : {}) })), null, 1), 'utf8')
  const classMap = Object.fromEntries([...csm.classMap.values()].map(({ code, ...rest }) => [code, rest]))
  writeFileSync(join(dir, 'csm.json'), JSON.stringify({ version: 1, grid: { resolution, ...(epsg ? { epsg } : {}) },
    rasters: { chm: 'chm.tif', class: 'class.tif', instance: 'instance_id.tif', ...(csm.dtm ? { dtm: 'dtm.tif' } : {}) },
    classMap, objects: 'objects.json', background: csm.background }, null, 1), 'utf8')
}

// ---------- 合成场景（OSSE 与示例） ----------
// 作物地块：plotsX × plotsY 个矩形地块，每块 plotSize m，地块间留 gap m 裸土；冠层高 canopyHeight。
export function syntheticCropCsm({ plotsX = 3, plotsY = 3, plotSize = 20, gap = 2, resolution = 0.5, canopyHeight = 1.5,
  className = 'crop', spectralName = 'maize_leaf', canopyName = 'maize_crop_canopy', laiPrior = 2.5 } = {}) {
  const width = Math.round((plotsX * (plotSize + gap) + gap) / resolution)
  const height = Math.round((plotsY * (plotSize + gap) + gap) / resolution)
  const chm = new Float32Array(width * height)
  const classes = new Float32Array(width * height)
  const instance = new Float32Array(width * height)
  const objects = []
  for (let py = 0; py < plotsY; py += 1) for (let px = 0; px < plotsX; px += 1) {
    const id = py * plotsX + px + 1
    objects.push({ id, class: 1, name: `plot-${id}` })
    const x0 = Math.round((gap + px * (plotSize + gap)) / resolution), y0 = Math.round((gap + py * (plotSize + gap)) / resolution)
    const size = Math.round(plotSize / resolution)
    for (let r = y0; r < y0 + size; r += 1) for (let c = x0; c < x0 + size; c += 1) {
      const i = r * width + c
      chm[i] = canopyHeight; classes[i] = 1; instance[i] = id
    }
  }
  return makeCsm({ width, height, resolution, chm, classes, instance, objects,
    classMap: { 0: { name: 'soil', kind: 'soil' }, 1: { name: className, kind: 'crop', spectralName, canopyName, laiPrior } } })
}

// 林分：在 size × size m 内按最小间距随机放 count 株树（种子可复现），椭球树冠，树高 / 冠幅随机。
export function syntheticTreeCsm({ size = 60, count = 25, resolution = 0.5, seed = 7, heightRange = [8, 14], radiusRange = [2, 3.5],
  crownRatio = 0.6, spectralName = 'broadleaf_tree_leaf', canopyName = 'tree_leaf_canopy', laiPrior = 3 } = {}) {
  let state = (seed >>> 0) || 1
  // 用可复现的线性同余序列生成合成场景随机样本。
  const uniform = () => { state = (state * 1664525 + 1013904223) >>> 0; return (state + 0.5) / 4294967296 }
  const n = Math.round(size / resolution)
  const chm = new Float32Array(n * n), classes = new Float32Array(n * n), instance = new Float32Array(n * n)
  const trees = []
  for (let attempt = 0; trees.length < count && attempt < count * 200; attempt += 1) {
    const radius = radiusRange[0] + uniform() * (radiusRange[1] - radiusRange[0])
    const x = radius + uniform() * (size - 2 * radius), y = radius + uniform() * (size - 2 * radius)
    if (trees.some((t) => Math.hypot(t.x - x, t.y - y) < (t.radius + radius) * 0.95)) continue
    trees.push({ id: trees.length + 1, x, y, radius, height: heightRange[0] + uniform() * (heightRange[1] - heightRange[0]) })
  }
  for (const tree of trees) {
    const crownBase = tree.height * (1 - crownRatio)
    const halfDepth = (tree.height - crownBase) / 2, centre = crownBase + halfDepth
    for (let r = Math.floor((tree.y - tree.radius) / resolution); r <= Math.ceil((tree.y + tree.radius) / resolution); r += 1)
      for (let c = Math.floor((tree.x - tree.radius) / resolution); c <= Math.ceil((tree.x + tree.radius) / resolution); c += 1) {
        if (r < 0 || c < 0 || r >= n || c >= n) continue
        const d = Math.hypot((c + 0.5) * resolution - tree.x, (r + 0.5) * resolution - tree.y) / tree.radius
        if (d > 1) continue
        const top = centre + halfDepth * Math.sqrt(1 - d * d)  // 椭球上表面
        const i = r * n + c
        if (top > chm[i]) { chm[i] = top; classes[i] = 1; instance[i] = tree.id }
      }
  }
  return makeCsm({ width: n, height: n, resolution, chm, classes, instance,
    objects: trees.map((t) => ({ id: t.id, class: 1, height: t.height, name: `tree-${t.id}` })),
    classMap: { 0: { name: 'soil', kind: 'soil' }, 1: { name: 'broadleaf', kind: 'tree', spectralName, canopyName, crownRatio, laiPrior } } })
}
