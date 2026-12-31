// ==========================================================================
// 文件：server/scene-retrieval/tiles.mjs
// 功能：大区域分块。CSM 切成“核心区 + 缓冲带”的正方形块，逐块反演（观测影像不裁剪，只平移原点；落在块外的观测像元
//   由观测算子自动跳过），再把各块核心区的产品拼成全图：pixel/*.tif 按核心区粘贴，对象按质心所在块取估计。
//   缓冲带内的单元也参与反演（为核心区提供阴影、多次散射与 PSF 的上下文），但结果丢弃。
// 规模依据：体元引擎单块显存上限（VoxelRT 约 8950 万体元、VoxelEB 约 6700 万体元）与反演单块单元上限 2500。
// ==========================================================================
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { noDataMatcher, readFloatTiff, writeFloatTiff } from '../float-tiff.mjs'
import { makeCsm, padCsmToSquare } from './csm.mjs'

const MOSAIC_PRODUCTS = ['lai.tif', 'cab.tif', 'soil_moisture.tif', 'component_temperature.tif', 'canopy_temperature.tif', 'soil_moisture_eb.tif']

// 作用：切出 CSM 的一个矩形（行 r0..r0+h−1、列 c0..c0+w−1），地理变换随之平移；对象由 instance 栅格重新统计。
export function cropCsm(csm, r0, c0, h, w) {
  const { width, resolution } = csm.grid
  // 按子块边界从原栅格复制连续行片段。
  const take = (src, Type = Float32Array) => {
    const out = new Type(w * h)
    for (let r = 0; r < h; r += 1) out.set(src.subarray((r0 + r) * width + c0, (r0 + r) * width + c0 + w), r * w)
    return out
  }
  // 没有地理参考时也给块一个相对全图左上角的变换（米），块产品与对象坐标因此与全图一致。
  const base = csm.grid.geoTransform || [0, resolution, 0, 0, 0, -resolution]
  const gt = [base[0] + c0 * resolution, resolution, 0, base[3] - r0 * resolution, 0, -resolution]
  const classMap = Object.fromEntries([...csm.classMap.values()].map((c) => [c.code, c]))
  const sub = makeCsm({ width: w, height: h, resolution, geoTransform: gt, epsg: csm.grid.epsg, chm: take(csm.chm), classes: take(csm.classes),
    instance: take(Float32Array.from(csm.instance)), dtm: csm.dtm ? take(csm.dtm) : null, classMap, objects: csm.objects, background: csm.background })
  return sub
}

// 作用：分块方案。size / buffer 单位 m；返回 [{ index, core: {r0,c0,h,w}, window: {r0,c0,h,w} }]（CSM 像元坐标）。
export function planTiles(csm, { size, buffer }) {
  const { width, height, resolution } = csm.grid
  const coreN = Math.max(1, Math.round(size / resolution))
  const bufN = Math.max(0, Math.round(buffer / resolution))
  const tiles = []
  for (let r = 0; r < height; r += coreN) for (let c = 0; c < width; c += coreN) {
    const core = { r0: r, c0: c, h: Math.min(coreN, height - r), w: Math.min(coreN, width - c) }
    const wr0 = Math.max(0, r - bufN), wc0 = Math.max(0, c - bufN)
    const wr1 = Math.min(height, r + core.h + bufN), wc1 = Math.min(width, c + core.w + bufN)
    tiles.push({ index: tiles.length, core, window: { r0: wr0, c0: wc0, h: wr1 - wr0, w: wc1 - wc0 } })
  }
  return tiles
}

// 作用：是否需要分块与缺省块尺寸。CSM 任一边超过 maxTile（缺省 160 m）时分块；缓冲带缺省 = max(15 m, 2 × 最大观测像元,
//   1.5 × 最大对象尺度)。
export function tilingOf(csm, observations, tile = {}, light = {}) {
  const extent = Math.max(csm.grid.width, csm.grid.height) * csm.grid.resolution
  const maxTile = Number(tile.size) > 0 ? Number(tile.size) : 160
  if (tile.enabled === false || (!(Number(tile.size) > 0) && extent <= maxTile)) return null
  const maxPixel = Math.max(0, ...observations.map((o) => o.pixelSize))
  const maxObject = Math.max(0, ...csm.objects.map((o) => Math.sqrt(o.area)))
  let maxHeight = 0
  for (const h of csm.chm) if (Number.isFinite(h)) maxHeight = Math.max(maxHeight, h)
  // 按最大高度和限幅视角估计水平位移。
  const angleShift = (angle) => maxHeight * Math.tan(Math.min(89, Math.abs(Number(angle) || 0)) * Math.PI / 180)
  const maxSunShift = Math.max(angleShift(light?.zenith), ...observations.map((o) => angleShift(o.sun?.zenith)))
  const maxViewShift = Math.max(0, ...observations.map((o) => angleShift(o.view?.vza)))
  const maxPsfReach = Math.max(0, ...observations.map((o) => o.psf?.type === 'gaussian' ? 2 * o.psf.fwhm / 2.354820045 : o.pixelSize / 2))
  // runTiled 用掉一半缓冲带作为边缘保护：剩余区域至少覆盖位移及 PSF 支撑。
  const recommendedBuffer = Math.max(15, 2 * maxPixel, 1.5 * maxObject, 2 * (maxSunShift + maxViewShift + maxPsfReach))
  const buffer = Number(tile.buffer) >= 0 && tile.buffer !== undefined ? Number(tile.buffer) : recommendedBuffer
  return { size: maxTile, buffer, recommendedBuffer }
}

// 作用：逐块运行 runTile(tileCsm, tileObservations, tileDir, tile)，再拼接产品。runTile 返回 { summary }（retrieveAndWrite 的结果）。
export async function runTiled({ csm, observations, outputDir, tiling, runTile, log = () => {}, signal }) {
  const tiles = planTiles(csm, tiling)
  log(`分块：${tiles.length} 块（核心 ${tiling.size} m，缓冲 ${tiling.buffer} m）`)
  const results = []
  for (const tile of tiles) {
    if (signal?.aborted) break
    const { r0, c0, h, w } = tile.window
    const sub = padCsmToSquare(cropCsm(csm, r0, c0, h, w))
    const res = csm.grid.resolution
    // 块内可用观测区：块窗口内缩半个缓冲带（全图边界一侧不缩）。
    const margin = 0.5 * tiling.buffer
    const validArea = {
      e0: c0 > 0 ? margin : 0, e1: w * res - (c0 + w < csm.grid.width ? margin : 0),
      s0: r0 > 0 ? margin : 0, s1: h * res - (r0 + h < csm.grid.height ? margin : 0)
    }
    const tileObs = observations.map((o) => ({ ...o, origin: [o.origin[0] - c0 * res, o.origin[1] - r0 * res], validArea }))
    const dir = join(outputDir, 'tiles', `tile-${String(tile.index).padStart(3, '0')}`)
    log(`块 ${tile.index + 1}/${tiles.length}：窗口 ${w}×${h} 像元（起点 行 ${r0} 列 ${c0}），对象 ${sub.objects.length}`)
    try {
      const out = await runTile(sub, tileObs, dir, tile)
      const status = out.summary?.status
      results.push({ tile, dir, ok: ['converged', 'completed', 'degraded'].includes(status) && Boolean(out.result),
        summary: out.summary, error: out.summary?.error })
    } catch (error) {
      log(`块 ${tile.index + 1} 失败（${error.message}），该块无产品，其余块照常`)
      results.push({ tile, dir, ok: false, error: error.message })
    }
  }
  const { files, droppedObjects } = mosaic({ csm, outputDir, results })
  // 块 ok 但缺少其他 ok 块有的产品（如热红外失败的块没有 component_temperature.tif）：拼图里该块核心区为 nodata，逐块记录。
  const produced = new Set()
  // 筛选该块实际生成且可参与拼接的产品。
  const productsOf = (r) => new Set(MOSAIC_PRODUCTS.filter((name) => {
    const path = join(r.dir, 'pixel', name)
    return r.summary?.files?.includes(path) && existsSync(path)
  }))
  const present = new Map(results.filter((r) => r.ok).map((r) => [r, productsOf(r)]))
  for (const set of present.values()) for (const name of set) produced.add(name)
  const warnings = []
  for (const [r, set] of present) {
    const missing = [...produced].filter((name) => !set.has(name))
    if (missing.length) {
      r.missingProducts = missing
      warnings.push(`块 ${r.tile.index + 1} 缺少产品 ${missing.join('、')}，拼图中该块核心区为 nodata`)
    }
  }
  if (droppedObjects) warnings.push(`${droppedObjects} 个对象的质心落在失败块（或不在任何可用块核心区），未写入 objects_retrieved.geojson`)
  for (const text of warnings) log(text)
  return { tiles: results.map((r) => ({ index: r.tile.index, core: r.tile.core, window: r.tile.window, ok: r.ok, error: r.error || null,
    status: r.summary?.status, runs: r.summary?.runs, chi2PerObservation: r.summary?.chi2PerObservation, dir: r.dir,
    warnings: r.summary?.warnings, files: r.summary?.files, ...(r.missingProducts ? { missingProducts: r.missingProducts } : {}) })),
    files, results, droppedObjects, warnings }
}

// 作用：拼接各块核心区的逐像元产品与对象。返回 { files, droppedObjects（质心不在任何可用块核心区的对象数）}。
function mosaic({ csm, outputDir, results }) {
  const { width, height, resolution, geoTransform, epsg } = csm.grid
  const valid = csm.padded || { width, height }
  const files = []
  for (const name of MOSAIC_PRODUCTS) {
    let bands = null
    for (const r of results) {
      if (!r.ok) continue
      const path = join(r.dir, 'pixel', name)
      if (!r.summary.files?.includes(path) || !existsSync(path)) continue
      const image = readFloatTiff(path)
      if (!bands) bands = Array.from({ length: image.bands }, () => new Float32Array(valid.width * valid.height).fill(NaN))
      const isNoData = noDataMatcher(image.noData, image.data)
      const { core, window } = r.tile
      for (let rr = 0; rr < core.h; rr += 1) for (let cc = 0; cc < core.w; cc += 1) {
        const R = core.r0 + rr, C = core.c0 + cc
        if (R >= valid.height || C >= valid.width) continue
        const lr = R - window.r0, lc = C - window.c0
        if (lr >= image.height || lc >= image.width) continue
        for (let b = 0; b < image.bands; b += 1) {
          const v = image.data[b * image.width * image.height + lr * image.width + lc]
          bands[b][R * valid.width + C] = isNoData(v) ? NaN : v
        }
      }
    }
    if (!bands) continue
    const path = join(outputDir, 'pixel', name)
    writeFloatTiff(path, { width: valid.width, height: valid.height, bands, geoTransform: geoTransform || [0, resolution, 0, 0, 0, -resolution], epsg, noData: -9999 })
    files.push(path)
  }
  // 对象：按全图质心所在核心区取该块的估计。
  const owner = new Map()
  let droppedObjects = 0
  for (const object of csm.objects) {
    const C = Math.floor(object.centroid[0] / resolution), R = Math.floor(object.centroid[1] / resolution)
    const r = results.find((x) => x.ok && R >= x.tile.core.r0 && R < x.tile.core.r0 + x.tile.core.h && C >= x.tile.core.c0 && C < x.tile.core.c0 + x.tile.core.w)
    if (r) owner.set(object.id, r)
    else droppedObjects += 1
  }
  const features = []
  for (const r of results) {
    if (!r.ok) continue
    const path = join(r.dir, 'objects_retrieved.geojson')
    if (!existsSync(path)) continue
    const fc = JSON.parse(readFileSync(path, 'utf8'))
    for (const f of fc.features || []) if (owner.get(f.properties?.id) === r) features.push({ ...f, properties: { ...f.properties, tile: r.tile.index } })
  }
  mkdirSync(outputDir, { recursive: true })
  const geojson = join(outputDir, 'objects_retrieved.geojson')
  writeFileSync(geojson, JSON.stringify({ type: 'FeatureCollection', ...(epsg ? { crs: { type: 'name', properties: { name: `EPSG:${epsg}` } } } : {}), features }, null, 1), 'utf8')
  files.push(geojson)
  return { files, droppedObjects }
}
