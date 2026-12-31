// ==========================================================================
// 文件：server/scene-retrieval/observation.mjs
// 功能：观测算子的“传感器端”：把体元引擎的高分辨率模拟影像（与 CSM 同一北上网格、像元 = 体元）按观测像元的
//   点扩散函数（PSF）聚合到观测网格；并给出每个观测像元的“影响范围”（哪些支撑单元会改变它），用于雅可比着色。
// 观测（一景）：{ name, bands（nm，≤ 50 视为 µm）, values（Float32Array，[band][row][col]）, width, height,
//   pixelSize（m）, origin（观测影像左上角相对 CSM 左上角的东向/南向偏移 m，缺省 [0, 0]）, sigma（每波段 1σ）,
//   psf：{ type: 'box' | 'gaussian', fwhm（m，仅 gaussian，缺省 = pixelSize）}, view：{ vza, vaa }, sun：{ zenith, azimuth }（可选）}。
// 观测值为非有限数或等于 noData 的像元不参与；PSF 支撑不在场景内的观测像元也不参与并计数。
// 非天底视角不能逐像元对齐；comparison: 'window-mean' 可显式选用 1×1 全域窗口的近似比较（带 validArea 时只平均
//   validArea 内的细像元，足迹须与 validArea 重合；不带时足迹须等于整个正方形模拟域）。
// overpass（可选，ISO UTC）原样保留，供阶段 0 像元引擎使用。
// ==========================================================================
import { noDataMatcher, readFloatTiff } from '../float-tiff.mjs'
import { metresPerPixel } from './csm.mjs'

// 保留反演模块的旧导出名，判据和三尺度对照工具共用同一实现。
import { bandToNm, isThermalBand as isThermalBandNm } from '../../src/renderer/src/param-defaults.js'
export { bandToNm, isThermalBandNm }

// 输入为已换算为 nm 的自定义波段（continuousBands 关闭）；返回各请求波段在引擎 TIFF 中的零基索引。
// ProjectJson::sensorBands() 将正数四舍五入到 6 位小数、去重、升序，至多保留 800 项。
export function engineBandMapping(nms) {
  const keys = Array.from(nms, (nm) => {
    const key = Math.round(nm * 1e6)
    if (!Number.isSafeInteger(key) || key <= 0) throw new Error(`无效的引擎波段（nm）：${nm}`)
    return key
  })
  const unique = [...new Set(keys)].sort((a, b) => a - b)
  if (unique.length > 800) throw new Error('VoxelRT 最多输出 800 个不同波段，无法映射全部请求')
  const indices = new Map(unique.map((key, i) => [key, i]))
  return keys.map((key) => indices.get(key))
}

// 作用：GeoTIFF 只在可比较的坐标系里自动求偏移；无仿射时由用户给定局部米制网格。
export function loadObservation(spec, csm, warnings = []) {
  const image = readFloatTiff(spec.image)
  const label = `观测 ${spec.name || spec.image}`
  const bands = spec.bands || []
  if (!Array.isArray(bands) || bands.length !== image.bands) throw new Error(`${label}：bands 与影像波段数 ${image.bands} 不符`)
  const tiffPixel = metresPerPixel(image, label), csmPixel = metresPerPixel(csm.grid, 'CSM chm')
  const csmEpsg = csm.grid.crs?.epsg ?? csm.grid.epsg ?? null
  const hasOrigin = spec.origin != null
  let origin = spec.origin ?? [0, 0]
  const pixelSize = tiffPixel ?? Number(spec.pixelSize)
  if (tiffPixel !== null && csmPixel !== null) {
    if (image.epsg !== csmEpsg)
      throw new Error(`${label}：CRS 与 CSM 不兼容（${image.epsg ?? '未声明'} 与 ${csmEpsg ?? '未声明'}）；请先统一投影`)
    origin = [image.geoTransform[0] - csm.grid.geoTransform[0], csm.grid.geoTransform[3] - image.geoTransform[3]]
    if (!image.crs) warnings.push(`${label} 与 CSM 均未声明 CRS：假定两份仿射使用同一局部米制坐标系`)
  } else if (tiffPixel !== null) {
    if (image.crs || !hasOrigin) throw new Error(`${label}：CSM 没有可比较的仿射；仅无 CRS 的局部影像可显式提供 origin（m）配准`)
    warnings.push(`${label}：CSM 无仿射，按给定的局部 origin 和影像像元大小（m）对齐`)
  } else {
    if (!(Number.isFinite(pixelSize) && pixelSize > 0)) throw new Error(`${label}：没有仿射，须给有效的 pixelSize（m）`)
    if (csmEpsg !== null && !hasOrigin) throw new Error(`${label}：影像无参考而 CSM 有 CRS，须显式给局部 origin（m）`)
    warnings.push(`${label} 无仿射：按局部 pixelSize 和 ${hasOrigin ? '给定的 origin' : '默认 origin [0, 0]'}（m）对齐`)
  }
  const values = Float32Array.from(image.data)
  const noData = spec.noData ?? image.noData
  // values 是 float32：与 Math.fround(noData) 比较（double 的 −3.4e38 等与 float32 值 === 不成立）。
  const isNoData = noDataMatcher(noData, values)
  for (let i = 0; i < values.length; i += 1) if (isNoData(values[i])) values[i] = NaN
  return normalizeObservation({ ...spec, bands, values, width: image.width, height: image.height, pixelSize, origin }, warnings)
}

const NADIR_TOLERANCE_DEG = 1
const WINDOW_TOLERANCE_M = 1e-6

// 检查比较方式与视角、窗口范围是否相容。
function checkComparison(obs) {
  const label = `观测 ${obs.name || 'obs'}`
  const comparison = obs.comparison ?? 'pixel'
  const vza = Number(obs.view?.vza ?? 0)
  if (!Number.isFinite(vza)) throw new Error(`${label}：VZA 必须为有限数`)
  if (comparison !== 'pixel' && comparison !== 'window-mean') throw new Error(`${label}：不支持 comparison ${comparison}`)
  if (comparison === 'pixel' && Math.abs(vza) > NADIR_TOLERANCE_DEG)
    throw new Error(`${label}：|VZA| > ${NADIR_TOLERANCE_DEG}° 不能当作北上逐像元约束；仅可显式选用 comparison: 'window-mean' 近似比较`)
  if (comparison === 'window-mean'
    && (obs.width !== 1 || obs.height !== 1 || obs.psf.type !== 'box'
      || (!obs.validArea && obs.origin.some((offset) => Math.abs(offset) > WINDOW_TOLERANCE_M))))
    throw new Error(`${label}：window-mean 须为单个 box 像元；无 validArea 时原点须为 [0, 0]`)
  return comparison
}

// 作用：规整观测（σ 缺省：光学 max(sigmaFloor, relativeSigma × 反射率)，sigmaFloor 缺省 0.005、relativeSigma 缺省 2%；热红外 0.5 K）。
export const OPTICAL_SIGMA_FLOOR = 0.005
// 整理波段、像元几何、误差和比较选项供算子使用。
export function normalizeObservation(obs, warnings = []) {
  const bands = obs.bands.map(bandToNm)
  if (bands.some((nm) => !Number.isFinite(nm) || nm <= 0)) throw new Error(`观测 ${obs.name || 'obs'}：bands 须为正的有限波长`)
  const pixelSize = Number(obs.pixelSize)
  const origin = Array.isArray(obs.origin) ? obs.origin.map(Number) : obs.origin == null ? [0, 0] : []
  if (!Number.isFinite(pixelSize) || pixelSize <= 0 || origin.length !== 2 || !origin.every(Number.isFinite))
    throw new Error(`观测 ${obs.name || 'obs'}：需有效的 pixelSize 和两个有限数的 origin（m）`)
  const sigma = bands.map((nm, b) => {
    const given = Array.isArray(obs.sigma) ? Number(obs.sigma[b]) : Number(obs.sigma)
    return given > 0 ? given : null
  })
  const relative = Number(obs.relativeSigma) > 0 ? Number(obs.relativeSigma) : 0.02
  const floor = Number(obs.sigmaFloor) > 0 ? Number(obs.sigmaFloor) : OPTICAL_SIGMA_FLOOR
  const psfType = obs.psf?.type === 'gaussian' ? 'gaussian' : 'box'
  const givenFwhm = Number(obs.psf?.fwhm)
  const fwhm = Number.isFinite(givenFwhm) && givenFwhm > 0 ? givenFwhm : pixelSize
  const normalized = {
    name: obs.name || 'obs', bands, values: obs.values, width: obs.width, height: obs.height, pixelSize,
    origin, sigma, relativeSigma: relative, sigmaFloor: floor, psf: { type: psfType, fwhm },
    view: { vza: Number(obs.view?.vza ?? 0), vaa: Number(obs.view?.vaa) || 0 }, sun: obs.sun || null,
    comparison: obs.comparison ?? 'pixel', ...(obs.validArea ? { validArea: obs.validArea } : {}),
    ...(obs.overpass ? { overpass: obs.overpass } : {})
  }
  if (checkComparison(normalized) === 'window-mean') warnings.push(`观测 ${normalized.name}：以全域窗口均值近似比较，不做逐像元配准`)
  return normalized
}

// 优先取波段指定的正标准差，否则按观测值估算。
export function sigmaOf(obs, band, value) {
  if (obs.sigma[band] > 0) return obs.sigma[band]
  return isThermalBandNm(obs.bands[band]) ? 0.5 : Math.max(obs.sigmaFloor ?? OPTICAL_SIGMA_FLOOR, obs.relativeSigma * Math.abs(value))
}

// 作用：聚合算子。fine：模拟影像网格 { width, height, pixel（m）}（左上角 = CSM 左上角，北上）。
//   返回 { rows: [{ obsPixel, fine: Int32Array, weight: Float64Array }], outside }：观测像元 = 支撑内细像元的加权平均。
//   box：权重 = 细像元与观测足迹交叠的面积；gaussian：σ = fwhm / 2.3548，截到 ±2σ，权重按中心距离。
export function aggregationOperator(obs, fine) {
  const comparison = checkComparison(obs)
  const p = obs.pixelSize, q = fine.pixel
  const extentE = fine.width * q, extentS = fine.height * q
  if (comparison === 'window-mean') {
    const va = obs.validArea
    if (!va) {
      if (!(fine.width > 0 && fine.width === fine.height && extentE > 0 && Number.isFinite(extentE)
        && Math.abs(p - extentE) <= WINDOW_TOLERANCE_M))
        throw new Error(`观测 ${obs.name || 'obs'}：window-mean 的 box 足迹须等于整个正方形模拟域（${extentE}×${extentS} m）`)
      const n = fine.width * fine.height
      return { rows: [{ obsPixel: 0, fine: Int32Array.from({ length: n }, (_, i) => i), weight: new Float64Array(n).fill(1 / n) }], outside: 0 }
    }
    // 有 validArea（补齐正方形前的原场景、或调用方给的可用区）：与无 validArea 时同一判据，只是对象换成 validArea——
    //   左上角与观测原点重合、较长边 = 足迹边长 p（长方形场景的短边一侧只是足迹超出场景，与补齐前相同），且在模拟域内；
    //   只平均 validArea 内的细像元（权重 = 交叠面积），补齐的裸土不进入均值。
    const [oe, os] = obs.origin
    const edgeTol = WINDOW_TOLERANCE_M + 8 * Number.EPSILON * Math.max(extentE, extentS)
    if (!([va.e0, va.e1, va.s0, va.s1].every(Number.isFinite) && va.e1 > va.e0 && va.s1 > va.s0
      && va.e0 >= -edgeTol && va.s0 >= -edgeTol && va.e1 <= extentE + edgeTol && va.s1 <= extentS + edgeTol
      && Math.abs(va.e0 - oe) <= edgeTol && Math.abs(va.s0 - os) <= edgeTol
      && Math.abs(Math.max(va.e1 - va.e0, va.s1 - va.s0) - p) <= edgeTol))
      throw new Error(`观测 ${obs.name || 'obs'}：window-mean 的 box 足迹（原点 ${oe}, ${os}，边长 ${p} m）须与 validArea `
        + `（东 ${va.e0}–${va.e1}、南 ${va.s0}–${va.s1} m）左上角重合、边长等于其较长边，且 validArea 在模拟域（${extentE}×${extentS} m）内`)
    const index = [], weight = []
    let total = 0
    for (let r = Math.max(0, Math.floor(va.s0 / q)); r < Math.min(fine.height, Math.ceil(va.s1 / q)); r += 1)
      for (let c = Math.max(0, Math.floor(va.e0 / q)); c < Math.min(fine.width, Math.ceil(va.e1 / q)); c += 1) {
        const dx = Math.min(va.e1, (c + 1) * q) - Math.max(va.e0, c * q)
        const dy = Math.min(va.s1, (r + 1) * q) - Math.max(va.s0, r * q)
        if (dx <= 0 || dy <= 0) continue
        index.push(r * fine.width + c); weight.push(dx * dy); total += dx * dy
      }
    if (!(total > 0)) return { rows: [], outside: 1 }
    return { rows: [{ obsPixel: 0, fine: Int32Array.from(index), weight: Float64Array.from(weight, (w) => w / total) }], outside: 0 }
  }
  const rows = []
  const gaussian = obs.psf.type === 'gaussian'
  const sigma = obs.psf.fwhm / 2.354820045
  const reach = gaussian ? 2 * sigma : p / 2
  // 只扫与模拟影像范围相交的观测像元（分块时观测影像远大于块）。
  const j0 = Math.max(0, Math.floor((-reach - obs.origin[0]) / p) - 1), j1 = Math.min(obs.width - 1, Math.ceil((extentE + reach - obs.origin[0]) / p))
  const i0 = Math.max(0, Math.floor((-reach - obs.origin[1]) / p) - 1), i1 = Math.min(obs.height - 1, Math.ceil((extentS + reach - obs.origin[1]) / p))
  let outside = obs.width * obs.height - Math.max(0, j1 - j0 + 1) * Math.max(0, i1 - i0 + 1)
  const tol = 1e-9 * p + 8 * Number.EPSILON * Math.max(extentE, extentS)
  // 小数网格的同一边可能差几个 ULP（如 0.3 与 3 × 0.1），不应凭空添加支撑像元。
  const snapEdge = (edge) => {
    const aligned = Math.round(edge / q) * q
    return Math.abs(edge - aligned) <= 8 * Number.EPSILON * Math.max(q, Math.abs(edge)) ? aligned : edge
  }
  for (let i = i0; i <= i1; i += 1) for (let j = j0; j <= j1; j += 1) {
    const cx = obs.origin[0] + (j + 0.5) * p, cy = obs.origin[1] + (i + 0.5) * p // 东向、南向（m，自 CSM 左上角）
    // box 的相邻边从同一个网格边坐标计算，避免中心 ± 半宽在两边产生不同的舍入。
    const left = gaussian ? cx - reach : snapEdge(obs.origin[0] + j * p), right = gaussian ? cx + reach : snapEdge(obs.origin[0] + (j + 1) * p)
    const top = gaussian ? cy - reach : snapEdge(obs.origin[1] + i * p), bottom = gaussian ? cy + reach : snapEdge(obs.origin[1] + (i + 1) * p)
    // validArea（分块时由 tiles.mjs 给出，块内米坐标）：PSF 支撑须整个落在其中，避免块边缘缺少邻域（阴影、散射）的观测像元。
    const va = obs.validArea
    if (va && (left < va.e0 - 1e-6 || right > va.e1 + 1e-6 || top < va.s0 - 1e-6 || bottom > va.s1 + 1e-6)) { outside += 1; continue }
    if (!gaussian && (left < -tol || right > extentE + tol || top < -tol || bottom > extentS + tol)) { outside += 1; continue }
    const c0 = gaussian ? Math.floor(left / q) : Math.max(0, Math.floor(left / q))
    const r0 = gaussian ? Math.floor(top / q) : Math.max(0, Math.floor(top / q))
    const c1 = gaussian ? Math.ceil(right / q) + 1 : Math.min(fine.width, Math.ceil(right / q))
    const r1 = gaussian ? Math.ceil(bottom / q) + 1 : Math.min(fine.height, Math.ceil(bottom / q))
    const index = [], weight = []
    let total = 0, inside = 0
    for (let r = r0; r < r1; r += 1) for (let c = c0; c < c1; c += 1) {
      let w
      if (gaussian) {
        const d2 = ((c + 0.5) * q - cx) ** 2 + ((r + 0.5) * q - cy) ** 2
        if (d2 > reach * reach) continue
        w = Math.exp(-d2 / (2 * sigma * sigma))
        total += w
        if (r < 0 || c < 0 || r >= fine.height || c >= fine.width) continue
      } else {
        const dx = Math.min(right, (c + 1) * q) - Math.max(left, c * q)
        const dy = Math.min(bottom, (r + 1) * q) - Math.max(top, r * q)
        if (dx <= 0 || dy <= 0) continue // 仅边界接触不贡献权重
        w = dx * dy
      }
      inside += w
      index.push(r * fine.width + c)
      weight.push(w)
    }
    if (!(inside > 0) || (gaussian && inside < 0.999 * total)) { outside += 1; continue }
    rows.push({ obsPixel: i * obs.width + j, fine: Int32Array.from(index), weight: Float64Array.from(weight, (w) => w / inside) })
  }
  return { rows, outside }
}

// 作用：把模拟影像（readFloatTiff 结果）按聚合算子与波段映射算成观测向量。bandIndex[b] = 模拟影像中的波段号。
//   VoxelRT 未覆盖像元为 0：光学 0 视为无数据，按剩余权重归一（全部无数据则为 NaN）。
export function applyAggregation(op, image, bandIndex) {
  const n = image.width * image.height
  return bandIndex.map((sb) => {
    const out = new Float64Array(op.rows.length)
    op.rows.forEach((row, k) => {
      let s = 0, w = 0
      for (let m = 0; m < row.fine.length; m += 1) {
        const v = image.data[sb * n + row.fine[m]]
        if (!Number.isFinite(v) || v === 0) continue
        s += v * row.weight[m]; w += row.weight[m]
      }
      out[k] = w > 0.5 ? s / w : NaN
    })
    return out
  })
}

// 作用：每个支撑单元影响到的观测行（聚合算子行号）。单元 u 的影响区 = 它的细像元集合按 dilate（m）膨胀后与 PSF 支撑相交。
//   unitOfFine：Int32Array（细像元 → 单元号，−1 = 无）。返回 Array<Set<rowIndex>>。
export function unitInfluence(op, fine, unitOfFine, unitCount, dilate) {
  const radius = Math.max(0, Math.ceil(dilate / fine.pixel))
  // 先算每个细像元的“近邻单元集合”（膨胀），用逐单元的包围盒扫描避免 O(N·r²·U)。
  const near = new Map()   // fine index → Set(units)
  const boxes = Array.from({ length: unitCount }, () => ({ r0: Infinity, r1: -1, c0: Infinity, c1: -1 }))
  for (let i = 0; i < unitOfFine.length; i += 1) {
    const u = unitOfFine[i]
    if (u < 0) continue
    const r = Math.floor(i / fine.width), c = i % fine.width, b = boxes[u]
    b.r0 = Math.min(b.r0, r); b.r1 = Math.max(b.r1, r); b.c0 = Math.min(b.c0, c); b.c1 = Math.max(b.c1, c)
  }
  boxes.forEach((b, u) => {
    if (b.r1 < 0) return
    for (let r = Math.max(0, b.r0 - radius); r <= Math.min(fine.height - 1, b.r1 + radius); r += 1)
      for (let c = Math.max(0, b.c0 - radius); c <= Math.min(fine.width - 1, b.c1 + radius); c += 1) {
        const k = r * fine.width + c
        let set = near.get(k)
        if (!set) { set = new Set(); near.set(k, set) }
        set.add(u)
      }
  })
  const influence = Array.from({ length: unitCount }, () => new Set())
  op.rows.forEach((row, k) => {
    for (const f of row.fine) {
      const set = near.get(f)
      if (set) for (const u of set) influence[u].add(k)
    }
  })
  return influence
}

// 作用：贪心着色——影响区（任一景的观测行）相交的单元不同色。influences：每景一个 unitInfluence 结果。
//   返回 { color: Int32Array, colors }。按影响区大小降序着色（大单元先着色，颜色数更少）。
export function colorUnits(unitCount, influences) {
  const color = new Int32Array(unitCount).fill(-1)
  const order = [...Array(unitCount).keys()].sort((a, b) => influences.reduce((s, inf) => s + inf[b].size - inf[a].size, 0))
  // 每景每行已占用的颜色集合。
  const used = influences.map(() => new Map())
  let colors = 0
  for (const u of order) {
    const taken = new Set()
    influences.forEach((inf, s) => { for (const row of inf[u]) { const set = used[s].get(row); if (set) for (const c of set) taken.add(c) } })
    let c = 0
    while (taken.has(c)) c += 1
    color[u] = c
    colors = Math.max(colors, c + 1)
    influences.forEach((inf, s) => { for (const row of inf[u]) { let set = used[s].get(row); if (!set) { set = new Set(); used[s].set(row, set) } set.add(c) } })
  }
  return { color, colors }
}
