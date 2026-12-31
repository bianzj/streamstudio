// ==========================================================================
// 文件：server/scene-retrieval/retrieval.mjs
// 功能：三维场景驱动的多尺度反演——阶段 A（光学）：以 VoxelRT 为正向模型，反演每个对象 / 背景斑块的 LAI 与
//   每个土壤斑块的土壤含水量（经 BSM 逐列土壤光谱影响反射率）。设计见 docs/scene-retrieval.md。
// 方法：
//   - 状态 x：LAI 单元取 ln LAI，土壤单元取 ln θ；投影算子 P = 单元值按 CSM 归属写进逐列栅格（voxel-scene.mjs）。
//   - 先验（层次）：同一类别（土壤为一组）的单元 x_u = μ_c + δ_u，μ_c ~ N(m_c, σ_c²)，δ_u ~ N(0, τ_c²)；把 μ_c 积分掉
//     得到组内协方差 B = τ²I + σ²11ᵀ，B⁻¹ 用 Sherman–Morrison 解析给出（观测弱的单元回落到组均值，而不是各自的先验）。
//   - 雅可比：着色有限差分。影响区（PSF 支撑内、按阴影/多次散射距离膨胀）互不相交的单元同色，同色单元在一次运行里
//     同时扰动；运行次数 = 颜色数 × 参数类型数，与单元数无关。每次雅可比后做一次随机符号的全体扰动核对串扰
//     （|J·δ − Δy| / |Δy| > 10% 时打 jacobian-crosstalk 标，并把膨胀距离加倍、重新着色）。
//   - Levenberg–Marquardt（拒绝的步只加大阻尼），Laplace 后验 P = (JᵀR⁻¹J + B⁻¹)⁻¹，逐单元 DFS = (I − P B⁻¹)_uu。
//   - 推荐（缺省，method = 'surrogate'）：可微神经代理（surrogate.mjs）——分层设计运行训练逐像元 MLP 集成，代理自动微分给雅可比，
//     代理 MAP + 引擎校正（信赖域）求解，结束时用一次引擎扰动核对代理雅可比；核对不过时改用着色有限差分求后验。
//     代理留出检验不过或设计运行失败时回退到上面的着色有限差分 LM（method = 'fd' 直接用它）。
// 健壮优先：任一次引擎运行失败只拒绝该步或该列（列取 0 并记警告）；背景运行失败才中止；每接受一步写一次 partial 结果。
// ==========================================================================
import { mkdirSync, renameSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { SCENE_FALLBACKS, soilVolumeFraction } from '../../src/renderer/src/param-defaults.js'
import { writeFloatTiff } from '../float-tiff.mjs'
import { applyAggregation, aggregationOperator, colorUnits, engineBandMapping, isThermalBandNm, sigmaOf, unitInfluence } from './observation.mjs'
import { removeQuietly, runVoxelForward } from './engine.mjs'
import { buildSupports, surrogateRetrieval } from './surrogate.mjs'
import { CLASS_KIND_DEFAULTS, LAI_BOUNDS, columnGeometry, columnGridOf, isVegetationKind } from './voxel-scene.mjs'

export const SOIL_MOISTURE_BOUNDS = Object.freeze({ min: 0.03, max: 0.6 })

// 先验证输入单位，再限制到反演可行域；零含水量不能当作缺测补入默认值。
export function soilRetrievalInputs(options) {
  const sat = soilVolumeFraction(options.soilSaturation, SOIL_MOISTURE_BOUNDS.max, 'soilSaturation')
  const soilMax = sat > 0.05 ? Math.min(SOIL_MOISTURE_BOUNDS.max, sat) : SOIL_MOISTURE_BOUNDS.max
  const supplied = soilVolumeFraction(options.soilPriorMoisture, SCENE_FALLBACKS.soilMoistureFraction, 'soilPriorMoisture')
  return { soilMax, soilPriorMoisture: Math.min(0.9 * soilMax, supplied), supplied }
}

// 叶绿素 a+b（µg cm⁻²），与像元引擎 surface.cab 同一量。
export const CAB_BOUNDS = Object.freeze({ min: 5, max: 100 })
const FD_STEP = 0.1        // ln 空间的有限差分步长（LAI、θ 均 ×e^0.1 ≈ +10.5%）
const CROSSTALK_LIMIT = 0.1
// VoxelRT 按列 BSM 土壤光谱的含水量量化步长（host_scene.cpp 固定 0.01 m³ m⁻³；VoxelEB 为 soilWater.soilSpectrumStep，缺省同值）。
export const SOIL_SPECTRUM_STEP = 0.01

// 先写同目录临时文件再替换结果，避免读到半份 JSON。
function writeJsonAtomic(path, value) {
  const tmp = `${path}.tmp`
  writeFileSync(tmp, JSON.stringify(value, null, 1), 'utf8')
  try { renameSync(tmp, path) } catch { writeFileSync(path, JSON.stringify(value, null, 1), 'utf8'); removeQuietly(tmp) }
}

// 作用：景的太阳几何覆盖工程光照；obs.sun 只给了其中一项（或给了非数）时只覆盖有效的那一项，不把 undefined 写进 light。
export function sunLight(light = {}, sun = null) {
  const out = { ...(light || {}) }
  const zenith = Number(sun?.zenith), azimuth = Number(sun?.azimuth)
  if (sun && Number.isFinite(zenith)) out.zenith = zenith
  if (sun && Number.isFinite(azimuth)) out.azimuth = azimuth
  return Object.keys(out).length ? out : null
}

// ---------- 支撑单元 ----------
// 作用：建立单元。LAI 单元：每个植被对象一个；不属于对象的植被像元按 patch m 方块分组（同类别）。
//   cab 单元（可选）：与 LAI 单元一一对应（同一组像元的叶绿素含量，引擎键 scene.cab）。
//   土壤单元：全场按 soilPatch m 方块分组（所有像元）。support = 'pixel' 时对象被忽略，LAI 也按方块分组。
export function buildUnits(csm, { support = 'object', patch = null, soilPatch = null, soil = true, soilPrior = SCENE_FALLBACKS.soilMoistureFraction, cab = false } = {}) {
  const { width, height, resolution } = csm.grid
  const n = width * height
  const lai = new Int32Array(n).fill(-1)
  const soilUnit = new Int32Array(n).fill(-1)
  const units = []
  const laiPatch = Math.max(resolution, Number(patch) || csm.background.patch)
  const keyToUnit = new Map()
  // 相同归属键复用反演单元，首次遇到时才创建。
  const unitFor = (key, make) => {
    let u = keyToUnit.get(key)
    if (u === undefined) { u = units.length; units.push(make()); keyToUnit.set(key, u) }
    return u
  }
  for (let i = 0; i < n; i += 1) {
    const cls = csm.classOf(csm.classes[i])
    if (!cls || !isVegetationKind(cls.kind) || !(csm.chm[i] > 0)) continue
    const id = support === 'object' ? csm.instance[i] : 0
    if (id) {
      const object = csm.objects[csm.objectIndex.get(id)]
      // 对象类别（objects.json 或像元多数票）可能是非植被（如 soil，先验 σ = τ = 0 会使先验发散）：此时退回像元自己的植被类别。
      const declared = csm.classOf(object?.class)
      const objectClass = declared && isVegetationKind(declared.kind) ? declared : cls
      lai[i] = unitFor(`o${id}`, () => ({ type: 'lai', key: `o${id}`, objectId: id, class: objectClass.code, kind: objectClass.kind,
        label: object?.name || `object ${id}`, pixels: 0, confidence: object?.confidence ?? 1, segmentation: object?.segmentation ?? 'ok' }))
    } else {
      const pr = Math.floor((Math.floor(i / width) * resolution) / laiPatch), pc = Math.floor(((i % width) * resolution) / laiPatch)
      lai[i] = unitFor(`p${cls.code}_${pr}_${pc}`, () => ({ type: 'lai', key: `p${cls.code}_${pr}_${pc}`, objectId: null, class: cls.code,
        kind: cls.kind, label: `${cls.name} patch ${pr},${pc}`, pixels: 0, confidence: 1, segmentation: 'ok' }))
    }
    units[lai[i]].pixels += 1
  }
  const laiCount = units.length
  const cabOfCsm = new Int32Array(n).fill(-1)
  if (cab) {
    const cabOfLai = new Int32Array(laiCount)
    for (let u = 0; u < laiCount; u += 1) {
      const base = units[u]
      cabOfLai[u] = unitFor(`c:${base.key}`, () => ({ ...base, type: 'cab', key: `c:${base.key}`, laiUnit: u, label: `${base.label} Cab` }))
    }
    for (let i = 0; i < n; i += 1) if (lai[i] >= 0) cabOfCsm[i] = cabOfLai[lai[i]]
  }
  if (soil) {
    const sp = Math.max(resolution, Number(soilPatch) || Math.max(csm.background.patch, 10))
    for (let i = 0; i < n; i += 1) {
      const pr = Math.floor((Math.floor(i / width) * resolution) / sp), pc = Math.floor(((i % width) * resolution) / sp)
      soilUnit[i] = unitFor(`s${pr}_${pc}`, () => ({ type: 'soil', key: `s${pr}_${pc}`, objectId: null, class: 'soil', kind: 'soil',
        label: `soil patch ${pr},${pc}`, pixels: 0, confidence: 1, segmentation: 'ok', prior: soilPrior }))
      units[soilUnit[i]].pixels += 1
    }
  }
  return { units, laiOfCsm: lai, cabOfCsm, soilOfCsm: soilUnit, laiCount }
}

// ---------- 先验 ----------
// 作用：先验分组。返回 { mean: Float64Array, groups: [{ members, tau, sigma }] }。
//   cabPriors：类别号 → 基础工程叶片光谱的 Cab（类别没给 cabPrior 时用）。
export function buildPrior(csm, units, soilPriorMoisture, cabPriors = new Map()) {
  const mean = new Float64Array(units.length)
  const groups = new Map()
  units.forEach((unit, u) => {
    let key, tau, sigma, m
    if (unit.type === 'lai') {
      const cls = csm.classOf(unit.class) || {}
      const defaults = isVegetationKind(unit.kind) ? CLASS_KIND_DEFAULTS[unit.kind] : CLASS_KIND_DEFAULTS.crop
      m = Math.log(Math.min(LAI_BOUNDS.max, Math.max(LAI_BOUNDS.min, Number(cls.laiPrior) || defaults.laiPrior)))
      sigma = Number(cls.laiPriorSigmaLn) > 0 ? Number(cls.laiPriorSigmaLn) : defaults.laiPriorSigmaLn
      tau = Number(cls.laiObjectTauLn) > 0 ? Number(cls.laiObjectTauLn) : defaults.laiObjectTauLn
      key = `lai:${unit.class}`
    } else if (unit.type === 'cab') {
      const cls = csm.classOf(unit.class) || {}
      m = Math.log(Math.min(CAB_BOUNDS.max, Math.max(CAB_BOUNDS.min, Number(cls.cabPrior) || cabPriors.get(unit.class) || 40)))
      sigma = Number(cls.cabPriorSigmaLn) > 0 ? Number(cls.cabPriorSigmaLn) : 0.35
      tau = Number(cls.cabObjectTauLn) > 0 ? Number(cls.cabObjectTauLn) : 0.2
      key = `cab:${unit.class}`
    } else {
      m = Math.log(Math.min(SOIL_MOISTURE_BOUNDS.max, Math.max(SOIL_MOISTURE_BOUNDS.min, soilPriorMoisture)))
      sigma = 0.5; tau = 0.3; key = 'soil'
    }
    mean[u] = m
    // 先验必须是正定的（σ、τ > 0）：否则 Sherman–Morrison 出现 0/0，代价为 NaN，反演静默退回先验。
    if (!(tau > 0) || !(sigma > 0) || !Number.isFinite(m)) throw new Error(`单元 ${unit.key} 的先验无效（均值 ${m}，σ ${sigma}，τ ${tau}）`)
    let g = groups.get(key)
    if (!g) { g = { key, members: [], tau, sigma }; groups.set(key, g) }
    g.members.push(u)
  })
  return { mean, groups: [...groups.values()] }
}

// B⁻¹ v（按组 Sherman–Morrison）。
export function priorInverseApply(prior, v) {
  const out = new Float64Array(v.length)
  for (const g of prior.groups) {
    const t2 = g.tau * g.tau, s2 = g.sigma * g.sigma, n = g.members.length
    let sum = 0
    for (const u of g.members) sum += v[u]
    const k = s2 / (t2 + n * s2)
    for (const u of g.members) out[u] = (v[u] - k * sum) / t2
  }
  return out
}
// B⁻¹ 加到稠密矩阵 H 上。
export function addPriorInverse(prior, H) {
  for (const g of prior.groups) {
    const t2 = g.tau * g.tau, s2 = g.sigma * g.sigma, n = g.members.length
    const k = s2 / (t2 + n * s2)
    for (const a of g.members) for (const b of g.members) H[a][b] += ((a === b ? 1 : 0) - k) / t2
  }
}

// ---------- 稠密线性代数（单元数 ≤ 数千） ----------
export function cholesky(A) {
  const n = A.length
  const L = Array.from({ length: n }, () => new Float64Array(n))
  for (let j = 0; j < n; j += 1) {
    let d = A[j][j]
    const Lj = L[j]
    for (let k = 0; k < j; k += 1) d -= Lj[k] * Lj[k]
    if (!(d > 0)) throw new Error('法方程不正定')
    Lj[j] = Math.sqrt(d)
    for (let i = j + 1; i < n; i += 1) {
      const Li = L[i]
      let s = A[i][j]
      for (let k = 0; k < j; k += 1) s -= Li[k] * Lj[k]
      Li[j] = s / Lj[j]
    }
  }
  return L
}
// 对 Cholesky 因子依次做前代和回代。
export function choleskySolve(L, b) {
  const n = L.length
  const y = new Float64Array(n)
  for (let i = 0; i < n; i += 1) { let s = b[i]; for (let k = 0; k < i; k += 1) s -= L[i][k] * y[k]; y[i] = s / L[i][i] }
  const x = new Float64Array(n)
  for (let i = n - 1; i >= 0; i -= 1) { let s = y[i]; for (let k = i + 1; k < n; k += 1) s -= L[k][i] * x[k]; x[i] = s / L[i][i] }
  return x
}

// 稀疏雅可比：每个观测行一个 Map(unit → ∂y/∂x)。
export function normalMatrix(J, w, n) {
  const H = Array.from({ length: n }, () => new Float64Array(n))
  J.forEach((row, i) => {
    const entries = [...row.entries()]
    for (const [a, va] of entries) for (const [b, vb] of entries) H[a][b] += va * w[i] * vb
  })
  return H
}

// ---------- 主流程 ----------
// options：{ csm（已补成正方形）, observations（normalizeObservation 的结果数组）, baseProject, baseDir, outputDir,
//   voxel（缺省 = CSM 分辨率，限 0.25–2 m）, support（object | pixel）, patch, soilPatch, soil（是否反演土壤，缺省 true）,
//   soilPriorMoisture（缺省取基础工程背景 BSM 光谱 SMC）, vegetation（{ spectralName, canopyName }）, light,
//   collisionOrders（VoxelRT voxelCollisionOrders，缺省 3）, maxRuns（缺省 80）, maxIterations（缺省 8）, backend, engine,
//   initialLai（Map 或函数 unit → LAI 初值，缺省先验均值）, signal, log, progress, timeoutMs }
export async function runOpticalRetrieval(options) {
  const log = options.log || (() => {})
  const progress = options.progress || (() => {})
  const warnings = []
  const qaNotes = new Set()
  const { csm, outputDir } = options
  mkdirSync(outputDir, { recursive: true })
  const voxel = Math.min(2, Math.max(0.25, Number(options.voxel) || csm.grid.resolution))
  const grid = columnGridOf(csm, voxel)
  const geometry = columnGeometry(csm, grid, warnings)
  const fine = { width: grid.nz, height: grid.nx, pixel: voxel }  // 影像：行 = 北→南（x 从大到小），列 = 西→东（z）
  if (grid.nx !== grid.nz) throw new Error('计算域须为正方形（先用 padCsmToSquare）')

  // 观测：只用光学波段。
  const observations = []
  for (const obs of options.observations || []) {
    const optical = obs.bands.map((nm, b) => ({ nm, b })).filter((x) => !isThermalBandNm(x.nm))
    if (!optical.length) continue   // 纯热红外观测：阶段 B 使用
    const op = aggregationOperator(obs, fine)
    if (op.outside) warnings.push(`观测 ${obs.name}：${op.outside} 个像元落在场景外或覆盖不足一半，未使用`)
    observations.push({ obs, optical, op })
  }
  if (!observations.length) throw new Error('没有可用的光学观测')

  // 土壤含水量上限取土壤材质饱和含水量（引擎把栅格值夹到 SatWater，超过后导数为 0）。
  const { soilMax, soilPriorMoisture } = soilRetrievalInputs(options)
  const withCab = options.cab === true
  const { units, laiOfCsm, cabOfCsm, soilOfCsm, laiCount } = buildUnits(csm, { support: options.support || 'object', patch: options.patch,
    soilPatch: options.soilPatch ?? Math.max(...observations.map((o) => o.obs.pixelSize), 10), soil: options.soil !== false, soilPrior: soilPriorMoisture,
    cab: withCab })
  const n = units.length
  if (!n) throw new Error('场景里没有可反演的单元')
  if (n > 2500) throw new Error(`单元数 ${n} 超过单块上限 2500：请分块（tile）或增大 patch / soilPatch`)
  const prior = buildPrior(csm, units, soilPriorMoisture, options.cabPriors)
  // 统计当前类型参与反演的单元数。
  const countOf = (type) => units.filter((unit) => unit.type === type).length
  log(`阶段 A（光学，VoxelRT）：单元 ${n}（LAI ${laiCount}${withCab ? `，Cab ${countOf('cab')}` : ''}，土壤 ${countOf('soil')}），列网格 ${grid.nx}×${grid.nz}（体元 ${voxel} m），观测 ${observations.length} 景`)

  // 观测向量（固定）：逐景、逐光学波段、逐聚合行。
  const yObs = [], sigma = [], rowRef = []
  observations.forEach((o, s) => {
    const npx = o.obs.width * o.obs.height
    o.optical.forEach(({ b }, ob) => {
      o.op.rows.forEach((row, k) => {
        const v = o.obs.values[b * npx + row.obsPixel]
        if (!Number.isFinite(v)) return
        yObs.push(v); sigma.push(sigmaOf(o.obs, b, v)); rowRef.push({ s, ob, k })
      })
    })
  })
  if (!yObs.length) throw new Error('观测全部无效')
  const w = sigma.map((s) => 1 / (s * s))
  const m = yObs.length

  // 细像元 → 单元（用于影响区）；列 → 单元（投影算子）。
  const fineCsm = new Int32Array(fine.width * fine.height)
  for (let i = 0; i < fine.height; i += 1) for (let j = 0; j < fine.width; j += 1) {
    const R = Math.min(csm.grid.height - 1, Math.floor(((i + 0.5) * voxel) / csm.grid.resolution))
    const C = Math.min(csm.grid.width - 1, Math.floor(((j + 0.5) * voxel) / csm.grid.resolution))
    fineCsm[i * fine.width + j] = R * csm.grid.width + C
  }
  const laiOfFine = Int32Array.from(fineCsm, (i) => laiOfCsm[i])
  const soilOfFine = Int32Array.from(fineCsm, (i) => soilOfCsm[i])
  const laiOfColumn = Int32Array.from(geometry.csmIndex, (i) => laiOfCsm[i])
  const cabOfColumn = Int32Array.from(geometry.csmIndex, (i) => cabOfCsm[i])
  const soilOfColumn = Int32Array.from(geometry.csmIndex, (i) => soilOfCsm[i])

  const light = options.light || {}
  // 膨胀距离：阴影长度取各景实际用到的太阳天顶角的最大值（正演按景用 obs.sun），斜视位移取 |VZA| 的最大值。
  const defaultSza = Number(light.zenith ?? options.baseProject?.configuration?.light?.zenith ?? 30)
  const sza = Math.max(...observations.map((o) => Math.abs(Number(o.obs.sun?.zenith ?? defaultSza)) || 0))
  // 限制掠射角后求正切，避免阴影范围发散。
  const shadowTan = (deg) => Math.tan(Math.min(80, Math.abs(Number(deg) || 0)) * Math.PI / 180)
  let dilate = geometry.maxTop * shadowTan(sza) +
    Math.max(...observations.map((o) => geometry.maxTop * shadowTan(o.obs.view.vza))) + 2 * voxel
  // 按各观测足迹重新构造影响关系并分配扰动颜色。
  const recolor = () => {
    const influences = observations.map((o) => {
      const all = unitInfluence(o.op, fine, laiOfFine, n, dilate)
      const soilInf = unitInfluence(o.op, fine, soilOfFine, n, dilate)
      // cab 单元与对应 LAI 单元同一组像元，影响区相同。
      return all.map((set, u) => (units[u].type === 'soil' ? soilInf[u] : units[u].type === 'cab' ? all[units[u].laiUnit] : set))
    })
    const types = ['lai', 'cab', 'soil']
    const color = new Int32Array(n)
    const colorsByType = {}
    for (const type of types) {
      const idx = units.map((u, i) => (u.type === type ? i : -1)).filter((i) => i >= 0)
      if (!idx.length) continue
      const sub = colorUnits(idx.length, influences.map((inf) => idx.map((i) => inf[i])))
      idx.forEach((u, k) => { color[u] = sub.color[k] })
      colorsByType[type] = sub.colors
    }
    return { influences, color, colorsByType }
  }
  let coloring = recolor()
  log(`着色：LAI ${coloring.colorsByType.lai || 0} 色${withCab ? `、Cab ${coloring.colorsByType.cab} 色` : ''}、土壤 ${coloring.colorsByType.soil || 0} 色（膨胀距离 ${dilate.toFixed(1)} m）`)

  // 一次正向：x → 每景模拟影像 → 观测向量。
  let runCount = 0
  const maxRuns = options.maxRuns === undefined ? 80 : Number(options.maxRuns)
  if (!Number.isSafeInteger(maxRuns) || maxRuns < 1) throw new Error('maxRuns 必须为正整数')
  // 按每轮所需景数检查正向运行预算。
  const canRun = (evaluations = 1) => runCount + evaluations * observations.length <= maxRuns
  // 按变量类别和颜色数量估算一次雅可比开销。
  const jacobianRuns = () => Object.values(coloring.colorsByType).reduce((a, b) => a + b, 0)
  // 根据 LAI、叶绿素或土壤状态选择物理边界。
  const boundsOf = (u) => (units[u].type === 'lai' ? [LAI_BOUNDS.min, LAI_BOUNDS.max] : units[u].type === 'cab' ? [CAB_BOUNDS.min, CAB_BOUNDS.max]
    : [SOIL_MOISTURE_BOUNDS.min, soilMax])
  // 在对数状态空间逐项限制取值。
  const clampX = (x) => Float64Array.from(x, (v, u) => {
    const [lo, hi] = boundsOf(u)
    return Math.max(Math.log(lo), Math.min(Math.log(hi), v))
  })
  // 取得当前状态上限的自然对数。
  const upperLn = (u) => Math.log(boundsOf(u)[1])
  // 引擎实际用到的值（ln）：土壤含水量按光谱量化级取整（models/engine/voxelrt/host_scene.cpp 的变体步长 0.01）。
  const snapSoil = (theta) => Math.max(SOIL_SPECTRUM_STEP, Math.round(theta / SOIL_SPECTRUM_STEP) * SOIL_SPECTRUM_STEP)
  // 将土壤状态对齐到引擎可分辨的含水量档位。
  const realizedLn = (u, v) => (units[u].type === 'soil' ? Math.log(snapSoil(Math.exp(v))) : v)
  // 把单元状态展开成逐列 LAI、土壤等栅格。
  const columnsOf = (x) => {
    const N = grid.nx * grid.nz
    const lai = new Float32Array(N), soilMoisture = countOf('soil') ? new Float32Array(N) : null
    const cab = withCab ? new Float32Array(N) : null
    for (let k = 0; k < N; k += 1) {
      const lu = laiOfColumn[k]
      lai[k] = lu >= 0 && geometry.vegetated[k] ? Math.exp(x[lu]) : 0
      // 非植被列的 Cab 不起作用，写 40（不写 NaN：NaN 会回落到网格光谱，结果一样，但栅格更干净）。
      if (cab) { const cu = cabOfColumn[k]; cab[k] = cu >= 0 ? Math.exp(x[cu]) : 40 }
      if (soilMoisture) { const su = soilOfColumn[k]; soilMoisture[k] = su >= 0 ? snapSoil(Math.exp(x[su])) : snapSoil(soilPriorMoisture) }
    }
    return { lai, height: geometry.height, base: geometry.base, soilMoisture, cab }
  }
  // 在运行预算内调用体元引擎并映射到观测空间。
  const forward = async (x, tag) => {
    if (!canRun()) return { ok: false, reason: '光学正演预算不足以计算全部观测景', budget: true }
    const columns = columnsOf(x)
    const sim = new Float64Array(m).fill(NaN)
    const images = []
    for (const [s, o] of observations.entries()) {
      if (options.signal?.aborted) return { ok: false, reason: '已停止', aborted: true }
      runCount += 1
      const r = await runVoxelForward({ engine: options.engine, baseProject: options.baseProject, baseDir: options.baseDir, csm, grid, geometry,
        columns, dir: join(outputDir, 'runs', `${tag}-s${s}`), mode: 'eVoxelRT',
        sensor: { bands: o.optical.map((x) => x.nm), vza: o.obs.view.vza, vaa: o.obs.view.vaa, pixel: voxel },
        light: sunLight(light, o.obs.sun),
        control: { voxelCollisionOrders: Math.min(5, Math.max(2, Math.round(Number(options.collisionOrders) || 3))) },
        vegetation: options.vegetation || {}, backend: options.backend, threads: options.threads, signal: options.signal, timeoutMs: options.timeoutMs,
        // 每次正演最多启动一个进程；自动重试也不能越过此阶段的硬预算。
        resolveAsset: options.resolveAsset, profile: options.profile, maxDeviceRetries: 0 })
      if (!r.ok) return { ok: false, reason: r.reason, aborted: r.aborted }
      for (const wn of r.warnings || []) if (!warnings.includes(wn)) warnings.push(wn)
      const agg = applyAggregation(o.op, r.image, engineBandMapping(o.optical.map(({ nm }) => nm)))
      images.push({ image: r.image, tiff: r.tiff })
      rowRef.forEach((ref, i) => { if (ref.s === s) sim[i] = agg[ref.ob][ref.k] })
      if (!options.keepRuns) removeQuietly(r.dir)
    }
    const bad = [...sim].filter((v) => !Number.isFinite(v)).length
    if (bad) return { ok: false, reason: `${bad} 个模拟观测无效（场景未覆盖）` }
    return { ok: true, y: sim, images, columns }
  }
  // 组合光学观测加权残差和层次先验代价。
  const costOf = (x, y) => {
    let co = 0
    for (let i = 0; i < m; i += 1) co += w[i] * (y[i] - yObs[i]) ** 2
    const d = Float64Array.from(x, (v, u) => v - prior.mean[u])
    const bd = priorInverseApply(prior, d)
    let cb = 0
    for (let u = 0; u < n; u += 1) cb += d[u] * bd[u]
    return { total: co + cb, observation: co, background: cb }
  }

  // 着色有限差分雅可比（前向差分，步长 FD_STEP）。
  const jacobian = async (x, y, tag) => {
    if (!canRun(jacobianRuns())) return null
    const J = Array.from({ length: m }, () => new Map())
    J.complete = true
    const groups = new Map()
    units.forEach((unit, u) => { const key = `${unit.type}:${coloring.color[u]}`; if (!groups.has(key)) groups.set(key, []); groups.get(key).push(u) })
    // 观测行 → 景内聚合行号，便于按影响区归属。
    for (const [key, members] of groups) {
      const raw = Float64Array.from(x)
      // 贴近上界的单元改用后向步，保证每个单元都有非零步长。
      for (const u of members) {
        if (units[u].type === 'soil') {
          // 土壤：引擎按 SOIL_SPECTRUM_STEP 量化含水量取 BSM 光谱行，步长取 3 个量化级，避免差分落在同一行（导数为 0）或跨半行跳变。
          const theta = snapSoil(Math.exp(x[u]))
          raw[u] = Math.log(theta + 3 * SOIL_SPECTRUM_STEP > soilMax ? theta - 3 * SOIL_SPECTRUM_STEP : theta + 3 * SOIL_SPECTRUM_STEP)
        } else raw[u] += x[u] + FD_STEP > upperLn(u) ? -FD_STEP : FD_STEP
      }
      const xp = clampX(raw)
      const r = await forward(xp, `${tag}-fd-${key.replace(':', '')}`)
      if (!r.ok) {
        if (r.aborted || r.budget) return null
        J.complete = false
        warnings.push(`雅可比列组 ${key} 的运行失败（${r.reason}），这些单元本次的导数取 0`)
        continue
      }
      const owner = new Map()   // `${s}:${k}` → unit
      for (const u of members) for (const [s, inf] of coloring.influences.entries()) for (const k of inf[u]) owner.set(`${s}:${k}`, u)
      rowRef.forEach((ref, i) => {
        const u = owner.get(`${ref.s}:${ref.k}`)
        if (u === undefined) return
        const step = realizedLn(u, xp[u]) - realizedLn(u, x[u])
        if (!(Math.abs(step) > 1e-9)) return
        const d = (r.y[i] - y[i]) / step
        if (d !== 0 && Number.isFinite(d)) J[i].set(u, d)
      })
    }
    return J
  }
  // 串扰核对：随机符号全体扰动（±FD_STEP/2），比较 J·δ 与实测 Δy。
  let seed = 12345
  // 用确定性随机序列生成验证扰动。
  const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296 }
  // 用额外正向扰动检查同色单元间的雅可比串扰。
  const crosstalk = async (x, y, J, tag) => {
    const delta = Float64Array.from(x, () => (rand() < 0.5 ? -1 : 1) * FD_STEP / 2)
    const xp = clampX(Float64Array.from(x, (v, u) => v + delta[u]))
    const r = await forward(xp, `${tag}-xt`)
    if (!r.ok) return null
    let num = 0, den = 0
    for (let i = 0; i < m; i += 1) {
      let pred = 0
      for (const [u, d] of J[i]) pred += d * (realizedLn(u, xp[u]) - realizedLn(u, x[u]))
      const actual = r.y[i] - y[i]
      num += w[i] * (pred - actual) ** 2; den += w[i] * actual ** 2
    }
    return den > 0 ? Math.sqrt(num / den) : 0
  }

  // 背景（初值）。
  let x = Float64Array.from(prior.mean)
  if (options.initialLai) units.forEach((unit, u) => {
    if (unit.type !== 'lai') return
    const v = typeof options.initialLai === 'function' ? options.initialLai(unit) : options.initialLai.get?.(unit.key)
    if (Number(v) > 0) x[u] = Math.log(Number(v))
  })
  // 阶段 0 初值（像元 LAI 换算的冠层内 LAI，CSM 网格）：每个 LAI 单元取其像元的平均。
  if (options.initialLaiRaster) {
    const sum = new Float64Array(n), count = new Float64Array(n)
    for (let i = 0; i < laiOfCsm.length; i += 1) {
      const u = laiOfCsm[i], v = options.initialLaiRaster[i]
      if (u >= 0 && Number.isFinite(v) && v > 0) { sum[u] += v; count[u] += 1 }
    }
    let seeded = 0
    for (let u = 0; u < n; u += 1) if (count[u] > 0 && units[u].type === 'lai') { x[u] = Math.log(sum[u] / count[u]); seeded += 1 }
    if (seeded) log(`初值：${seeded} 个 LAI 单元取阶段 0（PixelRT）结果，其余取先验`)
  }
  x = clampX(x)
  let current = await forward(x, 'iter-00')
  if (!current.ok) throw new Error(`背景运行失败：${current.reason}`)
  let y = current.y
  let cost = costOf(x, y)
  const background = { y: Float64Array.from(y), cost, x: Float64Array.from(x) }
  log(`背景：J = ${cost.total.toFixed(1)}（观测项 ${cost.observation.toFixed(1)}，m = ${m}），χ²/m = ${(cost.observation / m).toFixed(2)}`)
  const history = [{ runs: runCount, cost: cost.total, accepted: true }]
  // 保存已接受的中间估计，供失败恢复或查看进度。
  const savePartial = (stage) => {
    try {
      writeJsonAtomic(join(outputDir, 'retrieval.json'), { kind: 'stream-scene-retrieval', schemaVersion: 1, partial: true, stage, runs: runCount,
        cost, history, warnings, units: units.map((unit, u) => ({ key: unit.key, type: unit.type, value: Math.exp(x[u]) })) })
    } catch { /* 中间结果写不出只影响中途查看 */ }
  }
  savePartial('background')

  // ---- 推荐（缺省）：可微神经代理（代理 MAP + 引擎校正 + 割线校正），只用代理，不跑有限差分 ----
  //   method = 'surrogate'：整个阶段只用代理；雅可比核对超限时仍用代理雅可比给后验并标 QA surrogate-jacobian-unverified；
  //     代理本身无法建立（设计运行失败、预算不足）时输出代理阶段的最低代价状态，不报告后验（不回退有限差分）。
  //   method = 'surrogate-fd'：代理不可用或核对不过时，以代理解为起点用着色有限差分 LM 精修（备选）。
  //   method = 'fd'：只用着色有限差分 LM（备选）。
  const method = ['fd', 'surrogate-fd'].includes(options.method) ? options.method : 'surrogate'
  const surrogateOnly = method === 'surrogate'
  // surrogateDone：代理求解完成且雅可比核对通过（不再迭代）；surrogateUsed：代理求解完成但核对不过——以它的解为起点，
  //   用着色有限差分 LM 继续精修（剩余预算），代理在这里只起加速作用。
  let surrogateInfo = null, surrogateDone = false, surrogateUsed = false, surrogateStop = null, jacobianSource = 'colored-fd'
  let J = null, jacobianState = null, xt = null
  let iterations = 0
  const crosstalkLimit = Number(options.crosstalkLimit) > 0 ? Number(options.crosstalkLimit) : CROSSTALK_LIMIT
  if (method !== 'fd' && !options.signal?.aborted) {
    try {
      // 把细像元定位到各类光学状态单元。
      const cellOf = (f) => { const i = fineCsm[f]; return { lu: laiOfCsm[i], su: soilOfCsm[i], cu: cabOfCsm[i], h: Number(csm.chm[i]) || 0 } }
      const scenes = observations.map((o) => ({ nOut: o.optical.length, supports: buildSupports(o.op, fine, cellOf, dilate) }))
      // 根据所属先验分组计算状态标准差。
      const priorSd = (u) => { const g = prior.groups.find((group) => group.members.includes(u)); return Math.sqrt(g.tau ** 2 + g.sigma ** 2) }
      const lnCabDefault = Math.log(40)
      const sur = await surrogateRetrieval({
        n, x0: x, initial: current, m, yObs, w, rowRef: rowRef.map((ref) => ({ s: ref.s, out: ref.ob, k: ref.k })), scenes,
        access: {
          // 返回线性 LAI 及状态索引，非植被取零。
          L: (lu, v) => (lu >= 0 ? [Math.exp(v[lu]), lu] : [0, -1]),
          // 返回含水量及状态索引，无单元时用土壤先验。
          T: (su, v) => (su >= 0 ? [Math.exp(v[su]), su] : [soilPriorMoisture, -1]),
          // 返回叶绿素对数值及索引，缺失时使用默认值。
          C: (cu, v) => (cu >= 0 ? [v[cu], cu] : [lnCabDefault, -1]),
          globals: []
        },
        // 把物理边界转到代理使用的对数坐标。
        bounds: (u) => boundsOf(u).map(Math.log), designSd: Float64Array.from({ length: n }, (_, u) => Math.min(0.7, priorSd(u))),
        // 对偏离先验均值的向量施加精度算子。
        cost: costOf, priorGrad: (v) => priorInverseApply(prior, Float64Array.from(v, (t, u) => t - prior.mean[u])),
        // 把层次先验精度累加到正规矩阵。
        priorHessianAdd: (H) => addPriorInverse(prior, H), realized: realizedLn,
        // 将代理试探状态映射到引擎实际使用的档位。
        realizeState: (v) => Float64Array.from(v, (t, u) => realizedLn(u, t)),
        checkStep: Float64Array.from(units, (unit) => (unit.type === 'soil' ? 0.15 : FD_STEP / 2)),
        // 代理验证仍调用真实光学正向；复用主循环的正向次数预算。
        engine: (v, tag) => forward(v, tag), canRun: (k) => canRun(k),
        // 记录经引擎确认的状态并保存阶段性结果。
        onAccept: (v, run, c) => { x = v; current = run; y = run.y; cost = c; savePartial('surrogate'); progress({ phase: 'iterating', runs: runCount, cost: c.total }) },
        observationSigma: [...sigma].sort((p, q) => p - q)[Math.floor(sigma.length / 2)],
        config: { ...(options.surrogate || {}), required: surrogateOnly }, log, warnings, signal: options.signal, label: '光学代理'
      })
      surrogateInfo = sur.info
      if (sur.info?.lowSkill) qaNotes.add('surrogate-low-skill')
      if (sur.ok) {
        x = sur.x; current = sur.run; y = current.y; cost = sur.cost
        surrogateStop = sur.stop
        for (const h of sur.history) history.push({ runs: runCount, ...h, method: 'surrogate' })
        if (surrogateOnly || (sur.J.complete && sur.stop !== 'stalled')) {
          surrogateDone = true; iterations = sur.iterations
          J = sur.J; jacobianState = x
          const checked = sur.info.check?.passed === true
          jacobianSource = checked ? 'neural-surrogate (autodiff + secant, engine-checked)' : 'neural-surrogate (autodiff + secant, check above limit)'
          if (!checked) {
            qaNotes.add('surrogate-jacobian-unverified')
            warnings.push(`光学代理雅可比核对 ${sur.info.check?.relativeError == null ? `未完成（${sur.info.check?.reason}）` : `${(100 * sur.info.check.relativeError).toFixed(1)}%，超过上限 ${(100 * sur.info.check.limit).toFixed(0)}%`}：后验仍取代理雅可比，σ/DFS 仅供参考（QA surrogate-jacobian-unverified）`)
          }
          J.complete = true   // 只用代理：后验按代理雅可比计算，可信度由上面的 QA 表达
        } else {
          surrogateUsed = true
          const why = sur.stop === 'stalled' ? '代理信赖域塌缩（代理梯度与引擎不符）' : `代理雅可比核对未通过（${sur.info.check?.relativeError == null ? sur.info.check?.reason : `${(100 * sur.info.check.relativeError).toFixed(1)}%`}）`
          log(`光学：${why}，从代理解出发改用着色有限差分 LM 精修并求后验`)
        }
      } else {
        warnings.push(surrogateOnly ? `光学神经代理无法建立（${sur.reason}），输出代理阶段代价最低的状态，不报告后验` : `光学神经代理未采用（${sur.reason}），改用着色有限差分 LM`)
        if (sur.best && sur.best.cost.total < cost.total) { x = sur.best.x; current = sur.best.run; y = current.y; cost = sur.best.cost }
        if (sur.aborted) surrogateStop = 'stopped'
        if (surrogateOnly) { surrogateDone = true; surrogateStop = sur.aborted ? 'stopped' : sur.budget ? 'max-runs' : 'surrogate-unavailable'; J = null }
      }
    } catch (error) {
      warnings.push(surrogateOnly ? `光学神经代理失败（${error.message}），输出背景场，不报告后验` : `光学神经代理失败（${error.message}），改用着色有限差分 LM`)
      if (surrogateOnly) { surrogateDone = true; surrogateStop = 'surrogate-unavailable'; J = null }
    }
  }

  // 着色有限差分雅可比（回退路径的迭代用，代理路径核对不过时只用于后验）。
  let coloringVerified = true
  if (!surrogateDone && !J && surrogateStop !== 'stopped' && !options.signal?.aborted) {
    J = await jacobian(x, y, surrogateUsed ? 'refine-00' : 'iter-00')
    jacobianState = J ? x : null
    xt = J?.complete && canRun() ? await crosstalk(x, y, J, surrogateUsed ? 'refine-00' : 'iter-00') : null
    if (xt !== null && xt > crosstalkLimit) {
      qaNotes.add('jacobian-crosstalk')
      const previous = coloring
      dilate *= 2
      coloring = recolor()
      const rebuilt = await jacobian(x, y, surrogateUsed ? 'refine-00b' : 'iter-00b')
      if (rebuilt?.complete) {
        J = rebuilt
        xt = canRun() ? await crosstalk(x, y, J, surrogateUsed ? 'refine-00b' : 'iter-00b') : null
        warnings.push('光学雅可比串扰超限，已扩大影响区重算')
      } else {
        dilate /= 2
        coloring = previous
        J.complete = false
        warnings.push('光学雅可比串扰超限，预算不足或重算未完成；保留原雅可比，仅用于试探步')
      }
    }
    // 串扰超限（重算后仍超或未能重算）是着色本身的问题：之后同一着色算出的雅可比也不能当作完整雅可比报告后验。
    if (J && xt !== null && xt > crosstalkLimit) { J.complete = false; coloringVerified = false }
    if (J) jacobianSource = surrogateUsed ? 'colored-fd (refinement after surrogate; surrogate check failed)' : 'colored-fd'
  }
  log(`雅可比（${jacobianSource}）：${J?.complete ? '可用' : J ? '不完整或串扰超限' : '未构建'}（${runCount} 次运行）；串扰 ${xt === null ? '未核实' : `${(100 * xt).toFixed(1)}%`}`)

  let lambda = 1e-2
  let stop = surrogateDone ? surrogateStop : !J ? (options.signal?.aborted || surrogateStop === 'stopped' ? 'stopped' : 'max-runs') : 'max-iterations'
  if (!J && stop === 'max-runs') warnings.push(`光学预算不足以构建完整的雅可比，${surrogateUsed ? '输出代理解、不报告后验' : '输出背景场'}`)
  const maxIterations = Math.max(1, Math.round(Number(options.maxIterations) || 8))
  let consecutiveRejects = 0
  while (!surrogateDone && J && iterations < maxIterations) {
    if (options.signal?.aborted) { stop = 'stopped'; break }
    if (runCount + observations.length > maxRuns) { stop = 'max-runs'; break }
    const H = normalMatrix(J, w, n)
    addPriorInverse(prior, H)
    const g = priorInverseApply(prior, Float64Array.from(x, (v, u) => v - prior.mean[u]))
    J.forEach((row, i) => { const r = w[i] * (y[i] - yObs[i]); for (const [u, d] of row) g[u] += d * r })
    let delta
    try {
      const damped = H.map((row, a) => Float64Array.from(row, (v, b) => (a === b ? v * (1 + lambda) + 1e-12 : v)))
      delta = choleskySolve(cholesky(damped), Float64Array.from(g, (v) => -v))
    } catch (error) { warnings.push(`法方程求解失败：${error.message}`); stop = 'singular'; break }
    const proposal = clampX(Float64Array.from(x, (v, u) => v + delta[u]))
    const d = Float64Array.from(proposal, (v, u) => v - x[u])
    const step = Math.max(...d.map(Math.abs))
    if (step < 1e-3) { stop = 'converged'; break }
    let predicted = 0
    for (let a = 0; a < n; a += 1) { let hd = 0; for (let b = 0; b < n; b += 1) hd += H[a][b] * d[b]; predicted -= 2 * d[a] * g[a] + d[a] * hd }
    iterations += 1
    const tag = `iter-${String(iterations).padStart(2, '0')}`
    const runTag = surrogateUsed ? `refine-${String(iterations).padStart(2, '0')}` : tag
    const trial = await forward(proposal, runTag)
    if (!trial.ok) {
      if (trial.aborted) { stop = 'stopped'; break }
      warnings.push(`第 ${iterations} 步试探运行失败（${trial.reason}），拒绝并加大阻尼`)
      lambda *= 4
      history.push({ runs: runCount, cost: null, accepted: false, failed: trial.reason })
      continue
    }
    const trialCost = costOf(proposal, trial.y)
    const rho = predicted > 0 ? (cost.total - trialCost.total) / predicted : 0
    const accepted = trialCost.total < cost.total
    history.push({ runs: runCount, cost: trialCost.total, accepted, rho, lambda, maxStep: step })
    log(`第 ${iterations} 步：J = ${trialCost.total.toFixed(1)} ${accepted ? '接受' : '拒绝'}（ρ = ${rho.toFixed(2)}，λ = ${lambda.toExponential(1)}，最大步长 ${step.toFixed(3)}），运行 ${runCount} 次`)
    if (accepted) {
      consecutiveRejects = 0
      const relative = (cost.total - trialCost.total) / Math.max(cost.total, 1e-12)
      x = proposal; y = trial.y; cost = trialCost; current = trial
      lambda = Math.max(1e-6, lambda * (rho > 0.75 ? 1 / 3 : rho > 0.25 ? 1 : 2))
      savePartial(tag)
      progress({ phase: 'iterating', runs: runCount, cost: cost.total })
      if (relative < 1e-3) stop = 'converged'
      if (canRun(jacobianRuns())) {
        const Jn = await jacobian(x, y, runTag)
        if (Jn) { J = Jn; jacobianState = x; if (!coloringVerified) J.complete = false }
      } else if (stop !== 'converged' && iterations < maxIterations) stop = 'max-runs'
      if (options.signal?.aborted) { stop = 'stopped'; break }
      if (stop === 'converged' || stop === 'max-runs') break
    } else {
      consecutiveRejects += 1
      // 平缓极小值：连续两次拒绝且代价变化 < 0.5%（土壤含水量按光谱量化级取整，代价在极小值附近是台阶状）——判为收敛。
      if (consecutiveRejects >= 2 && Math.abs(trialCost.total - cost.total) / Math.max(cost.total, 1e-12) < 5e-3) { stop = 'converged'; break }
      lambda *= 4
      if (lambda > 1e6) { stop = 'stalled'; break }
    }
  }

  // 后验。
  let posterior = null
  try {
    if (!J?.complete || jacobianState !== x || options.signal?.aborted) throw new Error('最终状态没有完整且通过检查的雅可比，不报告 σ / DFS')
    const H = normalMatrix(J, w, n)
    addPriorInverse(prior, H)
    const L = cholesky(H)
    posterior = Array.from({ length: n }, (_, j) => choleskySolve(L, Float64Array.from({ length: n }, (_, i) => (i === j ? 1 : 0))))
  } catch (error) { warnings.push(`后验协方差不可用：${error.message}`) }
  const sd = Float64Array.from({ length: n }, (_, u) => (posterior ? Math.sqrt(Math.max(0, posterior[u][u])) : NaN))
  // DFS_u = 1 − (P B⁻¹)_uu。
  const dfs = Float64Array.from({ length: n }, (_, u) => {
    if (!posterior) return NaN
    const col = priorInverseApply(prior, Float64Array.from({ length: n }, (_, i) => (i === u ? 1 : 0)))
    let v = 0
    for (let i = 0; i < n; i += 1) v += posterior[u][i] * col[i]
    return 1 - v
  })
  const priorSd = Float64Array.from({ length: n }, (_, u) => {
    const g = prior.groups.find((group) => group.members.includes(u))
    return Math.sqrt(g.tau ** 2 + g.sigma ** 2)
  })
  const bounds = boundsOf
  const estimates = units.map((unit, u) => {
    const [lo, hi] = bounds(u)
    const value = Math.exp(x[u])
    const qa = []
    if (dfs[u] < 0.2) qa.push('prior-dominated')
    if (value <= lo * 1.0001 || value >= hi * 0.9999) qa.push('at-bound')
    if (unit.segmentation !== 'ok' || unit.confidence < 0.5) qa.push('segmentation-low')
    const seen = coloring.influences.some((inf) => inf[u].size > 0)
    if (!seen) qa.push('unseen')
    if (stop !== 'converged') qa.push('not-converged')
    if (!posterior) qa.push('posterior-unavailable')
    for (const note of qaNotes) qa.push(note)
    return { key: unit.key, type: unit.type, label: unit.label, objectId: unit.objectId, class: unit.class, kind: unit.kind, pixels: unit.pixels,
      value, lnValue: x[u], lnSd: sd[u], range: Number.isFinite(sd[u]) ? [Math.exp(x[u] - sd[u]), Math.exp(x[u] + sd[u])] : null,
      prior: Math.exp(prior.mean[u]), priorLnSd: priorSd[u], background: Math.exp(background.x[u]), dfs: dfs[u],
      uncertaintyReduction: Number.isFinite(sd[u]) ? 1 - sd[u] / priorSd[u] : null, qa }
  })
  // 累计各观测行的加权残差平方。
  const chi2 = (values) => { let s = 0; for (let i = 0; i < m; i += 1) s += w[i] * (values[i] - yObs[i]) ** 2; return s / m }
  return {
    status: stop === 'converged' ? 'converged' : stop === 'stopped' ? 'stopped' : 'completed', stop, runs: runCount, iterations,
    method: surrogateDone ? 'surrogate' : surrogateUsed ? 'surrogate+fd-refine' : 'colored-fd', jacobianSource: J ? jacobianSource : 'unavailable', surrogate: surrogateInfo,
    grid, geometry, voxel, units, estimates, x, profile: options.profile, posteriorAvailable: Boolean(posterior),
    cost: { background: background.cost, analysis: cost }, chi2PerObservation: { background: chi2(background.y), analysis: chi2(y) },
    observationCount: m, coloring: { colors: coloring.colorsByType, dilate, crosstalk: xt },
    history, warnings, current, laiOfCsm, cabOfCsm, soilOfCsm, observations, rowRef, yObs, sigma, yAnalysis: y, yBackground: background.y
  }
}

// ---------- 产品 ----------
// 作用：没有光学观测时（只有热红外）的阶段 A 替代：几何取 CSM，LAI / 土壤含水量 / Cab 取先验（不反演），
//   返回与 runOpticalRetrieval 同结构的字段（grid、geometry、voxel、units、estimates、laiOfCsm、soilOfCsm、current.columns、coloring），
//   供热红外阶段与产品写出使用。热红外阶段的反演量只有地表温度、地表发射率与组分温度。
export function priorOpticalState(options) {
  const warnings = []
  const { csm } = options
  const voxel = Math.min(2, Math.max(0.25, Number(options.voxel) || csm.grid.resolution))
  const grid = columnGridOf(csm, voxel)
  const geometry = columnGeometry(csm, grid, warnings)
  if (grid.nx !== grid.nz) throw new Error('计算域须为正方形（先用 padCsmToSquare）')
  const { soilPriorMoisture } = soilRetrievalInputs(options)
  const pixelSize = Math.max(10, ...(options.observations || []).map((o) => o.pixelSize))
  const { units, laiOfCsm, cabOfCsm, soilOfCsm, laiCount } = buildUnits(csm, { support: options.support || 'object', patch: options.patch,
    soilPatch: options.soilPatch ?? pixelSize, soil: true, soilPrior: soilPriorMoisture })
  if (!units.length) throw new Error('场景里没有单元')
  const prior = buildPrior(csm, units, soilPriorMoisture)
  const x = Float64Array.from(prior.mean)
  const N = grid.nx * grid.nz
  const lai = new Float32Array(N), soilMoisture = new Float32Array(N)
  for (let k = 0; k < N; k += 1) {
    const i = geometry.csmIndex[k]
    lai[k] = laiOfCsm[i] >= 0 && geometry.vegetated[k] ? Math.exp(x[laiOfCsm[i]]) : 0
    soilMoisture[k] = Math.max(SOIL_SPECTRUM_STEP, Math.round((soilOfCsm[i] >= 0 ? Math.exp(x[soilOfCsm[i]]) : soilPriorMoisture) / SOIL_SPECTRUM_STEP) * SOIL_SPECTRUM_STEP)
  }
  const light = options.light || {}
  const sza = Number(light.zenith ?? options.baseProject?.configuration?.light?.zenith ?? 30)
  const dilate = geometry.maxTop * Math.tan(Math.min(80, Math.abs(sza)) * Math.PI / 180) + 2 * voxel
  const estimates = units.map((unit, u) => ({ key: unit.key, type: unit.type, label: unit.label, objectId: unit.objectId, class: unit.class, kind: unit.kind,
    pixels: unit.pixels, value: Math.exp(x[u]), lnValue: x[u], lnSd: NaN, prior: Math.exp(prior.mean[u]), dfs: NaN, qa: ['prior-only'] }))
  warnings.push(`没有光学观测：LAI（${laiCount} 个单元）与土壤含水量取先验，不反演；热红外阶段只反演地表温度、地表发射率与组分温度`)
  return { status: 'prior-only', stop: 'prior-only', method: 'prior', jacobianSource: 'none', runs: 0, iterations: 0, grid, geometry, voxel, units, estimates, x,
    profile: options.profile, posteriorAvailable: false, cost: null, chi2PerObservation: { background: NaN, analysis: NaN }, observationCount: 0,
    coloring: { colors: {}, dilate, crosstalk: null }, history: [], warnings, current: { columns: { lai, height: geometry.height, base: geometry.base, soilMoisture, cab: null } },
    laiOfCsm, cabOfCsm, soilOfCsm, observations: [], rowRef: [], yObs: [], sigma: [], yAnalysis: [], yBackground: [] }
}

// 作用：把结果写成产品（retrieval.json、逐像元栅格、对象 GeoJSON、残差、可重跑工程）。返回写出的文件清单。
export function writeOpticalProducts(result, { csm, outputDir, baseProject, baseDir, writeAnalysisProject, profile }) {
  const files = []
  const { width, height, resolution, geoTransform, epsg } = csm.grid
  const linearUnit = csm.grid.crs?.linearUnit ?? null
  const n = width * height
  const gt = geoTransform || null
  const valid = csm.padded || { width, height }
  // 逐像元（CSM 网格）：LAI / σ / DFS / QA 位；土壤含水量同理。
  const lai = new Float32Array(n), laiSd = new Float32Array(n), laiDfs = new Float32Array(n), qaBits = new Float32Array(n)
  const soil = new Float32Array(n).fill(NaN), soilSd = new Float32Array(n).fill(NaN)
  const cab = new Float32Array(n).fill(NaN), cabSd = new Float32Array(n).fill(NaN), cabDfs = new Float32Array(n).fill(NaN)
  const QA_BITS = { 'prior-dominated': 0, 'at-bound': 1, 'degraded-forward': 2, 'not-converged': 3, misregistration: 4, 'segmentation-low': 5,
    unseen: 6, 'model-discrepancy-high': 7, 'footprint-stale': 8, 'jacobian-crosstalk': 9, 'rows-unresolved': 10, 'tile-edge': 11,
    'posterior-unavailable': 12, 'surrogate-jacobian-unverified': 13, 'surrogate-low-skill': 14 }
  for (let i = 0; i < n; i += 1) {
    const r = Math.floor(i / width), c = i % width
    if (r >= valid.height || c >= valid.width) { lai[i] = laiSd[i] = laiDfs[i] = qaBits[i] = NaN; continue }
    const lu = result.laiOfCsm[i]
    if (lu >= 0) {
      const e = result.estimates[lu]
      lai[i] = e.value; laiSd[i] = e.value * e.lnSd; laiDfs[i] = e.dfs
      qaBits[i] = e.qa.reduce((bits, q) => bits | (1 << (QA_BITS[q] ?? 15)), 0)
    } else { lai[i] = 0; laiSd[i] = 0; laiDfs[i] = NaN; qaBits[i] = 0 }
    const cu = result.cabOfCsm?.[i] ?? -1
    if (cu >= 0) { const e = result.estimates[cu]; cab[i] = e.value; cabSd[i] = e.value * e.lnSd; cabDfs[i] = e.dfs }
    const su = result.soilOfCsm[i]
    if (su >= 0) { const e = result.estimates[su]; soil[i] = e.value; soilSd[i] = e.value * e.lnSd }
  }
  // 按有效范围裁去场景补边，整幅有效时复用原数组。
  const crop = (array) => {
    if (valid.width === width && valid.height === height) return array
    const out = new Float32Array(valid.width * valid.height)
    for (let r = 0; r < valid.height; r += 1) out.set(array.subarray(r * width, r * width + valid.width), r * valid.width)
    return out
  }
  // 在像元产品目录写出带说明的多波段栅格。
  const raster = (name, bands, description) => {
    const path = join(outputDir, 'pixel', name)
    writeFloatTiff(path, { width: valid.width, height: valid.height, bands: bands.map(crop), geoTransform: gt || [0, resolution, 0, 0, 0, -resolution],
      epsg, linearUnit, noData: -9999, description })
    files.push(path)
  }
  raster('lai.tif', [lai, laiSd, laiDfs, qaBits], 'LAI mean, LAI 1-sigma, DFS, QA bits')
  if (result.estimates.some((e) => e.type === 'cab')) raster('cab.tif', [cab, cabSd, cabDfs], 'Cab mean (ug/cm2), 1-sigma, DFS')
  if (result.estimates.some((e) => e.type === 'soil')) raster('soil_moisture.tif', [soil, soilSd], 'soil moisture mean (m3/m3), 1-sigma')

  // 观测网格：等效 LAI（像元内平均，含裸土 0）与残差（观测 − 分析，逐光学波段）。
  result.observations.forEach((o, s) => {
    const W = o.obs.width, Hh = o.obs.height
    const eff = new Float32Array(W * Hh).fill(NaN)
    o.op.rows.forEach((row) => {
      let sum = 0, wsum = 0
      for (let k = 0; k < row.fine.length; k += 1) {
        const f = row.fine[k], fi = Math.floor(f / result.grid.nz), fj = f % result.grid.nz
        const R = Math.min(height - 1, Math.floor(((fi + 0.5) * result.voxel) / resolution))
        const C = Math.min(width - 1, Math.floor(((fj + 0.5) * result.voxel) / resolution))
        const v = lai[R * width + C]
        if (Number.isFinite(v)) { sum += v * row.weight[k]; wsum += row.weight[k] }
      }
      eff[row.obsPixel] = wsum > 0 ? sum / wsum : NaN
    })
    const residual = o.optical.map(() => new Float32Array(W * Hh).fill(NaN))
    const analysis = o.optical.map(() => new Float32Array(W * Hh).fill(NaN))
    result.rowRef.forEach((ref, i) => {
      if (ref.s !== s) return
      const px = o.op.rows[ref.k].obsPixel
      residual[ref.ob][px] = result.yObs[i] - result.yAnalysis[i]
      analysis[ref.ob][px] = result.yAnalysis[i]
    })
    const obsGt = gt ? [gt[0] + o.obs.origin[0], o.obs.pixelSize, 0, gt[3] - o.obs.origin[1], 0, -o.obs.pixelSize]
      : [o.obs.origin[0], o.obs.pixelSize, 0, -o.obs.origin[1], 0, -o.obs.pixelSize]
    const safe = String(o.obs.name).replace(/[^\w.-]+/g, '_')
    for (const [name, bands] of [[`pixel/${safe}_lai_effective.tif`, [eff]], [`residuals/${safe}_residual.tif`, residual], [`residuals/${safe}_analysis.tif`, analysis]]) {
      const path = join(outputDir, name)
      writeFloatTiff(path, { width: W, height: Hh, bands, geoTransform: obsGt, epsg, linearUnit, noData: -9999 })
      files.push(path)
    }
  })

  // 对象 GeoJSON（凸包轮廓；没有地理参考时坐标为相对 CSM 左上角的米，y 向北为正 → 取负的南向距离）。
  const toWorld = (cx, ry) => (gt ? [gt[0] + cx * gt[1], gt[3] + ry * gt[5]] : [cx * resolution, -ry * resolution])
  const pixelsOf = new Map()
  for (let i = 0; i < n; i += 1) {
    const id = csm.instance[i]
    if (!id) continue
    if (!pixelsOf.has(id)) pixelsOf.set(id, [])
    pixelsOf.get(id).push([i % width, Math.floor(i / width)])
  }
  const cabOf = new Map(result.estimates.filter((e) => e.type === 'cab').map((e) => [e.objectId, e]))
  const features = result.estimates.filter((e) => e.objectId && e.type === 'lai').map((e) => {
    const pts = []
    for (const [c, r] of pixelsOf.get(e.objectId) || []) pts.push([c, r], [c + 1, r], [c, r + 1], [c + 1, r + 1])
    const hull = convexHull(pts).map(([c, r]) => toWorld(c, r))
    if (hull.length) hull.push(hull[0])
    const object = csm.objects[csm.objectIndex.get(e.objectId)] || {}
    return { type: 'Feature', geometry: { type: 'Polygon', coordinates: [hull] },
      properties: { id: e.objectId, name: object.name || e.label, class: e.class, kind: e.kind, height: object.height, area: object.area,
        lai: e.value, lai_sd: e.value * e.lnSd, lai_range: e.range, lai_prior: e.prior, lai_dfs: e.dfs, uncertainty_reduction: e.uncertaintyReduction, qa: e.qa,
        ...(cabOf.has(e.objectId) ? (({ value, lnSd, range, prior, dfs, qa }) => ({ cab: value, cab_sd: value * lnSd, cab_range: range, cab_prior: prior,
          cab_dfs: dfs, cab_qa: qa }))(cabOf.get(e.objectId)) : {}) } }
  })
  const geojsonPath = join(outputDir, 'objects_retrieved.geojson')
  writeFileSync(geojsonPath, JSON.stringify({ type: 'FeatureCollection', ...(epsg ? { crs: { type: 'name', properties: { name: `EPSG:${epsg}` } } } : {}),
    features }, null, 1), 'utf8')
  files.push(geojsonPath)

  // 三维：逐体元 LAD（与引擎 surface_raster 同一规则：列内 LAD = LAI / (顶 − 底)，按重叠比例），稀疏二进制 + 元数据。
  if (profile?.type !== 'beta') files.push(...writeVoxelLad(result, join(outputDir, 'voxel'), csm))

  if (writeAnalysisProject) files.push(...writeAnalysisProject(result))
  return files
}

// 对二维点去重后构造外围凸包。
function convexHull(points) {
  const pts = [...new Map(points.map((p) => [`${p[0]},${p[1]}`, p])).values()].sort((a, b) => a[0] - b[0] || a[1] - b[1])
  if (pts.length < 3) return pts
  // 用有向面积判断三点的转向。
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
  const lower = [], upper = []
  for (const p of pts) { while (lower.length >= 2 && cross(lower.at(-2), lower.at(-1), p) <= 0) lower.pop(); lower.push(p) }
  for (const p of [...pts].reverse()) { while (upper.length >= 2 && cross(upper.at(-2), upper.at(-1), p) <= 0) upper.pop(); upper.push(p) }
  return lower.slice(0, -1).concat(upper.slice(0, -1))
}

// 作用：逐体元 LAD（float32 小端，每条记录 4 个数：x 下标（北）、z 下标（东）、y 下标（高）、LAD m² m⁻³），只写 LAD > 0 的体元。
export function writeVoxelLad(result, dir, csm = null) {
  // 此导出并不读取引擎使用的 LAD；仅对均匀剖面有严格等价的重建。
  if (result.profile?.type === 'beta') return []
  const { grid, geometry } = result
  const cols = result.current?.columns
  if (!cols) return []
  mkdirSync(dir, { recursive: true })
  const v = grid.voxel
  const records = []
  let laiSum = 0
  for (let r = 0; r < grid.nz; r += 1) for (let c = 0; c < grid.nx; c += 1) {
    const k = r * grid.nx + c
    const lai = cols.lai[k]
    if (!(lai > 0)) continue
    const top = geometry.height[k], base = geometry.base[k]
    if (!(top > base)) continue
    const lad = lai / (top - base)
    for (let yi = Math.floor(base / v); yi * v < top; yi += 1) {
      const overlap = Math.max(0, Math.min((yi + 1) * v, top) - Math.max(yi * v, base))
      const density = lad * overlap / v
      if (density > 0) { records.push(c, grid.nz - 1 - r, yi, density); laiSum += density * v }
    }
  }
  const data = Buffer.alloc(records.length * 4)
  records.forEach((value, i) => data.writeFloatLE(value, 4 * i))
  writeFileSync(join(dir, 'lad.bin'), data)
  writeFileSync(join(dir, 'lad.json'), JSON.stringify({
    kind: 'stream-voxel-lad', schemaVersion: 1, dataFile: 'lad.bin', dataType: 'float32-little-endian', recordFloats: 4,
    fields: ['xIndex (north)', 'zIndex (east)', 'yIndex (up)', 'LAD m2 m-3'], voxelSize: v, gridX: grid.nx, gridZ: grid.nz,
    // 场景 LAI 的分母取原始（未补成正方形的）场景面积：补齐带是假裸土，不计入。
    voxels: records.length / 4,
    sceneLai: (laiSum * v * v) / (csm?.padded ? csm.padded.width * csm.padded.height * csm.grid.resolution ** 2 : grid.sceneX * grid.sceneY),
    note: '体元值由反演出的对象/斑块 LAI 经投影算子展开（列内均匀分布于 [冠底, 冠顶]），不是逐体元独立反演；不确定度见 objects_retrieved.geojson 与 pixel/lai.tif'
  }, null, 1), 'utf8')
  return [join(dir, 'lad.bin'), join(dir, 'lad.json')]
}
