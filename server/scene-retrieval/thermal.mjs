// ==========================================================================
// 文件：server/scene-retrieval/thermal.mjs
// 功能：三维场景驱动多尺度反演——阶段 B-LSCT（热红外组分温度）：以 VoxelRT 为正向模型（逐列组分温度
//   configuration.scene.componentTemperatures，组分名与像元引擎 temperature.components 相同），反演每个对象/斑块的
//   阳/阴叶片温度、每个土壤斑块的阳/阴土壤温度。几何、LAI、Cab、土壤含水量取阶段 A 的分析场（没有光学观测时取先验）。
// 方法：VoxelRT 的温度是给定量，热红外辐亮度对各组分的 Planck 辐亮度 B(T_c) 严格线性（发射 + 叶片/土壤间的反射，天空项与温度
//   无关）。所以雅可比在 B 空间是常数：着色有限差分（每色、每组分一次运行，ΔT = 2 K）得到精确的 ∂L/∂B_c，之后的
//   Gauss–Newton 迭代不再需要引擎运行；最后用估计值跑一次核对（线性预测与引擎结果之差写进 retrieval.json）。
//   推荐（缺省，method = 'surrogate'）：可微神经代理（surrogate.mjs，与光学阶段同一实现），只用代理，不跑着色有限差分；
//   代理的阶段特征是各组分按可见权重（叶片 1 − e^{−kL}、土壤 e^{−kL}）加权的 Planck 辐亮度。'fd' 为上面的线性有限差分（备选）。
//   只有热红外观测时（surfaceProducts），另用两次组分温度全场一致的运行得到逐观测像元的有效发射率 ε 与反射天空项 R
//   （L = ε·B(T) + R），由观测辐亮度给出辐射地表温度 LST = B⁻¹((L_obs − R)/ε)。
//   观测与模拟都在辐亮度空间比较（观测亮温 → 辐亮度，σ_L = σ_T·dB/dT）；先验：组分 × 类别分组的层次先验，
//   σ = LSCT_DEFAULTS.priorSdK（类别均值），τ = 2 K（个体偏差），均值取基础工程 thermals 或 config.thermalPrior。
// ==========================================================================
import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { LSCT_DEFAULTS, brightnessTemperature, planckRadiance } from '../../src/renderer/src/param-defaults.js'
import { writeFloatTiff } from '../float-tiff.mjs'
import { aggregationOperator, colorUnits, engineBandMapping, isThermalBandNm, unitInfluence } from './observation.mjs'
import { removeQuietly, runVoxelForward } from './engine.mjs'
import { addPriorInverse, cholesky, choleskySolve, normalMatrix, priorInverseApply } from './retrieval.mjs'
import { buildSupports, surrogateRetrieval } from './surrogate.mjs'

export const COMPONENTS = Object.freeze(['leafSunlit', 'leafShaded', 'soilSunlit', 'soilShaded'])
export const TEMPERATURE_BOUNDS = Object.freeze({ min: 230, max: 360 })
const FD_KELVIN = 2
const OBJECT_TAU_K = 2

// 作用：基础工程里的组分温度先验（叶片取第一个植被类别的 thermalName，土壤取背景 thermalName）。
//   所有来源统一用 Number() 解析，并按 TEMPERATURE_BOUNDS 校验；越界或非数值取下一来源（最终取缺省）并 warning。
export function thermalPriorOf(baseProject, vegetation = {}, override = {}, warnings = []) {
  const c = baseProject.configuration
  // 按名称查找工程中的热属性定义。
  const find = (name) => (c.thermals || []).find((t) => t.name === name)
  const leaf = find(vegetation.thermalName) || find('vegetation_temperature') || {}
  const soil = find(c.scene?.background?.thermalName) || find('soil_temperature') || {}
  // 校验组分初温，未给定时使用备用温度。
  const pick = (value, fallback, label) => {
    if (value === undefined || value === null || value === '') return fallback
    const v = Number(value)
    if (Number.isFinite(v) && v >= TEMPERATURE_BOUNDS.min && v <= TEMPERATURE_BOUNDS.max) return v
    warnings.push(`${label} = ${value} 不是 ${TEMPERATURE_BOUNDS.min}–${TEMPERATURE_BOUNDS.max} K 的有效数值，改用 ${fallback} K`)
    return fallback
  }
  const base = {
    leafSunlit: pick(leaf.sunlitTemperature, 300, '基础工程叶片 sunlitTemperature'), leafShaded: pick(leaf.shadedTemperature, 296, '基础工程叶片 shadedTemperature'),
    soilSunlit: pick(soil.sunlitTemperature, 305, '基础工程土壤 sunlitTemperature'), soilShaded: pick(soil.shadedTemperature, 295, '基础工程土壤 shadedTemperature')
  }
  return {
    leafSunlit: pick(override.leafSunlit, base.leafSunlit, 'thermalPrior.leafSunlit'), leafShaded: pick(override.leafShaded, base.leafShaded, 'thermalPrior.leafShaded'),
    soilSunlit: pick(override.soilSunlit, base.soilSunlit, 'thermalPrior.soilSunlit'), soilShaded: pick(override.soilShaded, base.soilShaded, 'thermalPrior.soilShaded')
  }
}

// options：{ csm, stageA（runOpticalRetrieval 结果，必需：grid、geometry、voxel、current.columns、laiOfCsm、soilOfCsm、units）,
//   observations（normalizeObservation 结果，只用热红外波段）, baseProject, baseDir, outputDir, vegetation, light, thermalPrior,
//   collisionOrders, backend, engine, threads, signal, log, timeoutMs, resolveAsset, keepRuns, maxRuns（可选的正向运行上限） }
export async function runThermalRetrieval(options) {
  const log = options.log || (() => {})
  const warnings = []
  const maxRuns = options.maxRuns == null ? Infinity : Number(options.maxRuns)
  if (options.maxRuns != null && (!Number.isSafeInteger(maxRuns) || maxRuns < 1)) throw new Error('thermalMaxRuns 必须为正整数')
  if (options.thermalComponents != null && !['four', 'canopy'].includes(options.thermalComponents))
    throw new Error('thermalComponents 须为 four 或 canopy')
  const { csm, stageA, outputDir } = options
  const { grid, geometry, voxel } = stageA
  const fine = { width: grid.nz, height: grid.nx, pixel: voxel }
  const observations = []
  for (const obs of options.observations || []) {
    const thermal = obs.bands.map((nm, b) => ({ nm, b })).filter((x) => isThermalBandNm(x.nm))
    if (!thermal.length) continue
    const op = aggregationOperator(obs, fine), bands = thermal.map(({ nm }) => nm)
    observations.push({ obs, thermal, bands, bandIndex: engineBandMapping(bands), op })
  }
  if (!observations.length) throw new Error('没有热红外观测')

  // 有效冠温模式把阳/阴叶片合成同一个反演状态；土壤温度取先验，不参与拟合。
  const canopyOnly = options.thermalComponents === 'canopy'
  const components = canopyOnly ? ['leafCanopy'] : COMPONENTS
  const baseUnits = stageA.units
  const units = []
  const unitIndex = new Map()   // `${component}:${baseUnit}` → u
  baseUnits.forEach((unit, bu) => {
    if (unit.type !== 'lai' && unit.type !== 'soil') return
    const comps = canopyOnly ? (unit.type === 'lai' ? components : [])
      : unit.type === 'lai' ? ['leafSunlit', 'leafShaded'] : ['soilSunlit', 'soilShaded']
    for (const component of comps) {
      unitIndex.set(`${component}:${bu}`, units.length)
      units.push({ ...unit, type: component, key: `${component}:${unit.key}`, baseUnit: bu, label: `${unit.label} ${component}` })
    }
  })
  const n = units.length
  if (!n) throw new Error('没有可反演的热红外状态单元')
  const prior0 = thermalPriorOf(options.baseProject, options.vegetation, options.thermalPrior || {}, warnings)
  if (canopyOnly) {
    // 与其余先验同一规则：Number() 解析，越界或非数值取缺省（阳/阴叶片先验均值）并 warning。
    const fallback = (prior0.leafSunlit + prior0.leafShaded) / 2
    const raw = options.thermalPrior?.leafCanopy
    let explicit = null
    if (raw !== undefined && raw !== null && raw !== '') {
      const v = Number(raw)
      if (Number.isFinite(v) && v >= TEMPERATURE_BOUNDS.min && v <= TEMPERATURE_BOUNDS.max) explicit = v
      else warnings.push(`thermalPrior.leafCanopy = ${raw} 不是 ${TEMPERATURE_BOUNDS.min}–${TEMPERATURE_BOUNDS.max} K 的有效数值，改用 ${fallback} K`)
    }
    prior0.leafCanopy = explicit ?? fallback
    prior0.leafSunlit = prior0.leafShaded = prior0.leafCanopy
  }
  const groups = new Map()
  const mean = Float64Array.from(units, (unit) => prior0[unit.type])
  units.forEach((unit, u) => {
    const key = `${unit.type}:${unit.class}`
    if (!groups.has(key)) groups.set(key, { key, members: [], sigma: LSCT_DEFAULTS.priorSdK, tau: OBJECT_TAU_K })
    groups.get(key).members.push(u)
  })
  const prior = { mean, groups: [...groups.values()] }
  log(`阶段 B（热红外组分温度，VoxelRT）：单元 ${n}（叶片 ${units.filter((x) => x.type.startsWith('leaf')).length}，土壤 ${units.filter((x) => x.type.startsWith('soil')).length}），先验 ${COMPONENTS.map((c) => `${c} ${prior0[c]} K`).join('、')}`)

  // 观测向量（辐亮度空间）。
  const yObs = [], sigma = [], rowRef = []
  observations.forEach((o, s) => {
    const npx = o.obs.width * o.obs.height
    o.thermal.forEach(({ nm, b }, tb) => {
      const um = nm / 1000
      const sigmaK = o.obs.sigma[b] > 0 ? o.obs.sigma[b] : LSCT_DEFAULTS.sigmaBrightnessK
      o.op.rows.forEach((row, k) => {
        const t = o.obs.values[b * npx + row.obsPixel]
        if (!(t > 150 && t < 400)) return
        const L = planckRadiance(t, um)
        const dLdT = planckRadiance(t + 0.05, um) - planckRadiance(t - 0.05, um)
        yObs.push(L); sigma.push(sigmaK * dLdT / 0.1); rowRef.push({ s, tb, k, um })
      })
    })
  })
  if (!yObs.length) throw new Error('热红外观测全部无效')
  const m = yObs.length
  const w = sigma.map((x) => 1 / (x * x))

  // 列 → 单元。
  const laiOfColumn = Int32Array.from(geometry.csmIndex, (i) => stageA.laiOfCsm[i])
  const soilOfColumn = Int32Array.from(geometry.csmIndex, (i) => stageA.soilOfCsm[i])
  // 将单元温度展开为体元正向所需的逐列组分场。
  const columnsOf = (T) => {
    const N = grid.nx * grid.nz
    const comp = Object.fromEntries(COMPONENTS.map((c) => [c, new Float32Array(N).fill(prior0[c])]))
    for (let k = 0; k < N; k += 1) {
      const lu = laiOfColumn[k], su = soilOfColumn[k]
      if (lu >= 0) {
        if (canopyOnly) comp.leafSunlit[k] = comp.leafShaded[k] = T[unitIndex.get(`leafCanopy:${lu}`)]
        else { comp.leafSunlit[k] = T[unitIndex.get(`leafSunlit:${lu}`)]; comp.leafShaded[k] = T[unitIndex.get(`leafShaded:${lu}`)] }
      }
      if (!canopyOnly && su >= 0) { comp.soilSunlit[k] = T[unitIndex.get(`soilSunlit:${su}`)]; comp.soilShaded[k] = T[unitIndex.get(`soilShaded:${su}`)] }
    }
    return { ...stageA.current.columns, componentTemperatures: comp }
  }
  let runs = 0
  // columnsOverride：直接给逐列栅格（地表温度/发射率的全场一致温度运行用），否则由状态 T 展开。
  const forward = async (T, tag, columnsOverride = null) => {
    if (options.signal?.aborted) return { ok: false, aborted: true, reason: '已停止' }
    if (runs + observations.length > maxRuns) return { ok: false, budget: true, reason: `达到正向运行上限 ${maxRuns}` }
    const sim = new Float64Array(m).fill(NaN)
    for (const [s, o] of observations.entries()) {
      if (options.signal?.aborted) return { ok: false, aborted: true, reason: '已停止' }
      runs += 1
      const r = await runVoxelForward({ engine: options.engine, baseProject: options.baseProject, baseDir: options.baseDir, csm, grid, geometry,
        columns: columnsOverride || columnsOf(T), dir: join(outputDir, 'runs', `${tag}-s${s}`), mode: 'eVoxelRT',
        sensor: { bands: o.bands, vza: o.obs.view.vza, vaa: o.obs.view.vaa, pixel: voxel },
        light: o.obs.sun ? { ...(options.light || {}), zenith: o.obs.sun.zenith, azimuth: o.obs.sun.azimuth } : options.light || null,
        control: { voxelCollisionOrders: Math.min(5, Math.max(2, Math.round(Number(options.collisionOrders) || 3))) },
        vegetation: options.vegetation || {}, backend: options.backend, threads: options.threads, signal: options.signal,
        timeoutMs: options.timeoutMs, resolveAsset: options.resolveAsset, profile: options.profile,
        maxDeviceRetries: Number.isFinite(maxRuns) ? 0 : undefined })
      if (!r.ok) return { ok: false, reason: r.reason, aborted: r.aborted }
      for (const wn of r.warnings || []) if (!warnings.includes(wn)) warnings.push(wn)
      const ignoredWarning = '引擎没有使用逐列组分温度（需要支持 scene.componentTemperatures 的 VoxelRT）'
      if (/componentTemperatures[^\n]*(忽略|ignored)/.test(r.stdoutTail || '') && !warnings.includes(ignoredWarning)) warnings.push(ignoredWarning)
      // 细像元亮温 → 辐亮度 → PSF 加权平均（未覆盖像元为 0，跳过）。
      const npx = r.image.width * r.image.height
      rowRef.forEach((ref, i) => {
        if (ref.s !== s) return
        const row = o.op.rows[ref.k]
        let sum = 0, wsum = 0
        for (let q = 0; q < row.fine.length; q += 1) {
          const bt = r.image.data[o.bandIndex[ref.tb] * npx + row.fine[q]]
          if (!(bt > 100)) continue
          sum += planckRadiance(bt, ref.um) * row.weight[q]; wsum += row.weight[q]
        }
        sim[i] = wsum > 0.5 ? sum / wsum : NaN
      })
      if (!options.keepRuns) removeQuietly(r.dir)
    }
    const bad = [...sim].filter((v) => !Number.isFinite(v)).length
    if (bad) return { ok: false, reason: `${bad} 个模拟热红外观测无效` }
    return { ok: true, y: sim }
  }

  // 着色：叶片组分用 LAI 单元影响区，土壤组分用土壤斑块影响区（与阶段 A 同一膨胀距离）。
  const fineCsm = new Int32Array(fine.width * fine.height)
  for (let i = 0; i < fine.height; i += 1) for (let j = 0; j < fine.width; j += 1) {
    const R = Math.min(csm.grid.height - 1, Math.floor(((i + 0.5) * voxel) / csm.grid.resolution))
    const C = Math.min(csm.grid.width - 1, Math.floor(((j + 0.5) * voxel) / csm.grid.resolution))
    fineCsm[i * fine.width + j] = R * csm.grid.width + C
  }
  const laiOfFine = Int32Array.from(fineCsm, (i) => stageA.laiOfCsm[i])
  const soilOfFine = Int32Array.from(fineCsm, (i) => stageA.soilOfCsm[i])
  const dilate = stageA.coloring?.dilate ?? 2 * voxel
  const influences = observations.map((o) => {
    const lai = unitInfluence(o.op, fine, laiOfFine, baseUnits.length, dilate)
    const soil = unitInfluence(o.op, fine, soilOfFine, baseUnits.length, dilate)
    return units.map((unit) => (unit.type.startsWith('leaf') ? lai[unit.baseUnit] : soil[unit.baseUnit]))
  })
  const color = new Int32Array(n)
  const colors = {}
  for (const component of components) {
    const idx = units.map((unit, i) => (unit.type === component ? i : -1)).filter((i) => i >= 0)
    if (!idx.length) continue
    const sub = colorUnits(idx.length, influences.map((inf) => idx.map((i) => inf[i])))
    idx.forEach((u, k) => { color[u] = sub.color[k] })
    colors[component] = sub.colors
  }
  log(`着色：${components.map((c) => `${c} ${colors[c] || 0} 色`).join('、')}；每次雅可比 ${Object.values(colors).reduce((a, b) => a + b, 0)} 次运行`)

  // 背景（先验均值）。
  let T = Float64Array.from(mean)
  const base = await forward(T, 'b-00')
  if (!base.ok) throw new Error(`热红外背景运行失败：${base.reason}`)
  // 分别累计热红外观测与先验的代价。
  const costOf = (Tx, y) => {
    let co = 0
    for (let i = 0; i < m; i += 1) co += w[i] * (y[i] - yObs[i]) ** 2
    const d = Float64Array.from(Tx, (v, u) => v - mean[u])
    const bd = priorInverseApply(prior, d)
    let cb = 0
    for (let u = 0; u < n; u += 1) cb += d[u] * bd[u]
    return { total: co + cb, observation: co, background: cb }
  }
  // 计算热辐亮度观测加权残差平方和。
  const chi2 = (values) => { let s = 0; for (let i = 0; i < m; i += 1) s += w[i] * (values[i] - yObs[i]) ** 2; return s / m }
  const priorSdOf = Math.sqrt(LSCT_DEFAULTS.priorSdK ** 2 + OBJECT_TAU_K ** 2)
  // 按状态整理估计温度、后验不确定度及质量标记。
  const estimatesFrom = (Tx, P, qaFor) => units.map((unit, u) => {
    const sd = P ? Math.sqrt(Math.max(0, P[u][u])) : NaN
    const col = P ? priorInverseApply(prior, Float64Array.from({ length: n }, (_, i) => (i === u ? 1 : 0))) : null
    let pb = 0
    if (P) for (let i = 0; i < n; i += 1) pb += P[u][i] * col[i]
    const dfs = P ? 1 - pb : NaN
    const qa = qaFor(u)
    if (!P) qa.push('posterior-unavailable')
    if (dfs < 0.2) qa.push('prior-dominated')
    if (Tx[u] <= TEMPERATURE_BOUNDS.min + 1e-6 || Tx[u] >= TEMPERATURE_BOUNDS.max - 1e-6) qa.push('at-bound')
    if (!influences.some((inf) => inf[u].size)) qa.push('unseen')
    return { key: unit.key, type: unit.type, label: unit.label, objectId: unit.objectId, class: unit.class, baseUnit: unit.baseUnit,
      value: Tx[u], sd, prior: mean[u], priorSd: priorSdOf, dfs, qa }
  })
  // 结合雅可比、观测权重和先验精度估计后验。
  const posteriorOf = (J) => {
    const H = normalMatrix(J, w, n)
    addPriorInverse(prior, H)
    const L = cholesky(H)
    return Array.from({ length: n }, (_, j) => choleskySolve(L, Float64Array.from({ length: n }, (_, i) => (i === j ? 1 : 0))))
  }

  // ---- 推荐（缺省）：可微神经代理，只用代理 ----
  const method = options.method === 'fd' ? 'fd' : 'surrogate'
  if (method === 'surrogate') {
    const kExt = 0.5
    // LAI 单元的值：阶段 A 的估计（只有热红外时为先验）。
    const laiOf = (lu) => (lu >= 0 ? Number(stageA.estimates?.[lu]?.value) || 0 : 0)
    // 将细网格关联到光学阶段确定的单元。
    const cellOf = (f) => { const i = fineCsm[f]; const lu = stageA.laiOfCsm[i]; return { lu, su: stageA.soilOfCsm[i], cu: -1, h: Number(csm.chm[i]) || 0 } }
    const scenes = observations.map((o) => ({ nOut: o.thermal.length, supports: buildSupports(o.op, fine, cellOf, dilate) }))
    // 阶段特征：每个热红外波段、每个组分类别（叶 / 土）的可见权重加权 Planck 辐亮度；温度状态的导数解析给出。
    const allBands = [...new Set(observations.flatMap((o) => o.bands))]
    // 按冠层合并或阳阴分离方式选择叶温状态。
    const leafUnitOf = (lu) => (lu >= 0 ? (canopyOnly ? [unitIndex.get(`leafCanopy:${lu}`)] : [unitIndex.get(`leafSunlit:${lu}`), unitIndex.get(`leafShaded:${lu}`)]) : [])
    // 仅在允许土壤反演且存在土壤单元时选择土温状态。
    const soilUnitOf = (su) => (!canopyOnly && su >= 0 ? [unitIndex.get(`soilSunlit:${su}`), unitIndex.get(`soilShaded:${su}`)] : [])
    const extraNames = allBands.flatMap((nm) => [`Bleaf@${nm}`, `Bsoil@${nm}`])
    // 建立热辐射附加特征并按需累加稀疏梯度。
    const extra = (support, Tx, withGrad) => {
      const f = new Array(extraNames.length).fill(0)
      const g = withGrad ? extraNames.map(() => new Map()) : null
      for (const cell of support.cells) {
        const L = laiOf(cell.lu), e = Math.exp(-kExt * L)
        allBands.forEach((nm, b) => {
          const um = nm / 1000
          // 按权重把固定或反演温度的辐亮度计入特征。
          const term = (unitsHere, weight, fixed, slot) => {
            if (!(weight > 0)) return
            if (!unitsHere.length) { f[slot] += weight * planckRadiance(fixed, um); return }
            const share = weight / unitsHere.length
            for (const u of unitsHere) {
              f[slot] += share * planckRadiance(Tx[u], um)
              if (g) { const d = share * (planckRadiance(Tx[u] + 0.05, um) - planckRadiance(Tx[u] - 0.05, um)) / 0.1; g[slot].set(u, (g[slot].get(u) || 0) + d) }
            }
          }
          term(leafUnitOf(cell.lu), cell.w * (1 - e), prior0.leafSunlit, 2 * b)
          term(soilUnitOf(cell.su), cell.w * e, (prior0.soilSunlit + prior0.soilShaded) / 2, 2 * b + 1)
        })
      }
      return { f, g }
    }
    const sur = await surrogateRetrieval({
      n, x0: T, initial: base, m, yObs, w, rowRef: rowRef.map((ref) => ({ s: ref.s, out: ref.tb, k: ref.k })), scenes,
      // 几何与 LAI 固定（取阶段 A 或先验）：L、T、C 只提供结构特征，没有状态下标；温度状态只经 extra 特征进入。
      access: { L: (lu) => [laiOf(lu), -1], T: () => [0.25, -1], C: () => [0, -1], globals: [], extra, extraCount: extraNames.length, extraNames },
      // 提供温度状态的开尔文上下限。
      bounds: () => [TEMPERATURE_BOUNDS.min, TEMPERATURE_BOUNDS.max], designSd: new Float64Array(n).fill(Math.min(4, priorSdOf)),
      // 将温度对先验的偏离映成梯度。
      cost: costOf, priorGrad: (Tx) => priorInverseApply(prior, Float64Array.from(Tx, (v, u) => v - mean[u])),
      // 向正规矩阵累加温度先验精度。
      priorHessianAdd: (H) => addPriorInverse(prior, H), checkStep: new Float64Array(n).fill(1.5),
      // 为真实引擎校验附加温度阶段标签；按景数检查剩余热红外正向预算。
      engine: (Tx, tag) => forward(Tx, `t-${tag}`), canRun: (k) => runs + k * observations.length <= maxRuns,
      observationSigma: [...sigma].sort((p, q) => p - q)[Math.floor(sigma.length / 2)],
      config: { trustRegion: 3, maxTrustRegion: 8, minTrustRegion: 0.05, probeStep: 1, ...(options.surrogate || {}), required: true },
      log, warnings, signal: options.signal, label: '热红外代理'
    })
    const qaNotes = []
    if (sur.info?.lowSkill) qaNotes.push('surrogate-low-skill')
    let P = null, stop
    if (sur.ok) {
      T = sur.x
      stop = sur.stop
      if (sur.info.check?.passed !== true) {
        qaNotes.push('surrogate-jacobian-unverified')
        warnings.push(`热红外代理雅可比核对 ${sur.info.check?.relativeError == null ? `未完成（${sur.info.check?.reason}）` : `${(100 * sur.info.check.relativeError).toFixed(1)}%，超过上限`}：后验仍取代理雅可比，σ/DFS 仅供参考`)
      }
      try { P = posteriorOf(sur.J) } catch (error) { warnings.push(`热红外后验不可用：${error.message}`) }
    } else {
      warnings.push(`热红外神经代理无法建立（${sur.reason}），输出代理阶段代价最低的状态，不报告后验`)
      if (sur.best) T = sur.best.x
      stop = sur.aborted ? 'stopped' : sur.budget ? 'max-runs' : 'surrogate-unavailable'
    }
    const y = sur.ok ? sur.run.y : sur.best?.run.y || base.y
    const estimates = estimatesFrom(T, P, () => [...qaNotes, ...(stop !== 'converged' ? ['not-converged'] : [])])
    log(`阶段 B 结束（${stop}，神经代理）：${runs} 次引擎运行，χ²/m ${chi2(base.y).toFixed(2)} → ${chi2(y).toFixed(2)}`)
    const surface = options.surfaceProducts ? await surfaceTemperatureEmissivity() : null
    return { stage: 'B-lsct', method: 'surrogate', surrogate: sur.info, stop, components, temperatureMode: canopyOnly ? 'canopy' : 'four',
      posteriorAvailable: Boolean(P), failedUnits: 0, runs, iterations: sur.iterations ?? 0, units, estimates, T, unitIndex, observations, rowRef, yObs,
      yAnalysis: y, yBackground: base.y, chi2PerObservation: { background: chi2(base.y), analysis: chi2(y) },
      linearityRmsK: null, coloring: { colors: {} }, columns: columnsOf(T), warnings, footprint: null, surface }
  }

  // 只有热红外时的地表温度与发射率：两次全场一致温度的运行（T1、T2，各组分同一温度）给出逐观测行的
  //   L = ε·B(T) + R（ε = 有效发射率，R = 反射的天空长波），再由观测得 LST = B⁻¹((L_obs − R)/ε)。
  async function surfaceTemperatureEmissivity() {
    // 保留光学结构并把各列组分改为同一温度。
    const uniform = (Tk) => {
      const N = grid.nx * grid.nz
      return { ...stageA.current.columns, componentTemperatures: Object.fromEntries(COMPONENTS.map((c) => [c, new Float32Array(N).fill(Tk)])) }
    }
    const T1 = 290, T2 = 310
    const r1 = await forward(null, 'surf-290', uniform(T1))
    const r2 = r1.ok ? await forward(null, 'surf-310', uniform(T2)) : r1
    if (!r1.ok || !r2.ok) { warnings.push(`地表温度/发射率运行失败（${(r1.ok ? r2 : r1).reason}），不输出 LST 与发射率`); return null }
    const emissivity = new Float64Array(m), sky = new Float64Array(m), lst = new Float64Array(m)
    for (let i = 0; i < m; i += 1) {
      const um = rowRef[i].um
      const e = (r2.y[i] - r1.y[i]) / (planckRadiance(T2, um) - planckRadiance(T1, um))
      const R = r1.y[i] - e * planckRadiance(T1, um)
      emissivity[i] = e; sky[i] = R
      lst[i] = e > 0.5 && e <= 1.05 && yObs[i] > R ? brightnessTemperature((yObs[i] - R) / e, um) : NaN
    }
    return { emissivity, sky, lst, runs: 2 }
  }

  // ---- 备选：B 空间着色有限差分（线性模型 Gauss–Newton）----
  const JB = Array.from({ length: m }, () => new Map())   // ∂L_i / ∂B_u（B 在该观测行的波长上）
  const groupsByColor = new Map()
  units.forEach((unit, u) => { const key = `${unit.type}:${color[u]}`; if (!groupsByColor.has(key)) groupsByColor.set(key, []); groupsByColor.get(key).push(u) })
  const completeJacobianBudget = runs + groupsByColor.size * observations.length <= maxRuns
  if (!completeJacobianBudget) warnings.push(`热红外达到正向运行上限 ${maxRuns}，预算不足以完成雅可比；保留背景状态，后验与足迹不可用`)
  // 雅可比组运行失败的单元：导数缺失（按 0 处理，状态只受先验约束），在 qa、stop、后验与足迹元数据里标注，不静默。
  const failedUnits = new Set()
  for (const [key, members] of completeJacobianBudget ? groupsByColor : []) {
    const Tp = Float64Array.from(T)
    for (const u of members) Tp[u] += FD_KELVIN
    const r = await forward(Tp, `b-fd-${key.replace(':', '')}`)
    if (!r.ok) {
      if (r.aborted) throw new Error('已停止')
      for (const u of members) failedUnits.add(u)
      warnings.push(`热红外雅可比组 ${key} 运行失败（${r.reason}）：${members.length} 个单元导数缺失（按 0 处理，只受先验约束，qa 标 jacobian-failed）`)
      continue
    }
    const owner = new Map()
    for (const u of members) influences.forEach((inf, s) => { for (const k of inf[u]) owner.set(`${s}:${k}`, u) })
    rowRef.forEach((ref, i) => {
      const u = owner.get(`${ref.s}:${ref.k}`)
      if (u === undefined) return
      const dB = planckRadiance(Tp[u], ref.um) - planckRadiance(T[u], ref.um)
      const d = (r.y[i] - base.y[i]) / dB
      if (d !== 0 && Number.isFinite(d)) JB[i].set(u, d)
    })
  }
  // 线性模型：L(T) = L0 + Σ_u JB_iu (B(T_u) − B(T0_u))。
  const T0 = Float64Array.from(T)
  // 按相对基准的普朗克辐亮度变化线性预测观测。
  const predict = (Tx) => Float64Array.from(base.y, (L0, i) => {
    let v = L0
    for (const [u, d] of JB[i]) v += d * (planckRadiance(Tx[u], rowRef[i].um) - planckRadiance(T0[u], rowRef[i].um))
    return v
  })
  // 用普朗克导数将辐亮度空间雅可比转到温度空间。
  const jacobianT = (Tx) => JB.map((row, i) => {
    const out = new Map()
    for (const [u, d] of row) {
      const um = rowRef[i].um
      out.set(u, d * (planckRadiance(Tx[u] + 0.05, um) - planckRadiance(Tx[u] - 0.05, um)) / 0.1)
    }
    return out
  })
  // 逐项裁剪到允许的温度区间。
  const clamp = (Tx) => Float64Array.from(Tx, (v) => Math.max(TEMPERATURE_BOUNDS.min, Math.min(TEMPERATURE_BOUNDS.max, v)))
  let y = base.y, cost = costOf(T, y)
  const background = { cost, y: Float64Array.from(y) }
  log(`背景：χ²/m = ${(cost.observation / m).toFixed(2)}（m = ${m}），雅可比用 ${runs} 次运行`)
  // Gauss–Newton（线性模型上，不需要引擎）。
  let iterations = 0, stop = completeJacobianBudget ? 'max-iterations' : 'max-runs'
  for (; completeJacobianBudget && iterations < 20; iterations += 1) {
    const J = jacobianT(T)
    const H = normalMatrix(J, w, n)
    addPriorInverse(prior, H)
    const g = priorInverseApply(prior, Float64Array.from(T, (v, u) => v - mean[u]))
    J.forEach((row, i) => { const r = w[i] * (y[i] - yObs[i]); for (const [u, d] of row) g[u] += d * r })
    const delta = choleskySolve(cholesky(H.map((row, a) => Float64Array.from(row, (v, b) => (a === b ? v + 1e-12 : v)))), Float64Array.from(g, (v) => -v))
    let stepScale = 1, accepted = null
    for (let tries = 0; tries < 8; tries += 1, stepScale /= 2) {
      const next = clamp(Float64Array.from(T, (v, u) => v + stepScale * delta[u]))
      const nextY = predict(next), nextCost = costOf(next, nextY)
      if (Number.isFinite(nextCost.total) && nextCost.total <= cost.total) { accepted = { next, nextY, nextCost }; break }
    }
    if (!accepted) {
      stop = 'line-search-failed'
      warnings.push(`热红外第 ${iterations + 1} 步线搜索未找到可接受的下降步，保留上一状态`)
      break
    }
    const { next, nextY, nextCost } = accepted
    const maxStep = Math.max(...next.map((v, u) => Math.abs(v - T[u])))
    T = next; y = nextY; cost = nextCost
    if (maxStep < 1e-3) { stop = 'converged'; break }
  }
  // 雅可比不完整时不报 converged（线性模型上的收敛不代表缺导数单元得到观测约束）。
  if (failedUnits.size && stop === 'converged') stop = 'converged-incomplete-jacobian'
  if (failedUnits.size) warnings.push(`热红外雅可比不完整：${failedUnits.size} 个单元导数缺失，后验与足迹标为不完整`)
  // 后验与核对运行。
  let P = null
  if (completeJacobianBudget) {
    const J = jacobianT(T)
    const H = normalMatrix(J, w, n)
    addPriorInverse(prior, H)
    try { const L = cholesky(H); P = Array.from({ length: n }, (_, j) => choleskySolve(L, Float64Array.from({ length: n }, (_, i) => (i === j ? 1 : 0)))) } catch (error) { warnings.push(`热红外后验不可用：${error.message}`) }
  }
  const check = completeJacobianBudget ? await forward(T, 'b-check') : null
  let linearity = null
  if (check?.ok) {
    let s = 0
    for (let i = 0; i < m; i += 1) s += (brightnessTemperature(check.y[i], rowRef[i].um) - brightnessTemperature(y[i], rowRef[i].um)) ** 2
    linearity = Math.sqrt(s / m)
    if (linearity > 0.05) warnings.push(`热红外线性模型与引擎核对差 ${linearity.toFixed(3)} K（RMS）> 0.05 K`)
    y = check.y; cost = costOf(T, y)
  } else if (check) warnings.push(`热红外${check.budget ? '未进行核对' : '核对运行失败'}（${check.reason}），χ² 为线性模型预测值`)
  const estimates = estimatesFrom(T, P, (u) => [
    ...(stop !== 'converged' && stop !== 'converged-incomplete-jacobian' ? ['not-converged'] : []), ...(failedUnits.has(u) ? ['jacobian-failed'] : [])])
  log(`阶段 B 结束（${stop}）：${runs} 次引擎运行，χ²/m ${chi2(background.y).toFixed(2)} → ${chi2(y).toFixed(2)}，线性核对 ${linearity === null ? '—' : `${linearity.toFixed(3)} K`}`)
  const surface = options.surfaceProducts ? await surfaceTemperatureEmissivity() : null
  // posteriorAvailable 只在雅可比完整时为 true；不完整时 sd 仍按缺导数（= 0）的 Hessian 计算，仅供参考。
  return { stage: 'B-lsct', method: 'fd', stop, components, temperatureMode: canopyOnly ? 'canopy' : 'four', posteriorAvailable: Boolean(P) && !failedUnits.size,
    failedUnits: failedUnits.size, runs,
    iterations, units, estimates, T, unitIndex, observations, rowRef, yObs, yAnalysis: y, yBackground: background.y,
    chi2PerObservation: { background: chi2(background.y), analysis: chi2(y) }, linearityRmsK: linearity, coloring: { colors },
    columns: columnsOf(T), warnings, surface,
    footprint: completeJacobianBudget ? { JB, base: base.y, T0, incompleteColumns: [...failedUnits].sort((a, b) => a - b).map((u) => units[u].key) } : null }
}

// 作用：V3 足迹产品（设计第 5 节 V3）。B 空间雅可比就是“观测像元 ← (单元, 组分)”的热红外权重：
//   L_o = L0_o + Σ_(u,c) W_o,uc · (B(T_uc) − B(T0_uc))，W 为辐亮度对组分 Planck 辐亮度的导数（无量纲，含发射率、
//   可见比例、冠层内多次散射与 PSF）。按观测景写压缩稀疏行（每景一组文件）：
//   footprint/<观测>.json（元数据：行 = 观测像元号、波段；列 = 单元键与组分）+ <观测>.bin（float64 小端：indptr、col、value 依次），
//   另写 L0（背景辐亮度）与 T0（背景组分温度），任何外部工具可以直接用它做线性组分温度反演或同化。
//   雅可比组运行失败时这些列的权重缺失（不是 0 影响）：json 写 complete: false 与 incompleteColumns（单元键）。
export function writeFootprint(thermal, { outputDir }) {
  if (!thermal.footprint) return []
  const { JB, base, T0, incompleteColumns = [] } = thermal.footprint
  const files = []
  const dir = join(outputDir, 'footprint')
  mkdirSync(dir, { recursive: true })
  thermal.observations.forEach((o, s) => {
    const rows = []
    thermal.rowRef.forEach((ref, i) => { if (ref.s === s) rows.push(i) })
    if (!rows.length) return
    const indptr = [0], cols = [], values = []
    for (const i of rows) {
      for (const [u, d] of [...JB[i].entries()].sort((a, b) => a[0] - b[0])) { cols.push(u); values.push(d) }
      indptr.push(cols.length)
    }
    const buffer = Buffer.alloc(8 * (indptr.length + cols.length + values.length))
    let at = 0
    for (const v of [...indptr, ...cols, ...values]) { buffer.writeDoubleLE(v, at); at += 8 }
    const safe = String(o.obs.name).replace(/[^\w.-]+/g, '_')
    writeFileSync(join(dir, `${safe}.bin`), buffer)
    writeFileSync(join(dir, `${safe}.json`), JSON.stringify({
      kind: 'stream-voxel-footprint', schemaVersion: 1, observation: o.obs.name, dataFile: `${safe}.bin`, dataType: 'float64-little-endian',
      layout: ['indptr (rows + 1)', 'column index (nnz)', 'weight dL/dB (nnz)'], rowCount: rows.length, nnz: cols.length,
      rows: rows.map((i) => ({ pixel: o.op.rows[thermal.rowRef[i].k].obsPixel, band: o.thermal[thermal.rowRef[i].tb].nm, L0: base[i] })),
      columns: thermal.units.map((unit, u) => ({ unit: unit.key.slice(unit.type.length + 1), component: unit.type, T0: T0[u] })),
      observationGrid: { width: o.obs.width, height: o.obs.height, pixelSize: o.obs.pixelSize, origin: o.obs.origin },
      complete: !incompleteColumns.length, ...(incompleteColumns.length ? { incompleteColumns } : {}),
      note: 'L_o = L0_o + Σ W_o,c · (B(T_c) − B(T0_c))；B 为该行波长的 Planck 辐亮度（W m⁻² sr⁻¹ µm⁻¹）。由 VoxelRT 着色有限差分求得（辐亮度对 B 严格线性，等价于逐像元足迹）；几何、LAI、叶片参数改变后须重算'
    }), 'utf8')
    files.push(join(dir, `${safe}.bin`), join(dir, `${safe}.json`))
  })
  return files
}

// 作用：热红外产品：pixel/component_temperature.tif（CSM 网格 8 波段：四组分温度与各自 1σ）、热红外残差（亮温 K）、
//   voxel/leaf_temperature.bin（逐体元阳/阴叶片温度，与 lad.bin 同一体元集合）。返回文件清单。
export function writeThermalProducts(thermal, stageA, { csm, outputDir }) {
  const files = []
  const { width, height, resolution, geoTransform, epsg } = csm.grid
  const valid = csm.padded || { width, height }
  const n = width * height
  const components = thermal.components ?? COMPONENTS
  const canopyOnly = thermal.temperatureMode === 'canopy'
  const bands = components.flatMap(() => [new Float32Array(n).fill(NaN), new Float32Array(n).fill(NaN)])
  for (let i = 0; i < n; i += 1) {
    const lu = stageA.laiOfCsm[i], su = stageA.soilOfCsm[i]
    components.forEach((component, c) => {
      const bu = component.startsWith('leaf') ? lu : su
      if (bu < 0) return
      const u = thermal.unitIndex.get(`${component}:${bu}`)
      if (u === undefined) return
      bands[2 * c][i] = thermal.estimates[u].value
      bands[2 * c + 1][i] = thermal.estimates[u].sd
    })
  }
  // 只保留有效窗口内的温度产品，去掉场景补边。
  const crop = (array) => {
    if (valid.width === width && valid.height === height) return array
    const out = new Float32Array(valid.width * valid.height)
    for (let r = 0; r < valid.height; r += 1) out.set(array.subarray(r * width, r * width + valid.width), r * valid.width)
    return out
  }
  const gt = geoTransform || [0, resolution, 0, 0, 0, -resolution]
  const path = join(outputDir, 'pixel', canopyOnly ? 'canopy_temperature.tif' : 'component_temperature.tif')
  writeFloatTiff(path, { width: valid.width, height: valid.height, bands: bands.map(crop), geoTransform: gt, epsg, noData: -9999,
    description: components.flatMap((c) => [`${c} K`, `${c} 1-sigma K`]).join(', ') })
  files.push(path)
  thermal.observations.forEach((o, s) => {
    const W = o.obs.width, H = o.obs.height
    const residual = o.thermal.map(() => new Float32Array(W * H).fill(NaN))
    thermal.rowRef.forEach((ref, i) => {
      if (ref.s !== s) return
      residual[ref.tb][o.op.rows[ref.k].obsPixel] = brightnessTemperature(thermal.yObs[i], ref.um) - brightnessTemperature(thermal.yAnalysis[i], ref.um)
    })
    const obsGt = geoTransform ? [geoTransform[0] + o.obs.origin[0], o.obs.pixelSize, 0, geoTransform[3] - o.obs.origin[1], 0, -o.obs.pixelSize]
      : [o.obs.origin[0], o.obs.pixelSize, 0, -o.obs.origin[1], 0, -o.obs.pixelSize]
    const out = join(outputDir, 'residuals', `${String(o.obs.name).replace(/[^\w.-]+/g, '_')}_thermal_residual_K.tif`)
    writeFloatTiff(out, { width: W, height: H, bands: residual, geoTransform: obsGt, epsg, noData: -9999 })
    files.push(out)
  })
  // 逐体元叶片温度（与 voxel/lad.bin 同一体元集合与顺序：x 下标（北）、z 下标（东）、y 下标、阳叶温度 K、阴叶温度 K）。
  const { grid, geometry } = stageA
  const cols = stageA.current?.columns
  const comp = thermal.columns.componentTemperatures
  // 不把同一有效冠温包装成两个独立估计；没有等价 LAD 导出的剖面也略过配套体元温度。
  if (cols && comp && !canopyOnly && stageA.profile?.type !== 'beta') {
    const v = grid.voxel
    const records = []
    for (let r = 0; r < grid.nz; r += 1) for (let c = 0; c < grid.nx; c += 1) {
      const k = r * grid.nx + c
      if (!(cols.lai[k] > 0)) continue
      const top = geometry.height[k], base = geometry.base[k]
      if (!(top > base)) continue
      for (let yi = Math.floor(base / v); yi * v < top; yi += 1) {
        const overlap = Math.max(0, Math.min((yi + 1) * v, top) - Math.max(yi * v, base))
        if (overlap > 0) records.push(c, grid.nz - 1 - r, yi, comp.leafSunlit[k], comp.leafShaded[k])
      }
    }
    const data = Buffer.alloc(records.length * 4)
    records.forEach((value, i) => data.writeFloatLE(value, 4 * i))
    const dir = join(outputDir, 'voxel')
    mkdirSync(dir, { recursive: true })
    writeFileSync(join(dir, 'leaf_temperature.bin'), data)
    writeFileSync(join(dir, 'leaf_temperature.json'), JSON.stringify({ kind: 'stream-voxel-leaf-temperature', schemaVersion: 1,
      dataFile: 'leaf_temperature.bin', dataType: 'float32-little-endian', recordFloats: 5,
      fields: ['xIndex (north)', 'zIndex (east)', 'yIndex (up)', 'sunlit leaf K', 'shaded leaf K'], voxelSize: v, voxels: records.length / 5,
      note: '对象/斑块的阳/阴叶片温度展开到其冠层体元（VoxelRT 组分温度口径），不是逐体元能量平衡解' }, null, 1), 'utf8')
    files.push(join(dir, 'leaf_temperature.bin'), join(dir, 'leaf_temperature.json'))
  }
  return files
}
