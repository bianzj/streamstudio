// ==========================================================================
// 文件：server/scene-retrieval/eb.mjs
// 功能：三维场景驱动多尺度反演——阶段 B-EB（热红外 + 能量平衡，备选）：以 VoxelEB 为正向模型，用过境时刻的热红外影像
//   反演每个土壤斑块的表层含水量（VoxelEB 用于土壤阻抗、热性质、发射率与 BSM 光谱）、强迫扰动（气温偏移 ΔTa、风速倍率）
//   与植被 Vcmax 倍率（全场同一叶片材质）。几何、LAI、Cab 取阶段 A 的分析场。
// 方法：状态 = [土壤斑块 ln θ …, ΔTa（K）, ln 风速倍率, ln Vcmax 倍率]；先验：土壤取阶段 A 的估计与 σ（对角近似，σ 下限 0.1），
//   没有阶段 A 土壤时取背景土壤；ΔTa ~ N(0, 1.5²)，ln 风速 ~ N(0, 0.3²)，ln Vcmax ~ N(0, ln2²)。
//   雅可比：外部有限差分（每次从头运行 spin-up 节点到过境节点），土壤斑块着色同时扰动；步长取得比 VoxelEB 收敛容差引起的
//   停止误差大得多（ln θ 0.15、ΔTa 1 K、ln 0.2）。默认土壤优先使用引擎内热启动切线，每景每色无有效切线时再外差；
//   全局参数始终外差。LM + Laplace 后验（只用最终状态的雅可比）。观测与模拟在辐亮度空间比较。
//   推荐（缺省，method = 'surrogate'）：可微神经代理（surrogate.mjs）——特征含可见土壤含水量、覆盖度与全局状态（ΔTa、ln 风速、
//   ln Vcmax），代理 MAP + 引擎校正（信赖域），代理雅可比经一次引擎扰动核对；核对不过时最终状态改用上面的混合雅可比求后验；
//   代理不可用时回退到混合雅可比 LM（method = 'fd' 直接用它）。
// 强迫扰动通过改写气象文件副本实现（列：t Ta ea p u Rin Rli，models/engine/shared/io/fileio.cpp）。
// ==========================================================================
import { readFileSync, writeFileSync } from 'node:fs'
import { basename, dirname, join } from 'node:path'
import { LSCT_DEFAULTS, brightnessTemperature, planckRadiance } from '../../src/renderer/src/param-defaults.js'
import { noDataMatcher, readFloatTiff, writeFloatTiff } from '../float-tiff.mjs'
import { aggregationOperator, colorUnits, engineBandMapping, isThermalBandNm, unitInfluence } from './observation.mjs'
import { defaultResolveAsset, removeQuietly, runVoxelForward } from './engine.mjs'
import { cholesky, choleskySolve } from './retrieval.mjs'
import { SOIL_MOISTURE_BOUNDS, soilRetrievalInputs } from './retrieval.mjs'
import { buildSupports, surrogateRetrieval } from './surrogate.mjs'

const STEPS = { soil: 0.15, airTemperature: 1, wind: 0.2, vcmax: 0.2 }
const PRIOR_SD = { airTemperature: 1.5, wind: 0.3, vcmax: Math.log(2) }

// 作用：读气象文件（首行为行数，之后每行 t Ta ea p u Rin Rli）。
export function readMeteo(path) {
  const lines = readFileSync(path, 'utf8').replace(/^\uFEFF/, '').split(/\r?\n/)
  const rows = lines.slice(1).map((line) => line.trim()).filter(Boolean).map((line) => line.split(/\s+/).map(Number))
  // 引擎气象格式是纯数字 7 列（t Ta ea p u Rin Rli）；有非数字或列数不足时直接报错，不写出 NaN 的气象副本。
  const bad = rows.findIndex((r) => r.length < 7 || r.slice(0, 7).some((v) => !Number.isFinite(v)))
  if (bad >= 0) throw new Error(`气象文件第 ${bad + 2} 行不是 7 列数字（t Ta ea p u Rin Rli）：${path}`)
  return { header: lines[0].trim(), rows }
}
// 将气温偏移和风速倍率施加到气象记录并写出试探文件。
export function writeMeteo(path, meteo, { airTemperature = 0, windScale = 1 }) {
  const out = [String(meteo.rows.length), ...meteo.rows.map((r) => {
    const row = [...r]
    row[1] = +(row[1] + airTemperature).toFixed(4)
    row[4] = +(Math.max(0.1, row[4] * windScale)).toFixed(4)
    return row.join('   ')
  })]
  writeFileSync(path, `${out.join('\n')}\n`, 'utf8')
}

// options：{ csm, stageA, observations, baseProject, baseDir, outputDir, vegetation, eb：{ node（过境节点，气象行号，1 起）,
//   spinupNodes（缺省 4）, forcing（缺省 true）, vcmax（缺省 true）, maxIterations（缺省 5）}, backend, engine, signal, log,
//   timeoutMs, resolveAsset, keepRuns, maxRuns（可选的正向运行上限；也可用 eb.maxRuns） }
export async function runEbRetrieval(options) {
  const log = options.log || (() => {})
  const warnings = []
  const { csm, stageA, outputDir, baseProject } = options
  const eb = options.eb || {}
  const runLimit = options.maxRuns ?? eb.maxRuns
  const maxRuns = runLimit == null ? Infinity : Number(runLimit)
  if (runLimit != null && (!Number.isSafeInteger(maxRuns) || maxRuns < 1)) throw new Error('eb.maxRuns 必须为正整数')
  const { grid, geometry, voxel } = stageA
  const fine = { width: grid.nz, height: grid.nx, pixel: voxel }
  const resolveAsset = options.resolveAsset || defaultResolveAsset
  const meteoCfg = baseProject.configuration.meteo || {}
  if (!meteoCfg.path || meteoCfg.path === 'defined/meteo.txt') throw new Error('基础工程没有气象文件（VoxelEB 能量平衡需要逐节点气象）')
  const meteoPath = resolveAsset(meteoCfg.path, options.baseDir)
  const meteo = readMeteo(meteoPath)
  const node = Math.round(Number(eb.node) || Number(meteoCfg.end) || meteo.rows.length)
  if (!(node >= 1 && node <= meteo.rows.length)) throw new Error(`过境节点 ${node} 不在气象文件 1–${meteo.rows.length} 行内`)
  const start = Math.max(1, node - Math.max(0, Math.round(Number(eb.spinupNodes ?? 4))))
  const observations = []
  for (const obs of options.observations || []) {
    const thermal = obs.bands.map((nm, b) => ({ nm, b })).filter((x) => isThermalBandNm(x.nm))
    if (thermal.length) {
      const bands = thermal.map(({ nm }) => nm)
      observations.push({ obs, thermal, bands, bandIndex: engineBandMapping(bands), op: aggregationOperator(obs, fine) })
    }
  }
  if (!observations.length) throw new Error('没有热红外观测')

  // 状态。
  const units = []
  const soilUnitOfBase = new Map()
  stageA.units.forEach((unit, bu) => {
    if (unit.type !== 'soil') return
    soilUnitOfBase.set(bu, units.length)
    const e = stageA.estimates?.[bu]
    units.push({ type: 'soil', key: unit.key, baseUnit: bu, label: unit.label, prior: e ? e.lnValue : Math.log(unit.prior || 0.25),
      priorSd: Math.max(0.1, e && Number.isFinite(e.lnSd) ? e.lnSd : 0.5) })
  })
  if (!units.length) warnings.push('阶段 A 没有土壤单元（背景土壤不是 BSM 或关闭了土壤）：能量平衡阶段只反演强迫与 Vcmax')
  if (eb.forcing !== false) {
    units.push({ type: 'airTemperature', key: 'forcing.airTemperatureOffset', label: '气温偏移 ΔTa（K）', prior: 0, priorSd: PRIOR_SD.airTemperature, linear: true })
    units.push({ type: 'wind', key: 'forcing.windScale', label: '风速倍率', prior: 0, priorSd: PRIOR_SD.wind })
  }
  const materials = baseProject.configuration.materials || []
  const named = options.vegetation?.materialName ? materials.find((m) => m.name === options.vegetation.materialName) : null
  if (options.vegetation?.materialName && !named) warnings.push(`植被材质 ${options.vegetation.materialName} 不在基础工程材质表里，改用第一个植被材质`)
  const vegMaterial = (named || materials.find((m) => m.type === 'Vegetation' && !m.energyModel))?.name
  const vcmaxMaterial = materials.find((m) => m.name === vegMaterial)
  // 只有材质确实有可缩放的 Vcmax 时才加入该状态，否则它不影响正演，只会显示“先验主导”而看不出原因。
  if (eb.vcmax !== false) {
    if (vegMaterial && Number(vcmaxMaterial?.params?.Vcmax) > 0) units.push({ type: 'vcmax', key: `material.${vegMaterial}.Vcmax`, label: `Vcmax 倍率（${vegMaterial}）`, prior: 0, priorSd: PRIOR_SD.vcmax })
    else warnings.push(`植被材质${vegMaterial ? ` ${vegMaterial}` : ''}没有可缩放的 Vcmax，能量平衡阶段不反演 Vcmax`)
  }
  const n = units.length
  const { soilMax: soilSat, supplied: soilInput } = soilRetrievalInputs(options)
  // 按状态类型返回可行区间，土壤水分使用对数坐标。
  const bounds = (u) => ({ soil: [Math.log(SOIL_MOISTURE_BOUNDS.min), Math.log(soilSat)], airTemperature: [-8, 8], wind: [Math.log(0.25), Math.log(4)],
    vcmax: [Math.log(0.1), Math.log(10)] })[units[u].type]
  // 将每个试探变量投影回各自的可行区间。
  const clamp = (x) => Float64Array.from(x, (v, u) => Math.max(bounds(u)[0], Math.min(bounds(u)[1], v)))
  log(`阶段 B-EB（VoxelEB 能量平衡）：节点 ${start}–${node}（过境 ${node}），状态 ${n}（土壤 ${soilUnitOfBase.size}${eb.forcing !== false ? '，ΔTa，风速' : ''}${units.some((x) => x.type === 'vcmax') ? '，Vcmax' : ''}）`)

  // 观测（辐亮度）。
  const yObs = [], sigma = [], rowRef = []
  const rowsByScene = observations.map(() => [])
  observations.forEach((o, s) => {
    const npx = o.obs.width * o.obs.height
    o.thermal.forEach(({ nm, b }, tb) => {
      const um = nm / 1000
      const sigmaK = o.obs.sigma[b] > 0 ? o.obs.sigma[b] : LSCT_DEFAULTS.sigmaBrightnessK
      o.op.rows.forEach((row, k) => {
        const t = o.obs.values[b * npx + row.obsPixel]
        if (!(t > 150 && t < 400)) return
        rowsByScene[s].push(rowRef.length)
        yObs.push(planckRadiance(t, um)); sigma.push(sigmaK * (planckRadiance(t + 0.05, um) - planckRadiance(t - 0.05, um)) / 0.1); rowRef.push({ s, tb, k, um })
      })
    })
  })
  if (!yObs.length) throw new Error('热红外观测全部无效')
  const m = yObs.length
  const w = sigma.map((x) => 1 / (x * x))

  const soilOfColumn = Int32Array.from(geometry.csmIndex, (i) => stageA.soilOfCsm[i])
  let runs = 0
  // 差分可只运行一景及求差分所需的观测行；仍从相同的 spin-up 节点开始。
  // sensitivity 为可选的引擎切线组，sens[s][name] 是与正向影像同布局的 dBT/d ln θ 影像。
  const forward = async (x, tag, sensitivity = null, scene = null, selectedRows = null) => {
    const scenes = scene === null ? observations.map((_, s) => s).filter((s) => rowsByScene[s].length) : [scene]
    if (options.signal?.aborted) return { ok: false, aborted: true, reason: '已停止' }
    if (runs + scenes.length > maxRuns) return { ok: false, budget: true, reason: `达到正向运行上限 ${maxRuns}` }
    const N = grid.nx * grid.nz
    const soilMoisture = new Float32Array(N).fill(soilInput)
    for (let k = 0; k < N; k += 1) {
      const u = soilUnitOfBase.get(soilOfColumn[k])
      if (u !== undefined) soilMoisture[k] = Math.exp(x[u])
    }
    // 按状态类型查值，未参与反演的参数使用给定缺省值。
    const value = (type, fallback) => { const u = units.findIndex((x) => x.type === type); return u >= 0 ? x[u] : fallback }
    const airTemperature = value('airTemperature', 0), windScale = Math.exp(value('wind', 0)), vcmaxScale = Math.exp(value('vcmax', 0))
    const sim = new Float64Array(selectedRows?.length ?? m).fill(NaN)
    const sens = [], images = []
    for (const s of scenes) {
      if (options.signal?.aborted) return { ok: false, aborted: true, reason: '已停止' }
      const o = observations[s]
      runs += 1
      const r = await runVoxelForward({ engine: options.engine, baseProject, baseDir: options.baseDir, csm, grid, geometry,
        columns: { ...stageA.current.columns, soilMoisture }, dir: join(outputDir, 'runs', `${tag}-s${s}`), mode: 'eVoxelEB', pick: 'last',
        sensor: { bands: o.bands, vza: o.obs.view.vza, vaa: o.obs.view.vaa, pixel: voxel },
        control: {}, vegetation: options.vegetation || {}, backend: options.backend, signal: options.signal, timeoutMs: options.timeoutMs,
        threads: options.threads,
        maxDeviceRetries: Number.isFinite(maxRuns) ? 0 : undefined,
        resolveAsset: options.resolveAsset, profile: options.profile,
        // 为本次试探替换气象输入并更新能量参数。
        mutateProject: (project, dir) => {
          const file = join(dir, 'meteo.txt').replaceAll('\\', '/')
          writeMeteo(file, meteo, { airTemperature, windScale })
          Object.assign(project.configuration.meteo, { path: file, start, end: node })
          for (const material of project.configuration.materials || []) {
            if (material.name === vegMaterial && material.params && Number(material.params.Vcmax) > 0) material.params.Vcmax = Number(material.params.Vcmax) * vcmaxScale
          }
          project.configuration.sensor.energyProcess = false
          project.configuration.sensor.radiationProcess = false
          if (sensitivity?.length) {
            project.configuration.control.voxelSensitivity = { iterations: 24, step: 0.05, groups: sensitivity.map((g) => {
              const group = { name: g.name, parameter: g.parameter, step: g.step }
              if (g.maskColumns) {
                const file = join(dir, 'rasters', `mask_${g.name}.tif`).replaceAll('\\', '/')
                writeFloatTiff(file, { width: grid.nx, height: grid.nz, bands: [Float32Array.from(g.maskColumns)] })
                group.mask = { file }
              }
              return group
            }) }
          } else delete project.configuration.control.voxelSensitivity
        } })
      if (!r.ok) return { ok: false, reason: r.reason, aborted: r.aborted }
      for (const warning of r.warnings || []) if (!warnings.includes(warning)) warnings.push(warning)
      if (sensitivity?.length) {
        images[s] = r.image
        sens[s] = {}
        const stem = basename(r.tiff), dir = join(dirname(r.tiff), 'sensitivity')
        let records = []
        try { records = JSON.parse(readFileSync(join(dir, 'index.json'), 'utf8')).groups || [] } catch { /* 引擎索引写失败不意味着影像无效 */ }
        for (const g of sensitivity) {
          const record = Array.isArray(records) && records.find((item) => item?.name === g.name)
          if (record && record.status !== 'ok') continue
          try { sens[s][g.name] = readFloatTiff(join(dir, `${g.name}_${stem}`)) } catch { /* 剩余缺失组由雅可比按景外差 */ }
        }
      }
      const npx = r.image.width * r.image.height
      const isNoData = noDataMatcher(r.image.noData, r.image.data)
      ;(selectedRows || rowsByScene[s]).forEach((i, j) => {
        const ref = rowRef[i], row = o.op.rows[ref.k], offset = o.bandIndex[ref.tb] * npx
        let sum = 0, ws = 0
        for (let q = 0; q < row.fine.length; q += 1) {
          const bt = r.image.data[offset + row.fine[q]]
          if (Number.isFinite(bt) && bt > 100 && !isNoData(bt)) { sum += planckRadiance(bt, ref.um) * row.weight[q]; ws += row.weight[q] }
        }
        sim[selectedRows ? j : i] = ws > 0.5 ? sum / ws : NaN
      })
      if (!options.keepRuns) removeQuietly(r.dir)
    }
    if (sim.some((v) => !Number.isFinite(v))) return { ok: false, reason: '模拟热红外观测有无效值' }
    return { ok: true, y: sim, images, sens }
  }

  // 着色（只对土壤斑块；全局参数各自一次运行）。
  const fineCsm = new Int32Array(fine.width * fine.height)
  for (let i = 0; i < fine.height; i += 1) for (let j = 0; j < fine.width; j += 1) {
    const R = Math.min(csm.grid.height - 1, Math.floor(((i + 0.5) * voxel) / csm.grid.resolution))
    const C = Math.min(csm.grid.width - 1, Math.floor(((j + 0.5) * voxel) / csm.grid.resolution))
    fineCsm[i * fine.width + j] = R * csm.grid.width + C
  }
  const soilOfFine = Int32Array.from(fineCsm, (i) => stageA.soilOfCsm[i])
  // 能量平衡里土壤水的影响还经过近地层空气（显热、长波），范围比纯辐射大：膨胀距离再加 2 m。
  const dilate = (stageA.coloring?.dilate ?? 2 * voxel) + 2
  const influences = observations.map((o) => unitInfluence(o.op, fine, soilOfFine, stageA.units.length, dilate))
  const soilIdx = units.map((x, u) => (x.type === 'soil' ? u : -1)).filter((u) => u >= 0)
  const soilColor = soilIdx.length ? colorUnits(soilIdx.length, influences.map((inf) => soilIdx.map((u) => inf[units[u].baseUnit]))) : { color: [], colors: 0 }
  const colorOf = new Map(soilIdx.map((u, k) => [u, soilColor.color[k]]))
  // 雅可比来源（eb.jacobian）：hybrid（缺省）= 土壤斑块用引擎内热启动切线（同一次运行顺带算出），全局参数用外部有限差分；
  //   external = 全部外部有限差分。全局参数不用引擎切线：引擎冻结稳定度（1/L、w*），气温、Vcmax 偏 10–40%，风速差一个量级
  //   （2026-12-16 与外部差分对照，docs/release-next-draft.md）。
  // 只用代理（method 缺省 surrogate）时不请求引擎切线，背景运行与普通正演相同。
  const surrogateOnlyMode = !['fd', 'surrogate-fd'].includes(options.method)
  const engineSoil = !surrogateOnlyMode && eb.jacobian !== 'external' && soilIdx.length > 0
  const soilSensGroups = engineSoil ? Array.from({ length: soilColor.colors }, (_, c) => ({ name: `soil${c}`, parameter: 'soilMoisture', step: STEPS.soil,
    maskColumns: Uint8Array.from(soilOfColumn, (bu) => { const u = soilUnitOfBase.get(bu); return u !== undefined && colorOf.get(u) === c ? 1 : 0 }) })) : null
  const jacobianGroups = Array.from({ length: soilColor.colors }, (_, c) => ({ name: `soil${c}`, members: soilIdx.filter((u) => colorOf.get(u) === c), soil: true }))
  units.forEach((unit, u) => { if (unit.type !== 'soil') jacobianGroups.push({ name: unit.key, members: [u], soil: false }) })
  log(`着色：土壤 ${soilColor.colors} 色（${engineSoil ? '优先引擎内切线，缺失或无效时逐景外差' : '外部差分'}）；全局参数 ${n - soilIdx.length} 个`)

  const priorMean = Float64Array.from(units, (x) => x.prior)
  const priorVar = Float64Array.from(units, (x) => x.priorSd ** 2)
  // 分别累计观测失配与先验约束的代价。
  const costOf = (x, y) => {
    let co = 0, cb = 0
    for (let i = 0; i < m; i += 1) co += w[i] * (y[i] - yObs[i]) ** 2
    for (let u = 0; u < n; u += 1) cb += (x[u] - priorMean[u]) ** 2 / priorVar[u]
    return { total: co + cb, observation: co, background: cb }
  }
  // 把切线影像按足迹权重和亮温导数映射到观测行。
  const tangentRow = (o, ref, image, tangent) => {
    const row = o.op.rows[ref.k], offset = o.bandIndex[ref.tb] * image.width * image.height
    const imageNoData = noDataMatcher(image.noData, image.data), tangentNoData = noDataMatcher(tangent.noData, tangent.data)
    let sum = 0, ws = 0
    for (let q = 0; q < row.fine.length; q += 1) {
      const p = offset + row.fine[q], bt = image.data[p], weight = row.weight[q]
      if (!Number.isFinite(bt) || !(bt > 100) || imageNoData(bt) || !(weight > 0)) continue
      const d = tangent.data[p]
      // 与正向聚合使用同一支撑；不能在缺少切线的像元上缩小支撑再归一化。有限的 0 是有效导数。
      if (!Number.isFinite(d) || tangentNoData(d)) return NaN
      sum += weight * d * (planckRadiance(bt + 0.05, ref.um) - planckRadiance(bt - 0.05, ref.um)) / 0.1
      ws += weight
    }
    return ws > 0.5 ? sum / ws : NaN
  }
  // jacobianFailed：本次雅可比里导数不可用的单元（该列取 0、QA 标 jacobian-failed）；每次求雅可比重新统计。
  // 任一列失败时雅可比仍可用于迭代（该方向只靠先验），但标 incomplete，不用它报告后验。
  const sources = new Set()
  let jacobianFailed = new Set()
  const everFailed = new Set()
  // 为每类变量选择差分步长，单独处理土壤水分。
  const fdStep = (u, v) => {
    if (units[u].type !== 'soil') return STEPS[units[u].type]
    // 土壤含水量在引擎里按 0.01 m³ m⁻³ 取 BSM 光谱行：步长至少跨 2 个量化级，否则发射率那部分导数忽有忽无。
    const theta = Math.exp(v)
    return Math.max(STEPS.soil, Math.log((theta + 0.02) / theta))
  }
  // 构造观测雅可比并记录未能求导的变量。
  const jacobian = async (x, run, tag) => {
    jacobianFailed = new Set()
    const J = Array.from({ length: m }, () => new Float64Array(n))
    for (const { name, members, soil } of jacobianGroups) {
      let xp
      for (const [s, o] of observations.entries()) {
        if (options.signal?.aborted) return { stop: 'stopped' }
        const owner = new Map()
        if (soil) for (const u of members) for (const k of influences[s][units[u].baseUnit]) owner.set(k, u)
        // 从同色的扰动变量中找到对该观测负责的状态。
        const unitOf = (i) => soil ? owner.get(rowRef[i].k) : members[0]
        const indices = soil ? rowsByScene[s].filter((i) => unitOf(i) !== undefined) : rowsByScene[s]
        if (!indices.length) continue
        const label = `景 ${s + 1}（${o.obs.name}）组 ${name}`
        if (engineSoil && soil) {
          const image = run.images[s], tangent = run.sens[s]?.[name]
          if (image && tangent && tangent.width === image.width && tangent.height === image.height && tangent.bands === image.bands) {
            const values = indices.map((i) => tangentRow(o, rowRef[i], image, tangent))
            if (values.every(Number.isFinite)) {
              indices.forEach((i, j) => { J[i][unitOf(i)] = values[j] })
              sources.add('engine warm-start tangent')
              continue
            }
          }
          warnings.push(`能量平衡 ${tag} ${label} 的土壤切线缺失或无效，改用外部有限差分`)
        }
        if (!xp) {
          const raw = Float64Array.from(x)
          for (const u of members) { const step = fdStep(u, x[u]); raw[u] += x[u] + step > bounds(u)[1] ? -step : step }
          xp = clamp(raw)
        }
        const r = await forward(xp, `eb-${tag}-fd${members[0]}`, null, s, indices)
        if (r.aborted || r.budget) return { stop: r.aborted ? 'stopped' : 'max-runs', reason: r.reason }
        const values = r.ok ? indices.map((i, j) => { const u = unitOf(i); return (r.y[j] - run.y[i]) / (xp[u] - x[u]) }) : []
        if (!r.ok || !values.every(Number.isFinite)) {
          indices.forEach((i) => { jacobianFailed.add(unitOf(i)); everFailed.add(unitOf(i)) })
          warnings.push(`能量平衡 ${tag} ${label} 外部有限差分失败（${r.reason || '扰动或导数无效'}）；该组导数取 0（只靠先验），雅可比标为不完整`)
          continue
        }
        indices.forEach((i, j) => { J[i][unitOf(i)] = values[j] })
        sources.add('external-fd')
      }
    }
    J.complete = jacobianFailed.size === 0
    return { J }
  }

  let x = clamp(priorMean)
  const base = await forward(x, 'eb-00', soilSensGroups)
  if (!base.ok) throw new Error(`能量平衡背景运行失败：${base.reason}`)
  let y = base.y, cost = costOf(x, y)
  const background = { y: Float64Array.from(y), cost }
  log(`背景：χ²/m = ${(cost.observation / m).toFixed(2)}，${runs} 次运行`)

  // ---- 推荐（缺省）：可微神经代理（代理 MAP + 引擎校正 + 割线校正），只用代理，不跑有限差分 / 引擎切线 ----
  //   method：surrogate（缺省，只用代理）/ surrogate-fd（代理不可用或核对不过时用混合雅可比 LM 精修，备选）/ fd（只用混合雅可比，备选）。
  const method = ['fd', 'surrogate-fd'].includes(options.method) ? options.method : 'surrogate'
  const surrogateOnly = method === 'surrogate'
  const surrogateQa = new Set()
  let surrogateInfo = null, surrogateDone = false, surrogateUsed = false, surrogateStop = null, surrogateJ = null
  let current = base
  if (method !== 'fd' && !options.signal?.aborted) {
    try {
      // 将细网格索引映回 CSM 的列。
      const columnOfFine = (f) => { const i = fineCsm[f]; return i }
      // 把细像元关联到阶段 A 的土壤和叶面积单元。
      const cellOf = (f) => {
        const i = columnOfFine(f), bu = stageA.soilOfCsm[i], lu = stageA.laiOfCsm[i]
        const su = soilUnitOfBase.get(bu)
        return { lu: lu >= 0 ? lu : -1, su: su === undefined ? -1 : su, cu: -1, h: Number(csm.chm[i]) || 0 }
      }
      const scenes = observations.map((o) => ({ nOut: o.thermal.length, supports: buildSupports(o.op, fine, cellOf, dilate) }))
      // 读取已反演的 LAI，没有植被时取零。
      const stageLai = (lu) => (lu >= 0 ? stageA.estimates[lu]?.value ?? 0 : 0)
      const globals = units.map((unit, u) => (unit.type !== 'soil' ? u : -1)).filter((u) => u >= 0)
      const soilDefault = soilInput
      const sur = await surrogateRetrieval({
        n, x0: x, initial: base, m, yObs, w, rowRef: rowRef.map((ref) => ({ s: ref.s, out: ref.tb, k: ref.k })), scenes,
        // 几何与 LAI 在本阶段固定（取阶段 A）：L 只提供覆盖度特征，没有状态下标。
        access: { L: (lu) => [stageLai(lu), -1], T: (su, v) => (su >= 0 ? [Math.exp(v[su]), su] : [soilDefault, -1]), C: () => [0, -1], globals },
        bounds, designSd: Float64Array.from(units, (unit) => Math.min(unit.type === 'airTemperature' ? 2 : 0.6, unit.priorSd)),
        // 计算独立高斯先验对状态的梯度。
        cost: costOf, priorGrad: (v) => Float64Array.from(v, (t, u) => (t - priorMean[u]) / priorVar[u]),
        // 把先验精度累加到正规矩阵对角线。
        priorHessianAdd: (H) => { for (let u = 0; u < n; u += 1) H[u][u] += 1 / priorVar[u] },
        checkStep: Float64Array.from(units, (unit) => (unit.type === 'soil' ? STEPS.soil : unit.type === 'airTemperature' ? 0.5 : 0.1)),
        // 为代理校验的能量正向附加阶段标签；按每次评估所需的观测景数核算剩余运行预算。
        engine: (v, tag) => forward(v, `eb-${tag}`), canRun: (k) => runs + k * observations.length <= maxRuns,
        // 接受试探时同步替换状态、模拟观测和代价。
        onAccept: (v, run, c) => { x = v; y = run.y; cost = c; current = run },
        observationSigma: [...sigma].sort((p, q) => p - q)[Math.floor(sigma.length / 2)],
        config: { trustRegion: 0.3, ...(options.surrogate || {}), required: surrogateOnly }, log, warnings, signal: options.signal, label: '能量平衡代理'
      })
      surrogateInfo = sur.info
      if (sur.info?.lowSkill) surrogateQa.add('surrogate-low-skill')
      if (sur.ok) {
        x = sur.x; y = sur.run.y; cost = sur.cost; current = sur.run; surrogateStop = sur.stop
        if (surrogateOnly || (sur.J.complete && sur.stop !== 'stalled')) {
          surrogateDone = true
          // 代理雅可比（稀疏行）→ 稠密。
          surrogateJ = Array.from({ length: m }, (_, i) => { const row = new Float64Array(n); for (const [u, d] of sur.J[i]) row[u] = d; return row })
          surrogateJ.complete = true
          const checked = sur.info.check?.passed === true
          sources.add(checked ? 'neural-surrogate (autodiff + secant, engine-checked)' : 'neural-surrogate (autodiff + secant, check above limit)')
          if (!checked) {
            surrogateQa.add('surrogate-jacobian-unverified')
            warnings.push(`能量平衡代理雅可比核对 ${sur.info.check?.relativeError == null ? `未完成（${sur.info.check?.reason}）` : `${(100 * sur.info.check.relativeError).toFixed(1)}%，超过上限 ${(100 * sur.info.check.limit).toFixed(0)}%`}：后验仍取代理雅可比，σ/DFS 仅供参考`)
          }
        } else {
          surrogateUsed = true
          const why = sur.stop === 'stalled' ? '代理信赖域塌缩（代理梯度与引擎不符）' : `代理雅可比核对未通过（${sur.info.check?.relativeError == null ? sur.info.check?.reason : `${(100 * sur.info.check.relativeError).toFixed(1)}%`}）`
          log(`能量平衡：${why}，从代理解出发改用混合雅可比 LM 精修并求后验`)
        }
      } else {
        warnings.push(surrogateOnly ? `能量平衡神经代理无法建立（${sur.reason}），输出代理阶段代价最低的状态，不报告后验` : `能量平衡神经代理未采用（${sur.reason}），改用混合雅可比 LM`)
        if (sur.best && sur.best.cost.total < cost.total) { x = sur.best.x; y = sur.best.run.y; cost = sur.best.cost; current = sur.best.run }
        if (sur.aborted) surrogateStop = 'stopped'
        if (surrogateOnly) { surrogateDone = true; surrogateStop = sur.aborted ? 'stopped' : sur.budget ? 'max-runs' : 'surrogate-unavailable' }
      }
    } catch (error) {
      warnings.push(surrogateOnly ? `能量平衡神经代理失败（${error.message}），输出背景场，不报告后验` : `能量平衡神经代理失败（${error.message}），改用混合雅可比 LM`)
      if (surrogateOnly) { surrogateDone = true; surrogateStop = 'surrogate-unavailable' }
    }
  }
  // 代理路径的最终状态若不是用带切线的运行得到的（代理的引擎运行不带 voxelSensitivity），混合雅可比的土壤列会逐景外差。
  let J = surrogateJ, stop = surrogateDone ? surrogateStop : 'max-iterations', jacobianStopReason = null
  if (!surrogateDone && !J && surrogateStop !== 'stopped' && !options.signal?.aborted) {
    const first = await jacobian(x, current, surrogateUsed ? 'refine-00' : '00')
    J = first.J || null
    if (!J) { stop = first.stop; jacobianStopReason = first.reason }
  }
  if (surrogateStop === 'stopped') stop = 'stopped'
  let lambda = 1e-2, rejects = 0
  const maxIterations = Math.max(1, Math.round(Number(eb.maxIterations) || 5))
  // 按雅可比和观测权重构造能量阶段正规矩阵。
  const normal = (Jm) => {
    const H = Array.from({ length: n }, () => new Float64Array(n))
    for (let i = 0; i < m; i += 1) for (let a = 0; a < n; a += 1) { const ja = Jm[i][a]; if (!ja) continue; for (let b = 0; b < n; b += 1) H[a][b] += ja * w[i] * Jm[i][b] }
    for (let a = 0; a < n; a += 1) H[a][a] += 1 / priorVar[a]
    return H
  }
  for (let it = 1; !surrogateDone && J && it <= maxIterations; it += 1) {
    if (options.signal?.aborted) { stop = 'stopped'; break }
    const H = normal(J)
    const g = Float64Array.from(x, (v, u) => (v - priorMean[u]) / priorVar[u])
    for (let i = 0; i < m; i += 1) { const r = w[i] * (y[i] - yObs[i]); for (let u = 0; u < n; u += 1) g[u] += J[i][u] * r }
    let delta
    try { delta = choleskySolve(cholesky(H.map((row, a) => Float64Array.from(row, (v, b) => (a === b ? v * (1 + lambda) : v)))), Float64Array.from(g, (v) => -v)) } catch (error) { warnings.push(`能量平衡法方程求解失败：${error.message}`); stop = 'singular'; break }
    const proposal = clamp(Float64Array.from(x, (v, u) => v + delta[u]))
    const step = Math.max(...proposal.map((v, u) => Math.abs(v - x[u])))
    if (step < 1e-3) { stop = 'converged'; break }
    const trial = await forward(proposal, `eb-${String(it).padStart(2, '0')}`, soilSensGroups)
    if (!trial.ok) {
      if (trial.aborted) { stop = 'stopped'; break }
      if (trial.budget) { stop = 'max-runs'; warnings.push(`能量平衡：${trial.reason}`); break }
      lambda *= 4; warnings.push(`能量平衡第 ${it} 步运行失败（${trial.reason}）`); continue
    }
    const trialCost = costOf(proposal, trial.y)
    const accepted = trialCost.total < cost.total
    log(`能量平衡第 ${it} 步：J = ${trialCost.total.toFixed(1)} ${accepted ? '接受' : '拒绝'}（λ = ${lambda.toExponential(1)}，最大步长 ${step.toFixed(3)}），运行 ${runs} 次`)
    if (accepted) {
      const relative = (cost.total - trialCost.total) / Math.max(cost.total, 1e-12)
      x = proposal; y = trial.y; cost = trialCost; lambda = Math.max(1e-6, lambda / 3); rejects = 0
      // 接受新状态即失效旧雅可比；先在新状态求雅可比（收敛也要，后验用它），求导中断时宁缺后验，也不把旧曲率当作当前曲率。
      J = null
      const nextJ = await jacobian(x, trial, String(it).padStart(2, '0'))
      if (!nextJ.J) { stop = nextJ.stop; jacobianStopReason = nextJ.reason; break }
      J = nextJ.J
      if (relative < 1e-3) { stop = 'converged'; break }
    } else {
      rejects += 1
      if (rejects >= 2 && Math.abs(trialCost.total - cost.total) / Math.max(cost.total, 1e-12) < 5e-3) { stop = 'converged'; break }
      lambda *= 4
    }
  }
  let P = null
  if (!J || J.complete === false) warnings.push(`能量平衡后验不可用：最终状态没有完整雅可比（${!J ? jacobianStopReason || stop : `${jacobianFailed.size} 个单元导数失败`}）`)
  else {
    try { const L = cholesky(normal(J)); P = Array.from({ length: n }, (_, j) => choleskySolve(L, Float64Array.from({ length: n }, (_, i) => (i === j ? 1 : 0)))) } catch (error) { warnings.push(`能量平衡后验不可用：${error.message}`) }
  }
  const estimates = units.map((unit, u) => {
    const sd = P ? Math.sqrt(Math.max(0, P[u][u])) : NaN
    const linear = unit.type === 'airTemperature'
    const dfs = P ? 1 - P[u][u] / priorVar[u] : NaN
    const qa = []
    for (const note of surrogateQa) qa.push(note)
    if (jacobianFailed.has(u) || (!P && everFailed.has(u))) qa.push('jacobian-failed')
    if (!P) qa.push('posterior-unavailable')
    if (stop !== 'converged') qa.push('not-converged')
    if (dfs < 0.2) qa.push('prior-dominated')
    if (x[u] <= bounds(u)[0] + 1e-6 || x[u] >= bounds(u)[1] - 1e-6) qa.push('at-bound')
    return { key: unit.key, type: unit.type, label: unit.label, baseUnit: unit.baseUnit, value: linear ? x[u] : Math.exp(x[u]), lnValue: linear ? null : x[u],
      sd: linear ? sd : null, lnSd: linear ? null : sd, prior: linear ? unit.prior : Math.exp(unit.prior), dfs, qa }
  })
  // 计算观测残差的加权平方和。
  const chi2 = (values) => { let s = 0; for (let i = 0; i < m; i += 1) s += w[i] * (values[i] - yObs[i]) ** 2; return s / m }
  log(`阶段 B-EB 结束（${stop}）：${runs} 次引擎运行，χ²/m ${chi2(background.y).toFixed(2)} → ${chi2(y).toFixed(2)}；${estimates.filter((e) => e.type !== 'soil').map((e) => `${e.label} ${e.value.toFixed(3)}`).join('，')}`)
  const source = surrogateJ ? 'neural-surrogate (autodiff, engine-checked)'
    : sources.has('engine warm-start tangent') && sources.has('external-fd') ? 'hybrid (engine warm-start tangent + external-fd)'
      : [...sources].find((s) => !s.startsWith('neural')) || 'unavailable'
  const jacobianSource = J && J.complete === false ? `${source} (incomplete)` : source
  return { stage: 'B-eb', method: surrogateDone ? 'surrogate' : surrogateUsed ? 'surrogate+fd-refine' : 'fd', surrogate: surrogateInfo, jacobian: jacobianSource, stop, posteriorAvailable: Boolean(P), runs, node, start, units, estimates, x, observations, rowRef, yObs, yAnalysis: y,
    yBackground: background.y, chi2PerObservation: { background: chi2(background.y), analysis: chi2(y) }, soilUnitOfBase, warnings }
}

// 作用：能量平衡阶段产品：pixel/soil_moisture_eb.tif（含水量、ln σ 换算的 1σ）、热红外残差（K）。
export function writeEbProducts(ebResult, stageA, { csm, outputDir }) {
  const files = []
  const { width, height, resolution, geoTransform, epsg } = csm.grid
  const valid = csm.padded || { width, height }
  const theta = new Float32Array(valid.width * valid.height).fill(NaN), sd = new Float32Array(valid.width * valid.height).fill(NaN)
  for (let r = 0; r < valid.height; r += 1) for (let c = 0; c < valid.width; c += 1) {
    const u = ebResult.soilUnitOfBase.get(stageA.soilOfCsm[r * width + c])
    if (u === undefined) continue
    const e = ebResult.estimates[u]
    theta[r * valid.width + c] = e.value; sd[r * valid.width + c] = e.value * e.lnSd
  }
  const gt = geoTransform || [0, resolution, 0, 0, 0, -resolution]
  if (ebResult.soilUnitOfBase.size) {
    const path = join(outputDir, 'pixel', 'soil_moisture_eb.tif')
    writeFloatTiff(path, { width: valid.width, height: valid.height, bands: [theta, sd], geoTransform: gt, epsg, noData: -9999,
      description: 'soil moisture from VoxelEB thermal retrieval (m3/m3), 1-sigma' })
    files.push(path)
  }
  ebResult.observations.forEach((o, s) => {
    const W = o.obs.width, H = o.obs.height
    const residual = o.thermal.map(() => new Float32Array(W * H).fill(NaN))
    ebResult.rowRef.forEach((ref, i) => {
      if (ref.s === s) residual[ref.tb][o.op.rows[ref.k].obsPixel] = brightnessTemperature(ebResult.yObs[i], ref.um) - brightnessTemperature(ebResult.yAnalysis[i], ref.um)
    })
    const obsGt = geoTransform ? [geoTransform[0] + o.obs.origin[0], o.obs.pixelSize, 0, geoTransform[3] - o.obs.origin[1], 0, -o.obs.pixelSize]
      : [o.obs.origin[0], o.obs.pixelSize, 0, -o.obs.origin[1], 0, -o.obs.pixelSize]
    const path = join(outputDir, 'residuals', `${String(o.obs.name).replace(/[^\w.-]+/g, '_')}_thermal_eb_residual_K.tif`)
    writeFloatTiff(path, { width: W, height: H, bands: residual, geoTransform: obsGt, epsg, noData: -9999 })
    files.push(path)
  })
  return files
}
