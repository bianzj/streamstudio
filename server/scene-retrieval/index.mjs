// ==========================================================================
// 文件：server/scene-retrieval/index.mjs
// 功能：三维场景驱动多尺度反演的入口（命令行 tools/scene-retrieval.mjs 与服务端 /api/retrieval/* 共用）：
//   runSceneRetrieval(config)：读 CSM、基础工程与观测 → 阶段 A（光学，VoxelRT）→ 产品；
//   runSceneRetrievalOsse(config)：合成场景（作物地块 / 林分）+ 已知真值 → 合成观测 → 反演 → 与真值比较。
// 配置格式见 docs/scene-retrieval.md。健壮优先：产品写出失败只记警告；反演中途失败时 retrieval.json 里保留最后接受的估计。
// ==========================================================================
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, isAbsolute, join, resolve } from 'node:path'
import { createDefaultProject, normalizeProject } from '../../src/renderer/src/project-schema.js'
import { writeFloatTiff } from '../float-tiff.mjs'
import { loadCsm, padCsmToSquare, syntheticCropCsm, syntheticTreeCsm, writeCsm } from './csm.mjs'
import { defaultResolveAsset, runVoxelForward } from './engine.mjs'
import { loadObservation, normalizeObservation, aggregationOperator, applyAggregation, bandToNm, engineBandMapping, isThermalBandNm, sigmaOf } from './observation.mjs'
import { runThermalRetrieval, thermalPriorOf, writeFootprint, writeThermalProducts } from './thermal.mjs'
import { runTiled, tilingOf } from './tiles.mjs'
import { readMeteo, runEbRetrieval, writeEbProducts, writeMeteo } from './eb.mjs'
import { pixelInitialLai } from './pixel-initial.mjs'
import { brightnessTemperature, planckRadiance, SCENE_FALLBACKS, soilVolumeFraction } from '../../src/renderer/src/param-defaults.js'
import { priorOpticalState, runOpticalRetrieval, writeOpticalProducts } from './retrieval.mjs'
import { buildVoxelProject, columnGeometry, columnGridOf, isVegetationKind, writeColumnRasters } from './voxel-scene.mjs'

export { stopSceneRetrievalEngines } from './engine.mjs'

// 参数恢复判据（标准测试流程，docs/scene-retrieval.md 第 5 节）：只比较预设真值与反演结果。
//   对每个参数：误差 = 估计 − 真值；恢复率 = 1 − |误差| / |先验 − 真值|（1 = 完全恢复，0 = 停在先验，< 0 = 比先验还差）。
//   通过条件按参数类型：relative = 相对误差中位/最大，absolute = 绝对误差中位/最大；可辨识性不足（DFS < 0.2）的全局参数
//   只报告、不计入通过（如风速倍率）。
export const RECOVERY_CRITERIA = Object.freeze({
  lai: { kind: 'relative', median: 0.10, max: 0.25 },
  cab: { kind: 'relative', median: 0.10, max: 0.25 },
  soil: { kind: 'absolute', median: 0.02, max: 0.04, unit: 'm3/m3' },
  leafSunlit: { kind: 'absolute', median: 1.0, max: 2.0, unit: 'K' },
  leafShaded: { kind: 'absolute', median: 1.0, max: 2.0, unit: 'K' },
  leafCanopy: { kind: 'absolute', median: 1.0, max: 2.0, unit: 'K' },
  soilSunlit: { kind: 'absolute', median: 1.0, max: 2.0, unit: 'K' },
  soilShaded: { kind: 'absolute', median: 1.0, max: 2.0, unit: 'K' },
  // 只有热红外：辐射地表温度（逐观测像元）与有效发射率（含几何与多次散射的方向发射率）。
  lst: { kind: 'absolute', median: 0.5, max: 1.5, unit: 'K' },
  emissivity: { kind: 'absolute', median: 0.005, max: 0.01, unit: '' },
  airTemperature: { kind: 'absolute', median: 0.5, max: 0.5, unit: 'K' },
  vcmax: { kind: 'relative', median: 0.10, max: 0.10 },
  wind: { kind: 'relative', median: 0.15, max: 0.15 }
})

// 作用：按参数类型汇总恢复情况。rows：[{ key, type, truth, estimate, prior, dfs }]。
export function recoverySummary(rows) {
  const byType = {}
  for (const row of rows) (byType[row.type] ||= []).push(row)
  // 对副本排序求中位统计量，不改动输入。
  const median = (v) => { const s = [...v].sort((a, b) => a - b); return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : NaN }
  const out = {}
  for (const [type, list] of Object.entries(byType)) {
    const c = RECOVERY_CRITERIA[type] || { kind: 'relative', median: 0.1, max: 0.25 }
    const errors = list.map((r) => (c.kind === 'relative' ? Math.abs(r.estimate / r.truth - 1) : Math.abs(r.estimate - r.truth)))
    const recovery = list.map((r) => { const d = Math.abs(r.prior - r.truth); return Number.isFinite(d) && d > 1e-9 ? 1 - Math.abs(r.estimate - r.truth) / d : null }).filter((v) => v !== null)
    // 全局参数（单个）且 DFS < 0.2：观测对它几乎没有约束，不算失败，标不可辨识。
    const identifiable = !(list.length === 1 && Number.isFinite(list[0].dfs) && list[0].dfs < 0.2)
    const medianError = median(errors), maxError = Math.max(...errors)
    out[type] = { count: list.length, criterion: c, medianError, maxError, medianRecovery: median(recovery),
      identifiable, passed: identifiable ? medianError <= c.median && maxError <= c.max : null,
      rows: list.map((r, i) => ({ key: r.key, truth: r.truth, estimate: r.estimate, prior: r.prior, error: r.estimate - r.truth,
        relativeError: r.truth ? r.estimate / r.truth - 1 : null, dfs: r.dfs })) }
  }
  const judged = Object.values(out).filter((v) => v.passed !== null)
  return { passed: judged.length > 0 && judged.every((v) => v.passed), byType: out }
}

// 先创建父目录再保存 JSON 结果。
function writeJson(path, value) {
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, JSON.stringify(value, null, 1), 'utf8')
}

// 作用：读基础工程（缺省用内置缺省工程）。返回 { project, baseDir }。
function loadBaseProject(path) {
  if (!path) return { project: normalizeProject(createDefaultProject()), baseDir: process.cwd() }
  const text = readFileSync(path, 'utf8').replace(/^\uFEFF/, '')
  return { project: normalizeProject(JSON.parse(text)), baseDir: dirname(resolve(path)) }
}

// 作用：基础工程里背景土壤的 BSM 含水量（m³ m⁻³）与饱和含水量；没有时用缺省 0.25 / 0.45。
function backgroundSoil(project) {
  const c = project.configuration
  const spectrum = (c.spectra || []).find((s) => s.name === c.scene?.background?.spectralName)
  const material = (c.materials || []).find((s) => s.name === c.scene?.background?.materialName)
  // loadBaseProject 已完成旧工程迁移，之后只接受体积分数。
  return { moisture: soilVolumeFraction(spectrum?.params?.SMC ?? material?.params?.SMC, SCENE_FALLBACKS.soilMoistureFraction),
    saturation: soilVolumeFraction(material?.params?.Satwater, SCENE_FALLBACKS.saturatedMoisture, 'Satwater'),
    bsm: String(spectrum?.model || '').toUpperCase() === 'BSM' }
}

// 作用：第一个植被类别的光谱 / 冠层名（CSM 的 classMap 给出时）。
function vegetationOf(csm, explicit = {}) {
  const cls = [...csm.classMap.values()].find((c) => isVegetationKind(c.kind)) || {}
  return { spectralName: explicit.spectralName || cls.spectralName, canopyName: explicit.canopyName || cls.canopyName,
    materialName: explicit.materialName || cls.materialName, thermalName: explicit.thermalName || cls.thermalName }
}

// 作用：可重跑工程 analysis-project/：基础工程 + 反演后的逐列栅格（相对路径），资源路径绝对化。
function analysisProjectWriter({ outputDir, csm, baseProject, baseDir, vegetation, light, observations, resolveAsset, control = {}, thermalBands = [], profile = null }) {
  return (result) => {
    const dir = join(outputDir, 'analysis-project')
    const rasterDir = join(dir, 'rasters').replaceAll('\\', '/')
    mkdirSync(rasterDir, { recursive: true })
    const cols = result.current.columns
    const rasterFiles = writeColumnRasters(rasterDir, result.grid, { lai: cols.lai, vegetationHeight: cols.height, vegetationBase: cols.base,
      soilMoisture: cols.soilMoisture, cab: cols.cab,
      ...Object.fromEntries(Object.entries(cols.componentTemperatures || {}).map(([key, values]) => [`componentTemperatures.${key}`, values])) })
    const first = observations[0]?.obs
    const built = buildVoxelProject({ baseProject: absolutizeAssets(baseProject, baseDir, resolveAsset), csm, grid: result.grid, geometry: result.geometry,
      mode: 'eVoxelRT', rasterFiles, sensor: { bands: [...new Set([...(first ? first.bands.filter((nm) => !isThermalBandNm(nm)) : [475, 560, 668, 842]), ...thermalBands])], vza: first?.view.vza || 0, vaa: first?.view.vaa || 0,
        pixel: result.voxel }, profile, light: first?.sun ? { ...(light || {}), zenith: first.sun.zenith, azimuth: first.sun.azimuth } : light,
      vegetation, control, outDir: 'output' })
    // 把输出路径转换为基于当前目录的斜杠路径。
    const relative = (path) => String(path).replaceAll('\\', '/').replace(`${dir.replaceAll('\\', '/')}/`, '')
    for (const key of ['lai', 'vegetationHeight', 'vegetationBase', 'soilMoisture', 'cab']) {
      if (built.project.configuration.scene[key]?.file) built.project.configuration.scene[key].file = relative(built.project.configuration.scene[key].file)
    }
    for (const item of Object.values(built.project.configuration.scene.componentTemperatures || {})) if (item?.file) item.file = relative(item.file)
    for (const item of built.project.configuration.objects.items) item.positionFile = relative(item.positionFile)
    for (const p of built.placements) writeFileSync(p.file, `${p.line}\n`, 'utf8')
    built.project.name = `${baseProject.name || 'scene'} — 反演分析场`
    writeJson(join(dir, 'project.json'), built.project)
    return [join(dir, 'project.json')]
  }
}

// 在改变运行目录前将工程资产引用转为绝对路径。
function absolutizeAssets(project, baseDir, resolveAsset = defaultResolveAsset) {
  const p = normalizeProject(structuredClone(project))
  const c = p.configuration
  // 保留空引用，其他路径经资源解析器处理。
  const abs = (value) => (value ? String(isAbsolute(value) ? value : resolveAsset(value, baseDir)).replaceAll('\\', '/') : value)
  if (c.meteo?.path && c.meteo.path !== 'defined/meteo.txt') c.meteo.path = abs(c.meteo.path)
  if (c.atmosphere?.lutFile) c.atmosphere.lutFile = abs(c.atmosphere.lutFile)
  for (const s of c.spectra || []) {
    if (s.fileName) s.fileName = abs(s.fileName)
    for (const t of [s.physicalTexture, s.classTexture, s.opennessTexture]) if (t?.fileName) t.fileName = abs(t.fileName)
  }
  return p
}

// ---------- 业务入口 ----------
export async function runSceneRetrieval(config, { log = () => {}, progress = () => {}, signal } = {}) {
  const warnings = []
  const configDir = config.configDir || process.cwd()
  // 相对文件名以反演配置目录为基准。
  const file = (value) => (value ? (isAbsolute(value) ? value : resolve(configDir, value)) : '')
  const outputDir = file(config.outputDir || 'retrieval-output')
  mkdirSync(outputDir, { recursive: true })
  const rawCsm = loadCsm(file(config.csm), warnings)
  const { project: baseProject, baseDir } = loadBaseProject(file(config.baseProject))
  const observations = []
  for (const spec of config.observations || []) {
    try { observations.push(loadObservation({ ...spec, image: file(spec.image) }, rawCsm, warnings)) } catch (error) {
      warnings.push(`观测 ${spec.name || spec.image} 读不了（${error.message}），已跳过`)
    }
  }
  const pixelObservations = observations.filter((obs) => obs.comparison !== 'window-mean')
  const tiling = tilingOf(rawCsm, pixelObservations, config.tile || {}, config.light ?? baseProject.configuration.light)
  if (tiling) {
    if (pixelObservations.length !== observations.length) warnings.push('分块不能使用全域 window-mean 观测；已跳过，若需使用请禁用分块')
    if (tiling.buffer + 1e-6 < tiling.recommendedBuffer)
      warnings.push(`指定分块缓冲 ${tiling.buffer} m 小于推荐 ${tiling.recommendedBuffer.toFixed(1)} m；块边缘可能缺少遮挡或 PSF 上下文`)
    return retrieveTiled({ config, csm: rawCsm, baseProject, baseDir, observations: pixelObservations, outputDir, warnings, log, progress, signal, tiling })
  }
  return retrieveAndWrite({ config, csm: padCsmToSquare(rawCsm), baseProject, baseDir, observations, outputDir, warnings, log, progress, signal })
}

// 作用：分块反演（tiles.mjs）+ 全图汇总 retrieval.json。
async function retrieveTiled({ config, csm, baseProject, baseDir, observations, outputDir, warnings, log, progress, signal, tiling }) {
  const started = Date.now()
  const tiled = await runTiled({ csm, observations, outputDir, tiling, log, signal,
    // 把单块几何、观测和独立目录传入统一反演流程。
    runTile: (sub, tileObs, dir) => retrieveAndWrite({ config, csm: sub, baseProject, baseDir, observations: tileObs, outputDir: dir,
      warnings: [], log, progress, signal }) })
  const usable = tiled.tiles.filter((t) => t.ok).length
  for (const w of tiled.warnings || []) if (!warnings.includes(w)) warnings.push(w)
  const fallback = tiled.tiles.filter((t) => t.status === 'degraded-pixel-only').length
  const incomplete = tiled.tiles.length - usable
  if (incomplete) warnings.push(`${incomplete} 个已运行块没有完整体元产品；像元回退保留在各块目录（${fallback} 块），不混入体元拼图`)
  const degraded = incomplete > 0 || warnings.length > 0 || tiled.tiles.some((t) => t.status === 'degraded')
  const status = signal?.aborted ? 'stopped' : !usable ? (fallback ? 'degraded-pixel-only' : 'failed') : degraded ? 'degraded' : 'completed'
  const summary = { kind: 'stream-scene-retrieval', schemaVersion: 1, status, tiled: true,
    tiling, seconds: (Date.now() - started) / 1000, runs: tiled.tiles.reduce((s, t) => s + (t.runs || 0), 0), tiles: tiled.tiles,
    files: tiled.files, warnings, degraded,
    notes: ['分块：每块 = 核心区 + 缓冲带，逐块独立反演，全图产品取各块核心区（对象按质心所在块）；块内产品、残差、体元与可重跑工程见 tiles/tile-NNN/'] }
  writeJson(join(outputDir, 'retrieval.json'), summary)
  return { summary, result: null, thermal: null, tiled }
}

// 依次处理光学与可选热红外反演，写出当前块的产品。
async function retrieveAndWrite({ config, csm, baseProject, baseDir, observations: rawObservations, outputDir, warnings, log, progress, signal, extra = {} }) {
  // 补成正方形的 CSM：补齐带是假裸土，只是让计算域成正方形，不能参与观测比对——观测的有效区限定在原始范围
  //   （分块时 tiles.mjs 已给出更紧的块内有效区，保留它）。
  const observations = csm.padded ? rawObservations.map((o) => (o.validArea ? o : { ...o, validArea: {
    e0: 0, e1: csm.padded.width * csm.grid.resolution, s0: 0, s1: csm.padded.height * csm.grid.resolution } })) : rawObservations
  const soil = backgroundSoil(baseProject)
  if (config.soil !== false && !soil.bsm) warnings.push('背景土壤光谱不是 BSM：土壤含水量不改变反射率，土壤单元将由先验主导')
  const vegetation = vegetationOf(csm, config.vegetation)
  // Cab：config.cab = true 时反演（需要引擎支持逐列 scene.cab）；先验缺省取各类别叶片光谱（PROSPECT）的 Cab。
  const cabPriors = new Map()
  for (const cls of csm.classMap.values()) {
    const spectrum = (baseProject.configuration.spectra || []).find((s) => s.name === (cls.spectralName || vegetation.spectralName))
    const value = Number(spectrum?.params?.Cab)
    if (value > 0) cabPriors.set(cls.code, value)
  }
  const started = Date.now()
  // 反演范围（固定，不扩大）：光学 → LAI、土壤含水量、Cab；热红外 → 地表温度、地表发射率、组分温度；
  //   光学 + 热红外 → LAI、土壤含水量、组分温度。只有热红外时 LAI 与土壤含水量取先验（不反演）。
  const hasOptical = observations.some((o) => o.bands.some((nm) => !isThermalBandNm(nm)))
  const thermalOnly = !hasOptical && observations.some((o) => o.bands.some(isThermalBandNm))
  // 阶段 0：PixelRT 像元 LAI（初值、对照与体元阶段失败时的降级产品）。config.stage0 = false 关闭。
  let stage0 = null
  if (hasOptical && config.stage0 !== false && !signal?.aborted) {
    try {
      stage0 = await pixelInitialLai({ csm, observations, baseProject, engine: config.engine, outputDir, backend: config.backend, signal, log, light: config.light })
      for (const w of stage0.warnings || []) if (!warnings.includes(w)) warnings.push(w)
      if (!stage0.ok) { warnings.push(`阶段 0（PixelRT 初值）未完成（${stage0.reason}），初值取先验`); stage0 = null }
      else {
        const o = observations.find((x) => x.name === stage0.observation)
        const gt = csm.grid.geoTransform
        writeFloatTiff(join(outputDir, 'pixel', 'initial_lai_pixelrt.tif'), { width: stage0.width, height: stage0.height, bands: [stage0.pixelLai],
          geoTransform: gt ? [gt[0] + o.origin[0], o.pixelSize, 0, gt[3] - o.origin[1], 0, -o.pixelSize] : [o.origin[0], o.pixelSize, 0, -o.origin[1], 0, -o.pixelSize],
          epsg: csm.grid.epsg, noData: -9999, description: 'PixelRT pixel LAI (stage 0, initial value / fallback)' })
      }
    } catch (error) { warnings.push(`阶段 0（PixelRT 初值）失败（${error.message}），初值取先验`); stage0 = null }
  }
  let result
  try {
    result = thermalOnly ? priorOpticalState({ csm, observations, baseProject, voxel: config.voxel, support: config.support, patch: config.patch,
      soilPatch: config.soilPatch, soilPriorMoisture: config.soilPriorMoisture ?? soil.moisture, soilSaturation: soil.saturation, light: config.light, profile: config.profile })
      : await runOpticalRetrieval({ csm, observations, baseProject, baseDir, outputDir, voxel: config.voxel, support: config.support,
      patch: config.patch, soilPatch: config.soilPatch, soil: config.soil !== false && soil.bsm, soilPriorMoisture: config.soilPriorMoisture ?? soil.moisture,
      soilSaturation: soil.saturation, vegetation, light: config.light, collisionOrders: config.collisionOrders, maxRuns: config.maxRuns,
      maxIterations: config.maxIterations, backend: config.backend, engine: config.engine, threads: config.threads, initialLai: config.initialLai,
      // 阶段 0 默认只作对照与降级产品；stage0Initial = true 时才用作初值（像元引擎是均质冠层与地类缺省叶片参数，
      // 合成作物地块上它的冠层内 LAI 系统偏高，作初值不比类别先验好，2026-12-16 OSSE）。
      initialLaiRaster: config.stage0Initial === true ? stage0?.canopyLai : null, keepRuns: config.keepRuns, signal, log, progress, timeoutMs: config.timeoutMs, resolveAsset: config.resolveAsset, profile: config.profile,
      cab: config.cab === true, cabPriors, crosstalkLimit: config.crosstalkLimit,
      // 反演方法：surrogate（推荐，缺省：可微神经代理 + 引擎校正）/ fd（着色有限差分 LM）。config.surrogate 覆盖代理设置。
      method: config.method, surrogate: config.surrogate })
  } catch (error) {
    // 体元阶段整体失败：有阶段 0 时降级为像元产品（pixel/initial_lai_pixelrt.tif），不中止。
    const failure = { kind: 'stream-scene-retrieval', schemaVersion: 1,
      status: signal?.aborted ? 'stopped' : stage0 ? 'degraded-pixel-only' : 'failed', error: error.message,
      warnings: [...warnings, `体元反演失败：${error.message}${stage0 ? '；只输出阶段 0 像元 LAI（pixel/initial_lai_pixelrt.tif，pixel-only）' : ''}`],
      files: stage0 ? [join(outputDir, 'pixel', 'initial_lai_pixelrt.tif')] : [] }
    writeJson(join(outputDir, 'retrieval.json'), failure)
    if (stage0 || signal?.aborted) return { summary: failure, result: null, thermal: null, energy: null }
    throw error
  }
  warnings.push(...result.warnings.filter((w) => !warnings.includes(w)))
  if (!thermalOnly) log(`阶段 A 结束（${result.stop}）：${result.runs} 次引擎运行，χ²/m ${result.chi2PerObservation.background.toFixed(2)} → ${result.chi2PerObservation.analysis.toFixed(2)}`)
  let files = []
  let productsIncomplete = false
  try {
    // 只有热红外时 LAI / 土壤为先验，不写光学产品（避免把先验当反演结果发布）。
    files = thermalOnly ? [] : writeOpticalProducts(result, { csm, outputDir, baseProject, baseDir, profile: config.profile })
    if (config.profile?.type === 'beta') warnings.push('Beta 剖面保留于分析工程；当前不导出均匀分布假冒真实的体元 LAD')
    if (stage0) files.push(join(outputDir, 'pixel', 'initial_lai_pixelrt.tif'))
  } catch (error) { productsIncomplete = true; warnings.push(`部分产品未能写出：${error.message}`) }
  // 阶段 B-LSCT：有热红外波段时做；失败降级为只有光学产品（健壮优先）。
  let thermal = null
  const hasThermal = observations.some((o) => o.bands.some(isThermalBandNm))
  // 能量平衡阶段（eb/both）不在当前反演范围内：只在显式配置时运行，且只有热红外时不运行。
  const thermalMode = ['lsct', 'eb', 'both'].includes(config.thermalMode) && !thermalOnly ? config.thermalMode : 'lsct'
  const wantsLsct = hasThermal && config.thermal !== false && thermalMode !== 'eb'
  const wantsEb = hasThermal && config.thermal !== false && thermalMode !== 'lsct'
  if (wantsLsct && !signal?.aborted) {
    try {
      thermal = await runThermalRetrieval({ csm, stageA: result, observations, baseProject, baseDir, outputDir, vegetation, light: config.light,
        thermalPrior: config.thermalPrior, thermalComponents: config.thermalComponents,
        collisionOrders: config.collisionOrders, backend: config.backend, engine: config.engine,
        threads: config.threads, signal, log, timeoutMs: config.timeoutMs, maxRuns: config.thermalMaxRuns,
        resolveAsset: config.resolveAsset, profile: config.profile, keepRuns: config.keepRuns,
        method: config.thermalMethod ?? config.method, surrogate: config.surrogate, surfaceProducts: thermalOnly })
      warnings.push(...thermal.warnings.filter((w) => !warnings.includes(w)))
      files.push(...writeThermalProducts(thermal, result, { csm, outputDir }))
      if (thermal.surface) files.push(...writeSurfaceProducts(thermal, { csm, outputDir }))
      try { files.push(...writeFootprint(thermal, { outputDir })) } catch (error) { warnings.push(`足迹未能写出：${error.message}`) }
    } catch (error) {
      warnings.push(`阶段 B（热红外组分温度）失败，只输出光学产品：${error.message}`)
      thermal = null
    }
  }
  // 阶段 B-EB（备选，thermalMode = eb | both）：VoxelEB 能量平衡；失败只记警告（LSCT 结果与光学产品照常）。
  let energy = null
  if (wantsEb && !signal?.aborted) {
    try {
      energy = await runEbRetrieval({ csm, stageA: result, observations, baseProject, baseDir, outputDir, vegetation, eb: config.eb || {},
        soilSaturation: soil.saturation, soilPriorMoisture: soil.moisture, backend: config.backend, engine: config.engine, signal, log,
        timeoutMs: config.timeoutMs, resolveAsset: config.resolveAsset, profile: config.profile, keepRuns: config.keepRuns,
        threads: config.threads, method: config.eb?.method ?? config.method, surrogate: config.surrogate })
      warnings.push(...energy.warnings.filter((w) => !warnings.includes(w)))
      files.push(...writeEbProducts(energy, result, { csm, outputDir }))
    } catch (error) {
      warnings.push(`阶段 B-EB（能量平衡）失败：${error.message}`)
      energy = null
    }
  }
  try {
    files.push(...analysisProjectWriter({ outputDir, csm, baseProject, baseDir, vegetation, light: config.light, observations: result.observations,
      resolveAsset: config.resolveAsset || defaultResolveAsset,
      control: { voxelCollisionOrders: Math.min(5, Math.max(2, Math.round(Number(config.collisionOrders) || 3))) },
      profile: config.profile || null,
      thermalBands: thermal ? [...new Set(thermal.observations.flatMap((o) => o.thermal.map((b) => b.nm)))] : [] })(
      thermal ? { ...result, current: { columns: thermal.columns } } : result))
  } catch (error) { productsIncomplete = true; warnings.push(`可重跑工程未能写出：${error.message}`) }
  const approximate = observations.some((obs) => obs.comparison === 'window-mean')
  const degraded = warnings.filter((w) => !w.startsWith('没有光学观测')).length > 0 || approximate || productsIncomplete || (!thermalOnly && !result.posteriorAvailable)
    || (wantsLsct && (!thermal || thermal.stop !== 'converged' || !thermal.posteriorAvailable))
    || (wantsEb && (!energy || energy.stop !== 'converged' || !energy.posteriorAvailable))
  const summary = {
    kind: 'stream-scene-retrieval', schemaVersion: 1,
    status: signal?.aborted || result.status === 'stopped' ? 'stopped' : degraded ? 'degraded' : thermalOnly ? (thermal?.stop === 'converged' ? 'converged' : 'completed') : result.status,
    stop: thermalOnly ? thermal?.stop ?? 'unavailable' : result.stop,
    stage: [thermalOnly ? null : 'A-optical', thermal ? 'B-lsct' : null, energy ? 'B-eb' : null].filter(Boolean).join('+'),
    scope: thermalOnly ? 'thermal' : hasThermal ? 'optical+thermal' : 'optical',
    engine: 'voxelrt', seconds: (Date.now() - started) / 1000, runs: result.runs + (thermal?.runs || 0) + (energy?.runs || 0), iterations: result.iterations,
    method: { optical: result.method, opticalJacobian: result.jacobianSource, ...(thermal ? { thermal: thermal.method } : {}), ...(energy ? { eb: energy.method, ebJacobian: energy.jacobian } : {}) },
    ...(result.surrogate || thermal?.surrogate || energy?.surrogate ? { surrogate: { optical: result.surrogate || null, thermal: thermal?.surrogate || null, eb: energy?.surrogate || null } } : {}),
    grid: { columns: [result.grid.nx, result.grid.nz], voxel: result.voxel, csmResolution: csm.grid.resolution, padded: csm.padded || null },
    coloring: result.coloring, observations: result.observations.map((o) => ({ name: o.obs.name, bands: o.optical.map((b) => b.nm),
      pixelSize: o.obs.pixelSize, psf: o.obs.psf, view: o.obs.view, usedPixels: o.op.rows.length })),
    observationCount: result.observationCount, chi2PerObservation: result.chi2PerObservation, cost: result.cost,
    posteriorAvailable: result.posteriorAvailable,
    summary: summarize(result.estimates), estimates: result.estimates, history: result.history,
    ...(thermal ? { thermal: { runs: thermal.runs, stop: thermal.stop, temperatureMode: thermal.temperatureMode, posteriorAvailable: thermal.posteriorAvailable,
      chi2PerObservation: thermal.chi2PerObservation, linearityRmsK: thermal.linearityRmsK,
      coloring: thermal.coloring, summary: summarize(thermal.estimates, thermal.components),
      estimates: thermal.estimates } } : {}),
    ...(energy ? { eb: { runs: energy.runs, method: energy.method, jacobian: energy.jacobian, stop: energy.stop, nodes: [energy.start, energy.node],
      chi2PerObservation: energy.chi2PerObservation, estimates: energy.estimates, posteriorAvailable: energy.posteriorAvailable } } : {}),
    stages: { optical: result.stop, lsct: wantsLsct ? thermal?.stop ?? 'unavailable' : 'not-requested',
      eb: wantsEb ? energy?.stop ?? 'unavailable' : 'not-requested' },
    warnings, files, degraded, ...extra,
    notes: [
      `阶段 A（光学）：正向模型 VoxelRT（栅格驱动湍流冠层）；状态 = 对象/斑块 LAI（可选 Cab）与土壤斑块含水量（ln 空间），层次先验；${result.method === 'surrogate' ? '可微神经代理（代理 MAP + 引擎校正，代理自动微分雅可比经引擎核对）' : '雅可比为着色有限差分'}`,
      '阶段 B（热红外，有热红外波段时）：VoxelRT 逐列组分温度；辐亮度对 B(T) 线性，B 空间雅可比为常数，Gauss–Newton 后用引擎核对一次',
      '后验为 Laplace 近似，只计观测误差与先验，不含模型结构误差；三维 LAD / 叶温由对象/斑块状态展开，不是逐体元独立反演',
      `v1 限制：单一植被光谱与 LIDF（取第一个植被类别）；平地${config.cab === true ? '' : '；叶片 Cab 固定为基础工程光谱（cab: true 时反演）'}`
    ]
  }
  writeJson(join(outputDir, 'retrieval.json'), summary)
  return { summary, result, thermal, energy }
}

// 作用：只有热红外时的地表产品：pixel/<观测>_lst_emissivity.tif（观测网格：辐射地表温度 K、有效发射率、反射天空辐亮度），
//   逐波段各 3 个波段。LST = B⁻¹((L_obs − R)/ε)，ε、R 由组分温度全场一致的两次 VoxelRT 运行给出（含几何、LAI 与多次散射）。
function writeSurfaceProducts(thermal, { csm, outputDir }) {
  const files = []
  const { geoTransform, epsg } = csm.grid
  thermal.observations.forEach((o, s) => {
    const W = o.obs.width, H = o.obs.height
    const bands = o.thermal.flatMap(() => [new Float32Array(W * H).fill(NaN), new Float32Array(W * H).fill(NaN), new Float32Array(W * H).fill(NaN)])
    thermal.rowRef.forEach((ref, i) => {
      if (ref.s !== s) return
      const px = o.op.rows[ref.k].obsPixel
      bands[3 * ref.tb][px] = thermal.surface.lst[i]
      bands[3 * ref.tb + 1][px] = thermal.surface.emissivity[i]
      bands[3 * ref.tb + 2][px] = thermal.surface.sky[i]
    })
    const obsGt = geoTransform ? [geoTransform[0] + o.obs.origin[0], o.obs.pixelSize, 0, geoTransform[3] - o.obs.origin[1], 0, -o.obs.pixelSize]
      : [o.obs.origin[0], o.obs.pixelSize, 0, -o.obs.origin[1], 0, -o.obs.pixelSize]
    const path = join(outputDir, 'pixel', `${String(o.obs.name).replace(/[^\w.-]+/g, '_')}_lst_emissivity.tif`)
    writeFloatTiff(path, { width: W, height: H, bands, geoTransform: obsGt, epsg, noData: -9999,
      description: o.thermal.flatMap(({ nm }) => [`LST K @${nm} nm`, `emissivity @${nm} nm`, `reflected sky radiance @${nm} nm`]).join(', ') })
    files.push(path)
  })
  return files
}

// 按状态类型分别汇总估计结果。
function summarize(estimates, types = ['lai', 'cab', 'soil']) {
  const out = {}
  for (const type of types) {
    const list = estimates.filter((e) => e.type === type)
    if (!list.length) continue
    // 计算当前分组内所选指标的均值。
    const mean = (f) => list.reduce((s, e) => s + f(e), 0) / list.length
    out[type] = { units: list.length, meanValue: mean((e) => e.value), meanDfs: mean((e) => (Number.isFinite(e.dfs) ? e.dfs : 0)),
      priorDominated: list.filter((e) => e.qa.includes('prior-dominated')).length }
  }
  return out
}

// ---------- OSSE ----------
// config：{ scene: 'crop' | 'tree', sceneOptions, baseProject, truth：{ laiSpreadLn（缺省 0.35）, soilMoisture（缺省 0.18）},
//   observation：{ pixelSize（缺省 10）, bands（缺省 [490, 560, 665, 705, 740, 783, 842, 865, 1610]）, relativeSigma（0.02）,
//   psf, vza, vaa }, seed, ... 同 runSceneRetrieval 的反演选项 }
export async function runSceneRetrievalOsse(config, { log = () => {}, progress = () => {}, signal } = {}) {
  const warnings = []
  const configDir = config.configDir || process.cwd()
  const outputDir = isAbsolute(config.outputDir || '') ? config.outputDir : resolve(configDir, config.outputDir || 'osse-output')
  mkdirSync(outputDir, { recursive: true })
  const kind = config.scene === 'tree' ? 'tree' : 'crop'
  const csm = padCsmToSquare(kind === 'tree' ? syntheticTreeCsm(config.sceneOptions || {}) : syntheticCropCsm(config.sceneOptions || {}))
  const baseFile = config.baseProject ? (isAbsolute(config.baseProject) ? config.baseProject : resolve(configDir, config.baseProject)) : ''
  const { project: baseProject, baseDir } = loadBaseProject(baseFile)
  let state = (Number(config.seed) || 1) >>> 0
  // 推进有种子的均匀序列，便于复现实验。
  const uniform = () => { state = (state * 1664525 + 1013904223) >>> 0; return (state + 0.5) / 4294967296 }
  // 通过 Box–Muller 变换为合成观测生成正态噪声。
  const gauss = () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform())
  // 真值：对象 LAI = 类别先验 × exp(N(0, spread²))，夹到 [0.3, 7]；土壤含水量全场一个值。
  const spread = Number(config.truth?.laiSpreadLn) > 0 ? Number(config.truth.laiSpreadLn) : 0.35
  const truthLai = new Map()
  for (const object of csm.objects) {
    const cls = csm.classOf(object.class)
    truthLai.set(object.id, Math.min(7, Math.max(0.3, (Number(cls?.laiPrior) || 2.5) * Math.exp(spread * gauss()))))
  }
  const truthSoil = Number(config.truth?.soilMoisture) > 0 ? Number(config.truth.soilMoisture) : 0.18
  const vegetation = vegetationOf(csm, config.vegetation)
  // Cab 真值（config.cab = true 时）：叶片光谱 Cab × exp(N(0, cabSpreadLn²))，夹到 [15, 80]。
  const leafCab = Number((baseProject.configuration.spectra || []).find((s) => s.name === vegetation.spectralName)?.params?.Cab) || 40
  const truthCab = new Map()
  if (config.cab === true) {
    const cabSpread = Number(config.truth?.cabSpreadLn) > 0 ? Number(config.truth.cabSpreadLn) : 0.25
    for (const object of csm.objects) truthCab.set(object.id, Math.min(80, Math.max(15, leafCab * Math.exp(cabSpread * gauss()))))
  }
  const voxel = Math.min(2, Math.max(0.25, Number(config.voxel) || csm.grid.resolution))
  const grid = columnGridOf(csm, voxel)
  const geometry = columnGeometry(csm, grid, warnings)
  const N = grid.nx * grid.nz
  const columns = { lai: new Float32Array(N), height: geometry.height, base: geometry.base, soilMoisture: new Float32Array(N).fill(truthSoil),
    cab: truthCab.size ? new Float32Array(N).fill(leafCab) : null }
  for (let k = 0; k < N; k += 1) {
    const id = csm.instance[geometry.csmIndex[k]]
    columns.lai[k] = geometry.vegetated[k] && id ? truthLai.get(id) : 0
    if (columns.cab && id) columns.cab[k] = truthCab.get(id)
  }
  const ob = config.observation || {}
  if (Math.abs(Number(ob.vza) || 0) > 1 || Math.abs(Number(ob.thermal?.vza ?? ob.vza) || 0) > 1)
    throw new Error('OSSE 栅格真值仅支持近天底（|VZA| ≤ 1°），不能把斜视相机影像当作地面配准栅格')
  if (ob.thermal && config.thermalMode === 'both') throw new Error('OSSE 请分别验证 lsct 和 eb；同一组热红外真值不能代表两个试验')
  const bands = (ob.bands || [490, 560, 665, 705, 740, 783, 842, 865, 1610]).map(bandToNm)
  const pixelSize = Number(ob.pixelSize) > 0 ? Number(ob.pixelSize) : 10
  log(`OSSE（${kind}）：${csm.objects.length} 个对象，真值 LAI ${[...truthLai.values()].map((v) => v.toFixed(2)).join(' ')}；土壤 θ ${truthSoil}；观测 ${pixelSize} m、${bands.length} 波段`)
  const truthRun = await runVoxelForward({ engine: config.engine, baseProject, baseDir, csm, grid, geometry, columns, dir: join(outputDir, 'truth'),
    mode: 'eVoxelRT', sensor: { bands, vza: Number(ob.vza) || 0, vaa: Number(ob.vaa) || 0, pixel: voxel }, light: config.light || null,
    control: { voxelCollisionOrders: Math.min(5, Math.max(2, Math.round(Number(config.truthCollisionOrders ?? config.collisionOrders) || 3))) },
    vegetation, backend: config.backend, signal, resolveAsset: config.resolveAsset, profile: config.profile })
  if (!truthRun.ok) throw new Error(`真值运行失败：${truthRun.reason}`)
  // 合成观测：覆盖原（未补齐）场景的观测网格，按 PSF 聚合真值影像并加噪声。
  const extentE = (csm.padded?.width ?? csm.grid.width) * csm.grid.resolution
  const extentS = (csm.padded?.height ?? csm.grid.height) * csm.grid.resolution
  const W = Math.max(1, Math.floor(extentE / pixelSize)), H = Math.max(1, Math.floor(extentS / pixelSize))
  const relativeSigma = Number(ob.relativeSigma) > 0 ? Number(ob.relativeSigma) : 0.02
  // 合成噪声与反演似然用同一个 σ（sigmaOf）：σ = max(sigmaFloor, relativeSigma × 反射率)。
  const sigmaFloor = Number(ob.sigmaFloor) > 0 ? Number(ob.sigmaFloor) : undefined
  const proto = normalizeObservation({ name: 'osse', bands, values: new Float32Array(W * H * bands.length), width: W, height: H, pixelSize,
    origin: [0, 0], relativeSigma, sigmaFloor, psf: ob.psf, view: { vza: Number(ob.vza) || 0, vaa: Number(ob.vaa) || 0 } })
  const fine = { width: grid.nz, height: grid.nx, pixel: voxel }
  const op = aggregationOperator(proto, fine)
  const agg = applyAggregation(op, truthRun.image, engineBandMapping(bands))
  const values = new Float32Array(W * H * bands.length).fill(NaN)
  const clean = new Float32Array(W * H * bands.length).fill(NaN)
  op.rows.forEach((row, k) => bands.forEach((_, b) => {
    const v = agg[b][k]
    clean[b * W * H + row.obsPixel] = v
    values[b * W * H + row.obsPixel] = v + sigmaOf(proto, b, v) * gauss()
  }))
  const obsPath = join(outputDir, 'observation.tif')
  // 按波段返回平面视图，不复制像元缓冲区。
  const bandArrays = (arr) => bands.map((_, b) => arr.subarray(b * W * H, (b + 1) * W * H))
  writeFloatTiff(obsPath, { width: W, height: H, bands: bandArrays(values), geoTransform: [0, pixelSize, 0, 0, 0, -pixelSize], noData: -9999 })
  writeFloatTiff(join(outputDir, 'observation_clean.tif'), { width: W, height: H, bands: bandArrays(clean), geoTransform: [0, pixelSize, 0, 0, 0, -pixelSize], noData: -9999 })
  const observation = normalizeObservation({ ...proto, values })
  // 热红外观测（config.observation.thermal = { bands: [10500], pixelSize, sigmaK }）：真值组分温度 = 先验 + N(0, spread²)
  //   （逐对象叶片、逐 10 m 土壤块；spread 缺省叶片 2 K、土壤 3 K），在辐亮度空间按 PSF 聚合后加亮温噪声。
  // observation.optical = false：只有热红外的试验（光学真值运行照常，但不作为观测）。
  const opticalObserved = ob.optical !== false
  const observationsAll = opticalObserved ? [observation] : []
  let surfaceTruth = null   // 只有热红外时：逐热红外观测像元的真值 LST 与有效发射率
  const truthTemps = new Map()   // `${component}:${objectId | soil block key}` → K
  let thermalObs = null
  const tir = ob.thermal
  if (tir && !signal?.aborted) {
    const tirBands = (tir.bands || [10500]).map(bandToNm)
    const tirPixel = Number(tir.pixelSize) > 0 ? Number(tir.pixelSize) : pixelSize
    const sigmaK = Number(tir.sigmaK) > 0 ? Number(tir.sigmaK) : 0.3
    const prior0 = thermalPriorOf(baseProject, vegetation, config.thermalPrior || {})
    const leafSpread = Number(config.truth?.leafTemperatureSpreadK) > 0 ? Number(config.truth.leafTemperatureSpreadK) : 2
    const soilSpread = Number(config.truth?.soilTemperatureSpreadK) > 0 ? Number(config.truth.soilTemperatureSpreadK) : 3
    const offsets = { leafSunlit: leafSpread * gauss(), leafShaded: leafSpread * gauss(), soilSunlit: soilSpread * gauss(), soilShaded: soilSpread * gauss() }
    const comp = Object.fromEntries(['leafSunlit', 'leafShaded', 'soilSunlit', 'soilShaded'].map((c) => [c, new Float32Array(N).fill(prior0[c] + offsets[c])]))
    const canopyOnly = config.thermalComponents === 'canopy' && config.thermalMode !== 'eb'
    if (canopyOnly) {
      comp.soilSunlit.fill(prior0.soilSunlit)
      comp.soilShaded.fill(prior0.soilShaded)
    }
    for (const object of csm.objects) {
      if (canopyOnly) {
        const centre = config.thermalPrior?.leafCanopy ?? (prior0.leafSunlit + prior0.leafShaded) / 2
        const value = centre + offsets.leafSunlit + leafSpread * gauss()
        for (const c of ['leafCanopy', 'leafSunlit', 'leafShaded']) truthTemps.set(`${c}:${object.id}`, value)
      } else for (const c of ['leafSunlit', 'leafShaded']) truthTemps.set(`${c}:${object.id}`, prior0[c] + offsets[c] + leafSpread * gauss())
    }
    for (let k = 0; k < N; k += 1) {
      const id = csm.instance[geometry.csmIndex[k]]
      if (id) for (const c of ['leafSunlit', 'leafShaded']) comp[c][k] = truthTemps.get(`${c}:${id}`)
    }
    const thermalColumns = { ...columns, componentTemperatures: comp }
    // thermalMode = eb：真值用 VoxelEB（过境节点 eb.node，前 spinupNodes 个节点起算），强迫与 Vcmax 按真值扰动。
    const ebMode = config.thermalMode === 'eb'
    const ebTruth = { airTemperature: Number(config.truth?.airTemperatureOffset ?? 1), windScale: Number(config.truth?.windScale ?? 1.25),
      vcmaxScale: Number(config.truth?.vcmaxScale ?? 1.3) }
    let ebMutate = null
    if (ebMode) {
      const meteoCfg = baseProject.configuration.meteo || {}
      const meteo = readMeteo(defaultResolveAsset(meteoCfg.path, baseDir))
      const node = Math.round(Number(config.eb?.node) || Number(meteoCfg.end) || meteo.rows.length)
      const start = Math.max(1, node - Math.max(0, Math.round(Number(config.eb?.spinupNodes ?? 4))))
      const vegMaterial = vegetation.materialName || (baseProject.configuration.materials || []).find((mm) => mm.type === 'Vegetation' && !mm.energyModel)?.name
      // 把合成真值的气象及生理扰动写入能量工程。
      ebMutate = (project, dir) => {
        const file = join(dir, 'meteo.txt').replaceAll('\\', '/')
        writeMeteo(file, meteo, ebTruth)
        Object.assign(project.configuration.meteo, { path: file, start, end: node })
        for (const material of project.configuration.materials || []) {
          if (material.name === vegMaterial && Number(material.params?.Vcmax) > 0) material.params.Vcmax = Number(material.params.Vcmax) * ebTruth.vcmaxScale
        }
      }
      log(`OSSE 能量平衡真值：节点 ${start}–${node}，ΔTa ${ebTruth.airTemperature} K，风速 ×${ebTruth.windScale}，Vcmax（${vegMaterial}）×${ebTruth.vcmaxScale}`)
    }
    const tirRun = await runVoxelForward({ engine: config.engine, baseProject, baseDir, csm, grid, geometry, columns: ebMode ? columns : thermalColumns,
      dir: join(outputDir, 'truth-tir'), mode: ebMode ? 'eVoxelEB' : 'eVoxelRT', pick: ebMode ? 'last' : undefined, mutateProject: ebMutate,
      sensor: { bands: tirBands, vza: Number(tir.vza ?? ob.vza) || 0, vaa: Number(tir.vaa ?? ob.vaa) || 0, pixel: voxel },
      light: config.light || null, control: ebMode ? {} : { voxelCollisionOrders: Math.min(5, Math.max(2, Math.round(Number(config.collisionOrders) || 3))) },
      vegetation, backend: config.backend, signal, resolveAsset: config.resolveAsset, profile: config.profile })
    if (ebMode) truthTemps.set('eb', ebTruth)
    if (!tirRun.ok) warnings.push(`热红外真值运行失败（${tirRun.reason}），OSSE 只做光学`)
    else {
      const Wt = Math.max(1, Math.floor(extentE / tirPixel)), Ht = Math.max(1, Math.floor(extentS / tirPixel))
      const protoT = normalizeObservation({ name: 'osse-tir', bands: tirBands, values: new Float32Array(Wt * Ht * tirBands.length), width: Wt, height: Ht,
        pixelSize: tirPixel, origin: [0, 0], sigma: tirBands.map(() => sigmaK), psf: tir.psf, view: { vza: Number(tir.vza ?? ob.vza) || 0, vaa: Number(tir.vaa ?? ob.vaa) || 0 } })
      const opT = aggregationOperator(protoT, fine)
      const npx = tirRun.image.width * tirRun.image.height
      const tirBandMap = engineBandMapping(tirBands)
      const tvalues = new Float32Array(Wt * Ht * tirBands.length).fill(NaN)
      const cleanL = new Float64Array(Wt * Ht * tirBands.length).fill(NaN)
      opT.rows.forEach((row) => tirBands.forEach((nm, b) => {
        let s = 0, ws = 0
        for (let q = 0; q < row.fine.length; q += 1) {
          const bt = tirRun.image.data[tirBandMap[b] * npx + row.fine[q]]
          if (bt > 100) { s += planckRadiance(bt, nm / 1000) * row.weight[q]; ws += row.weight[q] }
        }
        if (ws > 0.5) { cleanL[b * Wt * Ht + row.obsPixel] = s / ws; tvalues[b * Wt * Ht + row.obsPixel] = brightnessTemperature(s / ws, nm / 1000) + sigmaK * gauss() }
      }))
      // 地表温度/发射率真值（只有热红外的试验）：真值场景（真 LAI、土壤）在全场一致温度 290、310 K 下各跑一次，
      //   得逐观测像元 ε_true、R_true，真值 LST = B⁻¹((L_clean − R_true)/ε_true)。与反演同一定义（辐射地表温度、有效发射率）。
      if (!opticalObserved && !ebMode) {
        // 按统一组分温度运行体元模型以确定热辐射响应。
        const uniformRun = async (Tk, tag) => runVoxelForward({ engine: config.engine, baseProject, baseDir, csm, grid, geometry,
          columns: { ...columns, componentTemperatures: Object.fromEntries(['leafSunlit', 'leafShaded', 'soilSunlit', 'soilShaded'].map((c) => [c, new Float32Array(N).fill(Tk)])) },
          dir: join(outputDir, tag), mode: 'eVoxelRT', sensor: { bands: tirBands, vza: Number(tir.vza ?? ob.vza) || 0, vaa: Number(tir.vaa ?? ob.vaa) || 0, pixel: voxel },
          light: config.light || null, control: { voxelCollisionOrders: Math.min(5, Math.max(2, Math.round(Number(config.collisionOrders) || 3))) },
          vegetation, backend: config.backend, signal, resolveAsset: config.resolveAsset, profile: config.profile })
        const u1 = await uniformRun(290, 'truth-surf-290'), u2 = u1.ok ? await uniformRun(310, 'truth-surf-310') : u1
        if (u1.ok && u2.ok) {
          // 按观测足迹把细尺度亮温转换并聚合到辐亮度空间。
          const aggL = (img) => { const out = new Float64Array(Wt * Ht * tirBands.length).fill(NaN)
            opT.rows.forEach((row) => tirBands.forEach((nm, b) => { let s = 0, ws = 0
              for (let q = 0; q < row.fine.length; q += 1) { const bt = img.data[tirBandMap[b] * npx + row.fine[q]]; if (bt > 100) { s += planckRadiance(bt, nm / 1000) * row.weight[q]; ws += row.weight[q] } }
              if (ws > 0.5) out[b * Wt * Ht + row.obsPixel] = s / ws }))
            return out }
          const L1 = aggL(u1.image), L2 = aggL(u2.image)
          const emissivity = new Float64Array(L1.length).fill(NaN), lst = new Float64Array(L1.length).fill(NaN)
          tirBands.forEach((nm, b) => { const um = nm / 1000
            for (let p = 0; p < Wt * Ht; p += 1) { const i = b * Wt * Ht + p
              const e = (L2[i] - L1[i]) / (planckRadiance(310, um) - planckRadiance(290, um)), R = L1[i] - e * planckRadiance(290, um)
              if (Number.isFinite(e) && e > 0.5 && Number.isFinite(cleanL[i]) && cleanL[i] > R) { emissivity[i] = e; lst[i] = brightnessTemperature((cleanL[i] - R) / e, um) } } })
          surfaceTruth = { emissivity, lst, width: Wt, height: Ht, bands: tirBands }
        } else warnings.push(`地表温度/发射率真值运行失败（${(u1.ok ? u2 : u1).reason}），不评估 LST 与发射率`)
      }
      writeFloatTiff(join(outputDir, 'observation_tir.tif'), { width: Wt, height: Ht, bands: tirBands.map((_, b) => tvalues.subarray(b * Wt * Ht, (b + 1) * Wt * Ht)),
        geoTransform: [0, tirPixel, 0, 0, 0, -tirPixel], noData: -9999 })
      thermalObs = normalizeObservation({ ...protoT, values: tvalues })
      observationsAll.push(thermalObs)
      // 土壤真值：全场一个值（加 offsets），逐斑块比较。
      truthTemps.set('soilSunlit', prior0.soilSunlit + offsets.soilSunlit)
      truthTemps.set('soilShaded', prior0.soilShaded + offsets.soilShaded)
      log(`OSSE 热红外：${tirPixel} m、σ ${sigmaK} K；真值偏移 ${Object.entries(offsets).map(([c, v]) => `${c} ${v >= 0 ? '+' : ''}${v.toFixed(2)} K`).join('、')}`)
    }
  }
  // 同时写出业务入口可直接使用的输入（CSM 文件 + 观测 + retrieval-config.json），便于用 run 复现与做示例。
  try {
    writeCsm(csm, join(outputDir, 'csm'))
    writeJson(join(outputDir, 'retrieval-config.json'), { csm: 'csm/csm.json', baseProject: baseFile.replaceAll('\\', '/'),
      observations: [{ name: 'osse', image: 'observation.tif', bands, relativeSigma, ...(sigmaFloor ? { sigmaFloor } : {}), ...(ob.psf ? { psf: ob.psf } : {}),
        view: { vza: Number(ob.vza) || 0, vaa: Number(ob.vaa) || 0 } },
        ...(thermalObs ? [{ name: 'osse-tir', image: 'observation_tir.tif', bands: thermalObs.bands, sigma: thermalObs.sigma, view: thermalObs.view }] : [])],
      ...(config.voxel ? { voxel: config.voxel } : {}), collisionOrders: config.collisionOrders ?? 3, maxIterations: config.maxIterations ?? 8,
      maxRuns: config.maxRuns ?? 120, ...(config.cab === true ? { cab: true } : {}),
      thermalMode: config.thermalMode ?? 'lsct', thermalComponents: config.thermalComponents, thermalPrior: config.thermalPrior,
      thermalMaxRuns: config.thermalMaxRuns, eb: config.eb, ...(config.soil === false ? { soil: false } : {}), outputDir: 'run-output' })
  } catch (error) { warnings.push(`OSSE 输入未能写成业务格式：${error.message}`) }
  const { summary, result, thermal, energy } = await retrieveAndWrite({ config, csm, baseProject, baseDir, observations: observationsAll, outputDir: join(outputDir, 'retrieval'),
    warnings, log, progress, signal })
  if (!result) {
    const osse = { kind: 'stream-scene-retrieval-osse', schemaVersion: 1, passed: false, scene: kind,
      stop: summary.status, error: summary.error, warnings: summary.warnings }
    writeJson(join(outputDir, 'osse.json'), osse)
    return osse
  }
  // 热红外比较（K 空间 z 分数）。
  let thermalStats = null
  if (thermal) {
    const rows = thermal.estimates.map((e) => {
      const truth = e.type.startsWith('leaf') ? truthTemps.get(`${e.type}:${e.objectId}`) : truthTemps.get(e.type)
      if (!(truth > 0) || e.qa.includes('unseen')) return null
      const z = e.sd > 0 ? (e.value - truth) / e.sd : null
      return { key: e.key, type: e.type, truth, estimate: e.value, prior: e.prior, z, dfs: e.dfs }
    }).filter(Boolean)
    thermalStats = Object.fromEntries(thermal.components.map((type) => {
      const list = rows.filter((r) => r.type === type)
      if (!list.length) return [type, null]
      const rmse = Math.sqrt(list.reduce((s, r) => s + (r.estimate - r.truth) ** 2, 0) / list.length)
      const priorRmse = Math.sqrt(list.reduce((s, r) => s + (r.prior - r.truth) ** 2, 0) / list.length)
      const zs = list.map((r) => r.z).filter((z) => z !== null)
      return [type, { count: list.length, rmse, priorRmse, coverage2: zs.filter((z) => Math.abs(z) <= 2).length / Math.max(1, zs.length),
        meanZ2: zs.reduce((s, z) => s + z * z, 0) / Math.max(1, zs.length), meanDfs: list.reduce((s, r) => s + (Number.isFinite(r.dfs) ? r.dfs : 0), 0) / list.length }]
    }))
    thermalStats.chi2PerObservation = thermal.chi2PerObservation
    thermalStats.linearityRmsK = thermal.linearityRmsK
    thermalStats.evaluation = rows
  }
  // 能量平衡阶段比较：强迫、Vcmax 与土壤含水量。
  let ebStats = null
  if (energy) {
    const truth = truthTemps.get('eb') || {}
    // 根据状态类型找到对应的合成实验真值。
    const truthOf = (e) => (e.type === 'airTemperature' ? truth.airTemperature : e.type === 'wind' ? truth.windScale : e.type === 'vcmax' ? truth.vcmaxScale : truthSoil)
    const rows = energy.estimates.map((e) => {
      const t = truthOf(e)
      const z = e.type === 'airTemperature' ? (e.sd > 0 ? (e.value - t) / e.sd : null) : (e.lnSd > 0 ? (e.lnValue - Math.log(t)) / e.lnSd : null)
      return { key: e.key, type: e.type, truth: t, estimate: e.value, prior: e.prior, z, dfs: e.dfs }
    })
    const soilRows = rows.filter((r) => r.type === 'soil')
    ebStats = { globals: rows.filter((r) => r.type !== 'soil'),
      soil: soilRows.length ? { count: soilRows.length, rmse: Math.sqrt(soilRows.reduce((s, r) => s + (r.estimate - r.truth) ** 2, 0) / soilRows.length),
        coverage2: soilRows.filter((r) => r.z !== null && Math.abs(r.z) <= 2).length / soilRows.length } : null,
      chi2PerObservation: energy.chi2PerObservation, runs: energy.runs, stop: energy.stop }
  }
  // 比较：对象 LAI（ln 空间 z 分数）与土壤含水量。
  const evaluation = result.estimates.map((e) => {
    const truth = e.type === 'lai' ? truthLai.get(e.objectId) : e.type === 'cab' ? truthCab.get(e.objectId) : truthSoil
    if (!(truth > 0)) return null
    const z = e.lnSd > 0 ? (e.lnValue - Math.log(truth)) / e.lnSd : null
    return { key: e.key, type: e.type, truth, estimate: e.value, prior: e.prior, relativeError: e.value / truth - 1, z, dfs: e.dfs,
      within1Sigma: z !== null && Math.abs(z) <= 1, within2Sigma: z !== null && Math.abs(z) <= 2 }
  }).filter(Boolean)
  // 分类型统计估计值相对真值的偏差。
  const stats = (type) => {
    const list = evaluation.filter((e) => e.type === type)
    if (!list.length) return null
    const rmse = Math.sqrt(list.reduce((s, e) => s + (e.estimate - e.truth) ** 2, 0) / list.length)
    const priorRmse = Math.sqrt(list.reduce((s, e) => s + (e.prior - e.truth) ** 2, 0) / list.length)
    const zs = list.map((e) => e.z).filter((z) => z !== null)
    return { count: list.length, rmse, priorRmse, coverage1: list.filter((e) => e.within1Sigma).length / list.length,
      coverage2: list.filter((e) => e.within2Sigma).length / list.length, meanZ2: zs.reduce((s, z) => s + z * z, 0) / Math.max(1, zs.length),
      meanDfs: list.reduce((s, e) => s + (Number.isFinite(e.dfs) ? e.dfs : 0), 0) / list.length }
  }
  const laiStats = stats('lai')
  // 参数恢复（标准测试流程的判据）：预设真值 vs 反演结果，逐参数类型。
  const pick = (r) => ({ key: r.key, type: r.type, truth: r.truth, estimate: r.estimate, prior: r.prior, dfs: r.dfs })
  // 按反演范围统计：光学量（LAI、土壤、Cab，只在有光学观测时）、热红外组分温度、只有热红外时的地表温度与发射率；能量平衡单独统计。
  const recovery = {}
  if (opticalObserved) recovery.optical = recoverySummary(evaluation.map(pick))
  if (thermalStats?.evaluation?.length) recovery.thermal = recoverySummary(thermalStats.evaluation.map(pick))
  if (surfaceTruth && thermal?.surface) {
    const rows = []
    thermal.rowRef.forEach((ref, i) => {
      const o = thermal.observations[ref.s]
      const p = ref.tb * surfaceTruth.width * surfaceTruth.height + o.op.rows[ref.k].obsPixel
      const nm = o.thermal[ref.tb].nm
      if (Number.isFinite(surfaceTruth.lst[p]) && Number.isFinite(thermal.surface.lst[i]))
        rows.push({ key: `lst:${nm}:${p}`, type: 'lst', truth: surfaceTruth.lst[p], estimate: thermal.surface.lst[i], prior: NaN, dfs: NaN })
      if (Number.isFinite(surfaceTruth.emissivity[p]) && Number.isFinite(thermal.surface.emissivity[i]))
        rows.push({ key: `emissivity:${nm}:${p}`, type: 'emissivity', truth: surfaceTruth.emissivity[p], estimate: thermal.surface.emissivity[i], prior: NaN, dfs: NaN })
    })
    recovery.surface = recoverySummary(rows)
  }
  if (ebStats) recovery.eb = recoverySummary([...ebStats.globals.map(pick),
    ...energy.estimates.filter((e) => e.type === 'soil').map((e) => ({ key: e.key, type: 'soil', truth: truthSoil, estimate: e.value, prior: e.prior, dfs: e.dfs }))])
  const recoveryPassed = Object.keys(recovery).length > 0 && Object.values(recovery).every((r) => r.passed)
  const opticalPassed = Boolean(laiStats) && laiStats.coverage2 >= 0.8 && laiStats.rmse < laiStats.priorRmse && result.chi2PerObservation.analysis < 4
  const testThermal = Boolean(tir) && config.thermal !== false
  const lsctPassed = Number.isFinite(thermal?.linearityRmsK) && thermal.linearityRmsK <= 0.05
    && thermal.chi2PerObservation.analysis < 4 && thermal.posteriorAvailable === true
  const ebPassed = energy?.posteriorAvailable === true && energy.chi2PerObservation.analysis < 4
  const passed = !signal?.aborted && opticalPassed && (!testThermal || (config.thermalMode === 'eb' ? ebPassed : lsctPassed))
  const osse = { kind: 'stream-scene-retrieval-osse', schemaVersion: 1, scene: kind, passed, recoveryPassed, recovery,
    method: summary.method, objects: csm.objects.length,
    observation: { pixelSize, bands, relativeSigma, sigmaFloor: proto.sigmaFloor, pixels: op.rows.length }, lai: laiStats, cab: stats('cab'), soil: stats('soil'),
    ...(thermalStats ? { thermal: thermalStats } : {}),
    ...(ebStats ? { eb: ebStats } : {}),
    chi2PerObservation: result.chi2PerObservation, runs: summary.runs + 1 + (tir && !signal?.aborted ? 1 : 0), stop: result.stop,
    checks: { optical: opticalPassed, thermal: testThermal ? (config.thermalMode === 'eb' ? ebPassed : lsctPassed) : null },
    evaluation, warnings: summary.warnings,
    criteria: '光学：LAI 2σ 覆盖 ≥80%、RMSE 小于先验、χ²/m <4；请求的热红外阶段必须出后验且 χ²/m <4，LSCT 另需引擎复核 RMS ≤0.05 K；不等同于全球参数真值恢复通过',
    note: '同一引擎（VoxelRT）生成真值与观测、几何与光照已知：只检验流程自洽与后验 σ 的量级，不代表真实观测下的精度' }
  writeJson(join(outputDir, 'osse.json'), osse)
  log(`OSSE ${passed ? '通过' : '未通过'}：LAI RMSE ${laiStats?.rmse.toFixed(3)}（先验 ${laiStats?.priorRmse.toFixed(3)}），2σ 覆盖 ${(100 * (laiStats?.coverage2 || 0)).toFixed(0)}%，E[z²] ${laiStats?.meanZ2.toFixed(2)}`)
  for (const [stage, rec] of Object.entries(recovery)) {
    for (const [type, v] of Object.entries(rec.byType)) {
      const unit = v.criterion.kind === 'relative' ? '%' : ` ${v.criterion.unit || ''}`
      // 按验收口径选择百分比或绝对误差显示。
      const fmt = (e) => (v.criterion.kind === 'relative' ? (100 * e).toFixed(1) : e.toFixed(3))
      log(`参数恢复（${stage}）${type}：${v.count} 个，误差中位 ${fmt(v.medianError)}${unit}、最大 ${fmt(v.maxError)}${unit}（判据 ${fmt(v.criterion.median)}/${fmt(v.criterion.max)}），恢复率中位 ${Number(v.medianRecovery).toFixed(2)}，${v.passed === null ? '不可辨识（DFS < 0.2，只报告）' : v.passed ? '通过' : '未通过'}`)
    }
  }
  log(`参数恢复：${recoveryPassed ? '通过' : '未通过'}`)
  return osse
}

// 加载反演 JSON 并建立相对路径解析基准。
export function readRetrievalConfig(path) {
  const config = JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, ''))
  return { ...config, configDir: dirname(resolve(path)) }
}
