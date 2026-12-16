import { createHash } from 'node:crypto'
import { lstatSync, readdirSync, realpathSync, statSync } from 'node:fs'
import { basename, dirname, extname, isAbsolute, join, relative, resolve } from 'node:path'
import { readTiffHeader } from './stream/rasters.mjs'
import { isSceneRunKind } from './run-retention.mjs'

export function stableValue(value) {
  if (Array.isArray(value)) return value.map(stableValue)
  if (value && typeof value === 'object') return Object.fromEntries(Object.keys(value).sort().map(key => [key, stableValue(value[key])]))
  return value
}

function fingerprint(value) {
  return createHash('sha256').update(JSON.stringify(stableValue(value))).digest('hex')
}

// The source project and the effective invocation can differ (notably when a pixel form has unsaved edits).
// Keep their hashes separate and omit the per-run output destination from the invocation fingerprint.
export function sceneHistoryConfig(mode, configuration) {
  const { outDir, ...effective } = configuration
  const { scene, light, meteo, sensor, control, materials } = effective
  const config = {
    projection: sensor.projection, imageWidth: sensor.x, imageHeight: sensor.y, bands: sensor.bands,
    nodeStart: meteo.start, nodeEnd: meteo.end, samples: control.samples, threads: control.cpuThreads,
    leafVcmax: Object.fromEntries(materials.filter(m => m.params?.Vcmax != null).map(m => [m.name, m.params.Vcmax]))
  }
  const frame = Object.fromEntries(['x', 'y', 'height', 'offsetX', 'offsetY', 'offsetZ', 'voxel'].map(k => [k, scene[k]]))
  // Parallel and perspective images use the scene bounds and the frozen camera; spectral and physical parameters may vary.
  const { bands, image, process, radiationProcess, energyProcess, temperature, albedo, ...camera } = sensor
  return { configHash: fingerprint({ mode, effective }), config,
    observationFrame: { frame, camera, light: [light.zenith, light.azimuth],
      meteorology: [meteo.latitude, meteo.longitude, meteo.year, meteo.timezone, meteo.dTime] } }
}

export function pixelHistoryConfig(config) {
  const { outputDir, ...effective } = config
  if (config.inversion?.target === 'split-window') {
    return { configHash: fingerprint(effective),
      config: { overpass: config.overpass, threads: config.threads, method: config.inversion.target },
      observationFrame: null }
  }
  const { overpass, view, region, threads, temperature, optical, thermal, surface } = config
  const constant = field => field == null || Number.isFinite(field.value)
  const observationFrame = view && [view.vza, view.vaa].every(f => Number.isFinite(f?.value)) &&
    [surface.latitude, surface.longitude].every(constant)
    ? { overpass, view, latitude: surface.latitude ?? null, longitude: surface.longitude ?? null,
      optical: optical.bands, thermal: thermal.bands } : null
  return { configHash: fingerprint(effective), config: { overpass, view, region, threads,
    opticalBands: optical.enabled ? optical.bands : [], thermalBands: thermal.enabled ? thermal.bands : [],
    soilResistance: temperature.energy?.soilResistance }, observationFrame }
}

function samePath(a, b) {
  return relative(a, b) === ''
}

export function projectHistoryScope({ workspace, projectPath, outputRoot }, { normalizeHostPath, readScene, readPixel }) {
  if (!['scene', 'pixel'].includes(workspace)) throw new Error('未知的工程工作台')
  const input = normalizeHostPath(projectPath)
  if (!isAbsolute(input) || extname(input).toLowerCase() !== '.json' || !statSync(input, {throwIfNoEntry:false})?.isFile()) throw new Error('请选择已有工程 JSON 的绝对路径')
  const project = realpathSync(input)
  const base = dirname(resolve(input))
  const saved = workspace === 'scene' ? readScene(input) : readPixel(input)
  if (!saved) throw new Error('工程不属于所选工作台')
  const configured = workspace === 'scene' ? saved.configuration.outDir : saved.scene.outputRoot
  const savedRoot = resolve(base, normalizeHostPath(configured || 'output'))
  const root = outputRoot ? normalizeHostPath(outputRoot) : savedRoot
  // Older pixel workbenches submitted to the sibling output folder even for files with an explicit root.
  const roots = workspace === 'pixel' ? [savedRoot, join(base, 'output')] : [savedRoot]
  if (!isAbsolute(root) || !roots.some(item => {
    if (samePath(resolve(root), item)) return true
    try { return samePath(realpathSync(root), realpathSync(item)) } catch { return false }
  })) throw new Error('输出目录与所选工程不匹配')
  return { workspace, project, base, root: resolve(root) }
}

function runParent(scope) {
  return scope.workspace === 'scene' ? join(scope.root, 'runs') : scope.root
}

export function* runDirectories(parent) {
  for (const entry of readdirSync(parent, { withFileTypes: true })) {
    if (entry.isDirectory()) yield join(parent, entry.name)
  }
}

export function ownedRun(scope, outputDir, { normalizeHostPath, readManifest }) {
  const parent = runParent(scope)
  if (!samePath(dirname(outputDir), parent) || !lstatSync(parent, {throwIfNoEntry:false})?.isDirectory() ||
    !lstatSync(outputDir, {throwIfNoEntry:false})?.isDirectory() ||
    !lstatSync(join(outputDir, 'run-manifest.json'), {throwIfNoEntry:false})?.isFile()) return null
  const m = readManifest(outputDir)
  if (!m?.runId || !(scope.workspace === 'scene' ? isSceneRunKind(m.kind) : ['stream-scene-run', 'stream-image-run'].includes(m.kind))) return null
  const sources = [m.sourceInput?.path, m.projectPath].filter(Boolean)
  if (!sources.length || !sources.every(p => {
    const file = normalizeHostPath(p)
    try { return isAbsolute(file) && samePath(realpathSync(file), scope.project) } catch { return false }
  })) return null
  return m
}

function historyRow(scope, m, outputDir, windowsPath) {
  const nodes = [m.convergenceNodes, m.completed?.nodes, m.failedNodes, [m.convergenceStoppedNode]]
    .filter(Array.isArray).flat().filter(Boolean)
  const statuses = new Set(nodes.map(n => n.convergenceStatus))
  const convergence = m.convergenceStatus || ['aborted', 'warning', 'passed'].find(status => statuses.has(status)) || ''
  let worst = null
  for (const node of nodes) {
    if (!Number.isInteger(node.totalUnits) || node.totalUnits <= 0 || !Number.isInteger(node.failedUnits) ||
        node.failedUnits < 0 || node.failedUnits > node.totalUnits) continue
    const fraction = node.failedUnits / node.totalUnits
    if (!worst || fraction > worst.unconvergedFraction) worst = { failedUnits:node.failedUnits, totalUnits:node.totalUnits,
      unconvergedFraction:fraction, time:node.time ?? node.julianTime ?? null, nodeIndex:node.nodeIndex ?? node.node ?? null }
  }
  return { workspace: scope.workspace, runId: m.runId, outputDir: windowsPath(outputDir), mode: m.mode || '', status: m.status || '',
    startedAt: typeof m.startedAt === 'string' ? m.startedAt : '', finishedAt: typeof m.finishedAt === 'string' ? m.finishedAt : '',
    projectPath: windowsPath(scope.project),
    engine: typeof m.engine === 'string' ? m.engine : m.engine?.path || '', computeBackend: m.computeBackend || '',
    convergence, convergenceDetail: worst, config: m.config || (scope.workspace === 'scene' ? { projection: m.requested?.observation?.projection, nodeCount: m.requested?.nodeCount } : {overpass:m.overpass}),
    configHash: m.configHash || '', projectHash: m.sourceInput?.sha256 || '', pinned: m.pinned === true }
}

export function listProjectRuns(scope, deps) {
  const parent = runParent(scope)
  if (!lstatSync(parent, {throwIfNoEntry:false})?.isDirectory()) return []
  const runs = []
  for (const outputDir of runDirectories(parent)) {
    const m = ownedRun(scope, outputDir, deps)
    if (m) runs.push(historyRow(scope, m, outputDir, deps.windowsPath))
  }
  return runs.sort((a, b) => b.startedAt.localeCompare(a.startedAt))
}

const pixelProducts = {
  'optical_reflectance.tif': ['冠层顶方向反射率', '1', /reflectance/i],
  'tir_brightness_temperature.tif': ['热红外亮温', 'K', /brightness temperature \(K\)/i],
  'tir_surface_temperature.tif': ['热红外地表温度', 'K', /surface temperature \(K\)/i]
}

function productDescriptor(scope, m, file, deps) {
  const name = basename(file)
  const h = readTiffHeader(file, true)
  const bands = h.bandNames
  const frame = m.observationFrame
  if (!frame || !h.width || !h.height || !bands?.length || bands.length !== h.bands || h.orientation !== 1) return null
  let key, label, unit, bandUnits, observation
  if (scope.workspace === 'pixel') {
    const known = pixelProducts[name.toLowerCase()]
    if (!known || !frame.overpass || !h.grid || !bands.every(b => known[2].test(b))) return null
    label = known[0]
    unit = known[1]
    bandUnits = bands.map(() => unit)
    key = name.toLowerCase()
    const { optical, thermal, ...geometry } = frame
    observation = { geometry, spectral: key === 'optical_reflectance.tif' ? optical : thermal, grid: h.grid }
  } else {
    // The filename is produced by outputTiffName or its native equivalent. Unknown product names have no physical contract.
    if (!/^(?:SZA=|T=|TIME=|H=)/i.test(name) || !frame.camera?.projection ||
      !['x','y','height','offsetX','offsetY','offsetZ'].every(key => Number.isFinite(frame.frame?.[key]))) return null
    const t = deps.tiffObservation(name)
    const finiteToken = v => v != null && String(v).trim() !== '' && Number.isFinite(Number(v))
    if (![t.viewZenith, t.viewAzimuth].every(finiteToken)) return null
    const eb = /EB$/i.test(m.mode)
    if (eb ? !t.simulationTime || /UNKNOWN/i.test(t.simulationTime) || !m.meteorology?.sha256
      : ![t.solarZenith, t.solarAzimuth].every(finiteToken)) return null
    if (h.hasSpatialTags && !h.grid) return null
    bandUnits = bands.map(b => b.match(/\[([^\]]+)\]/)?.[1] || (/\(K\)/i.test(b) ? 'K' : ''))
    if (!bandUnits.every(Boolean)) return null
    unit = [...new Set(bandUnits)].join(' / ')
    key = /_a\.tiff?$/i.test(name) ? 'scene-atmosphere' : 'scene-sensor'
    label = name
    observation = { frame, grid: h.grid, t, meteo: eb ? m.meteorology.sha256 : null }
  }
  return { key, label, filePath: deps.windowsPath(file), unit, bands, bandUnits,
    observationKey: fingerprint({ mode:m.mode, width:h.width, height:h.height, bands, observation }) }
}

export function projectRunProducts(scope, value, deps) {
  const dir = deps.normalizeHostPath(value)
  if (!isAbsolute(dir)) throw new Error('请指定运行输出目录')
  const outputDir = resolve(dir)
  const m = ownedRun(scope, outputDir, deps)
  if (!m) throw new Error('运行目录不属于所选工程')
  if (!['completed', 'non_converged'].includes(m.status)) return []
  const names = scope.workspace === 'scene' ? m.completed?.products : m.products
  if (!Array.isArray(names)) return []
  const products = []
  // 2026-12-15：LiDAR / 毫米波产物（如 mmwave_ra_fNNN.tif）暂不在界面展示。
  const pointCloud = deps.pointCloudPrefixes && deps.isPointCloudProductName ? deps.pointCloudPrefixes(outputDir) : null
  for (const name of new Set(names)) {
    if (typeof name !== 'string' || /[\\/:]/.test(name) || !/\.tiff?$/i.test(name)) continue
    if (pointCloud && deps.isPointCloudProductName(name, pointCloud)) continue
    const file = join(outputDir, name)
    if (!lstatSync(file, {throwIfNoEntry:false})?.isFile() || !deps.resultFilePathAllowed(file)) continue
    try {
      const product = productDescriptor(scope, m, file, deps)
      if (product) products.push(product)
    } catch { /* A missing/unsupported header provides no comparison evidence. */ }
  }
  return products
}
