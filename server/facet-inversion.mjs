// ==========================================================================
// 文件：server/facet-inversion.mjs
// 功能：三维 FacetEB 场景的参数反演（2026-12-03，最小可行版）：引擎残差 + 引擎内切线敏感度
//       （control.facetSensitivity）的 Levenberg–Marquardt，后验用 Laplace 近似。
// 参数：对整个场景的四个量做乘性缩放（与引擎敏感度的定义一致：每个面元的参数乘 (1 ± h)）——
//       叶片 Vcmax、Ball-Berry 斜率（Vegetation 材料的 Vcmax / m），土壤表面阻抗、土壤导热率
//       （Soil 材料的 rss / lambdas）。反演变量 x = ln(缩放系数)，先验 x ~ N(0, ln(priorFactor)²)。
// 观测：逐节点的类别均值（叶片 = 面元编号 < leafFacetCount，地面 = 其余；几何法向侧、面积加权，
//       与引擎 faceteb_run.json 的 sensitivity.classMeans 口径相同）：温度、光照/阴影部分温度、潜热、显热、
//       净辐射、表面热通量。来源可以是测站/塔/影像统计，也可以是 OSSE 的合成值。
// 健壮优先：引擎某次试探失败只拒绝该步（加大阻尼）；GPU 敏感度不可用时退回有限差分并标注；
//       节点未收敛（退出码 2）照常使用并在 warnings 里记录；任何时候都保留最后一次被接受的估计。
//       2026-12-05：单次评估里的任何异常（清理目录被占用、写工程失败、结果文件截断）都转成“该步失败”而不是让整个反演抛出；
//       临时目录清理失败只忽略；每接受一步就把当前估计原子写入 inversion.json（partial: true），中途失败也有结果；
//       非 ASCII 路径经 options.prepareRun（server.mjs 传入 ascii-path.mjs 的 prepareAsciiRun）给引擎纯 ASCII 别名；
//       正在运行的引擎子进程登记在 activeEngines，服务关闭/重置时由 stopFacetInversionEngines() 结束。
// 关系：server.mjs 的 /api/inversion3d/* 负责准备冻结输入（与 /api/run 相同的运行时场景）并调用 runFacetInversion。
// ==========================================================================
import { spawn } from 'node:child_process'
import { closeSync, fstatSync, mkdirSync, openSync, readFileSync, readSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { canReadForwardResult, engineProjectSection } from './engine-project.mjs'
import { FACET_INVERSION_PRIOR, SCENE_FALLBACKS, soilVolumeFraction } from '../src/renderer/src/param-defaults.js'
import { normalizeSoilMoisture } from '../src/renderer/src/project-schema.js'

// 正在运行的反演引擎子进程（服务关闭或重置时结束它们）。
const activeEngines = new Set()
// 作用：结束全部反演引擎子进程（同步发出 taskkill；Windows 结束整棵进程树）。
export function stopFacetInversionEngines() {
  for (const child of [...activeEngines]) {
    try {
      if (process.platform === 'win32') spawn('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true }).on('error', () => child.kill())
      else child.kill('SIGKILL')
    } catch { /* already gone */ }
  }
}

// 作用：删除临时目录；被杀毒软件/索引器短暂占用时重试，最终失败也只忽略（多留一个目录不影响结果）。
function removeQuietly(path) {
  try { rmSync(path, { recursive: true, force: true, maxRetries: 3, retryDelay: 200 }) } catch { /* ignore */ }
}

// 作用：先写临时文件再改名，读取方不会读到半截 JSON。
function writeJsonAtomic(path, value) {
  const temporary = `${path}.tmp`
  writeFileSync(temporary, JSON.stringify(value, null, 1), 'utf8')
  for (let attempt = 0; ; attempt += 1) {
    try { renameSync(temporary, path); return } catch (error) {
      if (attempt >= 4 || !['EPERM', 'EBUSY', 'EACCES'].includes(error?.code)) { removeQuietly(temporary); throw error }
    }
  }
}

// 可反演参数：引擎敏感度名（null 表示无引擎内切线，自动用有限差分补列，形成混合雅可比）、材料类型、材料参数键。
export const INVERSION_PARAMETERS = {
  vcmax: { engine: 'leaf.vcmax', label: '叶片 Vcmax', unit: 'µmol m⁻² s⁻¹', materialType: 'Vegetation', key: 'Vcmax' },
  ballBerrySlope: { engine: 'leaf.ballBerrySlope', label: '气孔斜率 m', unit: '-', materialType: 'Vegetation', key: 'm' },
  surfaceResistance: { engine: 'ground.surfaceResistance', label: '土壤表面阻抗', unit: 's m⁻¹', materialType: 'Soil', key: 'rss' },
  thermalConductivity: { engine: 'ground.thermalConductivity', label: '土壤导热率', unit: 'W m⁻¹ K⁻¹', materialType: 'Soil', key: 'lambdas' },
  // 2026-12-16：土壤含水量联动缩放（Soil 材质 SMC + BSM 光谱 SMC，同时驱动 Sellers 阻抗、Johansen 热物性与 BSM 光学/热红外发射率）。
  soilMoisture: { engine: null, label: '土壤含水量 SMC', unit: 'm³ m⁻³', materialType: 'Soil', key: 'SMC', affectsBsm: true }
}
// process/faceteb_T=*.bin 每侧 7 个 float32 的顺序（与 faceteb_T=*.json 的 fields 一致）。
const RECORD_OFFSET = { latentHeat: 0, sensibleHeat: 1, surfaceHeatFlux: 2, temperature: 3, netRadiation: 4, sunlitTemperature: 5, shadedTemperature: 6 }
export const OBSERVATION_FIELDS = Object.keys(RECORD_OFFSET)
const FIELD_ALIASES = { t: 'temperature', tsun: 'sunlitTemperature', tsh: 'shadedTemperature', le: 'latentHeat', h: 'sensibleHeat',
  rn: 'netRadiation', g: 'surfaceHeatFlux' }
// 2026-12-16：新增 scene（全场景面积加权均值，兼容通量塔/大视场辐射计观测；别名 all/total/tower）。
const CLASS_ALIASES = { leaf: 'leaf', leaves: 'leaf', object: 'leaf', objects: 'leaf', canopy: 'leaf',
  ground: 'ground', soil: 'ground', scene: 'scene', all: 'scene', total: 'scene', tower: 'scene' }
// 按字段名识别需要温度处理的观测。
const isTemperature = (field) => /temperature/i.test(field)
const LN_BOUND = Math.log(10)

// ---------- 观测 ----------
// 作用：把数组或 CSV 文本（列：node,class,field,value[,sigma]）规整为观测列表。不合法的行跳过并记警告，不抛错。
// node 可为引擎节点号（meteo 行号，如 23）或时间标记（如 DOY214_11-50）；sigma 缺省：温度 0.5 K，通量 20 W m⁻²。
export function parseObservations(input) {
  const warnings = []
  let rows = input
  if (typeof input === 'string') {
    const lines = input.split(/\r?\n/).map((line) => line.trim()).filter((line) => line && !line.startsWith('#'))
    // 仅当第 4 列不是数值/科学计数法/NaN/Inf 时才视为表头行，避免 3.0e+02 或 nan 被误判为表头导致全部观测错位。
    const firstValue = (lines[0]?.split(/[,\t;]/)[3] || '').trim()
    const isHeaderRow = Boolean(lines.length && firstValue !== '' && !/^([+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?|nan|[+-]?inf(inity)?)$/i.test(firstValue))
    const header = isHeaderRow ? lines.shift().split(/[,\t;]/).map((x) => x.trim().toLowerCase()) : ['node', 'class', 'field', 'value', 'sigma']
    rows = lines.map((line) => Object.fromEntries(line.split(/[,\t;]/).map((cell, i) => [header[i] || `c${i}`, cell.trim()])))
  }
  if (!Array.isArray(rows)) return { observations: [], warnings: ['观测须为数组或 CSV 文本'] }
  const observations = []
  rows.forEach((row, index) => {
    const where = `第 ${index + 1} 条观测`
    const cls = CLASS_ALIASES[String(row?.class ?? '').trim().toLowerCase()]
    const rawField = String(row?.field ?? '').trim()
    const field = OBSERVATION_FIELDS.includes(rawField) ? rawField : FIELD_ALIASES[rawField.toLowerCase()]
    const value = Number(row?.value)
    const node = row?.node === undefined || row?.node === null || String(row.node).trim() === '' ? null
      : /^-?\d+$/.test(String(row.node).trim()) ? Number(row.node) : String(row.node).trim()
    if (!cls) { warnings.push(`${where}：class 须为 leaf、ground 或 scene，已跳过`); return }
    if (!field) { warnings.push(`${where}：field 须为 ${OBSERVATION_FIELDS.join('、')} 之一，已跳过`); return }
    if (!Number.isFinite(value)) { warnings.push(`${where}：value 不是数值，已跳过`); return }
    if (node === null) { warnings.push(`${where}：缺少 node，已跳过`); return }
    let sigma = Number(row?.sigma)
    if (!(sigma > 0)) sigma = isTemperature(field) ? 0.5 : 20
    observations.push({ node, class: cls, field, value, sigma })
  })
  return { observations, warnings }
}

// ---------- 工程缩放 ----------
// 与 models/engine/shared/physics/unified_exchange.h（§1.14、§1.16）与 facetrtcore.cpp loadSoilParameters 同一公式：
// 2.3.0 起 Soil 材质缺省启用 Sellers 土壤表面阻抗与 Johansen 土壤热物性，引擎会用含水量算出的有效值覆盖 params.rss / params.lambdas。
// 反演缩放土壤参数时，必须以该有效值为基准并显式切为 constant（且保持 Johansen 的体积热容 cs·rhos 不变），否则试探步缩放会被引擎覆盖失效。
export function sellersSoilResistance(moisture, saturatedMoisture) {
  const sat = Number.isFinite(saturatedMoisture) ? Math.max(saturatedMoisture, 1e-6) : 1e-6
  const theta = Number.isFinite(moisture) ? moisture : 0
  const sr = Math.max(0, Math.min(1, theta / sat))
  return Math.exp(8.206 - 4.255 * sr)
}
// 以饱和及当前含水量估计 Johansen 土壤热参数。
export function johansenSoilThermal(saturatedMoisture, moisture) {
  const n = Math.max(0.2, Math.min(0.7, Number.isFinite(saturatedMoisture) ? saturatedMoisture : 0.45))
  const theta = Number.isFinite(moisture) ? Math.max(0, Math.min(n, moisture)) : 0
  const rhoB = (1 - n) * 2700
  const lambdaDry = (0.135 * rhoB + 64.7) / (2700 - 0.947 * rhoB)
  const lambdaSat = Math.pow(3, 1 - n) * Math.pow(0.57, n)
  const sr = theta / n
  const ke = sr > 0.05 ? Math.max(0, Math.min(1, 0.7 * Math.log10(sr) + 1)) : 0
  return {
    conductivity: lambdaDry + ke * (lambdaSat - lambdaDry),
    volumetricCapacity: (1 - n) * 2e6 + theta * 4.186e6
  }
}
// 材料和反演参数表均用 m³/m³；旧工程在进入求解前只迁移一次。
function soilMoistureFraction(params) {
  return soilVolumeFraction(params?.SMC, SCENE_FALLBACKS.soilMoistureFraction, 'SMC')
}
// 反演基准保留原有的饱和含水量保护下限。
function soilSaturatedFraction(params) {
  return Math.max(0.05, soilVolumeFraction(params?.Satwater, SCENE_FALLBACKS.saturatedMoisture, 'Satwater'))
}
// 兼容新旧字段，判断材料是否指定常数方法。
function soilMethodIsConstant(params, canonicalKey, legacyKey) {
  const raw = String(params?.[canonicalKey] ?? params?.[legacyKey] ?? '').trim().toLowerCase()
  return raw === 'constant'
}

// 作用：返回乘过缩放系数的 seproject 副本；同时报告每个参数实际改到了哪些材料/光谱（原值 → 新值，及为使缩放生效写入的方法覆盖）。
export function scaleProject(seproject, parameters, x) {
  const project = structuredClone(seproject)
  const configuration = engineProjectSection(project, 'faceteb')?.configuration
  if (!configuration) throw new Error('冻结工程里没有 faceteb 配置')
  normalizeSoilMoisture(configuration)
  const touched = {}
  // 先处理 soilMoisture，确保若同时反演 soilMoisture 与 surfaceResistance/thermalConductivity，后者在缩放后的含水量上计算 Sellers/Johansen 基准。
  const order = parameters.map((name, i) => ({ name, i })).sort((a, b) => (a.name === 'soilMoisture' ? -1 : b.name === 'soilMoisture' ? 1 : a.i - b.i))
  for (const { name, i } of order) {
    const spec = INVERSION_PARAMETERS[name]
    const scale = Math.exp(x[i])
    touched[name] = []
    if (name === 'soilMoisture') {
      // 只缩放体积分数；反演的可行域不等于一般输入的单位范围。
      const scaleSmc = (rawValue) => {
        const original = soilMoistureFraction({ SMC: rawValue })
        return { original, value: Math.max(0.01, Math.min(0.7, original * scale)) }
      }
      for (const material of configuration.materials || []) {
        if (material.type !== 'Soil' || !material.params) continue
        const { original, value } = scaleSmc(material.params.SMC)
        material.params.SMC = value
        touched[name].push({ material: material.name, original, value })
      }
      for (const spectrum of configuration.spectra || []) {
        if (String(spectrum?.model || '').toUpperCase() !== 'BSM' || !spectrum.params) continue
        const { original, value } = scaleSmc(spectrum.params.SMC)
        spectrum.params.SMC = value
        touched[name].push({ spectrum: spectrum.name, original, value })
      }
      continue
    }
    for (const material of configuration.materials || []) {
      if (material.type !== spec.materialType || !material.params) continue
      // 木质（energyModel=wood）不参与：引擎敏感度对叶片/地面面元以外的材料不起作用。
      if (material.energyModel && material.energyModel !== '' && spec.materialType === 'Vegetation') continue
      const params = material.params
      let original = Number(params[spec.key])
      let methodOverrides = null
      let sourceMethod = null
      if (name === 'surfaceResistance' && !soilMethodIsConstant(params, 'soilResistanceMethod', 'rssMethod')) {
        original = sellersSoilResistance(soilMoistureFraction(params), soilSaturatedFraction(params))
        params.soilResistanceMethod = 'constant'
        delete params.rssMethod
        methodOverrides = { soilResistanceMethod: 'constant' }
        sourceMethod = 'sellers'
      } else if (name === 'thermalConductivity' && !soilMethodIsConstant(params, 'soilThermalMethod', 'thermalMethod')) {
        const thermal = johansenSoilThermal(soilSaturatedFraction(params), soilMoistureFraction(params))
        original = thermal.conductivity
        const csRaw = Number(params.cs)
        const cs = Number.isFinite(csRaw) && csRaw >= 1 ? csRaw : 1180
        const rhos = thermal.volumetricCapacity / cs
        params.soilThermalMethod = 'constant'
        delete params.thermalMethod
        params.cs = cs
        params.rhos = rhos
        methodOverrides = { soilThermalMethod: 'constant', cs, rhos }
        sourceMethod = 'johansen'
      }
      if (!Number.isFinite(original) || !(original > 0)) continue
      params[spec.key] = original * scale
      touched[name].push({
        material: material.name, original, value: original * scale,
        ...(sourceMethod ? { sourceMethod } : {}),
        ...(methodOverrides ? { methodOverrides } : {})
      })
    }
  }
  return { project, touched }
}

// ---------- 结果读取 ----------
// 读满 count 个 float32；文件截断时抛出带原因的错误（原先缺失部分静默读成 0 并进入均值）。
function readFloat32(file, offset, count) {
  const buffer = Buffer.alloc(count * 4)
  const fd = openSync(file, 'r')
  try {
    const size = fstatSync(fd).size
    if (offset + buffer.length > size) throw new Error(`结果文件被截断：${file}（需要 ${offset + buffer.length} 字节，实际 ${size}）`)
    let read = 0
    while (read < buffer.length) {
      const count = readSync(fd, buffer, read, buffer.length - read, offset + read)
      if (count <= 0) throw new Error(`结果文件读取不完整：${file}`)
      read += count
    }
  } finally { closeSync(fd) }
  return new Float32Array(buffer.buffer, buffer.byteOffset, count)
}

// 作用：面元面积与叶片面元数（由 faceteb.json 的 vertexPositions 描述符读取）。
export function facetGeometry(outDir) {
  const descriptor = JSON.parse(readFileSync(join(outDir, 'faceteb.json'), 'utf8'))
  const count = Number(descriptor.facetCount)
  const leafCount = Number(descriptor.leafFacetCount)
  const v = descriptor.vertexPositions
  if (!v || typeof v !== 'object' || !v.file) throw new Error('faceteb.json 不是二进制格式（需要 control.facetOutputFormat = binary）')
  const p = readFloat32(join(outDir, v.file), Number(v.offset), count * 9)
  const area = new Float64Array(count)
  for (let f = 0; f < count; f++) {
    const o = f * 9
    const ax = p[o + 3] - p[o], ay = p[o + 4] - p[o + 1], az = p[o + 5] - p[o + 2]
    const bx = p[o + 6] - p[o], by = p[o + 7] - p[o + 1], bz = p[o + 8] - p[o + 2]
    area[f] = 0.5 * Math.hypot(ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx)
  }
  return { count, leafCount, area }
}

// 作用：逐节点类别均值（叶片/地面/全场景，几何法向侧，面积加权）及引擎给出的 d/d ln θ 类别均值。
export function readRun(outDir, parameters, geometry = facetGeometry(outDir)) {
  const index = JSON.parse(readFileSync(join(outDir, 'faceteb_run.json'), 'utf8'))
  const { count, leafCount, area } = geometry
  let totalLeafArea = 0, totalGroundArea = 0
  for (let f = 0; f < leafCount; f++) totalLeafArea += area[f]
  for (let f = leafCount; f < count; f++) totalGroundArea += area[f]
  const totalSceneArea = totalLeafArea + totalGroundArea
  const nodes = []
  for (const completed of index.completed || []) {
    const data = readFloat32(join(outDir, 'process', `faceteb_T=${completed.token}.bin`), 0, count * 14)
    const means = { leaf: {}, ground: {}, scene: {} }
    for (const [cls, from, to] of [['leaf', 0, leafCount], ['ground', leafCount, count], ['scene', 0, count]]) {
      for (const [field, offset] of Object.entries(RECORD_OFFSET)) {
        let sum = 0, weight = 0
        for (let f = from; f < to; f++) {
          const value = data[f * 14 + offset]
          if (Number.isFinite(value)) { sum += value * area[f]; weight += area[f] }
        }
        means[cls][field] = weight > 0 ? sum / weight : NaN
      }
    }
    let sensitivity = null
    if (completed.sensitivity?.parameters && parameters) {
      sensitivity = parameters.map((name) => {
        const engineName = INVERSION_PARAMETERS[name]?.engine
        if (!engineName) return null
        const entry = completed.sensitivity.parameters.find((p) => p.parameter === engineName)
        if (!entry) return null
        const sceneMean = {}
        if (totalSceneArea > 0) {
          for (const field of OBSERVATION_FIELDS) {
            const lv = Number(entry.objectMean?.[field])
            const gv = Number(entry.groundMean?.[field])
            const lOk = totalLeafArea > 0 && Number.isFinite(lv)
            const gOk = totalGroundArea > 0 && Number.isFinite(gv)
            const w = (lOk ? totalLeafArea : 0) + (gOk ? totalGroundArea : 0)
            if (w > 0) sceneMean[field] = ((lOk ? totalLeafArea * lv : 0) + (gOk ? totalGroundArea * gv : 0)) / w
          }
        }
        return { leaf: entry.objectMean, ground: entry.groundMean, scene: sceneMean }
      })
    }
    nodes.push({ node: completed.node, token: completed.token, converged: completed.converged !== false,
      unconvergedFraction: completed.unconvergedFraction, means, sensitivity })
  }
  return { nodes, status: index.status, geometry }
}

// ---------- 小型线性代数 ----------
export function solve(matrix, rhs) {
  const n = rhs.length
  const a = matrix.map((row, i) => [...row, rhs[i]])
  for (let c = 0; c < n; c++) {
    let pivot = c
    for (let r = c + 1; r < n; r++) if (Math.abs(a[r][c]) > Math.abs(a[pivot][c])) pivot = r
    if (!(Math.abs(a[pivot][c]) > 1e-300)) throw new Error('法方程奇异')
    ;[a[c], a[pivot]] = [a[pivot], a[c]]
    for (let r = 0; r < n; r++) {
      if (r === c) continue
      const f = a[r][c] / a[c][c]
      for (let k = c; k <= n; k++) a[r][k] -= f * a[c][k]
    }
  }
  return a.map((row, i) => row[n] / row[i])
}
// 逐列求解单位基向量对应的线性系统得到逆矩阵。
export function inverse(matrix) {
  const n = matrix.length
  return Array.from({ length: n }, (_, j) => solve(matrix, Array.from({ length: n }, (_, i) => (i === j ? 1 : 0))))
    .reduce((out, column, j) => { column.forEach((v, i) => { out[i][j] = v }); return out }, Array.from({ length: n }, () => new Array(n).fill(0)))
}

// ---------- 引擎调用 ----------
// prepareRun（可选）：给非 ASCII 路径建别名并改写运行工程，返回 { engine, args, cwd, attach(child), dispose() }。
function runEngine({ engine, input, signal, timeoutMs, prepareRun }) {
  return new Promise((resolveRun) => {
    let stderr = '', stdout = '', timer = null, settled = false
    let launch = null
    try { launch = prepareRun ? prepareRun({ engine, args: [input], cwd: dirname(engine), runInput: input }) : null } catch { launch = null }
    let child
    try {
      child = spawn(launch?.engine || engine, launch?.args || [input], { cwd: launch?.cwd || dirname(engine), windowsHide: true,
        env: { ...process.env, STREAM_ENGINE_FACET_STEP_SYNC: '0' }, stdio: ['ignore', 'pipe', 'pipe'] })
    } catch (error) {
      try { launch?.dispose() } catch {}
      resolveRun({ code: -1, stderr: error.message, stdout: '' })
      return
    }
    activeEngines.add(child)
    try { launch?.attach(child) } catch {}
    const mapText = launch?.mapText || ((text) => text)
    // 只结算一次并撤销定时器和进程登记。
    const finish = (result) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      activeEngines.delete(child)
      signal?.removeEventListener('abort', kill)
      resolveRun({ ...result, stderr: mapText(result.stderr || ''), stdout: mapText(result.stdout || '') })
    }
    // 按平台停止引擎，Windows 同时终止其子进程。
    const kill = () => {
      try {
        if (process.platform === 'win32') spawn('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true }).on('error', () => child.kill())
        else child.kill('SIGKILL')
      } catch { /* already gone */ }
    }
    signal?.addEventListener('abort', kill)
    // 超时：结束进程树，并等它真正退出（close）再返回，避免下一次运行与仍在退出的引擎同时读写同一目录。
    if (timeoutMs > 0) timer = setTimeout(() => {
      kill()
      const fallback = setTimeout(() => finish({ code: -1, timedOut: true, stderr, stdout }), 10000)
      fallback.unref?.()
      child.once('close', () => { clearTimeout(fallback); finish({ code: -1, timedOut: true, stderr, stdout }) })
    }, timeoutMs)
    child.stdout.on('data', (chunk) => { stdout = (stdout + chunk).slice(-4000) })
    child.stderr.on('data', (chunk) => { stderr = (stderr + chunk).slice(-4000) })
    child.on('error', (error) => { if (child.pid === undefined) finish({ code: -1, stderr: error.message, stdout }) })
    child.on('close', (code) => finish({ code, stderr, stdout }))
  })
}

// ---------- 一次正向运行 ----------
// 作用：按缩放系数 x 写工程并运行 FacetEB，读取逐节点类别均值（sensitivity 为真时同时读引擎切线）。
// 引擎只接受名为 seproject.json 的输入，且相对路径（位置文件、OBJ 副本）相对它所在目录：
// 每次运行就地改写 inputDir/seproject.json（运行是串行的），结束时恢复原文件（originalText）。
export async function runFacetForward({ engine, inputDir, seproject, originalText, dir, parameters, x, sensitivity = false, lean = true,
  couplingIterations = 30, sensitivityIterations = 24, geometry = null, signal, timeoutMs = 0, prepareRun = null }) {
  removeQuietly(dir)
  mkdirSync(join(dir, 'out'), { recursive: true })
  const { project, touched } = scaleProject(seproject, parameters, x)
  const cfg = engineProjectSection(project, 'faceteb').configuration
  cfg.outDir = join(dir, 'out')
  cfg.meteo.path = join(inputDir, 'meteo.txt')
  cfg.control.facetOutputFormat = 'binary'
  cfg.control.couplingIterations = couplingIterations
  const engineSensitivityParams = parameters.map((name) => INVERSION_PARAMETERS[name]?.engine).filter(Boolean)
  if (sensitivity && engineSensitivityParams.length) {
    cfg.control.facetSensitivity = engineSensitivityParams.join(',')
    cfg.control.facetSensitivityIterations = Math.round(Number(sensitivityIterations) || 24)
    cfg.control.facetSensitivityStep = 0.05
  } else delete cfg.control.facetSensitivity
  cfg.sensor.energyProcess = true
  if (lean) { cfg.sensor.image = false; cfg.sensor.radiationProcess = false }
  const file = join(inputDir, 'seproject.json')
  writeFileSync(file, JSON.stringify(project), 'utf8')
  const started = Date.now()
  let result
  try { result = await runEngine({ engine, input: file, signal, timeoutMs, prepareRun }) } finally {
    try { writeFileSync(file, originalText, 'utf8') } catch { /* 下一次运行会整体改写该文件 */ }
  }
  const seconds = (Date.now() - started) / 1000
  if (!canReadForwardResult(result.code)) {
    const reason = result.timedOut ? '超时' : `引擎退出码 ${result.code}：${String(result.stderr || result.stdout).trim().split(/\r?\n/).slice(-3).join(' ')}`
    return { ok: false, reason, aborted: signal?.aborted, seconds, dir }
  }
  try {
    const run = readRun(cfg.outDir, sensitivity ? parameters : null, geometry || facetGeometry(cfg.outDir))
    return { ok: true, run, seconds, exitCode: result.code, touched, dir }
  } catch (error) {
    return { ok: false, reason: `读取结果失败：${error.message}`, seconds, dir }
  }
}

// ---------- 反演主循环 ----------
// options: { engine, inputDir（含 seproject.json 与 meteo.txt 的冻结输入）, outputDir, parameters, observations,
//   priorFactor（缺省 2，范围 1.05–10）, maxRuns（缺省 10）, couplingIterations（缺省 max(工程值, 30)）, sensitivityIterations（24）,
//   finalForward（缺省 true：用估计值按原传感器设置再跑一次完整正向，产品放 analysis/）, timeoutMs, signal, log(text), progress(state) }
export async function runFacetInversion(options) {
  const { engine, inputDir, outputDir } = options
  const log = options.log || (() => {})
  const progress = options.progress || (() => {})
  const warnings = []
  const parameters = (options.parameters || []).filter((name) => INVERSION_PARAMETERS[name])
  if (!parameters.length) throw new Error(`至少选择一个反演参数（${Object.keys(INVERSION_PARAMETERS).join('、')}）`)
  const parsed = parseObservations(options.observations || [])
  warnings.push(...parsed.warnings)
  if (!parsed.observations.length) throw new Error('没有可用的观测')
  // 2026-12-08 参数统一：先验倍数缺省 2，有效范围 1.05–10（与面板 facet-inversion-panel.js 同一定义）；越界时截到范围内并登记 warning。
  const requestedPrior = Number(options.priorFactor) || FACET_INVERSION_PRIOR.default
  const priorFactor = Math.max(FACET_INVERSION_PRIOR.min, Math.min(FACET_INVERSION_PRIOR.max, requestedPrior))
  if (priorFactor !== requestedPrior)
    warnings.push(`先验倍数 priorFactor ${requestedPrior} 超出 ${FACET_INVERSION_PRIOR.min}–${FACET_INVERSION_PRIOR.max}，已按 ${priorFactor} 计算`)
  const priorSigma = Math.log(priorFactor)
  const maxRuns = Math.max(2, Math.min(60, Math.round(Number(options.maxRuns) || 10)))
  const originalText = readFileSync(join(inputDir, 'seproject.json'), 'utf8')
  const seproject = JSON.parse(originalText)
  const configuration = engineProjectSection(seproject, 'faceteb')?.configuration
  if (!configuration) throw new Error('冻结工程不是 FacetEB 模式')
  normalizeSoilMoisture(configuration, (message) => warnings.push(message))
  const couplingIterations = Math.max(Number(configuration.control?.couplingIterations) || 0, Math.round(Number(options.couplingIterations) || 30))
  const n = parameters.length
  let useSensitivity = options.finiteDifference !== true
  let runCount = 0
  let geometry = null
  mkdirSync(outputDir, { recursive: true })

  // 一次引擎运行：写缩放后的工程 → 运行 → 读类别均值（和敏感度）。任何失败（包括异常）都返回 { ok: false, reason }。
  const evaluate = async (x, tag, { sensitivity = useSensitivity, lean = true } = {}) => {
    if (options.signal?.aborted) return { ok: false, reason: '已停止', aborted: true }
    runCount += 1
    let r
    try {
      r = await runFacetForward({ engine, inputDir, seproject, originalText, dir: join(outputDir, tag), parameters, x,
        sensitivity, lean, couplingIterations, sensitivityIterations: options.sensitivityIterations, geometry,
        signal: options.signal, timeoutMs: options.timeoutMs, prepareRun: options.prepareRun })
    } catch (error) {
      return { ok: false, reason: `运行准备或读取失败：${error.message}`, aborted: options.signal?.aborted, dir: join(outputDir, tag) }
    }
    if (r.ok) geometry ||= r.run.geometry
    return r
  }

  // 观测与运行结果对应：返回 y、逐列雅可比 J（缺列时记录 missingCols 供混合有限差分补列）及匹配观测。
  const assemble = (run) => {
    const y = [], used = []
    const rows = []
    for (const obs of parsed.observations) {
      const node = run.nodes.find((item) => item.node === obs.node || item.token === obs.node)
      if (!node) continue
      const value = node.means[obs.class]?.[obs.field]
      if (!Number.isFinite(value)) continue
      used.push(obs)
      y.push(value)
      rows.push(node.sensitivity)
    }
    const missingCols = []
    const J = used.map(() => new Array(n).fill(0))
    for (let p = 0; p < n; p++) {
      let colOk = rows.length > 0
      for (let i = 0; i < rows.length; i++) {
        const entry = rows[i]?.[p]
        const raw = entry?.[used[i].class]?.[used[i].field]
        if (!entry || !Number.isFinite(Number(raw))) { colOk = false; break }
        J[i][p] = Number(raw)
      }
      if (!colOk) missingCols.push(p)
    }
    return { y, J, missingCols, hasEngineCols: missingCols.length < n, used }
  }
  // 分开累计按观测误差加权的残差项和先验项。
  const costOf = (x, y, used) => {
    let co = 0, cb = 0
    used.forEach((obs, i) => { co += ((y[i] - obs.value) / obs.sigma) ** 2 })
    x.forEach((v) => { cb += (v / priorSigma) ** 2 })
    return { total: co + cb, observation: co, background: cb }
  }
  // 有限差分雅可比（全部列，或混合雅可比时仅补 missingCols；步长 0.05）。
  const finiteJacobian = async (x, base, used, tag, cols = null, seed = null) => {
    const h = 0.05
    const J = seed ? seed.map((row) => [...row]) : used.map(() => new Array(n).fill(0))
    const targets = cols ? cols : Array.from({ length: n }, (_, p) => p)
    for (const p of targets) {
      const xp = [...x]; xp[p] += h
      const r = await evaluate(xp, `${tag}-fd${p}`, { sensitivity: false })
      if (r.ok) removeQuietly(r.dir)
      if (!r.ok) { warnings.push(`有限差分列 ${parameters[p]} 失败（${r.reason}），该列取 0`); continue }
      const a = assemble(r.run)
      used.forEach((obs, i) => {
        const j = a.used.indexOf(obs)
        if (j >= 0) J[i][p] = (a.y[j] - base[i]) / h
      })
    }
    return J
  }
  const hasNativeSensitivity = parameters.some((name) => Boolean(INVERSION_PARAMETERS[name]?.engine))
  const hasFdOnlyParam = parameters.some((name) => !INVERSION_PARAMETERS[name]?.engine)
  let usedFullFdRefresh = false
  // 有缺列时用有限差分补齐引擎切线生成的雅可比。
  const resolveJacobian = async (assembledRun, xCur, yCur, usedObs, tag) => {
    if (!assembledRun.missingCols.length) return assembledRun.J
    return finiteJacobian(xCur, yCur, usedObs, tag, assembledRun.missingCols, assembledRun.J)
  }
  // 按切线与差分的实际使用情况标记求导方式。
  const jacobianLabel = () => {
    if (!useSensitivity || !hasNativeSensitivity) return 'finite-difference'
    if (hasFdOnlyParam || usedFullFdRefresh) return 'hybrid'
    return 'engine-tangent'
  }

  // 背景运行（x = 0）。敏感度失败时退回有限差分重试一次。
  log(`三维反演：参数 ${parameters.map((p) => INVERSION_PARAMETERS[p].label).join('、')}；观测 ${parsed.observations.length} 条；先验倍数 ${Math.exp(priorSigma).toFixed(2)}；最多 ${maxRuns} 次引擎运行`)
  let x = new Array(n).fill(0)
  let current = await evaluate(x, 'iter-00')
  if (!current.ok && useSensitivity && !current.aborted) {
    warnings.push(`引擎内切线敏感度不可用（${current.reason}），改用有限差分雅可比（每次迭代多 ${n} 次运行）`)
    log(warnings.at(-1))
    useSensitivity = false
    current = await evaluate(x, 'iter-00')
  }
  if (!current.ok) throw new Error(`背景运行失败：${current.reason}`)
  let assembled = assemble(current.run)
  const unmatched = parsed.observations.length - assembled.used.length
  if (unmatched) warnings.push(`${unmatched} 条观测没有对应的节点或数值，未使用（可用节点：${current.run.nodes.map((node) => `${node.node}/${node.token}`).join('、')}）`)
  if (!assembled.used.length) throw new Error('观测与模拟节点都对不上（检查 node 是否为引擎节点号或时间标记）')
  const used = assembled.used
  const background = { y: assembled.y, cost: costOf(x, assembled.y, used) }
  let J = await resolveJacobian(assembled, x, assembled.y, used, 'iter-00')
  let y = assembled.y
  let cost = background.cost
  // 提取没有达到收敛条件的节点编号。
  const nonConverged = (run) => run.nodes.filter((node) => !node.converged).map((node) => node.node)
  // 将未收敛节点连同试探标记写入警告。
  const flagNodes = (run, tag) => { const bad = nonConverged(run); if (bad.length) warnings.push(`${tag}：节点 ${bad.join('、')} 未收敛，结果照常使用`) }
  flagNodes(current.run, '背景运行')
  removeQuietly(current.dir)
  const history = [{ run: 0, x: [...x], cost: cost.total, accepted: true, seconds: current.seconds }]
  // 每接受一步就把当前估计原子写入 inversion.json（partial: true）：反演中途失败、被停止或服务退出时，
  // 最后一次被接受的估计仍在盘上（2026-12-05）。写失败只记一次警告。
  let partialWarned = false
  // 原子保存最近接受的估计，支持中途停止后查看。
  const savePartial = (stage) => {
    try {
      writeJsonAtomic(join(outputDir, 'inversion.json'), {
        kind: 'stream-facet-inversion', schemaVersion: 1, partial: true, stage, runs: runCount,
        jacobian: jacobianLabel(),
        parameters: parameters.map((name, i) => ({ parameter: name, label: INVERSION_PARAMETERS[name].label, scale: Math.exp(x[i]), lnScale: x[i] })),
        cost: { background: background.cost, analysis: cost }, history, warnings,
        note: '中间结果：反演尚未结束（或未正常结束）；这是最后一次被接受的估计，没有后验协方差'
      })
    } catch (error) {
      if (!partialWarned) warnings.push(`中间结果未能写入 inversion.json：${error.message}`)
      partialWarned = true
    }
  }
  savePartial('background')
  progress({ phase: 'iterating', runs: runCount, cost: cost.total, scales: x.map(Math.exp) })
  log(`背景：J = ${cost.total.toFixed(3)}（观测项 ${cost.observation.toFixed(3)}），用时 ${current.seconds.toFixed(1)} s`)

  let lambda = 1e-2
  let stop = 'max-runs'
  let consecutiveRejects = 0
  let fdRefreshedAtCurrent = false
  const W = used.map((obs) => 1 / obs.sigma ** 2)
  // 由雅可比和误差权重构造正规矩阵。
  const normal = (Jm) => {
    const H = Array.from({ length: n }, () => new Array(n).fill(0))
    for (let i = 0; i < used.length; i++) for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) H[a][b] += Jm[i][a] * W[i] * Jm[i][b]
    for (let a = 0; a < n; a++) H[a][a] += 1 / priorSigma ** 2
    return H
  }
  while (runCount < maxRuns) {
    if (options.signal?.aborted) { stop = 'stopped'; break }
    const H = normal(J)
    const g = new Array(n).fill(0)
    for (let i = 0; i < used.length; i++) for (let a = 0; a < n; a++) g[a] += J[i][a] * W[i] * (y[i] - used[i].value)
    for (let a = 0; a < n; a++) g[a] += x[a] / priorSigma ** 2
    let delta
    try { delta = solve(H.map((row, a) => row.map((v, b) => (a === b ? v * (1 + lambda) : v))), g.map((v) => -v)) } catch (error) { stop = 'singular'; warnings.push(`法方程求解失败：${error.message}`); break }
    const proposal = x.map((v, i) => Math.max(-LN_BOUND, Math.min(LN_BOUND, v + delta[i])))
    const step = Math.max(...proposal.map((v, i) => Math.abs(v - x[i])))
    if (step < 1e-3) { stop = 'converged'; break }
    // 线性模型预测的代价下降（Marquardt 判据 ρ）。
    const d = proposal.map((v, i) => v - x[i])
    const predicted = -2 * d.reduce((s, v, i) => s + v * g[i], 0) - d.reduce((s, v, a) => s + v * H[a].reduce((t, h, b) => t + h * d[b], 0), 0)
    const tag = `iter-${String(runCount).padStart(2, '0')}`
    const trial = await evaluate(proposal, tag)
    if (!trial.ok) {
      if (trial.aborted) { stop = 'stopped'; break }
      warnings.push(`第 ${runCount} 次运行失败（${trial.reason}），拒绝该步并加大阻尼`)
      log(warnings.at(-1))
      history.push({ run: runCount, x: proposal, cost: null, accepted: false, failed: trial.reason })
      lambda *= 4
      if (lambda > 1e6) { stop = 'stalled'; break }
      continue
    }
    const a = assemble(trial.run)
    if (a.used.length !== used.length) {
      warnings.push(`第 ${runCount} 次运行缺少部分观测对应的数值，拒绝该步`)
      removeQuietly(trial.dir)
      lambda *= 4
      continue
    }
    const trialCost = costOf(proposal, a.y, used)
    const rho = predicted > 0 ? (cost.total - trialCost.total) / predicted : 0
    const accepted = trialCost.total < cost.total
    history.push({ run: runCount, x: proposal, cost: trialCost.total, accepted, rho, lambda, seconds: trial.seconds })
    log(`第 ${runCount} 次运行：J = ${trialCost.total.toFixed(3)} ${accepted ? '接受' : '拒绝'}（ρ = ${rho.toFixed(2)}，λ = ${lambda.toExponential(1)}），缩放 ${proposal.map((v) => Math.exp(v).toFixed(3)).join(' / ')}`)
    if (accepted) {
      flagNodes(trial.run, `第 ${runCount} 次运行`)
      const relative = (cost.total - trialCost.total) / Math.max(cost.total, 1e-12)
      x = proposal; y = a.y; cost = trialCost
      J = await resolveJacobian(a, x, y, used, tag)
      lambda = Math.max(1e-6, lambda * (rho > 0.75 ? 1 / 3 : rho > 0.25 ? 1 : 2))
      consecutiveRejects = 0
      fdRefreshedAtCurrent = false
      removeQuietly(trial.dir)
      progress({ phase: 'iterating', runs: runCount, cost: cost.total, scales: x.map(Math.exp) })
      savePartial(`run ${runCount}`)
      if (relative < 1e-3) { stop = 'converged'; break }
    } else {
      removeQuietly(trial.dir)
      consecutiveRejects += 1
      const plateauDelta = Math.abs(trialCost.total - cost.total) / Math.max(cost.total, 1e-12)
      // 2026-12-16：连续两次拒绝且代价值处于平缓极小值（相对变化 < 5e-4）时直接判收敛，避免冻结热历史切线导致的无效空转。
      if (consecutiveRejects >= 2 && plateauDelta < 5e-4) {
        stop = 'converged'
        log(`连续 ${consecutiveRejects} 步代价变化 < 0.05%（平缓极小值），停止迭代`)
        break
      }
      // 多节点强热历史耦合下若引擎切线连续两步指向非下降方向，且预算允许，做一次完整轨迹有限差分刷新雅可比。
      if (consecutiveRejects === 2 && useSensitivity && hasNativeSensitivity && !fdRefreshedAtCurrent &&
          step >= 5e-3 && runCount + n < maxRuns) {
        log('连续两步试探被拒，用完整轨迹有限差分刷新雅可比（计入跨节点土壤热历史耦合）')
        J = await finiteJacobian(x, y, used, `${tag}-refresh`)
        usedFullFdRefresh = true
        fdRefreshedAtCurrent = true
        consecutiveRejects = 0
        lambda = 1e-2
        continue
      }
      lambda *= 4
      if (lambda > 1e6) { stop = 'stalled'; break }
    }
  }

  // Laplace 后验：P = (Jᵀ R⁻¹ J + B⁻¹)⁻¹（雅可比取最后接受点的）。
  let posterior = null
  try { posterior = inverse(normal(J)) } catch (error) { warnings.push(`后验协方差不可用：${error.message}`) }
  const finalTouched = scaleProject(seproject, parameters, x).touched
  const convertedMethods = new Set()
  const estimates = parameters.map((name, i) => {
    const sigma = posterior ? Math.sqrt(Math.max(posterior[i][i], 0)) : null
    const scale = Math.exp(x[i])
    const atBound = Math.abs(x[i]) > LN_BOUND - 1e-6
    if (atBound) warnings.push(`${INVERSION_PARAMETERS[name].label} 的缩放到达边界（×${scale.toFixed(2)}），结果可疑`)
    const materials = finalTouched[name] || []
    if (!materials.length) warnings.push(`${INVERSION_PARAMETERS[name].label} 未匹配到可缩放的工程材质，该参数未生效`)
    for (const item of materials) if (item.sourceMethod) convertedMethods.add(item.sourceMethod)
    return { parameter: name, label: INVERSION_PARAMETERS[name].label, unit: INVERSION_PARAMETERS[name].unit, scale,
      lnScale: x[i], posteriorSigmaLn: sigma, scaleRange: sigma === null ? null : [Math.exp(x[i] - sigma), Math.exp(x[i] + sigma)],
      priorSigmaLn: priorSigma, uncertaintyReduction: sigma === null ? null : 1 - sigma / priorSigma, atBound,
      materials }
  })
  const fit = used.map((obs, i) => ({ ...obs, background: background.y[i], analysis: y[i], residual: y[i] - obs.value }))
  // 累计所用观测的标准化残差平方。
  const chi2 = (values) => used.reduce((s, obs, i) => s + ((values[i] - obs.value) / obs.sigma) ** 2, 0) / used.length

  // 用估计值按原传感器设置做一次完整正向（影像与过程文件），作为分析场产品。失败只记警告。
  let analysisDir = null
  if (options.finalForward !== false && !options.signal?.aborted) {
    const final = await evaluate(x, 'analysis', { sensitivity: false, lean: false })
    if (final.ok) analysisDir = join(final.dir, 'out')
    else warnings.push(`分析场正向运行失败（${final.reason}），估计值仍有效`)
  }
  const notes = [
    '缩放系数作用于场景内全部叶片（Vegetation 材料的 Vcmax、m）或全部土壤（Soil 材料的 rss、lambdas、SMC；SMC 同步作用于 BSM 土壤光谱）',
    '雅可比为节点收敛点的切线（节点间热历史冻结；不含引擎切线的参数或停滞刷新时由完整轨迹有限差分补列）；后验为 Laplace 近似，只计观测误差与先验，不含模型结构误差'
  ]
  if (convertedMethods.size) {
    notes.push(`原土壤材质采用 ${[...convertedMethods].join(' / ')} 方法：已按原含水量对应的有效值为基准缩放，并在分析工程中写入 constant 与等效热容参数以复现估计结果`)
  }
  const result = {
    kind: 'stream-facet-inversion', schemaVersion: 1, status: stop === 'converged' ? 'converged' : stop === 'stopped' ? 'stopped' : 'completed',
    stop, degraded: warnings.length > 0, runs: runCount, jacobian: jacobianLabel(),
    parameters: estimates, prior: { factor: Math.exp(priorSigma), sigmaLn: priorSigma },
    cost: { background: background.cost, analysis: cost }, chi2PerObservation: { background: chi2(background.y), analysis: chi2(y) },
    observations: { given: parsed.observations.length, used: used.length }, fit, history, warnings,
    posteriorCovarianceLn: posterior, analysisDir, couplingIterations, notes
  }
  try { writeJsonAtomic(join(outputDir, 'inversion.json'), result) } catch (error) {
    warnings.push(`inversion.json 未能写入（结果见运行日志与状态接口）：${error.message}`)
  }
  log(`三维反演结束（${stop}）：${estimates.map((e) => `${e.label} ×${e.scale.toFixed(3)}${e.scaleRange ? `（${e.scaleRange[0].toFixed(2)}–${e.scaleRange[1].toFixed(2)}）` : ''}`).join('；')}；χ²/m ${result.chi2PerObservation.background.toFixed(2)} → ${result.chi2PerObservation.analysis.toFixed(2)}`)
  return result
}

// 作用：OSSE 观测——由一次运行的类别均值按给定 σ 加高斯噪声（种子可复现）。
export function syntheticObservations(run, specs, seed = 1) {
  let state = (seed >>> 0) || 1
  // 更新固定种子的线性同余状态，返回开区间均匀样本。
  const uniform = () => { state = (state * 1664525 + 1013904223) >>> 0; return (state + 0.5) / 4294967296 }
  // 用两个独立抽样步骤作 Box–Muller 正态变换。
  const gauss = () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform())
  const out = []
  for (const node of run.nodes) {
    for (const spec of specs) {
      const value = node.means[spec.class]?.[spec.field]
      if (!Number.isFinite(value)) continue
      out.push({ node: node.node, class: spec.class, field: spec.field, value: value + spec.sigma * gauss(), sigma: spec.sigma })
    }
  }
  return out
}

// ---------- 一键 OSSE 自检 ----------
// 缺省观测：每个节点的叶片/地面温度、叶片/地面潜热、地面表面热通量。
export const DEFAULT_OSSE_OBSERVATIONS = [
  { class: 'leaf', field: 'temperature', sigma: 0.3 }, { class: 'ground', field: 'temperature', sigma: 0.5 },
  { class: 'leaf', field: 'latentHeat', sigma: 15 }, { class: 'ground', field: 'latentHeat', sigma: 15 },
  { class: 'ground', field: 'surfaceHeatFlux', sigma: 15 }
]
// 作用：真值（给定缩放系数）正向 → 加噪声作观测 → 反演 → 与真值比较。不评价真实精度，只检验“这套流程能否
// 把已知参数找回来、后验 σ 是否可信”。truthScales：{ 参数名: 缩放系数 }，缺省 vcmax 1.3、其余 0.75。
export async function runFacetOsse(options) {
  const { engine, inputDir, outputDir } = options
  const log = options.log || (() => {})
  const parameters = (options.parameters || ['vcmax', 'surfaceResistance']).filter((name) => INVERSION_PARAMETERS[name])
  if (!parameters.length) throw new Error('至少选择一个反演参数')
  const truthScales = parameters.map((name) => {
    const value = Number(options.truthScales?.[name])
    return value > 0 ? value : name === 'vcmax' ? 1.3 : 0.75
  })
  const originalText = readFileSync(join(inputDir, 'seproject.json'), 'utf8')
  const seproject = JSON.parse(originalText)
  const control = engineProjectSection(seproject, 'faceteb')?.configuration?.control
  const coupling = Math.max(Number(control?.couplingIterations) || 0, Math.round(Number(options.couplingIterations) || 30))
  log(`OSSE：真值缩放 ${parameters.map((name, i) => `${INVERSION_PARAMETERS[name].label} ×${truthScales[i]}`).join('、')}`)
  const truth = await runFacetForward({ engine, inputDir, seproject, originalText, dir: join(outputDir, 'truth'), parameters,
    x: truthScales.map(Math.log), couplingIterations: coupling, signal: options.signal, timeoutMs: options.timeoutMs,
    prepareRun: options.prepareRun })
  if (!truth.ok) throw new Error(`真值运行失败：${truth.reason}`)
  const specs = Array.isArray(options.observationSpecs) && options.observationSpecs.length ? options.observationSpecs : DEFAULT_OSSE_OBSERVATIONS
  const observations = syntheticObservations(truth.run, specs, Number(options.seed) || 1)
  removeQuietly(truth.dir)
  writeFileSync(join(outputDir, 'observations.csv'), ['node,class,field,value,sigma',
    ...observations.map((o) => `${o.node},${o.class},${o.field},${o.value.toFixed(4)},${o.sigma}`)].join('\n') + '\n', 'utf8')
  log(`OSSE：生成 ${observations.length} 条合成观测（observations.csv，可直接用于“三维反演”）`)
  const inversion = await runFacetInversion({ ...options, parameters, observations, outputDir: join(outputDir, 'inversion'), finalForward: false, couplingIterations: coupling })
  const evaluation = inversion.parameters.map((estimate, i) => {
    const truthLn = Math.log(truthScales[i])
    const error = estimate.lnScale - truthLn
    const z = estimate.posteriorSigmaLn > 0 ? error / estimate.posteriorSigmaLn : null
    return { parameter: estimate.parameter, label: estimate.label, truth: truthScales[i], estimate: estimate.scale,
      relativeError: estimate.scale / truthScales[i] - 1, posteriorSigmaLn: estimate.posteriorSigmaLn, z,
      within1Sigma: z !== null && Math.abs(z) <= 1, within2Sigma: z !== null && Math.abs(z) <= 2,
      uncertaintyReduction: estimate.uncertaintyReduction }
  })
  const passed = evaluation.every((item) => item.within2Sigma) && inversion.chi2PerObservation.analysis < 4
  const result = { kind: 'stream-facet-osse', schemaVersion: 1, passed, parameters: evaluation, truthScales,
    observations: observations.length, chi2PerObservation: inversion.chi2PerObservation, runs: inversion.runs + 1,
    jacobian: inversion.jacobian, stop: inversion.stop, warnings: inversion.warnings,
    criteria: '每个参数 |估计−真值| ≤ 2 个后验 σ（对数坐标），且分析场 χ²/m < 4',
    note: '同一引擎生成真值与观测、强迫与几何已知：只检验流程自洽与后验 σ 的量级，不代表真实观测下的精度' }
  try { writeJsonAtomic(join(outputDir, 'osse.json'), result) } catch (error) { result.warnings = [...(result.warnings || []), `osse.json 未能写入：${error.message}`] }
  log(`OSSE ${passed ? '通过' : '未通过'}：${evaluation.map((e) => `${e.label} 真值 ×${e.truth} → ×${e.estimate.toFixed(3)}（z = ${e.z === null ? '—' : e.z.toFixed(2)}）`).join('；')}`)
  return result
}
