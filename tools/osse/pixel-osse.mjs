#!/usr/bin/env node
// ==========================================================================
// 文件：pixel-osse.mjs
// 功能：二维影像（PixelEB）同化的一键 OSSE 自检。以 tests/005-modis-beijing-eb（真实 MODIS 地类/LAI/DEM + 真实 ERA5）为底：
//   1. 复制工程到工作目录；经 /api/stream/project/open → /api/stream/project/save（与 GUI 保存同一路径）写出 OSSE 工程：
//      裁出小区域（缺省 30×30），土壤水分改为用户常数（temperature.soilMoisture.source=user），
//      并按组设置土壤水分→温度链路的开关（缺省组：2.2.0 默认 sellers + moisture + moisture；对照组：三项 constant）；
//   2. 真值：土壤水分 θ_t（缺省 0.12）的 PixelEB 正向 → 取 tir_surface_temperature 第 1 波段 + 高斯噪声 σ（缺省 0.5 K，
//      种子固定）作为 LST 观测；另跑一次背景 θ_b（缺省 0.25）的正向，用来量化“真值 − 背景”的观测信号；
//   3. 背景：同一场景、θ_b，PixelEB 背景 + 地表温度同化（控制量为土壤水分与 Vcmax25），经 POST /api/stream/run；
//   4. 评价：osse_tools.py evaluate 读 analysis_controls / analysis_uncertainty / analysis_qa（按波段描述取波段），
//      与真值比较：bias、RMSE、误差下降比例、1σ/2σ 覆盖率、DFS；scene_summary.assimilation 的 χ²/m、采用像元数等。
//   输出 <work>/osse.md、<work>/osse.json，并在控制台打印表格。
// 判据（只判、不调参，在“被采用”的像元上）：
//   A（任务示例）= RMSE(θ 分析) < RMSE(θ 背景) 且 2σ 覆盖率 ≥ 80%；
//   B（结论）= A 且 θ 的 RMSE 下降 ≥ 25%（--min-reduction）。A 单独区分不了对照组（见 README）。
//   对照组（旧开关）预期不通过，用来说明 2.2.0 缺省值打通了“土壤水分 → 温度”链路。
// 用法：node tools/osse/pixel-osse.mjs [--work <目录>] [--truth 0.12] [--background 0.25] [--sigma 0.5] [--seed 20261203]
//         [--region 55,85,135,165] [--groups default,legacy] [--min-reduction 0.25] [--port 4394] [--python <exe>]
// 退出码：0 = 缺省组通过；1 = 缺省组不通过或脚本出错（对照组结果不影响退出码）。
// 说明：Vcmax 没有 scene 级开关（取 stream-defined/classes.json 的地类值，服务端固定数据目录），因此真值 Vcmax = 背景 Vcmax，
//       只报告分析对 Vcmax 的“虚假调整”，不参与判据。不修改服务端 / 引擎 / GUI；绝不在 tests/ 里写输出。
// ==========================================================================

import { spawn, spawnSync } from 'node:child_process'
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { createServer } from 'node:net'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const STUDIO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..')
const HERE = dirname(fileURLToPath(import.meta.url))
const argv = process.argv.slice(2)
const option = (name, fallback) => { const i = argv.indexOf(name); return i >= 0 && i + 1 < argv.length ? argv[i + 1] : fallback }
const stamp = new Date().toISOString().replace(/[:.]/g, '-').replace(/Z$/, '')
const WORK = resolve(option('--work', join(STUDIO, '.test', 'osse', stamp)))
const TRUTH = Number(option('--truth', 0.12))
const BACKGROUND = Number(option('--background', 0.25))
const SIGMA = Number(option('--sigma', 0.5))
const SEED = Math.trunc(Number(option('--seed', 20261203)))
const REGION = option('--region', '55,85,135,165').split(',').map(Number)
const GROUP_IDS = option('--groups', 'default,legacy').split(',').map((s) => s.trim()).filter(Boolean)
const PREFERRED_PORT = Number(option('--port', 4394))
const PYTHON = option('--python', process.env.OSSE_PYTHON || 'C:\\work\\miniconda\\envs\\python311\\python.exe')
const GDAL_DATA = process.env.GDAL_DATA || 'C:\\work\\miniconda\\envs\\python311\\Library\\share\\gdal'
const SOURCE = 'tests/005-modis-beijing-eb'
const JOB_TIMEOUT_MS = 20 * 60_000
// 判据阈值：2σ 覆盖率下限；土壤水分 RMSE 的最小下降比例（判据 B，--min-reduction 可改）。
const MIN_COVERAGE_2SIGMA = 0.8
const MIN_REDUCTION = Number(option('--min-reduction', 0.25))

if (WORK.toLowerCase().startsWith(join(STUDIO, 'tests').toLowerCase() + '\\')) { console.error('工作目录不能位于 tests/ 内'); process.exit(64) }
if (REGION.length !== 4 || !REGION.every(Number.isInteger)) { console.error('--region 须为 startRow,endRow,startColumn,endColumn'); process.exit(64) }
for (const [name, value] of [['--truth', TRUTH], ['--background', BACKGROUND]])
  if (!(value >= 0.05 && value <= 0.55)) { console.error(`${name} 须在 0.05–0.55（引擎对用户土壤水分的有效范围）`); process.exit(64) }

// 两组开关。缺省组：2.2.0 缺省（soilResistance sellers、soilThermal/leafWaterStress 不写 → 服务端补 moisture）。
// 对照组：2.2.0 之前的行为（三项 constant，soilResistance 沿用 005 工程原来的 200 s/m）。
const GROUPS = {
  default: { label: '2.2.0 缺省开关（sellers + moisture + moisture）', role: '主组',
    energy: (energy) => { energy.soilResistance = { method: 'sellers' }; delete energy.soilThermal; delete energy.leafWaterStress } },
  legacy: { label: '旧开关（soilResistance/soilThermal/leafWaterStress 均 constant）', role: '对照组',
    energy: (energy) => { energy.soilResistance = { method: 'constant', value: 200 }; energy.soilThermal = 'constant'; energy.leafWaterStress = 'constant' } }
}
for (const id of GROUP_IDS) if (!GROUPS[id]) { console.error(`未知的组 ${id}（可选 default、legacy）`); process.exit(64) }

const sleep = (ms) => new Promise((done) => setTimeout(done, ms))
const readJson = (path) => { try { return JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, '')) } catch { return null } }

// ---------------------------------------------------------------- 服务端
let server = null, BASE = ''
async function freePort(start) {
  for (let port = start; port < start + 20; port += 1) {
    const ok = await new Promise((done) => { const probe = createServer().once('error', () => done(false)).once('listening', () => probe.close(() => done(true))); probe.listen(port, '127.0.0.1') })
    if (ok) return port
  }
  throw new Error(`端口 ${start}–${start + 19} 都被占用`)
}
async function startServer() {
  const port = await freePort(PREFERRED_PORT)
  BASE = `http://127.0.0.1:${port}`
  mkdirSync(join(WORK, 'data'), { recursive: true })
  const log = []
  server = spawn(process.execPath, ['server.mjs'], { cwd: STUDIO, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, STREAM_STUDIO_PORT: String(port), STREAM_STUDIO_DATA_ROOT: join(WORK, 'data') } })
  const sink = (chunk) => { log.push(chunk.toString()); writeFileSync(join(WORK, 'server.log'), log.join(''), 'utf8') }
  server.stdout.on('data', sink); server.stderr.on('data', sink)
  const deadline = Date.now() + 90_000
  while (Date.now() < deadline) {
    if (server.exitCode !== null) throw new Error(`服务端启动失败：${log.join('').slice(-600)}`)
    try { return await api('GET', '/api/defaults') } catch { await sleep(500) }
  }
  throw new Error('服务端 90 s 内没有响应')
}
function stopServer() {
  if (!server || server.exitCode !== null) return
  if (process.platform === 'win32') spawnSync('taskkill', ['/pid', String(server.pid), '/T', '/F'], { windowsHide: true })
  else server.kill('SIGTERM')
}
async function api(method, path, data) {
  const response = await fetch(BASE + path, { method, headers: data ? { 'Content-Type': 'application/json' } : {}, body: data ? JSON.stringify(data) : undefined })
  const text = await response.text()
  let payload; try { payload = JSON.parse(text) } catch { payload = { raw: text } }
  if (!response.ok) throw new Error(payload?.error || `HTTP ${response.status}`)
  return payload
}

// ---------------------------------------------------------------- Python 辅助
function python(args) {
  if (!existsSync(PYTHON)) throw new Error(`找不到 Python：${PYTHON}（用 --python 指定带 rasterio 的解释器）`)
  // conda 环境未激活时 Library\bin 不在 PATH 上，numpy/GDAL DLL 延迟加载会崩溃（0xc06d007f）。
  const PATH = [join(dirname(PYTHON), 'Library', 'bin'), dirname(PYTHON), process.env.PATH || ''].join(';')
  const result = spawnSync(PYTHON, [join(HERE, 'osse_tools.py'), ...args], { encoding: 'utf8', windowsHide: true,
    env: { ...process.env, GDAL_DATA, PATH, PYTHONIOENCODING: 'utf-8' } })
  if (result.status !== 0) throw new Error(`osse_tools.py ${args[0]} 失败：${(result.stderr || result.stdout || result.error?.message || '').trim().slice(-800)}`)
  return JSON.parse(result.stdout.trim().split(/\r?\n/).pop())
}

// ---------------------------------------------------------------- 影像运行（与验收脚本相同：GUI runPayload 规则 + /api/stream/run）
function guiPayload(scene, projectPath) {
  if (scene.temperature && scene.temperature.spinupHours === undefined) scene.temperature.spinupHours = 7
  if (scene.locationSource !== 'input' && scene.surface) { delete scene.surface.latitude; delete scene.surface.longitude }
  scene.outputRoot = join(dirname(projectPath), 'output')
  delete scene.optical?.preset; delete scene.thermal?.preset
  delete scene.inversion
  if (scene.assimilation?.mode !== 'assimilate') delete scene.assimilation
  return { scene: { ...scene, projectPath } }
}

async function runPixel(name, scene, projectPath, record) {
  scene.name = name
  const payload = guiPayload(scene, projectPath)
  writeFileSync(join(WORK, 'payloads', `${name}.json`), JSON.stringify(payload, null, 2) + '\n', 'utf8')
  const started = Date.now()
  const job = await api('POST', '/api/stream/run', payload)
  let outputDir = null
  for (;;) {
    if (Date.now() - started > JOB_TIMEOUT_MS) { await api('POST', '/api/stream/stop', { id: job.id }).catch(() => {}); throw new Error(`${name} 超过 20 分钟未结束`) }
    const status = await api('GET', '/api/stream/status')
    if (status.running?.id === job.id && status.running.outputDir) outputDir = status.running.outputDir
    if (status.running?.id !== job.id && !(status.queue || []).some((entry) => entry.id === job.id)) break
    await sleep(500)
  }
  const root = payload.scene.outputRoot
  if (!outputDir) outputDir = readdirSync(root).filter((entry) => entry.startsWith(name + '_')).map((entry) => join(root, entry))
    .filter((path) => statSync(path).isDirectory()).sort().pop()
  const manifest = readJson(join(outputDir, 'run-manifest.json'))
  const summary = readJson(join(outputDir, 'scene_summary.json'))
  const run = { name, outputDir, status: manifest?.status, exitCode: manifest?.exitCode ?? null, seconds: Math.round((Date.now() - started) / 100) / 10,
    warnings: [...(job.warnings || []), ...(summary?.warnings || []).map(String)], error: manifest?.error || null,
    eb: summary?.temperature ? { solved: summary.temperature.solvedPixels, converged: summary.temperature.convergedPixels,
      convergenceStatus: summary.temperature.convergenceStatus ?? summary.convergenceStatus ?? null,
      energy: summary.temperature.energy ?? null } : null }
  record.runs.push(run)
  if (!['completed', 'non_converged'].includes(run.status)) throw new Error(`${name} 运行状态 ${run.status}（退出码 ${run.exitCode}）：${run.error || ''}`)
  return { outputDir, summary, manifest, run }
}

// ---------------------------------------------------------------- 单组 OSSE
async function runGroup(id) {
  const group = GROUPS[id]
  const record = { id, label: group.label, role: group.role, runs: [] }
  const projectDir = join(WORK, `osse-${id}`)
  if (!existsSync(projectDir)) cpSync(join(STUDIO, SOURCE), projectDir, { recursive: true, filter: (path) => !/[\\/](output|__pycache__)$/i.test(path) })
  const projectPath = join(projectDir, 'project.json')
  // 步骤 1：读工程 → 改成 OSSE 设置 → 经服务端保存（与 GUI“保存工程”同一路径），再重新打开。
  const opened = await api('POST', '/api/stream/project/open', { path: projectPath })
  const scene = opened.scene
  scene.region = { enabled: true, startRow: REGION[0], endRow: REGION[1], startColumn: REGION[2], endColumn: REGION[3] }
  scene.temperature.soilMoisture = { source: 'user' }
  scene.surface.soilMoisture = { value: BACKGROUND }
  scene.temperature.energy ||= {}
  group.energy(scene.temperature.energy)
  await api('POST', '/api/stream/project/save', { path: projectPath, scene, overwrite: true, name: `OSSE ${id}：${opened.name}`,
    description: `pixel-osse.mjs 生成：${group.label}；土壤水分真值 ${TRUTH}、背景 ${BACKGROUND}；region ${REGION.join(',')}` })
  const saved = await api('POST', '/api/stream/project/open', { path: projectPath })
  record.projectPath = saved.path
  record.energy = saved.scene.temperature.energy
  const base = () => structuredClone(saved.scene)

  // 步骤 2：真值正向（θ_t）与背景正向（θ_b，用于量化信号）。
  const truthScene = base(); truthScene.surface.soilMoisture = { value: TRUTH }
  const truth = await runPixel(`osse_${id}_truth`, truthScene, saved.path, record)
  const background = await runPixel(`osse_${id}_background`, base(), saved.path, record)
  // 观测：真值 tir_surface_temperature 第 1 波段 + N(0, σ)，种子固定。
  mkdirSync(join(WORK, 'observations'), { recursive: true })
  const observation = join(WORK, 'observations', `obs_${id}_lst_sigma${SIGMA}_seed${SEED}.tif`)
  record.observation = python(['noise', '--input', join(truth.outputDir, 'tir_surface_temperature.tif'), '--band', '1',
    '--sigma', String(SIGMA), '--seed', String(SEED), '--output', observation])
  // LST 观测的等效波长 = 第 1 个热红外波段中心（tir_surface_temperature 第 1 波段即该波段的方向温度）。
  const wavelength = Number(saved.scene.thermal?.bands?.[0]?.center) || 10.5
  record.wavelength = wavelength

  // 步骤 3：背景 θ_b + 地表温度同化。sigmaLstK 取噪声 σ（GUI 不暴露该字段，服务端接受）。
  const assimScene = base()
  assimScene.assimilation = { mode: 'assimilate', joint: false, observation: 'lst', data: observation, optical: '', views: [],
    sigmaLstK: SIGMA, lstWavelengthUm: wavelength }
  const analysis = await runPixel(`osse_${id}_assim`, assimScene, saved.path, record)
  const as = analysis.summary?.assimilation || {}
  if (as.skipped) throw new Error(`同化被跳过：${as.reason}`)
  record.assimilation = { analysedPixels: as.analysedPixels, adoptedPixels: as.adoptedPixels, rejectedAnalysisPixels: as.rejectedAnalysisPixels,
    ebBackgroundRejectedPixels: as.ebBackgroundRejectedPixels, noObservationPixels: as.noObservationPixels, failedPixels: as.failedPixels,
    stopReasons: as.stopReasons, consistency: as.consistency, defaults: as.defaults, controls: as.controls, runMode: analysis.summary?.runMode }

  // 步骤 4：评价。
  record.evaluation = python(['evaluate', '--analysis', analysis.outputDir, '--truth-run', truth.outputDir, '--background-run', background.outputDir,
    '--truth-moisture', String(TRUTH), '--lai', join(projectDir, 'inputs', 'lai.tif'), '--region', REGION.join(',')])
  const adopted = record.evaluation.groups.adopted
  const rmseA = adopted.moisture.analysis.rmse, rmseB = adopted.moisture.background.rmse, cov2 = adopted.moisture.coverage.within2Sigma
  const reduction = adopted.moisture.errorReduction
  record.criteria = { rmseImproved: Number.isFinite(rmseA) && rmseA < rmseB, coverage2SigmaOk: Number.isFinite(cov2) && cov2 >= MIN_COVERAGE_2SIGMA,
    reductionOk: Number.isFinite(reduction) && reduction >= MIN_REDUCTION }
  // 判据 A：任务给出的示例判据（RMSE 下降 + 2σ 覆盖）；判据 B（结论）：A 且误差下降 ≥ MIN_REDUCTION。
  record.criterionA = record.criteria.rmseImproved && record.criteria.coverage2SigmaOk ? '满足' : '不满足'
  record.verdict = record.criterionA === '满足' && record.criteria.reductionOk ? '通过' : '不通过'
  return record
}

// ---------------------------------------------------------------- 报告
const f = (value, digits = 3) => value == null || !Number.isFinite(value) ? '—' : Number(value).toFixed(digits)
const pct = (value) => value == null || !Number.isFinite(value) ? '—' : `${(value * 100).toFixed(1)}%`
function rows(records) {
  return records.map((r) => {
    if (!r.evaluation) return [r.id, r.role, r.verdict, '—', '—', '—', '—', '—', '—', '—', '—', '—', r.error || '']
    const g = r.evaluation.groups.adopted, m = g.moisture, s = r.evaluation.signal
    return [r.id, r.role, r.verdict, r.criterionA, `${r.assimilation.adoptedPixels}/${r.evaluation.groups.analysed.pixels}`,
      `${f(m.background.bias)} / ${f(m.background.rmse)}`, `${f(m.analysis.bias)} / ${f(m.analysis.rmse)}`, pct(m.errorReduction),
      `${pct(m.coverage.within1Sigma)} / ${pct(m.coverage.within2Sigma)}`, f(m.coverage.meanSigma),
      f(r.assimilation.consistency?.meanCostPerObservation, 2), f(g.meanDfs, 2), `${f(s?.rmsTruthMinusBackgroundK, 2)} K`]
  })
}
const HEADER = ['组', '角色', '结论(判据B)', '判据A', '采用/分析像元', 'θ 背景 bias/RMSE', 'θ 分析 bias/RMSE', '误差下降', '1σ/2σ 覆盖', '平均 σa(θ)', 'χ²/m', '平均 DFS', '信号 rms(Tt−Tb)']

function writeReports(records, meta) {
  const md = ['# 二维影像同化 OSSE 自检', '',
    `- 时间：${meta.startedAt} — ${meta.finishedAt}；工作目录 \`${WORK}\`；服务端 ${meta.base}（应用版本 ${meta.appVersion}）`,
    `- 底图：\`${SOURCE}\`（真实 MODIS 地类/LAI/DEM、真实 ERA5 2019-08-15，过境 2019-08-15T02:30Z）；region 行 ${REGION[0]}–${REGION[1]}、列 ${REGION[2]}–${REGION[3]}（${(REGION[1] - REGION[0]) * (REGION[3] - REGION[2])} 像元）`,
    `- 真值 θ_t = ${TRUTH} m³/m³，背景 θ_b = ${BACKGROUND} m³/m³（均为用户常数，temperature.soilMoisture.source=user）；Vcmax 真值 = 背景（地类表缺省值）`,
    `- 观测：真值 PixelEB 正向 \`tir_surface_temperature.tif\` 第 1 波段 + N(0, ${SIGMA} K)，种子 ${SEED}；同化 observation=lst，sigmaLstK=${SIGMA}，lstWavelengthUm=${meta.wavelength ?? '第 1 热红外波段中心'}`,
    `- 判据（在被采用的像元上，只判不调参）：A = RMSE(θ 分析) < RMSE(θ 背景) 且 |θa−θt| ≤ 2σa 的覆盖率 ≥ ${MIN_COVERAGE_2SIGMA * 100}%（任务给出的示例判据）；`
      + `B（结论）= A 且 θ 的 RMSE 下降 ≥ ${MIN_REDUCTION * 100}%。只用 A 时，背景误差小于 2σ_b 的设定会让 2σ 覆盖率自动满足，下降 1% 也算“通过”，区分不了对照组，所以加 B。对照组预期不通过。`, '',
    '| ' + HEADER.join(' | ') + ' |', '|' + HEADER.map(() => '---').join('|') + '|',
    ...rows(records).map((row) => '| ' + row.join(' | ') + ' |'), '']
  for (const r of records) {
    md.push(`## ${r.id}：${r.label}（${r.verdict}）`, '')
    if (r.error) md.push(`- 错误：${r.error}`)
    if (r.criteria) md.push(`- 判据逐条：RMSE 下降 ${r.criteria.rmseImproved ? '是' : '否'}；2σ 覆盖 ≥ ${MIN_COVERAGE_2SIGMA * 100}% ${r.criteria.coverage2SigmaOk ? '是' : '否'}；下降 ≥ ${MIN_REDUCTION * 100}% ${r.criteria.reductionOk ? '是' : '否'} → 判据 A ${r.criterionA}，结论 ${r.verdict}`)
    if (r.energy) md.push(`- 保存后的 temperature.energy：\`${JSON.stringify(r.energy)}\``)
    for (const run of r.runs) md.push(`- 运行 ${run.name}：${run.status} / 退出码 ${run.exitCode}，${run.seconds} s${run.eb ? `，EB 收敛 ${run.eb.converged}/${run.eb.solved}` : ''}${run.warnings.length ? `，警告 ${run.warnings.length} 条：${run.warnings.slice(0, 3).join('；')}` : ''}；\`${run.outputDir}\``)
    if (r.evaluation) {
      const e = r.evaluation, g = e.groups
      md.push(`- 观测噪声实测：均值 ${f(r.observation.noiseMean, 3)} K，标准差 ${f(r.observation.noiseStd, 3)} K，有效像元 ${r.observation.valid}`)
      md.push(`- 信号（真值 − 背景正向方向温度，分析像元上）：均值 ${f(e.signal.meanTruthMinusBackgroundK, 3)} K，rms ${f(e.signal.rmsTruthMinusBackgroundK, 3)} K，最大 |Δ| ${f(e.signal.maxAbsK, 3)} K；观测噪声 σ = ${SIGMA} K`)
      md.push(`- 同化摘要：分析 ${r.assimilation.analysedPixels}、采用 ${r.assimilation.adoptedPixels}、拒收分析 ${r.assimilation.rejectedAnalysisPixels}、EB 背景未闭合 ${r.assimilation.ebBackgroundRejectedPixels}；停止原因 \`${JSON.stringify(r.assimilation.stopReasons)}\``)
      md.push(`- 一致性：χ²/m（meanCostPerObservation）${f(r.assimilation.consistency?.meanCostPerObservation, 3)}，Desroziers ${f(r.assimilation.consistency?.observationCostPerFreeObservation, 3)}，rms O−B ${f(r.assimilation.consistency?.rmsOmbK, 3)} K；背景误差缺省 \`${JSON.stringify(r.assimilation.defaults)}\``)
      for (const key of ['analysed', 'adopted']) {
        const m = g[key].moisture, v = g[key].vcmax
        md.push(`- θ（${key === 'adopted' ? '被采用像元' : '全部分析像元'}，n=${g[key].pixels}）：背景 bias ${f(m.background.bias)}、RMSE ${f(m.background.rmse)}；分析 bias ${f(m.analysis.bias)}、RMSE ${f(m.analysis.rmse)}、均值 ${f(m.analysisMean)}；误差下降 ${pct(m.errorReduction)}；1σ ${pct(m.coverage.within1Sigma)}、2σ ${pct(m.coverage.within2Sigma)}（平均 σa ${f(m.coverage.meanSigma)}，|z| 中位数 ${f(m.coverage.medianZ, 2)}）`)
        md.push(`- Vcmax25（真值 = 背景，${key}）：分析 bias ${f(v.analysis.bias, 2)}、RMSE ${f(v.analysis.rmse, 2)} µmol m⁻² s⁻¹（相对 ${pct(v.relativeRmse)}）；1σ/2σ 覆盖 ${pct(v.coverage.within1Sigma)} / ${pct(v.coverage.within2Sigma)}`)
      }
      md.push('', '| LAI 分层（被采用像元） | 像元 | θ 背景 RMSE | θ 分析 RMSE | θ 分析 bias | 2σ 覆盖 |', '|---|---|---|---|---|---|')
      for (const layer of e.laiLayers) md.push(`| ${layer.lai} | ${layer.pixels} | ${f(layer.backgroundRmse)} | ${f(layer.analysisRmse)} | ${f(layer.analysisBias)} | ${pct(layer.within2Sigma)} |`)
      md.push('', `- 分析像元 QA 位计数：\`${JSON.stringify(e.qaBitCounts)}\`（位 8 信息量不足、9 未收敛、10 线搜索停滞、11 未更新）`, '')
    }
  }
  writeFileSync(join(WORK, 'osse.md'), md.join('\n') + '\n', 'utf8')
  writeFileSync(join(WORK, 'osse.json'), JSON.stringify({ kind: 'stream-pixel-osse', schemaVersion: 1, ...meta, work: WORK,
    settings: { truth: TRUTH, background: BACKGROUND, sigma: SIGMA, seed: SEED, region: REGION, minCoverage2Sigma: MIN_COVERAGE_2SIGMA, minReduction: MIN_REDUCTION }, groups: records }, null, 2) + '\n', 'utf8')
}

function printTable(records) {
  const table = [HEADER, ...rows(records).map((row) => row.map(String))]
  const width = (text) => [...text].reduce((sum, ch) => sum + (/[\u1100-\uffff]/.test(ch) ? 2 : 1), 0)
  const cols = HEADER.map((_, i) => Math.max(...table.map((row) => width(row[i] ?? ''))))
  for (const [index, row] of table.entries()) {
    console.log(row.map((value, i) => value + ' '.repeat(Math.max(0, cols[i] - width(value)))).join(' │ '))
    if (index === 0) console.log(cols.map((w) => '─'.repeat(w)).join('─┼─'))
  }
}

// ---------------------------------------------------------------- 主流程
async function main() {
  mkdirSync(join(WORK, 'payloads'), { recursive: true })
  const startedAt = new Date().toISOString()
  console.log(`工作目录：${WORK}`)
  const defaults = await startServer()
  console.log(`服务端：${BASE}（应用版本 ${defaults.appVersion}）`)
  const records = []
  for (const id of GROUP_IDS) {
    console.log(`▶ ${id}：${GROUPS[id].label}`)
    let record
    try { record = await runGroup(id) } catch (error) {
      record = { id, label: GROUPS[id].label, role: GROUPS[id].role, runs: [], verdict: '出错', error: error.message }
    }
    console.log(`  → ${record.verdict}${record.error ? '：' + record.error : ''}`)
    records.push(record)
  }
  const meta = { startedAt, finishedAt: new Date().toISOString(), base: BASE, appVersion: defaults.appVersion, engine: defaults.executable,
    wavelength: records.find((r) => r.wavelength)?.wavelength }
  writeReports(records, meta)
  console.log('')
  printTable(records)
  console.log(`\n报告：${join(WORK, 'osse.md')}\nJSON：${join(WORK, 'osse.json')}`)
  const primary = records.find((r) => r.id === 'default')
  return primary && primary.verdict !== '通过' ? 1 : records.some((r) => r.verdict === '出错') ? 1 : 0
}

process.on('SIGINT', () => { stopServer(); process.exit(130) })
let code = 1
try { code = await main() } catch (error) { console.error(`OSSE 脚本出错：${error.stack || error.message}`) } finally { stopServer() }
process.exit(code)
