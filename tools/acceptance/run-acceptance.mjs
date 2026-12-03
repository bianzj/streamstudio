#!/usr/bin/env node
// ==========================================================================
// 文件：run-acceptance.mjs
// 功能：Stream Studio“真实示例验收”脚本（可重复执行）。把内置示例从 tests/ 复制到工作目录，
//       用 `node server.mjs` 启动本地服务端，全部操作都走与 GUI 相同的 HTTP 接口：
//         - 三维：POST /api/run { mode, inputPath }，轮询 <工程>/output/runs/<runId>/run-manifest.json；
//         - 二维影像：POST /api/stream/project/open 读工程 → 按 GUI（src/renderer/src/stream/workspace.js
//           的 runPayload）的规则组 scene → POST /api/stream/run { scene }，轮询 GET /api/stream/status
//           与输出目录的 run-manifest.json / scene_summary.json。
//       逐项记录状态、退出码、用时、产品文件数与收敛/降级/警告/跳过等标注，输出
//       <work>/acceptance.md、<work>/acceptance.json，并在控制台打印表格；任一项“失败”时退出码为 1。
// 判据：运行到终态且写出了预期产品 = 通过；收敛警告（退出码 2、status non_converged/warning）、
//       降级（scene_summary.degraded）、提交期警告等 = 通过（带标注）；其余 = 失败。不评价科学精度。
// 用法：node tools/acceptance/run-acceptance.mjs [--work <目录>] [--port 4392] [--only id1,id2]
//         [--skip-3d] [--skip-pixel] [--retries 1] [--python <python.exe>] [--fresh] [--list]
//       --only 只跑指定项（自动带上它依赖的正向项），结果并入工作目录里已有的 acceptance.json；
//       --fresh 重新复制示例（缺省复用工作目录里已有的副本）。详见同目录 README.md。
// 约定：绝不在 tests/ 里写输出；不修改服务端与引擎；观测栅格由 make_observation.py（rasterio）生成。
// ==========================================================================

import { spawn, spawnSync } from 'node:child_process'
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs'
import { request as httpRequest } from 'node:http'
import { createServer } from 'node:net'
import { basename, dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const STUDIO = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..')
const HERE = dirname(fileURLToPath(import.meta.url))
const ENGINE = join(STUDIO, 'models', 'bin_x64', 'Release', 'stream-engine.exe')

// ---------------------------------------------------------------- 命令行参数
const argv = process.argv.slice(2)
const option = (name, fallback = undefined) => {
  const index = argv.indexOf(name)
  return index >= 0 && index + 1 < argv.length ? argv[index + 1] : fallback
}
const flag = (name) => argv.includes(name)
const stamp = new Date().toISOString().replace(/[:.]/g, '-').replace(/Z$/, '')
const WORK = resolve(option('--work', join(STUDIO, '.test', 'acceptance', stamp)))
const PREFERRED_PORT = Number(option('--port', 4392))
const ONLY = String(option('--only', '')).split(',').map((item) => item.trim()).filter(Boolean)
const RETRIES = Math.max(0, Math.trunc(Number(option('--retries', 1)) || 0))
const PYTHON = option('--python', process.env.ACCEPTANCE_PYTHON || 'C:\\work\\miniconda\\envs\\python311\\python.exe')
const GDAL_DATA = process.env.GDAL_DATA || 'C:\\work\\miniconda\\envs\\python311\\Library\\share\\gdal'
const SCENE_TIMEOUT_MS = Number(option('--scene-timeout-min', 40)) * 60_000
const PIXEL_TIMEOUT_MS = Number(option('--pixel-timeout-min', 20)) * 60_000

if (WORK.toLowerCase().startsWith(join(STUDIO, 'tests').toLowerCase() + '\\')) {
  console.error('工作目录不能位于 tests/ 内（验收绝不在 tests/ 里写输出）')
  process.exit(64)
}

// ---------------------------------------------------------------- 二维影像公共设置
// 005 示例（MODIS 1 km 北京）里选定的 20×20 像元小窗口：行 60–80、列 140–160（终点不含），
// 窗口内无填充值，含 11 个 IGBP 地类（城市 52、水体 31 个像元），只用于同化各项以缩短运行时间。
const ASSIM_REGION = { enabled: true, startRow: 60, endRow: 80, startColumn: 140, endColumn: 160 }
const RT_COMPONENTS = { source: 'fields', soilSunlit: { value: 315 }, soilShaded: { value: 303 }, leafSunlit: { value: 305 }, leafShaded: { value: 300 } }
// LSCT 背景场：故意比 PixelRT 正向（生成观测的“真值”）高 3 K，使反演有可见的增量。
const LSCT_BACKGROUND = { source: 'fields', soilSunlit: { value: 318 }, soilShaded: { value: 306 }, leafSunlit: { value: 308 }, leafShaded: { value: 303 } }
// 分裂窗系数：Wan–Dozier 形式的“合成系数”（未经任何传感器标定，只为驱动接口跑通）。
// 特征顺序见 models/engine/shared/imaging/inversion.cpp：[1, Tm, aTm, bTm, Td/2, aTd/2, bTd/2, Td²]。
const SPLIT_WINDOW_VECTOR = [-0.4, 1.0, 0.15, -0.3, 4.5, 2.0, -10.0, 0.0]
const SPLIT_WINDOW_TABLE = {
  note: '验收用合成系数（Wan–Dozier 形式的示意值），未经 MODIS 标定，不能用于科学结论',
  viewZenithNodesDeg: [0, 30, 60], waterVapourEdgesCm: [0, 1.5, 3, 6],
  coefficients: [0, 1, 2].map(() => [0, 1, 2].map(() => [...SPLIT_WINDOW_VECTOR]))
}

// ---------------------------------------------------------------- 验收项定义
// 三维项：example = tests/ 下示例目录；copy = 工作目录 examples/ 下的副本名；mutate 可在副本里改工程
// （例如缩短气象节点），会写到单独的副本 copy 中。
// 二维项：deps = 依赖的正向项；edit(scene, ctx) 按 GUI 表单的方式修改 scene；retrieval 决定 runPayload 的分支；
// expected = 运行目录里必须出现的产品文件。
const PIXEL_PROJECT = { source: 'tests/005-modis-beijing-eb', copy: 'modis_beijing_eb' }
const SIMULATED = '观测=本次正向模拟输出（用模拟当观测，非真实卫星观测）'
const ITEMS = [
  // ---------- 三维 ----------
  { id: 'vrt-urban', group: 'scene', op: '三维 VoxelRT', mode: 'eVoxelRT', example: 'urban_block', source: 'tests/003-urban/urban_block', copy: 'urban_block' },
  { id: 'veb-crop', group: 'scene', op: '三维 VoxelEB', mode: 'eVoxelEB', example: 'crop_gpp_npp', source: 'tests/001-maize/crop_gpp_npp', copy: 'crop_gpp_npp' },
  { id: 'veb-forest', group: 'scene', op: '三维 VoxelEB', mode: 'eVoxelEB', example: 'forest', source: 'tests/002-rainforest/forest', copy: 'forest' },
  { id: 'frt-crop', group: 'scene', op: '三维 FacetRT', mode: 'eFacetRT', example: 'crop_gpp_npp', source: 'tests/001-maize/crop_gpp_npp', copy: 'crop_gpp_npp' },
  { id: 'feb-crop', group: 'scene', op: '三维 FacetEB', mode: 'eFacetEB', example: 'crop_gpp_npp', source: 'tests/001-maize/crop_gpp_npp', copy: 'crop_gpp_npp' },
  { id: 'rt-forest', group: 'scene', op: '三维 RayTracing', mode: 'eRaytracing', example: 'forest', source: 'tests/002-rainforest/forest', copy: 'forest' },
  { id: 'rt-urban', group: 'scene', op: '三维 RayTracing', mode: 'eRaytracing', example: 'urban_block', source: 'tests/003-urban/urban_block', copy: 'urban_block' },
  // ---------- 二维影像：正向 ----------
  { id: 'px-eb-fwd', group: 'pixel', op: '影像 PixelEB 正向', example: 'modis_beijing_eb（原工程）',
    expected: ['optical_reflectance.tif', 'tir_brightness_temperature.tif', 'tir_surface_temperature.tif', 'components.tif', 'solar_geometry.tif'],
    notes: ['整景 215×170，真实 MODIS LAI/地类/DEM + 真实 ERA5'], edit: () => {} },
  { id: 'px-rt-fwd', group: 'pixel', op: '影像 PixelRT 正向', example: 'modis_beijing_eb（temperature.mode=rt）',
    expected: ['optical_reflectance.tif', 'tir_brightness_temperature.tif', 'tir_surface_temperature.tif'],
    notes: ['整景；组分温度常数 315/303/305/300 K（GUI 缺省值）'],
    edit: (scene) => { scene.temperature.mode = 'rt'; scene.temperature.components = structuredClone(RT_COMPONENTS) } },
  // ---------- 二维影像：反演 ----------
  { id: 'inv-sw', group: 'pixel', op: '地表温度反演（分裂窗）', example: 'modis_beijing_eb', deps: ['px-eb-fwd'], retrieval: 'split-window',
    expected: ['lst.tif', 'lst_qa.tif'],
    notes: [SIMULATED + '：PixelEB 正向的 B31/B32 亮温', '分裂窗系数为合成示意值（未标定）', '柱水汽常数 2.0 cm；TiRT 发射率（LAI=inputs/lai.tif，SZA/SAA=正向 solar_geometry.tif）'],
    edit: (scene, ctx) => {
      const forward = ctx.output('px-eb-fwd')
      scene.inversion = { target: 'split-window', coefficients: ctx.coefficients(),
        btShort: { file: join(forward, 'tir_brightness_temperature.tif'), band: 1 },
        btLong: { file: join(forward, 'tir_brightness_temperature.tif'), band: 2 },
        waterVapour: { value: 2.0 }, vza: { value: 0 }, mask: {},
        tirt: { lai: { file: join(ctx.pixelProjectDir, 'inputs', 'lai.tif') }, soilShort: { value: 0.96 }, soilLong: { value: 0.97 },
          leafShort: { value: 0.98 }, leafLong: { value: 0.985 },
          sza: { file: join(forward, 'solar_geometry.tif'), band: 1 }, saa: { file: join(forward, 'solar_geometry.tif'), band: 2 },
          vaa: { value: 0 } } }
    } },
  { id: 'inv-lsct', group: 'pixel', op: '地表组分温度反演（LSCT）', example: 'modis_beijing_eb', deps: ['px-rt-fwd'], retrieval: 'lsct',
    expected: ['lsct.tif', 'lsct_uncertainty.tif', 'lsct_qa.tif'],
    notes: [SIMULATED + '：PixelRT 正向的 B31/B32 亮温（σ=0.5 K）', '背景组分温度比生成观测的“真值”高 3 K；窗口 3×3、背景 σ 5 K、相关 0.25（GUI 缺省）', 'GUI 对 LSCT 删除 region，整景运行'],
    edit: (scene, ctx) => {
      const bt = join(ctx.output('px-rt-fwd'), 'tir_brightness_temperature.tif')
      scene.temperature.components = structuredClone(LSCT_BACKGROUND)
      scene.inversion = { target: 'lsct', mask: {}, prior: { sd: 5, correlation: 0.25 }, window: 3,
        observations: [
          { kind: 'brightness', value: { file: bt, band: 1 }, vza: { value: 0 }, vaa: { value: 0 }, wavelength: 11.03, sigma: 0.5 },
          { kind: 'brightness', value: { file: bt, band: 2 }, vza: { value: 0 }, vaa: { value: 0 }, wavelength: 12.02, sigma: 0.5 }] }
    } },
  { id: 'inv-lai', group: 'pixel', op: 'LAI 反演', example: 'modis_beijing_eb', deps: ['px-eb-fwd'], retrieval: 'lai',
    expected: ['lai.tif', 'lai_qa.tif'],
    notes: [SIMULATED + '：PixelEB 正向的 7 波段 MODIS 反射率', 'GUI 对 LAI 反演删除 region，整景运行'],
    edit: (scene, ctx) => { scene.inversion = { target: 'lai', reflectance: join(ctx.output('px-eb-fwd'), 'optical_reflectance.tif'), laiMask: {} } } },
  { id: 'inv-cab', group: 'pixel', op: '叶绿素反演', example: 'modis_beijing_eb', deps: ['px-eb-fwd'], retrieval: 'cab',
    expected: ['cab.tif', 'cab_qa.tif'],
    notes: [SIMULATED + '：PixelEB 正向的 7 波段 MODIS 反射率；LAI=inputs/lai.tif', 'GUI 对叶绿素反演删除 region，整景运行'],
    edit: (scene, ctx) => { scene.inversion = { target: 'cab', reflectance: join(ctx.output('px-eb-fwd'), 'optical_reflectance.tif'), laiMask: {} } } },
  // ---------- 二维影像：同化 ----------
  { id: 'as-eb-lst', group: 'pixel', op: '同化：PixelEB 背景 + 地表温度', example: 'modis_beijing_eb', deps: ['px-eb-fwd'],
    expected: ['analysis_components.tif', 'analysis_qa.tif', 'analysis_controls.tif'],
    notes: [SIMULATED + '：PixelEB 正向 tir_surface_temperature 第 1 波段（B31）+2 K', 'region 裁为 20×20（行 60–80、列 140–160）'],
    observations: (ctx) => [{ key: 'lst', input: join(ctx.output('px-eb-fwd'), 'tir_surface_temperature.tif'), bands: '1', offset: 2,
      output: join(ctx.observationDir, 'obs_lst_b31_plus2K.tif') }],
    edit: (scene, ctx) => {
      scene.region = structuredClone(ASSIM_REGION)
      scene.assimilation = { mode: 'assimilate', joint: false, observation: 'lst', data: ctx.observation('lst'), optical: '', views: [] }
    } },
  { id: 'as-rt-bt', group: 'pixel', op: '同化：PixelRT 背景 + 亮温', example: 'modis_beijing_eb', deps: ['px-eb-fwd'],
    expected: ['analysis_components.tif', 'analysis_qa.tif'],
    notes: [SIMULATED + '：PixelEB 正向的 B31/B32 亮温（背景为 PixelRT 常数组分温度）', 'region 裁为 20×20'],
    edit: (scene, ctx) => {
      scene.region = structuredClone(ASSIM_REGION)
      scene.temperature.mode = 'rt'
      scene.temperature.components = structuredClone(RT_COMPONENTS)
      scene.assimilation = { mode: 'assimilate', joint: false, observation: 'brightness',
        data: join(ctx.output('px-eb-fwd'), 'tir_brightness_temperature.tif'), optical: '', views: [] }
    } },
  { id: 'as-joint', group: 'pixel', op: '协同同化（PixelEB）', example: 'modis_beijing_eb', deps: ['px-eb-fwd'],
    expected: ['analysis_components.tif', 'analysis_qa.tif', 'analysis_joint.tif'],
    notes: [SIMULATED + '：PixelEB 正向亮温 +1 K 与 7 波段反射率', 'region 裁为 20×20'],
    observations: (ctx) => [{ key: 'bt', input: join(ctx.output('px-eb-fwd'), 'tir_brightness_temperature.tif'), bands: '', offset: 1,
      output: join(ctx.observationDir, 'obs_bt_plus1K.tif') }],
    edit: (scene, ctx) => {
      scene.region = structuredClone(ASSIM_REGION)
      scene.assimilation = { mode: 'assimilate', joint: true, observation: 'brightness', data: ctx.observation('bt'),
        optical: join(ctx.output('px-eb-fwd'), 'optical_reflectance.tif'), views: [] }
    } }
]

if (flag('--list')) {
  for (const item of ITEMS) console.log(`${item.id.padEnd(12)} ${item.op}  ${item.example}${item.deps ? '  依赖 ' + item.deps.join(',') : ''}`)
  process.exit(0)
}

// ---------------------------------------------------------------- 小工具
const sleep = (ms) => new Promise((done) => setTimeout(done, ms))
const readJson = (path) => { try { return JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, '')) } catch { return null } }
const seconds = (ms) => Math.round(ms / 100) / 10
const formatDuration = (sec) => sec == null ? '—' : sec < 60 ? `${sec.toFixed(1)} s` : `${Math.floor(sec / 60)} min ${Math.round(sec % 60)} s`
const engineStamp = () => { try { const s = statSync(ENGINE); return `${s.size}:${s.mtime.toISOString()}` } catch { return 'missing' } }
const tifList = (directory) => { try { return readdirSync(directory).filter((name) => /\.tiff?$/i.test(name)) } catch { return [] } }

// 选端口：从首选端口起找一个空闲端口（最多试 20 个）。
async function freePort(start) {
  for (let port = start; port < start + 20; port += 1) {
    const ok = await new Promise((done) => {
      const probe = createServer().once('error', () => done(false)).once('listening', () => probe.close(() => done(true)))
      probe.listen(port, '127.0.0.1')
    })
    if (ok) return port
  }
  throw new Error(`端口 ${start}–${start + 19} 都被占用`)
}

// ---------------------------------------------------------------- 服务端进程与 HTTP
let server = null, BASE = '', serverLog = null
const events = []   // SSE 事件：{ t, source, payload }

async function startServer() {
  const port = await freePort(PREFERRED_PORT)
  BASE = `http://127.0.0.1:${port}`
  const dataRoot = join(WORK, 'data')
  mkdirSync(dataRoot, { recursive: true })
  const logPath = join(WORK, 'server.log')
  serverLog = []
  server = spawn(process.execPath, ['server.mjs'], { cwd: STUDIO, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, STREAM_STUDIO_PORT: String(port), STREAM_STUDIO_DATA_ROOT: dataRoot } })
  const sink = (chunk) => { serverLog.push(chunk.toString()); writeFileSync(logPath, serverLog.join(''), 'utf8') }
  server.stdout.on('data', sink)
  server.stderr.on('data', sink)
  const exited = new Promise((done) => server.once('exit', (code) => done(code)))
  const deadline = Date.now() + 90_000
  while (Date.now() < deadline) {
    const code = await Promise.race([exited, sleep(500).then(() => undefined)])
    if (code !== undefined) throw new Error(`服务端启动失败（退出码 ${code}）：${serverLog.join('').slice(-800)}`)
    try { const defaults = await api('GET', '/api/defaults'); return { port, defaults } } catch {}
  }
  throw new Error('服务端 90 s 内没有响应 /api/defaults')
}

function stopServer() {
  if (!server || server.exitCode !== null) return
  // Windows 上结束整个进程树（服务端可能还带着引擎子进程或工作线程）。
  if (process.platform === 'win32') spawnSync('taskkill', ['/pid', String(server.pid), '/T', '/F'], { windowsHide: true })
  else server.kill('SIGTERM')
}

async function api(method, path, data) {
  const response = await fetch(BASE + path, { method, headers: data ? { 'Content-Type': 'application/json' } : {},
    body: data ? JSON.stringify(data) : undefined })
  const text = await response.text()
  let payload
  try { payload = JSON.parse(text) } catch { payload = { raw: text } }
  if (!response.ok) {
    const error = new Error(payload?.error || `HTTP ${response.status}`)
    error.status = response.status
    error.payload = payload
    throw error
  }
  return payload
}

// 订阅两个 SSE 通道（三维 /api/events、影像 /api/stream/events），把引擎日志按时间存下，供每项单独落日志。
function subscribe(path, source) {
  const url = new URL(BASE + path)
  const request = httpRequest({ hostname: url.hostname, port: url.port, path: url.pathname, method: 'GET', headers: { Accept: 'text/event-stream' } }, (response) => {
    response.setEncoding('utf8')
    let buffer = ''
    response.on('data', (chunk) => {
      buffer += chunk
      let index
      while ((index = buffer.indexOf('\n\n')) >= 0) {
        const block = buffer.slice(0, index)
        buffer = buffer.slice(index + 2)
        for (const line of block.split('\n')) {
          if (!line.startsWith('data: ')) continue
          try { events.push({ t: Date.now(), source, payload: JSON.parse(line.slice(6)) }) } catch {}
        }
      }
    })
  })
  request.on('error', () => {})
  request.end()
  return request
}

function eventLog(from, to) {
  const lines = []
  for (const { t, source, payload } of events) {
    if (t < from || t > to) continue
    const time = new Date(t).toISOString().slice(11, 19)
    if (source === 'scene') {
      if (['stdout', 'stderr', 'error'].includes(payload.type)) lines.push(`${time} [${payload.type}] ${String(payload.text || '').trimEnd()}`)
      else if (['started', 'closed'].includes(payload.type)) lines.push(`${time} [${payload.type}] ${JSON.stringify(payload)}`)
    } else if (payload.type === 'job-log') lines.push(`${time} [${payload.level || 'info'}] ${String(payload.text || '').trimEnd()}`)
    else if (['job-started', 'job-closed', 'job-queued'].includes(payload.type)) lines.push(`${time} [${payload.type}] ${JSON.stringify(payload).slice(0, 4000)}`)
  }
  return lines.join('\n') + '\n'
}

// ---------------------------------------------------------------- 示例副本
function ensureCopy(sourceRelative, copyName, fresh) {
  const target = join(WORK, 'examples', copyName)
  if (existsSync(target) && !fresh) return target
  mkdirSync(dirname(target), { recursive: true })
  cpSync(join(STUDIO, sourceRelative), target, { recursive: true, force: true,
    filter: (path) => !/[\\/](output|__pycache__)$/i.test(path) })
  return target
}

// ---------------------------------------------------------------- 三维项
async function submitWithRetry(path, data, busyPattern) {
  const deadline = Date.now() + 10 * 60_000
  for (;;) {
    try { return await api('POST', path, data) } catch (error) {
      // 上一项的结果后处理可能还没释放运行槽位：等一会儿再提交。
      if (busyPattern.test(error.message) && Date.now() < deadline) { await sleep(2000); continue }
      throw error
    }
  }
}

const SCENE_TERMINAL = ['completed', 'non_converged', 'convergence_aborted', 'audit_mismatch', 'failed', 'stopped', 'timeout']

async function runScene(item, record) {
  const projectDir = ensureCopy(item.source, item.copy, flag('--fresh'))
  const inputPath = join(projectDir, 'project.json')
  const project = readJson(inputPath)
  const meteo = project?.configuration?.meteo
  record.input = inputPath
  record.request = { mode: item.mode, inputPath }
  if (meteo && /EB$/.test(item.mode)) record.meteoNodes = `${meteo.start}–${meteo.end}`
  const started = Date.now()
  const reply = await submitWithRetry('/api/run', { mode: item.mode, inputPath }, /已有模拟任务正在(运行|准备)|模拟环境正在重置/)
  record.outputDir = reply.outputDir
  record.runId = reply.runId
  const manifestPath = join(reply.outputDir, 'run-manifest.json')
  let manifest = null
  while (Date.now() - started < SCENE_TIMEOUT_MS) {
    manifest = readJson(manifestPath)
    if (manifest && SCENE_TERMINAL.includes(manifest.status)) break
    await sleep(2000)
  }
  record.wallSeconds = seconds(Date.now() - started)
  if (!manifest || !SCENE_TERMINAL.includes(manifest.status)) {
    try { await api('POST', '/api/stop', {}) } catch {}
    record.error = `验收脚本等待超过 ${SCENE_TIMEOUT_MS / 60000} 分钟，已请求停止`
    record.runStatus = manifest?.status || 'unknown'
    return
  }
  record.runStatus = manifest.status
  record.exitCode = manifest.exitCode ?? null
  if (manifest.startedAt && manifest.finishedAt) record.engineSeconds = seconds(Date.parse(manifest.finishedAt) - Date.parse(manifest.startedAt))
  const products = manifest.completed?.products || []
  record.products = products
  record.productCount = products.length
  record.tifCount = products.filter((name) => /\.tiff?$/i.test(name)).length
  record.nodes = { requested: manifest.requested?.nodeCount ?? null, completed: manifest.completed?.nodeCount ?? null }
  const labels = record.labels
  if (manifest.convergenceStatus && manifest.convergenceStatus !== 'passed') {
    const warned = (manifest.completed?.nodes || []).filter((node) => node?.convergenceStatus && node.convergenceStatus !== 'passed').length
    labels.push(`convergenceStatus=${manifest.convergenceStatus}${warned ? `（${warned} 个节点收敛警告）` : ''}`)
  }
  if (manifest.exceededNodes?.length) labels.push(`未收敛超阈值节点 ${manifest.exceededNodes.length} 个`)
  if (manifest.failedNodes?.length) labels.push(`失败节点 ${manifest.failedNodes.length} 个`)
  if (manifest.partialResults) labels.push('部分结果（引擎中途失败）')
  if (manifest.energyVerification?.status) labels.push(`能量审计 ${manifest.energyVerification.status}`)
  if (manifest.postprocessTimeout) labels.push('后处理超时')
  if (manifest.warnings?.length) { labels.push(`转换警告 ${manifest.warnings.length} 条`); record.warnings.push(...manifest.warnings) }
  if (manifest.runWarnings?.length) { labels.push(`运行提示 ${manifest.runWarnings.length} 条`); record.warnings.push(...manifest.runWarnings) }
  if (record.nodes.requested && record.nodes.completed != null && record.nodes.completed < record.nodes.requested && /EB$/.test(item.mode))
    labels.push(`完成节点 ${record.nodes.completed}/${record.nodes.requested}`)
  if (manifest.error) record.error = manifest.error
  // 预期产品：至少一个 TIFF 结果影像。
  record.expectedOk = record.tifCount > 0
  if (!record.expectedOk) record.missing = ['（任何 .tif 结果影像）']
}

// ---------------------------------------------------------------- 二维影像项
let pixelScene = null      // /api/stream/project/open 读回的 scene（路径已转绝对）
let pixelProjectPath = ''

// 按 GUI workspace.js runPayload() 的规则把 scene 组成提交负载（{ scene: { ...scene, projectPath } }）。
function guiPayload(scene, projectPath, retrieval) {
  if (scene.temperature && scene.temperature.spinupHours === undefined) scene.temperature.spinupHours = 7  // GUI 表单缺省 7 个起转时次
  if (scene.locationSource !== 'input' && scene.surface) { delete scene.surface.latitude; delete scene.surface.longitude }
  scene.outputRoot = join(dirname(projectPath), 'output')
  delete scene.optical?.preset
  delete scene.thermal?.preset
  if (retrieval) {
    delete scene.assimilation
    if (retrieval === 'lsct') {
      scene.temperature.mode = 'rt'
      scene.temperature.components.source = 'fields'
      delete scene.temperature.components.file
      scene.optical.enabled = false
      scene.thermal.enabled = false
    }
    if (['lai', 'cab', 'lsct'].includes(retrieval)) {
      delete scene.surface?.latitude
      delete scene.surface?.longitude
      scene.locationSource = 'georef'
      delete scene.region
    }
  } else delete scene.inversion
  if (scene.assimilation?.mode !== 'assimilate') delete scene.assimilation
  return { scene: { ...scene, projectPath } }
}

function makeObservation(spec) {
  if (!existsSync(PYTHON)) throw new Error(`找不到 Python：${PYTHON}（用 --python 指定带 rasterio 的解释器）`)
  const args = [join(HERE, 'make_observation.py'), '--input', spec.input, '--output', spec.output, '--offset', String(spec.offset || 0)]
  if (spec.bands) args.push('--bands', spec.bands)
  if (spec.scale) args.push('--scale', String(spec.scale))
  // conda 环境未激活时 Library\bin 不在 PATH 上，numpy/GDAL 的 DLL 延迟加载会直接崩溃（0xc06d007f），这里补上。
  const pythonPath = [join(dirname(PYTHON), 'Library', 'bin'), dirname(PYTHON), process.env.PATH || ''].join(';')
  const result = spawnSync(PYTHON, args, { encoding: 'utf8', windowsHide: true, env: { ...process.env, GDAL_DATA, PATH: pythonPath } })
  if (result.status !== 0) throw new Error(`生成观测栅格失败：${(result.stderr || result.stdout || result.error?.message || '').trim().slice(-600)}`)
  return JSON.parse(result.stdout.trim().split(/\r?\n/).pop())
}

async function runPixel(item, record, context) {
  const name = `acc_${item.id.replace(/-/g, '_')}`
  const ctx = {
    pixelProjectDir: dirname(pixelProjectPath),
    observationDir: join(WORK, 'observations'),
    observations: {},
    output(id) {
      const dependency = context.results.get(id)
      if (!dependency?.outputDir || dependency.verdict === '失败') throw new Error(`依赖项 ${id} 没有可用结果`)
      return dependency.outputDir
    },
    observation(key) { return this.observations[key] },
    coefficients() {
      const path = join(WORK, 'observations', 'split_window_synthetic_coefficients.json')
      writeFileSync(path, JSON.stringify(SPLIT_WINDOW_TABLE, null, 2) + '\n', 'utf8')
      return path
    }
  }
  mkdirSync(ctx.observationDir, { recursive: true })
  for (const spec of item.observations?.(ctx) || []) {
    const made = makeObservation(spec)
    ctx.observations[spec.key] = spec.output
    record.observationFiles.push({ file: spec.output, from: spec.input, bands: spec.bands || '全部', offset: spec.offset, valid: made.valid })
  }
  const scene = structuredClone(pixelScene)
  scene.name = name
  item.edit(scene, ctx)
  const payload = guiPayload(scene, pixelProjectPath, item.retrieval)
  writeFileSync(join(WORK, 'payloads', `${item.id}.json`), JSON.stringify(payload, null, 2) + '\n', 'utf8')
  record.request = { path: '/api/stream/run', payload: `payloads/${item.id}.json` }
  const outputRoot = payload.scene.outputRoot
  const started = Date.now()
  const job = await api('POST', '/api/stream/run', payload)
  record.jobId = job.id
  if (job.duplicate) record.labels.push('服务端判为重复提交，复用已有任务')
  if (job.warnings?.length) { record.submitWarnings = job.warnings; record.labels.push(`提交警告 ${job.warnings.length} 条`) }
  let outputDir = null, finished = false
  while (Date.now() - started < PIXEL_TIMEOUT_MS) {
    const status = await api('GET', '/api/stream/status')
    if (status.running?.id === job.id && status.running.outputDir) outputDir = status.running.outputDir
    const active = status.running?.id === job.id || (status.queue || []).some((entry) => entry.id === job.id)
    if (!active) { finished = true; break }
    await sleep(1000)
  }
  record.wallSeconds = seconds(Date.now() - started)
  if (!finished) {
    try { await api('POST', '/api/stream/stop', { id: job.id }) } catch {}
    record.error = `验收脚本等待超过 ${PIXEL_TIMEOUT_MS / 60000} 分钟，已请求停止`
  }
  if (!outputDir) {
    // 任务太快、轮询没看到运行中状态：按运行名在输出根下找最新的运行目录。
    const candidates = existsSync(outputRoot) ? readdirSync(outputRoot).filter((entry) => entry.startsWith(name + '_'))
      .map((entry) => join(outputRoot, entry)).filter((path) => statSync(path).isDirectory()) : []
    outputDir = candidates.sort().pop() || null
  }
  record.outputDir = outputDir
  if (!outputDir) { record.runStatus = 'unknown'; record.error ||= '找不到运行输出目录（引擎可能没有启动）'; return }
  const manifest = readJson(join(outputDir, 'run-manifest.json'))
  const summary = readJson(join(outputDir, 'scene_summary.json'))
  record.runStatus = manifest?.status || 'unknown'
  record.exitCode = manifest?.exitCode ?? null
  if (manifest?.startedAt && manifest?.finishedAt) record.engineSeconds = seconds(Date.parse(manifest.finishedAt) - Date.parse(manifest.startedAt))
  if (manifest?.error) record.error = manifest.error
  const listed = manifest?.products || []
  const present = tifList(outputDir)
  record.products = listed.length ? listed : present
  record.productCount = record.products.length
  record.tifCount = present.length
  record.missing = (item.expected || []).filter((file) => !present.includes(file))
  record.expectedOk = record.missing.length === 0 && ['completed', 'non_converged'].includes(record.runStatus)
  // scene_summary 标注
  const labels = record.labels
  if (summary) {
    record.summary = { runMode: summary.runMode, degraded: summary.degraded ?? false, warnings: summary.warnings || [],
      convergenceStatus: summary.convergenceStatus ?? summary.temperature?.convergenceStatus ?? null,
      elapsedSeconds: summary.elapsedSeconds ?? null }
    const convergence = record.summary.convergenceStatus
    if (convergence && convergence !== 'passed') labels.push(`convergenceStatus=${convergence}`)
    const t = summary.temperature
    if (t?.mode === 'eb' && Number.isFinite(t.solvedPixels)) {
      record.summary.eb = { solvedPixels: t.solvedPixels, convergedPixels: t.convergedPixels, failedPixels: t.failedPixels }
      if (t.convergedPixels < t.solvedPixels) labels.push(`EB 收敛 ${t.convergedPixels}/${t.solvedPixels}`)
    }
    if (summary.degraded) labels.push(`degraded（${(summary.warnings || []).length} 条警告）`)
    for (const key of ['inversion', 'assimilation']) {
      const block = summary[key]
      if (block?.skipped) { labels.push(`${key}.skipped：${String(block.reason || '').slice(0, 120)}`); record.summary[key + 'Skipped'] = block.reason || true }
    }
    const inversion = summary.inversion
    if (inversion && !inversion.skipped) record.summary.inversion = { method: inversion.method || inversion.target, counts: inversion.counts || null }
    const assimilation = summary.assimilation
    if (assimilation && !assimilation.skipped) {
      record.summary.assimilation = { analysedPixels: assimilation.analysedPixels ?? null, adoptedPixels: assimilation.adoptedPixels ?? null,
        rejectedAnalysisPixels: assimilation.rejectedAnalysisPixels ?? null, ebBackgroundRejectedPixels: assimilation.ebBackgroundRejectedPixels ?? null,
        joint: assimilation.joint ? { validPixels: assimilation.joint.validPixels } : undefined, consistency: assimilation.consistency || null }
    }
    if (summary.runMode && item.id.startsWith('as-') && summary.runMode !== 'assimilation') labels.push(`runMode=${summary.runMode}（未进入同化）`)
    record.warnings.push(...(summary.warnings || []).map((warning) => typeof warning === 'string' ? warning : JSON.stringify(warning)))
  } else if (record.runStatus !== 'failed') labels.push('缺少 scene_summary.json')
  if (manifest?.convergenceNodes?.some((node) => node.convergenceStatus && node.convergenceStatus !== 'passed'))
    labels.push('存在收敛警告时次')
}

// ---------------------------------------------------------------- 判定
function verdictOf(record) {
  if (!record.expectedOk) return '失败'
  const annotated = record.runStatus !== 'completed' || (record.exitCode !== 0 && record.exitCode !== null) || record.labels.length > 0 || record.attempt > 1
  return annotated ? '通过（带标注）' : '通过'
}

// ---------------------------------------------------------------- 报告
const cell = (value) => String(value ?? '').replace(/\|/g, '\\|').replace(/\r?\n/g, ' ')
function tableRows(records) {
  return records.map((r, index) => [index + 1, r.id, r.op, r.example, r.verdict, `${r.runStatus ?? '—'} / ${r.exitCode ?? '—'}`,
    formatDuration(r.wallSeconds), `${r.productCount ?? 0}（tif ${r.tifCount ?? 0}）`, [...r.labels, ...(r.error ? ['错误：' + r.error] : [])].join('；') || '—'])
}
const HEADER = ['#', '编号', '操作', '示例', '结论', '状态 / 退出码', '用时', '产品数', '标注']

function writeReports(records, meta) {
  const counts = records.reduce((all, r) => ({ ...all, [r.verdict]: (all[r.verdict] || 0) + 1 }), {})
  const md = []
  md.push('# Stream Studio 真实示例验收清单', '')
  md.push(`- 运行时间：${meta.startedAt} — ${meta.finishedAt}（脚本总用时 ${formatDuration(meta.totalSeconds)}）`)
  if (meta.rerun) md.push(`- 本次为 --only 重跑：${meta.rerun.join('、')}（连同其依赖项）；其余项保留上次结果，时间见各项日志`)
  md.push(`- 工作目录：\`${WORK}\``)
  md.push(`- 服务端：\`node server.mjs\`，${meta.base}（STREAM_STUDIO_DATA_ROOT=\`${join(WORK, 'data')}\`）；应用版本 ${meta.appVersion || '未知'}`)
  md.push(`- 引擎：\`${ENGINE}\`（开始时 ${meta.engineAtStart}，结束时 ${engineStamp()}）`)
  md.push(`- 汇总：${Object.entries(counts).map(([key, value]) => `${key} ${value} 项`).join('，')}`)
  md.push('- 判据：运行到终态且写出预期产品 = 通过；收敛警告 / 降级 / 提交警告 / 重试后通过等 = 通过（带标注）；其余 = 失败。不评价科学精度。', '')
  md.push('| ' + HEADER.join(' | ') + ' |', '|' + HEADER.map(() => '---').join('|') + '|')
  for (const row of tableRows(records)) md.push('| ' + row.map(cell).join(' | ') + ' |')
  md.push('', '## 逐项明细', '')
  for (const r of records) {
    md.push(`### ${r.id} · ${r.op}（${r.verdict}）`, '')
    md.push(`- 示例：${r.example}`)
    if (r.request) md.push(`- 请求：\`${JSON.stringify(r.request)}\``)
    if (r.outputDir) md.push(`- 输出目录：\`${r.outputDir}\``)
    md.push(`- 运行状态 ${r.runStatus ?? '—'}，退出码 ${r.exitCode ?? '—'}，脚本计时 ${formatDuration(r.wallSeconds)}，引擎/服务端计时 ${formatDuration(r.engineSeconds)}，尝试 ${r.attempt} 次`)
    if (r.meteoNodes) md.push(`- 气象节点：${r.meteoNodes}${r.nodes ? `（请求 ${r.nodes.requested ?? '—'}，完成 ${r.nodes.completed ?? '—'}）` : ''}`)
    if (r.products?.length) md.push(`- 产品（${r.products.length}）：${r.products.slice(0, 30).map((p) => '`' + p + '`').join('、')}${r.products.length > 30 ? ' …' : ''}`)
    if (r.missing?.length) md.push(`- 缺少预期产品：${r.missing.join('、')}`)
    for (const note of r.notes || []) md.push(`- 说明：${note}`)
    for (const file of r.observationFiles || []) md.push(`- 观测文件：\`${file.file}\` ← \`${file.from}\`（波段 ${file.bands}，偏移 ${file.offset} K，有效像元 ${file.valid}）`)
    if (r.summary) md.push(`- scene_summary：\`${JSON.stringify(r.summary).slice(0, 1500)}\``)
    if (r.submitWarnings?.length) md.push(`- 提交期警告：${r.submitWarnings.join('；')}`)
    if (r.warnings?.length) md.push(`- 警告（${r.warnings.length}）：${r.warnings.slice(0, 8).join('；')}${r.warnings.length > 8 ? ' …' : ''}`)
    if (r.error) md.push(`- 错误：${r.error}`)
    if (r.previousAttempts?.length) md.push(`- 先前尝试：${r.previousAttempts.map((a) => `${a.runStatus}/${a.exitCode}：${a.error || a.missing?.join(',') || ''}`).join('；')}`)
    md.push(`- 日志：\`logs/${r.id}.log\``, '')
  }
  writeFileSync(join(WORK, 'acceptance.md'), md.join('\n') + '\n', 'utf8')
  writeFileSync(join(WORK, 'acceptance.json'), JSON.stringify({ kind: 'stream-studio-acceptance', schemaVersion: 1, ...meta, work: WORK, counts, items: records }, null, 2) + '\n', 'utf8')
}

function printTable(records) {
  const rows = [HEADER, ...tableRows(records).map((row) => row.map((value) => String(value)))]
  const width = (text) => [...text].reduce((sum, ch) => sum + (/[\u1100-\uffff]/.test(ch) ? 2 : 1), 0)
  const clip = (text, max) => { let out = '', w = 0; for (const ch of text) { const cw = width(ch); if (w + cw > max) return out + '…'; out += ch; w += cw } return out }
  const limits = [3, 12, 30, 34, 14, 22, 12, 16, 80]
  const cols = HEADER.map((_, i) => Math.min(limits[i], Math.max(...rows.map((row) => width(clip(row[i], limits[i]))))))
  for (const [index, row] of rows.entries()) {
    console.log(row.map((value, i) => { const text = clip(value, limits[i]); return text + ' '.repeat(Math.max(0, cols[i] - width(text))) }).join(' │ '))
    if (index === 0) console.log(cols.map((w) => '─'.repeat(w)).join('─┼─'))
  }
}

// ---------------------------------------------------------------- 主流程
async function main() {
  mkdirSync(join(WORK, 'logs'), { recursive: true })
  mkdirSync(join(WORK, 'payloads'), { recursive: true })
  const startedAt = new Date().toISOString()
  const t0 = Date.now()
  // 选择要跑的项：--only 时补上依赖；--skip-3d / --skip-pixel 过滤分组。
  let selected = ITEMS.filter((item) => !ONLY.length || ONLY.includes(item.id))
  for (const item of [...selected]) for (const dep of item.deps || []) if (!selected.some((s) => s.id === dep)) selected.push(ITEMS.find((i) => i.id === dep))
  selected = ITEMS.filter((item) => selected.includes(item))
  if (flag('--skip-3d')) selected = selected.filter((item) => item.group !== 'scene')
  if (flag('--skip-pixel')) selected = selected.filter((item) => item.group !== 'pixel')
  if (ONLY.some((id) => !ITEMS.some((item) => item.id === id))) throw new Error(`未知的验收项：${ONLY.filter((id) => !ITEMS.some((item) => item.id === id)).join(',')}（--list 查看）`)

  console.log(`工作目录：${WORK}`)
  const engineAtStart = engineStamp()
  const { port, defaults } = await startServer()
  console.log(`服务端已启动：${BASE}（应用版本 ${defaults.appVersion}，引擎 ${defaults.executable}）`)
  subscribe('/api/events', 'scene')
  subscribe('/api/stream/events', 'pixel')

  if (selected.some((item) => item.group === 'pixel')) {
    const projectDir = ensureCopy(PIXEL_PROJECT.source, PIXEL_PROJECT.copy, flag('--fresh'))
    pixelProjectPath = join(projectDir, 'project.json')
    const opened = await api('POST', '/api/stream/project/open', { path: pixelProjectPath })
    pixelScene = opened.scene
    pixelProjectPath = opened.path || pixelProjectPath
  }

  const context = { results: new Map() }
  const records = []
  for (const item of selected) {
    let record = null
    const previous = []
    for (let attempt = 1; attempt <= RETRIES + 1; attempt += 1) {
      record = { id: item.id, group: item.group, op: item.op, example: item.example, mode: item.mode, notes: [...(item.notes || [])],
        attempt, labels: [], warnings: [], observationFiles: [], engineStamp: engineStamp() }
      const from = Date.now()
      console.log(`▶ ${item.id} ${item.op}（${item.example}）${attempt > 1 ? ` 第 ${attempt} 次尝试` : ''}`)
      try {
        if (item.group === 'scene') await runScene(item, record)
        else await runPixel(item, record, context)
      } catch (error) {
        record.error = error.message
        record.runStatus ??= 'not-started'
        record.expectedOk = false
      }
      writeFileSync(join(WORK, 'logs', `${item.id}${attempt > 1 ? '.attempt' + attempt : ''}.log`), eventLog(from - 500, Date.now() + 500), 'utf8')
      if (record.engineStamp !== engineStamp()) record.labels.push('运行期间引擎文件发生变化')
      if (attempt > 1) record.labels.push(`第 ${attempt} 次尝试`)
      record.previousAttempts = previous.slice()
      record.verdict = verdictOf(record)
      console.log(`  → ${record.verdict}：${record.runStatus ?? '—'} / ${record.exitCode ?? '—'}，${formatDuration(record.wallSeconds)}${record.error ? '，' + record.error : ''}`)
      if (record.verdict !== '失败') break
      // 依赖项失败不重试（重试也拿不到观测）。
      if (/依赖项 .* 没有可用结果/.test(record.error || '')) break
      previous.push({ runStatus: record.runStatus, exitCode: record.exitCode, error: record.error, missing: record.missing, outputDir: record.outputDir })
    }
    context.results.set(item.id, record)
    records.push(record)
  }

  // 结果并入已有清单（--only 重跑时保留其他项的上次结果）。
  const existing = readJson(join(WORK, 'acceptance.json'))
  let merged = records
  if (existing?.items && (ONLY.length || flag('--skip-3d') || flag('--skip-pixel'))) {
    const byId = new Map(existing.items.map((r) => [r.id, r]))
    for (const r of records) byId.set(r.id, r)
    merged = ITEMS.map((item) => byId.get(item.id)).filter(Boolean)
  }
  const meta = { startedAt, finishedAt: new Date().toISOString(), totalSeconds: seconds(Date.now() - t0), base: BASE, port,
    appVersion: defaults.appVersion, engine: defaults.executable, engineAtStart, rerun: ONLY.length ? ONLY : undefined }
  writeReports(merged, meta)
  console.log('')
  printTable(merged)
  console.log(`\n清单：${join(WORK, 'acceptance.md')}\nJSON：${join(WORK, 'acceptance.json')}`)
  return merged.some((r) => r.verdict === '失败') ? 1 : 0
}

process.on('SIGINT', () => { stopServer(); process.exit(130) })
let exitCode = 1
try { exitCode = await main() } catch (error) {
  console.error(`验收脚本出错：${error.stack || error.message}`)
  exitCode = 1
} finally {
  stopServer()
}
process.exit(exitCode)
