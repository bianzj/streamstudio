// ==========================================================================
// 文件：server/python-bridge.mjs（2026-12-06）
// 功能：StreamStudio 的 Python 桥接层。找解释器、统一设置运行环境、调用 `python -m streamcore.run`，
//   以及 Python 不可用时把有 C++ 对应实现的任务改写成引擎运行（回退）。
// 解释器查找顺序（第一个能 import numpy 与 streamcore 的为准）：
//   1. 仓库里整理好的随包运行时 .packaging/python/python.exe（tools/stage-package-assets.mjs 生成）
//   2. 安装后的 <resources>/python/python.exe
//   3. 环境变量 STREAM_PYTHON（开发机可指向自己的 conda 解释器）
//   4. PATH 中的 python.exe / python3 / python（2026-12-15 起；不再硬编码开发机 C:\work\miniconda）
// 运行环境：把解释器目录、Library\bin、Scripts 放到 PATH 最前（conda 环境未激活时 numpy/GDAL 会崩溃，
//   见 docs/python-tasks.md），设置 GDAL_DATA、PROJ_LIB/PROJ_DATA、PYTHONPATH（python/stream-* 各包目录）、
//   PYTHONUTF8、PYTHONNOUSERSITE、PYTHONDONTWRITEBYTECODE、NUMBA_CACHE_DIR（用户数据根下的 numba-cache）。
// 使用者：server/stream/index.mjs（/api/stream/python/* 路由）。
// ==========================================================================
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, readdirSync, statSync } from 'node:fs'
import { delimiter, dirname, isAbsolute, join, resolve } from 'node:path'
import { killProcessTree } from './process-tree.mjs'  // 2026-12-15：超时结束整个进程树（与影像任务共用）
import { DEFAULT_HOTSPOT } from '../src/renderer/src/param-defaults.js'

export const REQUEST_KIND = 'stream-python-request'
// 2026-12-15：子进程输出上限；超过时截断并报错（不再静默截断）。
export const MAX_OUTPUT_BYTES = 16 * 1024 * 1024
const PROBE_TIMEOUT_MS = 90_000
const STATUS_TIMEOUT_MS = 180_000
const CACHE_MS = 5 * 60_000
const DEFAULT_LEAF_EMISSIVITY = 0.975
const DEFAULT_EMISSIVITY_SHORT = 0.97
const DEFAULT_EMISSIVITY_LONG = 0.975

// 引擎有对应实现的任务（Python 不可用、缺库或运行失败时可回退）。键为任务名，值为说明。
export const ENGINE_FALLBACK_TASKS = {
  'inv.split_window': 'stream-engine 分裂窗（runSplitWindow），支持直接给有效发射率、TiRT 四组分（土壤/叶片发射率+LAI+太阳与观测几何）及常数发射率回退；系数须为引擎 JSON 或旧版 SLSTR 文本',
  'jax.stream_project': 'stream-engine 运行同一 Studio 工程（runInversion / runAssimilation）'
}
// 需要 JAX 的任务：JAX 不进默认安装包；随包解释器没有 JAX 时先试 STREAM_JAX_PYTHON 指定的解释器，再回退引擎。
export const JAX_TASKS = new Set(['jax.stream_project'])

// Python 不可用时 /tasks 仍要能列出的最小任务表（只含可回退到引擎的任务）。
const FALLBACK_TASK_LIST = [
  { name: 'inv.split_window', title: '分裂窗地表温度', engineFallback: ENGINE_FALLBACK_TASKS['inv.split_window'], pythonAvailable: false },
  { name: 'jax.stream_project', title: 'STREAM 正向算子反演 / 同化（StreamJAX）', engineFallback: ENGINE_FALLBACK_TASKS['jax.stream_project'], pythonAvailable: false }
]

// 探测普通文件，缺失或无访问权限均返回假。
const isFile = (path) => { try { return statSync(path).isFile() } catch { return false } }
// 探测目录，不让失效候选打断解释器查找。
const isDirectory = (path) => { try { return statSync(path).isDirectory() } catch { return false } }

// 作用：按约定顺序列出解释器候选（只列路径，不检查能否运行）。
export function pythonCandidates({ repoRoot, resourceRoot, env = process.env } = {}) {
  const list = []
  // STREAM_STUDIO_PYTHON_DISABLED=1：不用任何 Python（强制走引擎回退，测试与排障用）
  if (env.STREAM_STUDIO_PYTHON_DISABLED === '1') return list
  // 登记非空解释器路径及其来源。
  const add = (source, executable) => {
    if (!executable) return
    const path = resolve(String(executable).trim().replace(/^"|"$/g, ''))
    if (!list.some((item) => item.executable.toLowerCase() === path.toLowerCase())) list.push({ source, executable: path })
  }
  if (repoRoot) add('staged-runtime', join(repoRoot, '.packaging', 'python', 'python.exe'))
  if (resourceRoot) add('bundled-runtime', join(resourceRoot, 'python', 'python.exe'))
  if (env.STREAM_PYTHON) add('STREAM_PYTHON', env.STREAM_PYTHON)
  // 2026-12-15：去掉硬编码的开发机路径，改为从 PATH 查找（跳过 WindowsApps 下的应用商店占位程序）。
  for (const executable of pathPythons(env)) add('PATH', executable)
  return list
}

// 2026-12-15：在 PATH 中按顺序查找 Python 解释器（Windows：python.exe、python3.exe；其他：python3、python）。
export function pathPythons(env = process.env, platform = process.platform) {
  const pathKey = Object.keys(env).find((key) => key.toLowerCase() === 'path')
  const names = platform === 'win32' ? ['python.exe', 'python3.exe'] : ['python3', 'python']
  const found = []
  for (const directory of String(pathKey ? env[pathKey] : '').split(platform === 'win32' ? ';' : delimiter)) {
    const clean = directory.trim().replace(/^"|"$/g, '')
    if (!clean || !isAbsolute(clean) || /[\\/]WindowsApps[\\/]?$/i.test(clean)) continue
    for (const name of names) {
      const candidate = join(clean, name)
      if (isFile(candidate) && !found.some((item) => item.toLowerCase() === candidate.toLowerCase())) found.push(candidate)
    }
  }
  return found
}

// 作用：Python 包目录。开发机优先用仓库 python/stream-*（改代码立即生效）；否则用运行时旁的 stream-packages/*。
// 2026-12-09 起安装包不打包 Python：用户自装的 Python 需自行安装 StreamStudio 的 python/stream-* 包（pip install），
// 这时这里返回空表，按解释器自己的 site-packages 导入。
export function packagePaths({ repoRoot, executable } = {}) {
  const directories = []
  // 在有效根目录内按名称扫描解释器候选。
  const scan = (root) => {
    if (!isDirectory(root)) return
    for (const name of readdirSync(root).sort()) if (/^stream-/.test(name) && isDirectory(join(root, name))) directories.push(join(root, name))
  }
  if (repoRoot && isDirectory(join(repoRoot, 'python', 'stream-core'))) scan(join(repoRoot, 'python'))
  else if (executable) scan(join(dirname(executable), 'stream-packages'))
  return directories
}

// 作用：生成子进程环境。conda 布局（Library\bin、Library\share）与 pip 布局（osgeo/data）都兼容。
export function pythonEnvironment(executable, { packages = [], baseEnv = process.env } = {}) {
  const home = dirname(executable)
  const env = { ...baseEnv }
  const pathKey = Object.keys(env).find((key) => key.toLowerCase() === 'path') || 'PATH'
  const prefix = [home, join(home, 'Library', 'mingw-w64', 'bin'), join(home, 'Library', 'usr', 'bin'), join(home, 'Library', 'bin'), join(home, 'Scripts'), join(home, 'DLLs')]
    .filter(isDirectory)
  env[pathKey] = [...prefix, env[pathKey] || ''].filter(Boolean).join(delimiter)
  const gdalData = [join(home, 'Library', 'share', 'gdal'), join(home, 'Lib', 'site-packages', 'osgeo', 'data', 'gdal')].find(isDirectory)
  const projData = [join(home, 'Library', 'share', 'proj'), join(home, 'Lib', 'site-packages', 'osgeo', 'data', 'proj')].find(isDirectory)
  if (gdalData) env.GDAL_DATA = gdalData
  if (projData) { env.PROJ_LIB = projData; env.PROJ_DATA = projData }
  env.PYTHONPATH = packages.join(delimiter)  // 不继承外部 PYTHONPATH，避免混入别的包
  env.PYTHONUTF8 = '1'
  env.PYTHONIOENCODING = 'utf-8'
  env.PYTHONNOUSERSITE = '1'
  env.PYTHONDONTWRITEBYTECODE = '1'
  delete env.PYTHONHOME
  // numba 的磁盘缓存（组分温度整景核用 @njit(cache=True)）：缺省写在源文件旁的 __pycache__，装到 Program Files 后不可写。
  // 指到用户数据根（桌面端传来的 STREAM_STUDIO_DATA_ROOT，否则 %LOCALAPPDATA%\StreamStudio）下的 numba-cache；
  // 已设置 NUMBA_CACHE_DIR 时不动，目录建不出来就不设（Python 侧 streamcore.optional.ensure_numba_cache_dir 再找可写目录）。
  if (!env.NUMBA_CACHE_DIR) {
    const dataRoot = env.STREAM_STUDIO_DATA_ROOT || (env.LOCALAPPDATA ? join(env.LOCALAPPDATA, 'StreamStudio') : '')
    if (dataRoot) {
      const cache = join(dataRoot, 'numba-cache')
      try { mkdirSync(cache, { recursive: true }); env.NUMBA_CACHE_DIR = cache } catch {}
    }
  }
  return env
}

// 作用：请求的基本校验（Python 侧还有逐任务的完整校验）。返回错误数组。
export function basicRequestErrors(request) {
  const errors = []
  if (!request || typeof request !== 'object' || Array.isArray(request)) return ['请求须为 JSON 对象']
  if (request.kind !== REQUEST_KIND) errors.push(`kind 须为 "${REQUEST_KIND}"`)
  if (request.schemaVersion !== 1) errors.push('schemaVersion 须为 1')
  if (typeof request.task !== 'string' || !/^[a-z]+\.[a-z0-9_]+$/.test(request.task)) errors.push('task 须为形如 "inv.split_window" 的任务名')
  if (request.outputDir !== undefined && (typeof request.outputDir !== 'string' || !isAbsolute(request.outputDir))) errors.push('outputDir 须为绝对路径')
  if (request.baseDir !== undefined && (typeof request.baseDir !== 'string' || !isAbsolute(request.baseDir))) errors.push('baseDir 须为绝对路径')
  for (const key of ['inputs', 'parameters']) {
    if (request[key] !== undefined && (typeof request[key] !== 'object' || request[key] === null || Array.isArray(request[key]))) errors.push(`${key} 须为对象`)
  }
  return errors
}

// 作用：把 Python 请求的输入字段改写成引擎 STREAM 工程的字段（{file, band} / {value}，文件改成绝对路径）。
function engineField(value, baseDir) {
  if (value === undefined || value === null) return undefined
  if (typeof value === 'number') return { value }
  if (typeof value !== 'object') return undefined
  if (value.file) {
    const file = isAbsolute(value.file) ? value.file : resolve(baseDir || '.', value.file)
    return { file, band: Number.isInteger(value.band) ? value.band : 1 }
  }
  if (typeof value.value === 'number') return { value: value.value }
  return undefined
}

// 作用：分裂窗请求 → 引擎影像工程（scene）。不能用引擎表达时返回 { error }。
// 2026-12-16：补齐与 Python inv.split_window 一致的三条发射率路径——直接有效发射率、TiRT 四组分（土壤/叶片发射率 + LAI + sza/saa/vaa）、
// 以及缺太阳几何或未给发射率时的常数发射率降级，保证无 Python 安装包下可直接由 C++ 引擎完成。
export function splitWindowScene(request) {
  const inputs = request.inputs || {}
  const parameters = request.parameters || {}
  const baseDir = request.baseDir || request.outputDir
  const degraded = []
  const coefficients = typeof parameters.coefficients === 'string'
    ? (isAbsolute(parameters.coefficients) ? parameters.coefficients : resolve(baseDir || '.', parameters.coefficients)) : ''
  if (!coefficients) return { error: '缺少分裂窗系数文件（parameters.coefficients）' }
  if (/\.npz$/i.test(coefficients)) return { error: '引擎不读 LS4T 的 .npz 系数，请用引擎 JSON 或旧版 SLSTR 文本系数' }
  const btShort = engineField(inputs.btShort, baseDir)
  const btLong = engineField(inputs.btLong, baseDir)
  if (!btShort || !btLong) return { error: '缺少亮温输入 btShort/btLong' }
  const inversion = {
    target: 'split-window', coefficients, btShort, btLong,
    waterVapour: engineField(inputs.waterVapour, baseDir),
    vza: engineField(inputs.vza, baseDir)
  }
  const eShort = engineField(inputs.emissivityShort, baseDir)
  const eLong = engineField(inputs.emissivityLong, baseDir)
  const soilShort = engineField(inputs.soilEmissivityShort, baseDir)
  const soilLong = engineField(inputs.soilEmissivityLong, baseDir)
  const lai = engineField(inputs.lai, baseDir)
  const defaultShort = Number.isFinite(Number(parameters.defaultEmissivityShort)) ? Number(parameters.defaultEmissivityShort) : DEFAULT_EMISSIVITY_SHORT
  const defaultLong = Number.isFinite(Number(parameters.defaultEmissivityLong)) ? Number(parameters.defaultEmissivityLong) : DEFAULT_EMISSIVITY_LONG
  if (eShort && eLong) {
    inversion.emissivityShort = eShort
    inversion.emissivityLong = eLong
  } else if (soilShort && soilLong && lai) {
    const sza = engineField(inputs.sza, baseDir)
    const saa = engineField(inputs.saa, baseDir)
    const vaa = engineField(inputs.vaa, baseDir)
    const missing = [['sza', sza], ['saa', saa], ['vaa', vaa]].filter(([, v]) => !v).map(([k]) => k)
    if (!missing.length) {
      let leafShort = engineField(inputs.leafEmissivityShort, baseDir)
      let leafLong = engineField(inputs.leafEmissivityLong, baseDir)
      if (!leafShort || !leafLong) {
        leafShort ||= { value: DEFAULT_LEAF_EMISSIVITY }
        leafLong ||= { value: DEFAULT_LEAF_EMISSIVITY }
        degraded.push({ code: 'leaf-emissivity-default', message: `缺少叶片发射率，引擎按 ${DEFAULT_LEAF_EMISSIVITY} 计算` })
      }
      const hotspot = Number.isFinite(Number(parameters.hotspot)) && Number(parameters.hotspot) > 0 && Number(parameters.hotspot) <= 1
        ? Number(parameters.hotspot) : DEFAULT_HOTSPOT
      inversion.tirt = { lai, soilShort, soilLong, leafShort, leafLong, sza, saa, vaa, hotspot }
    } else {
      inversion.emissivityShort = { value: defaultShort }
      inversion.emissivityLong = { value: defaultLong }
      degraded.push({ code: 'emissivity-geometry-default', message: `缺少太阳/观测方位角输入（${missing.join('、')}），引擎改按常数发射率 ${defaultShort}/${defaultLong} 计算` })
    }
  } else {
    inversion.emissivityShort = { value: defaultShort }
    inversion.emissivityLong = { value: defaultLong }
    degraded.push({ code: 'emissivity-default', message: `没有发射率输入（有效发射率或土壤/叶片发射率+LAI），引擎按常数 ${defaultShort}/${defaultLong} 计算` })
  }
  if (!inversion.waterVapour) { inversion.waterVapour = { value: Number(parameters.defaultWaterVapourCm ?? 2) }; degraded.push({ code: 'water-vapour-default', message: `没有水汽输入，引擎按 ${inversion.waterVapour.value} cm 计算` }) }
  if (!inversion.vza) { inversion.vza = { value: 0 }; degraded.push({ code: 'vza-default', message: '没有观测天顶角输入，引擎按 0° 计算' }) }
  const mask = engineField(inputs.mask, baseDir)
  if (mask) inversion.mask = mask
  const overpass = typeof parameters.overpassUtc === 'string' && parameters.overpassUtc ? parameters.overpassUtc : '2000-01-01T12:00:00Z'
  return { scene: { name: 'python-fallback-split-window', overpass, inversion }, degraded }
}

const ENGINE_SCENES = {
  'inv.split_window': splitWindowScene,
  // StreamJAX 工程任务：交给引擎的是同一个工程文件，由 server/stream/index.mjs 读成影像工程后排队。
  'jax.stream_project': (request) => {
    const value = request.parameters?.project
    if (typeof value !== 'string' || !value) return { error: '缺少 parameters.project（STREAM 工程文件）' }
    const file = isAbsolute(value) ? value : resolve(request.baseDir || request.outputDir || '.', value)
    return { projectFile: file, degraded: [] }
  }
}

// 异步执行外部子进程（不阻塞 HTTP 事件循环）；超时时终止子进程并返回与 spawnSync 同形的对象。
// 2026-12-15：超时用 killProcessTree 结束整个进程树（Windows taskkill /T /F）；输出超过 maxBuffer 时截断并在结果里
//   标注 stdoutTruncated / stderrTruncated 与 error（不再静默截断）。
function spawnAsync(command, args, { env, timeout = PROBE_TIMEOUT_MS, maxBuffer = MAX_OUTPUT_BYTES, windowsHide = true } = {}) {
  return new Promise((resolveResult) => {
    let stdout = ''
    let stderr = ''
    let stdoutTruncated = false
    let stderrTruncated = false
    let settled = false
    let timedOut = false
    let child
    try {
      child = spawn(command, args, { env, windowsHide, stdio: ['ignore', 'pipe', 'pipe'] })
    } catch (error) {
      resolveResult({ status: null, stdout: '', stderr: '', error })
      return
    }
    // 仅当输出被截断时附加截断诊断。
    const truncation = () => (stdoutTruncated || stderrTruncated)
      ? { stdoutTruncated, stderrTruncated, truncationWarning: `子进程${stdoutTruncated ? '标准输出' : '错误输出'}超过 ${Math.round(maxBuffer / 1024 / 1024)} MB，已截断` }
      : {}
    // 清除超时并确保子进程结果只提交一次。
    const finish = (payload) => {
      if (settled) return
      settled = true
      if (timer) clearTimeout(timer)
      resolveResult({ ...payload, ...truncation() })
    }
    const timer = timeout > 0 ? setTimeout(() => {
      timedOut = true
      killProcessTree(child)
      finish({ status: null, stdout, stderr, error: new Error(`子进程超时（${Math.round(timeout / 1000)} s），已结束其进程树`) })
    }, timeout) : null
    timer?.unref?.()
    child.stdout?.setEncoding('utf8')
    child.stderr?.setEncoding('utf8')
    child.stdout?.on('data', (chunk) => {
      if (stdout.length + chunk.length <= maxBuffer) stdout += chunk
      else { stdout += chunk.slice(0, Math.max(0, maxBuffer - stdout.length)); stdoutTruncated = true }
    })
    child.stderr?.on('data', (chunk) => {
      if (stderr.length + chunk.length <= maxBuffer) stderr += chunk
      else { stderr += chunk.slice(0, Math.max(0, maxBuffer - stderr.length)); stderrTruncated = true }
    })
    child.on('error', (error) => finish({ status: null, stdout, stderr, error }))
    child.on('close', (code) => {
      if (timedOut) return
      // 标准输出被截断时 JSON 结果不完整：作为错误返回（错误输出截断只告警）。
      finish({ status: code, stdout, stderr, error: stdoutTruncated ? new Error(`子进程标准输出超过 ${Math.round(maxBuffer / 1024 / 1024)} MB，已截断，结果不完整`) : null })
    })
  })
}

// 2026-12-15：从子进程标准输出中提取最后一个完整的 JSON 对象（第三方库可能往 stdout 打印警告）。
// 先试整体解析；否则逐个找顶层平衡的 {…}（字符串内的括号不计），取最后一个能解析的。找不到时抛错。
export function lastJsonObject(text) {
  const source = String(text ?? '')
  try {
    const whole = JSON.parse(source.trim())
    if (whole && typeof whole === 'object') return whole
  } catch {}
  let last
  let found = false
  let start = source.indexOf('{')
  let restarts = 0
  while (start >= 0 && restarts < 10_000) {
    let depth = 0, inString = false, escaped = false, end = -1
    for (let index = start; index < source.length; index += 1) {
      const char = source[index]
      if (inString) {
        if (escaped) escaped = false
        else if (char === '\\') escaped = true
        else if (char === '"') inString = false
        continue
      }
      if (char === '"') inString = true
      else if (char === '{' || char === '[') depth += 1
      else if (char === '}' || char === ']') {
        depth -= 1
        if (depth === 0) { end = index; break }
        if (depth < 0) break
      }
    }
    if (end > start) {
      try {
        last = JSON.parse(source.slice(start, end + 1))
        found = true
        start = source.indexOf('{', end + 1)
        continue
      } catch {}
    }
    restarts += 1
    start = source.indexOf('{', start + 1)
  }
  if (!found) throw new Error('输出中没有完整的 JSON 对象')
  return last
}

// 作用：桥接层工厂。run 可注入（测试用；支持返回结果或 Promise）。
export function createPythonBridge({ repoRoot, resourceRoot, env = process.env, run = spawnAsync, now = () => Date.now() } = {}) {
  let resolved = null
  let statusCache = null
  let tasksCache = null
  let jaxResolved = null
  let pendingInterpreter = null
  let pendingJax = null
  let pendingStatus = null
  let pendingTasks = null

  // 作用：依次试候选解释器，返回第一个能 import numpy 与 streamcore 的；都不行时返回 { executable: null, tried }。
  // 异步执行并合并并发请求，避免坏解释器冻结主服务的 SSE 与停止按钮。
  async function interpreter({ refresh = false } = {}) {
    if (resolved && !refresh && now() - resolved.at < CACHE_MS) return resolved
    if (pendingInterpreter && !refresh) return pendingInterpreter
    const task = (async () => {
      const tried = []
      for (const candidate of pythonCandidates({ repoRoot, resourceRoot, env })) {
        if (!isFile(candidate.executable)) { tried.push({ ...candidate, ok: false, reason: '文件不存在' }); continue }
        const packages = packagePaths({ repoRoot, executable: candidate.executable })
        const childEnv = pythonEnvironment(candidate.executable, { packages, baseEnv: env })
        const probe = await run(candidate.executable, ['-X', 'utf8', '-B', '-c', 'import numpy, streamcore; print(numpy.__version__)'],
          { env: childEnv, encoding: 'utf8', timeout: PROBE_TIMEOUT_MS, windowsHide: true })
        if (probe.status === 0) {
          tried.push({ ...candidate, ok: true })
          resolved = { ...candidate, packages, env: childEnv, tried, at: now() }
          return resolved
        }
        const reason = probe.error ? probe.error.message : `退出码 ${probe.status}：${String(probe.stderr || '').trim().split(/\r?\n/).slice(-1)[0] || ''}`
        tried.push({ ...candidate, ok: false, reason })
      }
      resolved = { executable: null, packages: [], env: null, tried, at: now() }
      return resolved
    })()
    pendingInterpreter = task
    try { return await task } finally { if (pendingInterpreter === task) pendingInterpreter = null }
  }

  // 选择可用解释器后执行任务并解析 JSON 输出。
  async function runJson(args, timeout) {
    const python = await interpreter()
    if (!python.executable) return { ok: false, error: '找不到可用的 Python 运行时', tried: python.tried }
    const result = await run(python.executable, ['-X', 'utf8', '-B', '-m', 'streamcore.run', ...args],
      { env: python.env, encoding: 'utf8', timeout, windowsHide: true, maxBuffer: MAX_OUTPUT_BYTES })
    if (result.status !== 0) return { ok: false, error: result.error ? result.error.message : `退出码 ${result.status}：${String(result.stderr || result.stdout || '').trim().slice(-400)}` }
    // 2026-12-15：标准输出被截断时报错；容错提取最后一个完整 JSON 对象（第三方库可能往 stdout 打印警告）。
    if (result.stdoutTruncated) return { ok: false, error: result.error?.message || result.truncationWarning }
    try {
      const payload = lastJsonObject(result.stdout)
      return { ok: true, payload, ...(result.truncationWarning ? { warning: result.truncationWarning } : {}) }
    } catch (error) { return { ok: false, error: `输出无法解析：${error.message}` } }
  }

  // 作用：GET /api/stream/python/status。解释器、各库版本、GDAL 读写自检、JAX 是否可用、各任务是否就绪。
  async function status({ refresh = false } = {}) {
    if (statusCache && !refresh && now() - statusCache.at < CACHE_MS) return statusCache.value
    if (pendingStatus && !refresh) return pendingStatus
    const task = (async () => {
      const python = await interpreter({ refresh })
      const base = { interpreter: python.executable, source: python.source || null, packages: python.packages, tried: python.tried.map(({ source, executable, ok, reason }) => ({ source, executable, ok, reason: reason || null })) }
      let value
      if (!python.executable) value = { available: false, ...base, error: '找不到可用的 Python 运行时（已试过上面列出的位置）；有引擎实现的任务会改由引擎执行', engineFallbackTasks: Object.keys(ENGINE_FALLBACK_TASKS) }
      else {
        const result = await runJson(['--status'], STATUS_TIMEOUT_MS)
        value = result.ok ? { available: true, ...base, ...result.payload } : { available: false, ...base, error: result.error }
      }
      const jax = await jaxInterpreter({ refresh })
      value.jaxInterpreter = { executable: jax.executable, version: jax.version || null, reason: jax.reason || null }
      statusCache = { at: now(), value }
      return value
    })()
    pendingStatus = task
    try { return await task } finally { if (pendingStatus === task) pendingStatus = null }
  }

  // 作用：GET /api/stream/python/tasks。Python 可用时转发 --list-tasks，否则只列可回退到引擎的任务。
  async function tasks({ refresh = false } = {}) {
    if (tasksCache && !refresh && now() - tasksCache.at < CACHE_MS) return tasksCache.value
    if (pendingTasks && !refresh) return pendingTasks
    const task = (async () => {
      const result = await runJson(['--list-tasks'], PROBE_TIMEOUT_MS)
      const value = result.ok
        ? { pythonAvailable: true, ...result.payload }
        : { pythonAvailable: false, error: result.error, kind: 'stream-python-tasks', schemaVersion: 1, tasks: FALLBACK_TASK_LIST }
      tasksCache = { at: now(), value }
      return value
    })()
    pendingTasks = task
    try { return await task } finally { if (pendingTasks === task) pendingTasks = null }
  }

  // 作用：JAX 解释器（STREAM_JAX_PYTHON；不在默认安装包里）。能 import jax、streamcore、streamjax 才算可用。
  async function jaxInterpreter({ refresh = false } = {}) {
    if (jaxResolved && !refresh && now() - jaxResolved.at < CACHE_MS) return jaxResolved
    if (pendingJax && !refresh) return pendingJax
    const task = (async () => {
      const executable = env.STREAM_JAX_PYTHON ? resolve(String(env.STREAM_JAX_PYTHON).replace(/^"|"$/g, '')) : ''
      if (!executable || env.STREAM_STUDIO_PYTHON_DISABLED === '1') { jaxResolved = { executable: null, at: now(), reason: '未设置 STREAM_JAX_PYTHON' }; return jaxResolved }
      if (!isFile(executable)) { jaxResolved = { executable: null, at: now(), reason: `STREAM_JAX_PYTHON 指向的文件不存在：${executable}` }; return jaxResolved }
      const packages = packagePaths({ repoRoot, executable })
      const childEnv = pythonEnvironment(executable, { packages, baseEnv: env })
      const probe = await run(executable, ['-X', 'utf8', '-B', '-c', 'import jax, streamcore, streamjax; print(jax.__version__)'],
        { env: childEnv, encoding: 'utf8', timeout: PROBE_TIMEOUT_MS * 2, windowsHide: true })
      jaxResolved = probe.status === 0
        ? { executable, source: 'STREAM_JAX_PYTHON', packages, env: childEnv, version: String(probe.stdout || '').trim(), at: now() }
        : { executable: null, at: now(), reason: `STREAM_JAX_PYTHON 不能导入 jax/streamjax：${String(probe.stderr || probe.error?.message || '').trim().split(/\r?\n/).slice(-1)[0]}` }
      return jaxResolved
    })()
    pendingJax = task
    try { return await task } finally { if (pendingJax === task) pendingJax = null }
  }

  // 同步构造引擎回退计划（不触碰 Python 解释器，供任务收尾 collect 回退调用）。
  function planEngineFallback(request, fallbackReason = '') {
    const errors = basicRequestErrors(request)
    if (errors.length) { const error = new Error(`Python 任务请求无效：${errors.join('；')}`); error.code = 'invalid-request'; throw error }
    const builder = ENGINE_SCENES[request.task]
    if (!builder) {
      const error = new Error(`${fallbackReason}；任务 ${request.task} 没有引擎实现，无法执行。请安装 Python 及 StreamStudio Python 包并设置 STREAM_PYTHON`)
      error.code = 'python-unavailable'
      throw error
    }
    const built = builder(request)
    if (built.error) {
      const error = new Error(`${fallbackReason}；且该请求不能改由引擎执行：${built.error}`)
      error.code = 'python-unavailable'
      throw error
    }
    return { mode: 'engine', scene: built.scene, projectFile: built.projectFile, degraded: [{ code: 'engine-fallback', message: `由引擎执行（${fallbackReason}）` }, ...built.degraded], reason: fallbackReason }
  }

  // 作用：决定一个请求怎么执行：python（返回命令）或 engine（返回引擎 scene），都不行时抛错并说明缺什么。
  async function plan(request, { preferEngine = false, reason = '' } = {}) {
    const errors = basicRequestErrors(request)
    if (errors.length) { const error = new Error(`Python 任务请求无效：${errors.join('；')}`); error.code = 'invalid-request'; throw error }
    const python = preferEngine ? { executable: null } : await interpreter()
    let fallbackReason = reason
    if (python.executable) {
      const state = await status()
      const taskState = state?.tasks?.[request.task]
      if (!state.available) fallbackReason = `Python 运行时自检失败：${state.error || ''}`
      else if (taskState && !taskState.ready) fallbackReason = `Python 任务 ${request.task} 缺少依赖：${taskState.missing.join('、')}`
      else if (!taskState && state.tasks) { const error = new Error(`未知的 Python 任务：${request.task}`); error.code = 'unknown-task'; throw error }
      else return { mode: 'python', command: { executable: python.executable, env: python.env, cwd: dirname(python.executable) }, interpreter: python.executable, source: python.source }
    } else if (!fallbackReason) fallbackReason = '找不到可用的 Python 运行时'
    if (!preferEngine && JAX_TASKS.has(request.task)) {
      const jax = await jaxInterpreter()
      if (jax.executable) return { mode: 'python', command: { executable: jax.executable, env: jax.env, cwd: dirname(jax.executable) }, interpreter: jax.executable, source: jax.source }
      fallbackReason = `${fallbackReason}；${jax.reason}`
    }
    return planEngineFallback(request, fallbackReason)
  }

  // 清空解释器、任务列表与环境状态的探测缓存。
  return { interpreter, jaxInterpreter, status, tasks, plan, planEngineFallback, invalidate: () => { resolved = null; jaxResolved = null; statusCache = null; tasksCache = null } }
}
