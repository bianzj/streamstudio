// ==========================================================================
// 文件：server.mjs
// 功能：StreamStudio 的 Node 服务端入口（HTTP + SSE + 后台计算线程），既被 Electron 主进程
//       加载，也可独立运行（--api-only 只提供 /api）。负责工程文件读写、调起原生引擎、
//       读取/解码结果（TIFF、ENVI、面元/体元 JSON）并回传给 Vite 前端（src/renderer）。
// 主要模块（按文件内出现顺序）：
//   1. 常量、环境变量与全局运行状态（超时、结果缓存、后台线程池 heavyTasks、STREAM 服务）
//   2. 引擎定位与白名单（executable/allowedEngine）、计算设备枚举、文件 SHA-256 缓存
//   3. 隔离运行目录与 run-manifest（createIsolatedRun/writeRunManifest/frozenRunInputProblems）
//   4. 进程重置（resetSimulationProcesses）、JSON 响应与带缓存的结果读取（sendCachedResult）
//   5. 路径安全与路径映射（pathWithin/realPathWithin、normalizeHostPath、windowsPath 等）
//   6. Stream3D 代理部署检查（sceneProxyDeployment/Health）与 SSE 事件广播（emit）
//   7. 面元规模预检（runPreflight、assertFacetScale）与大气查找表采样（LUT、Planck）
//   8. 输出命名、面元/体元辐射结果读取与 TIFF 导出（readRadiosityResult、
//      writeRadiosityTiffForAngle 等）、面元逐步导出的 worker 调度
//   9. 工程文件读写与迁移、USD 同步、新建/另存/示例工程
//   10. 结果列表/删除、ENVI→TIFF 转换、TIFF/ENVI/DEM 读取与拉伸、结果对比
//   11. api()：全部 /api/* 路由的分发（运行、停止、气象、结果、STREAM 等）
//   12. 后台线程入口（task-service/task-once worker）、HTTP 服务器启动与退出清理
// 数据流：前端 → /api → 读写工程 JSON → 创建隔离运行目录并启动 stream-engine.exe → 进度经 SSE
//       推送 → 运行结束后在后台线程把引擎输出转成 TIFF/影像 → 前端按需通过 /api 读取结果。
// 与其他文件：src/renderer/src/project-schema.js、project-unified.js（工程模型与校验）；
//       server/stream/*（STREAM 遥感模拟服务）；server/result-cache.mjs（结果 LRU 缓存与
//       二进制编码）；server/task-pool.mjs（线程池）；tools/*.mjs（运行时场景、USD、篷布）。
// 约定：温度 K；波长 nm；角度除特别说明外为度；路径在内部统一为宿主机路径（normalizeHostPath），
//       返回给前端时用 windowsPath 转成 Windows 形式。histream 退出码见 ENGINE_EXIT。
// 同一文件在多个文件范围内被分段加注释，函数/段落边界由相应负责人处理。
// ==========================================================================

import { createServer } from 'node:http'
import { execFile, spawn, spawnSync } from 'node:child_process'
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads'
// 2026-12-15：node:readline 只用于已删除的 FacetEB 逐节点握手，导入一并删除。
import { closeSync, copyFileSync, cpSync, createReadStream, existsSync, fstatSync, lstatSync, mkdirSync, openSync, readFileSync, readSync, realpathSync, readdirSync, renameSync, rmdirSync, rmSync, statSync, unlinkSync, writeFileSync, writeSync } from 'node:fs'
import { copyFile as copyFileAsync, cp as cpAsync } from 'node:fs/promises'
import { createHash, randomUUID } from 'node:crypto'
import { inflateSync } from 'node:zlib'
import { basename, delimiter, dirname, extname, isAbsolute, join, relative, resolve } from 'node:path'
import { homedir } from 'node:os'
import { fileURLToPath } from 'node:url'
import {
  MAX_RESULT_BYTES, THREE_DIMENSIONAL_FACET_SAMPLE_LIMIT, copyFacetSidecars, facetResultBytes, facetResultCount,
  facetSidecarFiles, isFacetResultFile as isRadiosityResultFile, readFacetResult as readRadiosityResult,
  RecordFileReader, assertResultFileSize, loadVisibleSurfaceRecords, readFloat32LEFile, removeFacetResult,
  sampleFacetResult as sampleRadiosityResult
} from './server/facet-result.mjs'
import { applyNewProjectWind, BUILTIN_METEO_PATH, createDefaultProject, DEFAULT_SCENE_MODEL, normalizeMeteoPath, normalizeProject, normalizeRunTimeoutMinutes, PROJECT_MODES, PROJECT_SCHEMA_VERSION, sensorBandValues, sensorViewAngles, stringifyProject, validateProject } from './src/renderer/src/project-schema.js'
import { applySceneToUnified, sceneProjectToUnified, isUnifiedProject, normalizeUnified, stringifyUnifiedProject, unifiedToSceneProject, validateUnifiedVersion } from './src/renderer/src/project-unified.js'
import { prepareRuntimeSceneProject, RUNTIME_SCENE_PREFIX, sceneRasterRefs } from './tools/runtime-scene.mjs'
import { generateTarpCover } from './tools/tarp-cover.mjs'
import { exportProjectUsd } from './tools/usd-export.mjs'
import { buildProjectFromUsd } from './tools/usd-import.mjs'
import { nativeEngineCandidates, resolveNativeEngine } from './server/native-engine.mjs'
import { SEPROJECT_FILE, engineProjectSection, isEngineProject, solverDescriptor, stringifyEngineProject } from './server/engine-project.mjs'
import { prepareAsciiRun, sweepAsciiAliases } from './server/ascii-path.mjs'
import { DEFAULT_OSSE_OBSERVATIONS, INVERSION_PARAMETERS, OBSERVATION_FIELDS, runFacetInversion, runFacetOsse, stopFacetInversionEngines } from './server/facet-inversion.mjs'
import { runSceneRetrieval, runSceneRetrievalOsse, stopSceneRetrievalEngines } from './server/scene-retrieval/index.mjs'
import { createStreamService } from './server/stream/index.mjs'
import { listProjectRuns, ownedRun, projectHistoryScope, projectRunProducts, sceneHistoryConfig, worstConvergenceNode } from './server/run-history.mjs'
import { pruneRunsInBackground, publishRunManifest, RUN_KINDS, SCENE_RUN_KIND, SCENE_RUN_KINDS, setRunPinned } from './server/run-retention.mjs'
import { renameSyncRetry } from './server/fs-retry.mjs'
import { backendFallbackWarning, createBackendTracker } from './server/engine-backend.mjs'
import { summarizeCarbonWater } from './server/carbon-water.mjs'
import { mapStreamScenePaths } from './server/stream/config.mjs'
import { BINARY_RESULT_TYPE, ByteLru, encodeBinaryResult, fileStamp, resultCacheBudgets } from './server/result-cache.mjs'
import { createRasterTools } from './server/stream/rasters.mjs'
// 2026-12-15：TIFF/BigTIFF 按需读取与 IFD 解析（readTiff 与 rasters.mjs readTiffHeader 共用）。
import { openFileReader, readTiffDirectory } from './server/tiff-ifd.mjs'
import { createTaskPool, ownedBytes, receivedBytes, runTaskOnce, serveTaskOnce, serveTasks } from './server/task-pool.mjs'
import { ENGINE_EXIT, isSceneSolver, legacySolverMode, normalizeSolverMode, solverLabel } from './src/renderer/src/engine-protocol.generated.js'
// 2026-12-15：大气参数范围共用一处定义（三维 / 像元同值）。
import { bandToNm, brightnessTemperature, clampAtmosphereValue, OPTICAL_MAX_NM, planckRadiance } from './src/renderer/src/param-defaults.js'

// 模块 1：路径根、版本号与运行模式开关。
// PROJECT_ROOT 为源码根；RESOURCE_ROOT 为打包后的资源根（可由环境变量覆盖），GUI 输出目录在其下。
const PROJECT_ROOT = dirname(fileURLToPath(import.meta.url))
const APP_VERSION = (() => { try { return JSON.parse(readFileSync(join(PROJECT_ROOT, 'package.json'), 'utf8')).version || '' } catch { return '' } })()
const HELP_DOCUMENTS = { user: 'Stream_Studio_User_Manual_CN.pdf', theory: 'Stream_Studio_Theory_Manual_CN.pdf' }
// 读取环境变量：按顺序取第一个非空值，兼容新旧前缀（STREAM_STUDIO_* / HISTREAM_STUDIO_*）。
const envSetting = (...names) => {
  for (const name of names) {
    const value = process.env[name]
    if (value !== undefined && value !== '') return value
  }
  return undefined
}
const RESOURCE_ROOT = resolve(envSetting('STREAM_STUDIO_RESOURCE_ROOT', 'HISTREAM_STUDIO_RESOURCE_ROOT') || PROJECT_ROOT)
const GUI_OUTPUT_DIR = join(RESOURCE_ROOT, 'gui')
// --api-only：只提供 /api，不托管前端静态文件。
const apiOnly = process.argv.includes('--api-only')
const modes = new Set(PROJECT_MODES)
// 仅将三维求解器别名换成场景格式，保留其他输入。
const resolveSceneMode = (value) => (isSceneSolver(value) ? legacySolverMode(value) : value)
const MODEL_ROOT = join(PROJECT_ROOT, 'models')
// 共享只读资源根（安装包 resources/ 或开发树 assets/、tests/）：大气 LUT、纹理库、内置示例输入等。
// 这些文件每次运行不复制，只在 run-manifest 记录文件身份；工程内或用户自己的外部文件才复制到 input/assets/。
const SHARED_ASSET_ROOTS = [...new Set([
  join(RESOURCE_ROOT, 'assets'), join(RESOURCE_ROOT, 'engine'), join(RESOURCE_ROOT, 'tests'),
  join(PROJECT_ROOT, 'assets'), join(PROJECT_ROOT, 'tests', 'inputs'),
  join(MODEL_ROOT, 'bin_x64', 'Release')
].map((path) => resolve(path)))]
// 三维预览（/api/project/read、/api/project/image）可读的共享只读库：assets 与 tests/inputs。
// 仓库内测试工程用 ../inputs/… 引用共享的 OBJ、位置文件和纹理，运行时已按 SHARED_ASSET_ROOTS 放行，预览必须一致，
// 否则打开工程后场景资源全被拒绝。只开放这两处：不含 engine、models 下的可执行文件，也不含 tests 下其他工程目录。
const PREVIEW_SHARED_ROOTS = [...new Set([
  join(RESOURCE_ROOT, 'assets'), join(RESOURCE_ROOT, 'tests', 'inputs'),
  join(PROJECT_ROOT, 'assets'), join(PROJECT_ROOT, 'tests', 'inputs')
].map((path) => resolve(path)))]
// Optional Stream3D integration. Paths are supplied by the deployment
// environment; developer-machine locations must never be compiled into the
// product or exposed in the shipped server.
const SCENE_PROXY_BACKEND = 'scene-proxy'
const LEGACY_PROXY_BACKEND = 'histream-proxy'
const DEFAULT_SCENE_PROXY_MANIFEST = ''
const DEFAULT_SCENE_PROXY_RUNNER = ''
const DEFAULT_SCENE_PROXY_PYTHON = ''
// 面元数量上限（2026-11-26 起可调）。引擎本身没有面元数量限制，这里只是运行前的资源保护：
//   - 回归算例 forest 约 15.8 M 面元可在光线查询后端正常运行（加速结构约 808 MiB ≈ 53 B/三角形）；
//   - 缺省 20 M：加速结构约 1 GiB、每侧缓冲约 2–3 GiB，常见 12–24 GiB 显存可容纳，且高于已验证的 15.8 M；
//   - 超过 60 % 上限会给出警告（预检）。
// 覆盖顺序：工程 control.maxFacetTriangles（正整数）> 环境变量 STREAM_STUDIO_MAX_FACET_TRIANGLES > 缺省。
const DEFAULT_MAX_FACET_TRIANGLES = 20_000_000
// 把三角面上限向下取整并排除非法数值。
const parseTriangleLimit = (value) => {
  const number = Math.floor(Number(value))
  return Number.isFinite(number) && number >= 1000 ? number : 0
}
const MAX_FACET_TRIANGLES = parseTriangleLimit(process.env.STREAM_STUDIO_MAX_FACET_TRIANGLES) || DEFAULT_MAX_FACET_TRIANGLES
// 优先从工程控制段读取面元规模限制。
const projectFacetLimit = (project) =>
  parseTriangleLimit(project?.configuration?.control?.maxFacetTriangles) || MAX_FACET_TRIANGLES
// 光线查询后端的显存估计：加速结构约 53 B/三角形（15.8 M → 808 MiB），再加每侧（正反各 1 侧）若干缓冲
// （面积、法向、温度/辐射度等，粗估 2 × 24 B/三角形）。数值为粗估，用于预检提示，不用于拦截。
const RAYQUERY_BYTES_PER_TRIANGLE = 53
const RAYQUERY_SIDE_BYTES_PER_TRIANGLE = 48
// 结果文件体积粗估（字节/三角形/个结果文件）：JSON 约 580 B（森林 1580 万面元的 facetrt.json 约 9.2 GB，
// 见 docs/facet-binary-output.md；用户手册的 500 万面元约 2 GB 对应 400 B，取较大者）；
// 二进制格式每个值存 4 字节 float32，JSON 约 12 字节，故约为 JSON 的 1/3。
const FACET_OUTPUT_BYTES_PER_TRIANGLE = { json: 580, binary: 195 }
const FACET_OUTPUT_WARN_BYTES = 8 * 1024 ** 3
// 单次三维运行的硬上限：超时即终止整棵进程树；结果体积超过上限则跳过读取与结果处理。
const RUN_TIMEOUT_MS = Number(process.env.STREAM_STUDIO_RUN_TIMEOUT_MS) || 15 * 60 * 1000
// 工程可用 control.runTimeoutMinutes（1–1440 分钟）覆盖；0/缺省用上面的服务端默认。
const projectRunTimeoutMs = (project) => {
  const minutes = normalizeRunTimeoutMinutes(project?.configuration?.control?.runTimeoutMinutes)
  return minutes ? minutes * 60000 : RUN_TIMEOUT_MS
}
// 按时间长短把毫秒预算格式化为分钟或秒。
const runTimeoutLabel = (ms = RUN_TIMEOUT_MS) => (ms >= 60000
  ? `${Math.round(ms / 60000)} 分钟`
  : `${Math.max(1, Math.round(ms / 1000))} 秒`)
// 退出码只在 protocol/engine.json 定义（由 tools/generate-engine-protocol.mjs 生成 C++ 头与 JS 模块）。
// FacetEB 的审计不一致与资源创建失败共用退出码 3，用 energyVerification 区分。
function voxelEbNodeDiagnostics(outputDir, requestedNodes) {
  const completed = [], failed = []
  for (const node of requestedNodes) {
    const diagnosticFile = `diagnostics/energy_balance_node=${node}.json`
    let report
    // A stopped process may leave its last diagnostic incomplete.
    try { report = JSON.parse(readFileSync(join(outputDir, diagnosticFile), 'utf8')) } catch { break }
    if (report?.kind !== 'voxel-energy-balance-diagnostics' || report.node !== node || typeof report.stateCommitted !== 'boolean') break
    const convergence = report.convergenceStatus
      ? { convergenceStatus: report.convergenceStatus, failedUnits: report.failedUnits, totalUnits: report.totalUnits,
          unconvergedFraction: report.unconvergedFraction, maxUnconvergedFraction: report.maxUnconvergedFraction,
          // 超过 maxUnconvergedFraction 的节点只标注“结果可疑”，不再中止（引擎 2026-12-01 起）；旧引擎没有该字段。
          ...(report.exceedsMaxUnconvergedFraction === true ? { exceedsMaxUnconvergedFraction: true } : {}) }
      : {}
    const entry = { node, julianTime: report.julianTime, iterations: report.temperatureIterations,
      converged: report.convergenceStatus ? report.convergenceStatus === 'passed' : report.stateCommitted,
      stateCommitted: report.stateCommitted, diagnosticFile, ...convergence,
      // 2026-12-09：开 MOST 时引擎在 50 轮内未闭合会做 1/L 括号法回退（迭代数可超过 50）；是否用了回退只看这个诊断字段，
      //   不用“迭代数 == 预算”判断（formula-ve-conv-report.md §2.1）。关 MOST 或旧引擎没有该字段。
      ...(Number.isFinite(report.stability?.bracketFallbackIterations) ? { bracketFallbackIterations: report.stability.bracketFallbackIterations } : {}) }
    if (!entry.stateCommitted) {
      failed.push(entry)
      break
    }
    completed.push(entry)
  }
  return { completed, failed }
}
const defaultSceneAsset = join(RESOURCE_ROOT, 'assets', 'obj-library', 'building', 'house_a.obj')
// 引擎候选路径（按优先级）：打包的 engine/、再依次为开发机的 Release/Debug 构建目录。
const engineCandidates = nativeEngineCandidates(RESOURCE_ROOT, MODEL_ROOT)
// 静态文件 MIME 表（前端托管用）；resultImageMime 仅用于结果影像的回传。
const mime = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml', '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', '.gif': 'image/gif', '.bmp': 'image/bmp', '.wasm': 'application/wasm', '.json': 'application/json; charset=utf-8', '.ico': 'image/x-icon', '.woff2': 'font/woff2' }
const resultImageMime = { '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', '.gif': 'image/gif', '.bmp': 'image/bmp' }
// 全局运行状态：同一时刻只允许一个引擎子进程（child）；runPreparing 表示正在准备运行目录，
// resettingProcesses 防止并发重置，projectFile/projectDir 为当前打开的工程，clients 为 SSE 连接集合。
let child = null
let runPreparing = false
// Set by /api/stop or /api/reset while /api/run is still preparing its isolated
// input directory.  The preparation sequence checks it after every await and
// aborts before spawning the engine.
let runPreparationCanceled = false
let childExecutable = ''
let resettingProcesses = false
let sceneProxyRequestInFlight = false
let projectFile = ''
let projectDir = ''
let projectFileChooser = null
// 同一时间只允许一个“打开工程”对话框；重复请求复用进行中的 Promise，避免叠出多个 PowerShell 进程。
let pendingProjectChoice = null
const clients = new Set()
// 常驻工作线程数可设为 0，让读取任务在服务线程内执行。
const TASK_WORKERS = (() => {
  const raw = process.env.STREAM_STUDIO_TASK_WORKERS
  const count = raw === undefined || raw === '' ? 2 : Math.floor(Number(raw))
  return Number.isFinite(count) ? Math.max(0, Math.min(8, count)) : 2
})()
// 服务线程的接口响应与常驻线程的栅格缓存共享一个预算。
const resultCacheBudget = resultCacheBudgets(TASK_WORKERS)
const resultCache = new ByteLru(resultCacheBudget.main)
// 后台计算线程池：结果读取、TIFF 导出等重 CPU/IO 任务在 worker 中运行，避免阻塞 HTTP 事件循环；
// TASK_WORKERS=0 时退化为在服务线程内同步执行（runInline）。
const heavyTasks = createTaskPool({
  size: TASK_WORKERS,
  // 按服务模式启动可复用的重任务线程。
  createWorker: () => new Worker(new URL(import.meta.url), facetStepWorkerOptions('task-service', {
    cacheBytes: resultCacheBudget.worker
  })),
  // 线程不可用时走同一套本地任务分发。
  runInline: (task, args) => runHeavyTaskInline(task, args)
})
const POSTPROCESS_TIMEOUT_MS = (() => {
  const raw = process.env.STREAM_STUDIO_POSTPROCESS_TIMEOUT_MS
  const value = raw === undefined || raw.trim() === '' ? NaN : Number(raw)
  return Number.isFinite(value) && value >= 0 ? Math.min(Math.ceil(value), 2 ** 31 - 1) : 10 * 60 * 1000
})()

// 给后处理阶段单独计时，关联运行、阶段和节点。
function watchPostprocess(running, work, phase, label, node) {
  if (!POSTPROCESS_TIMEOUT_MS) return work
  let timer
  const deadline = new Promise((_, reject) => {
    timer = setTimeout(() => {
      running.scenePostprocessTimeout = { phase, limitMs: POSTPROCESS_TIMEOUT_MS, ...(node === undefined ? {} : { node }) }
      const error = new Error(`${label}超时（${runTimeoutLabel(POSTPROCESS_TIMEOUT_MS)}）`)
      error.code = 'POSTPROCESS_TIMEOUT'
      reject(error)
      if (running.facetWorker) void running.facetWorker.terminate().catch(() => {})
    }, POSTPROCESS_TIMEOUT_MS)
    timer.unref()
  })
  return Promise.race([work, deadline]).finally(() => clearTimeout(timer))
}

// 运行结束后的出图/ENVI 转换：一次性线程，结束后释放全部内存；“停止”可终止它。
function runPostprocessTask(running, task, args) {
  if (!TASK_WORKERS && !POSTPROCESS_TIMEOUT_MS) return Promise.resolve().then(() => runHeavyTaskInline(task, args))
  let current = null
  const work = runTaskOnce({
    task, args, runInline: POSTPROCESS_TIMEOUT_MS ? undefined : runHeavyTaskInline,
    // 为单次任务创建独立线程。
    createWorker: () => new Worker(new URL(import.meta.url), facetStepWorkerOptions('task-once', { task, args, cacheBytes: 0 })),
    // 跟踪当前工作线程，让停止操作能终止对应任务。
    onWorker: (worker) => {
      if (worker) { current = worker; running.facetWorker = worker }
      else if (running.facetWorker === current) running.facetWorker = null
    }
  })
  return watchPostprocess(running, work, task, task === 'facet-tiff' ? '面元结果出图' : 'ENVI 结果转换')
}
// STREAM remote-sensing image simulation: an independent module with its own API, queue and events.
// STREAM 遥感影像模拟服务：独立模块，把本文件的 json/body/readTiff 等工具函数注入，避免循环依赖。
// 2026-12-15：另注入 readTiffBands（轻量多波段取值）与 projectAssetPath（资源路径解析，只此一份实现）。
const streamService = createStreamService({ resourceRoot: RESOURCE_ROOT, modelRoot: MODEL_ROOT, json, body, readTiff, readTiffBands, normalizeHostPath, windowsPath, projectAssetPath,
  // 将线程返回的字节封装为可直接响应的 JSON。
  runTask: (task, args, options) => heavyTasks.run(task, args, options).then(toJsonBytes) })

// 返回第一个存在的引擎候选；都不存在时返回首选路径（供后续报“找不到引擎”）。
function executable() {
  return resolveNativeEngine(engineCandidates)
}

// 作用：校验请求给出的引擎路径只能是内置候选或环境变量白名单中的路径，返回匹配到的规范路径。
// 输入：请求中的 engine 字符串（空则用默认引擎）；不在白名单时抛错。
// 说明：Windows 下路径比较忽略大小写；同时按 realpath 比较以处理 junction/符号链接。
// /api/run must never spawn an arbitrary program supplied by a request.
function allowedEngine(value) {
  if (!String(value || '').trim()) return executable()
  const requested = normalizeHostPath(value)
  const allowed = [
    ...engineCandidates,
    ...String(envSetting('STREAM_STUDIO_ENGINE_ALLOWLIST', 'HISTREAM_STUDIO_ENGINE_ALLOWLIST') || '').split(delimiter)
      .map((item) => item.trim()).filter(Boolean).map((item) => resolve(normalizeHostPath(item)))
  ]
  // 统一路径分隔符和平台大小写规则，作为文件标识。
  const identity = (path) => {
    const normalized = resolve(path).replaceAll('\\', '/')
    return process.platform === 'win32' ? normalized.toLowerCase() : normalized
  }
  const match = allowed.find((candidate) => sameResolvedPath(candidate, requested) || identity(candidate) === identity(requested))
  if (!match) throw new Error(`不允许的引擎路径：${windowsPath(requested)}（仅允许内置引擎或 STREAM_STUDIO_ENGINE_ALLOWLIST 中列出的路径）`)
  return match
}

// 计算设备枚举：以引擎路径为键缓存 Promise，避免每次都创建 Vulkan 实例。
const deviceListCache = new Map()
// Asks the engine for its GPUs and CPU driver; cached per engine because a
// Vulkan instance takes a few seconds to create.
function listComputeDevices(engine, refresh = false) {
  if (!existsSync(engine)) return Promise.reject(new Error(`找不到 stream-engine：${windowsPath(engine)}`))
  if (!refresh && deviceListCache.has(engine)) return deviceListCache.get(engine)
  const pending = new Promise((resolveDevices, reject) => {
    execFile(engine, ['--list-devices'], { cwd: dirname(engine), windowsHide: true, encoding: 'utf8', timeout: 60000, maxBuffer: 4 * 1024 * 1024 }, (error, stdout, stderr) => {
      const line = String(stdout || '').split(/\r?\n/).find((item) => /^(STREAM_ENGINE_DEVICES|HISTREAM_DEVICES)\t/.test(item))
      if (!line) return reject(new Error(`查询计算设备失败：${String(stderr || error?.message || '').trim() || '引擎无输出'}`))
      try { resolveDevices(JSON.parse(line.slice(line.indexOf('\t') + 1))) } catch (parseError) { reject(parseError) }
    })
  })
  deviceListCache.set(engine, pending)
  pending.catch(() => deviceListCache.delete(engine))
  return pending
}

// 模块：文件 SHA-256 身份（fileIdentity/fileIdentityAsync）。run-manifest 要记录引擎、工程、气象的哈希，
// 用于运行后校验输入是否被改动。
// SHA-256 按 (路径, mtime, size) 缓存：引擎 exe、气象文件等在每次运行准备时都要记录哈希，
// 内容未变时不再整文件重读。文件在哈希期间被改动（前后身份不一致）则不缓存。
const fileHashCache = new Map()
// 仅当摘要计算前后文件标记相同时缓存结果。
const rememberFileHash = (before, sha256) => {
  const after = fileStamp(before.path)
  if (after?.key === before.key) fileHashCache.set(before.path, { key: before.key, sha256 })
}

// 作用：同步计算文件的 {path, bytes, sha256}，命中缓存时不重读；文件不存在返回 null。
// 说明：分 1 MB 块读入；仅用于小文件或非关键路径，运行准备请用 fileIdentityAsync。
function fileIdentity(path) {
  const resolved = resolve(normalizeHostPath(path))
  const stamp = fileStamp(resolved)
  if (!stamp) return null
  const cached = fileHashCache.get(stamp.path)
  if (cached?.key === stamp.key) return { path: resolved, bytes: stamp.size, sha256: cached.sha256 }
  const hash = createHash('sha256')
  const descriptor = openSync(resolved, 'r')
  const buffer = Buffer.allocUnsafe(1024 * 1024)
  try {
    let count
    while ((count = readSync(descriptor, buffer, 0, buffer.length, null)) > 0) hash.update(buffer.subarray(0, count))
  } finally { closeSync(descriptor) }
  const sha256 = hash.digest('hex')
  rememberFileHash(stamp, sha256)
  return { path: resolved, bytes: statSync(resolved).size, sha256 }
}

// 运行准备阶段用的流式版本：大文件（引擎、气象、工程）分块读入，不阻塞事件循环。
async function fileIdentityAsync(path) {
  const resolved = resolve(normalizeHostPath(path))
  const stamp = fileStamp(resolved)
  if (!stamp) return null
  const cached = fileHashCache.get(stamp.path)
  if (cached?.key === stamp.key) return { path: resolved, bytes: stamp.size, sha256: cached.sha256 }
  const hash = createHash('sha256')
  await new Promise((resolveHash, reject) => {
    createReadStream(resolved, { highWaterMark: 1024 * 1024 })
      .on('data', (chunk) => hash.update(chunk))
      .on('error', reject)
      .on('end', resolveHash)
  })
  const sha256 = hash.digest('hex')
  rememberFileHash(stamp, sha256)
  return { path: resolved, bytes: statSync(resolved).size, sha256 }
}

// 作用：合并 patch 并原子写出 run-manifest.json（先写 .tmp 再 rename），同时刷新 updatedAt。
// manifest 记录本轮运行的输入哈希、请求的节点/视角、已完成产物，供运行后复核。
function writeRunManifest(run, patch = {}) {
  Object.assign(run.manifest, patch, { updatedAt: new Date().toISOString() })
  publishRunManifest(run.outputDir, run.manifest)
}

// 作用：出图前复核“冻结工程”和“气象快照”的 SHA-256 与 manifest 一致，返回发现的问题（空数组 = 一致）。
// 2026-12-05 起不再拒绝出图（健壮优先）：调用方照常出图，把问题作为警告写进日志与清单。
// 冻结资源按 mtime + 大小比较（不含 ctime：同步盘、杀毒软件只改属性时 ctime 也会变）。
// Image export rereads the frozen project and meteorology; report (not refuse)
// if either changed after the run recorded its hashes.
function frozenRunInputProblems(manifest, runInput) {
  const problems = []
  const checks = [
    [runInput, manifest.runtimeInput?.sha256, '本轮冻结工程'],
    [manifest.meteorology?.snapshot?.path, manifest.meteorology?.snapshot?.sha256, '本轮气象快照']
  ]
  for (const [path, expected, label] of checks) {
    if (!expected) continue
    let actual = null
    try { actual = path ? fileIdentity(path) : null } catch {}
    if (!actual || actual.sha256 !== expected) problems.push(`${label}在运行后被修改或丢失：${windowsPath(path || '')}`)
  }
  // 冻结资源复核：复制的资源查 input/assets/，共享库资源查原始路径；大文件用文件身份而不是重算哈希。
  const contentKey = (key) => String(key || '').split('|').slice(-3, -1).join('|') // mtime|size
  for (const asset of manifest.frozenAssets || []) {
    const absolute = asset.shared ? normalizeHostPath(asset.original) : join(manifest.inputDirectory || '', asset.path)
    const stamp = fileStamp(absolute)
    if (!stamp || contentKey(stamp.key) !== contentKey(asset.stamp)) problems.push(`本轮冻结资源在运行后被修改或丢失：${windowsPath(absolute)}`)
  }
  return problems
}

// 作用：列出运行目录（含 process、.facet_steps 子目录）中的产物文件，返回相对路径（正斜杠、已排序）。
// 排除 manifest、源工程副本和引擎的临时文件。
function runProductPaths(directory) {
  const files = []
  for (const subdirectory of [directory, join(directory, 'process'), join(directory, '.facet_steps')]) {
    if (!existsSync(subdirectory)) continue
    for (const entry of readdirSync(subdirectory, { withFileTypes: true })) {
      if (entry.isFile() && !['run-manifest.json', 'run-manifest.json.tmp', 'source-project.json'].includes(entry.name)
        && !/^\.(stream|histream)-transient-/.test(entry.name) && !entry.name.endsWith('.partial')) files.push(join(subdirectory, entry.name))
    }
  }
  return files.map(path => relative(directory, path).replaceAll('\\', '/')).sort()
}

// 2026-12-15：LiDAR / 毫米波点云产物识别（引擎 lidar.cpp / mmwave_radar.cpp 在运行目录以 <fileName> 为前缀写出
//   <p>.las、<p>_waveforms.bin、<p>_footprints.csv、<p>_points.csv、<p>_summary.json、<p>_ra_fNNN.tif；
//   前缀取 configuration.lidar/mmwave.fileName，缺省 lidar / mmwave）。这些产物暂不在界面展示（listResults 过滤），
//   但由 runProductPaths 登记进 run-manifest，计入 hasResults，删除三维结果时一并删除。
const POINT_CLOUD_SENSORS = { lidar: 'lidar', mmwave: 'mmwave' }
const POINT_CLOUD_SUFFIX = /^(?:\.las|_waveforms\.bin|_footprints\.csv|_points\.csv|_summary\.json|_ra_f\d+\.tiff?)$/

// 作用：从一个工程/快照文档里收集 lidar/mmwave 的 fileName（configuration.*、根级 *、modes.*.configuration.* 均可）。
function pointCloudPrefixesFromDocument(document, found = { lidar: new Set(), mmwave: new Set() }, depth = 0) {
  if (!document || typeof document !== 'object' || Array.isArray(document) || depth > 4) return found
  for (const [key, value] of Object.entries(document)) {
    if (!value || typeof value !== 'object' || Array.isArray(value)) continue
    if (key in POINT_CLOUD_SENSORS) {
      const name = typeof value.fileName === 'string' ? basename(normalizeHostPath(value.fileName.trim())) : ''
      if (name) found[key].add(name)
    } else pointCloudPrefixesFromDocument(value, found, depth + 1)
  }
  return found
}

// 作用：求某运行目录的点云产物前缀（读运行快照；读不到或未配置时用缺省前缀）。
function pointCloudPrefixes(directory) {
  const found = { lidar: new Set(), mmwave: new Set() }
  for (const snapshot of [join(directory, 'input', 'project.json'), join(directory, 'input', SEPROJECT_FILE), join(directory, 'source-project.json')]) {
    try { pointCloudPrefixesFromDocument(JSON.parse(readFileSync(snapshot, 'utf8').replace(/^\uFEFF/, '')), found) } catch {}
  }
  return Object.entries(found).flatMap(([sensor, names]) => names.size ? [...names] : [POINT_CLOUD_SENSORS[sensor]])
}

// 作用：判断文件名是否为点云产物（前缀 + 已知后缀，不区分大小写）。
function isPointCloudProductName(name, prefixes) {
  const lower = basename(String(name || '')).toLowerCase()
  return prefixes.some(prefix => {
    const head = String(prefix || '').toLowerCase()
    return head && lower.startsWith(head) && POINT_CLOUD_SUFFIX.test(lower.slice(head.length))
  })
}

// 作用：为一次运行创建隔离输出目录 <outDir>/runs/<runId>，冻结输入并写出初始 manifest。
// 输入：工程文件路径 input、规范化后的 project、运行模式 mode、引擎路径 engine。
// 输出：{ runId, outputDir, manifest, meteoPath }。
// 步骤 1：确定气象文件（缺省/内置名 → 引擎旁 defined/meteo.txt）并计算哈希；能量平衡模式必须有气象。
// 步骤 2：由 meteo.start/end 展开本轮要计算的节点（与引擎规则一致，至少一个节点）。
// 步骤 3：组装 manifest（请求的视角、观测几何、是否出图/过程输出），记录引擎 build-manifest。
// 步骤 4：创建目录，复制源工程为 source-project.json，写 manifest。
async function createIsolatedRun(input, project, mode, engine) {
  const baseDir = dirname(input)
  const root = resolve(baseDir, normalizeHostPath(project.configuration.outDir || 'output'))
  const runId = new Date().toISOString().replace(/[:.]/g, '-') + '-' + randomUUID().slice(0, 8)
  const outputDir = join(root, 'runs', runId)
  const configuredMeteo = String(project.configuration.meteo?.path || '')
  const meteoPath = !configuredMeteo || normalizeMeteoPath(configuredMeteo) === BUILTIN_METEO_PATH
    ? join(dirname(engine), 'defined', 'meteo.txt') : projectAssetPath(configuredMeteo, baseDir)
  const meteo = await fileIdentityAsync(meteoPath)
  if (isEnergyBalanceMode(mode) && !meteo) throw new Error('找不到本轮气象驱动：' + meteoPath)
  const [sourceInput, engineIdentity] = await Promise.all([fileIdentityAsync(input), fileIdentityAsync(engine)])
  const sensor = project.configuration.sensor
  const perspective = ['perspective', 'central', 'center'].includes(String(sensor.projection))
  // 节点范围的规整与引擎一致：start 非负，end 至少为 start+1。
  // Requested nodes follow the engine rule (fileio_json.cpp / facetrtcore.cpp):
  // start = max(0, start), end = max(start + 1, end) — end <= start still runs one node.
  const meteoStart = Math.max(0, Math.round(Number(project.configuration.meteo?.start) || 0))
  const meteoEnd = Math.max(meteoStart + 1, Math.round(Number(project.configuration.meteo?.end) || 0))
  // meteo.end has no upper bound in the project schema.  Budget the requested
  // node list here so a malformed/edited project cannot allocate an unbounded
  // array before the engine is spawned.
  const MAX_REQUESTED_NODES = 100000
  if (isEnergyBalanceMode(mode) && meteoEnd - meteoStart > MAX_REQUESTED_NODES) {
    throw new Error(`请求的模拟节点数 ${meteoEnd - meteoStart} 超过上限 ${MAX_REQUESTED_NODES}；请缩小 meteo.start/end 范围`)
  }
  const nodes = isEnergyBalanceMode(mode)
    ? Array.from({ length: meteoEnd - meteoStart }, (_, index) => meteoStart + index) : []
  const run = { runId, outputDir, manifest: {
    kind: SCENE_RUN_KIND, schemaVersion: 1, runId, mode, status: 'preparing', startedAt: new Date().toISOString(),
    outputDir: windowsPath(outputDir),
    sourceInput, engine: engineIdentity, meteorology: meteo,
    ...sceneHistoryConfig(mode, project.configuration),
    requested: { nodes, nodeCount: isEnergyBalanceMode(mode) ? nodes.length : 1,
      viewAngles: perspective ? [[sensor.vza, sensor.vaa]] : sensorViewAngles(sensor, project.configuration.light.azimuth),
      observation: {
        planeAzimuth: project.configuration.light.azimuth,
        principalPlane: !perspective && Boolean(sensor.principalPlane),
        hemisphere: !perspective && Boolean(sensor.hemisphere),
        projection: sensor.projection
      },
      image: Boolean(sensor.image), process: processOutputEnabled(JSON.stringify(project), mode) },
    completed: { nodes: [], nodeCount: 0, products: [] }
  } }
  const buildManifestPath = join(dirname(engine), 'build-manifest.json')
  if (existsSync(buildManifestPath)) {
    try {
      const build = JSON.parse(readFileSync(buildManifestPath, 'utf8'))
      run.manifest.build = { ...fileIdentity(buildManifestPath), applicationVersion: build.applicationVersion, sourceTreeSha256: build.sourceTreeSha256 }
    } catch { run.manifest.build = { ...fileIdentity(buildManifestPath), unreadable: true } }
  }
  mkdirSync(outputDir, { recursive: true })
  await copyFileAsync(input, join(outputDir, 'source-project.json'))
  writeRunManifest(run)
  return { ...run, meteoPath }
}

// 用信号 0 探测进程是否存在（不发送真实信号）。
function processExists(pid) {
  if (!pid) return false
  try { process.kill(pid, 0); return true }
  catch { return false }
}

// 封装 Windows taskkill.exe，返回 { label, killed, detail }；失败不抛出，由调用方判断。
function taskkill(args, label) {
  return new Promise((resolveTaskkill) => {
    execFile('taskkill.exe', args, { windowsHide: true, encoding: 'utf8', maxBuffer: 1024 * 1024 }, (error, stdout, stderr) => {
      resolveTaskkill({ label, killed: !error, detail: String(stdout || stderr || '').trim() })
    })
  })
}

// 作用：终止本服务启动的引擎进程树（“重置模拟环境”）。只杀自己的进程，不波及其他实例。
// 输出：{ activePid, terminated }；进程无法终止时抛错并恢复 child 状态。
async function resetSimulationProcesses() {
  if (resettingProcesses) throw new Error('模拟环境正在重置')
  resettingProcesses = true
  const running = child
  // 引擎已退出、只在做结果后处理时不按 PID 结束进程（PID 可能已被系统复用）。
  const runningPid = running && !running.sceneFinished ? running.pid || 0 : 0
  if (running) running.sceneReset = true
  const results = []
  try {
    // 步骤 1：先终止后处理 worker；sceneReset 标记让引擎退出回调不再按失败处理。
    if (running?.facetWorker) { try { await running.facetWorker.terminate() } catch {} }
    if (process.platform === 'win32') {
      // Only this server's own engine tree; other Stream Studio instances or
      // validation scripts may be running stream-engine.exe concurrently.
      if (runningPid) results.push(await taskkill(['/PID', String(runningPid), '/T', '/F'], `PID ${runningPid}`))
    } else if (running) {
      running.kill('SIGKILL')
      results.push({ label: `PID ${runningPid}`, killed: true, detail: '' })
    }
    // 步骤 2：杀进程后复核；仍存在则回滚状态并报错，不清空 child。
    if (runningPid && processExists(runningPid)) {
      if (running) running.sceneReset = false
      child = running
      throw new Error(`无法终止模拟进程 PID ${runningPid}`)
    }
    child = null
    childExecutable = ''
    return { activePid: runningPid || null, terminated: results.filter((item) => item.killed).map((item) => item.label) }
  } finally {
    resettingProcesses = false
  }
}


// 模块 4：HTTP 响应工具。所有 JSON 响应都带防嵌入头（禁止被 iframe 嵌入）。
const FRAME_HEADERS = { 'X-Frame-Options': 'DENY', 'Content-Security-Policy': "frame-ancestors 'none'" }

// 后台线程已序列化好的 JSON 响应体（UTF-8 字节），json() 原样发送，与 JSON.stringify 结果逐字节相同。
class JsonBytes {
  // 保存已序列化的字节，避免再次编码。
  constructor(bytes) { this.bytes = bytes }
}

// 统一的 JSON 响应；值为 JsonBytes 时直接发送后台线程已序列化的字节，避免主线程二次序列化。
function json(response, status, value) {
  response.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', ...FRAME_HEADERS })
  response.end(value instanceof JsonBytes ? value.bytes : JSON.stringify(value))
}

// 编码结果读取响应：二进制块（客户端声明支持且有大数组时）或 JSON。在后台线程中执行。
function encodeResultPayload(result, binary) {
  const encoded = binary ? encodeBinaryResult(result) : null
  return encoded
    ? { bytes: encoded, contentType: BINARY_RESULT_TYPE }
    : { bytes: Buffer.from(JSON.stringify(result), 'utf8'), contentType: 'application/json; charset=utf-8' }
}

// 结果读取分发（在后台线程执行）：按 kind 选择 ENVI/风场 TIFF/TIFF/面元/过程结果读取器。
function produceResult(kind, path, band, { bands, maximumSide } = {}) {
  if (kind === 'frame') return readTiffFrame(path, bands, maximumSide)
  if (kind === 'envi') return readEnvi(path, band)
  if (kind === 'wind') return readWindTiff(path)
  if (kind === 'tiff') return readTiff(path, band)
  if (kind === 'facet') {
    const result = sampleRadiosityResult(path)
    return { ...result, path: windowsPath(result.path) }
  }
  if (kind === 'process') {
    const result = readProcessResult(path)
    return { ...result, path: windowsPath(result.path) }
  }
  throw new Error(`未知的结果类型：${kind}`)
}

// 正在计算的同一响应（同一缓存键）只算一次，后到的请求等待同一结果。
const resultInFlight = new Map()

// 结果读取接口：已编码的响应按依赖文件的 (路径, mtime, size) + 变体缓存，X-Cache 标明命中与否。
// 请求头 Accept 含 BINARY_RESULT_TYPE 时，大数值数组（几何、逐面元/体元指标）以二进制块回传；
// 否则保持原来的 JSON。读取、解析与编码在后台线程执行（job = { kind, path, band }）。
async function sendCachedResult(request, response, dependencies, variant, job) {
  const binary = String(request.headers.accept || '').includes(BINARY_RESULT_TYPE)
  // 步骤 1：由依赖文件的 (路径, mtime, size)、变体和编码方式拼出缓存键；任一依赖文件不存在则不缓存。
  const stamps = dependencies.map((path) => fileStamp(path))
  const key = stamps.every(Boolean) ? `result:${variant}|${binary ? 'binary' : 'json'}|${stamps.map((stamp) => stamp.key).join('|')}` : ''
  let cached = key ? resultCache.get(key) : undefined
  const hit = Boolean(cached)
  // 步骤 2：未命中时合并同键的并发请求（resultInFlight），交给后台线程读取并编码。
  if (!cached) {
    let pending = key ? resultInFlight.get(key) : undefined
    if (!pending) {
      pending = heavyTasks.run('result-read', { ...job, binary }, { key: job.path }).then(({ bytes, contentType }) => {
        const produced = { payload: receivedBytes(bytes), contentType }
        // 读取期间文件被改写（引擎仍在写出）时不缓存，下次重新读取。
        if (key && dependencies.every((path, index) => fileStamp(path)?.key === stamps[index].key)) resultCache.set(key, produced, produced.payload.length, stamps)
        return produced
      })
      if (key) {
        resultInFlight.set(key, pending)
        // 只清除当前请求自己的占位，保留后续同键任务。
        const forget = () => { if (resultInFlight.get(key) === pending) resultInFlight.delete(key) }
        pending.then(forget, forget)
      }
    }
    cached = await pending
  }
  const { payload, contentType } = cached
  if (process.env.STREAM_STUDIO_RESULT_CACHE_DEBUG === '1') {
    console.log(`STREAM STUDIO: 结果缓存 ${hit ? 'hit' : 'miss'} ${variant} ${(payload.length / 1048576).toFixed(2)} MB，占用 ${(resultCache.bytes / 1048576).toFixed(1)}/${(resultCache.limit / 1048576).toFixed(0)} MB，${windowsPath(dependencies[0])}`)
  }
  // 步骤 3：写出响应；X-Cache 标明 hit/miss，no-store 避免浏览器自行缓存。
  response.writeHead(200, {
    'Content-Type': contentType,
    'Content-Length': payload.length, 'Cache-Control': 'no-store', 'X-Cache': hit ? 'hit' : 'miss', ...FRAME_HEADERS
  })
  response.end(payload)
}

// 过程结果的缓存依赖：元数据 + 数据文件；面元几何另依赖 geometryFile（缺省 ../faceteb.json）。
function processResultDependencies(metadataPath, metadata) {
  const dependencies = [metadataPath, resolve(dirname(metadataPath), String(metadata.dataFile || ''))]
  if (metadata.geometry === 'facet') {
    const geometryPath = resolve(dirname(metadataPath), String(metadata.geometryFile || '../faceteb.json'))
    // 二进制格式的几何数组在旁路 .bin 中，一并作为缓存依赖。
    dependencies.push(geometryPath, ...facetSidecarFiles(geometryPath))
  }
  return dependencies
}

// 模块 5：路径安全。pathWithin 做纯字符串层面的“是否在 root 之内”判断（root 本身也算）。
function pathWithin(root, candidate) {
  const base = resolve(root)
  const target = resolve(candidate)
  const rel = relative(base, target)
  return rel === '' || (rel !== '..' && !rel.startsWith(`..${process.platform === 'win32' ? '\\' : '/'}`) && !isAbsolute(rel))
}

// 在 pathWithin 基础上解析符号链接/junction 的真实路径，防止通过链接逃出 root。
// allowMissing=true 时对尚不存在的目标，改查其最近的已存在祖先。
function realPathWithin(root, candidate, allowMissing = false) {
  let realRoot
  try { realRoot = realpathSync(root) } catch { return false }
  let realTarget
  try { realTarget = realpathSync(candidate) }
  catch {
    if (!allowMissing || !pathWithin(realRoot, candidate)) return false
    let ancestor = resolve(candidate)
    while (!existsSync(ancestor)) {
      const parent = dirname(ancestor)
      if (parent === ancestor) return false
      ancestor = parent
    }
    try { return pathWithin(realRoot, realpathSync(ancestor)) } catch { return false }
  }
  return pathWithin(realRoot, realTarget)
}

// 比较已存在路径的实际指向。
function sameResolvedPath(left, right) {
  if (!existsSync(left) || !existsSync(right)) return false
  try {
    const a = resolve(realpathSync(left)).replaceAll('\\', '/')
    const b = resolve(realpathSync(right)).replaceAll('\\', '/')
    return process.platform === 'win32' ? a.toLowerCase() === b.toLowerCase() : a === b
  } catch { return false }
}

// 预览读取白名单：当前工程目录，或 PREVIEW_SHARED_ROOTS 中的共享只读库。
// 用 realPathWithin 解析真实路径，工程或共享库内指向库外的链接/junction 仍被拒绝。
// baseDir：界面所在工程的目录（请求带 projectPath 时，见 requestProject）；缺省用服务端记录的当前工程。
function previewReadAllowed(path, baseDir = projectDir) {
  return Boolean((baseDir && realPathWithin(baseDir, path)) || PREVIEW_SHARED_ROOTS.some((root) => realPathWithin(root, path)))
}

// 作用：取一次工程内操作的目标工程（2026-12-05）。界面在请求里带 projectPath（它当前打开的 project.json），
// 服务端按它定位，不再依赖服务端自己记的“当前工程”——两者可能分叉（运行中新建工程、另存为期间又改动等），
// 原先导入的 OBJ/纹理会写进另一个工程目录。没带 projectPath 的旧调用方仍用服务端记录的当前工程。
function requestProject(projectPath) {
  const value = String(projectPath || '').trim()
  if (value) {
    const file = resolveProjectFile(value)
    return { file, dir: dirname(file) }
  }
  if (!projectDir || !projectFile) throw new Error('请先新建或打开工程')
  return { file: projectFile, dir: projectDir }
}

// 代理产物的哈希缓存：体量很大，仅在 size 或 mtime 变化时重算。
const sha256Cache = new Map()

// Proxy artifacts include large dense volumes; rehash only when size or mtime changes.
function sha256File(path) {
  const key = resolve(path)
  const stat = statSync(key)
  const cached = sha256Cache.get(key)
  if (cached && cached.size === stat.size && cached.mtimeMs === stat.mtimeMs) return cached.hash
  const hash = fileIdentity(key).sha256
  sha256Cache.set(key, { size: stat.size, mtimeMs: stat.mtimeMs, hash })
  return hash
}

// 模块 6：Stream3D代理部署检查。
// 作用：读取并严格校验代理部署清单（manifest），确认模型、体数据、抓取帧等产物齐全、路径受控、
//       SHA-256 与清单固定值一致；只有全部通过 ready 才为 true。
// 输入：环境变量 STREAM_STUDIO_PROXY_MANIFEST/RUNNER/PYTHON（可信的 runner 与 python 白名单）。
// 输出：{ manifestPath, deployment, paths, ready, reason, missing, issues }；清单不可用时 deployment=null。
// 说明：代理后端不调用原生引擎（native_engine_invoked 必须为 false），因此清单格式/路径检查偏严格。
function sceneProxyDeployment() {
  const configuredManifest = String(envSetting('STREAM_STUDIO_PROXY_MANIFEST', 'HISTREAM_STUDIO_PROXY_MANIFEST') || DEFAULT_SCENE_PROXY_MANIFEST).trim()
  if (!configuredManifest) {
    return { manifestPath: '', deployment: null,
      reason: 'The fixed-scene proxy is not configured; set STREAM_STUDIO_PROXY_MANIFEST, STREAM_STUDIO_PROXY_RUNNER and STREAM_STUDIO_PROXY_PYTHON before launching Stream Studio.' }
  }
  const manifestPath = resolve(normalizeHostPath(configuredManifest))
  if (!existsSync(manifestPath)) {
    return { manifestPath, deployment: null, reason: 'The fixed-scene proxy bundle is not installed; run the full-volume training --phase bundle command.' }
  }
  let deployment
  try { deployment = JSON.parse(readFileSync(manifestPath, 'utf8')) }
  catch (error) { return { manifestPath, deployment: null, reason: `Cannot read the fixed-scene proxy deployment manifest: ${error.message}` } }
  if (!deployment || typeof deployment !== 'object') return { manifestPath, deployment: null, reason: 'Invalid fixed-scene proxy deployment manifest.' }
  if (deployment.format !== 'stream3d-histream-proxy-deployment-v1' || deployment.backend !== LEGACY_PROXY_BACKEND
      || deployment.native_engine_invoked !== false) {
    return { manifestPath, deployment: null, reason: 'Unsupported or unsafe fixed-scene proxy deployment manifest.' }
  }
  // 步骤 1：清单中所有模型/体数据/结果路径必须落在声明的 artifact_root 内，防止清单指向任意位置。
  const artifactRoot = resolve(normalizeHostPath(deployment.artifact_root || ''))
  const artifactPaths = [deployment.model_path, deployment.volume_schema_path,
    deployment.volume_join_audit_path, deployment.training_report_path, deployment.result_root,
    ...Object.values(deployment.volume_paths || {})]
  if (!artifactRoot || artifactPaths.some((item) => !item || !pathWithin(artifactRoot, normalizeHostPath(item)))) {
    return { manifestPath, deployment: null, reason: 'Proxy model/volume paths escape the declared artifact root.' }
  }
  const paths = {
    manifest: manifestPath,
    runner: resolve(normalizeHostPath(deployment.runner_path || '')),
    python: resolve(normalizeHostPath(deployment.python_executable || '')),
    capture: resolve(normalizeHostPath(deployment.capture_root || '')),
    model: resolve(normalizeHostPath(deployment.model_path || '')),
    artifactRoot,
    resultRoot: resolve(normalizeHostPath(deployment.result_root || '')),
  }
  // 步骤 2：清单里的 runner/python 必须与环境变量配置的受信任路径一致（防止清单替换可执行文件）。
  const trustedRunner = String(envSetting('STREAM_STUDIO_PROXY_RUNNER', 'HISTREAM_STUDIO_PROXY_RUNNER') || DEFAULT_SCENE_PROXY_RUNNER).trim()
  const trustedPython = String(envSetting('STREAM_STUDIO_PROXY_PYTHON', 'HISTREAM_STUDIO_PROXY_PYTHON') || DEFAULT_SCENE_PROXY_PYTHON).trim()
  const pathIssues = []
  // 将宿主路径规范化为跨请求的比较键。
  const pathIdentity = (value) => {
    const normalized = resolve(normalizeHostPath(value)).replaceAll('\\', '/')
    return process.platform === 'win32' ? normalized.toLowerCase() : normalized
  }
  if (!trustedRunner) pathIssues.push('STREAM_STUDIO_PROXY_RUNNER is not configured.')
  else if (!sameResolvedPath(paths.runner, trustedRunner)) pathIssues.push('Manifest runner path is outside the configured proxy runner allowlist.')
  if (!trustedPython) pathIssues.push('STREAM_STUDIO_PROXY_PYTHON is not configured.')
  else if (!sameResolvedPath(paths.python, trustedPython)) pathIssues.push('Manifest Python path is outside the configured proxy Python allowlist.')
  // 步骤 3：固定要求 4 个热状态体数据（DOY173 的 12–15 时），并要求源工程输入文件的 SHA 清单与规范文件集合完全一致。
  const expectedStateKeys = ['DOY173_12-00', 'DOY173_13-00', 'DOY173_14-00', 'DOY173_15-00']
  if (JSON.stringify(Object.keys(deployment.volume_paths || {}).sort()) !== JSON.stringify(expectedStateKeys.slice().sort())
      || JSON.stringify(Object.keys(deployment.volume_sha256 || {}).sort()) !== JSON.stringify(expectedStateKeys.slice().sort())) {
    pathIssues.push('Deployment must pin exactly the four supported thermal-state volume files.')
  }
  const sourceRoot = resolve(normalizeHostPath(deployment.source_root || ''))
  const expectedSourcePaths = [
    join(sourceRoot, 'project.json'),
    join(sourceRoot, 'output', 'process', 'voxel_scene_links.bin'),
    join(sourceRoot, 'output', 'process', 'material_sensor_spectra.csv'),
    join(sourceRoot, 'meteorology', 'meteo_beijing_2019.txt'),
    join(sourceRoot, 'thermal_solver.log'),
  ]
  for (const key of expectedStateKeys) {
    const thermal = `voxelthermal_T=${key}.bin`
    const geometry = `voxelrt_T=${key}.bin`
    expectedSourcePaths.push(join(sourceRoot, 'output', 'process', thermal),
      join(sourceRoot, 'output', 'process', geometry), join(sourceRoot, 'output', 'process', geometry.replace(/\.bin$/i, '.json')))
  }
  const actualSourcePaths = Object.keys(deployment.required_source_inputs_sha256 || {})
  if (new Set(actualSourcePaths.map(pathIdentity)).size !== expectedSourcePaths.length
      || expectedSourcePaths.some((item) => !actualSourcePaths.some((candidate) => pathIdentity(candidate) === pathIdentity(item)))) {
    pathIssues.push('Deployment source-input SHA list must exactly cover all 17 canonical project/material/thermal/geometry/meteo files.')
  }
  // 步骤 4：校验抓取数据（capture）清单：源根一致、每个 episode 的 frames.jsonl 都在 capture 根内且被 SHA 清单覆盖。
  const expectedCapturePaths = [join(paths.capture, 'manifest.json')]
  try {
    const captureManifest = JSON.parse(readFileSync(expectedCapturePaths[0], 'utf8'))
    if (captureManifest.sourceRoot && pathIdentity(captureManifest.sourceRoot) !== pathIdentity(sourceRoot)) {
      pathIssues.push('Capture source root differs from the deployment source root.')
    }
    for (const episode of captureManifest.episodes || []) {
      if (!episode.path || episode.path.includes('..') || isAbsolute(normalizeHostPath(episode.path))) throw new Error('invalid episode path')
      const framePath = join(paths.capture, episode.path, 'frames.jsonl')
      if (!pathWithin(paths.capture, framePath)) throw new Error('episode path escapes capture root')
      expectedCapturePaths.push(framePath)
    }
    if (pathIdentity(deployment.capture_manifest_path || '') !== pathIdentity(expectedCapturePaths[0])) {
      pathIssues.push('Capture manifest path does not match the fixed capture root.')
    }
  } catch (error) { pathIssues.push(`Cannot validate capture hash list: ${error.message}`) }
  const actualCapturePaths = Object.keys(deployment.required_capture_inputs_sha256 || {})
  if (new Set(actualCapturePaths.map(pathIdentity)).size !== expectedCapturePaths.length
      || expectedCapturePaths.some((item) => !actualCapturePaths.some((candidate) => pathIdentity(candidate) === pathIdentity(item)))) {
    pathIssues.push('Deployment capture-input SHA list must exactly cover capture manifest and every episode frame file.')
  }
  // 步骤 5：解析符号链接后的真实路径也必须在 artifact_root 内；结果目录允许尚不存在。
  const containedArtifactFiles = [paths.model,
    resolve(normalizeHostPath(deployment.volume_schema_path || '')),
    resolve(normalizeHostPath(deployment.volume_join_audit_path || '')),
    resolve(normalizeHostPath(deployment.training_report_path || '')),
    ...Object.values(deployment.volume_paths || {}).map((item) => resolve(normalizeHostPath(item)))]
  if (containedArtifactFiles.some((item) => !realPathWithin(paths.artifactRoot, item))) {
    pathIssues.push('A model or dense volume resolves outside the artifact root.')
  }
  if (!realPathWithin(paths.artifactRoot, paths.resultRoot, true)) {
    pathIssues.push('Proxy result directory resolves outside the artifact root.')
  }
  // 步骤 6：检查所有必需文件存在，并逐个核对 SHA-256（缺少固定哈希本身也算问题）。
  const required = [paths.runner, paths.python, paths.capture, paths.model,
    resolve(normalizeHostPath(deployment.volume_schema_path || '')),
    resolve(normalizeHostPath(deployment.volume_join_audit_path || '')),
    resolve(normalizeHostPath(deployment.training_report_path || '')),
    ...Object.values(deployment.volume_paths || {}).map((item) => resolve(normalizeHostPath(item))),
    ...Object.keys(deployment.required_source_inputs_sha256 || {}).map((item) => resolve(normalizeHostPath(item))),
    ...Object.keys(deployment.required_capture_inputs_sha256 || {}).map((item) => resolve(normalizeHostPath(item)))]
  const missing = required.filter((item) => !existsSync(item))
  const hashIssues = []
  const hashChecks = [
    [paths.runner, deployment.runner_sha256, 'runner'],
    [paths.model, deployment.model_sha256, 'model'],
    [resolve(normalizeHostPath(deployment.volume_schema_path || '')), deployment.volume_schema_sha256, 'volume schema'],
    [resolve(normalizeHostPath(deployment.volume_join_audit_path || '')), deployment.volume_join_audit_sha256, 'volume join audit'],
    [resolve(normalizeHostPath(deployment.training_report_path || '')), deployment.training_report_sha256, 'training report'],
    ...Object.entries(deployment.volume_paths || {}).map(([key, path]) => [resolve(normalizeHostPath(path)), deployment.volume_sha256?.[key], `volume ${key}`]),
    ...Object.entries(deployment.required_source_inputs_sha256 || {}).map(([path, hash]) => [resolve(normalizeHostPath(path)), hash, `source ${basename(path)}`]),
    ...Object.entries(deployment.required_capture_inputs_sha256 || {}).map(([path, hash]) => [resolve(normalizeHostPath(path)), hash, `capture ${basename(path)}`]),
  ]
  for (const [path, expected, label] of hashChecks) {
    if (!expected) { hashIssues.push(`Missing pinned SHA256: ${label}`); continue }
    if (!existsSync(path)) continue
    try {
      if (sha256File(path) !== String(expected).toLowerCase()) hashIssues.push(`SHA256 mismatch: ${label}`)
    } catch (error) { hashIssues.push(`Cannot verify ${label}: ${error.message}`) }
  }
  const issues = [...pathIssues, ...hashIssues]
  const reason = missing.length ? `Missing proxy runtime inputs: ${missing.join(', ')}`
    : issues.length ? issues.join(' ') : null
  return { manifestPath, deployment, paths, ready: missing.length === 0 && issues.length === 0,
    reason, missing, issues }
}

// 作用：把部署检查结果整理成对前端展示的健康信息（路径转 Windows 形式）；includeFrames 且 ready 时附带支持的帧列表。
// nativeEngineInvoked 恒为 false：代理后端不运行原生 histream。
function sceneProxyHealth(includeFrames = false) {
  const active = sceneProxyDeployment()
  if (!active.deployment) return {
    backend: SCENE_PROXY_BACKEND, ready: false, manifestPath: windowsPath(active.manifestPath),
    reason: active.reason, nativeEngineInvoked: false,
  }
  const d = active.deployment
  const info = {
    backend: SCENE_PROXY_BACKEND, ready: active.ready, manifestPath: windowsPath(active.manifestPath),
    runnerPath: windowsPath(active.paths.runner), pythonExecutable: windowsPath(active.paths.python),
    captureRoot: windowsPath(active.paths.capture), artifactRoot: windowsPath(active.paths.artifactRoot),
    captureId: d.capture_id, captureScope: d.capture_scope, captureDate: d.capture_date,
    sourceProjectSha256: d.source_project_sha256, nativeEngineSha256: d.native_engine_sha256,
    shape: d.output_shape, bandNames: d.output_band_names, bandUnits: d.output_band_units,
    frameCount: d.supported_frames?.length || 0,
    portability: d.portability, reason: active.reason, nativeEngineInvoked: false,
  }
  if (includeFrames && active.ready) info.supportedFrames = d.supported_frames
  return info
}

// 向所有 SSE 客户端广播一条事件（data: <JSON>）；用于运行进度、日志、完成通知。
function emit(payload) {
  const line = `data: ${JSON.stringify(payload)}\n\n`
  for (const response of clients) response.write(line)
}

// 模块 5b：请求安全与请求体读取。仅接受环回地址的 Host/Origin。
const LOOPBACK_HOSTNAMES = new Set(['127.0.0.1', 'localhost', '[::1]'])
// Largest legitimate payload is a 64 MB DEM sent as base64 inside JSON.
const MAX_REQUEST_BYTES = 160 * 1024 * 1024
// DEM 导入上限：解码后 64 MB（前端 src/renderer/src/main.js 的 importDem 同值）；
// base64 文本长度上限由它推出（每 3 字节编码为 4 字符，向上取整），用于在解码前先拒绝过大的请求，
// 解码后仍按字节数再检查一次。
const MAX_DEM_BYTES = 64 * 1024 * 1024
const MAX_DEM_BASE64_CHARS = Math.ceil(MAX_DEM_BYTES / 3) * 4
const LARGE_REQUEST_BYTES = 4 * 1024 * 1024

// 解析 URL 并只接受本机回环主机名。
function isLoopbackHostname(value) {
  try { return LOOPBACK_HOSTNAMES.has(new URL(value).hostname) } catch { return false }
}

// 作用：判断请求是否来自外站/非本机，返回拒绝原因（空串表示放行）。
// 检查：Host 必须是环回地址；有 Origin 时必须是环回；非 GET/HEAD 必须是 application/json。
// The API can spawn executables and write files, so browsers on other sites
// (CSRF) or rebinding DNS names must never reach it. A JSON Content-Type forces
// a CORS preflight that this server never approves.
// 安全说明：Host/Origin/Content-Type 与 Sec-Fetch-Site（仅 same-origin/none）已校验，
// 结果读取也限制在工程输出/已识别运行目录；仍没有会话令牌，同机进程可调用 API。
function foreignRequestReason(request) {
  if (!isLoopbackHostname(`http://${request.headers.host || ''}`)) return 'Host 不是本机地址'
  const origin = request.headers.origin
  if (origin !== undefined && !isLoopbackHostname(origin)) return '拒绝跨站请求'
  // Browsers attach Sec-Fetch-Site to <img>/<script> GETs that carry no
  // Origin.  Only allow same-origin or direct navigation.
  const site = String(request.headers['sec-fetch-site'] || '')
  if (site && site !== 'same-origin' && site !== 'none') return '拒绝跨站请求'
  if (request.method !== 'GET' && request.method !== 'HEAD'
      && !/^application\/json\b/i.test(request.headers['content-type'] || '')) return 'API 请求必须使用 application/json'
  return ''
}

// 作用：读取并解析 JSON 请求体（必须为对象），总量超过 MAX_REQUEST_BYTES 报错；
//       超过 LARGE_REQUEST_BYTES 的大请求在后台线程解析，避免阻塞事件循环。
async function body(request) {
  const chunks = []
  let size = 0
  for await (const chunk of request) {
    size += chunk.length
    if (size > MAX_REQUEST_BYTES) throw new Error(`请求体超过 ${MAX_REQUEST_BYTES / 1024 / 1024}MB`)
    chunks.push(chunk)
  }
  // 大请求体（导入 OBJ/DEM/纹理的 Base64 或文本内容）在后台线程解析，避免长时间 JSON.parse 阻塞。
  const data = size > LARGE_REQUEST_BYTES
    ? await heavyTasks.run('parse-json', { bytes: ownedBytes(Buffer.concat(chunks)) }, { transfer: true })
    : JSON.parse(Buffer.concat(chunks).toString('utf8') || '{}')
  if (!data || typeof data !== 'object' || Array.isArray(data)) throw new Error('请求体须为 JSON 对象')
  return data
}

// 清理导入的 OBJ 文本：去掉 mtllib/usemtl 材质引用行，统一换行，末尾只留一个换行。
function sanitizeObjContent(value) {
  const content = String(value || '')
    .split(/\r?\n/)
    .filter((line) => !/^\s*(mtllib|usemtl)\b/i.test(line))
    .join('\n')
    .trimEnd()
  return content ? content + '\n' : ''
}

// 作用：校验并规范化用户导入的波谱文件文本。格式：第 1 行波长，第 2 行反射率，可选第 3 行透射率；
//       以空白/逗号/分号分隔，# 之后为注释；缺省透射率为 0。
// 约束：波长 > 0 且不重复（按升序输出）；反射率、透射率在 [0,1]，且二者之和不超过 1（能量守恒）。
function normalizeSpectrumContent(value) {
  const rows = String(value || '').replace(/^\uFEFF/, '').split(/\r?\n/)
    .map((line) => line.replace(/#.*$/, '').trim()).filter(Boolean)
  if (rows.length < 2 || rows.length > 3) throw new Error('波谱文件必须为 2 行或 3 行：波长、反射率、可选透射率')
  // 按空白、逗号或分号分列并校验数值。
  const parseRow = (row, label) => {
    const values = row.split(/[\s,;]+/).filter(Boolean).map(Number)
    if (values.length < 2 || !values.every(Number.isFinite)) throw new Error(`${label}必须包含至少 2 个有效数值`)
    return values
  }
  const wavelengths = parseRow(rows[0], '第一行波长')
  const reflectance = parseRow(rows[1], '第二行反射率')
  const transmittance = rows[2] ? parseRow(rows[2], '第三行透射率') : wavelengths.map(() => 0)
  if (reflectance.length !== wavelengths.length || transmittance.length !== wavelengths.length) throw new Error('波长、反射率和透射率的数值数量必须相同')
  if (wavelengths.some((value) => value <= 0)) throw new Error('波长必须大于 0')
  const points = wavelengths.map((wavelength, index) => ({ wavelength, reflectance: reflectance[index], transmittance: transmittance[index] }))
    .sort((left, right) => left.wavelength - right.wavelength)
  if (points.some((point, index) => index > 0 && point.wavelength === points[index - 1].wavelength)) throw new Error('波长不能重复')
  if (points.some((point) => point.reflectance < 0 || point.transmittance < 0 || point.reflectance > 1 || point.transmittance > 1 || point.reflectance + point.transmittance > 1)) throw new Error('反射率、透射率必须在 0–1 内且二者之和不能超过 1')
  return [
    points.map((point) => point.wavelength).join(' '),
    points.map((point) => point.reflectance).join(' '),
    points.map((point) => point.transmittance).join(' ')
  ].join('\n') + '\n'
}

// 模块：宿主机路径换算。Linux 下把 Windows 盘符路径转成 /mnt/<盘符>/…；Windows 下把 WSL 路径转回盘符路径；
// 其余原样返回。（盘符匹配结果的局部变量叫 driveMatch，避免与下面的全局函数 windowsPath 同名。）
function normalizeHostPath(value) {
  const source = String(value || "").trim()
  const driveMatch = source.match(/^([A-Za-z]):(.*)$/)
  if (process.platform === "linux" && driveMatch) return "/mnt/" + driveMatch[1].toLowerCase() + "/" + driveMatch[2].replaceAll("\\", "/").replace(/^\/+/, '')
  const wslPath = source.match(/^\/mnt\/([A-Za-z])\/(.*)$/)
  if (process.platform === "win32" && wslPath) return wslPath[1].toUpperCase() + ":" + String.fromCharCode(92) + wslPath[2].replaceAll("/", String.fromCharCode(92))
  return source
}

// 把传给引擎的路径转为引擎可识别的形式：Linux 下通过 WSL 运行 .exe 引擎时，/mnt/x/… 要还原成 X:\…。
function engineRuntimePath(value, enginePath = executable()) {
  const source = String(value || '').trim()
  if (process.platform !== 'linux' || extname(enginePath).toLowerCase() !== '.exe') return source
  const wslPath = source.match(/^\/mnt\/([A-Za-z])\/(.*)$/)
  return wslPath
    ? wslPath[1].toUpperCase() + ':\\' + wslPath[2].replaceAll('/', '\\')
    : source
}

// 把 WSL 风格路径（/mnt/x/…）转成 Windows 路径（X:\…）用于显示与回传前端；其他路径原样返回。
function windowsPath(value) {
  const source = String(value || '').trim()
  const wslPath = source.match(/^\/mnt\/([A-Za-z])\/(.*)$/)
  return wslPath
    ? wslPath[1].toUpperCase() + ':\\' + wslPath[2].replace(/^\/+/, '').replaceAll('/', '\\')
    : source
}

// 作用：决定工程文件中保存资源路径的形式。位于工程目录内的绝对路径存为相对路径（正斜杠，便于工程搬迁）；
//       其他绝对路径存为 Windows 绝对路径；本来就是相对路径的保持相对。
function projectStoredPath(value, baseDir) {
  const source = String(value || '').trim()
  if (!source) return ''
  const hostPath = normalizeHostPath(source)
  if (!isAbsolute(hostPath)) return hostPath.replaceAll('\\', '/')
  const absolutePath = resolve(hostPath)
  const local = relative(resolve(baseDir), absolutePath)
  if (local && local !== '..' && !local.startsWith('../') && !local.startsWith('..\\') && !isAbsolute(local))
    return local.replaceAll('\\', '/')
  return windowsPath(absolutePath)
}

// 对工程中所有会引用外部文件的字段（输出目录、气象、DEM、物体 OBJ/位置文件、波谱及其纹理）统一应用 projectStoredPath。
function normalizeStoredProjectPaths(project, baseDir) {
  const configuration = project?.configuration
  if (!configuration) return project
  if (configuration.outDir) configuration.outDir = projectStoredPath(configuration.outDir, baseDir)
  if (configuration.meteo?.path) configuration.meteo.path = projectStoredPath(configuration.meteo.path, baseDir)
  if (configuration.scene?.demFile) configuration.scene.demFile = projectStoredPath(configuration.scene.demFile, baseDir)
  // 2026-12-15：大气查找表与 mapSceneInputPaths 一致，也按工程相对路径保存。
  if (configuration.atmosphere?.lutFile) configuration.atmosphere.lutFile = projectStoredPath(configuration.atmosphere.lutFile, baseDir)
  // 2026-12-15：三维栅格参数（土壤含水量、LAI、冠层高度、旧 ladFile）的文件；键表只在 runtime-scene.mjs sceneRasterRefs 一处。
  for (const ref of sceneRasterRefs(configuration.scene)) ref.set(projectStoredPath(ref.value, baseDir))
  for (const item of configuration.objects?.items || []) {
    if (item.fileName) item.fileName = projectStoredPath(item.fileName, baseDir)
    if (item.positionFile) item.positionFile = projectStoredPath(item.positionFile, baseDir)
  }
  for (const item of configuration.spectra || []) {
    if (item.fileName) item.fileName = projectStoredPath(item.fileName, baseDir)
    for (const texture of [item.physicalTexture, item.classTexture, item.opennessTexture]) {
      if (texture?.fileName) texture.fileName = projectStoredPath(texture.fileName, baseDir)
    }
  }
  return project
}

// 作用：对工程中所有“输入文件引用”字段原地应用 convert（如转成引擎可读路径）。
// 说明：不转换输出目录；内置气象标记（defined/meteo.txt 等）保持不变。
// Enumerate HiStream input references without changing output locations or built-in meteorology.
function mapSceneInputPaths(configuration, convert) {
  if (!configuration) return
  // 仅转换对象中已填写的路径字段。
  const map = (object, key) => { if (object?.[key]) object[key] = convert(object[key]) }
  if (normalizeMeteoPath(configuration.meteo?.path) !== BUILTIN_METEO_PATH) map(configuration.meteo, 'path')
  map(configuration.scene, 'demFile')
  map(configuration.atmosphere, 'lutFile')
  for (const ref of sceneRasterRefs(configuration.scene)) ref.set(convert(ref.value))
  for (const item of configuration.objects?.items || []) {
    map(item, 'fileName')
    map(item, 'positionFile')
  }
  for (const item of configuration.spectra || []) {
    map(item, 'fileName')
    for (const texture of [item.physicalTexture, item.classTexture, item.opennessTexture]) map(texture, 'fileName')
  }
}

// 工程目录默认打开 project.json。显式选择 JSON 文件时按内容校验工程格式。
// 说明：已是统一格式（unified）的工程直接放行；旧格式需通过 validateProject。
function resolveProjectFile(value) {
  let path = normalizeHostPath(value).replace(/^"|"$/g, '')
  if (!path) throw new Error('请输入已有工程目录或工程 JSON 完整路径')
  path = resolve(path)
  if (!existsSync(path)) throw new Error(`找不到已有工程：${path}`)

  if (statSync(path).isDirectory()) {
    path = join(path, 'project.json')
    if (!existsSync(path)) throw new Error(`工程目录中找不到 project.json：${dirname(path)}`)
  }

  if (!statSync(path).isFile()) throw new Error(`工程入口不是文件：${path}`)
  if (extname(path).toLowerCase() !== '.json') throw new Error('工程入口必须是 JSON 文件')
  let source
  try { source = JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, '')) }
  catch (error) { throw new Error(`${basename(path)} 格式错误：${error.message}`) }
  if (isUnifiedProject(source)) {
    validateUnifiedVersion(source)
    return path
  }
  const validation = validateProject(source)
  if (!validation.valid) throw new Error(validation.errors.join('；'))
  return path
}

// 把对象或 JSON 文本规范化为工程对象（normalizeProject 补齐缺省值）；JSON 解析失败给出中文错误。
function projectFromSource(source, mode) {
  let parsed
  try { parsed = source && typeof source === 'object' ? source : JSON.parse(String(source || '').replace(/^\uFEFF/, '')) }
  catch (error) { throw new Error(`project.json 格式错误：${error.message}`) }
  if (isEngineProject(parsed)) {
    const section = engineProjectSection(parsed, mode)
    if (!section?.configuration) throw new Error(`运行工程缺少 ${mode} 配置`)
    parsed = section
  }
  return normalizeProject(parsed)
}

// 模块 7：面元规模预检。缓存 OBJ 的三角形数量与中位面积，避免每次预检都重读大文件。
const objTriangleCountCache = new Map()
const objMedianAreaCache = new Map()

// 作用：把工程里的资源引用解析为绝对路径。绝对路径原样；相对路径相对工程目录 baseDir。
// 说明：以 assets/ 开头的相对路径在工程目录下不存在时，回落到安装包共享资源库 RESOURCE_ROOT/assets。
// 作用：解析工程里的资源路径。绝对路径原样；`assets/…` 视为安装包/仓库资源库（与典型地物光谱库同一规则），
//       库文件存在时优先用库；其他相对路径相对工程目录。
function projectAssetPath(value, baseDir) {
  const hostPath = normalizeHostPath(value)
  if (!hostPath) return ''
  if (isAbsolute(hostPath)) {
    const abs = resolve(hostPath)
    if (!existsSync(abs) && /\.csv$/i.test(abs)) {
      const bin = abs.replace(/\.csv$/i, '.bin')
      if (existsSync(bin)) return bin
    }
    return abs
  }
  const localPath = resolve(baseDir, hostPath)
  const sharedPath = /^assets[\\/]/i.test(hostPath) ? resolve(RESOURCE_ROOT, hostPath) : ''
  if (sharedPath && existsSync(sharedPath)) return sharedPath
  if (sharedPath && /\.csv$/i.test(sharedPath)) {
    const sharedBin = sharedPath.replace(/\.csv$/i, '.bin')
    if (existsSync(sharedBin)) return sharedBin
  }
  if (!existsSync(localPath) && /\.csv$/i.test(localPath)) {
    const localBin = localPath.replace(/\.csv$/i, '.bin')
    if (existsSync(localBin)) return localBin
  }
  return localPath
}

// 作用：统计 OBJ 的三角形数。n 边形面按扇形剖分计 n-2 个三角形；按 (size, mtime) 缓存。
// 说明：只数 f 行，不解析顶点，因此对大文件也较快；文件不存在返回 0。
function objTriangleCount(path) {
  if (!path || !existsSync(path) || !statSync(path).isFile()) return 0
  const info = statSync(path)
  const cached = objTriangleCountCache.get(path)
  if (cached?.size === info.size && cached?.mtimeMs === info.mtimeMs) return cached.triangles
  const source = readFileSync(path, 'utf8')
  let triangles = 0
  for (const match of source.matchAll(/^[ \t]*f[ \t]+([^\r\n#]+)/gm)) {
    const vertices = match[1].trim().split(/[ \t]+/).filter(Boolean).length
    if (vertices >= 3) triangles += vertices - 2
  }
  objTriangleCountCache.set(path, { size: info.size, mtimeMs: info.mtimeMs, triangles })
  return triangles
}

// 作用：OBJ 三角形面积的中位数（模型坐标单位的平方，按 (size, mtime) 缓存）。
// 说明：支持负索引（相对当前顶点数）；多边形按以首顶点为中心的扇形剖分；叉积范数的一半为面积。
function objMedianTriangleArea(path) {
  if (!path || !existsSync(path) || !statSync(path).isFile()) return 0
  const info = statSync(path)
  const cached = objMedianAreaCache.get(path)
  if (cached?.size === info.size && cached?.mtimeMs === info.mtimeMs) return cached.area
  const vertices = [], areas = []
  for (const line of readFileSync(path, 'utf8').split(/\r?\n/)) {
    const parts = line.trim().split(/[ \t]+/)
    if (parts[0] === 'v') vertices.push(parts.slice(1, 4).map(Number))
    else if (parts[0] === 'f' && parts.length >= 4) {
      const index = parts.slice(1).map(token => {
        const value = parseInt(token, 10)
        return value < 0 ? vertices.length + value : value - 1
      })
      const a = vertices[index[0]]
      for (let k = 1; k + 1 < index.length; k++) {
        const b = vertices[index[k]], c = vertices[index[k + 1]]
        if (!a || !b || !c) continue
        const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], w = [c[0] - a[0], c[1] - a[1], c[2] - a[2]]
        areas.push(0.5 * Math.hypot(u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]))
      }
    }
  }
  areas.sort((x, y) => x - y)
  const area = areas.length ? areas[areas.length >> 1] : 0
  objMedianAreaCache.set(path, { size: info.size, mtimeMs: info.mtimeMs, area })
  return area
}

// 作用：实例位置文件中缩放列（第 4 列，行内以空白/逗号分隔）的中位数；# 与 // 开头为注释。
//       缺失或非正的缩放按 1；文件不存在返回 1。用于把 OBJ 面积换算为实例化后的面元面积。
function medianInstanceScale(path) {
  if (!path || !existsSync(path) || !statSync(path).isFile()) return 1
  const scales = []
  for (const line of readFileSync(path, 'utf8').split(/\r?\n/)) {
    const value = line.replace(/#.*/, '').trim()
    if (!value || value.startsWith('//')) continue
    const scale = Number(value.split(/[ \t,]+/)[3])
    scales.push(Number.isFinite(scale) && scale > 0 ? scale : 1)
  }
  scales.sort((x, y) => x - y)
  return scales.length ? scales[scales.length >> 1] : 1
}

// 作用：生成植被面元相对可见性栅格像元大小的提示文字（面元太小时直射项按邻域估计，精度下降）。
// 步骤 1：取所有植被对象“面积中位数 × 缩放²”的最小值作为代表面元面积 area（m²）。
// 步骤 2：栅格边长 raster：场景较大边 ≥ 1000 m 取 2048，否则 1024；像元 pixel = 包围球直径/raster。
// 步骤 3：用面元面积的一半估计投影面积，ratio = 0.5·area/pixel²；suggested 为忽略高度且 ratio 为 0.5 时
//         的方形场景边长（约 raster·√area/(1.001·√2)）。无植被或场景尺寸无效时返回空串。
// Sunlit and sky sampling use one raster over the scene's bounding sphere;
// facets whose projection is below ~0.5 pixel are estimated from neighbours.
function facetPixelRatioNote(project, baseDir) {
  const scene = project.configuration?.scene || {}
  const width = Number(scene.x) || 0, depth = Number(scene.y) || 0, height = Number(scene.height) || 0
  let area = Infinity
  for (const item of project.configuration?.objects?.items || []) {
    if (item.type !== 'Vegetation' || !item.fileName) continue
    const median = objMedianTriangleArea(projectAssetPath(item.fileName, baseDir)) *
      medianInstanceScale(projectAssetPath(item.positionFile, baseDir)) ** 2
    if (median > 0) area = Math.min(area, median)
  }
  if (!Number.isFinite(area) || !(width > 0 && depth > 0)) return ''
  const raster = Math.max(width, depth) >= 1000 ? 2048 : 1024
  const pixel = Math.hypot(width, depth, height) * 1.001 / raster
  const ratio = 0.5 * area / (pixel * pixel)
  const suggested = raster * Math.sqrt(area) / (1.001 * Math.SQRT2)
  return `植被面元/像元面积比 ${ratio.toFixed(2)}（面元中位面积 ${area.toPrecision(3)} m²，像元 ${pixel.toPrecision(3)} m）；` +
    `比值 ≥ 0.5 时叶温误差约 < 0.1 K，对应场景约 ≤ ${Math.round(suggested)} m，更大场景的植被直射按邻域估计`
}

// 统计实例位置文件的有效行数（跳过空行与 # // 注释）；没有位置文件按 1 个实例。
function positionInstanceCount(path) {
  if (!path || !existsSync(path) || !statSync(path).isFile()) return 1
  let count = 0
  for (const line of readFileSync(path, 'utf8').split(/\r?\n/)) {
    const value = line.replace(/#.*/, '').trim()
    if (value && !value.startsWith('//')) count += 1
  }
  return count
}

// 作用：估计 FacetRT/FacetEB 展开后的总三角面数 = 地面（初值 2）+ Σ(OBJ 三角形数 × 实例数)。
// 说明：Fire/Fog/介质类对象不参与面元；没有 fileName 的对象按 12 个三角面计（推测为内置长方体）。
// 输出：{ total, details }，details 按展开面数降序，用于报错时指出最大来源。
function estimateFacetTriangles(project, baseDir) {
  const details = []
  let total = 2
  for (const item of project.configuration?.objects?.items || []) {
    if (item.type === 'Fire' || item.type === 'Fog' || item.medium) continue
    const objectPath = projectAssetPath(item.fileName, baseDir)
    const triangles = item.fileName ? objTriangleCount(objectPath) : 12
    if (!triangles) continue
    const positionPath = projectAssetPath(item.positionFile, baseDir)
    const instances = item.positionFile ? positionInstanceCount(positionPath) : 1
    const expandedTriangles = triangles * instances
    total += expandedTriangles
    details.push({
      name: String(item.name || basename(objectPath, extname(objectPath)) || '未命名对象'),
      triangles,
      instances,
      expandedTriangles
    })
  }
  details.sort((left, right) => right.expandedTriangles - left.expandedTriangles)
  return { total, details }
}

// 作用：面元总数超过上限（projectFacetLimit：工程 > 环境变量 > 缺省）时抛错，并按模式建议改用对应的体元模式。
function assertFacetScale(project, baseDir, mode) {
  const estimate = estimateFacetTriangles(project, baseDir)
  const limit = projectFacetLimit(project)
  if (estimate.total <= limit) return estimate
  const largest = estimate.details[0]
  const source = largest
    ? `最大来源：${largest.name}（${largest.triangles.toLocaleString('zh-CN')} 面 × ${largest.instances.toLocaleString('zh-CN')} 实例 = ${largest.expandedTriangles.toLocaleString('zh-CN')} 面）。`
    : ''
  const recommendation = mode === 'eFacetEB'
    ? '请切换到“体元辐射传输与能量平衡（Voxel RT–EB）”'
    : '请切换到“体元辐射传输（VoxelRT）”'
  throw new Error(
    `面元规模预估为 ${estimate.total.toLocaleString('zh-CN')} 个三角面，超过安全上限 ${limit.toLocaleString('zh-CN')}。` +
    `${source}${recommendation}，或减少实例数量、简化 OBJ 后再运行；` +
    `也可用环境变量 STREAM_STUDIO_MAX_FACET_TRIANGLES 或工程 control.maxFacetTriangles 调高上限（需有足够显存/内存）。`)
}

// 大气查找表缓存（按 (size, mtime) 失效）。
const atmosphereLutCache = new Map()

// 面元结果诊断：引擎在 faceteb_run.json / facetrt.json 中写入 zeroVisibilitySamples（没有任何可见性样本的接收面占比，0–1）。
// 字段可能不存在（旧引擎）；二进制格式下 facetrt.json 只含元数据，JSON 格式下可能是数 GB，所以只读首尾各 256 KiB 做正则匹配，
// 不整体解析。faceteb_run.json 很小，递归取各处出现的最大值（逐节点记录时取最差节点）。
const ZERO_VISIBILITY_WARN_FRACTION = 0.05
// 在限定深度内查找指定键的数值最大值。
function findMaxNumericKey(value, key, depth = 0) {
  if (!value || typeof value !== 'object' || depth > 6) return undefined
  let best
  for (const [name, item] of Object.entries(value)) {
    const candidate = name === key ? Number(item) : findMaxNumericKey(item, key, depth + 1)
    if (Number.isFinite(candidate) && (best === undefined || candidate > best)) best = candidate
  }
  return best
}
// 2026-12-09：引擎补采样（completeMissingVisibility）之后另写 unresolvedVisibilitySamples（补采样后仍没有样本的占比）；
// 有它就用它（zeroVisibilitySamples 是补采样前的值，森林等大场景会误报），旧引擎没有时退回 zeroVisibilitySamples。
function readZeroVisibilitySamples(outputDir, resultJsonPath) {
  // 汇总各来源内同名指标的最大有效值。
  const read = (key) => {
    let best
    // 忽略非有限值，保留已见最大值。
    const take = (value) => { if (Number.isFinite(value) && (best === undefined || value > best)) best = value }
    try {
      take(findMaxNumericKey(JSON.parse(readFileSync(join(outputDir, 'faceteb_run.json'), 'utf8')), key))
    } catch {}
    if (resultJsonPath && existsSync(resultJsonPath)) {
      let fd
      try {
        fd = openSync(resultJsonPath, 'r')
        const size = fstatSizeOf(fd)
        const chunk = 256 * 1024
        const windows = size <= 2 * chunk ? [[0, size]] : [[0, chunk], [size - chunk, chunk]]
        const pattern = new RegExp(`"${key}"\\s*:\\s*(-?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)`, 'g')
        for (const [offset, length] of windows) {
          const buffer = Buffer.alloc(length)
          const count = readSync(fd, buffer, 0, length, offset)
          for (const match of buffer.toString('utf8', 0, count).matchAll(pattern)) take(Number(match[1]))
        }
      } catch {} finally { if (fd !== undefined) try { closeSync(fd) } catch {} }
    }
    return best
  }
  const unresolved = read('unresolvedVisibilitySamples')
  return unresolved !== undefined ? unresolved : read('zeroVisibilitySamples')
}
// 从已打开的描述符读取文件字节数。
const fstatSizeOf = (fd) => fstatSync(fd).size
// 作用：把 zeroVisibilitySamples 转成给用户的提示（> 5 % 才提示）；没有该字段返回空数组。
function facetResultWarnings(outputDir, resultJsonPath) {
  const fraction = readZeroVisibilitySamples(outputDir, resultJsonPath)
  if (!(fraction > ZERO_VISIBILITY_WARN_FRACTION)) return []
  return [`约 ${(fraction * 100).toFixed(1)} % 的接收面（含补采样之后）没有得到任何可见性样本，这些面被当作开阔天空，结果可能偏差；` +
    '建议提高可见性栅格边长（raster size），或改用体元（Voxel）模式']
}

// 模块：运行前预检（runPreflight）及耗时标签。
// Run preflight: scale, memory and duration estimates shown before a run.
// Durations come from earlier completed runs of the same mode in this
// project's output/runs (seconds per node or per observation, median of the
// latest three), so they reflect this scene on this machine.
function durationLabel(seconds) {
  const value = Math.max(0, Math.round(Number(seconds) || 0))
  return value < 90 ? `${value} 秒` : value < 5400 ? `${Math.round(value / 60)} 分钟` : `${(value / 3600).toFixed(1)} 小时`
}

// 作用：运行前估算规模、显存与耗时，并生成警告（不阻止运行，面元超限除外由 assertFacetScale 拦截）。
// 输出：{ mode, nodes, angles, bands, timeout*, facet|voxel, estimateSeconds, estimateBasis, warnings }。
// 步骤 1：确定节点数（能量平衡模式按 meteo.start/end，同引擎规则）、视角数、波段数和超时。
// 步骤 2：面元模式估算三角面数与可见性栅格；体元模式估算网格与活动体元的辐射场显存。
// 步骤 3：用同模式历史运行的 run-manifest 取最近 3 次的单位耗时中位数，外推本次耗时并与超时比较。
function runPreflight(input, project, mode) {
  const baseDir = dirname(input)
  const c = project.configuration
  const warnings = []
  const energy = isEnergyBalanceMode(mode)
  const meteoStart = Math.max(0, Math.round(Number(c.meteo?.start) || 0))
  const meteoEnd = Math.max(meteoStart + 1, Math.round(Number(c.meteo?.end) || 0))
  const nodes = energy ? meteoEnd - meteoStart : 1
  const perspective = ['perspective', 'central', 'center'].includes(String(c.sensor?.projection))
  const angles = perspective ? 1 : Math.max(1, sensorViewAngles(c.sensor, c.light?.azimuth).length)
  const bands = Math.max(1, sensorBandValues(c.sensor).length)
  const timeoutMs = projectRunTimeoutMs(project)
  const result = { mode, nodes, angles, bands, timeoutSeconds: Math.round(timeoutMs / 1000),
    timeoutSource: normalizeRunTimeoutMinutes(c.control?.runTimeoutMinutes) ? 'project' : 'server',
    serverTimeoutSeconds: Math.round(RUN_TIMEOUT_MS / 1000), warnings }
  if (mode === 'eFacetRT' || mode === 'eFacetEB') {
    const estimate = estimateFacetTriangles(project, baseDir)
    // 可见性栅格边长：大场景 2048，否则 1024（与 facetPixelRatioNote 保持一致）。aBufferMiB 为 A-buffer 显存粗估
    // （raster² × 最多 64 层 × 每层 8 字节，分别存深度和面侧编号，不含其他缓冲）。
    const raster = Math.max(Number(c.scene?.x) || 0, Number(c.scene?.y) || 0) >= 1000 ? 2048 : 1024
    const limit = projectFacetLimit(project)
    // 可见性后端（control.facetVisibility：auto|raster|rayquery，缺省 auto）：raster 沿用 A-buffer 估计；
    // 其余（auto 优先光线查询，不支持时回退光栅）按光线查询估计：加速结构 + 每侧缓冲，随三角形数线性增长。
    const rawBackend = String(c.control?.facetVisibility ?? 'auto').trim().toLowerCase()
    const backend = ['auto', 'raster', 'rayquery'].includes(rawBackend) ? rawBackend : 'auto'
    result.facet = { triangles: estimate.total, limit, raster, backend,
      largest: estimate.details[0] || null }
    if (backend === 'raster') {
      result.facet.aBufferMiB = Math.round(raster * raster * 64 * 8 / 1048576)
    } else {
      const accelerationMiB = Math.round(estimate.total * RAYQUERY_BYTES_PER_TRIANGLE / 1048576)
      const sideBuffersMiB = Math.round(estimate.total * RAYQUERY_SIDE_BYTES_PER_TRIANGLE / 1048576)
      result.facet.rayQueryMiB = accelerationMiB + sideBuffersMiB
      result.facet.accelerationStructureMiB = accelerationMiB
      result.facet.sideBuffersMiB = sideBuffersMiB
    }
    // 结果文件体积粗估：只估单个最终结果文件（facetrt.json / faceteb.json）；FacetEB 逐节点过程文件未计入。
    const outputFormat = String(c.control?.facetOutputFormat ?? 'binary').trim().toLowerCase() === 'json' ? 'json' : 'binary'
    const perFileBytes = estimate.total * FACET_OUTPUT_BYTES_PER_TRIANGLE[outputFormat]
    const outputFiles = 1
    result.facet.outputFormat = outputFormat
    result.facet.outputEstimateGiB = Number((perFileBytes * outputFiles / 1024 ** 3).toFixed(2))
    result.facet.outputPerFileGiB = Number((perFileBytes / 1024 ** 3).toFixed(2))
    if (estimate.total > limit) warnings.push(`面元约 ${estimate.total.toLocaleString('zh-CN')} 个，超过上限 ${limit.toLocaleString('zh-CN')}，运行会被拒绝；请改用体元模式或简化模型，或调高 STREAM_STUDIO_MAX_FACET_TRIANGLES / control.maxFacetTriangles`)
    else if (estimate.total > limit * 0.6) warnings.push(`面元约 ${estimate.total.toLocaleString('zh-CN')} 个，已超过上限 ${limit.toLocaleString('zh-CN')} 的 60 %，可见性图、显存${result.facet.rayQueryMiB ? `（光线查询约 ${(result.facet.rayQueryMiB / 1024).toFixed(1)} GiB）` : ''}与结果文件开销较大`)
    if (perFileBytes * outputFiles > FACET_OUTPUT_WARN_BYTES) {
      warnings.push(`面元结果文件预计约 ${result.facet.outputPerFileGiB} GiB（${outputFormat === 'binary' ? '二进制' : 'JSON'}格式，单个最终结果，粗估）` +
        (outputFormat === 'json' ? '；可在工程 control.facetOutputFormat 设为 "binary" 以显著减小体积' : '') +
        (outputFormat === 'json' && perFileBytes > MAX_RESULT_BYTES ? `；单个 JSON 文件超过 ${(MAX_RESULT_BYTES / 1024 ** 3).toFixed(0)} GB 时会跳过结果处理（二进制格式不受此限制，仅限制单个数组）` : ''))
    }
    const periodic = Math.round(Number(c.control?.periodicTraversalCount) || 0)
    // 与 facetrtcore 的周期邻居分档一致：正请求取 4/8/12/20 中的上一个覆盖档，最多 20。
    if (periodic > 0) result.facet.periodicTiles = periodic <= 4 ? 4 : periodic <= 8 ? 8 : periodic <= 12 ? 12 : 20
  } else if (mode === 'eVoxelRT' || mode === 'eVoxelEB') {
    // 体元模式：网格 = ceil(场景尺寸/体元边长)；按网格的 5% 估算活动体元数，并非硬上限。
    // 每个活动体元的预检预算（字节）：VoxelRT = (64 + 2·波段数)·8，VoxelEB = 64·12，不代表实际显存分配。
    const voxel = Math.max(0.01, Number(c.scene?.voxel) || 1)
    const grid = [Math.ceil((Number(c.scene?.x) || 0) / voxel), Math.ceil((Number(c.scene?.y) || 0) / voxel),
      Math.ceil((Number(c.scene?.height) || 0) / voxel)]
    const cells = grid[0] * grid[1] * grid[2]
    // Active voxels are typically 1-5 % of the grid for surface scenes; the
    // bound below uses 5 % and the per-voxel radiance field of each engine.
    const activeBound = Math.ceil(cells * 0.05)
    const perVoxelBytes = mode === 'eVoxelRT' ? (64 + 2 * bands) * 8 : 64 * 12
    result.voxel = { size: voxel, grid, cells, activeBound, radianceMiB: Math.round(activeBound * perVoxelBytes / 1048576) }
    if (cells > 400e6) warnings.push(`体元网格 ${grid.join('×')}（${(cells / 1e6).toFixed(0)} M 格）过大，建议增大体元尺寸`)
    if (result.voxel.radianceMiB > 16384) warnings.push(`体元辐射场估计可达 ${(result.voxel.radianceMiB / 1024).toFixed(1)} GB 显存`)
  }
  // 步骤 3：读取历史 run-manifest；只用同模式、已完成（或未收敛但保留结果）的运行，
  // 单位 = 能量平衡按节点、辐射传输按观测视角数。
  // History-based duration estimate.
  const root = resolve(baseDir, normalizeHostPath(c.outDir || 'output'), 'runs')
  const samples = []
  if (existsSync(root)) {
    for (const entry of readdirSync(root, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue
      try {
        const manifest = JSON.parse(readFileSync(join(root, entry.name, 'run-manifest.json'), 'utf8'))
        if (manifest.mode !== mode || !['completed', 'non_converged'].includes(manifest.status) || !manifest.finishedAt) continue
        const seconds = (Date.parse(manifest.finishedAt) - Date.parse(manifest.startedAt)) / 1000
        const units = energy ? Math.max(1, manifest.completed?.nodeCount || manifest.requested?.nodeCount || 1)
          : Math.max(1, manifest.requested?.viewAngles?.length || 1)
        if (seconds > 0) samples.push({ at: manifest.finishedAt, perUnit: seconds / units })
      } catch {}
    }
  }
  samples.sort((a, b) => String(b.at).localeCompare(String(a.at)))
  const recent = samples.slice(0, 3).map(sample => sample.perUnit).sort((a, b) => a - b)
  if (recent.length) {
    const perUnit = recent[recent.length >> 1]
    result.estimateSeconds = Math.round(perUnit * (energy ? nodes : angles))
    result.estimateBasis = `${recent.length} 次同模式历史运行，约 ${perUnit.toFixed(1)} s/${energy ? '节点' : '观测'}`
    if (result.estimateSeconds > timeoutMs / 1000) {
      // 建议上限 = 预计耗时 × 1.5，向上取整到分钟（不超过工程允许的 1440 分钟）。
      result.suggestedTimeoutMinutes = Math.min(1440, Math.max(1, Math.ceil(result.estimateSeconds * 1.5 / 60)))
      warnings.push(`预计约 ${durationLabel(result.estimateSeconds)}，超过单次运行上限 ${runTimeoutLabel(timeoutMs)}，将被中途终止；请减少节点/观测数，或在仿真控制中把“单次运行上限”调到 ${result.suggestedTimeoutMinutes} 分钟`)
    } else if (result.estimateSeconds > 0.8 * timeoutMs / 1000) warnings.push(`预计约 ${durationLabel(result.estimateSeconds)}，接近单次运行上限 ${runTimeoutLabel(timeoutMs)}`)
  } else if (energy && nodes > 24) {
    warnings.push(`本次 ${nodes} 个时间节点且无历史耗时可参考；单次运行上限为 ${runTimeoutLabel(timeoutMs)}，建议先用少量节点试算`)
  }
  return result
}

// 按二进制布局解码大气查找表的维度、标签与数值。
function parseBinaryAtmosphereLut(buffer) {
  const view = new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength)
  let offset = 8
  const nModels = view.getUint32(offset, true); offset += 4
  const nAerosols = view.getUint32(offset, true); offset += 4
  const nWater = view.getUint32(offset, true); offset += 4
  const nVis = view.getUint32(offset, true); offset += 4
  const nAlt = view.getUint32(offset, true); offset += 4
  const nZen = view.getUint32(offset, true); offset += 4
  const nWave = view.getUint32(offset, true); offset += 4
  const flags = view.getUint32(offset, true); offset += 4
  if (flags !== 0) throw new Error(`不支持的二进制大气查找表标志：${flags}`)
  // 沿当前偏移读取一组长度前缀字符串。
  const readStrings = (count) => {
    const list = []
    for (let i = 0; i < count; i += 1) {
      const len = view.getUint16(offset, true); offset += 2
      list.push(buffer.subarray(offset, offset + len).toString('utf8'))
      offset += len
    }
    return list
  }
  // 从当前偏移逐个解码单精度值。
  const readFloats = (count) => {
    const arr = new Float32Array(count)
    for (let i = 0; i < count; i += 1) { arr[i] = view.getFloat32(offset, true); offset += 4 }
    return arr
  }
  const models = readStrings(nModels)
  const aerosols = readStrings(nAerosols)
  const waterVapor = Array.from(readFloats(nWater))
  const visibility = Array.from(readFloats(nVis))
  const altitude = Array.from(readFloats(nAlt))
  const zenith = Array.from(readFloats(nZen))
  const wavelength = readFloats(nWave)
  const totalGrid = nModels * nAerosols * nWater * nVis * nAlt * nZen
  const transAll = readFloats(totalGrid * nWave)
  const pathAll = readFloats(totalGrid * nWave)
  const spectra = new Map()
  let gridIdx = 0
  for (const model of models) {
    for (const aerosol of aerosols) {
      for (const w of waterVapor) {
        for (const v of visibility) {
          for (const a of altitude) {
            for (const z of zenith) {
              const base = gridIdx * nWave
              spectra.set(`${model}|${aerosol}|${w}|${v}|${a}|${z}`, {
                wavelength,
                transmittance: transAll.subarray(base, base + nWave),
                pathRadiance: pathAll.subarray(base, base + nWave)
              })
              gridIdx += 1
            }
          }
        }
      }
    }
  }
  return { spectra, waterVapor, visibility, altitude, zenith }
}

// 作用：读取大气查找表（支持 SMLUT001 紧凑二进制或 v1/v2 CSV；.csv 不存在时自动回退同名 .bin）。
function loadAtmosphereLut(path) {
  let normalized = resolve(normalizeHostPath(path))
  if (!existsSync(normalized) && /\.csv$/i.test(normalized)) {
    const binFallback = normalized.replace(/\.csv$/i, '.bin')
    if (existsSync(binFallback)) normalized = binFallback
  }
  if (!existsSync(normalized)) throw new Error(`找不到大气查找表：${normalized}`)
  const stat = statSync(normalized)
  const cached = atmosphereLutCache.get(normalized)
  if (cached && cached.size === stat.size && cached.mtimeMs === stat.mtimeMs) return cached.table
  const raw = readFileSync(normalized)
  if (raw.length >= 40 && raw.subarray(0, 8).toString('ascii') === 'SMLUT001') {
    const table = parseBinaryAtmosphereLut(raw)
    atmosphereLutCache.set(normalized, { size: stat.size, mtimeMs: stat.mtimeMs, table })
    return table
  }
  const spectra = new Map(), waterVapor = new Set(), visibility = new Set(), altitude = new Set(), zenith = new Set()
  let version2 = false
  for (const line of raw.toString('utf8').split(/\r?\n/)) {
    if (!line || line.startsWith('#')) continue
    if (line.startsWith('atmosphere_model')) { version2 = true; continue }
    if (line.startsWith('visibility_km')) continue
    const cells = line.split(',')
    const model = version2 ? cells[0] : 'midlatitude-summer'
    const aerosol = version2 ? cells[1] : 'rural'
    const values = (version2 ? cells.slice(2) : cells).map(Number)
    if (values.length < (version2 ? 7 : 6) || !values.every(Number.isFinite)) continue
    const [water, v, a, z, wavelength, transmittance, pathRadiance] = version2
      ? values : [2, ...values]
    waterVapor.add(water); visibility.add(v); altitude.add(a); zenith.add(z)
    const key = `${model}|${aerosol}|${water}|${v}|${a}|${z}`
    const spectrum = spectra.get(key) || { wavelength: [], transmittance: [], pathRadiance: [] }
    spectrum.wavelength.push(wavelength)
    spectrum.transmittance.push(Math.max(0, Math.min(1, transmittance)))
    spectrum.pathRadiance.push(Math.max(0, pathRadiance))
    spectra.set(key, spectrum)
  }
  const table = {
    spectra,
    waterVapor: [...waterVapor].sort((a, b) => a - b),
    visibility: [...visibility].sort((a, b) => a - b),
    altitude: [...altitude].sort((a, b) => a - b),
    zenith: [...zenith].sort((a, b) => a - b)
  }
  if (!spectra.size || !table.visibility.length) throw new Error(`大气查找表为空：${normalized}`)
  atmosphereLutCache.set(normalized, { size: stat.size, mtimeMs: stat.mtimeMs, table })
  return table
}

// 在升序轴 axis 上找 value 的上下相邻节点；超出范围时两端取同一节点（不外推）。
function atmosphereAxisBracket(axis, value) {
  if (value <= axis[0]) return [axis[0], axis[0]]
  if (value >= axis.at(-1)) return [axis.at(-1), axis.at(-1)]
  const right = axis.findIndex((item) => item >= value)
  return [axis[right - 1], axis[right]]
}

// 线性插值权重：upper=true 取上节点权重，否则取下节点；low==high 时全部权重给下节点。
function atmosphereAxisWeight(value, low, high, upper) {
  if (high <= low) return upper ? 0 : 1
  const fraction = Math.max(0, Math.min(1, (value - low) / (high - low)))
  return upper ? fraction : 1 - fraction
}

// 沿波长方向线性插值 [透过率, 程辐射]；超出光谱范围取端点值；用二分查找定位区间。
function atmosphereSpectralSample(spectrum, wavelength) {
  const wavelengths = spectrum.wavelength
  if (wavelength <= wavelengths[0]) return [spectrum.transmittance[0], spectrum.pathRadiance[0]]
  if (wavelength >= wavelengths.at(-1)) return [spectrum.transmittance.at(-1), spectrum.pathRadiance.at(-1)]
  let low = 0, high = wavelengths.length - 1
  while (high - low > 1) {
    const middle = (low + high) >> 1
    if (wavelengths[middle] < wavelength) low = middle
    else high = middle
  }
  const weight = (wavelength - wavelengths[low]) / (wavelengths[high] - wavelengths[low])
  return [
    spectrum.transmittance[low] + (spectrum.transmittance[high] - spectrum.transmittance[low]) * weight,
    spectrum.pathRadiance[low] + (spectrum.pathRadiance[high] - spectrum.pathRadiance[low]) * weight
  ]
}

// 作用：在查找表中对 (水汽, 能见度, 海拔, |天顶角|) 做四线性插值（16 个角点）再沿波长插值。
// 说明：缺失的角点被跳过，结果按已累计的权重归一；波长在 350–14000 nm 之外或全部缺失时视为大气透明
//       （透过率 1、程辐射 0）。
function sampleAtmosphereLut(table, model, aerosol, waterVapor, visibility, altitude, zenith, wavelength) {
  if (wavelength < 350 || wavelength > 14000) return { transmittance: 1, pathRadiance: 0 }
  const wb = atmosphereAxisBracket(table.waterVapor, waterVapor)
  const vb = atmosphereAxisBracket(table.visibility, visibility)
  const ab = atmosphereAxisBracket(table.altitude, altitude)
  const zb = atmosphereAxisBracket(table.zenith, Math.abs(zenith))
  let transmittance = 0, pathRadiance = 0, accumulatedWeight = 0
  for (let iw = 0; iw < 2; iw += 1) for (let iv = 0; iv < 2; iv += 1) for (let ia = 0; ia < 2; ia += 1) for (let iz = 0; iz < 2; iz += 1) {
    const w = wb[iw]
    const v = vb[iv], a = ab[ia], z = zb[iz]
    const weight = atmosphereAxisWeight(waterVapor, wb[0], wb[1], Boolean(iw))
      * atmosphereAxisWeight(visibility, vb[0], vb[1], Boolean(iv))
      * atmosphereAxisWeight(altitude, ab[0], ab[1], Boolean(ia))
      * atmosphereAxisWeight(Math.abs(zenith), zb[0], zb[1], Boolean(iz))
    if (!weight) continue
    const spectrum = table.spectra.get(`${model}|${aerosol}|${w}|${v}|${a}|${z}`)
    if (!spectrum) continue
    const sample = atmosphereSpectralSample(spectrum, wavelength)
    transmittance += weight * sample[0]
    pathRadiance += weight * sample[1]
    accumulatedWeight += weight
  }
  if (!accumulatedWeight) return { transmittance: 1, pathRadiance: 0 }
  return {
    transmittance: Math.max(0, Math.min(1, transmittance / accumulatedWeight)),
    pathRadiance: Math.max(0, pathRadiance / accumulatedWeight)
  }
}


// 模块 8：输出文件命名与过程输出开关。几何后缀：面元模式 _f，体元模式 _v，其余无。
function outputGeometrySuffix(mode) {
  const family = solverDescriptor(mode)?.family
  if (family === 'facet') return '_f'
  if (family === 'voxel') return '_v'
  return ''
}

// 是否为能量平衡模式（FacetEB/VoxelEB）；这类模式按气象时间节点输出。
function isEnergyBalanceMode(mode) {
  const solver = solverDescriptor(mode)
  return solver?.domain === 'scene' && solver.physics === 'eb'
}

// 作用：确定是否输出“辐射过程量/能量过程量”。新字段 radiationProcess/energyProcess 为空时，
//       回退到旧工程的单一开关 sensor.process：非 EB 模式作辐射过程，EB 模式作能量过程（兼容旧工程）。
function processOutputSelection(projectSource, mode) {
  const sensor = projectFromSource(projectSource, mode).configuration.sensor
  const legacy = Boolean(sensor.process)
  const radiation = sensor.radiationProcess == null
    ? (!isEnergyBalanceMode(mode) && legacy) : Boolean(sensor.radiationProcess)
  const energy = sensor.energyProcess == null
    ? (isEnergyBalanceMode(mode) && legacy) : Boolean(sensor.energyProcess)
  return { radiation, energy }
}

// 该模式下是否需要任何过程输出：EB 模式为辐射或能量任一；其余仅看辐射过程。
function processOutputEnabled(projectSource, mode) {
  const selected = processOutputSelection(projectSource, mode)
  return isEnergyBalanceMode(mode) ? selected.radiation || selected.energy : selected.radiation
}

// 文件名中的角度标记：保留 2 位小数（度）；非有限数写 0.00。
function outputAngleToken(value) {
  const number = Number(value)
  return Number.isFinite(number) ? number.toFixed(2) : '0.00'
}

// 文件名时间标记的共用格式化：totalMinutes 为整数分钟，dayOfYear 为年内日（null 表示不带日期）。
// 分钟满 1440 时（日期非空才）进位到后续日，并取一天内的分钟数；输出 [DOY<d>_]HH-MM。
// outputTimeToken（儒略日）与 writeRadiosityTiffForAngle 的 clockToken（秒）共用，保证两处命名一致。
function formatClockToken(totalMinutes, dayOfYear = null) {
  let minutes = totalMinutes
  let day = dayOfYear
  if (minutes >= 1440) {
    if (day != null) day += Math.floor(minutes / 1440)
    minutes %= 1440
  }
  const hour = String(Math.floor(minutes / 60)).padStart(2, '0')
  const minute = String(minutes % 60).padStart(2, '0')
  return (day == null ? '' : 'DOY' + day + '_') + hour + '-' + minute
}

// 把儒略日（年内日 + 日小数）转成文件名时间标记 DOY<d>_HH-MM；分钟满 1440 时进位到下一天。
function outputTimeToken(julianTime) {
  const value = Number(julianTime)
  if (!Number.isFinite(value)) return ''
  const day = Math.floor(value)
  return formatClockToken(Math.max(0, Math.round((value - day) * 1440)), day)
}

// 作用：生成结果 TIFF 文件名。EB 模式：T=<时间>_VZA=_VAA=；RT 模式：SZA=_SAA=_VZA=_VAA=；
//       再加几何后缀（_f/_v）与大气标记（_a）。需与引擎输出命名及 tiffObservation 的解析保持一致。
function outputTiffName(mode, values = {}) {
  const suffix = outputGeometrySuffix(mode) + (values.atmosphere ? '_a' : '')
  const vza = outputAngleToken(values.vza)
  const vaa = outputAngleToken(values.vaa)
  if (isEnergyBalanceMode(mode)) {
    const time = String(values.timeToken || outputTimeToken(values.julianTime) || 'UNKNOWN')
    return 'T=' + time + '_VZA=' + vza + '_VAA=' + vaa + suffix + '.tif'
  }
  return 'SZA=' + outputAngleToken(values.sza) + '_SAA=' + outputAngleToken(values.saa) +
    '_VZA=' + vza + '_VAA=' + vaa + suffix + '.tif'
}

// 读取三维过程结果的元数据 JSON（≤ 1 MB 且 kind 以 -process 结尾），否则返回 null。
// 元数据描述同目录的二进制数据：dataFile、recordFloats、fields[{id,label,offset}]、geometry(facet|voxel) 等。
function processResultMetadata(path) {
  if (extname(path).toLowerCase() !== '.json' || statSync(path).size > 1024 * 1024) return null
  try {
    const metadata = JSON.parse(readFileSync(path, 'utf8'))
    return String(metadata.kind || '').endsWith('-process') ? metadata : null
  } catch {
    return null
  }
}

// 作用：读取三维过程结果（面元或体元的逐元素过程量），按显示上限抽样后返回。
// 输入：元数据 JSON 路径、maximumElements。数据文件为 float32 小端定长记录，每条记录 recordFloats 个浮点，
//       各字段位于 fields[i].offset（以 float 为单位）。
// 步骤 1：校验元数据（字段定义、偏移不越界、元素数）。
// 步骤 2：面元：几何取自 geometryFile（缺省 ../faceteb.json），每面元有正反 2 条记录；
//         体元：每体元 1 条记录，positionOffsets 给出 xyz 在记录中的偏移（缺省 0,1,2）。
// 步骤 3：可选 soilProfile（土壤分层温度）按 layerCount/offsets/depths 读取，单位缺省 degC 与 m。
// FacetRT and FacetEB use the same display-only sampling limit. Files on disk
// retain every facet and all process values.
function readProcessResult(metadataPath, maximumElements = THREE_DIMENSIONAL_FACET_SAMPLE_LIMIT) {
  // 过程数据 .bin 可达数 GB：不再整文件读入，而是按偏移分片读取抽样用到的记录；无论返回还是抛错都关闭句柄。
  const opened = { data: null }
  try { return readProcessResultFrom(opened, metadataPath, maximumElements) } finally { opened.data?.close() }
}
// 根据元数据和元素上限从已打开的数据源读取过程结果。
function readProcessResultFrom(opened, metadataPath, maximumElements) {
  const metadata = processResultMetadata(metadataPath)
  if (!metadata) throw new Error('无效的三维过程结果')
  const dataPath = resolve(dirname(metadataPath), String(metadata.dataFile || ''))
  if (!existsSync(dataPath)) throw new Error('找不到过程二进制数据：' + dataPath)
  assertResultFileSize(dataPath)
  const data = opened.data = new RecordFileReader(dataPath)
  const recordFloats = Number(metadata.recordFloats)
  const fields = Array.isArray(metadata.fields)
    ? metadata.fields.filter((field) => field && typeof field === 'object' && Number.isInteger(Number(field.offset)))
    : []
  if (!Number.isInteger(recordFloats) || recordFloats < 1 || !fields.length) throw new Error('过程结果字段定义无效')
  if (fields.some((field) => Number(field.offset) < 0 || Number(field.offset) >= recordFloats)) throw new Error('过程结果字段偏移越界')
  const recordBytes = recordFloats * 4
  const sourceCount = Number(metadata.geometry === 'facet' ? metadata.facetCount : metadata.voxelCount)
  if (!Number.isInteger(sourceCount) || sourceCount < 1) throw new Error('过程结果缺少有效元素数量')

  if (metadata.geometry === 'facet') {
    const geometryPath = resolve(dirname(metadataPath), String(metadata.geometryFile || '../faceteb.json'))
    const geometry = sampleRadiosityResult(geometryPath, maximumElements, true)
    if (data.length < sourceCount * 2 * recordBytes) throw new Error('面元过程二进制数据不完整')
    data.setStride(2 * recordBytes * sourceCount / Math.max(1, geometry.facetCount))
    const sampledMetrics = fields.map((field) => ({
      id: String(field.id || 'field_' + field.offset),
      label: String(field.label || field.id || '字段 ' + field.offset),
      values: new Array(geometry.facetCount * 2)
    }))
    for (let facet = 0; facet < geometry.facetCount; facet += 1) {
      const sourceFacet = geometry.facetCount === sourceCount
        ? facet
        : Math.min(sourceCount - 1, Math.floor(facet * sourceCount / geometry.facetCount))
      // 正反两面的记录相邻：一次读入这两条记录（抽样稀疏时只读这两条，密集时读一个连续窗口）。
      data.ensure(sourceFacet * 2 * recordBytes, 2 * recordBytes)
      for (let side = 0; side < 2; side += 1) {
        const recordOffset = (sourceFacet * 2 + side) * recordBytes
        for (let metric = 0; metric < sampledMetrics.length; metric += 1) {
          sampledMetrics[metric].values[facet * 2 + side] =
            data.floatAt(recordOffset + Number(fields[metric].offset) * 4)
        }
      }
    }
    return {
      ...geometry,
      path: metadataPath,
      metrics: sampledMetrics,
      processType: metadata.processType,
      time: metadata.time,
      node: metadata.node,
      backend: 'stream-engine / Facet ' + String(metadata.processType || 'process')
    }
  }

  if (metadata.geometry !== 'voxel') throw new Error('不支持的过程几何类型：' + metadata.geometry)
  if (data.length < sourceCount * recordBytes) throw new Error('体元过程二进制数据不完整')
  const voxelCount = Math.min(sourceCount, maximumElements)
  data.setStride(recordBytes * sourceCount / Math.max(1, voxelCount))
  // 体元抽样：与面元相同的等间隔下标映射。
  const sourceVoxels = new Uint32Array(voxelCount)
  for (let voxel = 0; voxel < voxelCount; voxel += 1) {
    sourceVoxels[voxel] = voxelCount === sourceCount
      ? voxel
      : Math.min(sourceCount - 1, Math.floor(voxel * sourceCount / voxelCount))
  }
  const positionOffsets = Array.isArray(metadata.positionOffsets) ? metadata.positionOffsets.map(Number) : [0, 1, 2]
  const voxelPositions = new Array(voxelCount * 3)
  const metrics = fields.map((field) => ({
    id: String(field.id || 'field_' + field.offset),
    label: String(field.label || field.id || '字段 ' + field.offset),
    values: new Array(voxelCount)
  }))
  const profileMetadata = metadata.soilProfile && typeof metadata.soilProfile === 'object'
    ? metadata.soilProfile : null
  const profileLayerCount = Number(profileMetadata?.layerCount)
  const profileOffsets = Array.isArray(profileMetadata?.offsets)
    ? profileMetadata.offsets.map(Number) : []
  const hasSoilProfile = Number.isInteger(profileLayerCount) && profileLayerCount > 0 &&
    profileOffsets.length === profileLayerCount &&
    profileOffsets.every((offset) => Number.isInteger(offset) && offset >= 0 && offset < recordFloats)
  const profileDepths = hasSoilProfile && Array.isArray(profileMetadata.depths) &&
    profileMetadata.depths.length === profileLayerCount
    ? profileMetadata.depths.map(Number) : Array.from({ length: profileLayerCount }, (_, layer) => layer)
  const soilProfile = hasSoilProfile ? {
    layerCount: profileLayerCount,
    temperatureUnit: String(profileMetadata.temperatureUnit || 'degC'),
    depthUnit: String(profileMetadata.depthUnit || 'm'),
    depths: profileDepths,
    values: Array.from({ length: profileLayerCount }, () => new Array(voxelCount))
  } : null
  for (let voxel = 0; voxel < voxelCount; voxel += 1) {
    const recordOffset = sourceVoxels[voxel] * recordBytes
    data.ensure(recordOffset, recordBytes)
    for (let axis = 0; axis < 3; axis += 1) {
      voxelPositions[voxel * 3 + axis] = data.floatAt(recordOffset + positionOffsets[axis] * 4)
    }
    for (let metric = 0; metric < metrics.length; metric += 1) {
      metrics[metric].values[voxel] = data.floatAt(recordOffset + Number(fields[metric].offset) * 4)
    }
    if (soilProfile) {
      for (let layer = 0; layer < soilProfile.layerCount; layer += 1) {
        soilProfile.values[layer][voxel] = data.floatAt(recordOffset + profileOffsets[layer] * 4)
      }
    }
  }
  return {
    kind: 'voxel',
    path: metadataPath,
    voxelCount,
    sourceVoxelCount: sourceCount,
    sampled: voxelCount < sourceCount,
    voxelSize: Number(metadata.voxelSize) || 1,
    voxelPositions,
    metrics,
    soilProfile,
    processType: metadata.processType,
    time: metadata.time,
    node: metadata.node,
    backend: 'stream-engine / Voxel ' + String(metadata.processType || 'process')
  }
}

// 模块 8b：FacetRT/FacetEB 面元结果 → 单视角影像 TIFF（纯 CPU 光栅化，不依赖 GPU）。
// 作用：把面元结果（每面元正反面的辐亮度/温度等）投影到传感器像面，写出多波段 float32 TIFF，
//       并按需写出统计 CSV、过程量 TIFF 等附带产物（函数很长，按步骤分段）。
// 输入：jsonPath 面元结果；inputPath 冻结工程；mode；viewAngleOverride=[VZA,VAA]（度）覆盖工程视角；
//       step 非空表示 FacetEB 逐节点导出（只读几何，指标由 step 提供）；sharedResult 为同节点多视角共享的结果缓存。
// 坐标系：世界坐标 x=北，y=向上，z=东，原点在场景中心地面；方位角自 +X（北）顺时针向 +Z（东）；
//       天顶角自 +Y 起算；传感器位置 (positionX, positionY, height) 对应 (x+W/2, z+D/2, y)。
// 步骤 1：读取结果与工程，确定影像尺寸、波段名与输出类型（温度或反射率/辐亮度）。
// 步骤 2：建立相机（平行投影或透视）与大气/天空辐射函数。
// 步骤 3：按相机把三角形光栅化，得到每像元可见的（面元,正反面）索引与深度。
// 步骤 4：沿太阳方向做阴影光栅，判定每个可见点是否被照亮。
// 步骤 5：按光照状态与波段取值、叠加大气、写出 TIFF 与统计文件（见后续分段注释）。
function writeRadiosityTiffForAngle(jsonPath, inputPath, mode, viewAngleOverride = null, includeProcess = true, removeStepFiles = false, step = null, sharedResult = null) {
  const { facetCount, metrics, vertexPositions, backend, bandRadiosity, bandStates = new Float32Array(0), wavelengths: engineWavelengths = [] } = sharedResult || readRadiosityResult(jsonPath, Boolean(step))
  if (!vertexPositions || vertexPositions.length < facetCount * 9) throw new Error('面元结果缺少完整的三角形坐标')
  if (!inputPath || !existsSync(inputPath)) throw new Error('找不到生成影像所需的运行工程')
  const project = projectFromSource(readFileSync(inputPath, 'utf8'), mode)
  const { scene, sensor, light, atmosphere = {}, meteo } = project.configuration
  // 影像尺寸：sensor.x/y 取正整数，缺省 512×512。
  const positiveInteger = (value, fallback) => {
    value = Math.round(Number(value))
    return Number.isInteger(value) && value > 0 ? value : fallback
  }
  const width = positiveInteger(sensor.x, 512)
  const height = positiveInteger(sensor.y, 512)
  // 波段（波长，nm）：优先用引擎结果里记录的波段；否则用工程配置；两者不一致仅警告，以引擎为准。
  // Band list: prefer the list the engine actually solved (written into the
  // result as "wavelengths"); otherwise use the shared rule in project-schema.js,
  // which ProjectJson::sensorBands() reproduces exactly.  A mismatch means an
  // engine/server version skew, so it is reported instead of silently mixed.
  const requestedWavelengths = sensorBandValues(sensor)
  if (!requestedWavelengths.length) requestedWavelengths.push(10500) // engine fallback (ProjectJson::sensorBands)
  // 标签、天空项和大气查表都用 nm；仅在调用 Planck 公式时转回 µm。
  const wavelengths = Array.from(engineWavelengths.length ? engineWavelengths : requestedWavelengths, bandToNm)
  if (engineWavelengths.length && (engineWavelengths.length !== requestedWavelengths.length
    || wavelengths.some((value, index) => Math.abs(value - bandToNm(requestedWavelengths[index])) > 1e-3))) {
    console.warn(`面元结果波段与工程配置不一致：引擎 ${engineWavelengths.length} 个，工程 ${requestedWavelengths.length} 个；按引擎写出的波段出图`)
  }
  // EB 模式且勾选“输出温度”时只输出 1 个波段（温度 K）；否则每个波长一个波段。
  const temperatureOutput = isEnergyBalanceMode(mode) && Boolean(sensor.temperature)
  const imageBandCount = temperatureOutput ? 1 : wavelengths.length
  const bandNames = temperatureOutput
    ? ['温度 [K]']
    : wavelengths.map((wavelength, index) => {
      return wavelength <= OPTICAL_MAX_NM
        ? 'Reflectance [-] @ ' + wavelength + ' nm'
        : 'Spectral radiance [W m-2 sr-1 um-1] @ ' + wavelength + ' nm'
    })
  // 步骤 2：相机与几何。viewAngles=[VZA,VAA]、sunAngles=[太阳天顶, 太阳方位]，单位度。
  // 下面是小型三维向量工具（dot3/cross3/…）与相机基（cameraBasis）：平行投影时 up 尽量取“北”方向在像面上的投影，
  // 透视投影时 up 取世界向上，退化（前向与首选 up 平行）时改用备选方向。
  const viewAngles = viewAngleOverride || [Number(sensor.vza) || 0, Number(sensor.vaa) || 0]
  const sunAngles = [Number(light.zenith) || 0, Number(light.azimuth) || 0]
  // 求三维点积，用于投影到相机和太阳基向量。
  const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
  // 按分量计算 a 相对 b 的位移。
  const subtract3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
  // 用右手叉积求垂直于两向量的方向。
  const cross3 = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
  // 计算三维向量的欧氏长度。
  const length3 = (value) => Math.hypot(value[0], value[1], value[2])
  // 向量过短时采用备用方向，避免除零。
  const normalize3 = (value, fallback) => {
    const length = length3(value)
    return length > 1e-9 ? value.map((component) => component / length) : fallback
  }
  // 按观察方向构造相机基，分别处理透视和正交视图。
  const cameraBasis = (forward, perspectiveView = false) => {
    const north = [1, 0, 0]
    const worldUp = [0, 1, 0]
    const preferredUp = perspectiveView ? worldUp : north
    const fallbackUp = perspectiveView ? north : worldUp
    const preferredProjection = dot3(preferredUp, forward)
    let up = preferredUp.map((component, axis) => component - preferredProjection * forward[axis])
    if (length3(up) <= 1e-9) {
      const fallbackProjection = dot3(fallbackUp, forward)
      up = fallbackUp.map((component, axis) => component - fallbackProjection * forward[axis])
    }
    up = normalize3(up, [1, 0, 0])
    const right = normalize3(cross3(forward, up), [0, 0, 1])
    return { right, up: normalize3(cross3(right, forward), up) }
  }
  const projection = String(sensor.projection || 'parallel').trim().toLowerCase()
  const perspective = ['perspective', 'central', 'center'].includes(projection)
  const sceneWidth = Math.max(1e-6, Number(scene.x) || 1)
  const sceneDepth = Math.max(1e-6, Number(scene.y) || 1)
  // 相机位置（透视投影用）：传感器位置无效时缺省为场景正上方 3000 m；高度至少 0.01 m。
  const sensorPosition = [Number(sensor.positionX), Number(sensor.positionY), Number(sensor.height)]
  const sensorWorld = sensorPosition.every(Number.isFinite)
    ? sensorPosition
    : [sceneWidth / 2, sceneDepth / 2, 3000]
  const cameraPosition = [sensorWorld[0] - sceneWidth / 2, Math.max(0.01, sensorWorld[2]), sensorWorld[1] - sceneDepth / 2]
  // 把以度计的天顶角、方位角换成场景方向向量。
  const directionFromAngles = (zenithDegrees, azimuthDegrees) => {
    const zenith = (Number.isFinite(zenithDegrees) ? zenithDegrees : 0) * Math.PI / 180
    const azimuth = (Number.isFinite(azimuthDegrees) ? azimuthDegrees : 0) * Math.PI / 180
    return [Math.sin(zenith) * Math.cos(azimuth), Math.cos(zenith), Math.sin(zenith) * Math.sin(azimuth)]
  }
  // cameraOut 为从场景指向传感器的单位向量（由 VZA/VAA 得到），cameraForward 为其反向；
  // 透视投影的视场角 fov 限幅到 [0.1°,120°]，缺省 60°（垂直视场）。
  let cameraOut, cameraForward, cameraRight, cameraUp, perspectiveTanHalfFov = 1
  if (perspective) {
    cameraOut = directionFromAngles(viewAngles[0], viewAngles[1])
    cameraForward = cameraOut.map((component) => -component)
    ;({ right: cameraRight, up: cameraUp } = cameraBasis(cameraForward, true))
    const verticalFov = Math.max(0.1, Math.min(120, Number(sensor.fov) || 60))
    perspectiveTanHalfFov = Math.tan(verticalFov * 0.5 * Math.PI / 180)
  } else {
    // Azimuth is clockwise from +X (north) toward +Z (east).
    cameraOut = directionFromAngles(viewAngles[0], viewAngles[1])
    cameraForward = cameraOut.map((component) => -component)
    ;({ right: cameraRight, up: cameraUp } = cameraBasis(cameraForward))
  }
  // 命名用的视角：透视投影下由相机方向反算 VZA/VAA（文件名需要）；天顶几乎垂直时方位取 0。
  const horizontalViewLength = Math.hypot(cameraOut[0], cameraOut[2])
  const namingViewAngles = perspective
    ? [Math.acos(Math.max(-1, Math.min(1, cameraOut[1]))) * 180 / Math.PI,
      horizontalViewLength < 1e-9 ? 0 : (Math.atan2(cameraOut[2], cameraOut[0]) * 180 / Math.PI + 360) % 360]
    : viewAngles
  // 大气参数规整（非法值回落到缺省）：模式默认 midlatitude-summer，水汽限幅 [0.5,5]，气溶胶默认 rural，
  // 能见度限幅 [10,50] km、缺省 23；查找表缺省为 assets/atmosphere/simple_modtran_lut.csv；
  // 传感器海拔以 km 计（高度/1000）。
  const atmosphereEnabled = Boolean(atmosphere.enabled)
  const rawAtmosphereModel = String(atmosphere.model || '')
  const atmosphereModel = ['tropical', 'midlatitude-summer', 'midlatitude-winter'].includes(rawAtmosphereModel)
    ? rawAtmosphereModel : 'midlatitude-summer'
  // 2026-12-15：水汽 / 能见度按共用 ATMOSPHERE_RANGES 规整（0–20 g cm⁻²、0.5–200 km，与像元侧同值；0 水汽不再被 `|| 2` 改掉）；
  //   超出 LUT 节点时 atmosphereAxisWeight 夹到端点节点。
  const atmosphereWaterVapor = clampAtmosphereValue('waterVapor', atmosphere.waterVapor)
  const rawAtmosphereAerosol = String(atmosphere.aerosol || '')
  const atmosphereAerosol = ['rural', 'urban'].includes(rawAtmosphereAerosol) ? rawAtmosphereAerosol : 'rural'
  const atmosphereVisibility = clampAtmosphereValue('visibility', atmosphere.visibility)
  const configuredAtmospherePath = String(atmosphere.lutFile || '')
  const isBuiltinAtmosphereLut = !configuredAtmospherePath
    || configuredAtmospherePath === 'assets/atmosphere/simple_modtran_lut.bin'
    || configuredAtmospherePath === 'assets/atmosphere/simple_modtran_lut.csv'
  const atmospherePath = isBuiltinAtmosphereLut
    ? join(RESOURCE_ROOT, 'assets', 'atmosphere', 'simple_modtran_lut.bin')
    : (isAbsolute(configuredAtmospherePath) ? configuredAtmospherePath : resolve(dirname(inputPath), configuredAtmospherePath))
  const atmosphereTable = atmosphereEnabled ? loadAtmosphereLut(atmospherePath) : null
  const atmosphereAltitude = Math.max(0, Number(sensorWorld[2]) || 0) / 1000
  // 温度输出用的热红外波长（取第一个非光学波段，缺省 10500 nm）；天空等效温度下限 120 K，缺省 250 K。
  const thermalOutputWavelength = wavelengths.find((nm) => nm > OPTICAL_MAX_NM) || 10500
  const skyTemperature = Math.max(120, Number(light.skyTemperature) || 250)
  // 作用：天空（面元未被遮挡的半球背景）在某波长、某天顶角方向的输出值。
  // 光学波段（≤2500 nm）：返回无量纲的天空贡献（0.002–0.85），由经验光谱权重与气溶胶因子构成，
//       有大气查找表时用其透过率代替经验透过率；回退分支使用经验系数，未给出标定来源。
  // 热红外波段：优先用查找表的程辐射；否则用 Planck(skyTemperature) × 大气发射率，发射率随天顶角
  //       自天顶值向地平线线性增加；asTemperature 时再反演为亮温（K）。
  const skyOutputValue = (wavelength, skyZenithDegrees, asTemperature) => {
    const zenithRadians = Math.max(0, Math.min(89.5, skyZenithDegrees)) * Math.PI / 180
    const correction = atmosphereTable
      ? sampleAtmosphereLut(atmosphereTable, atmosphereModel, atmosphereAerosol,
        atmosphereWaterVapor, atmosphereVisibility, atmosphereAltitude,
        skyZenithDegrees, wavelength)
      : { transmittance: 1, pathRadiance: 0 }
    if (wavelength <= OPTICAL_MAX_NM) {
      const spectralWeight = Math.max(0.06, Math.min(2, Math.pow(550 / Math.max(350, Math.min(2500, wavelength)), 1.8)))
      const aerosol = Math.max(0.4, Math.min(2.3, 23 / atmosphereVisibility))
      const cosineZenith = Math.max(0.12, Math.cos(zenithRadians))
      const airMass = 1 / cosineZenith
      const empiricalTransmittance = Math.exp(-(0.10 * spectralWeight + 0.025 * aerosol) * airMass)
      const transmittance = atmosphereTable ? correction.transmittance : empiricalTransmittance
      const horizonBoost = 1 + 0.55 * (1 - cosineZenith)
      return Math.max(0.002, Math.min(0.85,
        (1 - transmittance) * 0.55 * spectralWeight * horizonBoost + 0.008 * aerosol * horizonBoost))
    }
    let radiance = atmosphereTable ? correction.pathRadiance : 0
    if (!(radiance > 0)) {
      const cosineZenith = Math.max(0.05, Math.cos(zenithRadians))
      const zenithEmissivity = atmosphereTable && correction.transmittance < 0.999
        ? Math.max(0.08, Math.min(0.995, 1 - correction.transmittance)) : 0.72
      // Keep the fallback sky visibly directional: zenith radiance uses the
      // configured emissivity and increases linearly with 1-cos(theta)
      // toward the horizon radiance.
      const atmosphericFraction = Math.max(zenithEmissivity, Math.min(1,
        1 - (1 - zenithEmissivity) * cosineZenith))
      radiance = planckRadiance(skyTemperature, wavelength / 1000) * atmosphericFraction
    }
    return asTemperature ? brightnessTemperature(radiance, wavelength / 1000) : radiance
  }
  // 顶点读取与有效性检查：任何顶点含非有限坐标即报错并指出第几个面元。
  const point = (offset) => [Number(vertexPositions[offset]), Number(vertexPositions[offset + 1]), Number(vertexPositions[offset + 2])]
  for (let vertex = 0; vertex < facetCount * 3; vertex += 1) {
    const position = point(vertex * 3)
    if (!position.every(Number.isFinite)) throw new Error('第 ' + (Math.floor(vertex / 3) + 1) + ' 个面元包含无效坐标')
  }
  // 步骤 3：确定像面范围。平行投影下范围取场景地面四角在相机基上的投影包络（与引擎 Geometry::createSensor() 一致），
  // 再按影像宽高比补足并略微外扩半个像元；透视投影用归一化范围 [-1,1]。
  const imageAspect = width / height
  let viewMinimumX = perspective ? -1 : Infinity
  let viewMaximumX = perspective ? 1 : -Infinity
  let viewMinimumY = perspective ? -1 : Infinity
  let viewMaximumY = perspective ? 1 : -Infinity
  if (!perspective) {
    // Match Geometry::createSensor(): the angled source image is fitted to
    // the scene ground extent, not to the height-dependent mesh bounds.
    const groundCorners = [
      [-sceneWidth / 2, 0, -sceneDepth / 2],
      [-sceneWidth / 2, 0, sceneDepth / 2],
      [sceneWidth / 2, 0, -sceneDepth / 2],
      [sceneWidth / 2, 0, sceneDepth / 2]
    ]
    for (const position of groundCorners) {
      const projectedX = dot3(position, cameraRight)
      const projectedY = dot3(position, cameraUp)
      viewMinimumX = Math.min(viewMinimumX, projectedX)
      viewMaximumX = Math.max(viewMaximumX, projectedX)
      viewMinimumY = Math.min(viewMinimumY, projectedY)
      viewMaximumY = Math.max(viewMaximumY, projectedY)
    }
  }
  let viewRangeX = Math.max(1e-6, viewMaximumX - viewMinimumX)
  let viewRangeY = Math.max(1e-6, viewMaximumY - viewMinimumY)
  const viewCenterX = (viewMinimumX + viewMaximumX) / 2
  const viewCenterY = (viewMinimumY + viewMaximumY) / 2
  if (viewRangeX / viewRangeY > imageAspect) viewRangeY = viewRangeX / imageAspect
  else viewRangeX = viewRangeY * imageAspect
  viewRangeX *= 1 + 0.5 / width
  viewRangeY *= 1 + 0.5 / height
  viewMinimumX = viewCenterX - viewRangeX / 2
  viewMaximumY = viewCenterY + viewRangeY / 2

  // 正射（天底）影像范围：东西/南北范围按宽高比补足（与 VoxelRT 的天底影像约定一致）；orthographicScale 目前恒为 1。
  const orthographicScale = 1.0
  let orthRangeEast = sceneDepth
  let orthRangeNorth = sceneWidth
  if (orthRangeEast / orthRangeNorth > imageAspect) orthRangeNorth = orthRangeEast / imageAspect
  else orthRangeEast = orthRangeNorth * imageAspect
  orthRangeEast /= orthographicScale
  orthRangeNorth /= orthographicScale
  const orthMinimumZ = -orthRangeEast / 2
  const orthMaximumX = orthRangeNorth / 2

  const pixelCount = width * height
  // 把世界坐标顶点投影到像素坐标：平行投影用相机基的 right/up；透视投影按针孔模型，深度≤1e-6 视为无效；
  // depth 越大越近相机（取负的相机深度或沿 cameraOut 的距离），供深度缓冲比较。
  const viewVertex = (position) => {
    if (!perspective) return {
      x: (dot3(position, cameraRight) - viewMinimumX) / viewRangeX * width,
      y: (viewMaximumY - dot3(position, cameraUp)) / viewRangeY * height,
      depth: dot3(position, cameraOut), valid: true
    }
    const relative = subtract3(position, cameraPosition)
    const cameraDepth = dot3(relative, cameraForward)
    const halfWidth = perspectiveTanHalfFov * width / height
    return {
      x: (0.5 + dot3(relative, cameraRight) / (2 * cameraDepth * halfWidth)) * width,
      y: (0.5 - dot3(relative, cameraUp) / (2 * cameraDepth * perspectiveTanHalfFov)) * height,
      depth: -cameraDepth, valid: cameraDepth > 1e-6
    }
  }
  // 求投影点对有向边的符号面积用于三角形覆盖判定。
  const edge = (a, b, x, y) => (x - a.x) * (b.y - a.y) - (y - a.y) * (b.x - a.x)
  // 每个面元朝向观测者的那一面：由三角形法线与（相机方向或指向相机的向量）点积符号决定，
  // 值索引 = facet·2 + side（side 0 为法线正侧，1 为背侧）。
  const observedSideIndices = new Int32Array(facetCount)
  for (let facet = 0; facet < facetCount; facet += 1) {
    const a3 = point(facet * 9), b3 = point(facet * 9 + 3), c3 = point(facet * 9 + 6)
    const normal = cross3(subtract3(b3, a3), subtract3(c3, a3))
    const centroid = [(a3[0] + b3[0] + c3[0]) / 3, (a3[1] + b3[1] + c3[1]) / 3, (a3[2] + b3[2] + c3[2]) / 3]
    const sideDirection = perspective ? subtract3(cameraPosition, centroid) : cameraOut
    const localSide = dot3(normal, sideDirection) >= 0 ? 0 : 1
    observedSideIndices[facet] = facet * 2 + localSide
  }
  // 软件光栅化：逐三角形以重心坐标覆盖测试（像元中心采样，容差 1e-7），深度缓冲保留最近面，
  // 输出每像元的 (面元,面) 索引（-1 为空）、深度与可见像元数。
  const rasterizeSurfaceIndices = (projectVertex) => {
    const depthBuffer = new Float64Array(pixelCount)
    depthBuffer.fill(-Infinity)
    const surfaceIndexImage = new Int32Array(pixelCount)
    surfaceIndexImage.fill(-1)
    let visiblePixels = 0
    for (let facet = 0; facet < facetCount; facet += 1) {
      const valueIndex = observedSideIndices[facet]
      const a = projectVertex(point(facet * 9))
      const b = projectVertex(point(facet * 9 + 3))
      const c = projectVertex(point(facet * 9 + 6))
      if (!a.valid || !b.valid || !c.valid) continue
      const area = edge(a, b, c.x, c.y)
      if (Math.abs(area) < 1e-10) continue
      const minPixelX = Math.max(0, Math.floor(Math.min(a.x, b.x, c.x)))
      const maxPixelX = Math.min(width - 1, Math.ceil(Math.max(a.x, b.x, c.x)) - 1)
      const minPixelY = Math.max(0, Math.floor(Math.min(a.y, b.y, c.y)))
      const maxPixelY = Math.min(height - 1, Math.ceil(Math.max(a.y, b.y, c.y)) - 1)
      for (let y = minPixelY; y <= maxPixelY; y += 1) {
        for (let x = minPixelX; x <= maxPixelX; x += 1) {
          const sampleX = x + 0.5, sampleY = y + 0.5
          const weightA = edge(b, c, sampleX, sampleY) / area
          const weightB = edge(c, a, sampleX, sampleY) / area
          const weightC = 1 - weightA - weightB
          if (weightA < -1e-7 || weightB < -1e-7 || weightC < -1e-7) continue
          const depth = weightA * a.depth + weightB * b.depth + weightC * c.depth
          const pixel = y * width + x
          if (depth <= depthBuffer[pixel]) continue
          if (!Number.isFinite(depthBuffer[pixel])) visiblePixels += 1
          depthBuffer[pixel] = depth
          surfaceIndexImage[pixel] = valueIndex
        }
      }
    }
    return { surfaceIndexImage, depthBuffer, visiblePixels }
  }
  // 先渲染所需（可能倾斜）观测视角，其结果供后续逐像元取值使用。
  // Match VoxelRT: first render the requested oblique observation, then map
  // each nadir ground pixel back into that source image.  Directly rerendering
  // visible facets from nadir changes crown displacement and occlusion.
  const observedImage = rasterizeSurfaceIndices(viewVertex)
  // Sunlit/shaded state of every observed point, decided geometrically: the
  // point is sunlit when its own facet is the surface nearest the sun along
  // the solar ray through it (a shadow raster from the sun direction).
  const useSurfaceStates = !temperatureOutput
    && bandStates.length >= facetCount * 4 * wavelengths.length
  // The shadow raster depends only on the sun and the geometry, so all view
  // angles of one node share it through the node's shared result.
  const sunRasterCache = sharedResult?.sunRasters
  // 太阳方向阴影光栅：沿太阳方向把全部三角形投到一张“太阳视角”深度图（分辨率受 maxCells=3072 与
  // 像元大小/8 约束），记录每格最近的面元；太阳在地平线之下（sunOut[1] ≤ 1e-4）则不建立（视为无直射）。
  // 同一节点各视角共享缓存（key = 太阳天顶,方位）。
  const sunRasterFor = (sunZenith, sunAzimuth) => {
    const key = sunZenith + ',' + sunAzimuth
    if (sunRasterCache?.has(key)) return sunRasterCache.get(key)
    let raster = null
    const sunOut = directionFromAngles(sunZenith, sunAzimuth)
    if (sunOut[1] > 1e-4) {
      const { right: sunRight, up: sunUp } = cameraBasis(sunOut.map((component) => -component))
      let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity
      for (let vertex = 0; vertex < facetCount * 3; vertex += 1) {
        const position = point(vertex * 3)
        const u = dot3(position, sunRight), v = dot3(position, sunUp)
        minU = Math.min(minU, u); maxU = Math.max(maxU, u)
        minV = Math.min(minV, v); maxV = Math.max(maxV, v)
      }
      const imagePixel = perspective
        ? Math.max(sceneWidth, sceneDepth) / Math.max(width, height)
        : Math.min(sceneWidth / width, sceneDepth / height)
      const maxCells = 3072
      const cell = Math.max(imagePixel / 8, (maxU - minU) / maxCells, (maxV - minV) / maxCells, 1e-6)
      const nx = Math.ceil((maxU - minU) / cell) + 1
      const ny = Math.ceil((maxV - minV) / cell) + 1
      const sunIds = new Int32Array(nx * ny).fill(-1)
      const sunDepth = new Float32Array(nx * ny).fill(-Infinity)
      // 把三维顶点投到以太阳为视向的网格。
      const sunVertex = (position) => ({
        x: (dot3(position, sunRight) - minU) / cell,
        y: (maxV - dot3(position, sunUp)) / cell,
        depth: dot3(position, sunOut)
      })
      for (let facet = 0; facet < facetCount; facet += 1) {
        const a = sunVertex(point(facet * 9))
        const b = sunVertex(point(facet * 9 + 3))
        const c = sunVertex(point(facet * 9 + 6))
        const area = edge(a, b, c.x, c.y)
        if (Math.abs(area) < 1e-12) continue
        const minX = Math.max(0, Math.floor(Math.min(a.x, b.x, c.x)))
        const maxX = Math.min(nx - 1, Math.ceil(Math.max(a.x, b.x, c.x)) - 1)
        const minY = Math.max(0, Math.floor(Math.min(a.y, b.y, c.y)))
        const maxY = Math.min(ny - 1, Math.ceil(Math.max(a.y, b.y, c.y)) - 1)
        for (let y = minY; y <= maxY; y += 1) {
          for (let x = minX; x <= maxX; x += 1) {
            const sampleX = x + 0.5, sampleY = y + 0.5
            const weightA = edge(b, c, sampleX, sampleY) / area
            const weightB = edge(c, a, sampleX, sampleY) / area
            const weightC = 1 - weightA - weightB
            if (weightA < -1e-7 || weightB < -1e-7 || weightC < -1e-7) continue
            const depth = weightA * a.depth + weightB * b.depth + weightC * c.depth
            const cellIndex = y * nx + x
            if (depth <= sunDepth[cellIndex]) continue
            sunDepth[cellIndex] = depth
            sunIds[cellIndex] = facet
          }
        }
      }
      raster = { sunOut, sunRight, sunUp, minU, maxV, cell, nx, ny, sunIds, sunDepth }
    }
    sunRasterCache?.set(key, raster)
    return raster
  }
  // 判定每个可见像元对应的点是否被太阳直射（Uint8 掩膜）。
  // isSunlit：该点所在格内最近面元就是自己（或格内无面元）则受照；若另有面元比它更近太阳超过 2 个格宽则处于阴影；
  // 否则在 3×3 邻域内找自己以容忍共享边的离散误差。
  const computeObservedLit = (sunZenith, sunAzimuth) => {
    const observedLit = new Uint8Array(pixelCount)
    const raster = sunRasterFor(sunZenith, sunAzimuth)
    if (raster) {
      const { sunOut, sunRight, sunUp, minU, maxV, cell, nx, ny, sunIds, sunDepth } = raster
      // 按太阳投影网格和面元遮挡判定采样点能否直达太阳。
      const isSunlit = (facet, position) => {
        const i = Math.floor((dot3(position, sunRight) - minU) / cell)
        const j = Math.floor((maxV - dot3(position, sunUp)) / cell)
        if (i < 0 || j < 0 || i >= nx || j >= ny) return true
        const cellIndex = j * nx + i
        if (sunIds[cellIndex] === facet || sunIds[cellIndex] < 0) return true
        // Another surface clearly nearer the sun casts the shadow; otherwise the
        // hit lies on the shared edge of neighbouring facets.
        if (sunDepth[cellIndex] - dot3(position, sunOut) > 2 * cell) return false
        for (let dj = -1; dj <= 1; dj += 1) {
          for (let di = -1; di <= 1; di += 1) {
            const x = i + di, y = j + dj
            if (x >= 0 && y >= 0 && x < nx && y < ny && sunIds[y * nx + x] === facet) return true
          }
        }
        return false
      }
      const halfWidth = perspectiveTanHalfFov * width / height
      for (let y = 0; y < height; y += 1) {
        for (let x = 0; x < width; x += 1) {
          const pixel = y * width + x
          const side = observedImage.surfaceIndexImage[pixel]
          if (side < 0) continue
          const depth = observedImage.depthBuffer[pixel]
          let position
          if (perspective) {
            const cameraDepth = -depth
            const across = ((x + 0.5) / width - 0.5) * 2 * halfWidth
            const upward = (0.5 - (y + 0.5) / height) * 2 * perspectiveTanHalfFov
            position = [0, 1, 2].map((axis) => cameraPosition[axis] + cameraDepth * (
              cameraForward[axis] + across * cameraRight[axis] + upward * cameraUp[axis]))
          } else {
            const across = viewMinimumX + (x + 0.5) / width * viewRangeX
            const upward = viewMaximumY - (y + 0.5) / height * viewRangeY
            position = [0, 1, 2].map((axis) =>
              across * cameraRight[axis] + upward * cameraUp[axis] + depth * cameraOut[axis])
          }
          observedLit[pixel] = isSunlit(side >> 1, position) ? 1 : 0
        }
      }
    }
    return observedLit
  }
  // 步骤 4 结果：observedLit 为观测影像每像元是否受太阳直射；仅在引擎提供逐波段光照状态（bandStates）时才需要。
  const observedLit = useSurfaceStates
    ? computeObservedLit(sunAngles[0], sunAngles[1]) : new Uint8Array(pixelCount)
  // 平行投影时，输出为天底（正射）影像：对每个地面格点反查它在上面倾斜观测影像中的像元，
  // 继承该像元的 (面元,面) 索引与光照状态（orthSourcePixel）。网格按 width-1/height-1 等分取点；
  // 范围外的格点保持 -1（无数据）。透视投影直接使用观测影像。
  const orthSurfaceIndexImage = new Int32Array(pixelCount)
  orthSurfaceIndexImage.fill(-1)
  const orthSourcePixel = new Int32Array(pixelCount)
  orthSourcePixel.fill(-1)
  let orthVisiblePixels = 0
  const rasterWidth = Math.max(1, width - 1)
  const rasterHeight = Math.max(1, height - 1)
  for (let y = 0; y < height; y += 1) {
    const worldX = orthMaximumX - y / rasterHeight * orthRangeNorth
    if (worldX < -sceneWidth / 2 || worldX > sceneWidth / 2) continue
    for (let x = 0; x < width; x += 1) {
      const worldZ = orthMinimumZ + x / rasterWidth * orthRangeEast
      if (worldZ < -sceneDepth / 2 || worldZ > sceneDepth / 2) continue
      const source = viewVertex([worldX, 0, worldZ])
      if (!source.valid) continue
      const sourceX = Math.trunc(source.x)
      const sourceY = Math.trunc(source.y)
      if (sourceX < 0 || sourceX >= width || sourceY < 0 || sourceY >= height) continue
      const side = observedImage.surfaceIndexImage[sourceY * width + sourceX]
      if (side < 0) continue
      orthSurfaceIndexImage[y * width + x] = side
      orthSourcePixel[y * width + x] = sourceY * width + sourceX
      orthVisiblePixels += 1
    }
  }
  // 把观测影像的光照掩膜换算到输出影像（平行投影需经 orthSourcePixel 重映射）。
  const outputLitFrom = (lit) => perspective
    ? lit : Uint8Array.from(orthSourcePixel, (source) => source >= 0 ? lit[source] : 0)
  const outputSurfaceIndexImage = perspective
    ? observedImage.surfaceIndexImage : orthSurfaceIndexImage
  const outputLit = outputLitFrom(observedLit)
  // 透视投影下视线朝上（ray.y>0）、没有命中任何面元的像元属于天空：记录其天顶角（度），后续用 skyOutputValue 填充；
  // 其余像元保持 NaN。
  const skyZenithImage = new Float32Array(pixelCount)
  skyZenithImage.fill(Number.NaN)
  if (perspective) {
    const verticalScale = perspectiveTanHalfFov
    const horizontalScale = perspectiveTanHalfFov * width / height
    for (let y = 0; y < height; y += 1) {
      const screenY = (1 - 2 * (y + 0.5) / height) * verticalScale
      for (let x = 0; x < width; x += 1) {
        const screenX = (2 * (x + 0.5) / width - 1) * horizontalScale
        const ray = normalize3([
          cameraForward[0] + cameraRight[0] * screenX + cameraUp[0] * screenY,
          cameraForward[1] + cameraRight[1] * screenX + cameraUp[1] * screenY,
          cameraForward[2] + cameraRight[2] * screenX + cameraUp[2] * screenY
        ], cameraForward)
        if (ray[1] > 0) {
          skyZenithImage[y * width + x] = Math.acos(Math.max(0, Math.min(1, ray[1]))) * 180 / Math.PI
        }
      }
    }
  }

  // 步骤 5：节点与时间标记。EB 模式一次写出 [startNode,endNode) 各节点的 TIFF；逐步导出（step）只处理该节点。
  // dTime 为气象时间步长（秒），缺省 1800；时间标记与引擎命名一致：DOY<d>_HH-MM。
  const startNode = step ? step.node : Math.max(0, Math.round(Number(meteo.start) || 0))
  const endNode = step ? step.node + 1 : Math.max(startNode + 1, Math.round(Number(meteo.end) || startNode + 1))
  const dTime = Math.max(1, Number(meteo.dTime) || 1800)
  // 把秒取整到分钟，生成带可选年积日的文件时间标记。
  const clockToken = (seconds, dayOfYear = null) => formatClockToken(Math.round(seconds / 60), dayOfYear)
  const configuredMeteo = String(meteo.path || '')
  const meteoFile = configuredMeteo && normalizeMeteoPath(configuredMeteo) !== BUILTIN_METEO_PATH
    ? (isAbsolute(configuredMeteo) ? configuredMeteo : resolve(dirname(inputPath), configuredMeteo))
    : join(dirname(executable()), 'defined', 'meteo.txt')
  // 读取气象文件（跳过首行表头）以取各节点的儒略时间（第 1 列）；读不到时按 节点×dTime 估算。
  const meteoRows = meteoFile && existsSync(meteoFile)
    ? readFileSync(meteoFile, 'utf8').split(/\r?\n/).slice(1).filter((line) => line.trim())
    : []
  // 优先采用当前同步步的时间，否则按节点推算。
  const timeForNode = (node) => {
    if (step && node === step.node) return { token: step.token, julianTime: step.julianTime }
    const julianTime = Number(String(meteoRows[node] || '').trim().split(/\s+/)[0])
    if (Number.isFinite(julianTime)) {
      const day = Math.floor(julianTime)
      return { token: clockToken((julianTime - day) * 86400, day), julianTime }
    }
    return { token: clockToken(node * dTime), julianTime: node * dTime / 86400 }
  }
  // 该时间节点的太阳天顶/方位角：RT 模式用工程光照角；EB 模式优先用 step 提供值，
  // 否则读取该节点过程元数据（facetrt/faceteb_T=<时间>.json）里的 solarZenith/Azimuth；都没有则返回空对象。
  const solarAnglesForTime = (time) => {
    if (!isEnergyBalanceMode(mode)) return { solarZenith: sunAngles[0], solarAzimuth: sunAngles[1] }
    if (step && time.token === step.token && Number.isFinite(step.solarZenith)) {
      return { solarZenith: step.solarZenith, solarAzimuth: step.solarAzimuth }
    }
    for (const prefix of ['facetrt', 'faceteb']) {
      const processPath = join(dirname(jsonPath), 'process', `${prefix}_T=${time.token}.json`)
      if (!existsSync(processPath)) continue
      const processInfo = JSON.parse(readFileSync(processPath, 'utf8'))
      if (Number.isFinite(processInfo.solarZenith)) return { solarZenith: processInfo.solarZenith, solarAzimuth: processInfo.solarAzimuth }
    }
    return {}
  }
  const vza = outputAngleToken(namingViewAngles[0])
  const vaa = outputAngleToken(namingViewAngles[1])
  // 非耦合（静态辐射度）结果：每个波段取 bandRadiosity 中对应切片；只有没有 bandRadiosity 的旧宽波段文件才用 radiosity。
  const staticRadiosity = metrics.find(([id]) => id === 'radiosity')?.[2]
  const surfaceValueCount = facetCount * 2
  // Per-band FacetRT values must cover exactly this band list.  Only results
  // without any bandRadiosity (broadband legacy files) fall back to radiosity;
  // a present-but-mismatched array used to fall back silently and fill every
  // band with the broadband value.
  if (bandRadiosity.length && bandRadiosity.length !== surfaceValueCount * wavelengths.length) {
    throw new Error(`面元逐波段结果与波段数不一致：bandRadiosity 含 ${bandRadiosity.length / surfaceValueCount} 个波段，出图需要 ${wavelengths.length} 个；请用当前引擎重新运行模拟`)
  }
  // 有分波段数据时截取当前波段的表面值。
  const staticBandValues = (band) => bandRadiosity.length
    ? bandRadiosity.slice(band * surfaceValueCount, (band + 1) * surfaceValueCount)
    : staticRadiosity
  // RT-EB 耦合后端：每个节点的逐面元逐波段值不在结果 JSON 中，而在 .facet_steps/energy_T=<时间>.bin 的定长记录里。
  // 记录布局：新版每面（facet×2+side）11 个侧面字段（含 9=直射点温度、10=阴影点温度）+ 每波段 2 个（直射、阴影），
  // 旧版 9 个字段 + 每波段 1 个；两种大小不可能同时匹配，匹配不上即波段数与引擎不一致，报错而不盲目解码。
  const coupledFacetEb = String(backend || '').includes('RT-EB coupled')
  // FacetEB step files can be hundreds of MiB each.  Keep only the active
  // node: retaining all time nodes grows memory linearly with the simulation.
  let activeStep = null
  // 按时间标记复用当前耦合步数据，非耦合模式不加载。
  const stepData = (time) => {
    if (!coupledFacetEb) return null
    if (activeStep?.token === time.token) return activeStep.data
    activeStep = null
    const stepPath = join(dirname(jsonPath), '.facet_steps', 'energy_T=' + time.token + '.bin')
    if (!existsSync(stepPath)) throw new Error('缺少 FacetEB 耦合节点结果：' + basename(stepPath))
    const stepSize = statSync(stepPath).size
    const surfaceCount = facetCount * 2
    const recordFloats = stepSize / (surfaceCount * 4)
    if (!Number.isInteger(recordFloats) || recordFloats < 9) {
      throw new Error('FacetEB 节点结果不完整：' + basename(stepPath))
    }
    // Current layout: 11 side fields (… sunlit part, sunlit T, shaded T) then a
    // sunlit-point and a shaded-point value per band; legacy: 9 + one per band.
    // For a given band count the two sizes can never coincide, so a record that
    // matches neither is a band-count mismatch (engine/server skew) and must not
    // be decoded with the legacy offsets (that used to misread every field).
    const stateLayout = recordFloats === 11 + 2 * wavelengths.length
    const legacyLayout = recordFloats === 9 + wavelengths.length
    if (!stateLayout && !legacyLayout) {
      const engineBands = (recordFloats - 11) % 2 === 0 ? (recordFloats - 11) / 2 : null
      throw new Error(`FacetEB 节点结果与波段数不一致：每个面 ${recordFloats} 个字段`
        + (engineBands !== null ? `（引擎按 ${engineBands} 个波段写出）` : '')
        + `，出图需要 ${wavelengths.length} 个波段；请用当前引擎重新运行模拟：` + basename(stepPath))
    }
    // 不再整文件读入：只读取当前影像中可见的面所对应的记录（峰值内存与可见面数有关，与节点文件大小无关）。
    const visible = loadVisibleSurfaceRecords(stepPath, outputSurfaceIndexImage, recordFloats, surfaceCount)
    const data = { visible, recordFloats, path: stepPath, stateLayout }
    activeStep = { token: time.token, data }
    return data
  }
  // 仅释放与给定时间标记匹配的活动步。
  const releaseStepData = (time) => {
    if (activeStep?.token !== time.token) return ''
    const stepPath = activeStep.data.path
    activeStep = null
    return stepPath
  }
  // 把节点 step 文件中某波段（或温度）的值栅格化：逐像元取对应面的直射/阴影值，无数据像元为 NaN。
  const rasterizeStepField = (time, band, lit) => {
    const { visible, recordFloats, path, stateLayout } = stepData(time)
    // 按输出量和受光状态选择记录中的字段偏移。
    const fieldIndex = (sunlitPoint) => stateLayout
      ? (temperatureOutput ? (sunlitPoint ? 9 : 10) : 11 + 2 * band + (sunlitPoint ? 0 : 1))
      : (temperatureOutput ? 0 : 9 + band)
    if (fieldIndex(true) >= recordFloats || fieldIndex(false) >= recordFloats) {
      throw new Error('FacetEB 节点结果缺少逐波段反射率/辐亮度，请重新运行模拟：' + basename(path))
    }
    const litField = fieldIndex(true)
    const shadedField = fieldIndex(false)
    const image = new Float32Array(pixelCount)
    image.fill(Number.NaN)
    for (let pixel = 0; pixel < pixelCount; pixel += 1) {
      const slot = visible.slotImage[pixel]
      if (slot >= 0) image[pixel] = visible.records[slot * recordFloats + (lit[pixel] ? litField : shadedField)]
    }
    return image
  }
  // （旧版记录没有直射/阴影分项，沿用工程光照角的 outputLit。）
  // Sunlit/shaded state of each output pixel under this node's own sun.
  const stepOutputLit = (time) => {
    if (!stepData(time).stateLayout) return outputLit
    const solar = solarAnglesForTime(time)
    return outputLitFrom(computeObservedLit(
      Number.isFinite(solar.solarZenith) ? solar.solarZenith : sunAngles[0],
      Number.isFinite(solar.solarAzimuth) ? solar.solarAzimuth : sunAngles[1]))
  }
  // bandStates 布局：每波段 facetCount×4，每面元依次为 正面直射、正面阴影、背面直射、背面阴影。
  const rasterizeSurfaceStates = (band) => {
    const image = new Float32Array(pixelCount)
    image.fill(Number.NaN)
    const bandOffset = band * facetCount * 4
    for (let pixel = 0; pixel < pixelCount; pixel += 1) {
      const side = outputSurfaceIndexImage[pixel]
      if (side < 0) continue
      image[pixel] = bandStates[bandOffset + (side >> 1) * 4 + (side & 1) * 2 + (outputLit[pixel] ? 0 : 1)]
    }
    return image
  }
  // 把按 (面元,面) 排列的数值数组直接栅格化（无直射/阴影区分）。
  const rasterizeValues = (values) => {
    const image = new Float32Array(pixelCount)
    image.fill(Number.NaN)
    for (let pixel = 0; pixel < pixelCount; pixel += 1) {
      const side = outputSurfaceIndexImage[pixel]
      if (side >= 0) image[pixel] = Number(values[side])
    }
    return image
  }

  // 步骤 5（续）：逐节点逐波段生成影像并写 TIFF（sensor.image=false 时跳过）。
  const tifPaths = []
  if (sensor.image !== false) {
    const imageNodes = isEnergyBalanceMode(mode)
      ? Array.from({ length: endNode - startNode }, (_, index) => startNode + index)
      : [startNode]
    for (const node of imageNodes) {
      const time = timeForNode(node)
      let completed = false
      try {
        const imageValues = new Float32Array(pixelCount * imageBandCount)
        // 每个波段：栅格化 → 无面元的像元：透视投影下有天空则填天空值 → 有大气查找表时做大气修正：
        //   温度输出：B(T)·τ + 程辐射 再反演亮温；光学波段：反射率 × τ（无绝对辐照度，不叠加程辐射）；
        //   热红外辐亮度：L·τ + 程辐射。
        const nodeLit = coupledFacetEb ? stepOutputLit(time) : outputLit
        for (let band = 0; band < imageBandCount; band += 1) {
          const rasterized = coupledFacetEb
            ? rasterizeStepField(time, band, nodeLit)
            : useSurfaceStates ? rasterizeSurfaceStates(band) : rasterizeValues(staticBandValues(band))
          imageValues.set(rasterized, band * pixelCount)
          const wavelengthNm = temperatureOutput ? thermalOutputWavelength : wavelengths[band]
          // 大气修正按观测天顶角（命名用 VZA）与传感器海拔取查找表值。
          const correction = atmosphereTable
            ? sampleAtmosphereLut(atmosphereTable, atmosphereModel, atmosphereAerosol,
              atmosphereWaterVapor, atmosphereVisibility,
              atmosphereAltitude, namingViewAngles[0], wavelengthNm)
            : null
          const offset = band * pixelCount
          for (let pixel = 0; pixel < pixelCount; pixel += 1) {
            const index = offset + pixel
            const value = imageValues[index]
            if (!Number.isFinite(value)) {
              if (Number.isFinite(skyZenithImage[pixel])) {
                imageValues[index] = skyOutputValue(
                  wavelengthNm, skyZenithImage[pixel], temperatureOutput)
              }
              continue
            }
            if (!correction) continue
            if (temperatureOutput) {
              const corrected = planckRadiance(value, wavelengthNm / 1000) * correction.transmittance + correction.pathRadiance
              imageValues[index] = corrected > 0 ? brightnessTemperature(corrected, wavelengthNm / 1000) : value
            } else if (wavelengthNm <= OPTICAL_MAX_NM) {
              // Reflection factors are dimensionless. There is no absolute
              // spectral irradiance here to normalize the LUT path radiance.
              imageValues[index] = value * correction.transmittance
            } else {
              imageValues[index] = value * correction.transmittance + correction.pathRadiance
            }
          }
        }
        // 写出 TIFF：文件名规则见 outputTiffName；finally 中释放节点 step 文件，
        // 成功且 removeStepFiles 时删除它（失败则保留以便重试）。
        const tifName = isEnergyBalanceMode(mode)
          ? outputTiffName(mode, { timeToken: time.token, vza, vaa, atmosphere: atmosphereEnabled })
          : outputTiffName(mode, { sza: sunAngles[0], saa: sunAngles[1], vza, vaa, atmosphere: atmosphereEnabled })
        const tifPath = join(dirname(jsonPath), tifName)
        writeFloatTiff(tifPath, width, height, imageBandCount, imageValues, bandNames, solarAnglesForTime(time), mode)
        tifPaths.push(tifPath)
        completed = true
      } finally {
        const stepPath = releaseStepData(time)
        if (completed && removeStepFiles && stepPath && existsSync(stepPath)) {
          try { unlinkSync(stepPath) } catch { /* TIFF 已生成，临时节点文件可稍后清理。 */ }
        }
      }
    }
  }

  // 步骤 6：EB 模式的过程量输出。耦合后端：收集引擎已写出的 facetrt/faceteb 过程元数据（兼容旧命名 radiation/energy_T=…_f.json）；
  // 非耦合（静态辐射度）：把结果 JSON 复制为 faceteb_T=*.json，并为每个节点写 .meta.json 指向它。
  const processPaths = []
  if (includeProcess && processOutputEnabled(project, mode) && isEnergyBalanceMode(mode)) {
    const processDirectory = join(dirname(jsonPath), 'process')
    mkdirSync(processDirectory, { recursive: true })
    if (coupledFacetEb) {
      const selected = processOutputSelection(project, mode)
      const processTypes = [selected.radiation && 'radiation', selected.energy && 'energy'].filter(Boolean)
      for (let node = startNode; node < endNode; node += 1) {
        for (const type of processTypes) {
          const processModel = type === 'radiation' ? 'facetrt' : 'faceteb'
          const metadataPath = join(processDirectory, processModel + '_T=' + timeForNode(node).token + '.json')
          const legacyPath = join(processDirectory, type + '_T=' + timeForNode(node).token + '_f.json')
          if (existsSync(metadataPath)) processPaths.push(metadataPath)
          else if (existsSync(legacyPath)) processPaths.push(legacyPath)
        }
      }
    } else {
      const startTime = timeForNode(startNode).token
      const endTime = timeForNode(endNode - 1).token
      const processDataPath = join(processDirectory, 'faceteb_T=' + (startTime === endTime ? startTime : startTime + '_to_' + endTime) + '.json')
      copyFileSync(jsonPath, processDataPath)
      // 二进制格式：旁路 .bin 用文件名引用，需随副本放进同一目录。
      copyFacetSidecars(jsonPath, processDirectory)
      for (let node = startNode; node < endNode; node += 1) {
        const time = timeForNode(node)
        const metadataPath = join(processDirectory, 'faceteb_T=' + time.token + '.meta.json')
        writeFileSync(metadataPath, JSON.stringify({
          kind: 'facet-energy-process',
          model: 'faceteb',
          node,
          julianTime: time.julianTime,
          time: time.token,
          facetCount,
          dataFile: basename(processDataPath),
          fields: metrics.map(([id]) => id),
          note: 'FacetRT is a static radiosity solve; requested times reference the same solved field.'
        }, null, 2) + '\n', 'utf8')
        processPaths.push(metadataPath)
      }
    }
  }
  return { tifPath: tifPaths[0] || '', tifPaths, processPaths, width, height, bands: imageBandCount, bandNames, visiblePixels: orthVisiblePixels }
}

// 作用：对工程配置的每个观测视角（透视投影只有一个）调用 writeRadiosityTiffForAngle，并汇总其产物。
// 说明：只有第一个视角写过程量；最后一个视角后清理逐步文件；逐步导出时同一节点的各视角共享几何与太阳阴影光栅（sharedResult）；
//       节点全部视角成功后才删除该节点的 energy_T=*.bin。
function writeRadiosityTiff(jsonPath, inputPath, mode, step = null, cachedGeometry = null) {
  if (!inputPath || !existsSync(inputPath)) throw new Error('找不到生成影像所需的运行工程')
  const project = projectFromSource(readFileSync(inputPath, 'utf8'), mode)
  const { sensor, light } = project.configuration
  const perspective = ['perspective', 'central', 'center'].includes(String(sensor.projection || 'parallel').trim().toLowerCase())
  const configuredAngles = sensorViewAngles(sensor, light.azimuth)
  const angles = perspective ? [null] : (configuredAngles.length ? configuredAngles : [[0, 0]])
  const sharedResult = step ? { ...(cachedGeometry || readRadiosityResult(jsonPath, true)), sunRasters: new Map() } : null
  const results = angles.map((angle, index) => writeRadiosityTiffForAngle(
    jsonPath, inputPath, mode, angle, index === 0, !step && index === angles.length - 1, step, sharedResult))
  // Delete only this completed node, after every direction succeeds. On export
  // failure retain its binary so results can be recovered/retried externally.
  // 删除节点文件失败（被占用）只留下一个多余文件，不算出图失败。
  if (step) {
    const stepPath = join(dirname(jsonPath), '.facet_steps', 'energy_T=' + step.token + '.bin')
    try { if (existsSync(stepPath)) unlinkSync(stepPath) } catch (error) { console.warn(`节点文件未删除：${windowsPath(stepPath)}：${error.message}`) }
  }
  const first = results[0]
  return {
    ...first,
    tifPath: results.flatMap((result) => result.tifPaths)[0] || '',
    tifPaths: results.flatMap((result) => result.tifPaths),
    processPaths: [...new Set(results.flatMap((result) => result.processPaths))],
    visiblePixels: results.reduce((sum, result) => sum + result.visiblePixels, 0),
    angleCount: results.length
  }
}

// 模块 8c：FacetEB 逐节点出图的 worker 调度（引擎每算完一个节点写 step 文件，服务端出图后再放行引擎）。
// FacetEB node images are produced by one worker per run that stays alive for
// all nodes and keeps the parsed facet geometry (tens of MB of JSON) in
// memory. The former one-worker-per-node scheme re-loaded server.mjs and
// re-parsed the geometry for every node while the engine waited for its ACK.
// Very large results (above FACET_STEP_RESIDENT_FACETS) still use a fresh
// worker per node so its heap is released before the engine continues.
const FACET_STEP_RESIDENT_FACETS = Number(process.env.STREAM_STUDIO_FACET_STEP_RESIDENT_FACETS ?? 3_000_000)

// Worker 用自己的脚本入口。主线程的命令行选项可能不受 Worker 支持。
function facetStepWorkerOptions(kind, extra = {}) {
  return {
    workerData: { kind, ...extra },
    execArgv: []
  }
}

// 作用：为单个节点新建一次性 worker 出图（超大结果用，退出即释放整个堆）。
// 说明：等待 worker 的 exit 事件而不仅是 message，确保内存已释放后才让引擎继续。
function exportFacetStepOnce(running, jsonPath, inputPath, step) {
  return new Promise((resolveStep, rejectStep) => {
    const worker = new Worker(new URL(import.meta.url), facetStepWorkerOptions('facet-step', { jsonPath, inputPath, step }))
    running.facetWorker = worker
    let result, failure
    worker.on('message', (message) => { result = message })
    worker.on('error', (error) => { failure = error })
    // Wait for teardown, not just a message: the old node's JS heap and array
    // buffers must be gone before the engine is allowed to compute again.
    worker.on('exit', (code) => {
      if (running.facetWorker === worker) running.facetWorker = null
      if (failure || code !== 0 || !result) rejectStep(failure || new Error('节点出图线程异常结束'))
      else resolveStep(result)
    })
  })
}

// 面元数 facetResultCount（server/facet-result.mjs，兼容 JSON 与二进制格式）用于决定走常驻 worker 还是一次性 worker。

// 作用：节点出图入口。面元数 > FACET_STEP_RESIDENT_FACETS 走一次性 worker；
//       否则复用 running 上常驻的 facet-step-service worker（同一次运行内保持几何缓存），一次只处理一个请求。
// 输出：Promise，解析为 writeRadiosityTiff 的返回值；worker 异常退出则让挂起请求失败。
function exportFacetStep(running, jsonPath, inputPath, step) {
  if (facetResultCount(jsonPath) > FACET_STEP_RESIDENT_FACETS) return exportFacetStepOnce(running, jsonPath, inputPath, step)
  return new Promise((resolveStep, rejectStep) => {
    let service = running.facetStepService
    if (!service || service.dead) {
      const worker = new Worker(new URL(import.meta.url), facetStepWorkerOptions('facet-step-service'))
      service = { worker, pending: null, dead: false }
      running.facetStepService = service
      running.facetWorker = worker
      worker.on('message', (message) => {
        const pending = service.pending
        service.pending = null
        if (!pending) return
        if (message?.ok) pending.resolve(message.result)
        else pending.reject(new Error(message?.error || '节点出图失败'))
      })
      // 将失败线程标为不可用并解除它与当前运行的关联。
      const fail = (error) => {
        service.dead = true
        if (running.facetWorker === worker) running.facetWorker = null
        const pending = service.pending
        service.pending = null
        pending?.reject(error)
      }
      worker.on('error', fail)
      worker.on('exit', (code) => fail(new Error(`节点出图线程已退出（${code}）`)))
    }
    service.pending = { resolve: resolveStep, reject: rejectStep }
    service.worker.postMessage({ jsonPath, inputPath, step })
  })
}

// 模块 9：工程文件读写。备份和 USD 使用工程文件主名。
function projectStem(path) {
  const stem = basename(path, extname(path))
  return stem.toLowerCase() === 'project' ? 'project' : stem
}

// 作用：首次转换旧版工程时，按工程名备份原始 JSON。已有备份保持原样。
// Unified projects keep the legacy file as project.v<schema>.json before the first rewrite.
function backupLegacyProject(path) {
  try {
    if (!existsSync(path)) return ''
    const source = readFileSync(path, 'utf8')
    const document = JSON.parse(source.replace(/^\uFEFF/, ''))
    if (isUnifiedProject(document)) return ''
    const version = Number(document?.schemaVersion) || 1
    const backup = join(dirname(path), `${projectStem(path)}.v${version}.json`)
    if (!existsSync(backup)) writeFileSync(backup, source, 'utf8')
    return backup
  } catch { return '' }
}

// 原子写统一工程：先写 .tmp 再 rename（同时解析两端 realpath，兼容中文目录的 junction）；失败清理临时文件并抛出。
function writeUnifiedProject(path, unified) {
  const temporaryPath = path + '.tmp'
  try {
    writeFileSync(temporaryPath, stringifyUnifiedProject(unified), 'utf8')
    renameSyncRetry(realpathSync(temporaryPath), join(realpathSync(dirname(path)), basename(path)))
  } catch (error) {
    try { if (existsSync(temporaryPath)) unlinkSync(temporaryPath) } catch {}
    throw error
  }
  return unified
}

// 读取磁盘上已有的工程 JSON（去 BOM），不存在或损坏返回 null。
function existingProjectDocument(path) {
  if (!existsSync(path) || !statSync(path).isFile()) return null
  try { return JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, '')) } catch { return null }
}

// 作用：保存 HiStream 工程。规范化 value、路径转存储形式、刷新 updatedAt，再写入。
// 说明：已有统一工程只替换 HiStream 段；旧格式则先备份再整体转为统一格式。
function writeProject(path, value, previousDocument = null) {
  const project = normalizeStoredProjectPaths(normalizeProject(value), dirname(path))
  project.updatedAt = new Date().toISOString()
  const existing = previousDocument ?? existingProjectDocument(path)
  // 已有的统一工程只替换 HiStream 段，保留 STREAM 段与由 STREAM 写入的共享字段。
  if (isUnifiedProject(existing)) writeUnifiedProject(path, applySceneToUnified(normalizeUnified(existing), project))
  else {
    backupLegacyProject(path)
    writeUnifiedProject(path, sceneProjectToUnified(project))
  }
  return project
}

// 作用：读取并规范化工程。统一格式经 unifiedToSceneProject 取出 HiStream 部分（同时返回 unified 原文）；
//       STREAM 工程（kind 为 stream-*-project）不能在此打开，抛出提示；不存在返回 { project:null }。
function readProject(path) {
  if (!existsSync(path)) return { project: null, projectPath: '' }
  let document
  try {
    document = JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, ''))
  } catch (error) {
    throw new Error(`${basename(path)} 格式错误：${error.message}`)
  }
  if (!isUnifiedProject(document) && Number(document?.schemaVersion ?? 1) > PROJECT_SCHEMA_VERSION) {
    throw new Error(`工程版本 ${document.schemaVersion} 高于当前支持的 ${PROJECT_SCHEMA_VERSION}，请使用更新版本的 Stream Studio 打开`)
  }
  if (isUnifiedProject(document)) {
    const unified = normalizeUnified(document)
    return { project: normalizeProject(unifiedToSceneProject(unified)), projectPath: path, unified }
  }
  if (document?.kind === 'stream-image-project' || document?.kind === 'stream-scene-project') {
    throw new Error('这是 STREAM 遥感影像模拟工程，请在“遥感影像模拟”工作台中打开')
  }
  return { project: normalizeProject(document), projectPath: path }
}

// 兼容旧工程：第一个没有 OBJ 的非植被对象补上默认房屋模型并复制到工程目录；参数化植被刻意没有 OBJ，不处理。
// 返回是否发生了迁移。
function ensureDefaultSceneAsset(project, baseDir) {
  const items = project?.configuration?.objects?.items
  if (!Array.isArray(items) || !items.length) return false
  // Parametric vegetation uses shape/dimensions and deliberately has no OBJ.
  // Opening such a project must not replace its canopy with a default house.
  const first = items.find((item) => item.type !== 'Vegetation' && !String(item.fileName || '').trim())
  if (!first || !existsSync(defaultSceneAsset)) return false
  first.fileName = DEFAULT_SCENE_MODEL
  const destination = join(baseDir, DEFAULT_SCENE_MODEL)
  mkdirSync(dirname(destination), { recursive: true })
  if (!existsSync(destination)) copyFileSync(defaultSceneAsset, destination)
  return true
}
// 作用：打开工程时的一次性迁移。补默认场景、修复被误写成“…/C:…”的气象路径（回落内置气象）、
//       把资源路径规范化为存储形式；仅当有实际变化时回写所选工程。
function migrateProject(inputPath, project) {
  if (!project) return project
  const originalPaths = JSON.stringify({
    outDir: project.configuration?.outDir,
    meteo: project.configuration?.meteo?.path,
    dem: project.configuration?.scene?.demFile,
    objects: (project.configuration?.objects?.items || []).map((item) => [item.fileName, item.positionFile]),
    spectra: (project.configuration?.spectra || []).map((item) => [item.fileName, item.physicalTexture?.fileName, item.classTexture?.fileName, item.opennessTexture?.fileName])
  })
  const meteoPath = String(project.configuration?.meteo?.path || "")
  const meteoPathRepaired = /\/[A-Za-z]:/.test(meteoPath)
  const sceneMigrated = ensureDefaultSceneAsset(project, dirname(inputPath))
  if (meteoPathRepaired) project.configuration.meteo.path = "defined/meteo.txt"
  normalizeStoredProjectPaths(project, dirname(inputPath))
  const normalizedPaths = JSON.stringify({
    outDir: project.configuration?.outDir,
    meteo: project.configuration?.meteo?.path,
    dem: project.configuration?.scene?.demFile,
    objects: (project.configuration?.objects?.items || []).map((item) => [item.fileName, item.positionFile]),
    spectra: (project.configuration?.spectra || []).map((item) => [item.fileName, item.physicalTexture?.fileName, item.classTexture?.fileName, item.opennessTexture?.fileName])
  })
  if (!sceneMigrated && !meteoPathRepaired && originalPaths === normalizedPaths) return project
  try {
    return writeProject(inputPath, project)
  } catch (error) {
    // 健壮优先：只读目录或文件被占用导致迁移回写失败时，保留内存中的迁移结果继续打开工程，不阻断查看/另存为。
    console.warn(`STREAM STUDIO: 打开工程时未能回写迁移结果（以内存副本打开）：${error.message}`)
    return project
  }
}

// 作用：打开工程：解析路径 → 读取 → 迁移 → 记为当前工程（projectFile/projectDir）。
// 输出：前端所需的路径（Windows 形式）、工程内容、是否统一格式、USD 是否被外部改动。
function openProject(value) {
  const resolvedFile = resolveProjectFile(value)
  const stored = readProject(resolvedFile)
  const migrated = migrateProject(resolvedFile, stored.project)
  projectFile = resolvedFile
  projectDir = dirname(resolvedFile)
  return {
    path: windowsPath(resolvedFile),
    projectDir: windowsPath(dirname(resolvedFile)),
    content: stringifyProject(migrated || stored.project),
    project: migrated || stored.project,
    projectPath: windowsPath(stored.projectPath),
    unified: Boolean(stored.unified),
    usdChangedExternally: usdChangedExternally(dirname(resolvedFile), `${projectStem(resolvedFile)}.usd`)
  }
}

// 由 Electron 主进程注入原生“打开文件”对话框（函数或 null）；未注入时 chooseProjectFile 退回 PowerShell 对话框。
export function setProjectFileChooser(chooser) {
  if (chooser !== null && typeof chooser !== 'function') throw new TypeError('Project file chooser must be a function or null')
  projectFileChooser = chooser
}

// 作用：弹出文件选择框选择工程 JSON 或 OpenUSD 文件，返回所选路径（取消返回空串）。
// 说明：非 Windows 平台通过 WSL 调用 Windows PowerShell；对话框在 -STA 线程运行（WinForms 要求）。
function chooseProjectFile() {
  if (pendingProjectChoice) return pendingProjectChoice
  pendingProjectChoice = runProjectFileChoice().finally(() => { pendingProjectChoice = null })
  return pendingProjectChoice
}

// 复用尚未结束的工程选择操作，避免并发弹窗。
function runProjectFileChoice() {
  if (projectFileChooser) return projectFileChooser(projectFile)
  if (process.platform !== 'win32' && !existsSync('/mnt/c/WINDOWS/System32/WindowsPowerShell/v1.0/powershell.exe')) throw new Error('找不到 Windows 文件选择器')
  return new Promise((resolveChoice, reject) => {
    const script = [
      // B1-3：Windows PowerShell 5.1 默认按系统 ANSI 代码页输出，Node 按 UTF-8 读会把中文路径读成乱码；
      //   先把控制台输出编码设为 UTF-8（execFile 仍用 encoding:'utf8'）。
      "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8",
      "$ErrorActionPreference = 'Stop'",
      "Add-Type -AssemblyName System.Windows.Forms",
      "$dialog = New-Object System.Windows.Forms.OpenFileDialog",
      "$dialog.Title = '打开 Stream Studio 工程'",
      "$dialog.Filter = 'Stream Studio 工程或 OpenUSD (*.json;*.usd;*.usda;*.usdc;*.usdz)|*.json;*.usd;*.usda;*.usdc;*.usdz|Stream Studio 工程 (*.json)|*.json|OpenUSD (*.usd;*.usda;*.usdc;*.usdz)|*.usd;*.usda;*.usdc;*.usdz'",
      "$dialog.FileName = 'project.json'",
      "$dialog.Multiselect = $false",
      "$dialog.CheckFileExists = $true",
      "if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dialog.FileName }"
    ].join('; ')
    execFile('powershell.exe', ['-NoProfile', '-STA', '-Command', script], {
      windowsHide: false, encoding: 'utf8', maxBuffer: 1024 * 1024, timeout: 120_000
    }, (error, stdout, stderr) => {
      if (error?.killed) return reject(new Error('文件选择对话框超过 120 s 未操作，已取消'))
      if (error) return reject(new Error(stderr.trim() || error.message))
      resolveChoice(String(stdout || '').trim())
    })
  })
}

// 模块 9b：USD 同步记录。工程目录下 usd/sync.json 记录最近由本软件写出或导入的 USD 文件摘要，
// 用于判断 project.usd 是否被外部工具改动（见 usdChangedExternally / usdNeedsBackup）。
const USD_EXTENSIONS = new Set(['.usd', '.usda', '.usdc', '.usdz'])
// 按扩展名识别支持的 USD 文件。
const isUsdPath = (path) => USD_EXTENSIONS.has(extname(String(path || '')).toLowerCase())

// 整文件读入并计算 SHA-256（十六进制）；USD 文件较小，直接同步读取。
function fileSha256(path) {
  return createHash('sha256').update(readFileSync(path)).digest('hex')
}

// usd/sync.json records the digest of every USD file Stream Studio last wrote or imported in a project folder.
function usdSyncPath(directory) { return join(directory, 'usd', 'sync.json') }

// 读取同步记录；不存在或损坏时返回 { files: {} }。files 键为小写文件名。
function readUsdSync(directory) {
  try { return { files: {}, ...JSON.parse(readFileSync(usdSyncPath(directory), 'utf8')) } } catch { return { files: {} } }
}

// 作用：登记某 USD 文件的摘要。imported=true 表示用户原始文件（导入而来），在被本软件覆盖前保留在 imported 中，
//       以便覆盖前自动备份；否则从 imported 中移除。
// Imported files are user originals: they stay listed under `imported` until Stream Studio overwrites them.
function recordUsdSync(directory, usdPath, digest, imported = false) {
  const sync = readUsdSync(directory)
  const name = basename(usdPath).toLowerCase()
  sync.files[name] = digest
  sync.imported = { ...(sync.imported || {}) }
  if (imported) sync.imported[name] = digest
  else delete sync.imported[name]
  mkdirSync(dirname(usdSyncPath(directory)), { recursive: true })
  writeFileSync(usdSyncPath(directory), `${JSON.stringify(sync, null, 2)}\n`, 'utf8')
}

// 作用：判断 <directory>/<name> 自上次由本程序写出/导入之后是否被外部工具改过。
// 依据：usd/sync.json 里记录的 SHA-256；没有记录（从未同步过）时返回 false。
function usdChangedExternally(directory, name = 'project.usd') {
  const path = join(directory, name)
  const recorded = readUsdSync(directory).files[name.toLowerCase()]
  return Boolean(recorded && existsSync(path) && fileSha256(path) !== recorded)
}

// 作用：覆盖 project.usd 之前是否需要先备份。以下任一情况视为“内容来自外部”，需要备份：
//   ① 没有同步记录；② 当前哈希与记录不一致（被外部改过）；
//   ③ 记录的哈希是“导入”时登记的（该 USD 是用户提供的，不是本程序导出的）。
function usdNeedsBackup(directory, name = 'project.usd') {
  const path = join(directory, name)
  if (!existsSync(path)) return false
  const sync = readUsdSync(directory)
  const recorded = sync.files[name.toLowerCase()]
  return !recorded || fileSha256(path) !== recorded || sync.imported?.[name.toLowerCase()] === recorded
}

// 模块：工程 → USD 导出。每次保存都把工程镜像为同目录的同名 USD。
// 输入：projectPath（工程 JSON 路径）、project（已规范化的工程）。
// 输出：{ path, externalBackup?, prototypes, instances, skippedObjects, elapsedMs }。
// 副作用：写 project.usd 和 usd/ 资源目录；覆盖前如检测到外部内容则复制为
// project.external-<时间戳>.usd；最后把新文件哈希登记到 usd/sync.json。
function exportProjectUsdFiles(projectPath, project) {
  const directory = dirname(projectPath)
  const stem = projectStem(projectPath)
  const name = `${stem}.usd`
  const outputPath = join(directory, name)
  const result = { path: windowsPath(outputPath) }
  if (usdNeedsBackup(directory, name)) {
    const backup = join(directory, `${stem}.external-${new Date().toISOString().replace(/[:.]/g, '-')}.usd`)
    copyFileSync(outputPath, backup)
    result.externalBackup = windowsPath(backup)
  }
  const startedAt = Date.now()
  const stats = exportProjectUsd(project, {
    outputPath,
    assetsDirectory: stem === 'project' ? join(directory, 'usd') : join(directory, 'usd', stem),
    // 以当前工程目录解析资源引用。
    resolveAssetPath: (value) => projectAssetPath(value, directory),
    heightAt: demHeightSampler(project.configuration, directory),
    sourceProjectFile: projectPath
  })
  recordUsdSync(directory, outputPath, fileSha256(outputPath))
  return { ...result, prototypes: stats.prototypes, instances: stats.instances, skippedObjects: stats.skippedObjects, elapsedMs: Date.now() - startedAt }
}

// 模块：打开 USD 文件。输入 USD 路径与（新建工程时使用的）计算模式 mode。
// 步骤 1：查找已同步的工程。USD 哈希一致时直接打开该工程。
// 步骤 2：否则调用引擎的 usd read 命令，把网格导出为 OBJ 并生成 usd-import.json（runUsdReader）。
// 步骤 3：以已有工程（或清单中内嵌的工程、或默认工程）为底，按清单生成对象与位置文件，
//         得到新工程；已有工程先备份为 project.before-usd-import-<时间戳>.json。
// 步骤 4：写入对应工程，登记 USD 哈希，再打开工程。
// 失败处理：写入工程之前出错会删除本次创建的 models/positions 导入目录；之后不删（已被引用）。
async function openUsdProject(value, mode) {
  const source = resolve(normalizeHostPath(value).replace(/^"|"$/g, ''))
  if (!existsSync(source) || !statSync(source).isFile()) throw new Error(`找不到 USD 文件：${windowsPath(source)}`)
  const directory = dirname(source)
  const sync = readUsdSync(directory)
  const usdKey = basename(source).toLowerCase()
  const sibling = join(directory, `${projectStem(source)}.json`)
  const ownExport = extname(source).toLowerCase() === '.usd' &&
    Boolean(sync.files[usdKey]) && !sync.imported?.[usdKey] && existsSync(sibling)
  const projectPath = ownExport ? sibling : join(directory, 'project.json')
  const digest = fileSha256(source)
  const hasProject = existsSync(projectPath)
  if (hasProject && sync.files[usdKey] === digest) {
    return { ...openProject(projectPath), usdSource: windowsPath(source) }
  }
  const stamp = new Date().toISOString().replace(/[:.]/g, '-')
  // 导入产物放在带时间戳的新子目录，避免覆盖用户已有的 models/positions 文件。
  const objectDirectory = join(directory, 'models', `usd-import-${stamp}`)
  const positionDirectory = join(directory, 'positions', `usd-import-${stamp}`)
  let projectCommitted = false
  try {
    // 步骤 2：运行外部 USD 读取工具，取得导入清单（usd-import.json）。
    const manifest = JSON.parse(readFileSync(await runUsdReader(source, objectDirectory), 'utf8'))
    let base = hasProject ? readProject(projectPath).project : null
    if (!base) {
      const embedded = manifest.stream?.project ?? manifest.histream?.project
      try { base = embedded ? normalizeProject(JSON.parse(embedded)) : null } catch { base = null }
      base = base || applyNewProjectWind(createDefaultProject({ mode, name: basename(directory) }))
      base.configuration.outDir = 'output'
    }
    mkdirSync(positionDirectory, { recursive: true })
    // 步骤 3：位置文件名需按对象名清洗非法字符并保证不重名（重名时追加 _2、_3 …，不区分大小写）。
    const usedStems = new Set()
    const { project: imported, stats } = buildProjectFromUsd(base, manifest, {
      heightAt: demHeightSampler(base.configuration, directory),
      // 清理文件名中的非法字符并写出位置记录。
      writePositionFile: (name, text) => {
        const stemBase = String(name).replace(/[\\/:*?"<>|\s]+/g, '_').replace(/^_+|_+$/g, '') || 'object'
        let stem = stemBase
        for (let suffix = 2; usedStems.has(stem.toLowerCase()); suffix += 1) stem = `${stemBase}_${suffix}`
        usedStems.add(stem.toLowerCase())
        const file = join(positionDirectory, `${stem}.txt`)
        writeFileSync(file, text, 'utf8')
        return file
      }
    })
    // 步骤 4：导入成功后才备份和写入工程。
    if (!stats.objects) throw new Error('USD 场景中没有可导入的网格对象')
    if (hasProject) copyFileSync(projectPath, join(directory, `${projectStem(projectPath)}.before-usd-import-${stamp}.json`))
    writeProject(projectPath, imported)
    projectCommitted = true
    recordUsdSync(directory, source, digest, !ownExport)
    return { ...openProject(projectPath), usdSource: windowsPath(source), usdImport: { createdProject: !hasProject, ...stats } }
  } catch (error) {
    // Once project.json refers to these assets, later receipt/open failures must preserve them.
    if (!projectCommitted) {
      for (const created of [objectDirectory, positionDirectory]) {
        try { if (existsSync(created)) rmSync(created, { recursive: true, force: true }) } catch {}
      }
    }
    throw error
  }
}

// 作用：“打开工程”按文件类型分流，OpenUSD 文件通过导入流程。
function openProjectOrUsd(value, mode) {
  if (isUsdPath(value)) return openUsdProject(value, mode)
  // STREAM 影像模拟工程通过遥感影像工作台打开。
  return openProject(value)
}

// 模块：调用 stream-engine.exe usd read 读取 USD。输出：usd-import.json 的路径（Promise）。
// 约定：工具在 stdout 里以 `HISTREAM_USD<TAB>` 开头的一行给出清单路径；超时 30 分钟。
function runUsdReader(usdPath, outputDirectory) {
  const engine = executable()
  if (!existsSync(engine)) return Promise.reject(new Error(`找不到 OpenUSD 读取工具：${windowsPath(engine)}`))
  return new Promise((resolveManifest, reject) => {
    execFile(engine, ['usd', 'read', usdPath, outputDirectory], {
      cwd: dirname(engine), windowsHide: true, encoding: 'utf8', timeout: 30 * 60 * 1000, maxBuffer: 16 * 1024 * 1024
    }, (error, stdout, stderr) => {
      const line = String(stdout || '').split(/\r?\n/).find((item) => /^(STREAM_ENGINE_USD|HISTREAM_USD)\t/.test(item))
      if (error || !line) return reject(new Error(`读取 USD 失败：${String(stderr || error?.message || '').trim() || '工具无输出'}`))
      resolveManifest(line.slice(line.indexOf('\t') + 1).trim())
    })
  })
}

// 作用：新建工程。输入 data：directory（保存目录，须为绝对路径）、name、mode、场景尺寸/体元大小。
// 输出：{ path, projectDir, projectPath, project, content }。
// 副作用：创建 <directory>/<name>/ 及 models、positions 等标准子目录，写 project.json；
// 输出目录 outDir 设为绝对路径 <工程>/output。目标目录已存在且非空时拒绝。
function createProject(data) {
  const directory = normalizeHostPath(data.directory).replace(/^"|"$/g, '')
  const name = String(data.name || '').trim()
  if (!directory) throw new Error('请输入工程保存目录')
  if (!isAbsolute(directory)) throw new Error('工程保存目录必须是绝对路径')
  if (!name || name === '.' || name === '..' || /[<>:"/\\|?*\x00-\x1f]/.test(name)) throw new Error('工程名称包含无效字符')
  const mode = resolveSceneMode(data.mode)
  if (!modes.has(mode)) throw new Error('不支持的计算模式')

  const target = join(resolve(directory), name)
  if (existsSync(target) && readdirSync(target).length) throw new Error(`工程目录已存在且不为空：${target}`)
  mkdirSync(target, { recursive: true })
  for (const folder of ['models', 'positions', 'spectral', 'meteorology', 'terrain', 'images', 'output']) mkdirSync(join(target, folder), { recursive: true })

  const project = applyNewProjectWind(createDefaultProject({
    name,
    mode,
    sceneX: data.sceneX,
    sceneY: data.sceneY,
    sceneHeight: data.sceneHeight,
    voxelSize: data.voxelSize
  }))
  ensureDefaultSceneAsset(project, target)
  project.configuration.outDir = join(target, 'output')
  const jsonPath = join(target, 'project.json')
  const saved = writeProject(jsonPath, project)
  const content = stringifyProject(saved)
  return { path: jsonPath, projectDir: target, projectPath: jsonPath, project: saved, content }
}

// 作用：另存为。把当前工程连同输入资源复制到新目录，并重写其中的路径。
// 步骤 1：校验目录/名称，新目录不得位于当前工程目录内部（避免递归复制）。
// 步骤 2：校验并规范化 data.project，清空输出目录设置为相对的 output，重置创建/更新时间。
// 步骤 3：复制 models/positions/spectral/meteorology/terrain/images/textures（不复制 output）。
// 步骤 4：rebasePath 重写路径：位于被复制目录内的改为相对路径，其余（含 ../ 外部输入）
//         保持指向原文件的绝对路径；同时处理 STREAM 场景路径与共享 DEM 路径。
// 步骤 5：以原统一工程文档为 previous 写出新工程，使 STREAM 部分也一起保留。
function saveProjectAs(data) {
  const directory = normalizeHostPath(data.directory).replace(/^"|"$/g, '')
  const name = String(data.name || '').trim()
  if (!directory) throw new Error('请输入工程保存目录')
  if (!isAbsolute(directory)) throw new Error('工程保存目录必须是绝对路径')
  if (!name || name === '.' || name === '..' || /[<>:"/\\|?*\x00-\x1f]/.test(name)) throw new Error('工程名称包含无效字符')

  const sourceFile = resolveProjectFile(data.sourcePath || projectFile)
  const sourceDirectory = dirname(sourceFile)
  const sourceDocument = existingProjectDocument(sourceFile)
  const target = join(resolve(directory), name)
  // relative 结果以 .. 开头或为绝对路径时说明 target 在源目录之外；为空则是同一目录，同样拒绝。
  const targetWithinSource = relative(sourceDirectory, target)
  if (!targetWithinSource || (!targetWithinSource.startsWith('..\\') && !targetWithinSource.startsWith('../') && !isAbsolute(targetWithinSource))) {
    throw new Error('新工程不能保存在当前工程目录内部')
  }
  if (existsSync(target)) {
    if (!statSync(target).isDirectory()) throw new Error(`目标路径不是目录：${target}`)
    if (readdirSync(target).length) throw new Error(`工程目录已存在且不为空：${target}`)
  }

  const validation = validateProject(data.project)
  if (!validation.valid) throw new Error(validation.errors.join('；'))
  const project = normalizeStoredProjectPaths(JSON.parse(JSON.stringify(validation.project)), sourceDirectory)
  const now = new Date().toISOString()
  project.name = name
  project.createdAt = now
  project.updatedAt = now
  project.configuration.outDir = 'output'

  mkdirSync(target, { recursive: true })
  // B1-4：纹理导入到 <工程>/textures（见 /api/project/import-texture），另存为也要复制，否则 rebasePath 会把纹理
  //   引用改写成指向旧工程的绝对路径（与运行隔离目录 inputDirectories 的列表保持一致）。
  const copiedFolders = ['models', 'positions', 'spectral', 'meteorology', 'terrain', 'images', 'textures']
  for (const folder of copiedFolders) {
    const source = join(sourceDirectory, folder)
    const destination = join(target, folder)
    if (existsSync(source) && statSync(source).isDirectory()) cpSync(source, destination, { recursive: true, errorOnExist: true })
    else mkdirSync(destination, { recursive: true })
  }
  mkdirSync(join(target, 'output'), { recursive: true })

  const jsonPath = join(target, 'project.json')
  // Save As starts with both engines. Paths outside the copied folders must
  // keep pointing to their original inputs, including ../relative inputs.
  const previous = isUnifiedProject(sourceDocument) ? normalizeUnified(sourceDocument) : null
  // kind === 'output' 的路径指向输出目录：目录本身映射为新工程根下的 output。
  const rebasePath = (value, kind) => {
    if (!String(value || '').trim()) return ''
    const absolute = resolve(sourceDirectory, normalizeHostPath(value))
    const local = relative(sourceDirectory, absolute)
    const folder = local.split(/[\\/]/)[0].toLowerCase()
    if (!local) return windowsPath(kind === 'output' ? target : sourceDirectory)
    if (copiedFolders.includes(folder) || (kind === 'output' && folder === 'output')) return local.replaceAll('\\', '/')
    return windowsPath(absolute)
  }
  mapSceneInputPaths(project.configuration, rebasePath)
  if (previous) {
    mapStreamScenePaths(previous.engines.stream, rebasePath)
    // DEM belongs to the shared section; rebase both representations so an
    // unchanged multi-band DEM also keeps its STREAM band on the next merge.
    previous.shared.location.dem.file = rebasePath(previous.shared.location.dem.file)
  }
  const saved = writeProject(jsonPath, project, previous)
  const content = stringifyProject(saved)
  return { path: jsonPath, projectDir: target, projectPath: jsonPath, project: saved, content }
}

// 示例工程目录：<资源根>/tests（2026-11-27 起内置示例并入 tests/），由 tests/catalog.json 描述各示例及其 project 路径
// （如 tests/001-maize/crop_gpp_npp/project.json）；安装包按同样的相对布局只带这些示例目录，不带 tests/inputs。
const EXAMPLES_ROOT = join(RESOURCE_ROOT, 'tests')

// 返回示例条目对应的工程文件绝对路径；条目无 project 或文件缺失时返回空串（即不列出）。
function exampleSourceFile(entry) {
  return entry?.project && existsSync(resolve(RESOURCE_ROOT, entry.project)) ? resolve(RESOURCE_ROOT, entry.project) : ''
}

// 作用：读取 catalog.json，返回前端展示用的示例清单（只含元数据，缺省值：分类“其他案例”、tier featured）。
function listExamples() {
  const catalogPath = join(EXAMPLES_ROOT, 'catalog.json')
  if (!existsSync(catalogPath)) return []
  const catalog = JSON.parse(readFileSync(catalogPath, 'utf8').replace(/^\uFEFF/, ''))
  return (catalog.examples || [])
    // 2026-12-15：hidden 条目（LiDAR、毫米波示例，暂不在界面显示）不列给前端，仍保留在 tests/ 供回归与命令行使用。
    .filter((entry) => !entry.hidden && exampleSourceFile(entry))
    .map(({ id, label, solver, recommendedMode, focus, category, categoryLabel, tier, note }) => ({
      id, label, solver: solver || '', recommendedMode: recommendedMode || '', focus: focus || [], category: category || 'other',
      categoryLabel: categoryLabel || '其他案例', tier: tier || 'featured', note: note || ''
    }))
}

// 给出用户文档目录下的默认示例位置。
function defaultExampleDirectory() {
  return windowsPath(join(homedir(), 'Documents', 'Stream Studio', 'examples'))
}

// 作用：把内置示例复制到用户目录后打开（示例本身只读，运行结果写到副本的 output/）。
// 输入 data：id、directory（缺省为 文档/Stream Studio/examples）。输出：openProject 的结果 + overwritten。
// 同名副本再次打开时只替换工程文件，补齐缺少的资源，保留已有输入和 output/；
// 示例若是 STREAM 工程则由 streamService 打开，否则按三维工程打开。
function openExample(data) {
  const entry = JSON.parse(readFileSync(join(EXAMPLES_ROOT, 'catalog.json'), 'utf8').replace(/^\uFEFF/, ''))
    .examples?.find((item) => item.id === data.id && item.project)
  if (!entry) throw new Error(`示例不存在：${data.id}`)
  const sourceFile = resolve(RESOURCE_ROOT, entry.project)
  const sourceDirectory = dirname(sourceFile)
  if (relative(EXAMPLES_ROOT, sourceDirectory).startsWith('..')) throw new Error('示例路径无效')
  const directory = normalizeHostPath(data.directory || defaultExampleDirectory()).replace(/^"|"$/g, '')
  if (!isAbsolute(directory)) throw new Error('示例保存目录必须是绝对路径')
  // 副本文件夹名：目录清单条目的可选 folder 字段（须是单个安全文件夹名），缺省取示例目录名。
  // 2026-11-27 起 005–007 的目录带编号（005-modis-beijing-eb），folder 让用户看到的副本名仍是 modis_beijing_eb 等。
  const requestedFolder = typeof entry.folder === 'string' ? entry.folder : ''
  if (requestedFolder && (requestedFolder !== basename(requestedFolder) || /^\.+$/.test(requestedFolder) || /[<>:"/\\|?*\x00-\x1f]/.test(requestedFolder)))
    throw new Error('示例副本文件夹名无效')
  const folder = requestedFolder || basename(sourceDirectory)
  const target = join(resolve(directory), folder)
  if (realPathWithin(EXAMPLES_ROOT, target, true)) throw new Error('示例副本不能写入内置案例库')
  const targetStat = lstatSync(target, { throwIfNoEntry: false })
  if (targetStat && !targetStat.isDirectory()) throw new Error(`示例副本路径不是普通目录：${windowsPath(target)}`)
  const copiedProject = join(target, basename(sourceFile))
  const projectStat = lstatSync(copiedProject, { throwIfNoEntry: false })
  if (projectStat && !projectStat.isFile()) throw new Error(`示例工程路径不是普通文件：${windowsPath(copiedProject)}`)
  validateUnifiedVersion(existingProjectDocument(copiedProject))
  const overwritten = Boolean(projectStat)
  cpSync(sourceDirectory, target, { recursive: true, force: false,
    // 复制示例时跳过原工程文件和不应带入的子目录。
    filter: (path) => path !== sourceFile && relative(sourceDirectory, path).split(/[\\/]/)[0].toLowerCase() !== 'output' })
  mkdirSync(join(target, 'output'), { recursive: true })
  const temporaryProject = join(target, `.example-${randomUUID()}.tmp`)
  try {
    copyFileSync(sourceFile, temporaryProject)
    renameSyncRetry(realpathSync(temporaryProject), join(realpathSync(target), basename(copiedProject)))
  } finally { rmSync(temporaryProject, { force: true }) }
  const streamProject = streamService.openProjectFile(copiedProject)
  const opened = streamProject ? { path: streamProject.path, streamProject } : openProject(copiedProject)
  return { ...opened, overwritten }
}

// 作用：把资源路径解析为绝对路径；相对路径相对于当前工程目录 projectDir。
function resolveAsset(value) {
  const source = normalizeHostPath(value).replace(/^"|"$/g, '')
  if (!source) throw new Error('资源路径为空')
  return isAbsolute(source) ? resolve(source) : resolve(projectDir, source)
}

// 作用：读取 <directory>/run-manifest.json，仅当它确属该目录时返回（否则 null）：
// kind 须为已知运行类型，且 outputDir 解析后等于该目录，或无 outputDir 时 runId 等于目录名。
function resultRunManifest(directory) {
  try {
    const manifest = JSON.parse(readFileSync(join(directory, 'run-manifest.json'), 'utf8'))
    if (!RUN_KINDS.includes(manifest?.kind)) return null
    if (manifest.outputDir && sameResolvedPath(directory, normalizeHostPath(manifest.outputDir))) return manifest
    if (!manifest.outputDir && manifest.runId && basename(directory) === manifest.runId) return manifest
  } catch {}
  return null
}

// 作用：计算“删除结果”时需要保护的范围：当前工程文件、各类输入文件及输入目录，
// 以及可删除的输出根目录 outputRoot。无工程时全部为空。
function resultDeletionScope() {
  if (!projectFile) return { outputRoot: '', inputs: [], inputDirectories: [] }
  const { project, unified } = readProject(projectFile)
  const base = dirname(projectFile)
  const inputs = [projectFile]
  // 收集非空输入路径，不把输出路径当依赖。
  const collect = (value, kind) => {
    if (kind !== 'output' && String(value || '').trim()) inputs.push(resolve(base, normalizeHostPath(value)))
    return value
  }
  mapSceneInputPaths(project?.configuration, collect)
  if (unified?.engines?.stream) mapStreamScenePaths(unified.engines.stream, collect)
  return {
    outputRoot: project ? resolve(base, normalizeHostPath(project.configuration.outDir || 'output')) : '',
    inputs,
    inputDirectories: ['models', 'positions', 'spectral', 'meteorology', 'terrain', 'images', 'textures'].map(name => join(base, name))
  }
}

// 作用：判断一个目录能否被当作结果目录删除。输入保护优先：与任何输入文件/输入目录相交即拒绝；
// 正在运行的引擎输出目录也拒绝。允许：工程输出根、带有效 run-manifest 的目录，
// 或其 runs/ 下含有效运行目录的目录（runs 为符号链接则拒绝）。
// Only output roots and identified runs are deletable; project inputs always take precedence.
function resultDirectoryAllowed(directory, scope = resultDeletionScope()) {
  if (scope.inputs.some(path => realPathWithin(directory, path))
      || scope.inputDirectories.some(path => realPathWithin(path, directory))) return false
  if (child?.sceneRun?.outputDir && sameResolvedPath(directory, normalizeHostPath(child.sceneRun.outputDir))) return false
  if (scope.outputRoot && sameResolvedPath(scope.outputRoot, directory)) return true
  if (resultRunManifest(directory)) return true
  if (['faceteb.json', 'facetrt.json', 'scene_summary.json'].some((name) => existsSync(join(directory, name)))) return true
  try {
    const runs = join(directory, 'runs')
    if (lstatSync(runs).isSymbolicLink()) return false
    for (const entry of readdirSync(runs, { withFileTypes: true })) {
      if (!entry.isDirectory() || entry.isSymbolicLink()) continue
      if (resultRunManifest(join(runs, entry.name))) return true
    }
  } catch {}
  return false
}

// Result files may only be read from the current project's output tree, a
// directory that has its own run-manifest, or (for a directly opened run) a
// run directory whose parent is such a manifest directory.  This closes the
// "resolveAsset accepts any absolute path" hole without changing the project
// asset APIs.
function resultFilePathAllowed(path) {
  const resolved = resolve(path)
  const scope = resultDeletionScope()
  if (scope.outputRoot && realPathWithin(scope.outputRoot, resolved, true)) return true
  const directory = dirname(resolved)
  if (resultRunManifest(directory)) return true
  if (resultRunManifest(dirname(directory))) return true
  // A copied/exported run may no longer have a run-manifest but still carries
  // the engine's own product files.  Recognize that narrow shape.
  if (['faceteb.json', 'facetrt.json', 'scene_summary.json'].some((name) => existsSync(join(directory, name)))) return true
  return false
}

// /api/open is a shell-open primitive: keep it inside the project, its output
// tree, the shipped assets, or the default Stream Studio documents folder.
function userOpenPathAllowed(path) {
  const resolved = resolve(path)
  if (projectDir && realPathWithin(projectDir, resolved, true)) return true
  const scope = resultDeletionScope()
  if (scope.outputRoot && realPathWithin(scope.outputRoot, resolved, true)) return true
  if (realPathWithin(join(RESOURCE_ROOT, 'assets'), resolved, true)) return true
  return realPathWithin(join(homedir(), 'Documents', 'Stream Studio'), resolved, true)
}

// CSV 单元格：始终加双引号，内部双引号按 RFC 4180 转义为两个双引号。
function csvCell(value) {
  return `"${String(value ?? '').replaceAll('"', '""')}"`
}

// 统计 CSV 中的模式标签：2026-12-15 起改用统一协议的 solverLabel（RayTracing 等大小写与协议一致；
//   文件名仍取其小写 result_statistics_raytracing.csv，与引擎相同），不再手写映射表。
const statisticsModeLabel = (engineMode) => (isSceneSolver(engineMode) ? solverLabel(engineMode) : '')

// 模块：为刚导出的 TIFF 逐波段计算统计量，并写入同目录 result_statistics_<mode>.csv。
// 输入：values 为波段顺序（BSQ）排列的数组，下标 = band * width * height + pixel；
//       solar 含 solarZenith/solarAzimuth（度，可缺省）。非有限值（NaN/Inf）不计入统计。
// 输出：CSV 路径。每行：文件、模式、时间 T、VZA、VAA、SZA、SAA、波段号/名、count、
//       min、max、mean、stddev（总体标准差，除以 count）。
// 说明：均值与方差用 Welford 在线算法，避免大影像上的累加误差；
//       模式标签优先取 engineMode，否则由文件名推断（_f/_v 表示面元/体元，T= 开头表示时间序列）；
//       同名文件重新导出时替换其旧行，写临时文件后改名，避免留下半个 CSV。
function writeRasterStatistics(path, width, height, bands, values, bandNames = [], solar = {}, engineMode = '') {
  const name = basename(path)
  const isTimeSeries = name.startsWith('T=')
  // Atmosphere-corrected products end in _f_a / _v_a.
  // 无 engineMode 时的兜底：文件名以 _f / _v（或带大气校正的 _f_a / _v_a）结尾判断面元/体元。
  const geometry = /_(f|v)(?:_a)?\./i.exec(name)?.[1]?.toLowerCase()
  const mode = statisticsModeLabel(engineMode) || solverLabel(geometry === 'f' ? (isTimeSeries ? 'faceteb' : 'facetrt')
    : geometry === 'v' ? (isTimeSeries ? 'voxeleb' : 'voxelrt') : 'raytracing')
  const statisticsPath = join(dirname(path), `result_statistics_${mode.toLowerCase()}.csv`)
  // 无效太阳参数写成空单元格而非 NaN。
  const solarCell = (value) => Number.isFinite(value) ? value : ''
  const pixelCount = width * height
  const rows = []
  for (let band = 0; band < bands; band += 1) {
    let count = 0, mean = 0, moment = 0, minimum = Infinity, maximum = -Infinity
    const offset = band * pixelCount
    for (let pixel = 0; pixel < pixelCount; pixel += 1) {
      const value = Number(values[offset + pixel])
      if (!Number.isFinite(value)) continue
      count += 1
      const delta = value - mean
      mean += delta / count
      moment += delta * (value - mean)
      minimum = Math.min(minimum, value); maximum = Math.max(maximum, value)
    }
    rows.push([
      csvCell(name), mode, csvCell(filenameToken(name, 'T')), filenameToken(name, 'VZA'), filenameToken(name, 'VAA'),
      solarCell(solar.solarZenith), solarCell(solar.solarAzimuth),
      band, csvCell(bandNames[band] || `Band ${band + 1}`), count,
      count ? minimum : '', count ? maximum : '', count ? mean : '', count ? Math.sqrt(moment / count) : ''
    ].join(','))
  }
  // Re-exporting a TIFF replaces its band rows instead of duplicating the
  // same observation in the statistics table.
  // 表头不一致（旧格式或损坏）时丢弃旧内容重建，避免列错位。
  const header = 'file,mode,time,vza,vaa,sza,saa,band_index,band_name,count,min,max,mean,stddev'
  const prefix = csvCell(name) + ','
  const lines = existsSync(statisticsPath) ? readFileSync(statisticsPath, 'utf8').trimEnd().split(/\r?\n/) : []
  const existing = lines[0] === header ? lines.slice(1) : []
  try {
    writeFileSync(statisticsPath + '.tmp', header + '\n' +
      [...existing.filter(line => line && !line.startsWith(prefix)), ...rows].join('\n') + '\n', 'utf8')
    renameSyncRetry(statisticsPath + '.tmp', statisticsPath)
  } catch (error) {
    try { rmSync(statisticsPath + '.tmp', { force: true }) } catch {}
    throw error
  }
  return statisticsPath
}

// 模块：写多波段 float32 TIFF（经典 TIFF，小端，单条带，像素交错），并同时更新统计 CSV。
// 输入：values 为波段顺序（BSQ）数组 values[band * width * height + pixel]；
//       solar 若给出有限的天顶角/方位角（度）则写入 GDAL_METADATA 标签，供 GDAL/rasterio 读取。
// 输出：最终 TIFF 路径。非有限值统一写成 NaN。
// 步骤 1：校验尺寸与数据长度；步骤 2：规划 IFD 条目数与额外数据区（allocate 负责对齐）；
// 步骤 3：写文件头与 IFD；步骤 4：分块（64 KiB）把 BSQ 转为交错并写入 .partial；
// 步骤 5：完整写完后再改名发布，失败则删除临时文件；最后写统计 CSV。
// 限制：偏移为 32 位，文件不得超过 4 GiB。
function writeFloatTiff(path, width, height, bands, values, bandNames = [], solar = {}, mode = '') {
  if (![width, height, bands].every((value) => Number.isInteger(value) && value > 0)) throw new Error('TIFF 尺寸或波段数无效')
  const pixelCount = width * height
  if (!values || values.length < pixelCount * bands) throw new Error('TIFF 波段数据不完整')

  const hasSolar = Number.isFinite(solar.solarZenith) && Number.isFinite(solar.solarAzimuth)
  // IFD 条目数：基础 12 个；多波段多一个 ExtraSamples(338)；有太阳角时多一个 GDAL_METADATA。
  const entries = (bands > 1 ? 13 : 12) + (hasSolar ? 1 : 0)
  const ifdOffset = 8
  let dataOffset = ifdOffset + 2 + entries * 12 + 4
  const extraData = []
  // 按指定字节对齐分配 TIFF 附加数据偏移。
  const allocate = (buffer, alignment = 2) => {
    const padding = (alignment - dataOffset % alignment) % alignment
    if (padding) { extraData.push({ offset: dataOffset, buffer: Buffer.alloc(padding) }); dataOffset += padding }
    const offset = dataOffset
    extraData.push({ offset, buffer })
    dataOffset += buffer.length
    return offset
  }
  // SHORT 数组不超过 2 个时直接内联在条目的 4 字节值域里，否则写到额外数据区并返回偏移。
  const shortArrayValue = (items) => {
    if (items.length <= 2) return items.reduce((value, item, index) => value | ((item & 0xffff) << (index * 16)), 0) >>> 0
    const buffer = Buffer.alloc(items.length * 2)
    items.forEach((item, index) => buffer.writeUInt16LE(item, index * 2))
    return allocate(buffer)
  }
  // 每波段 32 位、SampleFormat=3（IEEE 浮点）；ExtraSamples 全 0（未指定），避免被当作 alpha 通道。
  const bits = Array(bands).fill(32)
  const sampleFormats = Array(bands).fill(3)
  const extraSamples = Array(Math.max(0, bands - 1)).fill(0)
  const bitsValue = shortArrayValue(bits)
  const sampleFormatsValue = shortArrayValue(sampleFormats)
  const extraSamplesValue = extraSamples.length ? shortArrayValue(extraSamples) : 0
  const names = Array.from({ length: bands }, (_, index) => String(bandNames[index] || 'Band ' + (index + 1)))
  // ImageDescription 里保存波段名列表，读取端（readTiff）据此恢复波段名。
  // TIFF ASCII 标签只是字节串；用 UTF-8 写入中文波段名（温度 [K] 等），否则
  // Buffer.from(..., 'ascii') 会把每个非 ASCII 字符截成低字节，热红外波段识别失效。
  const description = Buffer.from('stream-engine image bands: {' + names.join(', ') + '}\0', 'utf8')
  const descriptionOffset = allocate(description, 1)
  // GDAL_METADATA (tag 42112) is read by GDAL/rasterio as dataset metadata.
  const gdalMetadata = hasSolar ? Buffer.from('<GDALMetadata>' +
    `<Item name="STREAM_SOLAR_ZENITH_DEG">${solar.solarZenith}</Item>` +
    `<Item name="STREAM_SOLAR_AZIMUTH_DEG">${solar.solarAzimuth}</Item>` +
    '</GDALMetadata>\0', 'ascii') : null
  const gdalMetadataOffset = gdalMetadata ? allocate(gdalMetadata, 2) : 0
  // 影像数据起点按 4 字节对齐，便于按 float32 读取。
  const imagePadding = (4 - dataOffset % 4) % 4
  if (imagePadding) { extraData.push({ offset: dataOffset, buffer: Buffer.alloc(imagePadding) }); dataOffset += imagePadding }
  const imageOffset = dataOffset
  const imageBytes = pixelCount * bands * 4
  if (!Number.isSafeInteger(imageBytes) || imageOffset + imageBytes > 0xffffffff) throw new Error('TIFF 超过 4 GiB，请降低单幅影像分辨率或波段数')

  // 步骤 3：文件头（'II' 小端标记、魔数 42、IFD 偏移）+ IFD；条目必须按 tag 升序排列（TIFF 规范）。
  const header = Buffer.alloc(imageOffset)
  header.write('II', 0, 'ascii'); header.writeUInt16LE(42, 2); header.writeUInt32LE(ifdOffset, 4)
  header.writeUInt16LE(entries, ifdOffset)
  let entry = ifdOffset + 2
  // 写入一条小端 TIFF 目录项并推进游标。
  const writeEntry = (tag, type, count, value) => {
    header.writeUInt16LE(tag, entry); header.writeUInt16LE(type, entry + 2); header.writeUInt32LE(count, entry + 4); header.writeUInt32LE(value >>> 0, entry + 8)
    entry += 12
  }
  // 条目含义：256 宽、257 高、258 位深、259 压缩=1（无）、262 光度=1（BlackIsZero）、
  // 270 描述、273 条带偏移、277 每像素样本数、278 每条带行数（=整幅一条带）、
  // 279 条带字节数、284 平面配置=1（交错）、338 额外样本、339 样本格式、42112 GDAL 元数据。
  writeEntry(256, 4, 1, width); writeEntry(257, 4, 1, height)
  writeEntry(258, 3, bands, bitsValue); writeEntry(259, 3, 1, 1); writeEntry(262, 3, 1, 1)
  writeEntry(270, 2, description.length, descriptionOffset)
  writeEntry(273, 4, 1, imageOffset); writeEntry(277, 3, 1, bands); writeEntry(278, 4, 1, height)
  writeEntry(279, 4, 1, imageBytes); writeEntry(284, 3, 1, 1)
  if (bands > 1) writeEntry(338, 3, extraSamples.length, extraSamplesValue)
  writeEntry(339, 3, bands, sampleFormatsValue)
  if (gdalMetadata) writeEntry(42112, 2, gdalMetadata.length, gdalMetadataOffset)
  header.writeUInt32LE(0, entry)
  for (const part of extraData) part.buffer.copy(header, part.offset)
  // 步骤 4：BSQ → 像素交错：输出序号 k 对应 像素 k / bands、波段 k % bands，内存占用与影像大小无关。
  // No full-image interleaved Buffer or Buffer.concat copy. Publish only a
  // complete TIFF; bounded chunks keep memory independent of file size.
  const temporaryPath = path + '.partial'
  const fd = openSync(temporaryPath, 'w')
  let writeFailed = false
  try {
    // 处理短写，直到缓冲区全部写出。
    const writeAll = buffer => {
      let offset = 0
      while (offset < buffer.length) {
        const written = writeSync(fd, buffer, offset, buffer.length - offset)
        if (!written) throw new Error('TIFF 写入未完成')
        offset += written
      }
    }
    writeAll(header)
    const chunk = Buffer.allocUnsafe(Math.min(imageBytes, 64 * 1024))
    for (let first = 0; first < pixelCount * bands;) {
      const count = Math.min(chunk.length / 4, pixelCount * bands - first)
      for (let index = 0; index < count; index++) {
        const outputIndex = first + index
        const value = Number(values[(outputIndex % bands) * pixelCount + Math.floor(outputIndex / bands)])
        chunk.writeFloatLE(Number.isFinite(value) ? value : Number.NaN, index * 4)
      }
      writeAll(chunk.subarray(0, count * 4))
      first += count
    }
  } catch (error) {
    writeFailed = true
    throw error
  } finally {
    try { closeSync(fd) } catch {}
    if (writeFailed) { try { unlinkSync(temporaryPath) } catch {} }
  }
  // 步骤 5：用 realpath 规范化后再改名，避免目录为符号链接/联接点时 rename 出错；改名即发布（短暂占用时重试）。
  renameSyncRetry(realpathSync(temporaryPath), join(realpathSync(dirname(path)), basename(path)))
  // 统计表是附带产物：它写失败（例如运行中被 Excel 打开而锁住）不能让已发布的 TIFF 算作失败（健壮优先，2026-12-05）。
  try {
    writeRasterStatistics(path, width, height, bands, values, bandNames, solar, mode)
  } catch (error) {
    console.warn(`统计表未更新（TIFF 已写出）：${windowsPath(path)}：${error.message}`)
  }
  return path
}

// 作用：从结果文件名中取出 `KEY=值` 形式的字段（如 T、VZA、VAA、SZA、SAA、H），不区分大小写。
// 值到下一个分隔标记（_H= _T= _TIME= _SZA= _SAA= _VZA= _VAA=，或 _F/_V/_A 后缀）为止；
// 找不到字段时返回空串。
function filenameToken(stem, key) {
  const source = String(stem || '')
  const marker = String(key || '').toUpperCase() + '='
  const upper = source.toUpperCase()
  const start = upper.indexOf(marker)
  if (start < 0) return ''
  const value = source.slice(start + marker.length)
  const boundaries = ['_H=', '_T=', '_TIME=', '_SZA=', '_SAA=', '_VZA=', '_VAA=', '_F', '_V', '_A']
  let end = value.length
  for (const boundary of boundaries) {
    const index = value.toUpperCase().indexOf(boundary)
    if (index >= 0) end = Math.min(end, index)
  }
  return value.slice(0, end)
}

// 模块：把一对 ENVI 文件（.hdr + .img）转成标准命名的 float32 TIFF。
// 支持范围：data type = 4（float32）、小端、BSQ、header offset = 0；其余一律抛出带原因的错误。
// 步骤 1：解析头文件并校验尺寸、数据类型、交错方式与 .img 大小。
// 步骤 2：读入全部数据；波段名取自 band names。
// 步骤 3：由文件名里的 T/VZA/VAA/SZA/SAA 生成标准 TIFF 名（能量平衡模式用时间 + 观测角，
//         辐射模式用太阳角 + 观测角）；字段不全则沿用原文件名并补几何后缀。
// 步骤 4：写 TIFF；转换成功后删除 ENVI 原文件（.hdr + .img，内容已完整进入 TIFF，避免结果目录里同一影像有两份；
//         转换失败会在写 TIFF 之前抛错，原文件因此保留）。守卫条件列出的 eVoxelRT/eVoxelEB/eRaytracing 正是会产出
//         ENVI 的全部模式；面元模式（eFacetRT/eFacetEB）的结果是 JSON 经 writeRadiosityTiff 直接出 TIFF，
//         不会走本函数（见 /api/run 里 radiosityJsonPath 分支），并不是“面元模式刻意保留 ENVI”。
//         （git 历史只有初始快照，无更早的提交可追溯，以上依据来自调用关系。）
// Throws a descriptive Error when the ENVI pair cannot be converted; the caller
// (convertEnviResults) records it as a visible per-file failure.
function convertEnviToTiff(headerPath, mode) {
  const metadata = enviMetadata(readFileSync(headerPath, 'utf8'))
  const width = Number(metadata.samples), height = Number(metadata.lines), bands = Number(metadata.bands)
  const type = Number(metadata['data type'] || 4)
  const imagePath = headerPath.slice(0, -extname(headerPath).length) + '.img'
  if (![width, height, bands].every((value) => Number.isInteger(value) && value > 0)) throw new Error(`头文件尺寸无效（samples=${metadata.samples}, lines=${metadata.lines}, bands=${metadata.bands}）`)
  if (type !== 4) throw new Error(`不支持的数据类型 ${type}（只支持 4 = float32）`)
  if (!existsSync(imagePath)) throw new Error('缺少对应的 .img 数据文件')
  if (Number(metadata['byte order'] ?? 0) !== 0) throw new Error('只支持小端字节序（byte order = 0）')
  if (String(metadata.interleave || 'bsq').trim().toLowerCase() !== 'bsq') throw new Error(`只支持 BSQ 交错方式，实际为 ${metadata.interleave}`)
  if (Number(metadata['header offset'] || 0) !== 0) throw new Error('只支持 header offset = 0')
  // 步骤 2：分块读入 .img 并逐个 float32 解码进结果数组（不再先把整个 .img 读成 Buffer，峰值内存≈数据本身而不是 2 倍）。
  const imageBytes = statSync(imagePath).size
  const expected = width * height * bands * 4
  if (imageBytes < expected) throw new Error(`.img 数据不完整：${imageBytes} 字节，应为 ${expected} 字节`)
  const values = readFloat32LEFile(imagePath, width * height * bands)
  const names = String(metadata['band names'] || '').replace(/[{}]/g, '').split(',').map((value) => value.trim()).filter(Boolean)
  const stem = basename(headerPath, extname(headerPath))
  const julianTime = Number(filenameToken(stem, 'T'))
  const vza = filenameToken(stem, 'VZA')
  const vaa = filenameToken(stem, 'VAA')
  const sza = filenameToken(stem, 'SZA')
  const saa = filenameToken(stem, 'SAA')
  // 步骤 3：确定输出文件名（见函数头说明）。
  let standardName = ''
  if (isEnergyBalanceMode(mode) && Number.isFinite(julianTime) && vza !== '' && vaa !== '') {
    standardName = outputTiffName(mode, { julianTime, vza, vaa })
  } else if (!isEnergyBalanceMode(mode) && sza !== '' && saa !== '' && vza !== '' && vaa !== '') {
    standardName = outputTiffName(mode, { sza, saa, vza, vaa })
  }
  if (!standardName) {
    const suffix = outputGeometrySuffix(mode)
    standardName = stem.endsWith(suffix) ? stem + '.tif' : stem + suffix + '.tif'
  }
  const tiffPath = join(dirname(headerPath), standardName)
  writeFloatTiff(tiffPath, width, height, bands, values, names,
    sza !== '' && saa !== '' ? { solarZenith: Number(sza), solarAzimuth: Number(saa) } : {}, mode)
  if (mode === "eVoxelRT" || mode === "eVoxelEB" || mode === "eRaytracing") {
    unlinkSync(imagePath)
    unlinkSync(headerPath)
  }
  return tiffPath
}

// 模块：转换目录下所有符合当前模式的 ENVI 头文件。
// 筛选：能量平衡模式只转文件名带 T= 的头文件，辐射模式只转不带 T= 的，避免两类产物混淆。
// Returns { converted: [tiffPath…], failures: [{ file, reason }…] }.  Failures
// used to be filtered out silently, leaving a "completed" run without images.
function convertEnviResults(directory, mode) {
  const converted = [], failures = []
  if (!existsSync(directory) || !statSync(directory).isDirectory()) return { converted, failures }
  const energyBalance = isEnergyBalanceMode(mode)
  const headers = readdirSync(directory, { withFileTypes: true })
    .filter((entry) => entry.isFile() && extname(entry.name).toLowerCase() === '.hdr')
    .filter((entry) => {
      const stem = basename(entry.name, extname(entry.name))
      const hasTime = filenameToken(stem, 'T') !== ''
      return energyBalance ? hasTime : !hasTime
    })
  for (const entry of headers) {
    try { converted.push(convertEnviToTiff(join(directory, entry.name), mode)) }
    catch (error) { failures.push({ file: entry.name, reason: error.message }) }
  }
  return { converted, failures }
}

// 作用：从 TIFF 文件名解析观测条件，供前端结果列表显示。
// 输出：输出高度 H、模拟时间 T（或 TIME）、太阳天顶/方位角、观测天顶/方位角（均为文件名中的原文字符串，
//       度）及合成标签 observationLabel（各项以 “ · ” 连接）。
function tiffObservation(name) {
  const stem = basename(name, extname(name))
  const outputHeight = filenameToken(stem, 'H')
  const time = filenameToken(stem, 'T') || filenameToken(stem, 'TIME')
  const sza = filenameToken(stem, 'SZA')
  const saa = filenameToken(stem, 'SAA')
  const vza = filenameToken(stem, 'VZA')
  const vaa = filenameToken(stem, 'VAA')
  const parts = [
    outputHeight && 'H=' + outputHeight,
    time && 'T=' + time,
    sza && 'SZA=' + sza + '°',
    saa && 'SAA=' + saa + '°',
    vza && 'VZA=' + vza + '°',
    vaa && 'VAA=' + vaa + '°'
  ].filter(Boolean)
  return {
    outputHeight,
    simulationTime: time,
    solarZenith: sza,
    solarAzimuth: saa,
    viewZenith: vza,
    viewAzimuth: vaa,
    observationLabel: parts.join(' · ')
  }
}

// 作用：列出某输出目录下“属于结果”的所有目录：自身、其 process/ 子目录、以及 runs/<runId>（递归）。
// 约束：不跟随符号链接/联接点；与输入文件相交的目录排除；正在运行的输出目录跳过；
//       仅由子运行识别出的容器目录不贡献其顶层无关文件。
// Same scope as listResults: the directory, its process/ folder and every
// runs/<runId> beneath it (symbolic links and junctions are not followed).
function resultDirectories(directory, scope = resultDeletionScope()) {
  if (!resultDirectoryAllowed(directory, scope)) return []
  const processDirectory = join(directory, 'process')
  // A container recognized only by child runs must not donate its unrelated top-level files.
  const ownsResults = Boolean(resultRunManifest(directory)) || (scope.outputRoot && sameResolvedPath(scope.outputRoot, directory))
  const directories = ownsResults ? [directory] : []
  if (ownsResults && existsSync(processDirectory) && !lstatSync(processDirectory).isSymbolicLink()
      && statSync(processDirectory).isDirectory() && realPathWithin(directory, processDirectory)
      && !scope.inputs.some(path => realPathWithin(processDirectory, path))) directories.push(processDirectory)
  const runsDirectory = join(directory, 'runs')
  if (existsSync(runsDirectory) && !lstatSync(runsDirectory).isSymbolicLink() && statSync(runsDirectory).isDirectory()) {
    const activeRun = child?.sceneRun?.outputDir ? resolve(normalizeHostPath(child.sceneRun.outputDir)) : ''
    for (const entry of readdirSync(runsDirectory, { withFileTypes: true })) {
      if (!entry.isDirectory() || entry.isSymbolicLink()) continue
      const runDirectory = join(runsDirectory, entry.name)
      if (activeRun && sameResolvedPath(runDirectory, activeRun)) continue
      directories.push(...resultDirectories(runDirectory, scope))
    }
  }
  return directories
}

// 作用：求“可删除的结果产物”文件集合（运行清单 products 里列出且位于结果目录中的文件）。
// 安全策略（保守）：
//   1. 只接受清单中的相对路径，且必须在本运行目录内（realPathWithin）；
//   2. 从清单中的源输入、运行时输入、气象文件，及运行目录里的工程快照
//      （seproject.json、source-project.json 与旧版运行配置）
//      收集全部输入文件，产物若与输入重合则不删；
//   3. 找不到任何输入快照时，宁可整个运行都不删（inputs 置为 null）；
//   4. 快照读取/解析失败直接抛错，不能因为来源不明而授权删除。
function resultProductsForDeletion(directory, scope) {
  const products = new Set()
  const inputsByRun = new Map()
  for (const current of resultDirectories(directory, scope)) {
    const owner = resultRunManifest(current) ? current : dirname(current)
    const manifest = resultRunManifest(owner)
    const listed = manifest?.completed?.products || manifest?.products
    if (!Array.isArray(listed)) continue
    if (!inputsByRun.has(owner)) {
      const inputs = [...scope.inputs]
      for (const identity of [manifest.sourceInput, manifest.runtimeInput, manifest.meteorology, manifest.meteorology?.snapshot]) {
        if (identity?.path) inputs.push(resolve(normalizeHostPath(identity.path)))
      }
      const sourceBase = manifest.sourceInput?.path ? dirname(resolve(normalizeHostPath(manifest.sourceInput.path))) : owner
      const snapshots = [
        [join(owner, SEPROJECT_FILE), owner],
        [join(owner, 'input', SEPROJECT_FILE), join(owner, 'input')],
        [join(owner, 'source-project.json'), sourceBase],
        [join(owner, 'input', 'project.json'), join(owner, 'input')],
        [join(owner, 'run-config.json'), owner],
        [join(owner, 'scene-config.json'), owner]
      ]
      let inputSnapshotFound = false
      for (const [path, base] of snapshots) {
        if (!existsSync(path)) continue
        // Unreadable input provenance must never authorize a destructive operation.
        const document = JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, ''))
        // 收集非空输入依赖，忽略输出路径。
        const collect = (value, kind) => {
          if (kind !== 'output' && String(value || '').trim()) inputs.push(resolve(base, normalizeHostPath(value)))
          return value
        }
        if (isEngineProject(document)) {
          inputs.push(path)
          for (const section of Object.values(document.modes)) {
            if (section.configuration) mapSceneInputPaths(section.configuration, collect)
            else if (section.surface || section.inputs) mapStreamScenePaths({ ...section, surface: section.surface || section.inputs }, collect)
            else continue
            inputSnapshotFound = true
          }
        } else if (isUnifiedProject(document)) {
          const unified = normalizeUnified(document)
          mapSceneInputPaths(unifiedToSceneProject(unified).configuration, collect)
          if (unified.engines?.stream) mapStreamScenePaths(unified.engines.stream, collect)
          inputSnapshotFound = true
        } else if (document.configuration) {
          mapSceneInputPaths(document.configuration, collect)
          inputSnapshotFound = true
        } else if (document.surface || document.inputs) {
          mapStreamScenePaths({ ...document, surface: document.surface || document.inputs }, collect)
          inputSnapshotFound = true
        }
      }
      inputsByRun.set(owner, inputSnapshotFound ? inputs : null)
    }
    const inputs = inputsByRun.get(owner)
    if (!inputs) continue
    for (const name of listed) {
      if (typeof name !== 'string' || isAbsolute(normalizeHostPath(name))) continue
      const path = resolve(owner, normalizeHostPath(name))
      if (!sameResolvedPath(dirname(path), current) || !realPathWithin(owner, path)) continue
      if (!existsSync(path) || !lstatSync(path).isFile()) continue
      if (inputs.some(input => sameResolvedPath(path, input))) continue
      products.add(path)
    }
  }
  return products
}

// 作用：删除指定结果目录中的 TIFF 影像及 result_statistics*.csv 统计表。
// 安全：先用 resultDirectoryAllowed 校验目录，再只取 resultProductsForDeletion 认定的产物；
//       拒绝磁盘根目录。输出：{ directory, deleted: 删除文件数 }。
function deleteTiffResults(value) {
  const directory = resolveAsset(value)
  if (!existsSync(directory) || !statSync(directory).isDirectory()) throw new Error(`找不到模拟结果目录：` + directory)
  if (dirname(directory) === directory) throw new Error(`不能删除磁盘根目录中的结果`)
  const scope = resultDeletionScope()
  if (!resultDirectoryAllowed(directory, scope)) throw new Error(`只能删除不含工程输入的输出目录或带运行清单的结果目录：` + windowsPath(directory))
  const paths = [...resultProductsForDeletion(directory, scope)]
    .filter(path => ['.tif', '.tiff'].includes(extname(path).toLowerCase()) || /^result_statistics(?:_[a-z0-9-]+)?\.csv$/i.test(basename(path)))
  for (const path of paths) unlinkSync(path)
  return { directory: windowsPath(directory), deleted: paths.length }
}

// 判断 .json 是否为三维结果元数据：面元/体元辐射结果文件，或带 kind 的过程结果。
function isThreeDimensionalResultFile(path) {
  if (extname(path).toLowerCase() !== ".json") return false
  if (isRadiosityResultFile(path)) return true
  return processResultMetadata(path) != null
}

// 作用：删除三维结果（面元/体元 JSON 与过程结果元数据）及其引用的数据文件 dataFile。
// dataFile 只在与元数据同目录、且本身属于可删除产物时才一并删除。校验流程同 deleteTiffResults。
function deleteThreeDimensionalResults(value) {
  const directory = resolveAsset(value)
  if (!existsSync(directory) || !statSync(directory).isDirectory()) throw new Error("找不到模拟结果目录：" + directory)
  if (dirname(directory) === directory) throw new Error("不能删除磁盘根目录中的结果")
  const scope = resultDeletionScope()
  if (!resultDirectoryAllowed(directory, scope)) throw new Error("只能删除不含工程输入的输出目录或带运行清单的结果目录：" + windowsPath(directory))
  const products = resultProductsForDeletion(directory, scope)
  const metadataPaths = [...products].filter(isThreeDimensionalResultFile)
  const paths = [...metadataPaths]
  // 二进制面元结果：旁路 .bin 随 JSON 一并删除（同样要求属于可删除产物）。
  const addSidecars = (jsonPath) => {
    for (const sidecar of facetSidecarFiles(jsonPath)) if (products.has(sidecar) && !paths.includes(sidecar)) paths.push(sidecar)
  }
  for (const metadataPath of metadataPaths) addSidecars(metadataPath)
  for (const metadataPath of metadataPaths) {
    const metadata = processResultMetadata(metadataPath)
    if (!metadata?.dataFile) continue
    const dataPath = resolve(dirname(metadataPath), String(metadata.dataFile))
    if (dirname(dataPath) === dirname(metadataPath) && products.has(dataPath)) {
      if (!paths.includes(dataPath)) paths.push(dataPath)
      if (extname(dataPath).toLowerCase() === '.json') addSidecars(dataPath)
    }
  }
  // 2026-12-15：LiDAR / 毫米波点云产物（仅限运行清单登记、已通过输入保护的 products）随三维结果一并删除。
  const prefixesByDirectory = new Map()
  for (const path of products) {
    const owner = dirname(path)
    if (!prefixesByDirectory.has(owner)) prefixesByDirectory.set(owner, pointCloudPrefixes(owner))
    if (isPointCloudProductName(path, prefixesByDirectory.get(owner)) && !paths.includes(path)) paths.push(path)
  }
  for (const path of paths) unlinkSync(path)
  return { directory: windowsPath(directory), deleted: paths.length }
}

// 作用：取得某结果文件生成时的观测设置（用于历史结果作图）。
// 优先级：run-manifest.json 的 requested.observation → input/project.json 或 source-project.json 快照
//       （由光源方位角、传感器投影推出 planeAzimuth/principalPlane/hemisphere）→ 空对象。
// 透视投影（perspective/central/center）下不使用主平面与半球设置。
// Historical plots use the run's frozen settings, never the currently open
// project. Older isolated runs already contain the required project snapshot.
function resultObservationContext(resultPath) {
  const directory = dirname(resultPath)
  try {
    const manifest = JSON.parse(readFileSync(join(directory, 'run-manifest.json'), 'utf8'))
    if (manifest.requested?.observation) return manifest.requested.observation
  } catch {}
  for (const snapshot of [join(directory, 'input', 'project.json'), join(directory, 'source-project.json')]) {
    try {
      const { configuration } = JSON.parse(readFileSync(snapshot, 'utf8'))
      const { light = {}, sensor = {} } = configuration || {}
      if (light.azimuth == null || !Number.isFinite(Number(light.azimuth))) continue
      const perspective = ['perspective', 'central', 'center'].includes(String(sensor.projection))
      return {
        planeAzimuth: Number(light.azimuth),
        principalPlane: !perspective && Boolean(sensor.principalPlane),
        hemisphere: !perspective && Boolean(sensor.hemisphere),
        projection: sensor.projection
      }
    } catch {}
  }
  return {}
}

// 模块：列出结果目录中前端可展示的文件。输入：结果目录；输出：{ directory, files[] }。
// 步骤 1：收集本目录与 process/ 下的 .tif/.tiff/.json/.csv，读取运行清单（run-manifest.json）；
//         没有 runId 的旧版 FacetEB 运行改读 faceteb_run.json 的产物清单做过滤。
// 步骤 2：逐文件分类 kind：tiff / text（统计 CSV）/ facet（面元结果 JSON）/ process（过程结果）/ file，
//         并生成显示名、观测条件（tiffObservation）、过程模型等；kind 为 file 的丢弃。
// 步骤 3：若存在面元过程时间序列，则不再单独列出共享的 faceteb.json（避免重复的“最终时刻”）。
// 步骤 4：递归汇总 runs/<runId> 下的结果，合并后按修改时间降序返回，路径转成 Windows 形式。
function listResults(value) {
  const directory = resolveAsset(value)
  if (!existsSync(directory) || !statSync(directory).isDirectory()) throw new Error('找不到模拟结果目录：' + directory)
  const processDirectory = join(directory, 'process')
  const directories = [directory, ...(existsSync(processDirectory) && statSync(processDirectory).isDirectory() ? [processDirectory] : [])]
  let runMetadata = {}
  try { runMetadata = JSON.parse(readFileSync(join(directory, 'run-manifest.json'), 'utf8')) } catch {}
  let nativeFiles = null
  if (!runMetadata.runId) {
    try {
      const native = JSON.parse(readFileSync(join(directory, 'faceteb_run.json'), 'utf8'))
      nativeFiles = new Set(native.products)
      runMetadata.status = native.status
    } catch {}
  }
  // 步骤 2：逐文件分类并生成列表条目。
  // 2026-12-15：LiDAR / 毫米波点云产物（.las、_waveforms.bin、_summary.json、_points.csv、_footprints.csv、
  //   _ra_fNNN.tif）暂不在界面展示，按前缀过滤；文件仍登记在 run-manifest 中，可随三维结果删除。
  const pointCloudNames = pointCloudPrefixes(directory)
  const files = directories.flatMap((currentDirectory) => readdirSync(currentDirectory, { withFileTypes: true })
    .filter((entry) => entry.isFile())
    .filter((entry) => ['.tif', '.tiff', '.json', '.csv'].includes(extname(entry.name).toLowerCase()))
    .filter((entry) => !isPointCloudProductName(entry.name, pointCloudNames))
    .filter((entry) => !nativeFiles || nativeFiles.has(relative(directory, join(currentDirectory, entry.name)).replaceAll('\\', '/')))
    .map((entry) => {
      const path = join(currentDirectory, entry.name)
      const info = statSync(path)
      const extension = extname(entry.name).toLowerCase()
      let kind = ['.tif', '.tiff'].includes(extension) ? 'tiff' : extension === '.csv' ? 'text' : extension === '.json' && isRadiosityResultFile(path) ? 'facet' : 'file'
      let process = {}
      if (extension === '.json') {
        process = processResultMetadata(path) || {}
        // 审计结果仅列出仍可读取的过程记录，避免引用已清理的几何或数据文件。
        if (process.kind && (runMetadata.status !== 'audit_mismatch' ||
          processResultDependencies(path, process).every(dependency =>
            pathWithin(directory, dependency) && statSync(dependency, { throwIfNoEntry: false })?.isFile()))) kind = 'process'
      }
      const observation = kind === 'tiff' ? tiffObservation(entry.name) : {}
      const resultType = kind === 'tiff' && /^fluid_wind_/i.test(entry.name) ? 'wind' : ''
      const inferredProcessModel = process.processType === 'fluid'
        ? 'voxelfluid'
        : process.processType === 'radiation'
          ? (process.geometry === 'voxel' ? 'voxelrt' : 'facetrt')
          : (process.geometry === 'voxel' ? 'voxeleb' : 'faceteb')
      // 兼容旧结果：旧流体过程曾错误写作 voxeleb，列表中仍按流体过程命名。
      const processModel = String(process.processType === 'fluid'
        ? inferredProcessModel : (process.model || inferredProcessModel)).toLowerCase()
      const processModelLabels = {
        facetrt: '面元辐射传输', voxelrt: '体元辐射传输',
        faceteb: '面元能量平衡', voxeleb: '体元能量平衡',
        voxelfluid: '体元流体力学'
      }
      const facetModelLabel = basename(path).toLowerCase().includes('faceteb')
        ? '面元能量平衡' : '面元辐射传输'
      const displayName = kind === 'text' && /^result_statistics(?:_[a-z0-9-]+)?\.csv$/i.test(entry.name)
        ? '统计结果 · ' + entry.name
        : kind === 'facet'
        ? facetModelLabel + ' · ' + (facetModelLabel.includes('能量平衡') ? '最终时刻' : '静态')
        : kind === 'process'
          ? (process.processType === 'photovoltaic' ? '光伏热电耦合' : process.processType === 'par' ? '面元 PAR 光子通量' : (processModelLabels[processModel] || processModel)) + ' · ' + String(process.time || '静态')
          : entry.name
      return { name: displayName, path, size: kind === 'facet' ? facetResultBytes(path) : info.size, modifiedAt: info.mtime.toISOString(), kind, resultType, ...observation, processTime: process.time, processType: process.processType, processModel, node: process.node,
        runId: runMetadata.runId || '', runStatus: runMetadata.status || '', converged: process.converged }
    }))
    .filter((entry) => entry.kind !== 'file')
    .sort((a, b) => b.modifiedAt.localeCompare(a.modifiedAt))
  // 步骤 3：判断是否存在面元过程时间序列。
  const hasFacetTimeSeries = files.some((entry) =>
    entry.kind === 'process' && ['facetrt', 'faceteb'].includes(entry.processModel) && entry.processTime)
  // faceteb.json is the shared full-resolution geometry and final-state
  // backing store for all per-time FacetRT/FacetEB process files. When the
  // time series exists, listing it as another "final time" is redundant.
  const latestFacet = files.find((entry) => entry.kind === 'facet' && !(
    hasFacetTimeSeries && basename(entry.path).toLowerCase() === 'faceteb.json'))
  const runsDirectory = join(directory, 'runs')
  // 步骤 4：递归列出 runs/<runId>（不跟随符号链接）。
  const nested = existsSync(runsDirectory) ? readdirSync(runsDirectory, { withFileTypes: true })
    .filter(entry => entry.isDirectory() && !entry.isSymbolicLink())
    .flatMap(entry => listResults(join(runsDirectory, entry.name)).files) : []
  return {
    directory: windowsPath(directory),
    files: [
      ...files.filter((entry) => entry.kind === 'tiff'),
      ...files.filter((entry) => entry.kind === 'text'),
      ...files.filter((entry) => entry.kind === 'process'),
      ...nested,
      ...(latestFacet ? [latestFacet] : [])
    ].sort((a, b) => b.modifiedAt.localeCompare(a.modifiedAt))
      .map((entry) => ({ ...entry, path: windowsPath(entry.path) }))
  }
}

// 作用：解析 ENVI .hdr 的 `key = value` 行，键转小写，值去首尾空白。
// 说明：多行花括号块（如 band names = {\n a,\n b}）只取 `=` 所在行的内容；`key={a,b}`（`=` 后无空白、值以 { 开头）
//       与 `key = {a,b}` 一样会匹配。旧正则把 `=` 后紧跟的 { 排除在值首字符之外，导致无空白写法被漏掉。
function enviMetadata(content) {
  const result = {}
  for (const match of content.matchAll(/^[ \t]*([^=\r\n]+?)[ \t]*=[ \t]*([^\r\n]+)/gm)) result[match[1].trim().toLowerCase()] = match[2].trim()
  return result
}

// 作用：按 ENVI data type 读取一个样本：1=uint8、2=int16、3=int32、4=float32、5=float64、
// 12=uint16、13=uint32；其他类型抛错。
function enviValue(buffer, offset, type, littleEndian) {
  if (type === 1) return buffer.readUInt8(offset)
  if (type === 2) return littleEndian ? buffer.readInt16LE(offset) : buffer.readInt16BE(offset)
  if (type === 3) return littleEndian ? buffer.readInt32LE(offset) : buffer.readInt32BE(offset)
  if (type === 4) return littleEndian ? buffer.readFloatLE(offset) : buffer.readFloatBE(offset)
  if (type === 5) return littleEndian ? buffer.readDoubleLE(offset) : buffer.readDoubleBE(offset)
  if (type === 12) return littleEndian ? buffer.readUInt16LE(offset) : buffer.readUInt16BE(offset)
  if (type === 13) return littleEndian ? buffer.readUInt32LE(offset) : buffer.readUInt32BE(offset)
  throw new Error(`暂不支持 ENVI data type ${type}`)
}

// ENVI data type → 每样本字节数；未知类型返回 0。
function enviTypeSize(type) {
  return ({ 1: 1, 2: 2, 3: 4, 4: 4, 5: 8, 12: 2, 13: 4 })[type] || 0
}

// 2026-12-15：TIFF 字段类型表与 IFD 解析移到 server/tiff-ifd.mjs（与 rasters.mjs readTiffHeader 共用，含 BigTIFF）。

// 模块：TIFF LZW 解压（MSB 优先位序，码长 9–12 位，256 = Clear，257 = EOI）。
// 输入：压缩条带/分块字节；输出：解压后的 Buffer。字典无效时抛错。
function unpackTiffLzw(source, maximumOutputLength = Infinity) {
  let bitOffset = 0
  let codeSize = 9
  let nextCode = 258
  let previous = null
  const dictionary = []
  const output = []
  // 写出解码片段前验证累计长度不越界。
  const append = (entry) => {
    if (output.length + entry.length > maximumOutputLength) throw new Error('TIFF LZW 解压结果超过分块上限')
    for (const value of entry) output.push(value)
  }
  // 按当前码宽读下一个 LZW 码，剩余位不足则返回空。
  const readCode = () => {
    if (bitOffset + codeSize > source.length * 8) return null
    let code = 0
    for (let bit = 0; bit < codeSize; bit += 1) code = (code << 1) | ((source[Math.floor((bitOffset + bit) / 8)] >> (7 - ((bitOffset + bit) % 8))) & 1)
    bitOffset += codeSize
    return code
  }
  // 清空 LZW 字典并恢复初始码宽和编号。
  const reset = () => { codeSize = 9; nextCode = 258; previous = null; dictionary.length = 0 }
  while (true) {
    const code = readCode()
    if (code == null || code === 257) break
    if (code === 256) { reset(); continue }
    let entry
    if (code < 256) entry = [code]
    else if (code < nextCode && dictionary[code]) entry = dictionary[code]
    else if (code === nextCode && previous) entry = previous.concat(previous[0])
    else throw new Error('TIFF LZW 字典无效')
    append(entry)
    if (previous) {
      dictionary[nextCode] = previous.concat(entry[0])
      nextCode += 1
      // TIFF LZW switches code width one code early (unlike GIF).
      if (nextCode + 1 >= (1 << codeSize) && codeSize < 12) codeSize += 1
    }
    previous = entry
  }
  return Buffer.from(output)
}

// 模块：还原 TIFF predictor（解压后原地修改 decoded）。
// 参数：rowSamples = 每行样本数（含各波段）；stride = 每像素样本数（波段数）；format=3 表示浮点。
// predictor 2：水平差分，对整型样本按 stride 向前累加（8/16/32 位，模 2^bits）。
// predictor 3：浮点预测器（TIFF Technical Note 3）：先按字节做 stride 差分累加，
// 再把每行“按字节平面（高位在前）”存放的数据重排回逐样本字节顺序。
function undoTiffPredictor(decoded, { predictor, bits, format, rowSamples, stride, littleEndian }) {
  const sampleBytes = bits / 8
  const rowBytes = rowSamples * sampleBytes
  const rows = Math.floor(decoded.length / rowBytes)
  if (predictor === 2) {
    if (format === 3 || ![8, 16, 32].includes(bits)) throw new Error(`TIFF predictor 2 不支持 ${bits} 位${format === 3 ? '浮点' : ''}样本`)
    for (let row = 0; row < rows; row += 1) {
      const rowStart = row * rowBytes
      for (let index = stride; index < rowSamples; index += 1) {
        const offset = rowStart + index * sampleBytes
        const previous = offset - stride * sampleBytes
        if (bits === 8) decoded[offset] = (decoded[offset] + decoded[previous]) & 0xff
        else if (bits === 16) {
          const sum = ((littleEndian ? decoded.readUInt16LE(offset) : decoded.readUInt16BE(offset))
            + (littleEndian ? decoded.readUInt16LE(previous) : decoded.readUInt16BE(previous))) & 0xffff
          if (littleEndian) decoded.writeUInt16LE(sum, offset); else decoded.writeUInt16BE(sum, offset)
        } else {
          const sum = ((littleEndian ? decoded.readUInt32LE(offset) : decoded.readUInt32BE(offset))
            + (littleEndian ? decoded.readUInt32LE(previous) : decoded.readUInt32BE(previous))) >>> 0
          if (littleEndian) decoded.writeUInt32LE(sum, offset); else decoded.writeUInt32BE(sum, offset)
        }
      }
    }
    return decoded
  }
  if (predictor === 3) {
    // TIFF Technical Note 3: bytes are differenced with the pixel stride, and
    // each row stores its samples as byte planes, most significant first.
    if (format !== 3 || ![32, 64].includes(bits)) throw new Error(`TIFF predictor 3 仅适用于 32/64 位浮点样本`)
    const plane = Buffer.alloc(rowBytes)
    for (let row = 0; row < rows; row += 1) {
      const rowStart = row * rowBytes
      for (let offset = rowStart + stride; offset < rowStart + rowBytes; offset += 1) decoded[offset] = (decoded[offset] + decoded[offset - stride]) & 0xff
      decoded.copy(plane, 0, rowStart, rowStart + rowBytes)
      for (let sample = 0; sample < rowSamples; sample += 1) {
        for (let byte = 0; byte < sampleBytes; byte += 1) {
          const significance = littleEndian ? sampleBytes - 1 - byte : byte
          decoded[rowStart + sample * sampleBytes + byte] = plane[significance * rowSamples + sample]
        }
      }
    }
    return decoded
  }
  throw new Error(`暂不支持 TIFF predictor ${predictor}`)
}

// 作用：取有效样本的 2%–98% 分位数作为显示拉伸范围（线性插值分位数）。
// 说明：会对 samples 的前 count 项原地排序（调用方的缓冲区被重排）；
//       无有效样本或范围退化（max <= min）时返回给定的后备范围。
function twoPercentStretch(samples, count, fallbackMinimum, fallbackMaximum) {
  if (count < 1) return { minimum: fallbackMinimum, maximum: fallbackMaximum }
  const sorted = samples.subarray(0, count)
  sorted.sort()
  // 在相邻有序样本间插值求分位数。
  const percentile = (fraction) => {
    const position = (count - 1) * fraction
    const lower = Math.floor(position)
    const upper = Math.ceil(position)
    if (lower === upper) return sorted[lower]
    const weight = position - lower
    return sorted[lower] * (1 - weight) + sorted[upper] * weight
  }
  const minimum = percentile(.02)
  const maximum = percentile(.98)
  return Number.isFinite(minimum) && Number.isFinite(maximum) && maximum > minimum
    ? { minimum, maximum }
    : { minimum: fallbackMinimum, maximum: fallbackMaximum }
}

// 作用：热红外（温度）影像的显示拉伸：有限场景地平线附近常出现“无效 0 值 / 地表温度 /
// 较暖且很窄的天空温度平台”三群数据，直接用 2–98% 分位会把地表结构压到少数灰阶。
// 做法：零值占比 ≥ 1% 且有效样本 ≥ 64 时，在排序后 30%–92% 位置内找最大相邻间隙作为
// 地表/天空分界；间隙须 ≥ max(2, 0.12 × P10–P90 范围)（单位与样本一致，此处不换算温标），
// 否则退回普通分位拉伸（mode: 'percentile'）。
// 输出：{ minimum, maximum, mode, excludedMinimum?, excludedCeiling? }；
//       thermal-surface 模式只对地表群拉伸，天空群范围由 excluded* 给出供叠加显示。
// 原始数值范围不受影响，只改变显示灰阶。
function thermalSurfaceStretch(samples, count, zeroCount, totalCount, fallbackMinimum, fallbackMaximum) {
  const ordinary = twoPercentStretch(samples, count, fallbackMinimum, fallbackMaximum)
  if (count < 64 || zeroCount / Math.max(1, totalCount) < .01) return { ...ordinary, mode: 'percentile' }

  // A finite-scene horizon commonly contains three populations: invalid zero,
  // surface temperature and a narrow, warmer sky-temperature plateau. Locate
  // the strong surface/sky gap so surface structure is not compressed into a
  // few grey levels. The raw range and high-temperature overlay stay intact.
  const sorted = samples.subarray(0, count)
  sorted.sort()
  const first = Math.floor(count * .30)
  const last = Math.min(count - 2, Math.floor(count * .92))
  let split = -1
  let largestGap = 0
  for (let index = first; index <= last; index += 1) {
    const gap = sorted[index + 1] - sorted[index]
    if (gap > largestGap) { largestGap = gap; split = index }
  }
  const centralRange = sorted[Math.floor((count - 1) * .90)] - sorted[Math.floor((count - 1) * .10)]
  if (split < 0 || largestGap < Math.max(2, centralRange * .12)) {
    return { ...ordinary, mode: 'percentile' }
  }
  const surfaceCount = split + 1
  const upperCount = count - surfaceCount
  const detail = twoPercentStretch(sorted, surfaceCount, sorted[0], sorted[split])
  const upper98 = sorted[surfaceCount + Math.floor(Math.max(0, upperCount - 1) * .98)]
  return {
    ...detail,
    mode: 'thermal-surface',
    excludedMinimum: sorted[surfaceCount],
    excludedCeiling: upper98
  }
}

// 作用：把数值线性映射到 0–255 灰阶（inverted 时反相）；非有限值为 0，范围退化时取中灰。
function stretchedByte(value, minimum, maximum, inverted = false) {
  if (!Number.isFinite(value)) return 0
  const range = maximum - minimum
  const normalized = range > 0 ? (value - minimum) / range : .5
  const displayed = inverted ? 1 - normalized : normalized
  return Math.max(0, Math.min(255, Math.round(displayed * 255)))
}

// 模块：读盘缓存。以文件状态（fileStamp）为键放入 resultCache；读文件前后状态不一致
// （读的过程中被改写）或缓存拒绝时，该次结果不入缓存（key 置空），保证不会缓存到过期内容。
// 同一结果文件的多个波段（彩色合成连读三次）、变化分析与重复打开共用一次读盘和分块解码。
function cachedResultSource(path) {
  const before = fileStamp(path)
  const key = before ? 'source:' + before.key : ''
  const cached = key ? resultCache.get(key) : undefined
  if (cached) return cached
  const source = { key, data: readFileSync(path), chunks: new Map(), decodedBytes: 0 }
  const after = fileStamp(path)
  if (!before || after?.key !== before.key || !resultCache.set(key, source, source.data.length, [before])) source.key = ''
  return source
}

// 2026-12-15：TIFF 按需读取的缓存条目：只缓存解析好的 IFD（directory）与已解码的“分块 × 波段”数值，
//   不再把整个文件 readFileSync 进内存（数 GB 的高光谱影像会 OOM）。以 fileStamp 为键，文件改写后自动失效。
function cachedTiffSource(path) {
  const before = fileStamp(path)
  const key = before ? 'tiff:' + before.key : ''
  const cached = key ? resultCache.get(key) : undefined
  if (cached) return cached
  const source = { key, size: before?.size ?? -1, mtimeMs: before?.mtimeMs ?? -1, directory: null, chunks: new Map(), bytes: 4096 }
  if (!before || !resultCache.set(key, source, source.bytes, [before])) source.key = ''
  return source
}

// 2026-12-15：TIFF 解码器（readTiff 与 readTiffBands 共用，只此一份解码实现）。
// 输入：path；输出：几何/波段/地理参数与 valueAt(x, y, band)（输出坐标，已按 Orientation 换算并屏蔽 NoData）、
//   preloadBands(bands)（像元交错文件一次解压同时抽取多个波段）、close()（关闭文件句柄，调用方必须调用）。
// 支持：经典 TIFF 与 BigTIFF（IFD 由 server/tiff-ifd.mjs 解析）、条带或瓦片、压缩 1/5(LZW)/8/32946(Deflate)/32773(PackBits)、
//       predictor 2/3、planar 1/2（像元交错与按波段存储）、位深 1/8/16/32/64、Orientation 1–8。
// 内存：按需读取所需条带/瓦片（openSync + readSync）；像元交错（PlanarConfiguration=1）的分块解压后立即只抽取
//   所需波段的数值缓存，整块缓冲随即释放，避免 512 波段影像取 1 个波段时缓存全部波段。
function openTiffDecoder(path) {
  let cachedSource = cachedTiffSource(path)
  const reader = openFileReader(path)
  try {
    // 打开文件与取文件身份之间文件被改写：本次不用缓存。
    if (reader.size !== cachedSource.size || reader.mtimeMs !== cachedSource.mtimeMs) {
      cachedSource = { key: '', size: reader.size, mtimeMs: reader.mtimeMs, directory: null, chunks: new Map(), bytes: 4096 }
    }
    // 把新增的解码内存计入源文件缓存预算。
    const account = (bytes) => {
      cachedSource.bytes += bytes
      if (cachedSource.key) resultCache.resize(cachedSource.key, cachedSource.bytes)
    }
    if (!cachedSource.directory) {
      cachedSource.directory = readTiffDirectory(reader)
      let entries = 0
      for (const value of cachedSource.directory.tags.values()) entries += typeof value === 'string' ? value.length / 8 : value.length
      account(Math.ceil(entries * 16))
    }
    const { littleEndian, tags } = cachedSource.directory
    // 步骤 2：按 TIFF/GeoTIFF 标签取参数，缺省值遵循规范（压缩 1、光度 1、每像素样本 1 等）。
    //   273/279 条带偏移与字节数，322–325 瓦片，274 Orientation，317 Predictor，
    //   33550 ModelPixelScale，33922 ModelTiepoint，34735/34737 GeoKey 目录与 ASCII，42113 GDAL_NODATA。
    const tagValue = (tag, fallback) => tags.has(tag) ? tags.get(tag) : fallback
    const width = Number(tagValue(256, [0])[0])
    const height = Number(tagValue(257, [0])[0])
    const bitsPerSample = tagValue(258, [8]).map(Number)
    const compression = Number(tagValue(259, [1])[0])
    const photometric = Number(tagValue(262, [1])[0])
    const samples = Math.max(1, Number(tagValue(277, [1])[0]))
    const planar = Number(tagValue(284, [1])[0])
    const sampleFormats = tagValue(339, [1]).map(Number)
    const orientation = Number(tagValue(274, [1])[0])
    const predictor = Number(tagValue(317, [1])[0])
    const noDataText = String(tagValue(42113, '') || '').trim()
    const noData = noDataText && Number.isFinite(Number(noDataText)) ? Number(noDataText) : null
    // FIX(2026-11-24 S11): a float32 raster stores the nodata value as float32; the tag text (e.g. -3.4028235e+38) is a double that
    // is not the same number as the float32 pixel value, so compare through Math.fround or the fill value would not be masked.
    const noDataCompare = noData != null && Number(bitsPerSample[0]) === 32 && Number(sampleFormats[0]) === 3 ? Math.fround(noData) : noData
    const pixelScale = tagValue(33550, []).map(Number)
    const tiePoint = tagValue(33922, []).map(Number)
    const geoKeys = tagValue(34735, []).map(Number)
    const geoAscii = String(tagValue(34737, '') || '').replace(/\|+$/, '').trim()
    // GeoKeyDirectory 每 4 个 short 为一项 [键, 位置, 个数, 值]；只取位置为 0（值内联）的项。
    const geoKey = (key) => {
      for (let index = 4; index + 3 < geoKeys.length; index += 4) {
        if (geoKeys[index] === key && geoKeys[index + 1] === 0) return geoKeys[index + 3]
      }
      return null
    }
    const modelType = geoKey(1024)
    const projectedCode = geoKey(3072)
    const linearUnit = geoKey(3076)
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) throw new Error('TIFF 缺少有效的宽度或高度')
    if (![1, 2].includes(planar)) throw new Error(`暂不支持 TIFF planar configuration ${planar}`)
    if (![1, 5, 8, 32773, 32946].includes(compression)) throw new Error(`暂不支持 TIFF compression ${compression}`)
    // 瓦片与条带统一成“分块”处理：条带宽度 = 影像宽度，高度取 RowsPerStrip。
    const tiled = tags.has(322) && tags.has(323) && tags.has(324) && tags.has(325)
    const tileWidth = tiled ? Number(tagValue(322, [width])[0]) : width
    const tileHeight = tiled ? Number(tagValue(323, [height])[0]) : Math.min(height, Number(tagValue(278, [height])[0]))
    const offsets = (tiled ? tagValue(324, []) : tagValue(273, [])).map(Number)
    const byteCounts = (tiled ? tagValue(325, []) : tagValue(279, [])).map(Number)
    if (!offsets.length || offsets.length !== byteCounts.length) throw new Error('TIFF 缺少有效的图像数据分块')
    if (!Number.isInteger(tileWidth) || tileWidth < 1 || !Number.isInteger(tileHeight) || tileHeight < 1) {
      throw new Error(`TIFF 分块尺寸无效：${tileWidth} × ${tileHeight}`)
    }
    if (!Number.isInteger(samples) || samples < 1 || samples > 1024) throw new Error(`TIFF 每像素样本数无效：${samples}`)
    if (!bitsPerSample.length || !bitsPerSample.every((bits) => Number.isInteger(bits) && bits > 0)) throw new Error('TIFF 缺少有效的 bits per sample')
    if (!bitsPerSample.every((bits) => [1, 8, 16, 32, 64].includes(bits))) throw new Error(`暂不支持 TIFF bits per sample ${bitsPerSample.join(',')}`)
    if (!sampleFormats.every((format) => [1, 2, 3].includes(format))) throw new Error(`暂不支持 TIFF sample format ${sampleFormats.join(',')}`)

    // 步骤 3：分块几何。planar=2（每波段独立平面）时，分块序号 = 波段号 × 每平面分块数 + 平面内序号。
    const chunksPerRow = tiled ? Math.ceil(width / tileWidth) : 1
    const chunksPerColumn = Math.ceil(height / tileHeight)
    const chunksPerPlane = chunksPerRow * chunksPerColumn
    const bytesPerSample = Math.max(1, Math.ceil(Math.max(...bitsPerSample) / 8))
    const pixelSamples = planar === 2 ? 1 : samples
    const chunkWidth = tiled ? tileWidth : width
    const chunkPixels = chunkWidth * tileHeight
    const maxChunkBytes = Math.trunc(chunkPixels * pixelSamples * bytesPerSample)
    const decodedChunks = cachedSource.chunks
    // 读出并解压一个分块（返回临时缓冲，不缓存）：按压缩方式解压（Deflate/LZW/PackBits 限制最大输出长度防止解压炸弹），
    // 再还原 predictor。
    const decodeChunk = (index) => {
      if (!Number.isInteger(offsets[index]) || !Number.isInteger(byteCounts[index]) || offsets[index] < 0 || byteCounts[index] < 0 || offsets[index] + byteCounts[index] > reader.size) throw new Error('TIFF 图像数据分块越界')
      const source = reader.read(offsets[index], byteCounts[index])
      let decoded = source
      if (compression === 5) decoded = unpackTiffLzw(source, Number.isSafeInteger(maxChunkBytes) && maxChunkBytes > 0 ? maxChunkBytes : Infinity)
      if (compression === 8 || compression === 32946) decoded = Number.isSafeInteger(maxChunkBytes) && maxChunkBytes > 0 ? inflateSync(source, { maxOutputLength: maxChunkBytes }) : inflateSync(source)
      if (compression === 32773) {
        const output = []
        const limit = Number.isSafeInteger(maxChunkBytes) && maxChunkBytes > 0 ? maxChunkBytes : Infinity
        for (let offset = 0; offset < source.length;) {
          const control = source[offset++]
          if (control <= 127) for (let count = 0; count < control + 1 && offset < source.length; count += 1) output.push(source[offset++])
          else if (control >= 129 && offset < source.length) { const value = source[offset++]; for (let count = 0; count < 257 - control; count += 1) output.push(value) }
          if (output.length > limit) throw new Error('TIFF PackBits 解压结果超过分块上限')
        }
        decoded = Buffer.from(output)
      }
      if (predictor !== 1) {
        const chunkBand = planar === 2 ? Math.floor(index / chunksPerPlane) : 0
        const bits = Number(bitsPerSample[chunkBand] ?? bitsPerSample[0])
        const format = Number(sampleFormats[chunkBand] ?? sampleFormats[0] ?? 1)
        if (planar !== 2 && bitsPerSample.some((value) => value !== bits)) throw new Error('TIFF predictor 要求各波段位深一致')
        decoded = undoTiffPredictor(decoded, {
          predictor, bits, format, stride: pixelSamples, littleEndian,
          rowSamples: chunkWidth * pixelSamples
        })
      }
      return decoded
    }
    // 从分块按位偏移读取一个样本；format：1 无符号、2 有符号、3 浮点；越界或不支持的组合返回 NaN。
    const readSample = (chunk, bitOffset, bits, format) => {
      if (bits === 1) return (chunk[Math.floor(bitOffset / 8)] >> (7 - (bitOffset % 8))) & 1
      const offset = Math.floor(bitOffset / 8)
      if (offset + bits / 8 > chunk.length) return Number.NaN
      if (bits === 8) return format === 2 ? chunk.readInt8(offset) : chunk[offset]
      if (bits === 16) return format === 2 ? (littleEndian ? chunk.readInt16LE(offset) : chunk.readInt16BE(offset)) : (littleEndian ? chunk.readUInt16LE(offset) : chunk.readUInt16BE(offset))
      if (bits === 32) return format === 3 ? (littleEndian ? chunk.readFloatLE(offset) : chunk.readFloatBE(offset)) : format === 2 ? (littleEndian ? chunk.readInt32LE(offset) : chunk.readInt32BE(offset)) : (littleEndian ? chunk.readUInt32LE(offset) : chunk.readUInt32BE(offset))
      return format === 3 ? (littleEndian ? chunk.readDoubleLE(offset) : chunk.readDoubleBE(offset)) : Number.NaN
    }
    // 2026-12-15：分块缓存按“分块 × 波段”存放数值数组（Float32 能精确表示时用 Float32，否则 Float64）。
    //   planar=2 的分块本身只含一个波段；planar=1 的分块解压一次，按 bands 抽取所需波段后丢弃整块缓冲。
    const chunkKey = (chunkInPlane, band) => chunkInPlane * 1024 + band
    // 根据波段交错方式定位条带或瓦片序号。
    const chunkIndexOf = (chunkInPlane, band) => planar === 2 ? band * chunksPerPlane + chunkInPlane : chunkInPlane
    // 按样本位宽和波段布局提取解码值。
    const extract = (decoded, band) => {
      const bits = Number(bitsPerSample[band] || bitsPerSample[0])
      const format = Number(sampleFormats[band] || sampleFormats[0] || 1)
      const exactInFloat32 = bits <= 16 || (bits === 32 && format === 3)
      const values = exactInFloat32 ? new Float32Array(chunkPixels) : new Float64Array(chunkPixels)
      const sampleOffset = planar === 2 ? 0 : band
      for (let pixel = 0; pixel < chunkPixels; pixel += 1) values[pixel] = readSample(decoded, (pixel * pixelSamples + sampleOffset) * bits, bits, format)
      return values
    }
    // 只加载缺失的波段，避免重复解压同一块。
    const loadChunkBands = (chunkInPlane, bands) => {
      const missing = bands.filter((band) => !decodedChunks.has(chunkKey(chunkInPlane, band)))
      if (!missing.length) return
      if (planar === 2) {
        for (const band of missing) {
          const values = extract(decodeChunk(chunkIndexOf(chunkInPlane, band)), band)
          decodedChunks.set(chunkKey(chunkInPlane, band), values)
          account(values.byteLength)
        }
        return
      }
      const decoded = decodeChunk(chunkInPlane)
      for (const band of missing) {
        const values = extract(decoded, band)
        decodedChunks.set(chunkKey(chunkInPlane, band), values)
        account(values.byteLength)
      }
    }
    let lastKey = -1, lastValues = null
    // 将源像素坐标映射到块内偏移并读取波段值。
    const sourceValueAt = (x, y, band) => {
      const chunkColumn = tiled ? Math.floor(x / tileWidth) : 0
      const chunkRow = Math.floor(y / tileHeight)
      const chunkInPlane = chunkRow * chunksPerRow + chunkColumn
      const key = chunkKey(chunkInPlane, band)
      if (key !== lastKey) {
        let values = decodedChunks.get(key)
        if (!values) { loadChunkBands(chunkInPlane, [band]); values = decodedChunks.get(key) }
        lastKey = key; lastValues = values
      }
      const localX = tiled ? x % tileWidth : x
      const localY = y % tileHeight
      return lastValues[localY * chunkWidth + localX]
    }
    // 步骤 4：Orientation 5–8 含转置，输出宽高互换；sourceCoordinates 把输出坐标换算回存储坐标。
    const rotated = [5, 6, 7, 8].includes(orientation)
    const outputWidth = rotated ? height : width
    const outputHeight = rotated ? width : height
    // 按 TIFF 方向标记把显示坐标还原为源坐标。
    const sourceCoordinates = (x, y) => {
      if (orientation === 2) return [width - 1 - x, y]
      if (orientation === 3) return [width - 1 - x, height - 1 - y]
      if (orientation === 4) return [x, height - 1 - y]
      if (orientation === 5) return [y, x]
      if (orientation === 6) return [y, height - 1 - x]
      if (orientation === 7) return [width - 1 - y, height - 1 - x]
      if (orientation === 8) return [width - 1 - y, x]
      return [x, y]
    }
    // NoData 比较：float32 影像用 Math.fround 后的 NoData（见上方 FIX 说明），命中则视为缺测 NaN。
    const valueAt = (x, y, band) => {
      const [sourceX, sourceY] = sourceCoordinates(x, y)
      const value = sourceValueAt(sourceX, sourceY, band)
      return noDataCompare != null && value === noDataCompare ? Number.NaN : value
    }
    // 像元交错文件取多个波段时，先逐分块一次解压同时抽取全部所需波段。
    const preloadBands = (bands) => {
      if (planar === 2 || bands.length < 2) return
      for (let chunk = 0; chunk < chunksPerPlane; chunk += 1) loadChunkBands(chunk, bands)
    }
    return {
      width, height, outputWidth, outputHeight, samples, photometric, bitsPerSample, sampleFormats, noData,
      pixelScale, tiePoint, geoAscii, modelType, projectedCode, linearUnit, tagValue,
      // 释放随机访问读取器占用的文件资源。
      valueAt, preloadBands, close: () => reader.close()
    }
  } catch (error) {
    reader.close()
    throw error
  }
}

// 2026-12-15：轻量多波段取值（只返回数值，不做预览、分位数、热点与地形网格），供分地类统计等批量计算使用。
// 输入：path、bands（0 起的波段号数组；越界的忽略）；输出：{ width, height, bands: 总波段数, bandNames, values: Map<波段, Float32Array> }。
// 像元交错文件一次解压抽取全部所需波段，按波段存储（planar=2）的文件只读所需波段的分块。
function readTiffBands(path, bands = [0]) {
  const decoder = openTiffDecoder(path)
  try {
    const { outputWidth, outputHeight, samples, photometric, tagValue } = decoder
    const wanted = [...new Set((Array.isArray(bands) ? bands : [bands]).map(Number).filter((band) => Number.isInteger(band) && band >= 0 && band < samples))]
    decoder.preloadBands(wanted)
    const values = new Map()
    for (const band of wanted) {
      const output = new Float32Array(outputWidth * outputHeight)
      for (let y = 0; y < outputHeight; y += 1) for (let x = 0; x < outputWidth; x += 1) output[y * outputWidth + x] = decoder.valueAt(x, y, band)
      values.set(band, output)
    }
    return { width: outputWidth, height: outputHeight, bands: samples, bandNames: tiffBandNames(tagValue, samples, photometric), values }
  } finally { decoder.close() }
}

// 动态视频用：读取一帧影像若干波段的原始浮点值（不拉伸），最长边超过 maximumSide 时按整数倍做面积平均（跳过 NoData）。
// bands 为空时只返回尺寸和波段名。输出 values 与 bands 顺序一致，每个波段一个 Float32Array。
function readTiffFrame(path, bands = [], maximumSide = 1280) {
  const source = readTiffBands(path, bands)
  const factor = Math.max(1, Math.ceil(Math.max(source.width, source.height) / Math.max(1, maximumSide)))
  const width = Math.ceil(source.width / factor), height = Math.ceil(source.height / factor)
  const values = bands.map((band) => {
    const input = source.values.get(band)
    if (!input) throw new Error(`影像没有第 ${band + 1} 个波段`)
    if (factor === 1) return input
    const output = new Float32Array(width * height)
    for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) {
      let sum = 0, count = 0
      for (let sy = y * factor; sy < Math.min(source.height, (y + 1) * factor); sy += 1) {
        for (let sx = x * factor; sx < Math.min(source.width, (x + 1) * factor); sx += 1) {
          const value = input[sy * source.width + sx]
          if (Number.isFinite(value)) { sum += value; count += 1 }
        }
      }
      output[y * width + x] = count ? sum / count : NaN
    }
    return output
  })
  return { kind: 'frame', width, height, sourceWidth: source.width, sourceHeight: source.height, bands: source.bands, bandNames: source.bandNames, values }
}

// 波段名来源：ImageDescription 中的 `band names/image bands/metrics: {…}` 列表（writeFloatTiff 写入），
// 否则 3 波段 RGB 用红/绿/蓝，其余用“波段 n”。
function tiffBandNames(tagValue, samples, photometric) {
  const description = typeof tagValue(270, '') === 'string' ? tagValue(270, '') : ''
  const describedBands = description.match(/(?:band names|image bands|metrics)\s*[:=]\s*\{?([^}\r\n]+)\}?/i)?.[1]
  return describedBands ? describedBands.split(',').map((value) => value.trim()).filter(Boolean) : samples === 3 && photometric === 2 ? ['红色', '绿色', '蓝色'] : Array.from({ length: samples }, (_, index) => `波段 ${index + 1}`)
}

// 模块：TIFF 读取与预览（前端“结果/地形”查看的核心）。
// 输入：path；requestedBand（0 起的波段号，越界时夹到有效范围）；includeValues（是否返回整幅数值）。
// 输出：{ width, height, bands, bandNames, minimum, maximum, 拉伸范围, pixels(base64 灰度预览),
//       地理参考(pixelSize/origin/crs/unit), 热点叠加, terrainValues(<=96 像素的粗网格), values? }。
// 解码见 openTiffDecoder（2026-12-15 起支持 BigTIFF、按需读取分块）。
// 步骤 4：遍历全图得到 min/max/均值；步骤 5：降采样（最长边 768）生成灰度预览，按 2–98% 或热红外策略拉伸；
// 步骤 6：热红外波段计算高温热点叠加；步骤 7：整理元数据并降采样（最长边 96）得到地形网格。
function readTiff(path, requestedBand = 0, includeValues = false) {
  const decoder = openTiffDecoder(path)
  try { return readTiffWithDecoder(path, decoder, requestedBand, includeValues) } finally { decoder.close() }
}

// 通过指定解码器取波段，并按需保留原值。
function readTiffWithDecoder(path, decoder, requestedBand, includeValues) {
  const { outputWidth, outputHeight, samples, photometric, bitsPerSample, sampleFormats, noData,
    pixelScale, tiePoint, geoAscii, modelType, projectedCode, linearUnit, tagValue } = decoder
  const band = Math.max(0, Math.min(samples - 1, Number(requestedBand) || 0))
  // 热红外判定：波段名含 temperature/热红外/thermal，或名称中 @ 波长 >= 3000 nm。
  const bandNames = tiffBandNames(tagValue, samples, photometric)
  const activeBandName = String(bandNames[band] || '')
  const wavelengthNanometres = Number(activeBandName.match(/@\s*([0-9.]+)\s*nm/i)?.[1])
  const thermalBand = /temperature|热红外|thermal/i.test(activeBandName) || (Number.isFinite(wavelengthNanometres) && wavelengthNanometres >= 3000)
  // 统计整幅有效值（NaN 与 NoData 排除）；elevationSum/Count 用于均值（地形高程影像常用）。
  let minimum = Infinity, maximum = -Infinity, elevationSum = 0, elevationCount = 0
  const values = includeValues ? new Float64Array(outputWidth * outputHeight) : null
  // 取值（输出坐标，已屏蔽 NoData）见 openTiffDecoder。
  const valueAt = (x, y) => decoder.valueAt(x, y, band)
  for (let y = 0; y < outputHeight; y += 1) for (let x = 0; x < outputWidth; x += 1) {
    const value = valueAt(x, y)
    if (values) values[y * outputWidth + x] = value
    if (Number.isFinite(value)) {
      minimum = Math.min(minimum, value); maximum = Math.max(maximum, value)
      elevationSum += value; elevationCount += 1
    }
  }
  if (!Number.isFinite(minimum)) { minimum = 0; maximum = 0 }
  // 步骤 5：预览降采样（最近邻），最长边不超过 768 像素；不放大。
  const scale = Math.min(1, 768 / Math.max(outputWidth, outputHeight))
  const previewWidth = Math.max(1, Math.round(outputWidth * scale))
  const previewHeight = Math.max(1, Math.round(outputHeight * scale))
  const pixels = Buffer.alloc(previewWidth * previewHeight)
  const previewValues = new Float64Array(previewWidth * previewHeight)
  const finiteSamples = new Float64Array(previewWidth * previewHeight)
  let finiteSampleCount = 0
  let zeroSampleCount = 0
  for (let y = 0; y < previewHeight; y += 1) for (let x = 0; x < previewWidth; x += 1) {
    const value = valueAt(Math.min(outputWidth - 1, Math.floor(x / scale)), Math.min(outputHeight - 1, Math.floor(y / scale)))
    const index = y * previewWidth + x
    previewValues[index] = value
    if (Number.isFinite(value)) {
      if (thermalBand && value <= 0) zeroSampleCount += 1
      else finiteSamples[finiteSampleCount++] = value
    }
  }
  // 热红外波段把 <= 0 的值当作无效（计入 zeroSampleCount），不参与拉伸范围统计。
  const stretch = thermalBand
    ? thermalSurfaceStretch(finiteSamples, finiteSampleCount, zeroSampleCount,
      previewWidth * previewHeight, minimum, maximum)
    : twoPercentStretch(finiteSamples, finiteSampleCount, minimum, maximum)
  for (let index = 0; index < pixels.length; index += 1) {
    pixels[index] = stretchedByte(previewValues[index], stretch.minimum, stretch.maximum, photometric === 0)
  }
  // 步骤 6：热点叠加（仅热红外）。阈值 = max(拉伸上限 + max(2×拉伸范围, 5%×|上限|),
  // 天空平台上限 + max(5%×|上限|, 2))；超过阈值的像素按 sqrt 归一化映射到 48–255，
  // 其余为 0，用于在灰度预览上突出异常高温。
  let hotspotPixels = null
  let hotspotCount = 0
  let hotspotThreshold = null
  if (thermalBand && maximum > stretch.maximum) {
    const stretchRange = Math.max(0, stretch.maximum - stretch.minimum)
    const ordinaryThreshold = stretch.maximum + Math.max(stretchRange * 2, Math.abs(stretch.maximum) * .05, 1e-9)
    const excludedThreshold = Number.isFinite(stretch.excludedCeiling)
      ? stretch.excludedCeiling + Math.max(Math.abs(stretch.excludedCeiling) * .05, 2) : -Infinity
    hotspotThreshold = Math.max(ordinaryThreshold, excludedThreshold)
    if (maximum > hotspotThreshold) {
      hotspotPixels = Buffer.alloc(previewWidth * previewHeight)
      const hotspotRange = maximum - hotspotThreshold
      for (let index = 0; index < hotspotPixels.length; index += 1) {
        const value = previewValues[index]
        if (!Number.isFinite(value) || value <= hotspotThreshold) continue
        const normalized = Math.sqrt(Math.max(0, Math.min(1, (value - hotspotThreshold) / hotspotRange)))
        hotspotPixels[index] = Math.max(48, Math.round(normalized * 255))
        hotspotCount += 1
      }
    }
  }
  // 步骤 7：整理元数据。crs：投影代码有效时为 EPSG:<code>，否则用 GeoAscii 或坐标类型描述；
  // 单位：线性单位代码 9001 为 m，经纬度坐标为度。
  // origin = 左上角坐标：由 Tiepoint (i,j,*,X,Y,*) 与像元尺寸推出 originX = X − i·sx，originY = Y + j·sy。
  const bits = Number(bitsPerSample[0] || 8)
  const sampleFormat = Number(sampleFormats[0] || 1)
  const dataType = `${sampleFormat === 3 ? 'Float' : sampleFormat === 2 ? 'Int' : 'UInt'}${bits}`
  const coordinateType = modelType === 1 ? '投影坐标' : modelType === 2 ? '经纬度坐标' : '未声明坐标系'
  const crs = projectedCode && projectedCode !== 32767 ? `EPSG:${projectedCode}` : geoAscii || coordinateType
  const unit = linearUnit === 9001 ? 'm' : (linearUnit === 9002 || linearUnit === 9003) ? 'ft' : modelType === 2 ? '°' : ''
  // 地形粗网格：最长边不超过 96，等间距采样；缺测值输出 null，供前端三维地形显示。
  const terrainScale = Math.min(1, 96 / Math.max(outputWidth, outputHeight))
  const terrainWidth = Math.max(2, Math.round(outputWidth * terrainScale))
  const terrainHeight = Math.max(2, Math.round(outputHeight * terrainScale))
  const terrainValues = []
  for (let y = 0; y < terrainHeight; y += 1) for (let x = 0; x < terrainWidth; x += 1) {
    const sourceX = Math.min(outputWidth - 1, Math.round(x * (outputWidth - 1) / Math.max(1, terrainWidth - 1)))
    const sourceY = Math.min(outputHeight - 1, Math.round(y * (outputHeight - 1) / Math.max(1, terrainHeight - 1)))
    const value = valueAt(sourceX, sourceY)
    terrainValues.push(Number.isFinite(value) ? value : null)
  }
  return {
    kind: 'tiff', path: windowsPath(path), width: outputWidth, height: outputHeight,
    bands: samples, band, bandNames, previewWidth, previewHeight, minimum, maximum,
    stretchMinimum: stretch.minimum, stretchMaximum: stretch.maximum, stretchPercent: 2,
    stretchMode: stretch.mode || 'percentile',
    stretchExcludedMinimum: Number.isFinite(stretch.excludedMinimum) ? stretch.excludedMinimum : null,
    pixels: pixels.toString('base64'), noData, dataType, coordinateType, crs, unit,
    thermalBand, wavelengthNanometres: Number.isFinite(wavelengthNanometres) ? wavelengthNanometres : null,
    hotspotThreshold, hotspotCount,
    hotspotPixels: hotspotPixels && hotspotCount ? hotspotPixels.toString('base64') : null,
    pixelSizeX: Number.isFinite(pixelScale[0]) ? pixelScale[0] : null,
    pixelSizeY: Number.isFinite(pixelScale[1]) ? pixelScale[1] : null,
    originX: tiePoint.length >= 6 ? tiePoint[3] - tiePoint[0] * (pixelScale[0] || 0) : null,
    originY: tiePoint.length >= 6 ? tiePoint[4] + tiePoint[1] * (pixelScale[1] || 0) : null,
    georeferenced: pixelScale.length >= 2 && tiePoint.length >= 6,
    mean: elevationCount ? elevationSum / elevationCount : 0,
    terrainWidth, terrainHeight, terrainValues,
    ...(values ? { values } : {})
  }
}

// 作用：读取风场 TIFF 并抽样成箭头。要求 4 个波段：0 水平风速大小、1 X 分量、2 垂直分量、3 Y 分量；
// 箭头取 band 0 作风速、band 1 为 u、band 3 为 v（对应 [x, y, u, v, 风速]）。
// 抽样：约每行 28 支箭头，步长 = ceil(最长边 / 28)，取各步长格的中心；任一分量非有限则跳过。
function readWindTiff(path) {
  const speed = readTiff(path, 0, true)
  if (speed.bands < 4) throw new Error('风速 TIFF 必须包含速度、X、垂直和 Y 四个波段')
  const componentX = readTiff(path, 1, true)
  const componentY = readTiff(path, 3, true)
  const targetArrowsAcross = 28
  const step = Math.max(1, Math.ceil(Math.max(speed.width, speed.height) / targetArrowsAcross))
  const firstX = Math.min(speed.width - 1, Math.floor(step / 2))
  const firstY = Math.min(speed.height - 1, Math.floor(step / 2))
  const arrows = []
  for (let y = firstY; y < speed.height; y += step) {
    for (let x = firstX; x < speed.width; x += step) {
      const index = y * speed.width + x
      const u = Number(componentX.values[index])
      const v = Number(componentY.values[index])
      const magnitude = Number(speed.values[index])
      if (Number.isFinite(u) && Number.isFinite(v) && Number.isFinite(magnitude)) {
        arrows.push([x, y, u, v, magnitude])
      }
    }
  }
  const result = { ...speed }
  delete result.values
  return {
    ...result,
    kind: 'wind',
    band: 0,
    bandNames: ['水平风速大小', 'X 分量', '垂直分量', 'Y 分量'],
    arrows,
    arrowStep: step,
    adaptive: true
  }
}

// 模块：两幅 TIFF 的逐像元对比（B 相对 A，差值 = B − A）。
// 前置条件：尺寸一致；若都带地理参考，则 crs、原点、像元大小也必须一致（容差 1e-8）。
// 步骤 1：一遍扫描用 Welford 在线公式累计差值均值、MAE、RMSE、最值，以及 A/B 的协方差和方差，
//         用于相关系数；任一方为非有限值的像元不参与。
// 步骤 2：均匀抽取最多 requestedScatterPoints（夹到 100–10000）个 (A,B) 点作散点图，
//         并对差值排序取 2%、98% 分位。
// 步骤 3：生成差值预览（最长边 768）：蓝=负、白=0、红=正，颜色深度按 |差值| / 分位限幅 线性变化。
// 步骤 4：汇总波段名与统计量返回。
function compareTiffResults(firstPath, secondPath, requestedBand = 0, requestedScatterPoints = 4000) {
  const band = Math.max(0, Math.floor(Number(requestedBand) || 0))
  const first = readTiff(firstPath, band, true)
  const second = readTiff(secondPath, band, true)
  const commonBands = Math.min(first.bands, second.bands)
  if (band >= commonBands) throw new Error(`所选波段超出共同波段范围（共 ${commonBands} 个）`)
  if (first.width !== second.width || first.height !== second.height) {
    throw new Error(`图像尺寸不一致：A 为 ${first.width} × ${first.height}，B 为 ${second.width} × ${second.height}`)
  }
  if (first.georeferenced && second.georeferenced) {
    const different = first.crs !== second.crs || ['pixelSizeX', 'pixelSizeY', 'originX', 'originY']
      .some((key) => Math.abs(Number(first[key]) - Number(second[key])) > 1e-8)
    if (different) throw new Error('两幅图像的坐标系、原点或像元大小不一致，无法逐像元比较')
  }

  let validPixels = 0, meanDifference = 0, sumAbsolute = 0, sumSquared = 0
  let differenceMinimum = Infinity, differenceMaximum = -Infinity
  let meanFirst = 0, meanSecond = 0, covariance = 0, varianceFirst = 0, varianceSecond = 0
  for (let index = 0; index < first.values.length; index += 1) {
    const a = first.values[index], b = second.values[index]
    if (!Number.isFinite(a) || !Number.isFinite(b)) continue
    const difference = b - a
    validPixels += 1
    meanDifference += (difference - meanDifference) / validPixels
    sumAbsolute += Math.abs(difference)
    sumSquared += difference * difference
    differenceMinimum = Math.min(differenceMinimum, difference)
    differenceMaximum = Math.max(differenceMaximum, difference)
    const deltaFirst = a - meanFirst
    meanFirst += deltaFirst / validPixels
    const deltaSecond = b - meanSecond
    meanSecond += deltaSecond / validPixels
    covariance += deltaFirst * (b - meanSecond)
    varianceFirst += deltaFirst * (a - meanFirst)
    varianceSecond += deltaSecond * (b - meanSecond)
  }
  if (!validPixels) throw new Error('两幅图像没有可共同比较的有效像元')

  const maxScatterPoints = Math.max(100, Math.min(10000, Math.floor(Number(requestedScatterPoints) || 4000)))
  const scatterTarget = Math.min(validPixels, maxScatterPoints)
  const scatter = []
  const differenceSamples = new Float64Array(validPixels)
  let validIndex = 0
  for (let index = 0; index < first.values.length; index += 1) {
    const a = first.values[index], b = second.values[index]
    if (!Number.isFinite(a) || !Number.isFinite(b)) continue
    if (validIndex >= Math.floor(scatter.length * validPixels / scatterTarget)) scatter.push([a, b])
    differenceSamples[validIndex] = b - a
    validIndex += 1
  }
  differenceSamples.sort()
  // 对排序后的差值样本插值求分位数。
  const percentile = (fraction) => {
    const position = (differenceSamples.length - 1) * fraction
    const lower = Math.floor(position), upper = Math.ceil(position)
    if (lower === upper) return differenceSamples[lower]
    const weight = position - lower
    return differenceSamples[lower] * (1 - weight) + differenceSamples[upper] * weight
  }
  const differencePercentileMinimum = percentile(.02)
  const differencePercentileMaximum = percentile(.98)

  const previewScale = Math.min(1, 768 / Math.max(first.width, first.height))
  const previewWidth = Math.max(1, Math.round(first.width * previewScale))
  const previewHeight = Math.max(1, Math.round(first.height * previewScale))
  const differenceLimit = Math.max(Math.abs(differencePercentileMinimum), Math.abs(differencePercentileMaximum), Number.EPSILON)
  const differencePixels = Buffer.alloc(previewWidth * previewHeight * 4)
  const negative = [36, 111, 211], neutral = [255, 255, 255], positive = [227, 74, 66]
  for (let y = 0; y < previewHeight; y += 1) for (let x = 0; x < previewWidth; x += 1) {
    const sourceX = Math.min(first.width - 1, Math.floor(x / previewScale))
    const sourceY = Math.min(first.height - 1, Math.floor(y / previewScale))
    const sourceIndex = sourceY * first.width + sourceX
    const a = first.values[sourceIndex], b = second.values[sourceIndex]
    const offset = (y * previewWidth + x) * 4
    if (!Number.isFinite(a) || !Number.isFinite(b)) {
      differencePixels[offset + 3] = 0
      continue
    }
    const difference = b - a
    const ratio = differenceLimit > 0 ? Math.min(1, Math.abs(difference) / differenceLimit) : 0
    const target = difference < 0 ? negative : positive
    for (let channel = 0; channel < 3; channel += 1) differencePixels[offset + channel] = Math.round(neutral[channel] + (target[channel] - neutral[channel]) * ratio)
    differencePixels[offset + 3] = 255
  }

  const bandNames = Array.from({ length: commonBands }, (_, index) => {
    const firstName = first.bandNames[index] || `波段 ${index + 1}`
    const secondName = second.bandNames[index] || `波段 ${index + 1}`
    return firstName === secondName ? firstName : `${firstName} / ${secondName}`
  })
  const correlationDenominator = Math.sqrt(varianceFirst * varianceSecond)
  return {
    kind: 'change', firstPath: windowsPath(firstPath), secondPath: windowsPath(secondPath),
    width: first.width, height: first.height, band, bands: commonBands, bandNames,
    previewWidth, previewHeight, differencePixels: differencePixels.toString('base64'),
    differenceMinimum, differenceMaximum, differencePercentileMinimum, differencePercentileMaximum, differenceLimit,
    validPixels, meanDifference, mae: sumAbsolute / validPixels,
    rmse: Math.sqrt(sumSquared / validPixels),
    correlation: correlationDenominator > 0 ? covariance / correlationDenominator : null,
    meanFirst, meanSecond, scatter
  }
}

// 模块：解析 ESRI ASCII Grid（.asc）DEM。输入：文件字节；includeValues 为真时额外返回整幅 values
// （NoData 换成 NaN）。输出：与 inspectDemFile 对 GeoTIFF 返回的字段一致的描述对象。
// 格式：头部 key value（ncols nrows xll* yll* cellsize nodata_value）后接按行排列的数值，
//       行从北向南。单位假定为 m；ASC 不含 CRS，只给出局部/投影坐标的提示。
// 限制：像元数不超过 2500 万；数值个数必须恰为 ncols×nrows；NoData 按数值完全相等判定。
// terrainValues：最长边降采样到 <= 96 的粗网格，供前端三维地形预览（缺测为 null）。
function inspectAsciiGrid(data, includeValues = false) {
  const text = data.toString('utf8').replace(/^\uFEFF/, '')
  const lines = text.split(/\r?\n/)
  const header = new Map()
  let dataStart = 0
  const keys = new Set(['ncols', 'nrows', 'xllcorner', 'xllcenter', 'yllcorner', 'yllcenter', 'cellsize', 'nodata_value'])
  for (let index = 0; index < lines.length; index += 1) {
    const match = lines[index].trim().match(/^(\S+)\s+(.+)$/)
    const key = match?.[1]?.toLowerCase()
    if (!match || !keys.has(key)) { dataStart = index; break }
    header.set(key, Number(match[2]))
    dataStart = index + 1
  }
  const width = Number(header.get('ncols'))
  const height = Number(header.get('nrows'))
  const cellSize = Number(header.get('cellsize'))
  if (![width, height].every((value) => Number.isInteger(value) && value > 0) || !(cellSize > 0))
    throw new Error('ASC 缺少有效的 NCOLS、NROWS 或 CELLSIZE')
  if (width * height > 25_000_000) throw new Error('DEM 栅格超过 2500 万像元，请先裁剪或降采样')
  const values = lines.slice(dataStart).join(' ').trim().split(/\s+/).filter(Boolean).map(Number)
  if (values.length !== width * height || values.some((value) => !Number.isFinite(value)))
    throw new Error(`ASC 高程数据数量无效，应为 ${width * height} 个数值`)
  const noDataValue = header.has('nodata_value') ? Number(header.get('nodata_value')) : null
  let minimum = Infinity
  let maximum = -Infinity
  let elevationSum = 0
  let elevationCount = 0
  for (const value of values) {
    if (noDataValue != null && value === noDataValue) continue
    minimum = Math.min(minimum, value)
    maximum = Math.max(maximum, value)
    elevationSum += value
    elevationCount += 1
  }
  if (!Number.isFinite(minimum)) throw new Error('ASC 中没有有效高程像元')
  const terrainScale = Math.min(1, 96 / Math.max(width, height))
  const terrainWidth = Math.max(2, Math.round(width * terrainScale))
  const terrainHeight = Math.max(2, Math.round(height * terrainScale))
  const terrainValues = []
  for (let y = 0; y < terrainHeight; y += 1) for (let x = 0; x < terrainWidth; x += 1) {
    const sourceX = Math.min(width - 1, Math.round(x * (width - 1) / Math.max(1, terrainWidth - 1)))
    const sourceY = Math.min(height - 1, Math.round(y * (height - 1) / Math.max(1, terrainHeight - 1)))
    const value = values[sourceY * width + sourceX]
    terrainValues.push(noDataValue != null && value === noDataValue ? null : value)
  }
  return {
    format: 'ESRI ASCII Grid', width, height, bands: 1, dataType: '文本数值',
    pixelSizeX: cellSize, pixelSizeY: cellSize, unit: 'm', noData: noDataValue,
    minimum, maximum, relief: maximum - minimum, coordinateType: '局部/投影坐标',
    crs: 'ASC 未内嵌 CRS', georeferenced: header.has('xllcorner') || header.has('xllcenter'),
    originX: header.get('xllcorner') ?? header.get('xllcenter') ?? null,
    originY: header.get('yllcorner') ?? header.get('yllcenter') ?? null,
    mean: elevationCount ? elevationSum / elevationCount : 0,
    terrainWidth, terrainHeight, terrainValues,
    ...(includeValues ? { values: values.map((value) => noDataValue != null && value === noDataValue ? Number.NaN : value) } : {})
  }
}

// 模块：构造 DEM 高度采样器 (north, east) → 相对 DEM 最低点的高度（m）。
// 输入：configuration.scene（terrain 开关、demFile、场景尺寸 x、y）；无地形/无 DEM 时返回 null。
// 说明：参数名 north/east 即场景水平两个坐标：north = 第一个坐标（位置文件的 x，尺寸 scene.x，用户手册称 X=南北），
//       east = 第二个坐标（位置文件的 y，尺寸 scene.y，手册称东西）。用 north/scene.x 映射为 DEM 行（翻转，
//       行 0 为北缘），east/scene.y 映射为 DEM 列（向东），与引擎 base/scene.cpp 的 demHeightAboveMinimum
//       完全相同（该函数的“轴约定是否应转置”是引擎侧遗留问题，这里只保持一致）。缺测像元按最低值处理，
//       坐标夹在场景范围内，并做双线性插值。
// Full-resolution terrain height above the DEM minimum, sampled exactly like the
// engine's demHeightAboveMinimum (bilinear, row 0 = north edge, columns eastward).
function demHeightSampler(configuration, baseDir = projectDir) {
  const scene = configuration?.scene
  if (!scene?.terrain || !scene.demFile) return null
  const path = projectAssetPath(scene.demFile, baseDir)
  const grid = extname(path).toLowerCase() === '.asc' ? inspectAsciiGrid(readFileSync(path), true) : readTiff(path, 0, true)
  const { width, height } = grid
  let minimum = Infinity
  for (const value of grid.values) if (Number.isFinite(value)) minimum = Math.min(minimum, value)
  if (!Number.isFinite(minimum) || width < 2 || height < 2) return null
  // 按行列读取网格值并处理无效采样。
  const at = (column, row) => { const value = grid.values[row * width + column]; return Number.isFinite(value) ? value : minimum }
  const sizeX = Math.max(1, Number(scene.x)), sizeY = Math.max(1, Number(scene.y))
  return (north, east) => {
    const u = Math.min(1, Math.max(0, east / sizeY)) * (width - 1)
    const v = (1 - Math.min(1, Math.max(0, north / sizeX))) * (height - 1)
    const x0 = Math.floor(u), y0 = Math.floor(v), x1 = Math.min(width - 1, x0 + 1), y1 = Math.min(height - 1, y0 + 1)
    const top = at(x0, y0) * (1 - (u - x0)) + at(x1, y0) * (u - x0)
    const bottom = at(x0, y1) * (1 - (u - x0)) + at(x1, y1) * (u - x0)
    return top * (1 - (v - y0)) + bottom * (v - y0) - minimum
  }
}

// 作用：检查 DEM 文件并返回前端展示用的信息（尺寸、像元大小、NoData、高程范围、起伏、CRS 等）。
// 支持 .asc 与 GeoTIFF；GeoTIFF 必须为单波段，否则报错。
function inspectDemFile(path, extension) {
  if (extension === '.asc') return inspectAsciiGrid(readFileSync(path))
  const raster = readTiff(path, 0)
  if (raster.bands !== 1) throw new Error(`DEM 必须是单波段栅格，当前文件有 ${raster.bands} 个波段`)
  return {
    format: 'GeoTIFF', width: raster.width, height: raster.height, bands: raster.bands,
    dataType: raster.dataType, pixelSizeX: raster.pixelSizeX, pixelSizeY: raster.pixelSizeY,
    unit: raster.unit, noData: raster.noData, minimum: raster.minimum, maximum: raster.maximum,
    relief: raster.maximum - raster.minimum, coordinateType: raster.coordinateType,
    crs: raster.crs, georeferenced: raster.georeferenced,
    originX: raster.originX, originY: raster.originY, mean: raster.mean,
    terrainWidth: raster.terrainWidth, terrainHeight: raster.terrainHeight,
    terrainValues: raster.terrainValues
  }
}

// 模块：读取 ENVI 影像（.hdr + 同名 .img）的一个波段并生成灰度预览（不返回数值）。
// 支持 bsq / bil / bip 三种交错方式（头文件写 bsp 视为 bsq）与 enviValue 支持的数据类型；
// header offset 与 byte order 按头文件处理（缺省 0 与小端）。
// 预览与 readTiff 同样：最长边 <= 768 的最近邻降采样，按 2–98% 分位拉伸到 0–255。
// 数据经 cachedResultSource 读盘，期望字节数不足时报“数据不完整”。
function readEnvi(path, requestedBand = 0) {
  const header = readFileSync(path, 'utf8')
  const metadata = enviMetadata(header)
  const width = Number(metadata.samples)
  const height = Number(metadata.lines)
  const bands = Number(metadata.bands)
  const dataType = Number(metadata['data type'])
  const headerOffset = Number(metadata['header offset'] || 0)
  const interleave = String(metadata.interleave || 'bsq').toLowerCase().replace('bsp', 'bsq')
  const littleEndian = Number(metadata['byte order'] || 0) === 0
  const band = Math.max(0, Math.min(bands - 1, Number(requestedBand) || 0))
  const bandNamesText = header.match(/band names\s*=\s*\{([^}]*)\}/i)?.[1] || metadata['band names'] || ''
  const bandNames = String(bandNamesText).split(',').map((value) => value.trim()).filter(Boolean)
  if (![width, height, bands].every((value) => Number.isInteger(value) && value > 0)) throw new Error('ENVI 头文件缺少有效的 samples、lines 或 bands')
  const typeSize = enviTypeSize(dataType)
  if (!typeSize) throw new Error(`暂不支持 ENVI data type ${dataType}`)
  const imagePath = path.slice(0, -extname(path).length) + '.img'
  if (!existsSync(imagePath)) throw new Error(`找不到 ENVI 影像数据：${imagePath}`)
  const data = cachedResultSource(imagePath).data
  const expectedSize = headerOffset + width * height * bands * typeSize
  if (data.length < expectedSize) throw new Error(`ENVI 数据不完整：需要 ${expectedSize} 字节，实际 ${data.length} 字节`)

  // 按 ENVI 交错方式计算所选波段内的源偏移。
  const valueAt = (x, y) => {
    let index
    if (interleave === 'bil') index = y * width * bands + band * width + x
    else if (interleave === 'bip') index = (y * width + x) * bands + band
    else index = band * width * height + y * width + x
    return enviValue(data, headerOffset + index * typeSize, dataType, littleEndian)
  }
  let minimum = Infinity, maximum = -Infinity
  for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) {
    const value = valueAt(x, y)
    if (Number.isFinite(value)) { minimum = Math.min(minimum, value); maximum = Math.max(maximum, value) }
  }
  if (!Number.isFinite(minimum)) { minimum = 0; maximum = 0 }
  const scale = Math.min(1, 768 / Math.max(width, height))
  const previewWidth = Math.max(1, Math.round(width * scale))
  const previewHeight = Math.max(1, Math.round(height * scale))
  const pixels = Buffer.alloc(previewWidth * previewHeight)
  const previewValues = new Float64Array(previewWidth * previewHeight)
  const finiteSamples = new Float64Array(previewWidth * previewHeight)
  let finiteSampleCount = 0
  for (let y = 0; y < previewHeight; y += 1) for (let x = 0; x < previewWidth; x += 1) {
    const value = valueAt(Math.min(width - 1, Math.floor(x / scale)), Math.min(height - 1, Math.floor(y / scale)))
    const index = y * previewWidth + x
    previewValues[index] = value
    if (Number.isFinite(value)) finiteSamples[finiteSampleCount++] = value
  }
  const stretch = twoPercentStretch(finiteSamples, finiteSampleCount, minimum, maximum)
  for (let index = 0; index < pixels.length; index += 1) {
    pixels[index] = stretchedByte(previewValues[index], stretch.minimum, stretch.maximum)
  }
  return { kind: 'envi', path: windowsPath(path), width, height, bands, band, bandNames, previewWidth, previewHeight, minimum, maximum, stretchMinimum: stretch.minimum, stretchMaximum: stretch.maximum, stretchPercent: 2, pixels: pixels.toString('base64') }
}

// 模块：全部 /api/* 路由的分发函数，由 HTTP 服务器回调（见下方 createServer）调用。
// 约定：返回 false 表示没有路由匹配（调用方回 404“API 不存在”）；各路由以
//       if (method && pathname) 顺序匹配，响应一律经 json()，错误统一 { error }，
//       输入/状态错误多为 400（运行冲突等也走 400 或带 error 的 200，见各分支）。
//       会读写大文件的工作都交给 heavyTasks（后台线程池），避免阻塞 SSE 与其他请求。
// 路由分组（按出现顺序）：
//   1. STREAM 服务路由（streamService.handle，优先处理，未处理返回 false 才继续）
//   2. 固定场景代理：info / result 下载 / run（固定抓取帧，不调用原生引擎）
//   3. 默认值、帮助文档、计算设备、SSE 事件流
//   4. 示例与工程：打开/新建/另存/保存，导入 OBJ、气象、DEM、波谱、纹理，实例分布，资源读取
//   5. 运行：预检 run/preflight、启动 run、停止 stop、重置 reset
//   6. 结果：删除、列表、读取、变化分析；最后是在资源管理器中打开路径
async function api(request, response, url) {
  const streamHandled = await streamService.handle(request, response, url)
  if (streamHandled !== false) return streamHandled
  const proxyRoute = url.pathname.replace(/^\/api\/histream-proxy\//, '/api/scene-proxy/')
  // 路由分组 2：固定场景代理。info 返回部署与健康状态（含可选帧列表）。
  if (request.method === 'GET' && proxyRoute === '/api/scene-proxy/info') {
    return json(response, 200, sceneProxyHealth(true))
  }
  // 下载代理数值结果（.npz）。安全：文件名必须匹配 `<名>_frame-NNNN.npz`，且结果目录与文件
  // 都必须位于部署清单声明的 artifactRoot 内（含符号链接检查）；响应为附件下载，不缓存。
  if (request.method === 'GET' && proxyRoute === '/api/scene-proxy/result') {
    try {
      const active = sceneProxyDeployment()
      if (!active.deployment || !active.ready) throw new Error(active.reason || 'The fixed-scene proxy is not ready')
      const filename = String(url.searchParams.get('file') || '')
      if (!/^[A-Za-z0-9_.-]+_frame-\d{4}\.npz$/.test(filename) || filename !== basename(filename))
        throw new Error('Invalid proxy result identifier')
      const resultRoot = resolve(normalizeHostPath(active.deployment.result_root || ''))
      if (!pathWithin(active.paths.artifactRoot, resultRoot)
          || !realPathWithin(active.paths.artifactRoot, resultRoot)) throw new Error('Proxy result directory escapes artifact root')
      const resultPath = resolve(resultRoot, filename)
      if (!pathWithin(resultRoot, resultPath) || !existsSync(resultPath) || !statSync(resultPath).isFile()
          || !realPathWithin(resultRoot, resultPath))
        throw new Error(`Proxy numerical result was not found: ${filename}`)
      const safeResultPath = realpathSync(resultPath)
      response.writeHead(200, { 'Content-Type': 'application/octet-stream',
        'Content-Disposition': `attachment; filename="${filename}"`,
        'Content-Length': statSync(safeResultPath).size, 'Cache-Control': 'no-store' })
      createReadStream(safeResultPath).on('error', () => response.destroy()).pipe(response)
      return true
    } catch (error) {
      return json(response, 400, { error: error.message, backend: SCENE_PROXY_BACKEND, nativeEngineInvoked: false })
    }
  }
  // 运行代理：只接受固定抓取（captureId + episodeId + frameIndex），拒绝普通工程/引擎命令行参数；
  // 同一时刻只允许一个渲染（sceneProxyRequestInFlight，冲突返回 409）；
  // 以 Python runner 子进程执行（超时 120 s），其输出必须是 backend=histream-proxy 且
  // native_engine_invoked=false 的 JSON，否则视为不安全响应；失败不回退到原生引擎（noFallback）。
  if (request.method === 'POST' && proxyRoute === '/api/scene-proxy/run') {
    try {
      const data = await body(request)
      if (['inputPath', 'projectPath', 'mode', 'executable'].some((key) => data[key] !== undefined)) {
        return json(response, 400, { error: 'The fixed-scene proxy does not accept ordinary Stream Studio project.json or engine CLI inputs; select a frame from the fixed Aoyun capture.',
          backend: SCENE_PROXY_BACKEND, supportedCaptureOnly: true, nativeEngineInvoked: false })
      }
      const active = sceneProxyDeployment()
      if (!active.deployment || !active.ready) {
        return json(response, 503, { error: active.reason || 'The fixed-scene proxy bundle is not ready',
          backend: SCENE_PROXY_BACKEND, manifestPath: windowsPath(active.manifestPath), nativeEngineInvoked: false })
      }
      const deployment = active.deployment
      const episodeId = String(data.episodeId || '')
      const frameIndex = Number(data.frameIndex)
      if (data.captureId !== deployment.capture_id || !episodeId || !Number.isInteger(frameIndex)) {
        return json(response, 400, { error: 'Select an allowlisted captureId, episodeId and integer frameIndex.',
          backend: SCENE_PROXY_BACKEND, captureId: deployment.capture_id,
          captureScope: deployment.capture_scope, nativeEngineInvoked: false })
      }
      const supported = deployment.supported_frames.some((item) =>
        item.episode_id === episodeId && item.frame_index === frameIndex)
      if (!supported) return json(response, 400, { error: 'Requested frame is outside the trained capture allowlist.',
        backend: SCENE_PROXY_BACKEND, captureId: deployment.capture_id,
        captureScope: deployment.capture_scope, nativeEngineInvoked: false })
      if (sceneProxyRequestInFlight) return json(response, 409, { error: 'Another fixed-scene proxy frame is being rendered.',
        backend: SCENE_PROXY_BACKEND, nativeEngineInvoked: false })
      sceneProxyRequestInFlight = true
      const python = active.paths.python
      const runner = active.paths.runner
      const manifest = active.manifestPath
      return await new Promise((resolveProxy) => {
        execFile(python, [runner, '--deployment-manifest', manifest,
          '--episode-id', episodeId, '--frame-index', String(frameIndex)], {
          cwd: dirname(runner), windowsHide: true, encoding: 'utf8',
          timeout: 120000, maxBuffer: 8 * 1024 * 1024,
          env: { ...process.env, PYTHONUTF8: '1' },
        }, (error, stdout, stderr) => {
          sceneProxyRequestInFlight = false
          if (error) {
            const detail = String(stderr || error.message || '').trim()
            json(response, 502, { error: `Fixed-scene proxy runner failed: ${detail}`,
              backend: SCENE_PROXY_BACKEND, noFallback: true, nativeEngineInvoked: false })
            resolveProxy(true)
            return
          }
          try {
            const result = JSON.parse(String(stdout || '').trim())
            if (result.status !== 'ok' || result.backend !== LEGACY_PROXY_BACKEND || result.native_engine_invoked !== false) {
              throw new Error('Proxy runner returned an invalid or unsafe response')
            }
            result.backend = SCENE_PROXY_BACKEND
            result.downloadUrl = `/api/scene-proxy/result?file=${encodeURIComponent(result.download_id)}.npz`
            result.activeManifestPath = windowsPath(manifest)
            result.runnerPath = windowsPath(runner)
            result.pythonExecutable = windowsPath(python)
            result.fixedCaptureOnly = true
            json(response, 200, result)
          } catch (parseError) {
            json(response, 502, { error: `Cannot parse the fixed-scene proxy output: ${parseError.message}`,
              backend: SCENE_PROXY_BACKEND, noFallback: true, nativeEngineInvoked: false })
          }
          resolveProxy(true)
        })
      })
    } catch (error) {
      sceneProxyRequestInFlight = false
      return json(response, 400, { error: error.message, backend: SCENE_PROXY_BACKEND, nativeEngineInvoked: false })
    }
  }
  // 路由分组 3：默认值。返回引擎路径及存在性、当前工程文件、运行超时（秒）、应用版本、
  // STREAM 可执行文件、是否配置了代理清单等；桌面主进程也用它探测服务是否就绪（waitForServer）。
  if (request.method === 'GET' && url.pathname === '/api/defaults') {
    const path = executable()
    return json(response, 200, { executable: windowsPath(path), executableExists: existsSync(path), radiosityExecutable: windowsPath(path), radiosityExecutableExists: existsSync(path), projectFile: windowsPath(projectFile), platform: process.platform, sceneProxyConfigured: Boolean(String(envSetting('STREAM_STUDIO_PROXY_MANIFEST', 'HISTREAM_STUDIO_PROXY_MANIFEST') || '').trim()), runTimeoutSeconds: Math.round(RUN_TIMEOUT_MS / 1000), appVersion: APP_VERSION, streamExecutable: streamService.executable(), versions: { node: process.versions.node, three: '0.185.1' } })
  }
  // 打开帮助手册：只允许 HELP_DOCUMENTS 白名单中的文档，用资源目录或源码 docs/ 下的文件，Windows 上交给 explorer 打开。
  if (request.method === 'POST' && url.pathname === '/api/help/open') {
    try {
      const data = await body(request)
      const file = HELP_DOCUMENTS[data.document]
      if (!file) throw new Error('未知的帮助文档')
      const path = [join(RESOURCE_ROOT, 'docs', file), join(PROJECT_ROOT, 'docs', file)].find((candidate) => existsSync(candidate))
      if (!path) throw new Error(`找不到 ${file}，请运行 tools/build-core-manuals-pdf.py 生成手册`)
      if (process.platform === 'win32') spawn('explorer.exe', [path], { detached: true, windowsHide: true }).on('error', () => {}).unref()
      return json(response, 200, { path: windowsPath(path) })
    } catch (error) { return json(response, 400, { error: error.message }) }
  }
  // 列出计算设备（GPU）：拒绝跨站请求；引擎路径经 allowedEngine 白名单校验；refresh=1 强制重新枚举。
  if (request.method === 'GET' && url.pathname === '/api/devices') {
    if (request.headers['sec-fetch-site'] === 'cross-site') return json(response, 403, { error: '拒绝跨站请求' })
    try {
      const engine = allowedEngine(url.searchParams.get('executable'))
      return json(response, 200, await listComputeDevices(engine, url.searchParams.get('refresh') === '1'))
    } catch (error) {
      return json(response, 500, { error: error.message })
    }
  }
  // SSE 事件流：连接后立即推送一次当前运行状态，之后由 emit() 向所有 clients 广播进度。
  if (request.method === 'GET' && url.pathname === '/api/events') {
    response.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', Connection: 'keep-alive' })
    response.write(': connected\n\n')
    // EventSource reconnects silently; this lets the GUI resync a run whose
    // started/closed events it missed while disconnected or reloading.
    response.write(`data: ${JSON.stringify({ type: 'status', running: Boolean(child), pid: child?.pid ?? null, ...(child?.sceneRun || {}) })}\n\n`)
    clients.add(response)
    request.on('close', () => clients.delete(response))
    return
  }
  // 路由分组 4：示例与工程。列出示例；打开示例（运行中不允许更换工程）。
  if (request.method === 'GET' && url.pathname === '/api/examples') {
    try {
      return json(response, 200, { examples: listExamples(), directory: defaultExampleDirectory() })
    } catch (error) {
      return json(response, 500, { error: error.message })
    }
  }
  if (request.method === 'POST' && url.pathname === '/api/examples/open') {
    try {
      const data = await body(request)
      if (child || runPreparing) throw new Error('模拟运行中，不能更换工程')
      return json(response, 200, openExample(data))
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  // 打开工程：按路径打开 project.json 或 USD；pick 先让用户在系统对话框中选文件（取消返回 cancelled）。
  // 固定/取消固定一次运行：pinned 的运行永远不会被自动清理（见 server/run-retention.mjs）。
  // 请求体：{ workspace, projectPath, outputRoot?, outputDir, pinned }；运行目录必须是所选工程输出目录的直接子运行。
  if (request.method === 'POST' && url.pathname === '/api/project/runs/pin') {
    try {
      const data = await body(request)
      const scope = projectHistoryScope(data, { normalizeHostPath,
        // 解析工程入口后只返回场景对象。
        readScene: path => readProject(resolveProjectFile(path)).project, readPixel: streamService.openProjectFile })
      const output = normalizeHostPath(String(data.outputDir || ''))
      if (!isAbsolute(output)) throw new Error('运行目录必须是绝对路径')
      const directory = resolve(output)
      if (!ownedRun(scope, directory, { normalizeHostPath, readManifest: resultRunManifest })) throw new Error('运行目录不属于所选工程')
      const pinned = await setRunPinned(directory, data.pinned === true)
      return json(response, 200, { outputDir: windowsPath(directory), pinned })
    } catch (error) { return json(response, 400, { error: error.message }) }
  }
  if (request.method === 'POST' && ['/api/project/runs', '/api/project/run-products'].includes(url.pathname)) {
    try {
      const data = await body(request)
      const products = url.pathname === '/api/project/run-products'
      return json(response, 200, toJsonBytes(await heavyTasks.run('project-run-history', { data, products })))
    } catch (error) { return json(response, 400, { error: error.message }) }
  }
  if (request.method === 'POST' && url.pathname === '/api/project/open') {
    try {
      const data = await body(request)
      return json(response, 200, await openProjectOrUsd(data.path, data.mode))
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  if (request.method === 'POST' && url.pathname === '/api/project/pick') {
    try {
      const data = await body(request)
      const selected = await chooseProjectFile()
      if (!selected) return json(response, 200, { cancelled: true })
      return json(response, 200, await openProjectOrUsd(selected, data.mode))
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  // 新建工程：成功后把当前工程路径 projectFile/projectDir 切换到新工程，返回 201。
  if (request.method === 'POST' && url.pathname === '/api/project/create') {
    try {
      const result = createProject(await body(request))
      projectFile = result.path
      projectDir = result.projectDir
      return json(response, 201, { ...result, path: windowsPath(result.path), projectDir: windowsPath(result.projectDir), projectPath: windowsPath(result.projectPath) })
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  // 另存为：复制工程到新目录并切换当前工程；随后在后台线程导出 project.usd，导出失败只在 usd 字段里报告，不影响另存成功。
  if (request.method === 'POST' && url.pathname === '/api/project/save-as') {
    try {
      const result = saveProjectAs(await body(request))
      projectFile = result.path
      projectDir = result.projectDir
      let usd
      try { usd = await exportProjectUsdInWorker(result.path, result.project) } catch (error) { usd = { error: error.message } }
      return json(response, 201, { ...result, path: windowsPath(result.path), projectDir: windowsPath(result.projectDir), projectPath: windowsPath(result.projectPath), usd })
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  // 篷布覆盖：以目标 OBJ 为基础在后台线程生成篷布网格，写入 models/<name>.obj（名称只允许字母/数字/_-.）。
  if (request.method === 'POST' && url.pathname === '/api/project/tarp-cover') {
    try {
      const data = await body(request)
      const { dir: projectDir } = requestProject(data.projectPath)
      const target = projectAssetPath(data.fileName, projectDir)
      if (extname(target).toLowerCase() !== '.obj' || !existsSync(target)) throw new Error(`找不到目标 OBJ：${data.fileName}`)
      const name = basename(String(data.name || '').trim())
      if (!/^[\p{L}\p{N}_\-.]+$/u.test(name)) throw new Error('篷布名称包含无效字符')
      // 读取目标 OBJ、生成篷布并写出在后台线程执行。
      const summary = await heavyTasks.run('tarp-cover', { target, outputPath: join(projectDir, 'models', `${name}.obj`), lift: data.lift, drape: data.drape })
      return json(response, 201, { ...summary, relativePath: `models/${name}.obj` })
    } catch (error) { return json(response, 400, { error: error.message }) }
  }
  // 导入 OBJ：只接受 .obj；清理并写出在后台线程完成，按工程目录分线程（key）串行，保证同一工程内命名不冲突。
  if (request.method === 'POST' && url.pathname === '/api/project/import-obj') {
    try {
      const data = await body(request)
      const { dir: projectDir } = requestProject(data.projectPath)
      const sourceName = basename(String(data.name || '').trim())
      const extension = extname(sourceName).toLowerCase()
      if (!sourceName || extension !== '.obj') throw new Error('只能导入 OBJ 文件')
      // 清理与写出（可达 80 MB）在后台线程执行；同一工程固定到同一线程，命名与写入不会交错。
      return json(response, 201, await heavyTasks.run('import-obj', { projectDir, sourceName, extension, content: data.content }, { key: projectDir }))
    } catch (error) { return json(response, 400, { error: error.message }) }
  }
  // 导入气象驱动文件（TXT/METEO/DAT/CSV，<= 20MB）到 <工程>/meteorology。
  // 文件名清洗为安全字符，重名则追加 _2、_3 …；返回相对路径供工程引用。
  if (request.method === 'POST' && url.pathname === '/api/project/import-meteo') {
    try {
      const data = await body(request)
      const { dir: projectDir } = requestProject(data.projectPath)
      const sourceName = basename(String(data.name || '').trim())
      const allowedExtensions = new Set(['.txt', '.meteo', '.dat', '.csv'])
      const extension = extname(sourceName).toLowerCase()
      if (!sourceName || !allowedExtensions.has(extension)) throw new Error('只能导入 TXT、METEO、DAT 或 CSV 气象文件')
      const content = String(data.content || '')
      if (!content.trim()) throw new Error('气象驱动文件为空')
      if (Buffer.byteLength(content, 'utf8') > 20 * 1024 * 1024) throw new Error('气象驱动文件超过 20MB')
      const meteorologyDir = join(projectDir, 'meteorology')
      mkdirSync(meteorologyDir, { recursive: true })
      const stem = sourceName.slice(0, -extension.length).replace(/[^\p{L}\p{N}_-]+/gu, '_').replace(/^_+|_+$/g, '') || 'meteorology'
      let name = `${stem}${extension}`
      for (let suffix = 2; existsSync(join(meteorologyDir, name)); suffix += 1) name = `${stem}_${suffix}${extension}`
      const path = join(meteorologyDir, name)
      writeFileSync(path, content, 'utf8')
      return json(response, 201, { path: windowsPath(path), name, relativePath: join('meteorology', name).replaceAll('\\', '/') })
    } catch (error) { return json(response, 400, { error: error.message }) }
  }
  // 导入 DEM（单波段 GeoTIFF 或 ESRI ASC，<= 64MB，base64 上传）到 <工程>/terrain。
  // 写盘后在后台线程检查文件元数据，并给出警告：经纬度坐标、缺少地理参考、像元类型不是 Float32/Int16；
  // 检查失败时删除刚写入的文件，避免留下无效 DEM。
  if (request.method === 'POST' && url.pathname === '/api/project/import-dem') {
    let importedPath = ''
    try {
      const data = await body(request)
      const targetProjectFile = data.projectPath ? resolveProjectFile(data.projectPath) : projectFile
      const targetProjectDir = targetProjectFile ? dirname(targetProjectFile) : projectDir
      if (!targetProjectDir || !targetProjectFile) throw new Error('请先新建或打开工程')
      const sourceName = basename(String(data.name || '').trim())
      const extension = extname(sourceName).toLowerCase()
      if (!sourceName || !new Set(['.tif', '.tiff', '.asc']).has(extension))
        throw new Error('DEM 仅支持单波段 GeoTIFF（TIF/TIFF）或 ESRI ASCII Grid（ASC）')
      const encoded = String(data.contentBase64 || '')
      if (!encoded || encoded.length > MAX_DEM_BASE64_CHARS) throw new Error('DEM 文件为空或超过 64MB')
      const content = Buffer.from(encoded, 'base64')
      if (!content.length || content.length > MAX_DEM_BYTES) throw new Error('DEM 文件为空或超过 64MB')
      const terrainDir = join(targetProjectDir, 'terrain')
      mkdirSync(terrainDir, { recursive: true })
      const stem = sourceName.slice(0, -extension.length).replace(/[^\p{L}\p{N}_-]+/gu, '_').replace(/^_+|_+$/g, '') || 'terrain'
      let name = `${stem}${extension}`
      for (let suffix = 2; existsSync(join(terrainDir, name)); suffix += 1) name = `${stem}_${suffix}${extension}`
      importedPath = join(terrainDir, name)
      writeFileSync(importedPath, content)
      const metadata = await heavyTasks.run('dem-inspect', { path: importedPath, extension })
      const warnings = []
      if (metadata.coordinateType === '经纬度坐标') warnings.push('源文件为经纬度坐标；建议重投影到米制坐标后再模拟')
      if (!metadata.georeferenced) warnings.push('文件未包含完整地理参考；整幅栅格将映射到三维场景范围')
      if (!['Float32', 'Int16'].includes(metadata.dataType)) warnings.push(`当前像元类型为 ${metadata.dataType}；建议使用 Float32 或 Int16`)
      return json(response, 201, {
        path: windowsPath(importedPath), name,
        relativePath: join('terrain', name).replaceAll('\\', '/'), metadata, warnings
      })
    } catch (error) {
      if (importedPath && existsSync(importedPath)) unlinkSync(importedPath)
      return json(response, 400, { error: error.message })
    }
  }
  // 查询已有 DEM 的元数据：相对路径按工程目录解析，只接受 .tif/.tiff/.asc；以文件路径为 key 在后台线程串行读取。
  if (request.method === 'POST' && url.pathname === '/api/project/dem-info') {
    try {
      const data = await body(request)
      const targetProjectFile = data.projectPath ? resolveProjectFile(data.projectPath) : projectFile
      const targetProjectDir = targetProjectFile ? dirname(targetProjectFile) : projectDir
      if (!targetProjectDir) throw new Error('请先新建或打开工程')
      const storedPath = normalizeHostPath(data.path).replace(/^"|"$/g, '')
      if (!storedPath) throw new Error('DEM 路径为空')
      const demPath = isAbsolute(storedPath) ? resolve(storedPath) : resolve(targetProjectDir, storedPath)
      const extension = extname(demPath).toLowerCase()
      if (!new Set(['.tif', '.tiff', '.asc']).has(extension))
        throw new Error('DEM 仅支持 TIF、TIFF 或 ASC')
      if (!existsSync(demPath) || !statSync(demPath).isFile()) throw new Error(`找不到 DEM：${demPath}`)
      return json(response, 200, toJsonBytes(await heavyTasks.run('dem-info', { path: demPath, extension }, { key: demPath })))
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  // 导入波谱文件（TXT/DAT/CSV，<= 5MB）到 <工程>/spectral；内容先经 normalizeSpectrumContent 规范化。
  if (request.method === 'POST' && url.pathname === '/api/project/import-spectrum') {
    try {
      const data = await body(request)
      const { dir: projectDir } = requestProject(data.projectPath)
      const sourceName = basename(String(data.name || '').trim())
      const allowedExtensions = new Set(['.txt', '.dat', '.csv'])
      const extension = extname(sourceName).toLowerCase()
      if (!sourceName || !allowedExtensions.has(extension)) throw new Error('只能导入 TXT、DAT 或 CSV 波谱文件')
      if (Buffer.byteLength(String(data.content || ''), 'utf8') > 5 * 1024 * 1024) throw new Error('波谱文件超过 5MB')
      const content = normalizeSpectrumContent(data.content)
      const spectralDir = join(projectDir, 'spectral')
      mkdirSync(spectralDir, { recursive: true })
      const stem = sourceName.slice(0, -extension.length).replace(/[^\p{L}\p{N}_-]+/gu, '_').replace(/^_+|_+$/g, '') || 'spectrum'
      let name = `${stem}${extension}`
      for (let suffix = 2; existsSync(join(spectralDir, name)); suffix += 1) name = `${stem}_${suffix}${extension}`
      const path = join(spectralDir, name)
      writeFileSync(path, content, 'utf8')
      return json(response, 201, { path: windowsPath(path), name, relativePath: join('spectral', name).replaceAll('\\', '/') })
    } catch (error) { return json(response, 400, { error: error.message }) }
  }
  // 只读取图像（PNG/JPG，<= 32MB）供编辑器纹理面板预览；路径必须在当前工程、内置 assets 或共享输入库 tests/inputs 内，且拒绝跨站请求。
  if (request.method === 'GET' && url.pathname === '/api/project/image') {
    try {
      // Read-only image access for the editor (texture palettes and previews).
      if (request.headers['sec-fetch-site'] === 'cross-site') throw new Error('拒绝跨站请求')
      const stored = String(url.searchParams.get('path') || '')
      const extension = extname(stored).toLowerCase()
      const types = { '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg' }
      if (!types[extension]) throw new Error('只能读取 PNG 或 JPG 图像')
      const context = url.searchParams.get('projectPath') ? requestProject(url.searchParams.get('projectPath')).dir : projectDir
      const path = projectAssetPath(stored, context || PROJECT_ROOT)
      if (!previewReadAllowed(path, context)) throw new Error('图像必须位于当前工程、Stream Studio assets 目录或共享输入库（tests/inputs）')
      if (!existsSync(path) || !statSync(path).isFile()) throw new Error(`找不到图像：${stored}`)
      if (statSync(path).size > 32 * 1024 * 1024) throw new Error('图像超过 32MB')
      response.writeHead(200, { 'Content-Type': types[extension], 'Cache-Control': 'no-cache' })
      return createReadStream(path).on('error', () => response.destroy()).pipe(response)
    } catch (error) { return json(response, 400, { error: error.message }) }
  }
  // 导入纹理（PNG/JPG/TIF，<= 32MB，base64）到 <工程>/textures；
  // 除扩展名外还校验文件头魔数（PNG、JPEG、TIFF 的 II*\0 / MM\0*），防止伪装文件。同名文件直接覆盖。
  if (request.method === 'POST' && url.pathname === '/api/project/import-texture') {
    try {
      const data = await body(request)
      const { dir: projectDir } = requestProject(data.projectPath)
      const sourceName = basename(String(data.name || '').trim())
      const extension = extname(sourceName).toLowerCase()
      if (!sourceName || !new Set(['.png', '.jpg', '.jpeg', '.tif', '.tiff']).has(extension)) throw new Error('纹理仅支持 PNG、JPG 或 TIF 图像')
      const content = Buffer.from(String(data.contentBase64 || ''), 'base64')
      if (!content.length || content.length > 32 * 1024 * 1024) throw new Error('纹理图像为空或超过 32MB')
      const signatures = { '.png': [0x89, 0x50, 0x4e, 0x47], '.jpg': [0xff, 0xd8, 0xff], '.jpeg': [0xff, 0xd8, 0xff] }
      const tiff = content.subarray(0, 4).equals(Buffer.from([0x49, 0x49, 0x2a, 0x00])) || content.subarray(0, 4).equals(Buffer.from([0x4d, 0x4d, 0x00, 0x2a]))
      const valid = signatures[extension] ? signatures[extension].every((byte, index) => content[index] === byte) : tiff
      if (!valid) throw new Error('文件内容与扩展名不符，请导入有效的 PNG/JPG/TIF 图像')
      const textureDir = join(projectDir, 'textures')
      mkdirSync(textureDir, { recursive: true })
      const stem = sourceName.slice(0, -extension.length).replace(/[^\p{L}\p{N}_-]+/gu, '_').replace(/^_+|_+$/g, '') || 'texture'
      const name = `${stem}${extension}`
      const path = join(textureDir, name)
      writeFileSync(path, content)
      return json(response, 201, { path: windowsPath(path), name, relativePath: `textures/${name}` })
    } catch (error) { return json(response, 400, { error: error.message }) }
  }
// 写实例分布文件：每行 `x y z scale rotation`（z 缺省 0、scale 缺省 1、rotation 为角度，缺省 0°），
  // 至多 100000 个实例，scale 必须 > 0；文件只能位于当前工程 positions/ 目录且为 .txt。
  if (request.method === 'POST' && url.pathname === '/api/project/distribution') {
    try {
      const data = await body(request)
      const { dir: projectDir } = requestProject(data.projectPath)
      if (!Array.isArray(data.instances) || !data.instances.length) throw new Error('实例分布不能为空')
      if (data.instances.length > 100000) throw new Error('单个 OBJ 最多支持 100000 个实例')
      const positionsDir = resolve(projectDir, 'positions')
      mkdirSync(positionsDir, { recursive: true })
      const safeName = basename(String(data.name || 'object')).replace(/\.[^.]+$/, '').replace(/[^\p{L}\p{N}_-]+/gu, '_') || 'object'
      const path = data.path ? projectAssetPath(data.path, projectDir) : join(positionsDir, `${safeName}_position.txt`)
      if (!sameResolvedPath(dirname(path), positionsDir) || extname(path).toLowerCase() !== '.txt') throw new Error('实例分布文件必须位于当前工程 positions 目录，且为 .txt 文件')
      const lines = data.instances.map((item, index) => {
        const values = [item.x, item.y, item.z ?? 0, item.scale ?? 1, item.rotation ?? 0].map(Number)
        if (!values.every(Number.isFinite) || values[3] <= 0) throw new Error(`第 ${index + 1} 个实例参数无效`)
        return values.join(' ')
      })
      writeFileSync(path, `${lines.join('\n')}\n`, 'utf8')
      return json(response, 200, { path: windowsPath(path), relativePath: projectStoredPath(path, projectDir), count: lines.length })
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  // 读取场景资源（OBJ 等，<= 80MB）：路径限制在当前工程、内置 assets 或共享输入库 tests/inputs 内；读文件与 JSON 序列化在后台线程完成。
  if (request.method === 'POST' && url.pathname === '/api/project/read') {
    try {
      const data = await body(request)
      const { dir: projectDir } = requestProject(data.projectPath)
      const path = projectAssetPath(data.path, projectDir)
      if (!existsSync(path) || !statSync(path).isFile()) throw new Error(`找不到场景资源：${path}`)
      if (!previewReadAllowed(path, projectDir)) throw new Error('只能读取当前工程、Stream Studio assets 目录或共享输入库（tests/inputs）中的资源')
      if (statSync(path).size > 80 * 1024 * 1024) throw new Error('预览资源超过 80MB，请使用简化模型')
      // 读文件与 JSON 序列化（OBJ 可达 80 MB）在后台线程执行。
      return json(response, 200, toJsonBytes(await heavyTasks.run('project-read', { path })))
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  // 保存工程：接受 data.project 对象或 data.content（JSON 文本），经 validateProject 校验后写盘，
  // 并把当前工程切换为该路径；随后导出 project.usd（失败只回报在 usd 字段里）。
  if (request.method === 'POST' && url.pathname === '/api/project/save') {
    try {
      const data = await body(request)
      const path = resolveProjectFile(data.path || data.projectPath || projectFile)
      // Save (not Save As) must stay inside the currently opened project folder;
      // Save As is the explicit route for choosing a new folder.
      // “当前工程”取界面打开的工程（projectPath，2026-12-05），没带时用服务端记录的。
      const currentDir = data.projectPath ? requestProject(data.projectPath).dir : projectDir
      if (currentDir && !realPathWithin(currentDir, path, true)) throw new Error('只能保存到当前工程目录；请使用“另存为”更改位置')
      let candidate = data.project
      if (!candidate) {
        try { candidate = JSON.parse(String(data.content || '')) }
        catch (error) { throw new Error(`project.json 格式错误：${error.message}`) }
      }
      const validation = validateProject(candidate)
      if (!validation.valid) throw new Error(validation.errors.join('；'))
      let project = validation.project
      ensureDefaultSceneAsset(project, dirname(path))
      project = writeProject(path, project)
      const content = stringifyProject(project)
      projectFile = path
      projectDir = dirname(path)
      let usd
      try { usd = await exportProjectUsdInWorker(path, project) } catch (error) { usd = { error: error.message } }
      return json(response, 200, { path: windowsPath(path), content, project, projectPath: windowsPath(path), usd })
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  // 运行前预检：读取工程并在后台线程统计三角面数、估算耗时等（runPreflight），不启动引擎。
  if (request.method === 'POST' && url.pathname === '/api/run/preflight') {
    try {
      const data = await body(request)
      data.mode = resolveSceneMode(data.mode)
      if (!modes.has(data.mode)) throw new Error('不支持的计算模式')
      const input = resolveProjectFile(data.inputPath || projectFile)
      const stored = readProject(input)
      const project = stored.project ? normalizeStoredProjectPaths(stored.project, dirname(input)) : null
      if (!project) throw new Error('无法读取工程配置')
      const validation = validateProject(project)
      if (!validation.valid) throw new Error(`工程配置不合法：${validation.errors.join('；')}`)
      // 三角面统计要整读 OBJ，历史耗时要遍历 runs/：在后台线程执行。
      json(response, 200, toJsonBytes(await heavyTasks.run('run-preflight', { input, project, mode: data.mode })))
    } catch (error) {
      json(response, 400, { error: error.message })
    }
    return
  }
  // 路由：启动一次 histream 引擎模拟（本文件最核心的分支）。输入：mode（引擎模式枚举）、
  // inputPath（工程 project.json，缺省为当前工程）、executable（引擎路径，经白名单校验）。
  // 步骤 1：互斥检查：正在重置/正在运行/正在准备时拒绝（runPreparing 覆盖异步准备阶段）。
  // 步骤 2：读取并规范化工程（不改写源工程），校验引擎存在。
  // 步骤 3：createIsolatedRun 建立隔离运行目录与 run-manifest，冻结输入与气象文件。
  // 步骤 4：后台线程生成运行时场景（实例边界筛选、预裁切、DEM 落地），复制到运行目录 input/。
  // 步骤 5：面元模式做规模预检；组装引擎命令行；spawn 引擎并建立超时、stdout/stderr 转发。
  // 步骤 6：引擎退出后 completeSceneRun 做结果后处理（面元影像由引擎写出，缺的节点由服务端兜底出图；
  //         ENVI → TIFF）、写最终状态并发 closed 事件。
  //         2026-12-15：删除不可达的 FacetEB 逐节点握手（FACET_STEP/FACET_ACK，streamFacetSteps 恒为 false）。
  // 失败：任何一步抛错都会清理运行时场景、终止已启动的进程，并把清单标为 failed。
  if (url.pathname.startsWith('/api/inversion3d/')) {
    const handled = await handleFacetInversion(request, response, url)
    if (handled !== false) return handled
  }
  if (url.pathname.startsWith('/api/retrieval/')) {
    const handled = await handleSceneRetrieval(request, response, url)
    if (handled !== false) return handled
  }
  if (request.method === 'POST' && url.pathname === '/api/run') {
    let runtimeScene = null
    let run = null
    // 三维引擎的纯 ASCII 路径别名（server/ascii-path.mjs）：spawn 前创建，引擎结束后释放。
    let asciiRun = null
    let ownsPreparation = false
    try {
      const data = await body(request)
      // 步骤 1：互斥检查。
      if (resettingProcesses) throw new Error('模拟环境正在重置，请稍后再运行')
      if (child) throw new Error('已有模拟任务正在运行')
      if (facetInversionActive()) throw new Error('三维反演正在运行，请等待完成或先停止')
      if (sceneRetrievalActive()) throw new Error('三维场景反演正在运行，请等待完成或先停止')
      // 准备阶段含异步哈希/复制，期间第二个 /api/run 不能穿过上面的 child 检查。
      if (runPreparing) throw new Error('已有模拟任务正在准备')
      runPreparationCanceled = false
      runPreparing = ownsPreparation = true
      // /api/stop and /api/reset set runPreparationCanceled while the input
      // directory is being frozen/copied.  Check it after every await so the
      // engine is never spawned for a canceled run.
      const assertPreparationActive = () => {
        if (runPreparationCanceled) throw new Error('模拟准备已取消')
      }
      data.mode = resolveSceneMode(data.mode)
      if (!modes.has(data.mode)) throw new Error('不支持的计算模式')
      const input = resolveProjectFile(data.inputPath || projectFile)
      const runProjectDir = dirname(input)
      projectFile = input
      projectDir = runProjectDir
      const stored = readProject(input)
      // Running must not migrate or rewrite the canonical source project.
      // Normalize path storage only in this invocation's in-memory copy.
      const project = stored.project ? normalizeStoredProjectPaths(stored.project, runProjectDir) : null
      if (!project) throw new Error('无法读取工程配置')
      const validation = validateProject(project)
      if (!validation.valid) throw new Error(`工程配置不合法：${validation.errors.join('；')}`)
      // 步骤 2：引擎路径只允许白名单内的 histream 可执行文件。
      const engine = allowedEngine(data.executable)
      if (!existsSync(engine)) throw new Error(`找不到 stream-engine：${windowsPath(engine)}`)
      // 2026-12-15：引擎段名（facetrt 等）用统一协议 normalizeSolverMode 求得，不再手工 slice(1).toLowerCase()。
      const mode = normalizeSolverMode(data.mode)
      const facetMode = data.mode === 'eFacetRT' || data.mode === 'eFacetEB'
      const referencedMaterials = new Set([
        project.configuration.scene?.background?.materialName,
        ...(project.configuration.objects?.items || []).flatMap(object =>
          [object.materialName, ...(object.meshes || []).map(mesh => mesh.materialName)])
      ])
      // 光伏过程文件依赖面元几何，即使可选过程输出关闭也需要保留。
      const keepThreeDimensionalResults = processOutputEnabled(stringifyProject(project), data.mode)
        || (data.mode === 'eFacetEB' && project.configuration.materials.some(material =>
          material.energyModel === 'photovoltaic' && referencedMaterials.has(material.name)))
      const transientResult = facetMode && !keepThreeDimensionalResults ? `.stream-transient-${data.mode}.json` : ''
      // 步骤 3：为本次运行创建独立运行目录并写 run-manifest（输入文件身份/哈希等细节见 createIsolatedRun）；
      // 随后把运行用工程副本的 outDir 与气象路径改写为该运行目录内的路径，使每次运行的输出互不覆盖。
      run = await createIsolatedRun(input, project, data.mode, engine)
      assertPreparationActive()
      // 清理超出保留策略的旧运行（默认保留最新 30 次、总量 ≤ 50 GB，见 server/run-retention.mjs）。
      // 在后台进行、失败只记日志；本次运行受保护，不会被清理。B2-1：只清理三维运行，不碰同目录下的影像运行。
      void pruneRunsInBackground({ runsDirectory: dirname(run.outputDir), protect: [run.runId, basename(run.outputDir)],
        // 将准备阶段消息推送到运行日志。
        kinds: SCENE_RUN_KINDS, notify: (text) => emit({ type: 'stdout', text }) })
      const runProject = structuredClone(project)
      runProject.mode = data.mode
      runProject.configuration.outDir = run.outputDir
      if (run.manifest.meteorology) runProject.configuration.meteo.path = run.meteoPath
      // 读 OBJ、实例筛选与预裁切、DEM 高程在后台线程执行（暂存目录由线程写出，cleanup 在本线程删除）。
      // 步骤 4：生成运行时场景；暂存目录名必须以 .histream-runtime- 开头且不在目标目录内，防止误复制。
      runtimeScene = await prepareRuntimeSceneInWorker(input, runProject, runProjectDir, mode, transientResult)
      assertPreparationActive()
      // Preserve generated placements and clipped OBJ files with the input;
      // cleanup removes only the temporary staging directory.
      const inputDirectory = join(run.outputDir, 'input')
      const stagingDirectory = dirname(runtimeScene.inputPath)
      if (!basename(stagingDirectory).startsWith(RUNTIME_SCENE_PREFIX) || pathWithin(stagingDirectory, inputDirectory)) {
        throw new Error('运行输入暂存目录无效或复制目标位于暂存目录内')
      }
      // 裁切后的 OBJ 与纹理可能很大：异步复制，避免长时间阻塞事件循环（SSE 进度、其他请求）。
      await cpAsync(stagingDirectory, inputDirectory, { recursive: true })
      assertPreparationActive()
      // 冻结的外部资源（OBJ/位置/光谱/纹理/DEM/大气 LUT）已在运行时场景里复制到 input/assets/。
      // 这里记录它们的哈希与文件身份：出图前用身份复核，事后可用哈希追溯本轮到底读了哪一版输入。
      const frozenAssets = []
      for (const asset of runtimeScene.frozenAssets || []) {
        // 共享库资源不复制，按原路径记录身份；工程内/用户外部文件才读 input/assets/ 下的副本。
        const sourcePath = asset.shared ? normalizeHostPath(asset.original) : join(inputDirectory, String(asset.path))
        const identity = await fileIdentityAsync(sourcePath)
        if (!identity) throw new Error(`运行时资源不可读：${windowsPath(sourcePath)}`)
        frozenAssets.push({
          ...(asset.shared ? { shared: true } : { path: String(asset.path) }),
          original: windowsPath(asset.original), bytes: identity.bytes, sha256: identity.sha256,
          stamp: fileStamp(sourcePath)?.key || ''
        })
      }
      if (frozenAssets.length) {
        const shared = frozenAssets.filter((asset) => asset.shared).length
        writeRunManifest(run, { frozenAssets })
        emit({ type: 'stdout', text: `已登记 ${frozenAssets.length} 个运行输入（${shared} 个共享库原地引用，${frozenAssets.length - shared} 个复制到运行目录）` })
      }
      assertPreparationActive()
      const runInput = join(inputDirectory, SEPROJECT_FILE)
      if (run.manifest.meteorology) {
        const frozenMeteo = join(inputDirectory, 'meteo.txt')
        await copyFileAsync(run.meteoPath, frozenMeteo)
        const frozenProject = JSON.parse(readFileSync(runInput, 'utf8'))
        frozenProject.modes[mode].configuration.meteo.path = 'meteo.txt'
        writeFileSync(runInput, stringifyEngineProject(frozenProject.mode, frozenProject.modes), 'utf8')
        run.manifest.meteorology.snapshot = await fileIdentityAsync(frozenMeteo)
        if (run.manifest.meteorology.snapshot?.sha256 !== run.manifest.meteorology.sha256) {
          throw new Error(`气象文件在准备运行期间被修改，本轮已取消：${windowsPath(run.meteoPath)}`)
        }
      }
      writeRunManifest(run, { runtimeInput: await fileIdentityAsync(runInput), inputDirectory })
      assertPreparationActive()
      emit({
        type: 'stdout',
        text: `实例边界筛选：原始 ${runtimeScene.total.toLocaleString('zh-CN')} 个，保留 ${runtimeScene.kept.toLocaleString('zh-CN')} 个，完整包围盒在域外跳过 ${runtimeScene.excluded.toLocaleString('zh-CN')} 个；跨界对象仅计算域内部分${runtimeScene.clippedObjects ? `；预裁切 ${runtimeScene.clippedObjects} 个单实例 OBJ，三角面 ${runtimeScene.sourceTriangles.toLocaleString('zh-CN')} → ${runtimeScene.retainedTriangles.toLocaleString('zh-CN')}` : ''}${runtimeScene.invalid ? `，忽略无效记录 ${runtimeScene.invalid.toLocaleString('zh-CN')} 条` : ''}${runtimeScene.grounded ? `；${runtimeScene.grounded} 个车辆实例已落地` : ''}`
      })
      // 步骤 5：向前端输出准备阶段摘要；面元模式（FacetRT/FacetEB）另做三角面规模预检。
      for (const line of runtimeScene.textureSummary || []) emit({ type: 'stdout', text: `表面分类/开孔率纹理：${line}` })
      if (facetMode) {
        // 统计三角面数与面元/像元比需要整读 OBJ，在后台线程执行。
        const { estimate, pixelNote } = await heavyTasks.run('facet-scale', { project: runtimeScene.project, inputDirectory, mode: data.mode })
        emit({ type: 'stdout', text: `面元规模预检：约 ${estimate.total.toLocaleString('zh-CN')} 个三角面` })
        if (pixelNote) emit({ type: 'stdout', text: pixelNote })
      }
      const args = [engineRuntimePath(runInput, engine)]
      const radiosityJsonPath = facetMode ? join(run.outputDir, transientResult || `${mode}.json`) : ''
      const control = runProject.configuration.control
      // Match the engine's environment override and exact native CPU opt-in.
      const backendChoice = facetMode
        ? (envSetting('STREAM_ENGINE_FACET_BACKEND', 'HISTREAM_FACET_BACKEND') || control.facetBackend).trim()
        : envSetting('STREAM_ENGINE_COMPUTE_BACKEND', 'HISTREAM_COMPUTE_BACKEND') || control.computeBackend
      const computeBackend = !facetMode && backendChoice === 'native-cpu' ? 'native-cpu'
        : ['cpu', 'auto'].includes(backendChoice.toLowerCase()) ? backendChoice.toLowerCase() : 'gpu'
      const startedAt = Date.now()
      // Last cancellation point before the engine process exists.  /api/stop
      // during preparation only flips runPreparationCanceled; no child PID is
      // available to kill yet.
      assertPreparationActive()
      // 启动引擎。三维引擎不需要 stdin；running.sceneRun 保存运行标识，供 /api/events 状态与停止/重置使用。
      const workingDirectory = facetMode ? dirname(engine) : runProjectDir
      // 2026-12-11 起 FacetEB 的传感器影像由引擎逐节点自己写出（GPU，失败回退 CPU）。
      // 2026-12-15：逐节点握手（streamFacetSteps 恒为 false）已删除；某节点引擎没出成图时引擎写 .facet_steps/energy_T=<token>.bin，
      //   由收尾步骤 2 逐节点用 JS 兜底出图。环境变量仍显式写 0，防止外部设置的 STREAM_ENGINE_FACET_STEP_SYNC=1 让引擎等待 ACK。
      // 三维引擎在 Windows 上按本地代码页读路径：工程/输出/引擎目录含非 ASCII 字符时，给引擎一个纯 ASCII 的 junction 别名
      // （server/ascii-path.mjs；STREAM_STUDIO_ASCII_ALIAS=0 关闭）。路径全是 ASCII 时 asciiRun.engine/args/cwd 就是原值，
      // 什么都不会创建或改写；创建失败则沿用原路径并在运行日志给一条警告。服务端自己始终使用真实路径。
      asciiRun = prepareAsciiRun({ mode: data.mode, engine, args, cwd: workingDirectory, runDir: run.outputDir, runInput,
        // 沿用标准输出通道转发运行警告。
        sharedRoots: SHARED_ASSET_ROOTS, identify: fileIdentity, warn: (text) => emit({ type: 'stdout', text }) })
      child = spawn(asciiRun.engine, asciiRun.args, { cwd: asciiRun.cwd, windowsHide: true,
        env: { ...process.env, STREAM_ENGINE_FACET_STEP_SYNC: '0' },
        stdio: ['ignore', 'pipe', 'pipe'] })
      childExecutable = engine
      const running = child
      running.sceneRun = { runId: run.runId, outputDir: windowsPath(run.outputDir), startedAt, mode: data.mode }
      // 引擎结束（close）后恢复冻结工程里的真实路径并释放别名；该监听器先于下面的收尾逻辑注册，
      // 所以结果后处理看到的始终是真实路径与恢复后的工程哈希。
      asciiRun.attach(running, { onRestore: ({ runtimeInput, record }) => {
        writeRunManifest(run, { ...(runtimeInput ? { runtimeInput } : {}), ...(record ? { asciiAlias: record } : {}) })
      } })
      // manifest 里的 command 与路径始终是真实路径；asciiAlias 记录别名与真实路径的对应，供排查。
      // 运行期间冻结工程里是别名路径，runtimeInput 暂记其哈希（frozenRunInputProblems 按磁盘文件复核），结束后恢复。
      writeRunManifest(run, { status: 'running', pid: running.pid, command: [engine, ...args], computeBackend,
        ...(asciiRun.runtimeInput ? { runtimeInput: asciiRun.runtimeInput } : {}), ...(asciiRun.record ? { asciiAlias: asciiRun.record } : {}) })
      // 超时计时器：runTimeRemaining 记录剩余毫秒；引擎结束后 pauseRunTimer 停止计时，
      // 使超时只统计引擎自身执行时间（结果后处理不计入，与用户手册一致）。到点用 taskkill /T /F 终止整棵进程树。
      // 单次运行硬超时：到点终止整棵进程树，并按超时结束（结果不完整）。
      const runTimeoutMs = projectRunTimeoutMs(project)
      let runTimer = null, runTimerStartedAt = 0, runTimeRemaining = runTimeoutMs
      // 仅对仍在运行的引擎发出停止请求。
      const killRunningEngine = () => {
        if (running.sceneFinished || running.exitCode !== null || running.signalCode !== null) return
        // 引擎尚未退出时强制停止，忽略并发退出。
        const forceKill = () => { try { if (!running.sceneFinished) running.kill('SIGKILL') } catch {} }
        try {
          if (process.platform === 'win32') {
            // taskkill can exit non-zero (already gone, denied); fall back to
            // killing the direct child instead of leaving it running.
            spawn('taskkill', ['/pid', String(running.pid), '/T', '/F'], { windowsHide: true })
              .on('error', forceKill)
              .on('close', (code) => { if (code !== 0) forceKill() })
          } else forceKill()
        } catch { forceKill() }
      }
      // 到期后记录超时状态并触发终止逻辑。
      const onRunTimeout = () => {
        runTimer = null
        if (running.sceneTimedOut) return
        running.sceneTimedOut = true
        emit({ type: 'error', text: `运行超过 ${runTimeoutLabel(runTimeoutMs)}，已终止` })
        killRunningEngine()
      }
      // 按剩余预算恢复计时，避免创建重复定时器。
      const resumeRunTimer = () => {
        if (runTimer || running.sceneTimedOut || running.sceneFinished) return
        runTimerStartedAt = Date.now()
        runTimer = setTimeout(onRunTimeout, Math.max(0, runTimeRemaining))
        if (typeof runTimer.unref === 'function') runTimer.unref()
      }
      // 暂停计时并扣除已经使用的运行时长。
      const pauseRunTimer = () => {
        if (!runTimer) return
        clearTimeout(runTimer)
        runTimer = null
        runTimeRemaining -= Date.now() - runTimerStartedAt
      }
      resumeRunTimer()
      emit({ type: 'started', pid: running.pid, runId: run.runId, outputDir: windowsPath(run.outputDir), command: `"${windowsPath(engine)}" ${args.map((item) => `"${windowsPath(item)}"`).join(' ')}` })
      running.stdout.setEncoding('utf8')
      running.stderr.setEncoding('utf8')
      // engine:true marks raw engine stdout; the client re-assembles lines
      // split across chunks before parsing PROGRESS / diagnostics records.
      // 引擎打印的路径（RESULT、diagnostics=、报错信息）可能是别名路径：入日志前先映射回真实路径
      // （没有别名时映射器是恒等的，输出与原来逐块一致；有别名时按行缓冲，避免路径被拆在两个数据块里）。
      const mapEngineStdout = asciiRun.mapper(), mapEngineStderr = asciiRun.mapper()
      const backendTracker = createBackendTracker() // 引擎报告的实际计算后端（STREAM_ENGINE_BACKEND 行）
      // 引擎写出的面元传感器影像（FACET_IMAGE<TAB>文件名，相对结果目录；2026-12-11 起由引擎出图）。
      const engineImages = []
      let engineImageBuffer = ''
      // 拼接分块输出，按完整行识别引擎生成的影像。
      const collectEngineImages = (text, flush = false) => {
        engineImageBuffer += text || ''
        const lines = engineImageBuffer.split(/\r?\n/)
        engineImageBuffer = flush ? '' : lines.pop()
        for (const line of lines) if (line.startsWith('FACET_IMAGE\t')) engineImages.push(line.slice('FACET_IMAGE\t'.length).trim())
      }
      running.stdout.on('data', (chunk) => { const text = mapEngineStdout.push(chunk.toString()); backendTracker.push(text); if (facetMode) collectEngineImages(text); if (text) emit({ type: 'stdout', text, engine: true }) })
      running.stderr.on('data', (chunk) => { const text = mapEngineStderr.push(chunk.toString()); if (text) emit({ type: 'stderr', text }) })
      running.stdout.once('end', () => { const text = mapEngineStdout.flush(); backendTracker.push(text); backendTracker.flush(); if (facetMode) collectEngineImages(text, true); if (text) emit({ type: 'stdout', text, engine: true }) })
      running.stderr.once('end', () => { const text = mapEngineStderr.flush(); if (text) emit({ type: 'stderr', text }) })
      // 2026-12-15：stepOutputError 为致命错误（参数用法错误、出图被停止等）；failedStepExports 为兜底出图失败的节点数
      //   （逐节点握手已删除，见收尾步骤 2）。
      let stepOutputError = null, failedStepExports = 0
      // 收尾/出图过程中的非致命问题（健壮优先，2026-12-05）：
      //   imageWarnings 某个节点/视角没出成图（数据保留）→ closed.warnings；
      //   bookkeepingWarnings 清单、统计表、冻结输入复核等附带步骤的问题 → closed.runWarnings。
      const imageWarnings = [], bookkeepingWarnings = []
      // 每条警告只登记和推送一次。
      const warnOnce = (list, text) => {
        if (list.includes(text)) return
        list.push(text)
        emit({ type: 'stdout', text: `警告：${text}` })
      }
      running.on('error', (error) => {
        running.sceneSpawnError = error
        pauseRunTimer()
        runtimeScene?.cleanup()
        try { writeRunManifest(run, { status: 'failed', finishedAt: new Date().toISOString(), error: error.message }) } catch {}
        if (!running.sceneReset) {
          emit({ type: 'error', text: error.message })
          emit({ type: 'closed', code: ENGINE_EXIT.failed, signal: null, status: 'failed', runId: run.runId, outputDir: windowsPath(run.outputDir), elapsed: Date.now() - startedAt, error: error.message })
        }
        if (!running.pid && child === running) { child = null; childExecutable = '' }
      })
      // 引擎退出后的收尾流程（close 事件触发，异步执行；期间 child 仍指向本次运行，界面保持“运行中”）：
      // 步骤 1：被“重置”终止则只写 stopped 并清理。
      // 步骤 2：面元模式：引擎已写出影像时，只对引擎没出成图的节点逐节点兜底出图（2026-12-15）；
      //         引擎完全没写出影像时，在一次性后台线程把面元 JSON 转成 TIFF（sensor.image = false 时跳过）；
      // 步骤 3：其他模式把 ENVI 结果转成 TIFF（逐文件报告失败，全部失败才算失败）；
      // 步骤 4：汇总节点完成情况和审计记录，确定最终状态，
      //         写入清单并发 closed 事件，最后清理运行时场景。
      const completeSceneRun = async (code, signal) => {
        if (running.sceneSpawnError && !running.pid) {
          running.sceneFinished = true
          pauseRunTimer()
          runtimeScene?.cleanup()
          if (child === running) { child = null; childExecutable = '' }
          return
        }
        running.sceneFinished = true
        pauseRunTimer()
        if (running.facetWorker) void running.facetWorker.terminate()
        // 将重置中的运行标为已停止并更新清单。
        const finishReset = () => {
          writeRunManifest(run, { status: 'stopped', finishedAt: new Date().toISOString(), completed: { ...run.manifest.completed, products: runProductPaths(run.outputDir) } })
          runtimeScene?.cleanup()
          if (child === running) child = null
          if (!child) childExecutable = ''
        }
        if (running.sceneReset) return finishReset()
        // 设备故障后体元引擎可能已从 GPU 切到原生 CPU；按最终执行者处理 GeoTIFF 与节点状态。
        backendTracker.flush()
        const computeDevice = backendTracker.result()
        const nativeCpu = computeDevice?.implementation === 'native-cpu' || computeBackend === 'native-cpu'
        const nativeVoxelEb = nativeCpu && data.mode === 'eVoxelEB'
        const voxelNodes = data.mode === 'eVoxelEB' ? voxelEbNodeDiagnostics(run.outputDir, run.manifest.requested.nodes) : null
        let nativeRun = null
        if (data.mode === 'eFacetEB') {
          try { nativeRun = JSON.parse(readFileSync(join(run.outputDir, 'faceteb_run.json'), 'utf8')) } catch {}
        }
        const energyVerification = nativeRun?.energyVerification
        const auditMismatch = code === ENGINE_EXIT.resources && energyVerification?.status === 'MISMATCH'
        const nonConverged = code === ENGINE_EXIT.nonConverged && (data.mode === 'eFacetEB' || nativeVoxelEb ||
          voxelNodes?.completed.some(node => node.convergenceStatus === 'warning'))
        const convergenceAborted = code === ENGINE_EXIT.convergenceAborted && isEnergyBalanceMode(data.mode)
        if (code === ENGINE_EXIT.usage && !stepOutputError) {
          stepOutputError = new Error(`引擎参数用法错误（退出码 ${ENGINE_EXIT.usage}）：请检查引擎版本是否支持模式 ${data.mode}`)
          emit({ type: 'error', text: stepOutputError.message })
        }
        let finalCode = stepOutputError ? ENGINE_EXIT.failed : code
        if (running.sceneTimedOut && finalCode == null) finalCode = ENGINE_EXIT.failed
        const postprocess = !stepOutputError && !running.sceneStopped && !running.sceneTimedOut &&
          (code === ENGINE_EXIT.ok || nonConverged || auditMismatch || convergenceAborted)
        // 引擎中途失败（崩溃、设备丢失等；不含用户停止、超时与参数用法错误）：状态仍是 failed，
        // 但此前已经写出的节点结果要保留并转成 TIFF，而不是整次运行什么都看不到（健壮优先）。
        const engineFailed = !postprocess && !stepOutputError && !running.sceneStopped && !running.sceneTimedOut &&
          code != null && code !== ENGINE_EXIT.usage
        // 面元结果诊断必须在 JSON 被清理（非保留三维结果时）之前读取。
        let runWarnings = []
        if (postprocess && radiosityJsonPath) {
          try { runWarnings = facetResultWarnings(run.outputDir, radiosityJsonPath) } catch {}
          for (const warning of runWarnings) emit({ type: 'stdout', text: `提示：${warning}` })
        }
        const facetMayHaveResults = convergenceAborted ? Boolean(nativeRun?.completed?.length) && existsSync(radiosityJsonPath)
          : !auditMismatch || existsSync(radiosityJsonPath)
        // 出图失败或被停止时保留面元结果（JSON + 旁路 .bin），不再删除引擎刚算完的结果（2026-12-05）。
        let retainedFacetResult = ''
        // 仅在无需保留三维结果时清理临时面元产物。
        const removeTransientFacetResult = () => {
          if (keepThreeDimensionalResults || !existsSync(radiosityJsonPath)) return
          try { removeFacetResult(radiosityJsonPath) } catch (error) {
            warnOnce(bookkeepingWarnings, `临时面元结果未能删除（不影响结果）：${error.message}`)
          }
        }
        // 2026-12-15：sensor.image === false 时不启动 facet-tiff 兜底任务（它会整读可能数 GB 的面元结果却不出任何图；
        //   FacetEB 过程量由引擎自己写出）。读不到运行工程时按“要出图”处理（健壮优先）。
        let sensorImageEnabled = true
        if (radiosityJsonPath) {
          try { sensorImageEnabled = projectFromSource(readFileSync(runInput, 'utf8'), data.mode).configuration.sensor.image !== false } catch {}
        }
        // 2026-12-11 起引擎自己写出面元影像（FACET_IMAGE 记录）。
        // 2026-12-15：引擎只给没出成图的节点写 .facet_steps/energy_T=<token>.bin（facetrtcore.cpp writeNodeRecords）。
        //   这些剩余节点逐个走旧 JS 兜底出图（复用常驻出图线程，几何只解析一次）；全部节点都有影像时才直接删除面元几何，
        //   仍有节点没出成图时保留几何（离开它 energy_T=*.bin 无法再出图）。
        if (postprocess && radiosityJsonPath && engineImages.length) {
          const timing = isEnergyBalanceMode(data.mode) ? ' 个逐时间 TIFF' : ' 个 TIFF'
          emit({ type: 'stdout', text: '引擎已生成 ' + engineImages.length + timing })
          const stepDirectory = join(dirname(radiosityJsonPath), '.facet_steps')
          let stepFiles = []
          try { stepFiles = readdirSync(stepDirectory).filter((name) => /^energy_T=.+\.bin$/i.test(name)) } catch {}
          const nodeRecords = Array.isArray(nativeRun?.completed) ? nativeRun.completed : []
          const leftovers = []
          for (const record of nodeRecords) {
            if (!Number.isInteger(record?.node) || typeof record.token !== 'string' || !Number.isFinite(Number(record.julianTime))) continue
            if (!stepFiles.includes(`energy_T=${record.token}.bin`)) continue
            leftovers.push({ node: record.node, token: record.token, julianTime: Number(record.julianTime),
              ...(Number.isFinite(Number(record.solarZenith)) && Number.isFinite(Number(record.solarAzimuth))
                ? { solarZenith: Number(record.solarZenith), solarAzimuth: Number(record.solarAzimuth) } : {}) })
          }
          // 运行索引里找不到对应节点记录的节点文件无法出图（缺时间与太阳角），计为未出图。
          const orphanSteps = stepFiles.length - leftovers.length
          let unrendered = orphanSteps
          if (orphanSteps > 0) warnOnce(imageWarnings, `${orphanSteps} 个节点文件在运行索引中没有对应记录，无法由服务端补出影像，已保留在 .facet_steps`)
          if (leftovers.length && sensorImageEnabled) {
            emit({ type: 'stdout', text: `提示：${leftovers.length} 个节点引擎没有写出传感器影像，改由服务端逐节点出图（旧方式）` })
            for (const problem of frozenRunInputProblems(run.manifest, runInput)) warnOnce(bookkeepingWarnings, problem)
            for (let index = 0; index < leftovers.length; index += 1) {
              const step = leftovers[index]
              if (running.sceneReset || running.sceneStopped) { unrendered += leftovers.length - index; break }
              const exportStartedAt = Date.now()
              try {
                const result = await watchPostprocess(running, exportFacetStep(running, radiosityJsonPath, runInput, step),
                  'facet-step', `节点 ${step.node + 1} 出图`, step.node)
                emit({ type: 'stdout', text: `节点 ${step.node + 1} 已由服务端保存 ${result.tifPaths.length} 个 TIFF（出图 ${((Date.now() - exportStartedAt) / 1000).toFixed(2)} s）：${step.token}` })
              } catch (error) {
                unrendered += 1
                failedStepExports += 1
                warnOnce(imageWarnings, `节点 ${step.node + 1}（${step.token}）出图失败，该节点数据已保留在 .facet_steps\\energy_T=${step.token}.bin：${error.message}`)
                // 出图超时说明出图线程卡住：其余节点不再尝试，全部保留。
                if (error.code === 'POSTPROCESS_TIMEOUT') { unrendered += leftovers.length - index - 1; break }
              }
            }
            // 关闭本次运行的常驻出图线程（退出事件会把 service 标为 dead）。
            const service = running.facetStepService
            if (service && !service.dead) void service.worker.terminate().catch(() => {})
            if (running.sceneReset) return finishReset()
          } else if (leftovers.length) unrendered += leftovers.length
          if (unrendered > 0 && existsSync(radiosityJsonPath) && isRadiosityResultFile(radiosityJsonPath)) retainedFacetResult = radiosityJsonPath
          else if (unrendered === 0) removeTransientFacetResult()
        }
        if (postprocess && radiosityJsonPath && facetMayHaveResults && !engineImages.length && !sensorImageEnabled) {
          // 2026-12-15：不出图：跳过兜底任务，只按需删除临时面元结果。
          emit({ type: 'stdout', text: '提示：传感器影像输出已关闭（sensor.image = false），不生成面元影像' })
          removeTransientFacetResult()
        }
        if (postprocess && radiosityJsonPath && facetMayHaveResults && !engineImages.length && sensorImageEnabled) {
          let imagesWritten = false
          try {
            for (const problem of frozenRunInputProblems(run.manifest, runInput)) warnOnce(bookkeepingWarnings, problem)
            // 兜底：引擎没写出影像（旧引擎、成像初始化失败等）时由服务端按旧方式出图（保留一个版本）。
            emit({ type: 'stdout', text: '提示：引擎没有写出传感器影像，改由服务端出图（旧方式）' })
            // 读面元 JSON 与出图在一次性后台线程中执行，期间其他请求照常响应；“停止”会终止该线程。
            const tif = await runPostprocessTask(running, 'facet-tiff', { jsonPath: radiosityJsonPath, inputPath: runInput, mode: data.mode })
            imagesWritten = true
            if (tif.tifPaths.length) {
              const timing = isEnergyBalanceMode(data.mode) ? ' 个逐时间 TIFF' : ' 个 TIFF'
              emit({ type: 'stdout', text: '已生成 ' + tif.tifPaths.length + timing + '（' + tif.width + ' × ' + tif.height + '，' + tif.bands + ' 波段）' })
            }
            if (tif.processPaths.length) emit({ type: 'stdout', text: '已保存 ' + tif.processPaths.length + ' 个时间节点索引' })
          } catch (error) {
            if (running.sceneStopped) {
              finalCode = 1
              stepOutputError = new Error('结果影像生成已被停止')
              if (!running.sceneReset) emit({ type: 'error', text: stepOutputError.message })
            } else if (existsSync(radiosityJsonPath) && isRadiosityResultFile(radiosityJsonPath)) {
              // 引擎已经算完且面元结果可读：出图失败只降级为警告，结果保留在运行目录里（可在三维结果中查看）。
              warnOnce(imageWarnings, `结果影像生成失败，面元结果已保留为 ${basename(radiosityJsonPath)}（可在三维结果中查看）：${error.message}`)
            } else {
              // 面元结果本身不可读：没有可保留的结果，仍按失败处理。
              finalCode = 1
              stepOutputError = error
              if (!running.sceneReset) emit({ type: 'error', text: `结果影像生成失败：${error.message}` })
            }
          } finally {
            if (imagesWritten) removeTransientFacetResult()
            else if (existsSync(radiosityJsonPath) && isRadiosityResultFile(radiosityJsonPath)) retainedFacetResult = radiosityJsonPath
          }
          if (running.sceneReset) return finishReset()
        }
        // 步骤 3：转换 ENVI 结果。原生 CPU 后端直接写出 TIFF。
        let conversionWarnings = []
        if ((postprocess || engineFailed) && !radiosityJsonPath && !nativeCpu) {
          try {
            // ENVI→TIFF failures are reported per file instead of being dropped
            // silently; the run keeps its status unless no image converted at all.
            // 转换在一次性后台线程中执行。
            if (engineFailed) emit({ type: 'stdout', text: '引擎中途失败，正在整理已写出的结果…' })
            const conversion = await runPostprocessTask(running, 'envi-convert', { directory: run.outputDir, mode: data.mode })
            conversionWarnings = conversion.failures.map(({ file, reason }) => `${file}：${reason}`)
            for (const warning of conversionWarnings) emit({ type: 'error', text: `ENVI 结果转换 TIFF 失败（原始文件已保留）：${warning}` })
            // 引擎已经失败时，转换全部失败只作警告，不能用它盖掉引擎自己的失败原因。
            if (conversion.failures.length && !conversion.converted.length && !engineFailed) {
              throw new Error(`全部 ${conversion.failures.length} 个 ENVI 结果均未能转换为 TIFF`)
            }
          }
          catch (error) {
            if (engineFailed) emit({ type: 'error', text: `整理已写出的结果时出错：${error.message}` })
            else { finalCode = 1; stepOutputError = running.sceneStopped ? new Error('ENVI 结果转换已被停止') : error }
          }
          if (running.sceneReset) return finishReset()
        }
        const facetNodes = Array.isArray(nativeRun?.completed) ? nativeRun.completed : null
        if (facetNodes) run.manifest.computedNodes = facetNodes
        if (nativeVoxelEb || voxelNodes?.completed.length || voxelNodes?.failed.length) run.manifest.completed.nodes = voxelNodes.completed
        else if (facetNodes && (postprocess || engineFailed) && !stepOutputError) run.manifest.completed.nodes = facetNodes
        else if (!facetNodes && finalCode === ENGINE_EXIT.ok && postprocess) {
          run.manifest.completed.nodes = run.manifest.requested.nodes.map(node => ({ node, completionSource: 'engine-exit' }))
        }
        const completedNodeCount = run.manifest.completed.nodes.length || (finalCode === ENGINE_EXIT.ok && !isEnergyBalanceMode(data.mode) ? 1 : 0)
        run.manifest.completed.nodeCount = completedNodeCount
        const status = running.sceneTimedOut ? 'timeout' : running.sceneStopped ? 'stopped'
          : stepOutputError ? 'failed' : convergenceAborted ? 'convergence_aborted' : auditMismatch ? 'audit_mismatch' : nonConverged ? 'non_converged'
          : finalCode === ENGINE_EXIT.ok ? 'completed' : 'failed'
        let products = []
        try { products = runProductPaths(run.outputDir) } catch (error) { warnOnce(bookkeepingWarnings, `结果文件列表读取失败：${error.message}`) }
        // 2026-12-15：LiDAR / 毫米波点云产物（.las 等）也算作结果（界面暂不展示，但不能判为“无结果”）；
        //   mmwave_ra_fNNN.tif 属于点云产物，不计入 hasImages（界面不会列出它）。
        let pointCloudNames = []
        try { pointCloudNames = pointCloudPrefixes(run.outputDir) } catch {}
        // 只把顶层匹配文件识别为点云产品。
        const isPointCloudProduct = (path) => !path.includes('/') && isPointCloudProductName(path, pointCloudNames)
        const hasImages = products.some(path => /\.tiff?$/i.test(path) && !isPointCloudProduct(path))
        const hasGeometry = Boolean(radiosityJsonPath && (keepThreeDimensionalResults || retainedFacetResult) && isRadiosityResultFile(radiosityJsonPath))
        const hasPointCloud = products.some(isPointCloudProduct)
        const hasResults = hasImages || hasGeometry || hasPointCloud
        const convergenceStatus = isEnergyBalanceMode(data.mode)
          ? convergenceAborted ? 'aborted' : nonConverged ? 'warning' : finalCode === ENGINE_EXIT.ok ? 'passed' : undefined
          : undefined
        const convergenceStoppedNode = convergenceAborted ? nativeRun?.stopped || voxelNodes?.failed[0] : undefined
        // 超过 maxUnconvergedFraction 的节点：引擎（2026-12-01 起）只标注、不中止；这里汇总成节点序号列表，界面据此提示“结果可疑”。
        const exceededNodes = (run.manifest.completed.nodes || [])
          .filter(node => node?.exceedsMaxUnconvergedFraction === true && Number.isInteger(node.node)).map(node => node.node)
        // 2026-12-09：开 MOST 时的稳定度收敛控制（引擎诊断新字段，不用“迭代数 == 预算”推断）：FacetEB 节点记录
        //   stabilityFrozenPhase（超出 iterationBudget 后冻结 1/L 只闭合温度）、iterationLimit、stabilityUnconvergedColumns；
        //   VoxelEB stability.bracketFallbackIterations（1/L 括号法回退轮数）。只汇总并提示，不改变运行状态。
        const stabilityFallbackNodes = [...(facetNodes || []), ...(voxelNodes?.completed || [])]
          .filter(node => Number.isInteger(node?.node) && (node.stabilityFrozenPhase === true || Number(node.bracketFallbackIterations) > 0))
          .map(node => ({ node: node.node,
            ...(node.stabilityFrozenPhase === true ? { stabilityFrozenPhase: true, iterationLimit: node.iterationLimit, stabilityUnconvergedColumns: node.stabilityUnconvergedColumns } : {}),
            ...(Number(node.bracketFallbackIterations) > 0 ? { bracketFallbackIterations: node.bracketFallbackIterations } : {}) }))
        if (stabilityFallbackNodes.length) {
          const facetFrozen = stabilityFallbackNodes.filter(node => node.stabilityFrozenPhase)
          const voxelBracket = stabilityFallbackNodes.filter(node => node.bracketFallbackIterations > 0)
          emit({ type: 'stdout', text: `稳定度收敛：${facetFrozen.length ? `${facetFrozen.length} 个节点超出耦合迭代预算后冻结 1/L 继续闭合温度（节点 ${facetFrozen.map(node => node.node + 1).join('、')}）` : ''}${facetFrozen.length && voxelBracket.length ? '；' : ''}${voxelBracket.length ? `${voxelBracket.length} 个节点用了 1/L 括号法回退（节点 ${voxelBracket.map(node => node.node + 1).join('、')}，最多 ${Math.max(...voxelBracket.map(node => node.bracketFallbackIterations))} 轮）` : ''}；是否收敛以各节点的收敛判据为准` })
        }
        const diagnostics = {
          computeBackend: nativeCpu ? 'native-cpu' : computeBackend,
          ...(computeDevice?.fallback ? { requestedComputeBackend: computeBackend } : {}),
          ...(computeDevice ? { computeDevice } : {}),
          ...(convergenceStatus ? { convergenceStatus } : {}),
          ...(engineFailed && hasResults ? { partialResults: true } : {}),
          ...(convergenceStoppedNode ? { convergenceStoppedNode } : {}),
          ...(exceededNodes.length ? { exceededNodes } : {}),
          ...(stabilityFallbackNodes.length ? { stabilityFallbackNodes } : {}),
          ...(energyVerification?.status ? { energyVerification } : {}),
          ...(nativeVoxelEb || voxelNodes?.failed.length ? { failedNodes: voxelNodes.failed } : {}),
          ...(running.scenePostprocessTimeout ? { postprocessTimeout: running.scenePostprocessTimeout } : {}),
          ...(retainedFacetResult ? { retainedFacetResult: relative(run.outputDir, retainedFacetResult).replaceAll('\\', '/') } : {}),
          ...(failedStepExports ? { failedImageNodes: failedStepExports } : {})
        }
        const terminalError = running.sceneTimedOut ? `运行超过 ${runTimeoutLabel(runTimeoutMs)}，已终止` : stepOutputError?.message
        const warnings = [...conversionWarnings, ...imageWarnings]
        const allRunWarnings = [...runWarnings, ...bookkeepingWarnings]
        const fallbackWarning = backendFallbackWarning(computeDevice)
        if (fallbackWarning) allRunWarnings.unshift(fallbackWarning)
        // 最终清单写失败（被占用、磁盘满）也必须发 closed，否则界面永远停在“运行中”（2026-12-05）。
        try {
          writeRunManifest(run, { status, finishedAt: new Date().toISOString(), exitCode: finalCode, signal,
            ...diagnostics,
            ...(warnings.length ? { warnings } : {}),
            ...(allRunWarnings.length ? { runWarnings: allRunWarnings } : {}),
            ...(terminalError ? { error: terminalError } : {}), completed: { ...run.manifest.completed, products } })
        } catch (error) {
          allRunWarnings.push(`运行清单未能写入（结果文件不受影响）：${error.message}`)
          try { emit({ type: 'error', text: allRunWarnings.at(-1) }) } catch {}
        }
        emit({ type: 'closed', code: finalCode, signal, status, runId: run.runId, outputDir: windowsPath(run.outputDir), elapsed: Date.now() - startedAt,
          ...diagnostics, convergenceDetail: worstConvergenceNode(run.manifest.completed.nodes || []), completedNodeCount, hasResults, hasImages, hasGeometry,
          ...(terminalError ? { error: terminalError } : {}),
          ...(warnings.length ? { warnings } : {}),
          ...(allRunWarnings.length ? { runWarnings: allRunWarnings } : {}) })
        runtimeScene?.cleanup()
        if (child === running) { child = null; childExecutable = '' }
      }
      // close 在所有 stdio 关闭后触发；后处理异常统一转成 error 事件，并保证 child 引用被释放。
      running.on('close', (code, signal) => {
        // 结果后处理在后台线程中进行；完成前 child 仍指向本次运行（界面显示运行中，拒绝新的运行与删除结果）。
        completeSceneRun(code, signal)
          .catch((error) => {
            // A throw inside completeSceneRun (e.g. a worker/read exception)
            // must not leave the UI in "running" forever: publish the terminal
            // event and mark the manifest failed if it was not finalized.
            try {
              if (run.manifest.status === 'running') {
                writeRunManifest(run, { status: 'failed', finishedAt: new Date().toISOString(), error: `结果处理失败：${error.message}` })
              }
            } catch {}
            try { emit({ type: 'error', text: `结果处理失败：${error.message}` }) } catch {}
            try {
              if (!['completed', 'non_converged', 'convergence_aborted', 'audit_mismatch', 'stopped', 'timeout'].includes(run.manifest.status)) {
                emit({ type: 'closed', code: 1, signal: null, status: 'failed', runId: run.runId, outputDir: windowsPath(run.outputDir), elapsed: Date.now() - startedAt })
              }
            } catch {}
            try { runtimeScene?.cleanup() } catch {}
          })
          .finally(() => { if (child === running) { child = null; childExecutable = '' } })
      })
      return json(response, 200, { pid: running.pid, inputPath: windowsPath(input), runId: run.runId, outputDir: windowsPath(run.outputDir) })
    } catch (error) {
      runtimeScene?.cleanup()
      // 引擎还没启动就出错：恢复冻结工程并释放别名（已启动的由子进程 close 事件收尾）。
      asciiRun?.abandon()
      if (run) {
        try {
          writeRunManifest(run, {
            status: runPreparationCanceled ? 'stopped' : 'failed',
            finishedAt: new Date().toISOString(),
            error: runPreparationCanceled ? '模拟准备已取消' : error.message
          })
        } catch {}
      }
      // 启动流程中途失败：若本次运行的引擎已经起来，先终止其进程树并标记 stopped，避免遗留后台进程。
      if (child && run && child.sceneRun?.runId === run.runId) {
        const stale = child
        child = null
        childExecutable = ''
        stale.sceneStopped = true
        try { spawn('taskkill', ['/pid', String(stale.pid), '/T', '/F'], { windowsHide: true }).on('error', () => stale.kill()) } catch {}
      }
      if (run) try { writeRunManifest(run, { status: 'failed', finishedAt: new Date().toISOString(), error: error.message }) } catch {}
      return json(response, 400, { error: error.message })
    } finally {
      if (ownsPreparation) runPreparing = false
    }
  }
  // 停止当前运行：标记 sceneStopped（后处理据此跳过/报告“已停止”）并终止面元出图线程；
  // 引擎已退出、只剩后处理时不再按 PID 杀进程（PID 可能已被复用）；否则 Windows 用 taskkill /T /F。
  if (request.method === 'POST' && url.pathname === '/api/stop') {
    // A run can spend seconds/minutes in the preparation phase (hashing, OBJ
    // clipping, copying) before `child` exists.  Signal the preparation loop
    // instead of ignoring the click.  If the engine was already spawned, kill
    // it even though runPreparing may still be true until the handler returns.
    if (!child && runPreparing) {
      runPreparationCanceled = true
      return json(response, 200, { stopped: true, preparing: true })
    }
    if (!child) return json(response, 200, { stopped: false })
    child.sceneStopped = true
    if (child.facetWorker) void child.facetWorker.terminate()
    const stopping = child
    // 引擎已退出、只剩后台结果处理：终止处理线程即可，不再按（可能已被复用的）PID 结束进程。
    if (stopping.sceneFinished) return json(response, 200, { stopped: true })
    if (process.platform === 'win32') {
      spawn('taskkill', ['/pid', String(stopping.pid), '/T', '/F'], { windowsHide: true })
        .on('error', () => stopping.kill())
        .on('close', (code) => { if (code !== 0) stopping.kill() })
    } else stopping.kill('SIGTERM')
    return json(response, 200, { stopped: true })
  }
  // 重置模拟环境：终止遗留的引擎进程（见 resetSimulationProcesses）。
  if (request.method === 'POST' && url.pathname === '/api/reset') {
    try {
      if (!child && runPreparing) {
        runPreparationCanceled = true
        return json(response, 200, { activePid: null, terminated: [], preparationCanceled: true })
      }
      // 重置也结束三维反演/OSSE 的引擎（2026-12-05）。
      if (facetInversionActive()) { try { facetInversion.controller.abort() } catch {} ; stopFacetInversionEngines() }
      if (sceneRetrievalActive()) { try { sceneRetrieval.controller.abort() } catch {} ; stopSceneRetrievalEngines() }
      return json(response, 200, await resetSimulationProcesses())
    } catch (error) {
      return json(response, 500, { error: error.message })
    }
  }
  // 删除结果：data.kind === '3d' 删三维结果，否则删 TIFF 与统计表。
  // 运行中拒绝；先清空结果缓存并通知各后台线程清缓存，避免继续引用已删除文件。
  if (request.method === 'POST' && url.pathname === '/api/results/delete-all') {
    try {
      if (child) throw new Error('模拟运行中，不能删除结果')
      resultCache.clear()
      heavyTasks.broadcast({ type: 'clear' })
      const data = await body(request)
      return json(response, 200, data.kind === "3d" ? deleteThreeDimensionalResults(data.path) : deleteTiffResults(data.path))
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  // 列出结果目录内容（listResults，递归 runs/），在后台线程执行。
  if (request.method === 'POST' && url.pathname === '/api/results/list') {
    try {
      const data = await body(request)
      const directory = resolveAsset(data.path)
      if (!resultDirectoryAllowed(directory)) throw new Error('只能列出当前工程输出目录或已识别运行目录中的结果')
      // 递归遍历 runs/ 并读取每个结果文件头，在后台线程执行。
      return json(response, 200, toJsonBytes(await heavyTasks.run('results-list', { path: directory })))
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  // 水循环 / 碳循环面板：汇总一次运行的逐节点水量与叶片碳通量诊断（只读，见 server/carbon-water.mjs）。
  if (request.method === 'POST' && url.pathname === '/api/results/carbon-water') {
    try {
      const data = await body(request)
      const directory = resolveAsset(data.path)
      const running = child?.sceneRun?.outputDir ? normalizeHostPath(child.sceneRun.outputDir) : ''
      if (!running || !sameResolvedPath(directory, running)) {
        if (!resultDirectoryAllowed(directory)) throw new Error('只能读取当前工程输出目录或已识别运行目录中的结果')
      }
      return json(response, 200, toJsonBytes(await heavyTasks.run('carbon-water', { path: directory, exclude: running })))
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  // 读取一个结果文件，按扩展名分派：
  //   .hdr → ENVI；.tif/.tiff → TIFF（fluid_wind_ 开头的按风场读取）；
  //   面元结果 .json → facet；过程结果 .json → process（依赖多个文件）；
  //   图像 → 以 base64 返回（<= 32MB）；文本类（<= 4MB）→ 文本，统计 CSV 附带观测条件；其余只回路径。
  // TIFF/ENVI/面元/过程经 sendCachedResult 走结果缓存，variant 区分波段或类型。
  // 读取结果文件：限制在工程输出/已识别运行目录（见 resultFilePathAllowed）。
  if (request.method === 'POST' && url.pathname === '/api/results/read') {
    try {
      const data = await body(request)
      const path = resolveAsset(data.path)
      if (!existsSync(path) || !statSync(path).isFile()) throw new Error(`找不到模拟结果：${path}`)
      if (!resultFilePathAllowed(path)) throw new Error('只能读取当前工程输出目录或已识别运行目录中的结果文件')
      const extension = extname(path).toLowerCase()
      const band = Math.max(0, Math.floor(Number(data.band) || 0))
      if (extension === '.hdr') {
        return await sendCachedResult(request, response, [path, path.slice(0, -extension.length) + '.img'], `envi:${band}`, { kind: 'envi', path, band })
      }
      if (extension === '.tif' || extension === '.tiff') {
        const wind = /^fluid_wind_/i.test(basename(path))
        return await sendCachedResult(request, response, [path], wind ? 'wind' : `tiff:${band}`, { kind: wind ? 'wind' : 'tiff', path, band })
      }
      if (extension === '.json' && isRadiosityResultFile(path)) {
        return await sendCachedResult(request, response, [path, ...facetSidecarFiles(path)], 'facet', { kind: 'facet', path, band })
      }
      const processMetadata = extension === '.json' ? processResultMetadata(path) : null
      if (processMetadata) {
        return await sendCachedResult(request, response, processResultDependencies(path, processMetadata), 'process', { kind: 'process', path, band })
      }
      if (resultImageMime[extension]) {
        if (statSync(path).size > 32 * 1024 * 1024) throw new Error('图像结果超过 32MB，请在资源管理器中打开')
        return json(response, 200, toJsonBytes(await heavyTasks.run('result-image', { path, mimeType: resultImageMime[extension] })))
      }
      if (['.txt', '.csv', '.dat', '.log', '.json'].includes(extension)) {
        if (statSync(path).size > 4 * 1024 * 1024) throw new Error('文本结果超过 4MB，请在外部程序中打开')
        return json(response, 200, { kind: 'text', path: windowsPath(path), content: readFileSync(path, 'utf8'),
          ...(/^result_statistics(?:_[a-z0-9-]+)?\.csv$/i.test(basename(path))
            ? { observation: resultObservationContext(path) } : {}) })
      }
      return json(response, 200, { kind: 'file', path: windowsPath(path) })
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  // 动态视频：读取一帧影像若干波段的原始数值（见 readTiffFrame），路径限制与 /api/results/read 相同。
  if (request.method === 'POST' && url.pathname === '/api/results/frame') {
    try {
      const data = await body(request)
      const path = resolveAsset(data.path)
      if (!existsSync(path) || !statSync(path).isFile()) throw new Error(`找不到模拟结果：${path}`)
      if (!resultFilePathAllowed(path)) throw new Error('只能读取当前工程输出目录或已识别运行目录中的结果文件')
      if (!['.tif', '.tiff'].includes(extname(path).toLowerCase())) throw new Error('动态视频仅支持 TIFF 图像')
      const bands = [...new Set((Array.isArray(data.bands) ? data.bands : []).map(Number).filter((band) => Number.isInteger(band) && band >= 0))].slice(0, 8)
      const maximumSide = Math.max(64, Math.min(2048, Math.floor(Number(data.maximumSide)) || 1280))
      return await sendCachedResult(request, response, [path], `frame:${bands.join(',')}:${maximumSide}`, { kind: 'frame', path, bands, maximumSide })
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  // 变化分析：对两幅 TIFF 做逐像元差异（compareTiffResults），在后台线程执行，以第一幅路径为 key 串行。
  if (request.method === 'POST' && url.pathname === '/api/results/change') {
    try {
      const data = await body(request)
      const firstPath = resolveAsset(data.firstPath)
      const secondPath = resolveAsset(data.secondPath)
      for (const path of [firstPath, secondPath]) {
        if (!existsSync(path) || !statSync(path).isFile()) throw new Error(`找不到模拟结果：${path}`)
        if (!resultFilePathAllowed(path)) throw new Error('只能比较当前工程输出目录或已识别运行目录中的结果文件')
        if (!['.tif', '.tiff'].includes(extname(path).toLowerCase())) throw new Error('变化分析目前仅支持 TIFF 图像')
      }
      return json(response, 200, toJsonBytes(await heavyTasks.run('results-change',
        { firstPath, secondPath, band: data.band, maxScatterPoints: data.maxScatterPoints }, { key: firstPath })))
    } catch (error) {
      return json(response, 400, { error: error.message })
    }
  }
  // 在资源管理器中打开路径（文件则选中）；拒绝 UNC 网络路径；仅 Windows 实际打开。
  if (request.method === 'POST' && url.pathname === '/api/open') {
    const data = await body(request)
    const requested = normalizeHostPath(data.path || projectDir || envSetting('STREAM_STUDIO_DATA_ROOT', 'HISTREAM_STUDIO_DATA_ROOT') || PROJECT_ROOT)
    if (/^[\\/]{2}/.test(requested)) return json(response, 400, { error: '不支持打开网络（UNC）路径' })
    const path = resolve(requested)
    if (/^[\\/]{2}/.test(path)) return json(response, 400, { error: '不支持打开网络（UNC）路径' })
    if (!existsSync(path)) return json(response, 400, { error: `找不到路径：${path}` })
    if (process.platform === 'win32') {
      if (!userOpenPathAllowed(path)) return json(response, 400, { error: '只能打开当前工程、输出目录或 Stream Studio 资源目录中的路径' })
      spawn('explorer.exe', statSync(path).isFile() ? ['/select,', path] : [path], { detached: true, windowsHide: true }).on('error', () => {}).unref()
    }
    return json(response, 200, { ok: true, path: windowsPath(path) })
  }
  return false
}

// ---------- 后台计算任务（在线程池/一次性线程中执行；线程不可用时在服务线程内同步执行） ----------
// 后台任务的结果包装：工作线程把结果预先序列化成 JSON 字节返回（{ bytes }），
// 主线程用 toJsonBytes 包成 JsonBytes 由 json() 直接发送，避免在主线程再次 JSON.stringify 大对象。
function jsonPayload(value) {
  return { bytes: Buffer.from(JSON.stringify(value), 'utf8') }
}

// 恢复线程传来的 JSON 字节视图。
function toJsonBytes(value) {
  return new JsonBytes(receivedBytes(value?.bytes))
}

let workerRasterTools = null
// 在线程内延迟初始化并复用栅格工具。
const rasterTools = () => (workerRasterTools ||= createRasterTools({ readTiff, readTiffBands, normalizeHostPath, windowsPath }))

// 模块：后台任务表。key 是 heavyTasks.run(名称, 参数) 的任务名，值是在线程池（task-service）或
// 一次性线程（task-once）里执行的函数；线程不可用时 runHeavyTaskInline 在服务线程内同步执行。
// 约定：参数与返回值都必须可被结构化克隆（不含函数）；大结果用 jsonPayload 预序列化。
// 分类：结果读取/解码（result-read、result-image、results-change、results-list）、DEM 检查、
//       面元出图与 ENVI 转换、运行时场景准备、USD 导出、OBJ 导入、STREAM 栅格统计等。
const HEAVY_TASKS = {
  // 按工程归属读取运行历史或所选运行的产品。
  'project-run-history': ({ data, products }) => {
    const scope = projectHistoryScope(data, { normalizeHostPath,
      // 解析场景文件并提取工程主体。
      readScene: path => readProject(resolveProjectFile(path)).project, readPixel: streamService.openProjectFile })
    // 2026-12-15：pointCloudPrefixes / isPointCloudProductName 供运行历史过滤暂不展示的点云产物（含 mmwave_ra_fNNN.tif）。
    const deps = { normalizeHostPath, windowsPath, readManifest: resultRunManifest, resultFilePathAllowed, tiffObservation, pointCloudPrefixes, isPointCloudProductName }
    return jsonPayload(products ? { products: projectRunProducts(scope, data.outputDir, deps) } : { runs: listProjectRuns(scope, deps) })
  },
  // 从传输字节解析请求体，空输入按空对象处理。
  'parse-json': ({ bytes }) => JSON.parse(receivedBytes(bytes).toString('utf8') || '{}'),
  // 按结果类型和波段取样并编码响应。
  'result-read': ({ kind, path, band, binary, bands, maximumSide }) => encodeResultPayload(produceResult(kind, path, band, { bands, maximumSide }), binary),
  // 将影像文件内容和媒体类型封装为 JSON。
  'result-image': ({ path, mimeType }) => jsonPayload({ kind: 'image', path: windowsPath(path), mimeType, data: readFileSync(path).toString('base64') }),
  // 比较两幅 TIFF 并限制散点采样数。
  'results-change': ({ firstPath, secondPath, band, maxScatterPoints }) => jsonPayload(compareTiffResults(firstPath, secondPath, band, maxScatterPoints)),
  // 读取工程原文并返回宿主路径。
  'project-read': ({ path }) => jsonPayload({ path: windowsPath(path), content: readFileSync(path, 'utf8') }),
  // 包装 DEM 元数据和文件路径供接口返回。
  'dem-info': ({ path, extension }) => jsonPayload({ path: windowsPath(path), metadata: inspectDemFile(path, extension) }),
  // 仅返回 DEM 检查结果供内部调用。
  'dem-inspect': ({ path, extension }) => inspectDemFile(path, extension),
  // 根据目标几何和垂落参数生成覆盖网格。
  'tarp-cover': ({ target, outputPath, lift, drape }) => {
    const cover = generateTarpCover(readFileSync(target, 'utf8'), { lift, drape })
    mkdirSync(dirname(outputPath), { recursive: true })
    writeFileSync(outputPath, cover.obj, 'utf8')
    const { obj, ...summary } = cover
    return summary
  },
  // 将面元结果按传感器视角投影为 TIFF。
  'facet-tiff': ({ jsonPath, inputPath, mode }) => writeRadiosityTiff(jsonPath, inputPath, mode),
  // 按模式转换运行目录中的 ENVI 影像。
  'envi-convert': ({ directory, mode }) => convertEnviResults(directory, mode),
  // 读取指定栅格波段并序列化。
  'stream-raster': ({ path, band }) => jsonPayload(rasterTools().rasterBand(path, band)),
  // 2026-12-15：bands = 前端当前显示的波段（高光谱产品分地类统计只算代表波段与这些波段）。
  'stream-class-stats': ({ outputDir, typeFile, typeBand, bands }) => jsonPayload(rasterTools().classStatistics(outputDir, typeFile, typeBand, bands)),
  // 在启动引擎前执行工程预检。
  'run-preflight': ({ input, project, mode }) => jsonPayload(runPreflight(input, project, mode)),
  // 枚举目录中可展示的结果文件。
  'results-list': ({ path }) => jsonPayload(listResults(path)),
  // 排除尚未写完的运行，汇总水量和碳通量。
  'carbon-water': ({ path, exclude }) => {
    const summary = summarizeCarbonWater(path, { exclude })
    return jsonPayload({ ...summary, directory: windowsPath(summary.directory) })
  },
  // 整理运行时工程，只跨线程传输可序列化的内容。
  'runtime-scene': ({ input, project, baseDir, engineMode, resultFile }) => {
    const { cleanup, ...prepared } = prepareRuntimeSceneProject(input, project, {
      engineMode,
      resultFile,
      // 按传入的基础目录解析工程资产。
      resolveAssetPath: (value) => projectAssetPath(value, baseDir),
      terrainHeight: demHeightSampler(project.configuration, baseDir),
      sharedAssetRoots: SHARED_ASSET_ROOTS
    })
    return prepared
  },
  // 检查面元数量上限并返回规模估计。
  'facet-scale': ({ project, inputDirectory, mode }) => ({
    estimate: assertFacetScale(project, inputDirectory, mode),
    pixelNote: facetPixelRatioNote(project, inputDirectory)
  }),
  // 导出工程及其 USD 配套资源。
  'usd-export': ({ path, project }) => exportProjectUsdFiles(path, project),
  // 导入 OBJ（<= 80MB）：先清洗内容（sanitizeObjContent），写到 models/（重名加 _2、_3 …），
  // 并在 positions/ 里为它生成默认单实例位置文件 `0 0 0 1 0`（x y z scale rotation），已有则不覆盖。
  'import-obj': ({ projectDir: directory, sourceName, extension, content: source }) => {
    const content = sanitizeObjContent(source)
    if (!content.trim()) throw new Error('OBJ 文件为空')
    if (Buffer.byteLength(content, 'utf8') > 80 * 1024 * 1024) throw new Error('OBJ 文件超过 80MB，请使用简化模型')
    const modelsDir = join(directory, 'models')
    mkdirSync(modelsDir, { recursive: true })
    const stem = sourceName.slice(0, -extension.length).replace(/[^\p{L}\p{N}_-]+/gu, '_').replace(/^_+|_+$/g, '') || 'object'
    let name = `${stem}${extension}`
    for (let suffix = 2; existsSync(join(modelsDir, name)); suffix += 1) name = `${stem}_${suffix}${extension}`
    const path = join(modelsDir, name)
    const positionsDir = join(directory, 'positions')
    mkdirSync(positionsDir, { recursive: true })
    const positionPath = join(positionsDir, `${name.slice(0, -4)}_position.txt`)
    writeFileSync(path, content, 'utf8')
    if (!existsSync(positionPath)) writeFileSync(positionPath, '0 0 0 1 0\n', 'utf8')
    return { path: windowsPath(path), name, positionPath: windowsPath(positionPath), relativePath: join('models', name).replaceAll('\\', '/') }
  }
}

// 安全：cleanup 只在目录名以 .histream-runtime- 开头时才删除，且只删其中的普通文件，
// 再 rmdir 空目录，避免误删其他内容。
// 运行暂存目录由后台线程写出；cleanup 删除其中文件与目录本身（与 prepareRuntimeSceneProject 的 cleanup 相同）。
async function prepareRuntimeSceneInWorker(input, project, baseDir, engineMode, resultFile) {
  const prepared = await heavyTasks.run('runtime-scene', { input, project, baseDir, engineMode, resultFile }, { key: input })
  const runtimeDirectory = dirname(prepared.inputPath)
  // 只清理带运行时前缀的临时目录。
  const cleanup = () => {
    if (!basename(runtimeDirectory).startsWith(RUNTIME_SCENE_PREFIX)) return
    // 运行时目录下现在还有 assets/（冻结的外部资源），必须整树删除而不是只删顶层文件。
    try { if (existsSync(runtimeDirectory)) rmSync(runtimeDirectory, { recursive: true, force: true }) } catch {}
  }
  return { ...prepared, cleanup }
}

// ---------- 三维 FacetEB 参数反演与 OSSE（2026-12-03，server/facet-inversion.mjs） ----------
// POST /api/inversion3d/start { inputPath, parameters[], observations（数组或 CSV 文本）| observationsFile, priorFactor, maxRuns }
// POST /api/inversion3d/osse  { inputPath, parameters[], truthScales{}, seed, priorFactor, maxRuns }
// GET  /api/inversion3d/status；POST /api/inversion3d/stop。
// 与 /api/run 互斥（同一时间只有一个三维引擎任务）。输入按 /api/run 相同的方式冻结到 <outDir>/inversions/<id>/input，
// 之后每次引擎运行就地改写该目录的 seproject.json（参数缩放 + 切线敏感度），结果写 inversion.json / osse.json。
let facetInversion = null
// 准备和运行阶段都占用面元反演任务槽。
const facetInversionActive = () => Boolean(facetInversion && ['preparing', 'running'].includes(facetInversion.status))
// 将内部面元任务状态整理成可发送的摘要。
function facetInversionSummary(job = facetInversion) {
  if (!job) return { status: 'idle' }
  return { id: job.id, kind: job.kind, status: job.status, outputDir: windowsPath(job.outputDir), startedAt: job.startedAt,
    finishedAt: job.finishedAt || null, progress: job.progress || null, log: job.log.slice(-200), error: job.error || null,
    result: job.result || null }
}
// 检查互斥状态，准备冻结输入并启动面元反演任务。
async function startFacetInversion(data, kind) {
  if (child || runPreparing || facetInversionActive() || sceneRetrievalActive()) throw new Error('已有模拟或反演任务正在运行')
  const input = resolveProjectFile(data.inputPath || projectFile)
  const baseDir = dirname(input)
  const stored = readProject(input)
  const project = stored.project ? normalizeStoredProjectPaths(stored.project, baseDir) : null
  if (!project) throw new Error('无法读取工程配置')
  const validation = validateProject(project)
  if (!validation.valid) throw new Error(`工程配置不合法：${validation.errors.join('；')}`)
  const engine = allowedEngine(data.executable)
  if (!existsSync(engine)) throw new Error(`找不到 stream-engine：${windowsPath(engine)}`)
  const configuredMeteo = String(project.configuration.meteo?.path || '')
  const meteoPath = !configuredMeteo || normalizeMeteoPath(configuredMeteo) === BUILTIN_METEO_PATH
    ? join(dirname(engine), 'defined', 'meteo.txt') : projectAssetPath(configuredMeteo, baseDir)
  if (!existsSync(meteoPath)) throw new Error('找不到本轮气象驱动：' + windowsPath(meteoPath))
  let observations = data.observations
  if (kind === 'invert' && (observations === undefined || observations === null || observations === '') && data.observationsFile) {
    const file = resolve(baseDir, normalizeHostPath(String(data.observationsFile)))
    if (!existsSync(file)) throw new Error('找不到观测文件：' + windowsPath(file))
    observations = readFileSync(file, 'utf8')
  }
  if (kind === 'invert' && !observations) throw new Error('请提供观测（CSV：node,class,field,value,sigma）')
  const root = resolve(baseDir, normalizeHostPath(project.configuration.outDir || 'output'))
  const id = `${kind === 'osse' ? 'osse' : 'inv'}-${new Date().toISOString().replace(/[:.]/g, '-')}`
  const outputDir = join(root, 'inversions', id)
  const job = { id, kind, status: 'preparing', outputDir, startedAt: new Date().toISOString(), log: [], controller: new AbortController() }
  facetInversion = job
  // 同时记录并广播反演日志。
  const log = (text) => { job.log.push(text); emit({ type: 'stdout', text }) }
  // 保存最新进度并推送面元反演状态。
  const progress = (state) => { job.progress = state; emit({ type: 'inversion3d', ...facetInversionSummary(job), log: undefined }) }
  void (async () => {
    let runtimeScene = null
    try {
      mkdirSync(outputDir, { recursive: true })
      const runProject = structuredClone(project)
      runProject.mode = 'eFacetEB'
      runProject.configuration.outDir = outputDir
      runProject.configuration.meteo.path = meteoPath
      log(`三维${kind === 'osse' ? ' OSSE 自检' : '反演'}：准备冻结输入 ${windowsPath(outputDir)}`)
      runtimeScene = await prepareRuntimeSceneInWorker(input, runProject, baseDir, 'faceteb', '')
      const inputDir = join(outputDir, 'input')
      await cpAsync(dirname(runtimeScene.inputPath), inputDir, { recursive: true })
      await copyFileAsync(meteoPath, join(inputDir, 'meteo.txt'))
      if (job.controller.signal.aborted) throw new Error('已停止')
      job.status = 'running'
      progress({ phase: 'running' })
      const options = { engine, inputDir, outputDir, parameters: data.parameters, observations, priorFactor: data.priorFactor,
        maxRuns: data.maxRuns, couplingIterations: data.couplingIterations, truthScales: data.truthScales, seed: data.seed,
        signal: job.controller.signal, log, progress, timeoutMs: projectRunTimeoutMs(project) || 0,
        // 分析场产品由下面写出的 analysis-project 工程在模拟里运行得到（含影像），这里不再多跑一次正向。
        finalForward: false,
        // 与 /api/run 相同：非 ASCII 路径给引擎纯 ASCII 别名（2026-12-05；原先反演/OSSE 在中文路径下跑不了）。
        prepareRun: ({ engine: launchEngine, args, cwd, runInput }) => prepareAsciiRun({ mode: 'eFacetEB', engine: launchEngine, args, cwd,
          runDir: dirname(dirname(runInput)), runInput, sharedRoots: SHARED_ASSET_ROOTS, identify: fileIdentity,
          // 每项反演只报告一次路径别名警告。
          warn: (text) => { if (!job.aliasWarned) { job.aliasWarned = true; log(text) } } }) }
      job.result = kind === 'osse' ? await runFacetOsse(options) : await runFacetInversion(options)
      job.status = job.controller.signal.aborted ? 'stopped' : 'completed'
      // 反演结果另存为可直接打开、运行的工程（材料参数已乘缩放系数；路径改为绝对路径，放在本次反演目录里）。
      if (kind === 'invert' && job.result?.parameters?.length) {
        try {
          const analysis = structuredClone(project)
          // 解析气象路径并单独处理空值及内置路径。
          const absolute = (value) => {
            const text = String(value || '').trim()
            if (!text || normalizeMeteoPath(text) === BUILTIN_METEO_PATH || /^assets\//i.test(text.replaceAll('\\', '/'))) return value
            const host = normalizeHostPath(text)
            return isAbsolute(host) ? value : windowsPath(resolve(baseDir, host))
          }
          const c = analysis.configuration
          if (c.meteo?.path) c.meteo.path = absolute(c.meteo.path)
          if (c.scene?.demFile) c.scene.demFile = absolute(c.scene.demFile)
          for (const item of c.objects?.items || []) { item.fileName &&= absolute(item.fileName); item.positionFile &&= absolute(item.positionFile) }
          for (const item of c.spectra || []) {
            item.fileName &&= absolute(item.fileName)
            for (const texture of [item.physicalTexture, item.classTexture, item.opennessTexture]) if (texture?.fileName) texture.fileName = absolute(texture.fileName)
          }
          c.outDir = 'output'
          for (const estimate of job.result.parameters) {
            const spec = INVERSION_PARAMETERS[estimate.parameter]
            for (const touched of estimate.materials || []) {
              if (touched.spectrum) {
                const spectrum = (c.spectra || []).find((item) => item.name === touched.spectrum)
                if (spectrum?.params) spectrum.params[spec.key] = Number(touched.value.toPrecision(6))
                continue
              }
              const material = (c.materials || []).find((item) => item.name === touched.material)
              if (!material?.params) continue
              material.params[spec.key] = Number(touched.value.toPrecision(6))
              // 2026-12-16：原材质使用 Sellers/Johansen 时同步写入 constant 与等效热容参数，保证打开分析工程可复现估计结果。
              if (touched.methodOverrides) {
                for (const [key, value] of Object.entries(touched.methodOverrides)) {
                  material.params[key] = typeof value === 'number' ? Number(value.toPrecision(6)) : value
                }
                if (touched.methodOverrides.soilResistanceMethod) delete material.params.rssMethod
                if (touched.methodOverrides.soilThermalMethod) delete material.params.thermalMethod
              }
            }
          }
          analysis.name = `${analysis.name || 'project'} · 反演 ${id}`
          const file = join(outputDir, 'analysis-project', 'project.json')
          mkdirSync(dirname(file), { recursive: true })
          writeFileSync(file, stringifyProject(analysis), 'utf8')
          job.result.analysisProject = windowsPath(file)
          log(`已写出用估计参数的工程：${windowsPath(file)}（打开后可直接运行，得到影像等全部产品）`)
        } catch (error) { log(`写出分析工程失败（估计值仍有效）：${error.message}`) }
      }
    } catch (error) {
      job.status = job.controller.signal.aborted ? 'stopped' : 'failed'
      job.error = error.message
      emit({ type: 'error', text: `三维${kind === 'osse' ? ' OSSE' : '反演'}失败：${error.message}` })
    } finally {
      try { runtimeScene?.cleanup() } catch {}
      job.finishedAt = new Date().toISOString()
      emit({ type: 'inversion3d', ...facetInversionSummary(job), log: undefined })
    }
  })()
  return facetInversionSummary(job)
}
// 分派面元反演请求并将异常转成接口响应。
async function handleFacetInversion(request, response, url) {
  try {
    if (request.method === 'GET' && url.pathname === '/api/inversion3d/status') return json(response, 200, facetInversionSummary())
    if (request.method === 'GET' && url.pathname === '/api/inversion3d/parameters') {
      return json(response, 200, { parameters: INVERSION_PARAMETERS, fields: OBSERVATION_FIELDS, osseObservations: DEFAULT_OSSE_OBSERVATIONS })
    }
    if (request.method !== 'POST') return false
    if (url.pathname === '/api/inversion3d/stop') {
      if (!facetInversionActive()) return json(response, 200, { stopped: false })
      facetInversion.controller.abort()
      return json(response, 200, { stopped: true })
    }
    const data = await body(request)
    if (url.pathname === '/api/inversion3d/start') return json(response, 200, await startFacetInversion(data, 'invert'))
    if (url.pathname === '/api/inversion3d/osse') return json(response, 200, await startFacetInversion(data, 'osse'))
    return false
  } catch (error) {
    return json(response, 400, { error: error.message })
  }
}

// ---------- 三维场景驱动多尺度反演（2026-12-16，server/scene-retrieval，VoxelRT 主线；界面暂不显示） ----------
// POST /api/retrieval/start { config（对象）| configPath（retrieval 配置 JSON，见 docs/scene-retrieval.md）, outputDir? }
// POST /api/retrieval/osse  { config | configPath, outputDir? }
// GET  /api/retrieval/status；POST /api/retrieval/stop。
// 与 /api/run、/api/inversion3d 互斥。相对路径相对配置文件目录（直接给 config 对象时相对当前工程目录）。
let sceneRetrieval = null
const SCENE_RETRIEVAL_LOG_LINES = 2000
// 判断场景反演是否仍占用运行槽。
const sceneRetrievalActive = () => Boolean(sceneRetrieval && sceneRetrieval.status === 'running')
// 把场景反演内部状态转换为界面摘要。
function sceneRetrievalSummary(job = sceneRetrieval) {
  if (!job) return { status: 'idle' }
  return { id: job.id, kind: job.kind, status: job.status, outputDir: windowsPath(job.outputDir), startedAt: job.startedAt,
    finishedAt: job.finishedAt || null, progress: job.progress || null, log: job.log.slice(-200), error: job.error || null, result: job.result || null }
}
// 在互斥检查后启动场景反演并登记任务状态。
function startSceneRetrieval(data, kind) {
  if (child || runPreparing || facetInversionActive() || sceneRetrievalActive()) throw new Error('已有模拟或反演任务正在运行')
  let config
  if (data.configPath) {
    const file = resolve(normalizeHostPath(String(data.configPath)))
    if (!existsSync(file)) throw new Error('找不到反演配置：' + windowsPath(file))
    config = { ...JSON.parse(readFileSync(file, 'utf8').replace(/^\uFEFF/, '')), configDir: dirname(file) }
  } else if (data.config && typeof data.config === 'object') {
    config = { ...data.config, configDir: dirname(resolveProjectFile(data.inputPath || projectFile)) }
  } else throw new Error('请提供 config 或 configPath')
  const id = `${kind === 'osse' ? 'osse' : 'ret'}-${new Date().toISOString().replace(/[:.]/g, '-')}`
  // 用户给的 outputDir 下也始终再加一层任务子目录（与 /api/inversion3d 的 inversions/<id> 一致）：反演会递归清理
  //   运行目录（engine.mjs removeQuietly），不能直接把用户已有目录当作任务目录。
  const outputDir = resolve(data.outputDir ? resolve(normalizeHostPath(String(data.outputDir)))
    : resolve(config.configDir, normalizeHostPath(String(config.outputDir || 'retrievals'))), id)
  config.outputDir = outputDir
  config.engine = allowedEngine(data.executable)
  if (!existsSync(config.engine)) throw new Error(`找不到 stream-engine：${windowsPath(config.engine)}`)
  // 沿用工程规则定位反演场景资产。
  config.resolveAsset = (value, baseDir) => projectAssetPath(value, baseDir)
  const job = { id, kind, status: 'running', outputDir, startedAt: new Date().toISOString(), log: [], controller: new AbortController() }
  sceneRetrieval = job
  // 日志只保留最后 SCENE_RETRIEVAL_LOG_LINES 行（长时间分块反演不让内存无限增长）。
  const log = (text) => {
    job.log.push(text)
    if (job.log.length > SCENE_RETRIEVAL_LOG_LINES) job.log.splice(0, job.log.length - SCENE_RETRIEVAL_LOG_LINES)
    emit({ type: 'stdout', text })
  }
  // 更新并推送场景反演进度。
  const progress = (state) => { job.progress = state; emit({ type: 'retrieval', ...sceneRetrievalSummary(job), log: undefined }) }
  void (async () => {
    try {
      const options = { log, progress, signal: job.controller.signal }
      job.result = kind === 'osse' ? await runSceneRetrievalOsse(config, options) : (await runSceneRetrieval(config, options)).summary
      job.status = job.controller.signal.aborted ? 'stopped'
        : kind === 'osse' ? (job.result.passed ? 'completed' : 'failed')
          : job.result.status === 'converged' ? 'completed' : job.result.status
      job.error = job.result.error || null
    } catch (error) {
      job.status = job.controller.signal.aborted ? 'stopped' : 'failed'
      job.error = error.message
      emit({ type: 'error', text: `三维场景反演失败：${error.message}` })
    } finally {
      job.finishedAt = new Date().toISOString()
      emit({ type: 'retrieval', ...sceneRetrievalSummary(job), log: undefined })
    }
  })()
  return sceneRetrievalSummary(job)
}
// 分派场景反演接口并统一处理请求错误。
async function handleSceneRetrieval(request, response, url) {
  try {
    if (request.method === 'GET' && url.pathname === '/api/retrieval/status') return json(response, 200, sceneRetrievalSummary())
    if (request.method !== 'POST') return false
    if (url.pathname === '/api/retrieval/stop') {
      if (!sceneRetrievalActive()) return json(response, 200, { stopped: false })
      sceneRetrieval.controller.abort()
      stopSceneRetrievalEngines()
      return json(response, 200, { stopped: true })
    }
    const data = await body(request)
    if (url.pathname === '/api/retrieval/start') return json(response, 200, startSceneRetrieval(data, 'run'))
    if (url.pathname === '/api/retrieval/osse') return json(response, 200, startSceneRetrieval(data, 'osse'))
    return false
  } catch (error) {
    return json(response, 400, { error: error.message })
  }
}

// project.usd 导出（首次需整读并解析每个 OBJ）；同一工程目录固定到同一线程，保证先后保存按顺序写出。
function exportProjectUsdInWorker(path, project) {
  return heavyTasks.run('usd-export', { path, project }, { key: dirname(path) })
}

// 同步执行后台任务（降级路径）；任务名必须在 HEAVY_TASKS 自有属性内，防止原型链上的名称被调用。
function runHeavyTaskInline(task, args) {
  if (!Object.hasOwn(HEAVY_TASKS, task)) throw new Error(`未知的后台任务：${task}`)
  return HEAVY_TASKS[task](args || {})
}

// 模块：HTTP 服务器入口。
//   /api/*：先拒绝 Host/Origin 非本机、或非 GET/HEAD 且不是 application/json 的请求
//     （foreignRequestReason），再交给 api()；
//   其他路径：--api-only（开发模式）返回提示；否则从 GUI 构建目录提供静态文件，
//   路径必须在该目录内，无扩展名的应用路由可回退到 index.html。
// 安全响应头：X-Content-Type-Options: nosniff 与禁止被嵌入框架（FRAME_HEADERS）。
const server = createServer(async (request, response) => {
  try {
    const url = new URL(request.url, 'http://127.0.0.1')
    if (url.pathname.startsWith('/api/')) {
      const rejection = foreignRequestReason(request)
      if (rejection) return json(response, 403, { error: rejection })
      const handled = await api(request, response, url)
      if (handled !== false) return
      return json(response, 404, { error: 'API 不存在' })
    }
    if (apiOnly) return json(response, 404, { error: '开发模式请访问 http://127.0.0.1:5173' })
    let path = resolve(GUI_OUTPUT_DIR, `.${decodeURIComponent(url.pathname)}`)
    if (!pathWithin(GUI_OUTPUT_DIR, path)) return json(response, 404, { error: '文件不存在' })
    if (!existsSync(path) || !statSync(path).isFile()) {
      if (extname(path) || url.pathname.startsWith('/assets/')) return json(response, 404, { error: '静态资源不存在' })
      path = join(GUI_OUTPUT_DIR, 'index.html')
    }
    if (!existsSync(path)) return json(response, 404, { error: '文件不存在' })
    response.writeHead(200, { 'Content-Type': mime[extname(path).toLowerCase()] || 'application/octet-stream', 'X-Content-Type-Options': 'nosniff', ...FRAME_HEADERS })
    createReadStream(path).on('error', () => response.destroy()).pipe(response)
  } catch (error) {
    if (response.headersSent) response.destroy()
    else json(response, 500, { error: error.message })
  }
})

// 作用：安装进程级兜底（健壮优先）：后台 Promise 拒绝或事件回调里漏掉的异常只记录日志，不让整个本地服务
//   退出——否则一次无关的异常会连带终止正在运行的引擎监视与全部后处理。只在主线程、只装一次；
//   返回卸载函数（供测试使用，避免吞掉测试进程里后续的真实失败）。
//   uncaughtException 之后进程状态理论上不保证一致，这里仍选择继续服务：本服务是单用户本地工具，
//   运行状态以清单文件为准，重启代价（丢失进行中的运行）比继续带伤运行更大。
//   注意：状态变量必须声明在下面的启动分支之前（模块求值顺序，避免暂时性死区）。
let processGuardsUninstall = null
// 为服务进程安装可撤销的异常日志监听。
function installProcessGuards(log = (message) => console.error(message)) {
  if (!isMainThread) return () => {}
  if (processGuardsUninstall) return processGuardsUninstall
  // 优先保留堆栈，其次使用错误消息或原值。
  const describe = (reason) => String(reason?.stack || reason?.message || reason)
  // 记录未处理的 Promise 拒绝。
  const onRejection = (reason) => log(`STREAM STUDIO: 未处理的 Promise 拒绝（服务继续运行）：${describe(reason)}`)
  // 记录异常来源和错误详情。
  const onException = (error, origin) => log(`STREAM STUDIO: 未捕获的异常（服务继续运行，来源 ${origin || 'unknown'}）：${describe(error)}`)
  process.on('unhandledRejection', onRejection)
  process.on('uncaughtException', onException)
  // 卸载本次安装的两个进程监听器。
  processGuardsUninstall = () => {
    process.off('unhandledRejection', onRejection)
    process.off('uncaughtException', onException)
    processGuardsUninstall = null
  }
  return processGuardsUninstall
}

// 启动与线程角色（本文件也会作为 worker 脚本被加载，由 workerData.kind 决定角色）：
//   主线程且未禁用自启：监听 127.0.0.1:<端口>（默认 4173）；桌面版把自启关掉，
//     由 desktop/server-process.mjs 用随机端口监听。
//   facet-step：一次性线程，导出单个面元节点 TIFF；
//   facet-step-service：常驻线程，几何只解析一次，结果文件未变化时复用缓存；
//   task-service / task-once：后台任务线程池 / 一次性任务线程，执行 HEAVY_TASKS。
// 启动时清理上次遗留的纯 ASCII 路径别名 junction（目标已不存在或超过 7 天；只删链接本身，见 server/ascii-path.mjs）。
// 只在主线程、只在 Windows 做，延后到事件循环空闲时执行；失败不影响服务。
if (isMainThread && process.platform === 'win32') setTimeout(() => { try { sweepAsciiAliases() } catch {} }, 0).unref()

const port = Number(envSetting('STREAM_STUDIO_PORT', 'HISTREAM_STUDIO_PORT') || 4173)
if (isMainThread && envSetting('STREAM_STUDIO_SERVER_AUTOSTART', 'HISTREAM_STUDIO_SERVER_AUTOSTART') !== '0') {
  server.once('error', (error) => {
    const detail = error.code === 'EADDRINUSE'
      ? `端口 ${port} 已被占用，请关闭占用该端口的程序，或设置 STREAM_STUDIO_PORT 使用其他端口`
      : error.message
    console.error(`STREAM STUDIO: 本地服务启动失败：${detail}`)
    process.exitCode = 1
  })
  installProcessGuards()
  server.listen(port, '127.0.0.1', () => console.log(`STREAM STUDIO: http://127.0.0.1:${apiOnly ? 5173 : server.address().port}`))
}
else if (workerData?.kind === 'facet-step') {
  parentPort.postMessage(writeRadiosityTiff(workerData.jsonPath, workerData.inputPath, 'eFacetEB', workerData.step))
  parentPort.close()
}
// 缓存判据：路径、大小、修改时间都未变才复用已解析的几何，否则重新读取。
else if (workerData?.kind === 'facet-step-service') {
  // Geometry is parsed once and reused while the result file is unchanged.
  let cache = null
  parentPort.on('message', ({ jsonPath, inputPath, step }) => {
    try {
      const info = statSync(jsonPath)
      // 二进制格式：几何在旁路 .bin 中，其 (size, mtime) 也要计入缓存键。
      const sidecarStamp = facetSidecarFiles(jsonPath).map((path) => { const stat = statSync(path); return `${stat.size}:${stat.mtimeMs}` }).join('|')
      if (!cache || cache.path !== jsonPath || cache.size !== info.size || cache.mtimeMs !== info.mtimeMs || cache.sidecarStamp !== sidecarStamp) {
        cache = null
        cache = { path: jsonPath, size: info.size, mtimeMs: info.mtimeMs, sidecarStamp, geometry: readRadiosityResult(jsonPath, true) }
      }
      parentPort.postMessage({ ok: true, result: writeRadiosityTiff(jsonPath, inputPath, 'eFacetEB', step, cache.geometry) })
    } catch (error) {
      parentPort.postMessage({ ok: false, error: error?.message || String(error) })
    }
  })
}
else if (workerData?.kind === 'task-service') {
  resultCache.limit = Math.max(0, Number(workerData.cacheBytes) || 0)
  // 收到清理信号时丢弃线程内的结果缓存。
  serveTasks(parentPort, HEAVY_TASKS, { onClear: () => resultCache.clear() })
}
else if (workerData?.kind === 'task-once') {
  resultCache.limit = 0
  void serveTaskOnce(parentPort, HEAVY_TASKS, workerData)
}

// 导出给桌面进程使用（desktop/server-process.mjs）：HTTP 服务对象与引擎停止函数。
export { server, stopEngines, installProcessGuards }
// 可直接调用的纯函数：ENVI 头解析/转换与输出文件名标记。
export { convertEnviToTiff, enviMetadata, outputAngleToken, outputTimeToken, outputTiffName }
// 2026-12-15：TIFF 解码与点云产物识别供单元检查使用（不改变服务行为）。
export { readTiff, readTiffBands, isPointCloudProductName, pointCloudPrefixes }

// 作用：停止所有后台工作：面元出图线程、后台线程池、正在运行的 histream 子进程（Windows 用 taskkill
// 终止整棵进程树，同步等待）以及 STREAM 服务；已经退出只剩后处理的运行不再杀进程。
function stopEngines() {
  if (child?.facetWorker) void child.facetWorker.terminate()
  heavyTasks.terminate()
  if (child && !child.sceneFinished) {
    child.sceneStopped = true
    if (process.platform === 'win32') {
      try { spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true }) } catch { child.kill('SIGTERM') }
    } else child.kill('SIGTERM')
  }
  streamService.shutdown()
  // 三维反演/OSSE 的引擎子进程（2026-12-05 起纳入；原先关程序后会成为孤儿进程继续占 GPU）。
  try { facetInversion?.controller?.abort() } catch {}
  stopFacetInversionEngines()
  try { sceneRetrieval?.controller?.abort() } catch {}
  stopSceneRetrievalEngines()
}

// 独立运行时对 SIGINT/SIGTERM 的处理：停止引擎，关闭服务器后退出进程。
function shutdown() {
  stopEngines()
  server.close(() => process.exit(0))
  // 事件流（SSE）长连接不会自己断开，不关掉 server.close 的回调永远不触发。
  server.closeAllConnections()
}
process.on('SIGINT', shutdown)
process.on('SIGTERM', shutdown)
