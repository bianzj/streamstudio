// ==========================================================================
// 文件：index.mjs
// 功能：STREAM 遥感影像模拟的服务端入口。提供 /api/stream/* 接口、串行任务队列、SSE 事件通道，
//   负责启动 stream-engine.exe、管理运行输出目录和气象强迫数据包，独立管理影像任务队列
// 主要模块：
//   1. 引擎定位与状态：engine / dataDir / status / assertEngine；非 ASCII 数据包路径预检查
//   2. 串行任务队列：enqueue / pump / launch / finish / stop（子进程输出转 SSE 事件）
//   3. 影像运行：submitRun（提交期校验、入队、建输出目录并写配置与清单）、readRun、listRuns
//   4. 气象数据包：packSummary / listPacks / registerPack / removePack
//   5. 强迫元数据：runEngine（短调用）、listPresets / getPreset / checkForcing、
//      工程元数据的保存与读取
//   6. 浏览对话框 pick（Windows PowerShell）与路由表 routes / handle / shutdown
// 数据流：界面 → /api/stream/run → config.mjs 生成并校验引擎配置 → 写入 seproject.json →
//   stream-engine.exe run → stdout 进度行/日志经 SSE 推给界面 → 退出后写 run-manifest.json
//   并读取 scene_summary.json 作为结果
// 与其他文件的关系：config.mjs（工程与引擎配置）、forcing.mjs（强迫元数据规则）、
//   rasters.mjs（栅格检查与统计）；readTiff 与 runTask 由 server.mjs 注入；引擎命令行见
//   models/engine/docs/stream.md
// 约定：同一时刻最多运行一个引擎进程；输出目录 = <输出根>/<名称>_<时间戳>，内含
//   seproject.json、run-manifest.json 与产品文件；只有 completed 的运行才列产品
// ==========================================================================

// STREAM remote-sensing image simulation service: its own API (/api/stream/*), serial job queue
// and event channel.
import { execFile, spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, renameSync, rmSync, statSync, unlinkSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { homedir, tmpdir } from 'node:os'
import { basename, dirname, isAbsolute, join, resolve } from 'node:path'
import { createInterface } from 'node:readline'
import { convergencePercent } from '../../src/renderer/src/energy-convergence.js'
import { ENGINE_EXIT, normalizeSolverMode } from '../../src/renderer/src/engine-protocol.generated.js'
import { nativeEngineCandidates, resolveNativeEngine } from '../native-engine.mjs'
import { SEPROJECT_FILE, engineProjectSection, isEngineProject, isPixelSolver, stringifyEngineProject } from '../engine-project.mjs'
import { createProjectStore, mapStreamScenePaths } from './config.mjs'
import { pixelHistoryConfig, projectHistoryScope, runDirectories, stableValue } from '../run-history.mjs'
import { IMAGE_RUN_KINDS, imageRunPruneEnabled, pruneRunsInBackground, publishRunManifest } from '../run-retention.mjs'
import { FORCING_METADATA_FILE, FORCING_PRESETS, createForcingRules, isPlainObject, isPresetName } from './forcing.mjs'
import { createRasterTools } from './rasters.mjs'
// 2026-12-06：Python 任务（LS4T 并入）经同一个串行队列运行，见 server/python-bridge.mjs、docs/python-tasks.md。
import { createPythonBridge, ENGINE_FALLBACK_TASKS } from '../python-bridge.mjs'
import { killProcessTree } from '../process-tree.mjs'  // 2026-12-15：进程树结束共用实现
// 只允许已声明映射的任务回退到原生引擎。
const ENGINE_FALLBACK_TASK = (task) => Object.hasOwn(ENGINE_FALLBACK_TASKS, task)

// 常量：PROGRESS 匹配引擎 stdout 的进度行 "STREAM<TAB>progress<TAB>百分比<TAB>阶段"；
// PRODUCT_FILE 为运行产品的扩展名（.tif/.json）；PACK_KINDS 为合法的气象数据包索引 kind；
// 结构稳定的 JSON 序列化：键排序后序列化，使同一配置无论客户端字段顺序如何都得到相同去重键。
export { stableValue }

// 提交去重键：同一输出根 + 同一配置（字段顺序无关）得到同一摘要。
export function submissionKey(root, scene) {
  return createHash('sha256').update(String(root)).update('\n').update(JSON.stringify(stableValue(scene))).digest('hex')
}

// 两个 FORCING_*_TIMEOUT_MS 为调用引擎校验强迫元数据的超时（完整检查 60 s，快速检查 15 s）。
const PROGRESS = /^STREAM\tprogress\t([\d.]+)\t(.*)$/
const ENERGY_CONVERGENCE_PREFIX = 'STREAM_ENERGY_CONVERGENCE\t'
const PRODUCT_FILE = /\.(tif|json)$/i
const PACK_KINDS = ['stream-era5-pack', 'stream-forcing-pack']
const FORCING_CHECK_TIMEOUT_MS = 60_000
const FORCING_QUICK_TIMEOUT_MS = 15_000
// Hard per-job limit; the engine has no internal watchdog.  0 disables.
const configuredJobTimeout = Number(process.env.STREAM_STUDIO_STREAM_TIMEOUT_MS)
const JOB_TIMEOUT_MS = Number.isFinite(configuredJobTimeout) && configuredJobTimeout >= 0
  ? configuredJobTimeout : 2 * 60 * 60 * 1000

// FIX(2026-11-24 E4): netCDF opens files through the ANSI code page, so the engine reaches a non-ASCII ERA5 file only via its
// 8.3 short name (forcing/era5.cpp) and fails when the volume has none. Check that at submission instead of in the queue.
// Returns the offending file path, or '' when every data file of the pack can be opened.
export function unreachableNonAsciiPackFile(packPath, { shortName = windowsShortName } = {}) {
  let index
  try { index = JSON.parse(readFileSync(packPath, 'utf8')) } catch { return '' }  // the engine reports unreadable indexes itself
  const folder = dirname(packPath)
  // 按目录缓存 8.3 短路径：同一中文目录下若各文件名本身为纯 ASCII，只需查询一次目录短名，
  // 避免全年 365+ 气象文件同步拉起数百次 cmd.exe 阻塞 HTTP 线程。
  const dirShortCache = new Map()
  for (const item of Array.isArray(index?.files) ? index.files : []) {
    if (typeof item?.path !== 'string') continue
    const file = isAbsolute(item.path) ? item.path : join(folder, item.path)
    if (!/[^\x00-\x7f]/.test(file) || !existsSync(file)) continue
    const base = basename(file)
    if (!/[^\x00-\x7f]/.test(base)) {
      const parent = dirname(file)
      let shortDir = dirShortCache.get(parent)
      if (shortDir === undefined) {
        shortDir = shortName(parent) || ''
        dirShortCache.set(parent, shortDir)
      }
      if (shortDir && !/[^\x00-\x7f]/.test(shortDir)) continue
    }
    const short = shortName(file)
    if (!short || /[^\x00-\x7f]/.test(short)) return file
  }
  return ''
}

// 作用：用 cmd 的 %~sI 取文件的 8.3 短路径（仅 Windows）；失败返回空串。
// 非 Windows 平台直接返回原路径（可直接打开 UTF-8 路径）。
function windowsShortName(file) {
  if (process.platform !== 'win32') return file  // other platforms open UTF-8 paths directly
  const result = spawnSync('cmd.exe', ['/d', '/c', `for %I in ("${file.replace(/"/g, '')}") do @echo %~sI`], { encoding: 'utf8', windowsHide: true })
  return result.status === 0 ? String(result.stdout || '').split(/\r?\n/)[0].trim() : ''
}

// 模块：STREAM 服务工厂。独立于 HiStream 的运行机制，自带 HTTP 接口（/api/stream/*）、
// 串行任务队列与 SSE 事件通道。
// 输入：resourceRoot/modelRoot（定位原生引擎）、json/body（请求读写辅助）、readTiff、
// 路径换算、runTask（由 server.mjs 注入的可选任务执行器）、documentsRoot（缺省 ~/Documents/Stream Studio）。
// 内部状态：clients（SSE 连接）、queue（排队任务）、active（当前任务，同一时刻最多一个）。
// 2026-12-15：projectAssetPath（server.mjs 的资源路径解析）注入给 createProjectStore，供 atmosphere.lutFile 解析。
export function createStreamService({ resourceRoot, modelRoot, json, body, readTiff, readTiffBands = null, normalizeHostPath, windowsPath, runTask = null, documentsRoot = null, projectAssetPath = null }) {
  // 引擎可执行文件候选位置，按顺序取第一个存在者：安装包 engine/、开发构建 Release、Debug。
  const candidates = nativeEngineCandidates(resourceRoot, modelRoot)
  const documents = documentsRoot || join(homedir(), 'Documents', 'Stream Studio')
  // 定位用户文档中的 ERA5 包注册目录。
  const era5Directory = () => join(documents, 'era5-packs')
  // 定位通用气象强迫元数据目录。
  const forcingMetadataDirectory = () => join(documents, 'forcing-metadata')
  // 按通用元数据、旧版 ERA5 包顺序提供搜索目录。
  const projects = createProjectStore({ normalizeHostPath, windowsPath, forcingDirectories: () => [forcingMetadataDirectory(), era5Directory()], projectAssetPath })
  const forcingRules = createForcingRules({ normalizeHostPath, windowsPath })
  const rasters = createRasterTools({ readTiff, readTiffBands, normalizeHostPath, windowsPath })
  const clients = new Set()
  const queue = []
  let active = null
  let nextId = 1
  // 仓库根 = models 的上一级（开发机）；安装后那里是 app.asar，桥接层改用 <resources>/python。
  const python = createPythonBridge({ repoRoot: modelRoot ? dirname(modelRoot) : null, resourceRoot })
  // 返回 Python 任务的默认产品根目录。
  const pythonOutputRoot = () => join(documents, 'python')

  // 按已配置优先级取得本次引擎路径。
  const engine = () => resolveNativeEngine(candidates)
  // 根据引擎所在位置定位影像静态资源。
  const dataDir = () => join(dirname(engine()), 'stream-defined')
  // 按界面路径格式返回影像默认输出根目录。
  const defaultOutputRoot = () => windowsPath(join(documents, 'stream'))

  // 作用：向所有 SSE 客户端广播一条事件（data: JSON）。
  function emit(payload) {
    const line = `data: ${JSON.stringify(payload)}\n\n`
    for (const response of clients) response.write(line)
  }

  // 结束影像任务的引擎进程树；taskkill 失败时退回 child.kill。
  // 2026-12-15：实现移到 server/process-tree.mjs（与 Python 桥接共用）。
  const killChildTree = killProcessTree

  // 任务摘要：只暴露界面需要的字段（id、类型、状态、进度、阶段、输出目录、进程号、开始时间）。
  const summary = (job) => job && ({ id: job.id, kind: job.kind, label: job.label, status: job.status, progress: job.progress, stage: job.stage,
    outputDir: job.outputDir ? windowsPath(job.outputDir) : null, pid: job.child?.pid ?? null, startedAt: job.startedAt || null })

  // 作用：返回引擎与目录状态：引擎路径、是否存在、数据文件（classes.json 等四个）是否齐全，
  // 默认输出根、ERA5 包与强迫元数据目录，以及当前任务和排队任务。
  function status() {
    const executable = engine()
    return {
      executable: windowsPath(executable), executableExists: existsSync(executable),
      dataReady: ['classes.json', 'optipar_new.csv', 'Esun_.dat', 'Esky_.dat'].every((name) => existsSync(join(dataDir(), name))),
      defaultOutputRoot: defaultOutputRoot(), era5Directory: windowsPath(era5Directory()), forcingMetadataDirectory: windowsPath(forcingMetadataDirectory()),
      running: summary(active), queue: queue.map(summary)
    }
  }

  // 作用：提交/启动前确认引擎可执行文件与 stream-defined 参数目录存在，否则给出可操作的提示。
  function assertEngine() {
    const executable = engine()
    if (!existsSync(executable)) throw new Error(`找不到 stream-engine：${windowsPath(executable)}，请先运行 npm run build:engine`)
    if (!existsSync(join(dataDir(), 'classes.json'))) throw new Error('stream-engine 缺少 stream-defined 参数目录')
    return executable
  }

  // 作用：合并 patch 并重写输出目录下的 run-manifest.json（带 updatedAt）。
  function writeManifest(job, patch) {
    Object.assign(job.manifest, patch, { updatedAt: new Date().toISOString() })
    publishRunManifest(job.outputDir, job.manifest)
  }

  // 2026-11-24 (审核 S6): a run that did not complete (engine killed / crashed / failed) can leave a half-written
  // .tif behind, so only completed runs list products.
  const runProducts = (directory, status) => ['completed', 'non_converged'].includes(status) ? products(directory) : []

  // 枚举已生成产品，目录不存在时返回空列表。
  const products = (directory) => existsSync(directory)
    ? readdirSync(directory).filter((name) => PRODUCT_FILE.test(name) && ![SEPROJECT_FILE, 'run-manifest.json', 'run-config.json', 'scene.json', 'scene_summary.json'].includes(name)).map((name) => windowsPath(join(directory, name)))
    : []

  // 模块：串行任务队列。job 对象约定：kind/label/successCodes、start()（准备并调用 launch）、
  // collect(status)（结束后收集结果）；运行期字段 id/status/progress/stage/child/outputDir/
  // manifest/stopped/finished/startedAt。同一时刻只运行一个引擎进程。
  // ---------- queue ----------
  // 队列：同一输出根 + 同一配置（submissionKey）已在运行或排队时复用现有任务，不再重复入队。
  function enqueue(job) {
    job.id = nextId++
    job.status = 'queued'
    job.progress = 0
    job.stage = '排队中'
    queue.push(job)
    emit({ type: 'job-queued', job: summary(job) })
    // Start after the HTTP reply so the submitting page knows the job id before its events arrive.
    setImmediate(pump)
    return summary(job)
  }

  // 作用：当前没有运行任务且队列非空时，取队首启动；start() 抛错则该任务按 failed 结束。
  function pump() {
    if (active || !queue.length) return
    const job = queue.shift()
    active = job
    try { job.start() } catch (error) {
      finish(job, 'failed', null, error.message)
    }
  }

  // 作用：任务收尾（幂等，job.finished 防重入）。
  // 步骤：1) 写 manifest（状态、退出码、产品列表，仅 completed 才列产品）；2) 调 collect 收集结果；
  // 3) 广播错误与 job-closed；4) 释放 active 并启动下一个任务。
  function finish(job, status, code, error) {
    if (job.finished) return
    job.finished = true
    job.status = status
    if (job.manifest) {
      try { writeManifest(job, { status, exitCode: code, finishedAt: new Date().toISOString(), products: runProducts(job.outputDir, status).map((path) => basename(path)),
        ...(job.convergenceNodes?.length ? { convergenceNodes: job.convergenceNodes } : {}), ...(error ? { error } : {}) }) } catch {}
    }
    let result = null
    try { result = job.collect?.(status, code) ?? null } catch (collectError) { error = error || collectError.message }
    try { job.cleanup?.() } catch {}
    if (error) emit({ type: 'job-log', job: summary(job), level: 'error', text: error })
    emit({ type: 'job-closed', job: summary(job), status, code, elapsed: job.startedAt ? Date.now() - job.startedAt : 0, result })
    if (active === job) active = null
    pump()
  }

  // 作用：启动引擎子进程并把输出转成事件。
  // 步骤：1) 若在启动前已被停止则直接以 stopped 收尾；2) spawn 引擎（工作目录为引擎目录）；
  // 3) stdout：进度行更新 progress/stage，其他非空行作日志；4) stderr：GDAL/PROJ 的
  // "ERROR n:"/"Warning n:" 诊断标为 diagnostic，其余标为 error；
  // 5) 进程关闭时按 successCodes 判定 completed/failed，被停止则为 stopped。
  function launch(job, args) {
    if (job.stopped) { finish(job, 'stopped', null); return }
    job.status = 'running'
    job.startedAt = Date.now()
    job.stage = job.command ? '启动 Python' : '启动引擎'
    // job.command（Python 任务）：{ executable, args, env, cwd }；否则启动 stream-engine。
    const executable = job.command ? job.command.executable : assertEngine()
    const child = spawn(executable, job.command ? job.command.args : args, { cwd: job.command?.cwd || dirname(executable),
      ...(job.command?.env ? { env: job.command.env } : {}), windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] })
    job.child = child
    // A stuck engine (network share, dead loop) would otherwise block the
    // serial queue forever. Reset the watchdog whenever stdout produces output
    // so long healthy PixelEB / forcing jobs are not killed mid-progress (B2-7).
    let watchdog = null
    // 撤销任务无进展计时并清空句柄。
    const stopWatchdog = () => { if (watchdog) { clearTimeout(watchdog); watchdog = null } }
    // 仅给启用超时且仍活动的任务设置看门狗。
    const armWatchdog = () => {
      if (!(JOB_TIMEOUT_MS > 0) || job.finished || job.stopped) return
      stopWatchdog()
      watchdog = setTimeout(() => {
        if (job.finished || job.stopped) return
        job.timedOut = true
        emit({ type: 'job-log', job: summary(job), level: 'error', text: `STREAM 连续 ${Math.round(JOB_TIMEOUT_MS / 60000)} 分钟无输出进度，已终止` })
        killChildTree(child)
      }, JOB_TIMEOUT_MS)
      watchdog.unref?.()
    }
    armWatchdog()
    emit({ type: 'job-started', job: summary(job) })
    createInterface({ input: child.stdout, crlfDelay: Infinity }).on('line', (line) => {
      armWatchdog()
      if (job.manifest?.mode === 'eb' && line.startsWith(ENERGY_CONVERGENCE_PREFIX)) {
        try {
          const report = JSON.parse(line.slice(ENERGY_CONVERGENCE_PREFIX.length))
          if (['passed', 'warning', 'aborted'].includes(report?.convergenceStatus) && Number.isFinite(report.unconvergedFraction)) {
            job.convergenceNodes.push(report)
            if (report.convergenceStatus !== 'passed') emit({ type: 'job-log', job: summary(job),
              level: report.convergenceStatus === 'aborted' ? 'error' : 'warning',
              text: `时次 ${report.time || report.nodeIndex + 1} 未收敛像元 ${report.failedUnits}/${report.totalUnits}（${convergencePercent(report.unconvergedFraction)}）` })
            return
          }
        } catch {}
      }
      const match = PROGRESS.exec(line)
      if (match) {
        job.progress = Number(match[1]); job.stage = match[2]
        emit({ type: 'job-progress', job: summary(job) })
      } else if (line.trim()) {
        const text = line.replace(/^\[STREAM\]\s*/, '')
        // 2026-12-01: the engine marks suspicious-but-survived events with "警告：" — show them as warnings, not plain info.
        emit({ type: 'job-log', job: summary(job), ...(/^警告[:：]/.test(text) ? { level: 'warning' } : {}), text })
      }
    })
    createInterface({ input: child.stderr, crlfDelay: Infinity }).on('line', (line) => {
      if (!line.trim()) return
      const text = line.replace(/^\[STREAM\]\s*/, '')
      // GDAL/PROJ library diagnostics ("ERROR 1: PROJ: ...", "Warning 1: ...") are not engine failures.
      emit({ type: 'job-log', job: summary(job), level: /^(ERROR|Warning) \d+: /.test(text) ? 'diagnostic' : 'error', text })
    })
    child.on('error', (error) => {
      stopWatchdog()
      emit({ type: 'job-log', job: summary(job), level: 'error', text: error.message })
      if (!child.pid) finish(job, 'failed', null, error.message)
    })
    child.on('close', (code) => {
      stopWatchdog()
      if (job.timedOut) return finish(job, 'failed', code, `连续 ${Math.round(JOB_TIMEOUT_MS / 60000)} 分钟无输出进度，已终止`)
      const convergence = job.convergenceNodes
      const thresholdStopped = code === ENGINE_EXIT.convergenceAborted && convergence?.some(node => node.convergenceStatus === 'aborted')
      const convergenceWarning = code === ENGINE_EXIT.nonConverged && convergence?.some(node => node.convergenceStatus === 'warning')
      const status = job.stopped ? 'stopped' : thresholdStopped ? 'convergence_aborted' : convergenceWarning ? 'non_converged'
        : job.successCodes.includes(code) ? 'completed' : 'failed'
      finish(job, status, code)
    })
  }

  // 作用：停止任务。排队中的直接移出并广播关闭；已激活但引擎尚未启动的只打标记；
  // 运行中的 Windows 用 taskkill /T /F 结束整个进程树（失败再 child.kill），其他平台发 SIGTERM。
  // 返回 { stopped }，找不到对应运行任务时为 false。
  function stop(id) {
    const target = Number(id)
    if (id === undefined || id === null || !Number.isInteger(target)) throw new Error('任务 id 无效')
    const queued = queue.findIndex((job) => job.id === target)
    if (queued >= 0) {
      const [job] = queue.splice(queued, 1)
      job.finished = true
      job.status = 'stopped'
      try { job.notifyFinished?.('stopped', { products: [], summary: null, convergenceNodes: [] }) } catch {}
      try { job.cleanup?.() } catch {}
      emit({ type: 'job-closed', job: { ...summary(job), status: 'stopped' }, status: 'stopped', code: null, elapsed: 0 })
      return { stopped: true }
    }
    // FIX(2026-11-24 S7): an active job whose engine has not been spawned yet (start() still preparing the run) is marked
    // stopped; launch() then closes it without spawning, instead of the click being ignored.
    if (active && active.id === target && !active.child && !active.finished) { active.stopped = true; return { stopped: true } }
    if (!active?.child || active.id !== target) return { stopped: false }
    active.stopped = true
    if (process.platform === 'win32') {
      const child = active.child
      spawn('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true })
        .on('error', () => child.kill())
        .on('close', (code) => { if (code !== 0) child.kill() })
    } else active.child.kill('SIGTERM')
    return { stopped: true }
  }

  // 模块：影像模拟运行（提交、读取、列表）。
  // submitRun 步骤：1) 校验引擎与输出根；2) 提交时先 buildEngineConfig 校验（坏参数不入队）；
  // 3) 检查气象数据包路径的非 ASCII 可达性；4) 入队，真正启动时才建输出目录并写
  // seproject.json 和 run-manifest.json，再调用 launch。
  // ---------- image runs ----------
  // options.onFinished(outputDir, status, result)：任务结束后回调（Python 任务回退到引擎时写 summary.json 用）。
  function submitRun(data, options = {}) {
    assertEngine()
    const scene = structuredClone(data.scene && typeof data.scene === 'object' ? data.scene : data)
    const projectPath = scene.projectPath || data.projectPath
    const requestedRoot = scene.outputRoot || data.outputRoot
    const scope = projectPath ? projectHistoryScope({ workspace: 'pixel', projectPath, outputRoot: requestedRoot },
      { normalizeHostPath, readPixel: projects.readProjectFile }) : null
    if (scope) {
      mapStreamScenePaths(scene, file => windowsPath(resolve(scope.base, normalizeHostPath(String(file).trim()))))
      scene.projectPath = windowsPath(scope.project)
    }
    const root = scope?.root || normalizeHostPath(String(requestedRoot || defaultOutputRoot()).trim().replace(/^"|"$/g, ''))
    if (!isAbsolute(root)) throw new Error('输出目录须为绝对路径')
    // 运行名：只保留字母、数字、下划线、连字符（其他替换为 _），最长 64 字符，空则用 image。
    const name = String(scene.name || data.name || 'image').replace(/[^\p{L}\p{N}_-]+/gu, '_').replace(/^_+|_+$/g, '').slice(0, 64) || 'image'
    // 同一输出根 + 同一配置（字段顺序无关）视为重复提交：复用现有任务，而不是再排一个。
    const dedupeKey = submissionKey(root, scene)
    const duplicate = (active && active.kind === 'image' && !active.finished && active.dedupeKey === dedupeKey ? active : null)
      || queue.find(job => job.kind === 'image' && !job.finished && job.dedupeKey === dedupeKey)
    if (duplicate) {
      if (typeof options.onFinished === 'function') {
        duplicate.onFinishedCallbacks = duplicate.onFinishedCallbacks || []
        duplicate.onFinishedCallbacks.push(options.onFinished)
      }
      return { ...summary(duplicate), duplicate: true }
    }
    // Validate now so a bad form fails at submission rather than in the queue.
    // probe 仅用于提交期校验与取数据包路径；真正使用的配置在 start() 里重新生成（输出目录不同）。
    const probe = projects.buildEngineConfig(scene, { outputDir: root, dataDir: dataDir() })
    // Unknown temperature.energy fields are ignored (old projects must keep running) but reported, in the reply and in the job log.
    const warnings = projects.sceneWarnings(scene)
    // 数据包路径：forcing.pack 优先，其次旧字段 era5.pack（与引擎、buildForcing 的取值顺序一致）。
    const pack = probe?.temperature?.forcing?.pack || probe?.temperature?.era5?.pack
    if (typeof pack === 'string' && pack) {
      const bad = unreachableNonAsciiPackFile(resolve(normalizeHostPath(pack)))
      if (bad) throw new Error(`气象强迫数据文件路径含非 ASCII 字符且系统没有短文件名，引擎无法打开：${windowsPath(bad)}。请把数据包移到纯英文路径下后重新登记`)
    }
    const sourceInput = scope ? { path: scope.project, sha256: createHash('sha256').update(readFileSync(scope.project)).digest('hex') } : null
    const onFinishedCallbacks = typeof options.onFinished === 'function' ? [options.onFinished] : []
    const job = {
      kind: 'image', label: name, successCodes: [ENGINE_EXIT.ok], dedupeKey, convergenceNodes: [],
      onFinishedCallbacks,
      // 确保任务完成回调最多通知一次。
      notifyFinished(status, collected) {
        if (job.notifiedFinished) return
        job.notifiedFinished = true
        for (const callback of job.onFinishedCallbacks) {
          try { callback(job.outputDir || null, status, collected) } catch {}
        }
      },
      // 按运行名和 UTC 时间生成独立运行目录并提交工程。
      start() {
        // 输出目录名 = <运行名>_<时间戳>；时间戳为 UTC ISO 串，冒号和点换成连字符。
        const runId = new Date().toISOString().replace(/[:.]/g, '-')
        job.outputDir = join(resolve(root), `${name}_${runId}`)
        // FIX(2026-11-24 S5): build (= validate) the configuration first, so a failure leaves no empty output folder behind.
        const config = projects.buildEngineConfig(scene, { outputDir: job.outputDir, dataDir: dataDir() })
        mkdirSync(job.outputDir, { recursive: true })
        const mode = `pixel${config.temperature.mode}`
        const configPath = join(job.outputDir, SEPROJECT_FILE)
        writeFileSync(configPath, stringifyEngineProject(mode, { [mode]: config }), 'utf8')
        // 2026-12-11 像元引擎 GPU 版本：计算后端 scene.computeBackend（cpu | gpu | auto，缺省 auto）；环境变量
        // STREAM_ENGINE_COMPUTE_BACKEND 优先。auto：引擎优先 GPU，场景小到 CPU 更快时用 CPU；gpu 不可用时回退 CPU 并写 warning。
        const requestedBackend = String(process.env.STREAM_ENGINE_COMPUTE_BACKEND || scene.computeBackend || 'auto').trim().toLowerCase()
        const backend = ['cpu', 'gpu', 'auto'].includes(requestedBackend) ? requestedBackend : 'auto'
        job.manifest = { kind: 'stream-image-run', schemaVersion: 2, runId, name, outputDir: windowsPath(job.outputDir), status: 'running',
          mode: config.temperature.mode, overpass: config.overpass, startedAt: new Date().toISOString(), engine: windowsPath(engine()),
          ...(sourceInput ? { sourceInput, projectPath: windowsPath(scope.project) } : {}),
          computeBackend: backend, ...pixelHistoryConfig(config) }
        writeManifest(job, {})
        for (const text of warnings) emit({ type: 'job-log', job: summary(job), level: 'warning', text: '警告：' + text })
        // B2-1（2026-12-14）：影像运行目录就是用户的最终产品（输出根由用户选定，没有副本），默认不再自动清理；
        // 只有显式设置 STREAM_STUDIO_IMAGE_RUNS_PRUNE=1 时才按保留策略（默认 30 次 / 50 GB）清理影像运行，本次运行受保护。
        if (imageRunPruneEnabled()) {
          void pruneRunsInBackground({ runsDirectory: root, protect: [runId, basename(job.outputDir)], kinds: IMAGE_RUN_KINDS,
            // 通过任务日志事件推送当前状态和消息。
            notify: (text) => emit({ type: 'job-log', job: summary(job), text }) })
        }
        launch(job, [configPath, '--backend', backend])
      },
      // 任务结束后从输出目录读取摘要并整理结果。
      collect(status) {
        let result = null
        if (job.outputDir) {
          try { result = JSON.parse(readFileSync(join(job.outputDir, 'scene_summary.json'), 'utf8')) } catch {}
        }
        const collected = { products: job.outputDir ? runProducts(job.outputDir, status) : [], summary: result, convergenceNodes: job.convergenceNodes }
        job.notifyFinished(status, collected)
        return collected
      }
    }
    return { ...enqueue(job), ...(warnings.length ? { warnings } : {}) }
  }

  // 作用：读取一次运行的输出目录，返回清单、摘要（scene_summary.json）、配置与产品列表。
  // 说明：同时兼容旧版 stream-scene-run 清单与 scene-config.json；类型栅格路径若是相对路径
  // 则按输出目录解析（随包参考结果可整体拷贝）；读取失败时给出面向用户的提示。
  function readRun(directory) {
    const text = String(directory || '').trim()
    if (!text) throw new Error('未指定运行输出目录')
    const outputDir = resolve(normalizeHostPath(text))
    // Friendly messages instead of the raw ENOENT / JSON.parse text.
    if (!existsSync(outputDir) || !statSync(outputDir).isDirectory()) throw new Error(`找不到运行输出目录：${windowsPath(outputDir)}（可能已被移动或删除）`)
    const manifestPath = join(outputDir, 'run-manifest.json')
    if (!existsSync(manifestPath)) throw new Error(`该目录不是遥感影像模拟的输出目录（缺少 run-manifest.json）：${windowsPath(outputDir)}`)
    let manifest
    try { manifest = JSON.parse(readFileSync(manifestPath, 'utf8')) } catch { throw new Error(`运行记录 run-manifest.json 无法读取或已损坏：${windowsPath(outputDir)}`) }
    if (manifest?.kind !== 'stream-image-run' && manifest?.kind !== 'stream-scene-run') throw new Error('不是遥感影像模拟的输出目录')
    let result = null, config = null
    try { result = JSON.parse(readFileSync(join(outputDir, 'scene_summary.json'), 'utf8')) } catch {}
    try {
      const project = JSON.parse(readFileSync(join(outputDir, SEPROJECT_FILE), 'utf8').replace(/^\uFEFF/, ''))
      // 2026-12-15：manifest.mode 可能是 rt / eb，也可能已是 pixelrt / ePixelRT 等协议名（此前拼成 pixelpixelrt 取不到）；
      //   先按统一协议归一，再在 modes 的各个键（归一后比较）里查找。
      const rawMode = String(manifest.mode || 'rt').trim()
      const wanted = normalizeSolverMode(rawMode) || normalizeSolverMode(`pixel${rawMode}`)
      if (isEngineProject(project) && isPixelSolver(wanted)) {
        config = engineProjectSection(project, wanted) ?? null
      }
    } catch {}
    for (const file of ['run-config.json', 'scene-config.json']) {
      if (config) break
      try { config = JSON.parse(readFileSync(join(outputDir, file), 'utf8')) } catch {}
    }
    const typeField = config?.surface?.type || config?.inputs?.type
    const typeFile = typeField?.file || null
    const typeBand = Number(typeField?.band) || 1
    return { outputDir: windowsPath(outputDir), runId: manifest.runId, status: manifest.status, startedAt: manifest.startedAt,
      finishedAt: manifest.finishedAt || null, mode: manifest.mode || 'rt', overpass: manifest.overpass || result?.overpass || null,
      // Shipped reference runs store the land-type path relative to the run folder so they survive being copied.
      typeFile: typeFile && !isAbsolute(typeFile) ? windowsPath(resolve(outputDir, typeFile)) : typeFile,
      typeBand, convergenceNodes: manifest.convergenceNodes || [],
      products: runProducts(outputDir, manifest.status), summary: result, config }
  }

  // 作用：列出输出根目录下的运行记录（含 run-manifest.json 的子目录），按开始时间倒序，最多 50 条。
  // 只读 run-manifest.json：scene_summary 与 run-config 可能很大，列表阶段不需要它们（runInfo 需要时再读）。
  function listRuns(root) {
    const directory = resolve(normalizeHostPath(String(root || defaultOutputRoot()).trim()))
    if (!existsSync(directory)) return []
    const entries = []
    for (const outputDir of runDirectories(directory)) {
      const manifestPath = join(outputDir, 'run-manifest.json')
      try {
        const manifest = JSON.parse(readFileSync(manifestPath, 'utf8'))
        if (!manifest?.runId) continue
        entries.push({ outputDir: windowsPath(outputDir), name: basename(outputDir), status: manifest.status,
          startedAt: manifest.startedAt, mode: manifest.mode || 'rt' })
      } catch {}
    }
    // 先排序截断，避免为几百个历史目录都做完整解析。
    return entries.sort((a, b) => String(b.startedAt).localeCompare(String(a.startedAt))).slice(0, 50)
  }

  // 模块：气象数据包（ERA5 / 通用强迫包）的登记、列表与检查。
  // ---------- ERA5 packs ----------
  // 作用：读取数据包索引并生成界面摘要；kind 不是数据包时返回 null。
  // 说明：旧索引没有 fullYear/period 时按整年推出；skt/stl1/stl2 不再是必需变量
  // （EB 初值已改用 2 m 气温），故从缺失/不完整列表里排除，并据此重新判定 complete。
  function packSummary(path) {
    const pack = JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, ''))
    if (!PACK_KINDS.includes(pack.kind)) return null
    // Indexes registered before time-period packs only ever completed for a whole calendar year.
    const fullYear = pack.fullYear ?? Boolean(pack.complete)
    const period = pack.period || (fullYear ? { start: `${pack.year}-01-01T00:00:00Z`, end: `${pack.year}-12-31T23:00:00Z` } : null)
    // 2026-11-24: skt / stl1 are no longer required (EB initial values come from the 2 m air temperature; skt is only
    // read for water pixels). Indexes registered earlier may list them as missing or incomplete: do not block on that.
    const optionalNow = new Set(['skt', 'stl1', 'stl2'])
    const missingVariables = (pack.missingVariables || []).filter((name) => !optionalNow.has(name))
    const incompleteVariables = (pack.incompleteVariables || []).filter((name) => !optionalNow.has(name))
    const complete = Boolean(pack.complete) || (missingVariables.length === 0 && incompleteVariables.length === 0 &&
      ((pack.missingVariables || []).length + (pack.incompleteVariables || []).length) > 0)
    return { path: windowsPath(path), label: pack.label || `${String(pack.product || 'era5').toUpperCase()} ${period ? period.start.slice(0, 10) : pack.year}`, product: pack.product,
      year: pack.year, period, fullYear, complete, files: (pack.files || []).length, variables: pack.variables || {},
      missingVariables, incompleteVariables, grid: pack.grid, createdAt: pack.createdAt || pack.created,
      // stream-forcing-pack (non-ERA5 gridded sources) carries the metadata it was registered with and its record step.
      kind: pack.kind, metadata: typeof pack.metadata === 'string' ? pack.metadata : null, stepHours: Number(pack.stepHours) || 1 }
  }

  // 作用：列出气象数据包摘要：登记目录里的索引（external=false）加上工程指向的其他位置的索引
  // （external=true）。排序：已登记在前，同组内按起始时间新→旧，再按标签。解析失败的索引被忽略。
  // Registered packs plus any pack a project points at elsewhere (for example one shipped inside the project).
  function listPacks(include = []) {
    const directory = era5Directory()
    const registered = existsSync(directory) ? readdirSync(directory).filter((name) => /\.json$/i.test(name)).map((name) => join(directory, name)) : []
    const extra = (Array.isArray(include) ? include : []).map((value) => resolve(normalizeHostPath(String(value || '').trim().replace(/^"|"$/g, ''))))
      .filter((path) => /\.json$/i.test(path) && existsSync(path) && !registered.some((item) => item.toLowerCase() === path.toLowerCase()))
    return [...registered.map((path) => [path, false]), ...extra.map((path) => [path, true])].map(([path, external]) => {
      try { const pack = packSummary(path); return pack && { ...pack, external } } catch { return null }
    }).filter(Boolean).sort((a, b) => Number(a.external) - Number(b.external) || String(b.period?.start || b.year).localeCompare(String(a.period?.start || a.year)) || String(a.label).localeCompare(String(b.label)))
  }

  // 作用：把 NetCDF 文件登记为数据包索引（作为 'era5' 类任务入队），返回入队摘要。
  // 步骤：1) 校验文件（1–4096 个且都存在）；2) 判定是否通用来源：metadata（或 product）不是
  // era5/era5-land/auto 即走 forcing-register，内联对象会先存成 era5-packs/metadata/ 下的副本；
  // 3) 站点形态元数据不需要登记；4) 任务成功后若给了 label 则写回索引，失败则删除半成品索引与副本。
  // 注册任务的退出码 0 = 成功、3 = 校验/登记失败（main.cpp 的 registerPack 返回 false）。
  // ERA5 / ERA5-Land go through era5-register (unchanged); any other gridded source goes through forcing-register
  // with its metadata (a preset name, an inline object stored beside the index, or a metadata file).
  function registerPack(data) {
    assertEngine()
    const files = (Array.isArray(data.files) ? data.files : []).map((value) => resolve(normalizeHostPath(String(value || '').trim().replace(/^"|"$/g, ''))))
    if (!files.length) throw new Error('请选择逐时气象强迫 NetCDF 文件')
    if (files.length > 4096) throw new Error('气象强迫文件过多（上限 4096）')
    for (const file of files) if (!existsSync(file) || !statSync(file).isFile()) throw new Error(`气象强迫文件不存在：${windowsPath(file)}`)
    const rawMetadata = data.metadata === undefined || data.metadata === null || data.metadata === '' ? data.product : data.metadata
    const generic = rawMetadata !== undefined && rawMetadata !== null && rawMetadata !== '' && !['era5', 'era5-land', 'auto'].includes(rawMetadata)
    const product = ['era5', 'era5-land'].includes(rawMetadata) ? rawMetadata : 'auto'
    const label = String(data.label || '').trim().slice(0, 64)
    mkdirSync(era5Directory(), { recursive: true })
    const stamp = new Date().toISOString().replace(/[:.]/g, '-')
    const index = join(era5Directory(), `pack-${stamp}.json`)
    let args, metadataCopy = null, listPath = ''
    // 尽力移除临时输入清单，避免清理失败覆盖运行状态。
    const cleanupList = () => {
      if (!listPath) return
      try { if (existsSync(listPath)) unlinkSync(listPath) } catch {}
      listPath = ''
    }
    if (generic) {
      if (typeof rawMetadata === 'string' && rawMetadata.trim().toLowerCase() === 'station-csv') throw new Error('气象站点 CSV 无需登记，请直接在气象强迫面板中选择 CSV 文件')
      const resolved = forcingRules.resolveMetadata(rawMetadata, { projectPath: data.projectPath, directories: [era5Directory(), forcingMetadataDirectory()] })
      if (resolved.form === 'station') throw new Error('站点形态的气象强迫元数据无需登记数据包')
      let argument = resolved.metadata
      if (isPlainObject(resolved.metadata)) {
        metadataCopy = join(era5Directory(), 'metadata', `pack-${stamp}.metadata.json`)
        mkdirSync(dirname(metadataCopy), { recursive: true })
        writeFileSync(metadataCopy, JSON.stringify({ kind: 'stream-forcing-metadata', schemaVersion: 1, ...resolved.metadata }, null, 2) + '\n', 'utf8')
        argument = metadataCopy
      }
      args = ['forcing-register', index, '--metadata', String(argument)]
    } else args = ['era5-register', index, '--product', product]
    // Windows CreateProcess limits the command line to ~32767 chars.  A
    // year of daily/hourly NetCDF files easily exceeds it, so switch to a
    // file list understood by the engine (--files-from).
    const fileArgs = files.map(windowsPath)
    const inlineLength = [...args, ...fileArgs].reduce((sum, value) => sum + String(value).length + 3, 0)
    if (inlineLength > 30_000) {
      listPath = join(era5Directory(), `pack-${stamp}.files.txt`)
      writeFileSync(listPath, files.join('\n') + '\n', 'utf8')
      args = [...args, '--files-from', listPath]
    } else args = [...args, ...fileArgs]
    const job = {
      kind: 'era5', label: label || '气象数据包', successCodes: [0],
      cleanup: cleanupList,
      // 用已组装的参数启动队列中的强迫任务。
      start() { launch(job, args) },
      // 非正常结束时处理未完成的索引，避免误用。
      collect(status) {
        if (status !== 'completed') {
          try { if (existsSync(index)) unlinkSync(index) } catch {}
          try { if (metadataCopy && existsSync(metadataCopy)) unlinkSync(metadataCopy) } catch {}
          return null
        }
        if (!existsSync(index)) return null
        const pack = JSON.parse(readFileSync(index, 'utf8'))
        if (label) { pack.label = label; writeFileSync(index, JSON.stringify(pack, null, 2) + '\n', 'utf8') }
        return { pack: packSummary(index) }
      }
    }
    return enqueue(job)
  }

  // 作用：只允许移除登记目录里的数据包索引，同时删除该索引名下 metadata/ 里的元数据副本。
  function removePack(value) {
    const path = resolve(normalizeHostPath(String(value || '').trim()))
    if (dirname(path).toLowerCase() !== resolve(era5Directory()).toLowerCase() || !existsSync(path)) throw new Error('只能移除登记目录中的气象数据包索引')
    if (!packSummary(path)) throw new Error('不是气象数据包索引')
    // A generic pack may own a metadata copy stored under <packs>/metadata/.
    try {
      const metadata = JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, '')).metadata
      if (typeof metadata === 'string' && /\.json$/i.test(metadata)) {
        const owned = resolve(dirname(path), metadata)
        if (dirname(owned).toLowerCase() === join(resolve(era5Directory()), 'metadata').toLowerCase() && existsSync(owned)) unlinkSync(owned)
      }
    } catch {}
    unlinkSync(path)
    return { removed: true, path: windowsPath(path) }
  }

  // 模块：气象强迫元数据的引擎调用与工程元数据文件读写。
  // ---------- forcing metadata ----------
  // Short engine calls (preset listing, forcing-check) run to completion outside the job queue, under a timeout.
  function runEngine(args, timeoutMs) {
    const executable = assertEngine()
    return new Promise((resolveRun, reject) => {
      execFile(executable, args, { cwd: dirname(executable), windowsHide: true, encoding: 'utf8', timeout: timeoutMs, maxBuffer: 8 * 1024 * 1024 }, (error, stdout, stderr) => {
        if (error && error.killed) return reject(new Error(`stream-engine 调用超时（${Math.round(timeoutMs / 1000)} s）：${args[0]}`))
        if (error && typeof error.code !== 'number') return reject(new Error(`无法运行 stream-engine：${error.message}`))
        resolveRun({ code: error ? error.code : 0, stdout: String(stdout || ''), stderr: String(stderr || '') })
      })
    })
  }

  // 预设内容缓存（预设随引擎版本固定，进程内只取一次）。
  const presetCache = new Map()
  // 作用：调用 stream forcing-preset 列出引擎支持的预设名（只保留 forcing.mjs 认识的名字），
  // 同时返回前端内置列表 builtin。
  async function listPresets() {
    const result = await runEngine(['forcing-preset'], FORCING_QUICK_TIMEOUT_MS)
    const names = result.stdout.split(/\r?\n/).map((line) => line.trim()).filter((line) => isPresetName(line))
    if (result.code !== 0 || !names.length) throw new Error(`stream forcing-preset 失败（退出码 ${result.code}）：${result.stderr.trim().slice(-300) || result.stdout.trim().slice(0, 300)}`)
    return { presets: names, builtin: FORCING_PRESETS }
  }

  // 根据名称读取指定气象预设。
  async function getPreset(name) {
    const text = String(name ?? '').trim()
    if (!isPresetName(text)) throw new Error(`未知的气象强迫预设 "${text}"；可用：${FORCING_PRESETS.join('、')}`)
    if (!presetCache.has(text)) {
      const result = await runEngine(['forcing-preset', text], FORCING_QUICK_TIMEOUT_MS)
      let preset
      try { preset = JSON.parse(result.stdout) } catch { preset = null }
      if (result.code !== 0 || !isPlainObject(preset)) throw new Error(`stream forcing-preset ${text} 失败（退出码 ${result.code}）：${result.stderr.trim().slice(-300)}`)
      presetCache.set(text, preset)
    }
    return { name: text, metadata: structuredClone(presetCache.get(text)) }
  }

  // 步骤：1) 解析元数据（预设/文件/对象）；2) 收集数据包与站点文件；3) 内联对象写入临时目录；
  // 4) 调 forcing-check --json（超时 60 s），0 表示通过，3 表示报告含校验错误，两者均可读报告；
  // 5) finally 删除临时目录。输出 { ok, errors, warnings, notes, resolved, form }。
  // metadata (preset name | object | file path) + optional data (pack index | station CSV files) -> engine forcing-check JSON.
  async function checkForcing(data) {
    const raw = data.metadata
    if (raw === undefined || raw === null || raw === '') throw new Error('请提供要校验的气象强迫元数据（预设名、元数据对象或文件路径）')
    const resolved = forcingRules.resolveMetadata(raw, { projectPath: data.projectPath, directories: [era5Directory(), forcingMetadataDirectory()] })
    const packText = String(data.pack ?? '').trim()
    const files = forcingRules.stationFiles(data.files)
    const dataArguments = []
    if (packText) dataArguments.push(windowsPath(forcingRules.packFile(packText)))
    dataArguments.push(...files)
    const scratch = mkdtempSync(join(tmpdir(), 'stream-forcing-'))
    try {
      let argument = resolved.metadata
      if (isPlainObject(argument)) {
        argument = join(scratch, 'metadata.json')
        writeFileSync(argument, JSON.stringify({ kind: 'stream-forcing-metadata', schemaVersion: 1, ...resolved.metadata }), 'utf8')
      }
      const args = ['forcing-check', String(argument), ...(dataArguments.length ? ['--data', ...dataArguments] : []), '--json']
      const result = await runEngine(args, FORCING_CHECK_TIMEOUT_MS)
      if (![0, 3].includes(result.code)) throw new Error(`stream forcing-check 异常结束（退出码 ${result.code}）：${(result.stderr.trim() || result.stdout.trim()).slice(-400)}`)
      let report
      try { report = JSON.parse(result.stdout) } catch { throw new Error(`stream forcing-check 输出无法解析：${result.stdout.trim().slice(0, 300)}`) }
      return { ok: report.ok === true, errors: report.errors || [], warnings: report.warnings || [], notes: report.notes || [], resolved: report.resolved || null, form: resolved.form }
    } finally { try { rmSync(scratch, { recursive: true, force: true }) } catch {} }
  }

  // 工程元数据文件名限制为 forcing-metadata*.json（缺省 forcing-metadata.json），防止写到任意文件名。
  const metadataFileName = (value) => {
    const name = String(value || FORCING_METADATA_FILE).trim()
    if (!/^forcing-metadata[\w.-]*\.json$/.test(name)) throw new Error(`元数据文件名须形如 ${FORCING_METADATA_FILE}`)
    return name
  }

  // 作用：由已保存的工程文件路径得到其所在目录；工程未保存时提示先保存。
  function projectDirectory(value) {
    const text = String(value || '').trim()
    if (!text) throw new Error('请先保存工程，再保存工程元数据')
    const path = resolve(normalizeHostPath(text.replace(/^"|"$/g, '')))
    if (!isAbsolute(path) || !/\.json$/i.test(path) || !existsSync(path) || !statSync(path).isFile()) throw new Error('请先保存工程，再保存工程元数据')
    return dirname(path)
  }

  // 作用：把元数据对象校验后写入工程目录（先写 .tmp 再 rename，避免写一半被读到）。
  function saveProjectMetadata(data) {
    const directory = projectDirectory(data.projectPath)
    const metadata = data.metadata
    if (!isPlainObject(metadata)) throw new Error('气象强迫元数据须为对象')
    forcingRules.assertInlineSize(metadata)
    const document = { kind: 'stream-forcing-metadata', schemaVersion: 1, ...metadata }
    forcingRules.checkDocument(document, '气象强迫元数据')
    const target = join(directory, metadataFileName(data.fileName))
    const text = JSON.stringify(document, null, 2) + '\n'
    const temporary = `${target}.${process.pid}.tmp`
    writeFileSync(temporary, text, 'utf8')
    renameSync(temporary, target)
    return { path: windowsPath(target), bytes: Buffer.byteLength(text, 'utf8') }
  }

  // 作用：读取工程元数据；data.import 为真时读取任意位置的文件（只回显给编辑器），
  // 否则只允许工程目录、数据包目录或元数据目录内的文件。文件不存在返回 { exists: false }。
  function readProjectMetadata(data) {
    if (data.import) { // metadata picked anywhere: read back to the editor only
      const { path, document } = forcingRules.importMetadataFile(data.path)
      return { exists: true, path: windowsPath(path), metadata: document }
    }
    const directory = projectDirectory(data.projectPath)
    const target = data.path ? String(data.path) : join(directory, metadataFileName(data.fileName))
    const absolute = resolve(normalizeHostPath(target))
    if (!existsSync(absolute)) return { exists: false, path: windowsPath(absolute) }
    const { path, document } = forcingRules.readMetadataFile(absolute, [directory, era5Directory(), forcingMetadataDirectory()])
    return { exists: true, path: windowsPath(path), metadata: document }
  }

  // 模块：文件/目录浏览对话框。Windows 下用 PowerShell（-STA）弹出系统对话框，
  // 其他平台提示直接粘贴路径。kind 决定过滤器与是否多选。
  // ---------- dialogs ----------
  // 作用：文件/目录选择对话框。同一时间只允许一个对话框：重复点击复用进行中的 Promise，
  // 而不是再起一个 PowerShell；90 s 未操作则超时取消（execFile 的 timeout 会结束进程）。
  let pendingPick = null
  // 相同类型的选择请求共用正在进行的对话框。
  function pick(kind) {
    if (pendingPick?.kind === kind) return pendingPick.promise
    if (pendingPick) throw new Error('另一个文件或目录选择框已打开，请完成后重试')
    const promise = runPick(kind).finally(() => { pendingPick = null })
    pendingPick = { kind, promise }
    return promise
  }

  // 按资源类型打开 Windows 原生路径选择框。
  function runPick(kind) {
    if (process.platform !== 'win32') throw new Error('浏览选择仅在 Windows 上可用，请直接粘贴绝对路径')
    const filters = {
      file: ['选择栅格文件', '栅格 (*.tif;*.tiff;*.img;*.dat;*.nc;*.h5;*.hdf)|*.tif;*.tiff;*.img;*.dat;*.nc;*.h5;*.hdf|所有文件 (*.*)|*.*', false],
      project: ['打开遥感影像模拟工程', 'STREAM 工程 (*.json)|*.json|所有文件 (*.*)|*.*', false],
      era5: ['选择逐小时气象强迫 NetCDF 文件（可多选，覆盖一天到一年均可；ERA5 / ERA5-Land 为用例）', 'NetCDF (*.nc;*.nc4)|*.nc;*.nc4|所有文件 (*.*)|*.*', true],
      station: ['选择气象站点 CSV 文件（可多选）', 'CSV (*.csv;*.txt;*.dat)|*.csv;*.txt;*.dat|所有文件 (*.*)|*.*', true],
      coefficients: ['选择分裂窗系数文件', '系数 (*.json;*.txt)|*.json;*.txt|所有文件 (*.*)|*.*', false],
      metadata: ['选择气象强迫元数据文件', '元数据 (*.json)|*.json|所有文件 (*.*)|*.*', false]
    }
    const script = kind === 'folder' ? [
      "$ErrorActionPreference = 'Stop'", 'Add-Type -AssemblyName System.Windows.Forms',
      '$dialog = New-Object System.Windows.Forms.FolderBrowserDialog',
      "$dialog.Description = '选择目录'",
      'if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { Write-Output $dialog.SelectedPath }'
    ] : [
      "$ErrorActionPreference = 'Stop'", 'Add-Type -AssemblyName System.Windows.Forms',
      '$dialog = New-Object System.Windows.Forms.OpenFileDialog',
      `$dialog.Title = '${filters[kind][0]}'`,
      `$dialog.Filter = '${filters[kind][1]}'`,
      '$dialog.CheckFileExists = $true',
      `$dialog.Multiselect = $${filters[kind][2] ? 'true' : 'false'}`,
      'if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { $dialog.FileNames | ForEach-Object { Write-Output $_ } }'
    ]
    // 选择对话框：同一时间只允许一个，90 s 超时（见 pick / runPick）。
    return new Promise((resolveChoice, reject) => {
      execFile('powershell.exe', ['-NoProfile', '-STA', '-Command', '[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; ' + script.join('; ')],
        { windowsHide: false, encoding: 'utf8', maxBuffer: 1024 * 1024, timeout: 90_000 }, (error, stdout, stderr) => {
          if (error?.killed) return reject(new Error('选择对话框超过 90 s 未操作，已取消'))
          if (error) return reject(new Error(String(stderr || '').trim() || error.message))
          resolveChoice(String(stdout || '').split(/\r?\n/).map((line) => line.trim()).filter(Boolean))
        })
    })
  }

  // 模块：Python 任务（2026-12-06，LS4T 并入）。请求格式见 docs/python-tasks.md。
  // 执行顺序：Python 可用且任务就绪 → python -m streamcore.run <outputDir>/request.json；
  // 否则有引擎实现的任务（目前是分裂窗）改由引擎执行，结果摘要写 executor=engine 并标注；都不行时报错说明缺什么。
  // Python 运行失败（退出码非 0）且任务有引擎实现时，自动再排一个引擎任务（结果同样标注）。
  // ---------- python tasks ----------
  function writePythonSummary(outputDir, patch) {
    const path = join(outputDir, 'summary.json')
    let summary = {}
    try { summary = JSON.parse(readFileSync(path, 'utf8')) } catch {}
    mkdirSync(outputDir, { recursive: true })
    writeFileSync(path, JSON.stringify({ kind: 'stream-python-result', schemaVersion: 1, ...summary, ...patch }, null, 2) + '\n', 'utf8')
  }

  // 把任务状态增量合并到 Python 运行清单。
  function writePythonManifest(outputDir, patch) {
    const path = join(outputDir, 'run-manifest.json')
    let manifest = null
    try { manifest = JSON.parse(readFileSync(path, 'utf8')) } catch {}
    if (!manifest || typeof manifest !== 'object') return
    writeFileSync(path, JSON.stringify({ ...manifest, ...patch }, null, 2) + '\n', 'utf8')
  }

  // 为有原生等价实现的任务提交引擎替代运行。
  function submitEngineFallback(request, outputDir, planned) {
    // jax.stream_project：交给引擎的是同一个 Studio 工程（按工程自己的输出目录与相对路径运行）。
    let data
    if (planned.projectFile) {
      const scene = projects.readProjectFile(planned.projectFile)
      if (!scene) throw new Error(`不能改由引擎执行：${windowsPath(planned.projectFile)} 不是 Studio 的 STREAM 工程（引擎回退只支持 Studio 工程文件）`)
      const { outputRoot: _ignored, ...rest } = scene.scene && typeof scene.scene === 'object' ? scene.scene : scene
      data = { scene: { ...rest, projectPath: windowsPath(planned.projectFile) } }
    } else data = { scene: { ...planned.scene, outputRoot: windowsPath(outputDir) } }
    return submitRun(data, {
      // 将替代运行状态和产品映射回原 Python 任务。
      onFinished: (engineDir, status, collected) => {
        const succeeded = ['completed', 'non_converged'].includes(status)
        const finalStatus = succeeded ? 'completed' : (status === 'stopped' ? 'stopped' : 'failed')
        const finishedAt = new Date().toISOString()
        const enginePath = engineDir ? windowsPath(engineDir) : null
        const productFiles = (collected?.products || []).map((file) => ({ file: windowsPath(file) }))
        writePythonSummary(outputDir, {
          task: request.task, status: finalStatus,
          executor: 'engine', executorNote: '由引擎执行',
          ...(enginePath ? { engineOutputDir: enginePath } : {}), engineStatus: status,
          degraded: planned.degraded, warnings: [], ...(succeeded ? { errors: [] } : {}),
          products: productFiles,
          result: collected?.summary?.inversion || collected?.summary || null, finishedAt
        })
        writePythonManifest(outputDir, {
          status: finalStatus, executor: 'engine', engineStatus: status,
          ...(enginePath ? { engineOutputDir: enginePath } : {}),
          products: (collected?.products || []).map((file) => basename(file)),
          finishedAt, ...(succeeded ? { error: undefined } : {})
        })
      }
    })
  }

  // 复制请求并选择解释器执行或可用的引擎回退。
  async function submitPython(data) {
    const request = structuredClone(data && data.request && typeof data.request === 'object' ? data.request : data)
    if (request && typeof request === 'object' && !request.outputDir) {
      const stamp = new Date().toISOString().replace(/[:.]/g, '-')
      request.outputDir = windowsPath(join(pythonOutputRoot(), `${String(request.task || 'task').replace(/[^\w.-]+/g, '_')}_${stamp}`))
    }
    // 2026-12-15：outputDir 须为本机绝对路径，拒绝 UNC 网络路径（与 server.mjs /api/open 的检查一致），再 mkdirSync。
    if (request && request.outputDir !== undefined) {
      const raw = normalizeHostPath(String(request.outputDir ?? '').trim().replace(/^"|"$/g, ''))
      if (typeof request.outputDir !== 'string' || !raw || !isAbsolute(raw)) throw new Error('Python 任务的 outputDir 须为绝对路径')
      if (/^[\\/]{2}/.test(raw) || /^[\\/]{2}/.test(resolve(raw))) throw new Error('Python 任务的 outputDir 不支持网络（UNC）路径')
      request.outputDir = windowsPath(resolve(raw))
    }
    const planned = await python.plan(request, { preferEngine: data?.executor === 'engine', reason: data?.executor === 'engine' ? '请求指定由引擎执行' : '' })
    const outputDir = resolve(normalizeHostPath(request.outputDir))
    if (planned.mode === 'engine') {
      const summary = submitEngineFallback(request, outputDir, planned)
      return { ...summary, executor: 'engine', degraded: planned.degraded, outputDir: windowsPath(outputDir) }
    }
    const label = `Python ${request.task}`
    const job = {
      kind: 'python', label, successCodes: [0],
      command: { ...planned.command, args: ['-X', 'utf8', '-B', '-m', 'streamcore.run', join(outputDir, 'request.json')] },
      // 创建 Python 输出目录并启动已入队的任务。
      start() {
        job.outputDir = outputDir
        mkdirSync(outputDir, { recursive: true })
        writeFileSync(join(outputDir, 'request.json'), JSON.stringify(request, null, 2) + '\n', 'utf8')
        const runId = new Date().toISOString().replace(/[:.]/g, '-')
        job.manifest = { kind: 'stream-python-run', schemaVersion: 1, runId, task: request.task, outputDir: windowsPath(outputDir), status: 'running',
          executor: 'python', interpreter: windowsPath(planned.interpreter), interpreterSource: planned.source, startedAt: new Date().toISOString() }
        writeManifest(job, {})
        launch(job, [])
      },
      // 读取 Python 摘要并结合退出状态整理完成信息。
      collect(status, code) {
        let summary = null
        try { summary = JSON.parse(readFileSync(join(outputDir, 'summary.json'), 'utf8')) } catch {}
        let fallback = null
        const invalidRequest = code === 2 || summary?.status === 'invalid'
        if (status === 'failed' && !invalidRequest && ENGINE_FALLBACK_TASK(request.task)) {
          try {
            const again = python.planEngineFallback(request, `Python 运行失败：${summary?.errors?.[0] || '退出码非 0'}`)
            fallback = submitEngineFallback(request, outputDir, again)
            emit({ type: 'job-log', job: { id: job.id, kind: job.kind, label }, level: 'warning', text: `警告：Python 任务失败，已改由引擎执行（任务 ${fallback.id}）` })
          } catch (error) {
            emit({ type: 'job-log', job: { id: job.id, kind: job.kind, label }, level: 'error', text: `Python 任务失败，引擎回退也不可用：${error.message}` })
          }
        }
        return { executor: 'python', summary, outputDir: windowsPath(outputDir), ...(fallback ? { fallbackJob: fallback } : {}) }
      }
    }
    return { ...enqueue(job), executor: 'python', interpreter: windowsPath(planned.interpreter), outputDir: windowsPath(outputDir) }
  }

  // 模块：路由表与请求分发。routes 的键为 "方法 路径"，值为 (请求体) => 结果（可为 Promise）；
  // handle 返回 false 表示不是本服务的接口，由 server.mjs 继续处理。
  // ---------- routes ----------
  const routes = {
    // 返回当前影像任务状态。
    'GET /api/stream/status': () => status(),
    // 接收影像模拟请求并交由队列执行。
    'POST /api/stream/run': (data) => submitRun(data),
    // 请求停止指定任务。
    'POST /api/stream/stop': (data) => stop(data.id),
    // 检查输入数据并返回可用的元信息。
    'POST /api/stream/inspect': (data) => ({ rasters: rasters.inspectRasters(data.paths) }),
    // raster 与 class-stats 的整幅 readTiff 解码由 runTask 放到后台计算线程（server.mjs 提供）；未提供时在本线程同步执行。
    'POST /api/stream/raster': (data) => runTask
      ? runTask('stream-raster', { path: data.path, band: Number(data.band) || 0 }, { key: String(data.path || '') })
      : rasters.rasterBand(data.path, Number(data.band) || 0),
    // 按输出根目录列出历史运行。
    'POST /api/stream/runs': (data) => ({ runs: listRuns(data.outputRoot) }),
    // 读取选中运行的配置、摘要和产品。
    'POST /api/stream/run-info': (data) => readRun(data.outputDir),
    // 按地表类别计算产品统计量。
    'POST /api/stream/class-stats': (data) => {
      const run = readRun(data.outputDir)
      const outputDir = resolve(normalizeHostPath(run.outputDir))
      // 2026-12-15：bands 为前端当前显示的波段（高光谱产品只算代表波段与这些波段）。
      const bands = Array.isArray(data.bands) ? data.bands.map(Number).filter((band) => Number.isInteger(band) && band >= 0 && band < 1024).slice(0, 16) : []
      return runTask
        ? runTask('stream-class-stats', { outputDir, typeFile: run.typeFile, typeBand: run.typeBand, bands }, { key: String(run.typeFile || '') })
        : rasters.classStatistics(outputDir, run.typeFile, run.typeBand, bands)
    },
    // 从磁盘加载影像工程。
    'POST /api/stream/project/open': (data) => {
      const project = projects.readProjectFile(data.path)
      if (!project) throw new Error('不是 STREAM 遥感影像模拟工程')
      return project
    },
    // 保存当前影像工程配置。
    'POST /api/stream/project/save': (data) => projects.saveProjectFile(data),
    // 列出已登记的 ERA5 数据包。
    'POST /api/stream/era5/list': (data) => ({ packs: listPacks(data.include), directory: windowsPath(era5Directory()) }),
    // 登记 ERA5 包供能量平衡选择。
    'POST /api/stream/era5/register': (data) => registerPack(data),
    // 移除指定 ERA5 注册记录。
    'POST /api/stream/era5/remove': (data) => removePack(data.path),
    // 列出支持的气象强迫预设。
    'GET /api/stream/forcing/presets': () => listPresets(),
    // 读取所选强迫预设的配置。
    'POST /api/stream/forcing/preset': (data) => getPreset(data.name),
    // 检查气象强迫的字段和资源。
    'POST /api/stream/forcing/check': (data) => checkForcing(data),
    // 登记可复用的气象强迫。
    'POST /api/stream/forcing/register': (data) => registerPack(data),
    // 将强迫元数据保存至指定位置。
    'POST /api/stream/forcing/metadata/save': (data) => saveProjectMetadata(data),
    // 读取已保存的强迫元数据。
    'POST /api/stream/forcing/metadata/read': (data) => readProjectMetadata(data),
    // 为影像工作台打开资源选择器。
    'POST /api/stream/pick': async (data) => {
      const kind = ['folder', 'project', 'era5', 'station', 'metadata', 'coefficients'].includes(data.kind) ? data.kind : 'file'
      const paths = await pick(kind)
      return paths.length ? { path: paths[0], paths } : { cancelled: true }
    },
    // Python 任务（docs/python-tasks.md）。GET 的 ?refresh=1 重新探测解释器。
    'POST /api/stream/python/run': (data) => submitPython(data),
    // 查询可调用的 Python 任务。
    'GET /api/stream/python/tasks': (_data, url) => python.tasks({ refresh: url?.searchParams.get('refresh') === '1' }),
    // 查询 Python 运行环境的可用状态。
    'GET /api/stream/python/status': (_data, url) => python.status({ refresh: url?.searchParams.get('refresh') === '1' })
  }

  // 作用：处理 /api/stream/*。GET /events 建立 SSE 并先推一条 status；
  // 其他按路由表执行，成功返回 200 JSON，异常统一返回 400 { error }。
  async function handle(request, response, url) {
    if (!url.pathname.startsWith('/api/stream/')) return false
    if (request.method === 'GET' && url.pathname === '/api/stream/events') {
      response.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', Connection: 'keep-alive' })
      response.write(`data: ${JSON.stringify({ type: 'status', ...status() })}\n\n`)
      clients.add(response)
      request.on('close', () => clients.delete(response))
      response.on('error', () => clients.delete(response))
      return true
    }
    const route = routes[`${request.method} ${url.pathname}`]
    if (!route) return false
    try { return json(response, 200, await route(request.method === 'GET' ? {} : await body(request), url)) }
    catch (error) { return json(response, 400, { error: error.message, ...(error.code ? { code: error.code } : {}) }) }
  }

  // 作用：服务退出前的收尾：清空队列，停止当前引擎进程（Windows 结束整个进程树）。
  // 进程随后就退出，等不到 close 事件，运行清单在这里同步写成 stopped。
  function shutdown() {
    for (const job of queue) {
      job.finished = true
      job.status = 'stopped'
      try { job.notifyFinished?.('stopped', { products: [], summary: null, convergenceNodes: [] }) } catch {}
      try { job.cleanup?.() } catch {}
    }
    queue.length = 0
    const job = active
    if (!job?.child) {
      if (job && !job.finished) {
        job.finished = true
        job.status = 'stopped'
        try { job.notifyFinished?.('stopped', { products: [], summary: null, convergenceNodes: [] }) } catch {}
      }
      return
    }
    job.stopped = true
    job.finished = true
    job.status = 'stopped'
    if (job.manifest) {
      try { writeManifest(job, { status: 'stopped', exitCode: null, finishedAt: new Date().toISOString(), products: [] }) } catch {}
    }
    try { job.notifyFinished?.('stopped', { products: [], summary: null, convergenceNodes: [] }) } catch {}
    if (process.platform === 'win32') {
      try { spawnSync('taskkill', ['/pid', String(job.child.pid), '/T', '/F'], { windowsHide: true }) } catch { job.child.kill('SIGTERM') }
    } else job.child.kill('SIGTERM')
  }

  // STREAM 工程独立于三维工程：只打开 stream-project.json（或旧版 STREAM 工程）。
  return { handle, shutdown, executable: () => windowsPath(engine()), openProjectFile: (path) => projects.readProjectFile(path) }
}
