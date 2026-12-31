// ==========================================================================
// 文件：server/run-retention.mjs
// 功能：运行目录（runs/）的保留策略。每次运行都会把整份场景复制进 runs/<runId>/input/ 并写出产物，
//   几十次之后就是几十 GB；这里在新运行开始时按“数量 + 容量”从最旧的开始清理，且只动明确是本程序产生的运行目录。
// 默认：保留最新 30 次运行，且总大小不超过 50 GB；任一超出就从最旧的开始删，直到都满足（但至少保留最新的一次）。
//   2026-12-14（B2-1）：只对三维运行默认生效；影像运行（输出根由用户选定、即最终产品）默认不清理，
//   需显式设置 STREAM_STUDIO_IMAGE_RUNS_PRUNE=1 才按同一策略清理。
//   环境变量：STREAM_STUDIO_RUNS_KEEP（整数，0 = 不按数量清理）、STREAM_STUDIO_RUNS_MAX_GB（数字，0 = 不按容量清理）；
//   两者都为 0 即完全关闭。取值非法时回退默认并给出提示。
// 安全规则（这是会删用户数据的功能）：
//   1. 只处理 runs 目录的“直接子目录”，且其中必须有可解析的 run-manifest.json，kind 是本程序的运行类型、带 runId；
//      没有清单（可能是用户自己放的）、清单损坏、类型不认识的目录一律不碰。
//   2. 跳过：正在运行/准备中的（清单状态非终态，除非清单已超过 48 小时没更新——必然是崩溃遗留）、调用方指定保护的
//      （当前这次运行）、清单里 pinned === true 的、符号链接/junction 目录（不跟进去，也不删链接）。
//   3. 删除前重新读一次清单确认状态，目标必须仍在 runs 目录之内（realpath 之后按相对路径判断）。
//   4. 单个目录删除失败（被占用等）只记入 skipped 并继续；整个清理函数不抛出，失败只返回/记录，绝不影响运行本身。
//   5. 递归删除不跟随运行目录内部的符号链接/junction（Node 的 rm 对链接只删链接本身；测试里用哨兵文件验证）。
// 导出：retentionLimits、pruneRuns、pruneRunsInBackground、setRunPinned、RUN_KINDS。
// ==========================================================================

import { randomUUID } from 'node:crypto'
import { lstatSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { lstat, readFile, readdir, realpath, rm } from 'node:fs/promises'
import { isAbsolute, join, relative, resolve, sep } from 'node:path'
import { renameSyncRetry } from './fs-retry.mjs'

export const SCENE_RUN_KIND = 'stream-3d-run'
const LEGACY_SCENE_RUN_KIND = 'histream-run'
// 同时识别当前和旧版三维运行标识。
export const isSceneRunKind = (kind) => kind === SCENE_RUN_KIND || kind === LEGACY_SCENE_RUN_KIND
export const RUN_KINDS = [SCENE_RUN_KIND, LEGACY_SCENE_RUN_KIND, 'stream-image-run', 'stream-scene-run']
// B2-1（2026-12-14）：三维运行的自动清理只处理三维运行类型。影像运行目录就是用户的最终产品（没有副本），
// 默认不再自动清理；即便影像输出根与三维 runs 目录重合，三维清理也不会碰影像运行。
export const SCENE_RUN_KINDS = [SCENE_RUN_KIND, LEGACY_SCENE_RUN_KIND]
export const IMAGE_RUN_KINDS = ['stream-image-run', 'stream-scene-run']
// 影像运行只有显式设置 STREAM_STUDIO_IMAGE_RUNS_PRUNE=1 时才按保留策略清理。
export const imageRunPruneEnabled = (env = process.env) => String(env.STREAM_STUDIO_IMAGE_RUNS_PRUNE || '').trim() === '1'
export const DEFAULT_KEEP_COUNT = 30
export const DEFAULT_MAX_GB = 50
// 清单状态不是终态（仍可能在写）的运行不清理；但超过这个时间没有任何更新的“运行中”清单必然是崩溃遗留。
const STALE_ACTIVE_MS = 48 * 3600 * 1000
const TERMINAL = new Set(['completed', 'non_converged', 'convergence_aborted', 'audit_mismatch', 'failed', 'stopped', 'timeout',
  'canceled', 'cancelled', 'error'])

// 作用：从环境变量解析清理上限；非法取值回退默认并写入 warnings。
export function retentionLimits(env = process.env) {
  const warnings = []
  // 读取保留策略的环境变量并处理回退和整数约束。
  const read = (name, fallback, integer) => {
    const raw = env[name]
    if (raw === undefined || String(raw).trim() === '') return fallback
    const value = Number(String(raw).trim())
    if (!Number.isFinite(value) || value < 0) {
      warnings.push(`${name}=${raw} 无效（须为不小于 0 的数字），改用默认值 ${fallback}`)
      return fallback
    }
    return integer ? Math.floor(value) : value
  }
  const keepCount = read('STREAM_STUDIO_RUNS_KEEP', DEFAULT_KEEP_COUNT, true)
  const maxGb = read('STREAM_STUDIO_RUNS_MAX_GB', DEFAULT_MAX_GB, false)
  return { keepCount, maxBytes: Math.floor(maxGb * 1024 ** 3), warnings }
}

// 异步解析运行目录的清单，无法识别时跳过。
async function readManifest(directory) {
  try {
    const manifest = JSON.parse((await readFile(join(directory, 'run-manifest.json'), 'utf8')).replace(/^\uFEFF/, ''))
    return manifest && typeof manifest === 'object' ? manifest : null
  } catch { return null }
}

// 同步读取运行清单，兼容不可用文件。
function readRunManifestSync(path) {
  try { return JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, '')) } catch { return null }
}

// 发布运行状态时按选项保留已有置顶信息。
export function publishRunManifest(directory, manifest, { preservePin = true } = {}) {
  const realDirectory = realpathSync(directory)
  const path = join(realDirectory, 'run-manifest.json')
  const temporary = join(realDirectory, `.run-manifest-${randomUUID()}.tmp`)
  if (preservePin) {
    const existing = readRunManifestSync(path)
    if (existing?.pinned === true) manifest.pinned = true
    else if (existing) delete manifest.pinned
  }
  try {
    writeFileSync(temporary, JSON.stringify(manifest, null, 2) + '\n', { encoding: 'utf8', flag: 'wx' })
    // 清单被杀毒/同步盘短暂占用时重试改名（2026-12-05）；清理临时文件失败不能盖掉原错误。
    renameSyncRetry(temporary, path)
  } finally { try { rmSync(temporary, { force: true }) } catch {} }
}

// 清单是否表示“可能仍在使用”：非终态且最近有更新。
function inUse(manifest, manifestMtimeMs, now) {
  if (TERMINAL.has(String(manifest.status || ''))) return false
  const updated = Date.parse(manifest.updatedAt)
  const last = Math.max(Number.isFinite(updated) ? updated : 0, manifestMtimeMs || 0)
  return !(last > 0 && now - last > STALE_ACTIVE_MS)
}

// 作用：列出 root（已 realpath）下可识别的运行，按开始时间从新到旧排序。
async function listRuns(root, now, kinds = RUN_KINDS) {
  let entries
  try { entries = await readdir(root, { withFileTypes: true }) } catch { return [] }
  const runs = []
  for (const entry of entries) {
    if (!entry.isDirectory()) continue                       // 符号链接、junction、普通文件都不碰
    const dir = join(root, entry.name)
    let info
    try { info = await lstat(dir) } catch { continue }
    if (info.isSymbolicLink() || !info.isDirectory()) continue
    const manifest = await readManifest(dir)
    if (!manifest || !kinds.includes(manifest.kind) || !manifest.runId) continue
    let manifestMtime = 0
    try { manifestMtime = (await lstat(join(dir, 'run-manifest.json'))).mtimeMs } catch {}
    const started = Date.parse(manifest.startedAt)
    runs.push({
      dir, name: entry.name, runId: String(manifest.runId), pinned: manifest.pinned === true,
      active: inUse(manifest, manifestMtime, now), startedMs: Number.isFinite(started) ? started : info.mtimeMs
    })
  }
  return runs.sort((a, b) => b.startedMs - a.startedMs || b.name.localeCompare(a.name))
}

// 作用：目录内所有普通文件的字节数之和。不跟随链接，读不到的条目忽略。
async function directoryBytes(directory) {
  let total = 0
  const pending = [directory]
  while (pending.length) {
    const current = pending.pop()
    let entries
    try { entries = await readdir(current, { withFileTypes: true }) } catch { continue }
    for (const entry of entries) {
      const path = join(current, entry.name)
      try {
        const info = await lstat(path)
        if (info.isSymbolicLink()) continue
        if (info.isDirectory()) pending.push(path)
        else if (info.isFile()) total += info.size
      } catch { /* 并发变化或不可读：忽略 */ }
    }
  }
  return total
}

// 作用：清理 runsDirectory 下超出保留策略的旧运行。永不抛出。
// 输入：keepCount（0 = 不按数量）、maxBytes（0 = 不按容量）、protect（运行目录名或 runId 列表）、log（可选）；
//       remove 只供测试注入（默认 fs.rm）。
// 输出：{ removed:[{dir,bytes}], freedBytes, kept, skipped:[{dir,reason}] }。
const removingRuns = new Set()
// 按数量和空间预算从旧到新清理可删除的运行。
export async function pruneRuns({ runsDirectory, keepCount = 0, maxBytes = 0, protect = [], log = () => {}, now = Date.now(), remove = rm,
  kinds = RUN_KINDS }) {
  const report = { removed: [], freedBytes: 0, kept: 0, skipped: [] }
  try {
    if (!(keepCount > 0) && !(maxBytes > 0)) return report
    let root
    try { root = await realpath(resolve(runsDirectory)) } catch { return report }
    const runs = await listRuns(root, now, kinds)
    report.kept = runs.length
    const protectedKeys = new Set(protect.map(String))
    // 检查当前运行、置顶等保护条件并返回保留理由。
    const reasonToKeep = (run) => protectedKeys.has(run.name) || protectedKeys.has(run.runId) ? '当前运行'
      : run.pinned ? '已固定' : run.active ? '运行中或准备中' : ''
    const doomed = new Set()
    // 数量规则：从新到旧排名，超出 keepCount 的才可能被清理。
    if (keepCount > 0) {
      runs.forEach((run, rank) => { if (rank >= keepCount && !reasonToKeep(run)) doomed.add(run) })
    }
    // 容量规则：量一遍大小，从最旧的可清理者开始删到不超过上限；最新的一次永远保留。
    const sizes = new Map()
    if (maxBytes > 0) {
      for (const run of runs) sizes.set(run, await directoryBytes(run.dir))
      let total = 0
      for (const run of runs) if (!doomed.has(run)) total += sizes.get(run)
      for (let index = runs.length - 1; index >= 1 && total > maxBytes; index -= 1) {
        const run = runs[index]
        if (doomed.has(run) || reasonToKeep(run)) continue
        doomed.add(run)
        total -= sizes.get(run)
      }
    }
    for (const run of [...doomed].sort((a, b) => a.startedMs - b.startedMs)) {
      try {
        // 删除前再确认一次：仍在 runs 目录之内、不是链接、清单没有变成“运行中”或被固定。
        const rel = relative(root, run.dir)
        if (!rel || rel.startsWith('..') || isAbsolute(rel) || rel.includes(sep)) throw new Error('目录不在 runs 之内')
        const bytes = sizes.get(run) ?? await directoryBytes(run.dir)
        if (!lstatSync(run.dir, { throwIfNoEntry: false })?.isDirectory()) throw new Error('运行目录不存在或是符号链接')
        const path = join(run.dir, 'run-manifest.json')
        const info = lstatSync(path, { throwIfNoEntry: false })
        const manifest = info?.isFile() ? readRunManifestSync(path) : null
        if (!manifest || !kinds.includes(manifest.kind)) throw new Error('清单已消失或类型不符')
        if (manifest.pinned === true || inUse(manifest, info.mtimeMs, now)) throw new Error('清单显示它已被固定或正在使用')
        if (removingRuns.has(run.dir)) throw new Error('正在清理该运行目录')
        removingRuns.add(run.dir)
        try { await remove(run.dir, { recursive: true, force: true, maxRetries: 3, retryDelay: 150 }) }
        finally { removingRuns.delete(run.dir) }
        report.removed.push({ dir: run.dir, bytes })
        report.freedBytes += bytes
      } catch (error) {
        report.skipped.push({ dir: run.dir, reason: error.message })
        log(`清理旧运行 ${run.name} 失败（已跳过）：${error.message}`)
      }
    }
    report.kept = runs.length - report.removed.length
  } catch (error) {
    log(`清理旧运行时出错（不影响运行）：${error.message}`)
  }
  return report
}

const pruning = new Set()
// 作用：在后台清理（不阻塞调用方）。同一个 runs 目录同一时刻只清理一次。notify(text) 收到面向用户的一行提示。
export function pruneRunsInBackground({ runsDirectory, protect = [], notify = () => {}, env = process.env, kinds = RUN_KINDS }) {
  const limits = retentionLimits(env)
  for (const warning of limits.warnings) notify(`提示：${warning}`)
  if (!(limits.keepCount > 0) && !(limits.maxBytes > 0)) return Promise.resolve(null)
  const key = resolve(runsDirectory)
  if (pruning.has(key)) return Promise.resolve(null)
  pruning.add(key)
  return pruneRuns({ runsDirectory, keepCount: limits.keepCount, maxBytes: limits.maxBytes, protect, kinds,
    // 把清理信息包装为非致命提示。
    log: (text) => notify(`提示：${text}`) })
    .then((report) => {
      if (report.removed.length) {
        const names = report.removed.map(item => item.dir.split(/[\\/]/).pop())
        const shown = names.slice(0, 5).join('、') + (names.length > 5 ? ` 等 ${names.length} 个` : '')
        notify(`已清理 ${report.removed.length} 个旧运行（释放 ${(report.freedBytes / 1024 ** 3).toFixed(2)} GB）：${shown}`)
      }
      return report
    })
    .catch((error) => { notify(`提示：清理旧运行失败（不影响本次运行）：${error.message}`); return null })
    .finally(() => pruning.delete(key))
}

// 作用：在运行清单里固定/取消固定一次运行（pinned: true 的运行永远不会被自动清理）。
// 只接受“runs 目录的直接子目录里、带本程序运行清单”的目录；成功返回新的 pinned 值，否则抛出带原因的错误。
export async function setRunPinned(runDirectory, pinned) {
  const directory = resolve(String(runDirectory || ''))
  if (!lstatSync(directory, { throwIfNoEntry: false })?.isDirectory()) throw new Error('找不到该运行目录')
  const resolvedDirectory = realpathSync(directory)
  if (removingRuns.has(resolvedDirectory)) throw new Error('正在清理该运行目录')
  const path = join(resolvedDirectory, 'run-manifest.json')
  const manifest = lstatSync(path, { throwIfNoEntry: false })?.isFile() ? readRunManifestSync(path) : null
  if (!manifest || !RUN_KINDS.includes(manifest.kind) || !manifest.runId) throw new Error('该目录不是本程序的运行目录（缺少有效的 run-manifest.json）')
  if (pinned) manifest.pinned = true
  else delete manifest.pinned
  manifest.updatedAt = new Date().toISOString()
  publishRunManifest(resolvedDirectory, manifest, { preservePin: false })
  return Boolean(pinned)
}
