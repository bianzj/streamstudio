// ==========================================================================
// 文件：server/ascii-path.mjs
// 功能：为三维引擎（facetrt/faceteb/voxelrt/voxeleb/raytracing）提供“纯 ASCII 的路径别名”。
// 背景：三维引擎在 Windows 上把每个命令行参数转成本地 ANSI 代码页（CP_ACP），内部全部使用窄字符路径
//       （GDAL_FILENAME_IS_UTF8=NO、std::ifstream(narrow)、ProjectJson::resolve 后 .string() 等），
//       定位 defined/ 目录也走 GetModuleFileNameA。工程目录、输出目录、引擎安装目录、工程里引用的资源路径中，
//       只要有当前代码页无法表示的字符（英文系统上的中文目录、中文系统上的 emoji/生僻字、含中文用户名的安装目录），
//       三维运行就会失败。影像模式（pixelrt/pixeleb）整条链路是 UTF-8，不经过本模块。
// 做法：不改引擎。给含非 ASCII 字符的真实目录建一个目录 junction（NTFS 本地卷无需管理员权限），
//       引擎看到的是纯 ASCII 的别名路径；服务端自己始终使用真实路径。
// 主要接口：
//   isAsciiPath(path)                    所有码点 < 0x80 才算安全（保守判断，不去猜代码页）
//   createAsciiAlias(targetDir, opts)    为真实目录建/复用 junction，返回 { path, target, release() }，失败返回 null（不抛）
//   removeAliasLink(link)                只删除链接本身（先 lstat 确认是链接，绝不递归删除）
//   sweepAsciiAliases(opts)              清理别名根里“目标已不存在”或“超过 7 天”的 junction
//   mapBack(text, aliasMap)              把引擎输出里的别名路径前缀换回真实路径（忽略大小写、正反斜杠）
//   createTextMapper(aliasMap)           按行缓冲的流式 mapBack（路径可能被拆在两个数据块里）
//   prepareAsciiRun(options)             /api/run 的一站式入口：规划别名、改写运行工程、返回启动参数与收尾函数
// 别名根目录的选择顺序（取第一个“本身是纯 ASCII 且能创建”的）：
//   1. 环境变量 STREAM_STUDIO_ALIAS_ROOT；2. os.tmpdir()；3. %ProgramData%\StreamStudio\links；
//   4. %PUBLIC%\StreamStudio\links；5. 目标所在盘根下的 .stream-studio-links。
// 环境变量 STREAM_STUDIO_ASCII_ALIAS=0（或 false/off/no）关闭整个功能，三维运行回到原来的行为。
// 约定：别名名称为 r<8 位十六进制>，由“目标路径 + 进程号”的哈希得到：同一进程内同一目标复用同一个 junction
//       （带引用计数，最后一个 release 才删除），不同服务进程之间互不影响（不会被对方 release 误删）。
// 健壮优先：任何一步失败都回退到原路径并只给一条警告，不让运行因此中止。
// ==========================================================================

import { createHash } from 'node:crypto'
import { existsSync, lstatSync, mkdirSync, readdirSync, readFileSync, realpathSync, rmdirSync, statSync, symlinkSync, unlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, dirname, join, parse, resolve } from 'node:path'
import { ENGINE_SOLVERS, isSceneSolver } from '../src/renderer/src/engine-protocol.generated.js'

// 需要别名的运行模式：三维引擎。
// 2026-12-15：改由统一协议推导（domain = scene 的求解器，e* 形式），判定用 isSceneSolver，标准小写名与别名都识别。
export const THREE_DIMENSIONAL_MODES = Object.freeze(ENGINE_SOLVERS.filter((solver) => solver.domain === 'scene').map((solver) => solver.legacy))
// 别名名称格式与过期时间（清理时只认这个格式的链接）。
export const ALIAS_NAME_PATTERN = /^r[0-9a-f]{8}$/
export const ALIAS_MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000
// 一次运行里为“其他非 ASCII 资源目录”额外创建的别名数量上限（防止异常工程制造大量 junction）。
const MAX_RESOURCE_ALIASES = 8
// 流式映射里等待换行的最长缓冲（超过就按现状输出，避免无换行输出被无限期扣住）。
const MAX_PENDING_CHARS = 16 * 1024

// 所有码点 < 0x80 才算纯 ASCII 路径。保守判断：中文系统上的常见汉字 GBK 能表示，但这里也算“非 ASCII”。
export function isAsciiPath(path) {
  return /^[\x00-\x7f]*$/.test(String(path ?? ''))
}

// 环境变量开关：STREAM_STUDIO_ASCII_ALIAS=0/false/off/no 关闭。每次调用时读取，便于对照测试。
export function asciiAliasEnabled(env = process.env) {
  const raw = String(readEnv(env, 'STREAM_STUDIO_ASCII_ALIAS') ?? '').trim().toLowerCase()
  return !['0', 'false', 'off', 'no'].includes(raw)
}

// Windows 环境变量名不区分大小写；传入普通对象（测试）时也按不区分大小写查找。
function readEnv(env, name) {
  if (env[name] !== undefined && env[name] !== '') return env[name]
  const found = Object.keys(env).find((key) => key.toLowerCase() === name.toLowerCase())
  return found !== undefined && env[found] !== '' ? env[found] : undefined
}

// 路径比较键：统一分隔符、去掉末尾分隔符；Windows 下忽略大小写。
function comparable(path) {
  const text = String(path ?? '').replace(/[\\/]+/g, '\\').replace(/(?<=.)\\$/, '')
  return process.platform === 'win32' ? text.toLowerCase() : text
}

// 转义路径中的正则元字符，按字面值替换。
const escapeRegExp = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

// 路径前缀的正则源码：各段之间允许任意长度的正反斜杠（兼容 JSON 里转义成 \\ 的写法与混用斜杠）。
function prefixSource(path) {
  const segments = String(path).replace(/[\\/]+$/, '').split(/[\\/]+/)
  return segments.map(escapeRegExp).join('[\\\\/]+')
}

// 若 value 以 realRoot 为路径前缀（整段匹配），把前缀换成 replacement，其余部分原样保留；否则返回 null。
function replacePrefix(value, realRoot, replacement) {
  const match = new RegExp(`^${prefixSource(realRoot)}(?=[\\\\/]|$)`, 'i').exec(String(value))
  return match ? replacement + String(value).slice(match[0].length) : null
}

// ---------------------------------------------------------------------------
// mapBack：引擎输出里的别名路径 → 真实路径
// ---------------------------------------------------------------------------

// aliasMap 可以是 [{ alias, real }]、[[alias, real]]、Map(alias → real) 或 { alias: real }。
function normalizePairs(aliasMap) {
  const entries = aliasMap instanceof Map ? [...aliasMap.entries()]
    : Array.isArray(aliasMap) ? aliasMap
    : aliasMap && typeof aliasMap === 'object' ? Object.entries(aliasMap) : []
  return entries
    .map((entry) => Array.isArray(entry) ? { alias: entry[0], real: entry[1] } : entry)
    .filter((entry) => entry && entry.alias && entry.real)
    .map((entry) => ({ alias: String(entry.alias), real: String(entry.real) }))
    .sort((left, right) => right.alias.length - left.alias.length)
}

// 返回 (text) => 映射后的文本。单次扫描、不重复替换已替换的内容；没有别名时是恒等函数。
export function createPathMapper(aliasMap) {
  const pairs = normalizePairs(aliasMap)
  if (!pairs.length) return (text) => text
  // 别名名称后面不能紧跟字母数字下划线（避免匹配到更长的名字）；前缀按段匹配，忽略大小写与斜杠方向。
  const pattern = new RegExp(`(?:${pairs.map((pair) => `(${prefixSource(pair.alias)})`).join('|')})(?![0-9A-Za-z_])`, 'gi')
  return (text) => {
    if (typeof text !== 'string' || !text) return text
    return text.replace(pattern, (...args) => {
      const matched = args[0]
      const index = args.slice(1, 1 + pairs.length).findIndex((group) => group !== undefined)
      const real = pairs[index]?.real ?? matched
      // 引擎打印的 JSON 文本里反斜杠是转义成 \\ 的：保持同样的转义，别让 JSON 因此失效。
      return matched.includes('\\\\') ? real.replaceAll('\\', '\\\\') : real
    })
  }
}

// 把日志中的临时别名还原成真实路径。
export function mapBack(text, aliasMap) {
  return createPathMapper(aliasMap)(text)
}

// 恒等映射器：没有别名时使用，push 原样返回，保证输出与未启用本功能时逐块一致。
const IDENTITY_MAPPER = Object.freeze({ push: (text) => text, flush: () => '' })

// 流式映射器：引擎 stdout/stderr 的数据块边界不固定，路径可能被拆在两块里。
// 只输出到最后一个换行（\n 或 \r）为止，尾部不完整的一行留到下一块或 flush。
export function createTextMapper(aliasMap) {
  const map = createPathMapper(aliasMap)
  if (!normalizePairs(aliasMap).length) return IDENTITY_MAPPER
  let pending = ''
  return {
    // 拼接未完成的尾行后再执行路径还原。
    push(text) {
      const data = pending + String(text ?? '')
      const cut = Math.max(data.lastIndexOf('\n'), data.lastIndexOf('\r'))
      if (cut < 0) {
        if (data.length <= MAX_PENDING_CHARS) { pending = data; return '' }
        pending = ''
        return map(data)
      }
      pending = data.slice(cut + 1)
      return map(data.slice(0, cut + 1))
    },
    // 处理没有换行符的最后一段文本。
    flush() {
      const rest = pending
      pending = ''
      return rest ? map(rest) : ''
    }
  }
}

// ---------------------------------------------------------------------------
// junction 别名：创建 / 复用 / 释放 / 清理
// ---------------------------------------------------------------------------

// 本进程内正在使用的别名：key = 链接路径的比较键 → { count }。引用计数归零才真正删除链接。
const registry = new Map()
// 已经清理过的“盘根别名目录”（每个进程只清理一次）。
const sweptRoots = new Set()

// 当前仍被本进程持有的别名链接路径（测试与诊断用）。
export function activeAliasLinks() {
  return [...registry.keys()]
}

// 别名根目录候选（按优先级、去重）。target 为空时不含“目标所在盘根”的那一项。
export function aliasRootCandidates(target = '', env = process.env) {
  const roots = []
  // 将非空候选根目录转成绝对路径。
  const add = (path) => { if (path) roots.push(resolve(path)) }
  add(readEnv(env, 'STREAM_STUDIO_ALIAS_ROOT'))
  add(tmpdir())
  const programData = readEnv(env, 'ProgramData')
  if (programData) add(join(programData, 'StreamStudio', 'links'))
  const publicDirectory = readEnv(env, 'PUBLIC')
  if (publicDirectory) add(join(publicDirectory, 'StreamStudio', 'links'))
  if (target) add(join(parse(resolve(target)).root, '.stream-studio-links'))
  const seen = new Set()
  return roots.filter((root) => { const key = comparable(root); if (seen.has(key)) return false; seen.add(key); return true })
}

// 别名名称：r + 8 位十六进制（目标路径 + 盐的 SHA-256 前缀）。盐默认是进程号，使不同服务进程各用各的链接。
function aliasName(target, salt) {
  return 'r' + createHash('sha256').update(`${comparable(target)}|${salt}`).digest('hex').slice(0, 8)
}

// 链接是否指向目标目录（比较两端的真实路径）。
function pointsTo(link, target) {
  try { return comparable(realpathSync(link)) === comparable(realpathSync(target)) } catch { return false }
}

// 保留文件系统错误码及错误消息。
const reasonOf = (error) => `${error?.code ? `${error.code}：` : ''}${String(error?.message || error).split('\n')[0]}`

// 只删除链接本身：先 lstat 确认是符号链接/junction，再 unlink（失败再试 rmdir，非递归）。
// 绝不使用递归删除——否则会顺着 junction 删掉目标目录里的真实内容。返回是否删除了链接。
export function removeAliasLink(link) {
  let stat
  try { stat = lstatSync(link) } catch { return false }
  if (!stat.isSymbolicLink()) return false
  try { unlinkSync(link) } catch {
    try { rmdirSync(link) } catch { return false }
  }
  return true
}

// 按路径键登记并增加链接引用计数。
function acquire(key, link, target) {
  const entry = registry.get(key) || { count: 0 }
  entry.count += 1
  registry.set(key, entry)
  let released = false
  return {
    path: link,
    target,
    // 幂等：同一个句柄多次 release 只计一次。引用计数归零时才删除链接。
    release() {
      if (released) return false
      released = true
      const current = registry.get(key)
      if (current) {
        current.count -= 1
        if (current.count > 0) return false
        registry.delete(key)
      }
      return removeAliasLink(link)
    }
  }
}

// 在一个别名根里创建/复用别名；失败把原因追加到 errors 并返回 null。
function openAlias(root, link, target, errors) {
  try { mkdirSync(root, { recursive: true }) } catch (error) {
    errors.push({ root, reason: `无法创建别名目录：${reasonOf(error)}` })
    return null
  }
  const key = comparable(link)
  for (let attempt = 0; attempt < 2; attempt += 1) {
    let stat = null
    try { stat = lstatSync(link) } catch (error) {
      if (error.code !== 'ENOENT') { errors.push({ root, reason: reasonOf(error) }); return null }
    }
    if (stat) {
      if (!stat.isSymbolicLink()) { errors.push({ root, reason: `${link} 已存在且不是链接` }); return null }
      if (pointsTo(link, target)) return acquire(key, link, target)
      // 指向别处或已悬空：本进程没人在用才替换。
      if ((registry.get(key)?.count || 0) > 0 || !removeAliasLink(link)) {
        errors.push({ root, reason: `${link} 已被占用，无法重建` })
        return null
      }
    }
    try { symlinkSync(target, link, 'junction') } catch (error) {
      if (error.code === 'EEXIST') continue // 与其他进程竞争：再检查一次能否复用
      errors.push({ root, reason: reasonOf(error) })
      return null
    }
    if (!pointsTo(link, target)) {
      removeAliasLink(link)
      errors.push({ root, reason: `${link} 创建后校验失败` })
      return null
    }
    return acquire(key, link, target)
  }
  errors.push({ root, reason: `${link} 创建冲突` })
  return null
}

// 作用：为真实目录 targetDir 创建（或复用）一个纯 ASCII 路径的目录 junction。
// 输入：options.roots 显式别名根列表（缺省按 aliasRootCandidates）；options.env；options.salt（缺省进程号）；
//       options.errors 数组：失败原因会追加进去（{ root, reason }），供调用方写警告。
// 输出：{ path, target, release() }；任何失败（FAT/exFAT/网络盘不支持 junction、无权限、目标不存在）返回 null，不抛。
export function createAsciiAlias(targetDir, options = {}) {
  const errors = options.errors || []
  let target
  try {
    target = resolve(String(targetDir))
    if (!statSync(target).isDirectory()) { errors.push({ root: '', reason: `${target} 不是目录` }); return null }
  } catch (error) {
    errors.push({ root: '', reason: `目标目录不可用：${reasonOf(error)}` })
    return null
  }
  const name = aliasName(target, options.salt ?? process.pid)
  const roots = options.roots || aliasRootCandidates(target, options.env || process.env)
  for (const root of roots) {
    if (!isAsciiPath(root)) { errors.push({ root, reason: '别名根目录含非 ASCII 字符' }); continue }
    // 盘根下的 .stream-studio-links 完全由我们使用，首次用到时顺便清理一次过期项。
    if (basename(root) === '.stream-studio-links' && !sweptRoots.has(comparable(root))) {
      sweptRoots.add(comparable(root))
      sweepAsciiAliases({ roots: [root] })
    }
    const handle = openAlias(root, join(root, name), target, errors)
    if (handle) return handle
  }
  return null
}

// 作用：清理别名根里的过期 junction：目标已不存在（悬空），或链接创建超过 maxAgeMs（缺省 7 天）。
// 只处理名称符合 r<8 位十六进制> 且确为链接的条目，真实目录与文件一律不碰；本进程正在使用的别名也跳过。
// 输出：被删除的链接路径数组。
export function sweepAsciiAliases(options = {}) {
  const maxAgeMs = options.maxAgeMs ?? ALIAS_MAX_AGE_MS
  const now = options.now ?? Date.now()
  const roots = options.roots || aliasRootCandidates('', options.env || process.env)
  const removed = []
  for (const root of roots) {
    if (!isAsciiPath(root)) continue
    let names
    try { names = readdirSync(root) } catch { continue }
    for (const name of names) {
      if (!ALIAS_NAME_PATTERN.test(name)) continue
      const link = join(root, name)
      let stat
      try { stat = lstatSync(link) } catch { continue }
      if (!stat.isSymbolicLink()) continue
      if (registry.has(comparable(link))) continue
      const dangling = !existsSync(link)
      const expired = now - stat.mtimeMs > maxAgeMs
      if ((dangling || expired) && removeAliasLink(link)) removed.push(link)
    }
  }
  return removed
}

// ---------------------------------------------------------------------------
// prepareAsciiRun：/api/run 的一站式入口
// ---------------------------------------------------------------------------

const ROLE_LABELS = { engine: '引擎目录', run: '运行目录', cwd: '工作目录', shared: '共享资源目录', resource: '资源目录', seproject: '运行工程' }
// 仅匹配带 Windows 盘符的绝对路径。
const isDriveAbsolute = (value) => /^[A-Za-z]:[\\/]/.test(value)

// 尚未收尾的运行（进程退出时同步收尾）。
const pendingRuns = new Set()
let exitHookInstalled = false
// 只注册一次退出清理，避免重复释放。
function installExitHook() {
  if (exitHookInstalled) return
  exitHookInstalled = true
  process.on('exit', () => { for (const finishRun of [...pendingRuns]) { try { finishRun() } catch {} } })
}

// 对 JSON 里的每个字符串值调用 rewrite，返回值不同则就地替换；返回被替换的个数。
function rewriteStrings(node, rewrite) {
  let changed = 0
  // 遍历嵌套字段，将字符串路径交给映射逻辑。
  const visit = (container, key) => {
    const item = container[key]
    if (typeof item === 'string') {
      const next = rewrite(item)
      if (next !== item) { container[key] = next; changed += 1 }
    } else if (item && typeof item === 'object') changed += rewriteStrings(item, rewrite)
  }
  if (Array.isArray(node)) node.forEach((_, index) => visit(node, index))
  else if (node && typeof node === 'object') Object.keys(node).forEach((key) => visit(node, key))
  return changed
}

// 作用：为一次三维运行规划别名并给出实际启动参数。
// 输入：{ mode, engine, args, cwd, runDir, runInput, sharedRoots, identify, warn, env, platform, createAlias }
//   engine/args/cwd 是原来的启动参数（真实路径）；runDir 是本次运行目录（runs/<id>）；runInput 是其中冻结的
//   seproject.json；sharedRoots 是共享只读资源根；identify(path) 返回文件身份（用于登记改写后的哈希）；
//   warn(text) 写运行日志。
// 输出对象：
//   active      是否创建了别名或改写了运行工程（false 时 engine/args/cwd 与入参完全相同，什么都没改）；
//   engine/args/cwd  传给 spawn 的值；
//   record      写入 run-manifest.json 的 asciiAlias（没有别名也没有失败时为 null）；
//   runtimeInput    改写后的运行工程文件身份（运行期间 manifest.runtimeInput 必须与磁盘文件一致）；
//   runtimeInputOriginal  改写前的身份（收尾恢复后写回 manifest）；
//   mapper()/mapText(text)  引擎输出的别名→真实路径映射；
//   attach(child, { onRestore })  子进程结束（close）后恢复运行工程原文并释放全部别名；
//   abandon()   进程尚未启动就出错时调用：恢复并释放（已 attach 的由子进程事件负责）；
//   dispose()   无条件恢复并释放（幂等）。
// 说明：运行工程 input/seproject.json 在运行期间被就地改写（把非 ASCII 的绝对路径前缀换成别名），
//       引擎退出后立即恢复原文，因此磁盘上的冻结工程始终保存真实路径，别名只存在于引擎运行期间。
export function prepareAsciiRun(options) {
  const { mode, engine, args = [], cwd, runDir, runInput, sharedRoots = [], identify, warn = () => {} } = options
  const env = options.env || process.env
  const platform = options.platform || process.platform
  const createAlias = options.createAlias || createAsciiAlias
  const inactive = {
    active: false, engine, args, cwd, record: null, runtimeInput: undefined, runtimeInputOriginal: undefined, aliasMap: [],
    // 无需别名时原样透传文本，生命周期钩子为空操作。
    mapper: () => IDENTITY_MAPPER, mapText: (text) => text, attach() {}, abandon() {}, dispose() {}
  }
  // 2026-12-15：模式判定走统一协议 isSceneSolver（facetrt / eFacetRT / facet-rt 等都识别）。
  if (platform !== 'win32' || !asciiAliasEnabled(env) || !isSceneSolver(mode)) return inactive

  const aliases = [] // { role, real, handle }
  const failures = [] // { role, target, reason }
  const unmapped = [] // 无法别名、仍含非 ASCII 字符的资源路径
  const byTarget = new Map() // comparable(real) → handle | null（失败也缓存，避免重复尝试）
  // 相同目标复用已建立的目录别名。
  const aliasFor = (role, target) => {
    const key = comparable(target)
    if (byTarget.has(key)) return byTarget.get(key)
    const errors = []
    const handle = createAlias(target, { env, errors })
    byTarget.set(key, handle)
    if (handle) aliases.push({ role, real: resolve(target), handle })
    else {
      const reasons = [...new Set(errors.map((item) => item.reason))].slice(0, 3).join('；')
      failures.push({ role, target, reason: reasons || '未知原因' })
    }
    return handle
  }
  // 真实路径 → 别名路径（只认已创建的别名，取最长前缀）；不在任何别名目录内返回 null。
  const toAlias = (value) => {
    for (const item of [...aliases].sort((left, right) => right.real.length - left.real.length)) {
      const mapped = replacePrefix(value, item.real, item.handle.path)
      if (mapped !== null) return mapped
    }
    return null
  }

  // 1) 引擎目录：<别名>\stream-engine.exe 启动，DLL 与 defined/ 仍按 exe 所在目录解析。
  const engineDirectory = dirname(engine)
  let launchEngine = engine
  if (!isAsciiPath(engineDirectory)) {
    const handle = aliasFor('engine', engineDirectory)
    if (handle) launchEngine = join(handle.path, basename(engine))
  }
  // 2) 运行目录：seproject.json、input/、outDir 与全部输出都在其中。
  if (runDir && !isAsciiPath(runDir)) aliasFor('run', runDir)
  // 3) 工作目录（面元模式是引擎目录，其他三维模式是工程目录）。
  let launchCwd = cwd
  if (cwd && !isAsciiPath(cwd)) launchCwd = toAlias(cwd) ?? aliasFor('cwd', cwd)?.path ?? cwd

  // 4) 运行工程里仍指向非 ASCII 位置的绝对路径（outDir、共享库资源根等）：前缀改写为对应别名。
  //    冻结后的外部资源已是相对路径（input/assets/…），不在此列。
  let original = null
  let rewritten = false
  let rewrittenPaths = 0
  let runtimeInputOriginal
  let runtimeInput
  if (runInput && existsSync(runInput)) {
    try {
      original = readFileSync(runInput, 'utf8')
      const document = JSON.parse(original.replace(/^\uFEFF/, ''))
      const knownRoots = [
        ...(runDir ? [{ role: 'run', real: resolve(runDir) }] : []),
        { role: 'engine', real: resolve(engineDirectory) },
        ...sharedRoots.map((root) => ({ role: 'shared', real: resolve(root) }))
      ].filter((item) => !isAsciiPath(item.real)).sort((left, right) => right.real.length - left.real.length)
      let resourceAliases = 0
      // 别名后路径仍含非 ASCII 字符（文件名本身是中文等）：目录部分已尽量换成别名，同时记入 unmapped 供警告与排查。
      const noteResidual = (original, mapped) => { if (!isAsciiPath(mapped)) unmapped.push(original); return mapped }
      rewrittenPaths = rewriteStrings(document, (value) => {
        if (!isDriveAbsolute(value) || isAsciiPath(value)) return value
        const direct = toAlias(value)
        if (direct !== null) return noteResidual(value, direct)
        const root = knownRoots.find((item) => replacePrefix(value, item.real, '') !== null)
        if (root) {
          const handle = aliasFor(root.role, root.real)
          return handle ? noteResidual(value, replacePrefix(value, root.real, handle.path)) : value
        }
        // 其他实际存在的非 ASCII 绝对路径：给它所在的目录建别名（文件名本身必须是 ASCII）。
        let stat
        try { stat = statSync(value) } catch { return value }
        const directory = stat.isDirectory() ? value : dirname(value)
        if (!stat.isDirectory() && !isAsciiPath(basename(value))) { unmapped.push(value); return value }
        if (resourceAliases >= MAX_RESOURCE_ALIASES && !byTarget.has(comparable(directory))) { unmapped.push(value); return value }
        if (!byTarget.has(comparable(directory))) resourceAliases += 1
        const handle = aliasFor('resource', directory)
        return handle ? noteResidual(value, replacePrefix(value, directory, handle.path) ?? value) : value
      })
      if (rewrittenPaths > 0) {
        runtimeInputOriginal = identify ? identify(runInput) : undefined
        writeFileSync(runInput, JSON.stringify(document, null, 2) + '\n', 'utf8')
        rewritten = true
        runtimeInput = identify ? identify(runInput) : undefined
      }
    } catch (error) {
      // 读取/解析/写入运行工程失败：已写入一半的话先恢复原文，然后按“没有改写”继续（引擎自己会报告工程错误）。
      if (rewritten || (original !== null && rewrittenPaths > 0)) { try { writeFileSync(runInput, original, 'utf8') } catch {} }
      rewritten = false
      rewrittenPaths = 0
      runtimeInput = undefined
      failures.push({ role: 'seproject', target: runInput, reason: reasonOf(error) })
    }
  }

  // 启动参数：落在别名目录内的参数换成别名路径（ASCII 路径下没有任何改动，数组原样返回）。
  const mappedArgs = args.map((item) => (typeof item === 'string' ? toAlias(item) ?? item : item))
  const launchArgs = mappedArgs.some((item, index) => item !== args[index]) ? mappedArgs : args

  // 只发一条警告（含原因）：回退到原路径继续运行，不中止。
  if (failures.length || unmapped.length) {
    const labels = [...new Set(failures.map((item) => ROLE_LABELS[item.role] || item.role))]
    const reasons = [...new Set(failures.map((item) => item.reason))].slice(0, 3)
    const parts = [
      ...(labels.length ? [`${labels.join('、')}无法创建纯 ASCII 路径别名：${reasons.join('；')}`] : []),
      ...(unmapped.length ? [`${unmapped.length} 个资源路径的文件名含非 ASCII 字符，无法别名（如 ${unmapped[0]}）`] : [])
    ]
    warn(`警告：${parts.join('；')}；已沿用原路径继续运行。若当前系统代码页无法表示这些路径中的字符，三维引擎可能无法读写；`
      + '可用 STREAM_STUDIO_ALIAS_ROOT 指定本地 NTFS 上的纯英文目录后重试。')
  }

  const aliasMap = aliases.map((item) => ({ alias: item.handle.path, real: item.real }))
  const active = aliases.length > 0 || rewritten
  const record = aliases.length || failures.length || unmapped.length
    ? {
      enabled: true,
      aliases: aliases.map((item) => ({ role: item.role, alias: item.handle.path, real: item.real })),
      rewrittenPaths,
      ...(failures.length ? { fallback: failures.map((item) => ({ role: item.role, target: item.target, reason: item.reason })) } : {}),
      ...(unmapped.length ? { unmapped } : {})
    }
    : null

  // 收尾：恢复运行工程原文、释放别名。close 之后不会再有引擎读取别名，后处理只用真实路径。
  let attached = false
  let finished = false
  // 幂等结束本次映射，注销待清理记录并释放资源。
  const finish = (handlers = {}) => {
    if (finished) return
    finished = true
    pendingRuns.delete(finish)
    let restoreError = ''
    if (rewritten) {
      try { writeFileSync(runInput, original, 'utf8') } catch (error) { restoreError = reasonOf(error) }
    }
    if (record && restoreError) record.restoreError = restoreError
    // 恢复失败时磁盘上仍是改写后的内容，manifest 的 runtimeInput 保持与之一致（不回写原身份）。
    try { handlers.onRestore?.({ runtimeInput: rewritten && !restoreError ? runtimeInputOriginal : undefined, record }) } catch {}
    for (const item of aliases) { try { item.handle.release() } catch {} }
  }
  // 服务正常退出（SIGINT/SIGTERM → process.exit）时，引擎的 close 事件可能来不及触发：退出前同步收尾，
  // 不留下改写后的冻结工程与 junction。被强制终止（TerminateProcess）时做不到，遗留的 junction 由下次启动的清理处理。
  if (aliases.length || rewritten) { pendingRuns.add(finish); installExitHook() }

  return {
    active, engine: launchEngine, args: launchArgs, cwd: launchCwd, record, runtimeInput, runtimeInputOriginal, aliasMap,
    // 为独立输出流创建带尾行缓存的还原器。
    mapper: () => createTextMapper(aliasMap),
    mapText: createPathMapper(aliasMap),
    // 将资源释放绑定到子进程关闭事件。
    attach(child, handlers = {}) {
      attached = true
      child.once('close', () => finish(handlers))
      // 'error' 也可能是 kill 失败（进程仍在运行），只有根本没有启动成功（无 pid）才收尾。
      child.once('error', () => { if (child.pid === undefined) finish(handlers) })
    },
    // 启动失败且未绑定子进程时回收资源。
    abandon() { if (!attached) finish() },
    // 主动结束本次映射并清理资源。
    dispose() { finish() }
  }
}
