// ==========================================================================
// 文件：tools/test-ascii-path.mjs
// 功能：测试 server/ascii-path.mjs（三维引擎的纯 ASCII 路径别名）及其在 /api/run 中的接入。
// 覆盖：
//   1. isAsciiPath、别名开关环境变量；
//   2. junction 的创建 / 复用（引用计数）/ 回退（别名根不可用时换下一个、全部失败返回 null 且不抛）；
//   3. release 与 removeAliasLink 只删链接本身——带哨兵文件证明目标目录内容在 release 之后依然存在；
//   4. 过期清理（悬空 / 超过 7 天；真实目录、非别名名称、本进程在用的别名不动）；
//   5. mapBack：大小写、正反斜杠、同一行多处、JSON 转义的 \\、名称边界、特殊字符；流式映射器处理被拆开的路径；
//   6. prepareAsciiRun：ASCII 路径下与旧实现逐位一致；非 ASCII 路径下改写/恢复冻结工程、释放别名；失败回退只给一条警告；
//   7. /api/run 端到端（假引擎 shim，做法同 test-histream-run-diagnostics.mjs）：引擎看到的路径全是 ASCII、
//      输出落在真实目录、日志与 manifest 用真实路径、结束/停止后别名被释放、冻结工程恢复；ASCII 路径与
//      STREAM_STUDIO_ASCII_ALIAS=0 作为对照；junction 创建失败时回退到原路径并只有一条警告。
// 运行：node --test tools/test-ascii-path.mjs（Windows；全部在几秒内完成）
// ==========================================================================

import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { EventEmitter } from 'node:events'
import fs, { copyFileSync, existsSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { syncBuiltinESMExports } from 'node:module'
import { createHash } from 'node:crypto'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { after, before, test } from 'node:test'
import { createDefaultProject, normalizeProject, stringifyProject } from '../src/renderer/src/project-schema.js'
import { prepareRuntimeSceneProject } from './runtime-scene.mjs'
import {
  ALIAS_MAX_AGE_MS, activeAliasLinks, aliasRootCandidates, asciiAliasEnabled, createAsciiAlias, createTextMapper, isAsciiPath, mapBack,
  prepareAsciiRun, removeAliasLink, sweepAsciiAliases
} from '../server/ascii-path.mjs'

const windowsOnly = { skip: process.platform !== 'win32' ? '别名只在 Windows 上启用' : false }
// 测试用的非 ASCII 目录名：中文 + U+1F600（GBK 代码页也无法表示 emoji）。
const NON_ASCII = '工程😀'
const root = mkdtempSync(join(tmpdir(), 'ascii-path-test-'))
const sha256 = (path) => createHash('sha256').update(readFileSync(path)).digest('hex')
const identify = (path) => ({ path, sha256: sha256(path) })
const touch = (path, text = 'x') => { mkdirSync(dirname(path), { recursive: true }); writeFileSync(path, text); return path }

// 假引擎与服务端必须先于任何测试注册完成（顶层 await 放在所有 test() 之前，避免测试运行器在导入完成前就收尾）。
const resourceRoot = join(root, 'res')
const asciiEngineDir = join(resourceRoot, 'engine')
const unicodeEngineDir = join(root, `引擎${NON_ASCII}`)
const shimDirectory = join(root, 'shim')
mkdirSync(asciiEngineDir, { recursive: true })
mkdirSync(unicodeEngineDir, { recursive: true })
mkdirSync(shimDirectory, { recursive: true })
for (const directory of [asciiEngineDir, unicodeEngineDir]) copyFileSync(process.execPath, join(directory, 'stream-engine.exe'))
const shim = join(shimDirectory, 'engine-shim.cjs')
// 假引擎：记录它看到的参数/工作目录/outDir，经 outDir 写 observed.json，并打印带路径的 RESULT/diagnostics/stderr 行。
writeFileSync(shim, `
  if (!require('node:worker_threads').isMainThread || require('node:path').basename(process.execPath) !== 'stream-engine.exe') return
  require('node:module').runMain = () => {
    const fs = require('node:fs'), path = require('node:path')
    const project = JSON.parse(fs.readFileSync(process.argv[1], 'utf8'))
    const section = project.modes[project.mode]
    const out = section.configuration.outDir
    const observed = {
      argv: process.argv.slice(1), cwd: process.cwd(), execPath: process.execPath, outDir: out, mode: project.mode,
      meteoReadable: fs.existsSync(path.resolve(path.dirname(process.argv[1]), section.configuration.meteo.path))
    }
    fs.mkdirSync(out, { recursive: true })
    fs.writeFileSync(path.join(out, 'observed.json'), JSON.stringify(observed))
    // 面元模式：写一个最小的有效面元结果，让服务端走完结果后处理（会复核冻结工程哈希）。
    if (/^facet/.test(project.mode)) {
      fs.writeFileSync(path.join(out, section.resultFile || 'facetrt.json'), JSON.stringify({
        facetCount: 1, backend: 'test', quantity: 'spectral radiance', units: 'W m-2 sr-1 um-1',
        vertexPositions: [-30, 0, -30, -30, 0, 30, 30, 0, -30], wavelengths: [10500],
        sunlit: [1, 1], radiosity: [1, 1], lightEnhancement: [1, 1], temperature: [300, 300], bandRadiosity: [1, 1]
      }))
    }
    process.stdout.write('RESULT\\t' + path.join(out, 'result.json') + '\\n')
    process.stdout.write('diagnostics=' + JSON.stringify(path.join(out, 'diag.json')) + '\\n')
    process.stderr.write('note: ' + out + '\\n')
    if (process.env.STREAM_STUDIO_TEST_ENGINE_HANG === '1') { setInterval(() => {}, 1000); return }
    process.exit(0)
  }
`)
process.env.NODE_OPTIONS = `--require "${shim.replaceAll('\\', '/')}"`
process.env.STREAM_STUDIO_SERVER_AUTOSTART = '0'
process.env.STREAM_STUDIO_RESOURCE_ROOT = resourceRoot
process.env.STREAM_STUDIO_TASK_WORKERS = '0'
process.env.STREAM_STUDIO_ENGINE_ALLOWLIST = join(unicodeEngineDir, 'stream-engine.exe')
const { server, stopEngines } = await import('../server.mjs')

const meteorology = join(root, 'meteo.txt')
copyFileSync(new URL('../tests/001-maize/crop_gpp_npp/meteorology/meteo_crop_48.txt', import.meta.url), meteorology)

after(() => { rmSync(root, { recursive: true, force: true }) })

// 在 root 下建一个带哨兵文件的目录，返回目录路径。
function sentinelDir(...parts) {
  const directory = join(root, ...parts)
  touch(join(directory, 'sentinel.txt'), 'keep me')
  return directory
}

// ---------------------------------------------------------------------------
// 1. isAsciiPath / 开关
// ---------------------------------------------------------------------------

test('isAsciiPath only accepts code points below 0x80', () => {
  assert.equal(isAsciiPath('C:\\Users\\Public\\StreamStudio\\links'), true)
  assert.equal(isAsciiPath(''), true)
  assert.equal(isAsciiPath('C:\\工程\\a'), false)
  assert.equal(isAsciiPath('C:\\proj😀\\a'), false)
  assert.equal(isAsciiPath('C:\\caf\u00e9'), false) // U+00E9：Latin-1 字符也不算安全
  assert.equal(isAsciiPath('\u007f'), true)
  assert.equal(isAsciiPath('\u0080'), false)
  assert.equal(isAsciiPath(undefined), true)
})

test('STREAM_STUDIO_ASCII_ALIAS=0 disables the feature, anything else leaves it on', () => {
  for (const value of ['0', 'false', 'OFF', ' no ']) assert.equal(asciiAliasEnabled({ STREAM_STUDIO_ASCII_ALIAS: value }), false, value)
  for (const value of [undefined, '', '1', 'on']) assert.equal(asciiAliasEnabled({ STREAM_STUDIO_ASCII_ALIAS: value }), true, String(value))
})

test('alias root candidates follow the documented order', () => {
  const candidates = aliasRootCandidates('D:\\data\\x', {
    STREAM_STUDIO_ALIAS_ROOT: 'E:\\links', ProgramData: 'C:\\ProgramData', PUBLIC: 'C:\\Users\\Public'
  })
  assert.deepEqual(candidates.map((item) => item.toLowerCase()), [
    'e:\\links', resolve(tmpdir()).toLowerCase(), 'c:\\programdata\\streamstudio\\links',
    'c:\\users\\public\\streamstudio\\links', 'd:\\.stream-studio-links'
  ])
})

// ---------------------------------------------------------------------------
// 2/3. junction 创建、复用、回退、release 只删链接
// ---------------------------------------------------------------------------

test('createAsciiAlias builds an ASCII junction that reaches the real directory', windowsOnly, () => {
  const target = sentinelDir(`${NON_ASCII}-create`)
  const errors = []
  const alias = createAsciiAlias(target, { errors })
  assert.ok(alias, `junction 创建失败：${JSON.stringify(errors)}`)
  try {
    assert.equal(isAsciiPath(alias.path), true)
    assert.match(alias.path, /[\\/]r[0-9a-f]{8}$/)
    assert.equal(lstatSync(alias.path).isSymbolicLink(), true)
    assert.equal(readFileSync(join(alias.path, 'sentinel.txt'), 'utf8'), 'keep me')
    // 经别名写入的文件落在真实目录里。
    writeFileSync(join(alias.path, 'out.txt'), 'written through the alias')
    assert.equal(readFileSync(join(target, 'out.txt'), 'utf8'), 'written through the alias')
  } finally { alias.release() }
  assert.equal(existsSync(alias.path), false)
})

test('the same target reuses one junction; it is removed only when the last user releases it', windowsOnly, () => {
  const target = sentinelDir(`${NON_ASCII}-reuse`)
  const before = activeAliasLinks().length
  const first = createAsciiAlias(target)
  const second = createAsciiAlias(target)
  assert.ok(first && second)
  assert.equal(second.path, first.path)
  assert.equal(activeAliasLinks().length, before + 1)
  assert.equal(first.release(), false, '还有一个使用者时不能删除链接')
  assert.equal(first.release(), false, '同一个句柄重复 release 不能多减一次引用')
  assert.equal(existsSync(join(second.path, 'sentinel.txt')), true)
  assert.equal(second.release(), true)
  assert.equal(existsSync(second.path), false)
  assert.equal(activeAliasLinks().length, before)
  assert.equal(readFileSync(join(target, 'sentinel.txt'), 'utf8'), 'keep me')
})

test('different targets get different aliases', windowsOnly, () => {
  const left = createAsciiAlias(sentinelDir(`${NON_ASCII}-left`))
  const right = createAsciiAlias(sentinelDir(`${NON_ASCII}-right`))
  try {
    assert.ok(left && right)
    assert.notEqual(left.path, right.path)
  } finally { left?.release(); right?.release() }
})

test('release removes only the link: the target directory content survives (sentinel)', windowsOnly, () => {
  const target = sentinelDir(`${NON_ASCII}-sentinel`)
  touch(join(target, 'deep', 'nested', 'result.tif'), 'precious result')
  const alias = createAsciiAlias(target)
  assert.ok(alias)
  assert.equal(alias.release(), true)
  assert.equal(existsSync(alias.path), false)
  assert.equal(readFileSync(join(target, 'sentinel.txt'), 'utf8'), 'keep me')
  assert.equal(readFileSync(join(target, 'deep', 'nested', 'result.tif'), 'utf8'), 'precious result')
})

test('removeAliasLink never touches a real directory or file, only links', windowsOnly, () => {
  const real = sentinelDir('real-dir-named-like-alias')
  assert.equal(removeAliasLink(real), false)
  assert.equal(existsSync(join(real, 'sentinel.txt')), true)
  const emptyReal = join(root, 'empty-real-dir')
  mkdirSync(emptyReal)
  assert.equal(removeAliasLink(emptyReal), false, '空的真实目录也不能被当成链接删掉')
  assert.equal(existsSync(emptyReal), true)
  const file = touch(join(root, 'plain-file.txt'))
  assert.equal(removeAliasLink(file), false)
  assert.equal(existsSync(file), true)
  assert.equal(removeAliasLink(join(root, 'does-not-exist')), false)
  const target = sentinelDir(`${NON_ASCII}-link-only`)
  const link = join(root, 'plain-link')
  symlinkSync(target, link, 'junction')
  assert.equal(removeAliasLink(link), true)
  assert.equal(existsSync(link), false)
  assert.equal(existsSync(join(target, 'sentinel.txt')), true)
})

test('falls back to the next alias root when the preferred one cannot be used', windowsOnly, () => {
  const target = sentinelDir(`${NON_ASCII}-fallback`)
  const blocker = touch(join(root, 'not-a-directory.txt')) // 其下无法创建目录
  const previous = process.env.STREAM_STUDIO_ALIAS_ROOT
  process.env.STREAM_STUDIO_ALIAS_ROOT = join(blocker, 'links')
  const errors = []
  let alias
  try {
    alias = createAsciiAlias(target, { errors })
    assert.ok(alias, JSON.stringify(errors))
    assert.equal(alias.path.toLowerCase().startsWith(blocker.toLowerCase()), false)
    assert.equal(isAsciiPath(alias.path), true)
    assert.ok(errors.some((item) => item.root.toLowerCase().startsWith(blocker.toLowerCase())), '应记录首选根目录的失败原因')
  } finally {
    alias?.release()
    if (previous === undefined) delete process.env.STREAM_STUDIO_ALIAS_ROOT
    else process.env.STREAM_STUDIO_ALIAS_ROOT = previous
  }
})

test('a non-ASCII alias root is skipped even when it exists', windowsOnly, () => {
  const target = sentinelDir(`${NON_ASCII}-skip-root`)
  const badRoot = join(root, `${NON_ASCII}-links`)
  mkdirSync(badRoot, { recursive: true })
  const errors = []
  assert.equal(createAsciiAlias(target, { roots: [badRoot], errors }), null)
  assert.match(errors[0].reason, /非 ASCII/)
  assert.deepEqual(fs.readdirSync(badRoot), [])
})

test('creation failure returns null without throwing (unusable roots, missing target, junction refused)', windowsOnly, () => {
  const target = sentinelDir(`${NON_ASCII}-fails`)
  const blocker = touch(join(root, 'blocker-file.txt'))
  const errors = []
  assert.equal(createAsciiAlias(target, { roots: [join(blocker, 'a'), join(blocker, 'b')], errors }), null)
  assert.equal(errors.length, 2)
  assert.equal(createAsciiAlias(join(root, 'missing-target-dir'), { errors: [] }), null)
  assert.equal(createAsciiAlias(blocker, { errors: [] }), null, '目标不是目录')
  // 模拟 FAT/exFAT/网络盘：symlink 调用被拒绝（EPERM/ENOTSUP）。
  const original = fs.symlinkSync
  fs.symlinkSync = () => { throw Object.assign(new Error('operation not permitted (simulated exFAT)'), { code: 'EPERM' }) }
  syncBuiltinESMExports()
  try {
    const failure = []
    assert.equal(createAsciiAlias(target, { errors: failure }), null)
    assert.match(failure.map((item) => item.reason).join('|'), /EPERM/)
  } finally {
    fs.symlinkSync = original
    syncBuiltinESMExports()
  }
})

// ---------------------------------------------------------------------------
// 4. 过期清理
// ---------------------------------------------------------------------------

test('sweep removes dangling and expired junctions only, never real directories or live aliases', windowsOnly, () => {
  const aliasRoot = join(root, 'alias-root')
  mkdirSync(aliasRoot, { recursive: true })
  const fresh = sentinelDir('sweep-fresh-target')
  const gone = sentinelDir('sweep-gone-target')
  const old = sentinelDir('sweep-old-target')
  const realDir = sentinelDir('alias-root', 'r00000004') // 名称像别名但是真实目录
  const other = sentinelDir('sweep-other-target')
  symlinkSync(fresh, join(aliasRoot, 'r00000001'), 'junction')
  symlinkSync(gone, join(aliasRoot, 'r00000002'), 'junction')
  symlinkSync(old, join(aliasRoot, 'r00000003'), 'junction')
  symlinkSync(other, join(aliasRoot, 'not-an-alias'), 'junction') // 名称不符
  rmSync(gone, { recursive: true, force: true }) // 目标已不存在 → 悬空
  const live = createAsciiAlias(sentinelDir('sweep-live-target'), { roots: [aliasRoot] })
  assert.ok(live)
  try {
    // 第一次：只有悬空的被清理。
    assert.deepEqual(sweepAsciiAliases({ roots: [aliasRoot] }).map((item) => item.split('\\').pop()), ['r00000002'])
    assert.equal(existsSync(join(aliasRoot, 'r00000001')), true)
    // 第二次：时间推到 8 天后，所有“符合名称的链接”都过期，但真实目录、非别名名称、在用的别名不动。
    const later = Date.now() + 8 * 24 * 60 * 60 * 1000
    const removed = sweepAsciiAliases({ roots: [aliasRoot], now: later }).map((item) => item.split('\\').pop()).sort()
    assert.deepEqual(removed, ['r00000001', 'r00000003'])
    assert.equal(existsSync(realDir), true)
    assert.equal(existsSync(join(aliasRoot, 'not-an-alias')), true)
    assert.equal(existsSync(live.path), true, '本进程仍在使用的别名不能被清理')
    // 清理只删链接：各目标里的哨兵都还在。
    for (const directory of [fresh, old, realDir, other]) assert.equal(existsSync(join(directory, 'sentinel.txt')), true, directory)
  } finally { live.release() }
})

test('sweep honours the 7 day age through the link timestamp', windowsOnly, () => {
  const aliasRoot = join(root, 'alias-root-age')
  mkdirSync(aliasRoot, { recursive: true })
  const target = sentinelDir('sweep-age-target')
  const link = join(aliasRoot, 'r0000000a')
  symlinkSync(target, link, 'junction')
  const created = lstatSync(link).mtimeMs
  assert.deepEqual(sweepAsciiAliases({ roots: [aliasRoot], now: created + ALIAS_MAX_AGE_MS - 60_000 }), [], '未满 7 天不应清理')
  assert.equal(existsSync(link), true)
  assert.equal(sweepAsciiAliases({ roots: [aliasRoot], now: created + ALIAS_MAX_AGE_MS + 60_000 }).length, 1, '超过 7 天应清理')
  assert.equal(existsSync(link), false)
  assert.equal(existsSync(join(target, 'sentinel.txt')), true)
})

// ---------------------------------------------------------------------------
// 5. mapBack 与流式映射
// ---------------------------------------------------------------------------

const ALIAS = 'C:\\Users\\tester\\AppData\\Local\\Temp\\r1a2b3c4d'
const REAL = 'D:\\项目😀\\output\\runs\\2026-12-01T00-00-00'

test('mapBack replaces alias prefixes regardless of case and slash direction, at every occurrence', () => {
  const map = [{ alias: ALIAS, real: REAL }]
  assert.equal(mapBack(`RESULT\t${ALIAS}\\faceteb.json`, map), `RESULT\t${REAL}\\faceteb.json`)
  assert.equal(mapBack(`RESULT\t${ALIAS.toLowerCase()}\\a.json`, map), `RESULT\t${REAL}\\a.json`)
  assert.equal(mapBack(`RESULT\t${ALIAS.toUpperCase()}\\a.json`, map), `RESULT\t${REAL}\\a.json`)
  assert.equal(mapBack(`out ${ALIAS.replaceAll('\\', '/')}/out/a.tif done`, map), `out ${REAL}/out/a.tif done`)
  assert.equal(mapBack(`${ALIAS}\\a.tif and ${ALIAS.toLowerCase().replaceAll('\\', '/')}/b.tif; ${ALIAS}`, map),
    `${REAL}\\a.tif and ${REAL}/b.tif; ${REAL}`)
  assert.equal(mapBack(`"${ALIAS}"`, map), `"${REAL}"`)
  assert.equal(mapBack(`\\\\?\\${ALIAS}\\a`, map), `\\\\?\\${REAL}\\a`)
})

test('mapBack keeps JSON text valid when the engine prints escaped backslashes', () => {
  const escaped = JSON.stringify({ diagnostics: `${ALIAS}\\diag.json` })
  const mapped = mapBack(escaped, [{ alias: ALIAS, real: REAL }])
  assert.equal(JSON.parse(mapped).diagnostics, `${REAL}\\diag.json`)
})

test('mapBack respects name boundaries and leaves unrelated text alone', () => {
  const map = [{ alias: ALIAS, real: REAL }]
  const longer = `${ALIAS}9\\a.json` // r1a2b3c4d9 是另一个名字
  assert.equal(mapBack(longer, map), longer)
  assert.equal(mapBack('PROGRESS\t12 / 48', map), 'PROGRESS\t12 / 48')
  assert.equal(mapBack('', map), '')
  assert.equal(mapBack(`${ALIAS}\\x`, []), `${ALIAS}\\x`)
  assert.equal(mapBack(`${ALIAS}\\x`, undefined), `${ALIAS}\\x`)
  // 真实路径里的 $ 序列不能被当成替换模式。
  assert.equal(mapBack(`${ALIAS}\\x`, [{ alias: ALIAS, real: 'D:\\a$&b$1\\c' }]), 'D:\\a$&b$1\\c\\x')
})

test('mapBack handles several aliases and the different alias map shapes', () => {
  const engine = 'C:\\Temp\\rffffffff'
  const pairs = [[ALIAS, REAL], [engine, 'E:\\引擎😀\\engine']]
  const text = `a ${ALIAS}\\x b ${engine}\\defined\\optipar.txt`
  const expected = `a ${REAL}\\x b E:\\引擎😀\\engine\\defined\\optipar.txt`
  assert.equal(mapBack(text, pairs), expected)
  assert.equal(mapBack(text, new Map(pairs)), expected)
  assert.equal(mapBack(text, Object.fromEntries(pairs)), expected)
  assert.equal(mapBack(text, pairs.map(([alias, real]) => ({ alias, real }))), expected)
})

test('the streaming mapper maps a path split across chunks and flushes the unfinished tail', () => {
  const mapper = createTextMapper([{ alias: ALIAS, real: REAL }])
  assert.equal(mapper.push('PROGRESS 1\nRESULT\tC:\\Users\\tester\\AppData\\Lo'), 'PROGRESS 1\n')
  assert.equal(mapper.push('cal\\Temp\\r1a2b3c4d\\a.json\r\nnext line'), `RESULT\t${REAL}\\a.json\r\n`)
  assert.equal(mapper.flush(), 'next line')
  assert.equal(mapper.flush(), '')
  const identity = createTextMapper([])
  assert.equal(identity.push('partial'), 'partial', '没有别名时按原样逐块输出')
  assert.equal(identity.flush(), '')
})

// ---------------------------------------------------------------------------
// 6. prepareAsciiRun
// ---------------------------------------------------------------------------

// 假冻结工程：outDir 指向运行目录，另有共享资源根下与其他非 ASCII 目录里的资源路径。
function writeFrozenProject(runDir, extra = {}) {
  const document = {
    format: 'stream-engine-project', schemaVersion: 1, mode: 'raytracing',
    modes: { raytracing: { configuration: { outDir: runDir, label: '中文名称（不是路径）😀', meteo: { path: 'meteo.txt' }, ...extra } } }
  }
  const path = join(runDir, 'input', 'seproject.json')
  mkdirSync(dirname(path), { recursive: true })
  writeFileSync(path, JSON.stringify(document, null, 2) + '\n', 'utf8')
  return path
}

test('ASCII paths: launch arguments and the frozen project stay exactly as before', windowsOnly, () => {
  const runDir = join(root, 'ascii-run', 'runs', 'id')
  const engineDir = sentinelDir('ascii-engine')
  const engine = join(engineDir, 'stream-engine.exe')
  const runInput = writeFrozenProject(runDir)
  const bytes = readFileSync(runInput)
  const args = [runInput]
  const before = activeAliasLinks().length
  let created = 0
  const run = prepareAsciiRun({
    mode: 'eRaytracing', engine, args, cwd: engineDir, runDir, runInput, sharedRoots: [engineDir], identify,
    warn: () => assert.fail('不应有警告'), createAlias: () => { created += 1; return null }
  })
  assert.equal(run.active, false)
  assert.equal(run.engine, engine)
  assert.equal(run.args, args)
  assert.deepEqual(run.args, [runInput])
  assert.equal(run.cwd, engineDir)
  assert.equal(run.record, null)
  assert.equal(created, 0, '全是 ASCII 时不能创建任何别名')
  assert.equal(activeAliasLinks().length, before)
  assert.deepEqual(readFileSync(runInput), bytes, '冻结工程一个字节都不能变')
  assert.equal(run.mapper().push('RESULT\tC:\\x\\a.json'), 'RESULT\tC:\\x\\a.json')
  assert.equal(run.mapText('abc'), 'abc')
  run.attach(new EventEmitter())
  run.dispose()
  assert.deepEqual(readFileSync(runInput), bytes)
})

test('non-ASCII paths: aliases for engine, run and resource roots, frozen project rewritten then restored', windowsOnly, () => {
  const runDir = join(root, `${NON_ASCII}-run`, 'output', 'runs', 'id')
  const engineDir = sentinelDir(`引擎${NON_ASCII}`, 'engine')
  const engine = touch(join(engineDir, 'stream-engine.exe'), 'fake exe')
  const sharedRoot = sentinelDir(`共享${NON_ASCII}`, 'assets')
  const sharedFile = touch(join(sharedRoot, 'lib', 'spectrum.txt'))
  const otherDir = sentinelDir(`其他${NON_ASCII}`)
  const otherFile = touch(join(otherDir, 'tree.obj'))
  const otherChinese = touch(join(otherDir, '文件.obj'))
  const asciiPath = touch(join(root, 'plain-ascii', 'keep.txt'))
  const runInput = writeFrozenProject(runDir, { sharedFile, otherFile, otherChinese, asciiPath, list: [{ file: sharedFile }], relative: 'assets/a.txt' })
  const original = readFileSync(runInput, 'utf8')
  const originalIdentity = identify(runInput)
  const before = activeAliasLinks().length
  const warnings = []
  const restored = []
  const run = prepareAsciiRun({
    mode: 'eFacetRT', engine, args: [runInput], cwd: engineDir, runDir, runInput, sharedRoots: [sharedRoot, engineDir],
    identify, warn: (text) => warnings.push(text)
  })
  try {
    assert.equal(run.active, true)
    // 启动参数：引擎、参数、工作目录全是 ASCII，且指向真实文件。
    assert.equal(isAsciiPath(run.engine), true)
    assert.match(run.engine, /[\\/]stream-engine\.exe$/)
    assert.equal(readFileSync(run.engine, 'utf8'), 'fake exe')
    assert.equal(isAsciiPath(run.args[0]), true)
    assert.match(run.args[0], /[\\/]input[\\/]seproject\.json$/)
    assert.equal(readFileSync(run.args[0], 'utf8') === original, false, '运行期间磁盘上的冻结工程已改写为别名路径')
    assert.equal(isAsciiPath(run.cwd), true)
    assert.equal(existsSync(join(run.cwd, 'stream-engine.exe')), true)
    // 冻结工程里的路径：outDir、共享资源根下与其他非 ASCII 目录里的文件都换成别名；ASCII 路径与相对路径不动。
    const configuration = JSON.parse(readFileSync(runInput, 'utf8')).modes.raytracing.configuration
    for (const key of ['outDir', 'sharedFile', 'otherFile']) {
      assert.equal(isAsciiPath(configuration[key]), true, `${key}：${configuration[key]}`)
      assert.equal(existsSync(configuration[key]) || key === 'outDir', true, `${key} 经别名可访问`)
    }
    assert.equal(isAsciiPath(configuration.list[0].file), true)
    // 文件名本身含非 ASCII 字符：目录部分尽量换成别名，文件名无法别名（记入 unmapped 并警告）。
    assert.equal(isAsciiPath(configuration.otherChinese), false)
    assert.equal(isAsciiPath(dirname(configuration.otherChinese)), true)
    assert.ok(configuration.otherChinese.endsWith('文件.obj'))
    assert.equal(configuration.asciiPath, asciiPath)
    assert.equal(configuration.relative, 'assets/a.txt')
    assert.equal(configuration.label, '中文名称（不是路径）😀')
    assert.equal(configuration.meteo.path, 'meteo.txt')
    // 引擎会往别名下的 outDir 写文件：落在真实运行目录。
    writeFileSync(join(configuration.outDir, 'engine-output.txt'), 'from the engine')
    assert.equal(readFileSync(join(runDir, 'engine-output.txt'), 'utf8'), 'from the engine')
    // 登记：改写后的哈希与改写前不同；record 列出别名。
    assert.notEqual(run.runtimeInput.sha256, originalIdentity.sha256)
    assert.equal(run.runtimeInputOriginal.sha256, originalIdentity.sha256)
    assert.equal(run.runtimeInput.sha256, sha256(runInput), '登记的哈希必须与磁盘文件一致（verifyFrozenRunInputs 按磁盘复核）')
    assert.deepEqual(run.record.aliases.map((item) => item.role).sort(), ['engine', 'resource', 'run', 'shared'])
    assert.equal(run.record.rewrittenPaths, 5)
    assert.deepEqual(run.record.unmapped, [otherChinese])
    assert.equal(warnings.length, 1)
    assert.match(warnings[0], /^警告：/)
    assert.match(warnings[0], /文件名含非 ASCII/)
    // 输出映射：引擎打印的别名路径换回真实路径。
    assert.equal(run.mapText(`RESULT\t${configuration.outDir}\\a.json`), `RESULT\t${runDir}\\a.json`)
    assert.equal(run.mapText(`${run.engine}`), engine)
    // 收尾：子进程 close 之后恢复冻结工程、释放全部别名。
    const child = new EventEmitter()
    run.attach(child, { onRestore: (info) => restored.push(info) })
    run.abandon() // 已 attach：交给子进程事件，不能提前收尾
    assert.equal(readFileSync(runInput, 'utf8') === original, false)
    child.emit('close', 0, null)
    assert.equal(readFileSync(runInput, 'utf8'), original, '冻结工程恢复为真实路径原文')
    assert.equal(restored.length, 1)
    assert.equal(restored[0].runtimeInput.sha256, originalIdentity.sha256)
    child.emit('close', 0, null)
    assert.equal(restored.length, 1, '收尾只执行一次')
    assert.equal(activeAliasLinks().length, before)
    assert.equal(existsSync(run.engine), false, '别名已释放')
    // 真实目录与哨兵都在。
    assert.equal(existsSync(join(engineDir, 'sentinel.txt')), true)
    assert.equal(existsSync(join(engineDir, 'stream-engine.exe')), true)
    assert.equal(existsSync(join(sharedRoot, 'sentinel.txt')), true)
    assert.equal(existsSync(join(otherDir, 'sentinel.txt')), true)
    assert.equal(readFileSync(sharedFile, 'utf8'), 'x')
  } finally { run.dispose() }
})

test('alias creation failure falls back to the original paths with exactly one warning', windowsOnly, () => {
  const runDir = join(root, `${NON_ASCII}-fallback-run`, 'runs', 'id')
  const engineDir = sentinelDir(`引擎${NON_ASCII}-fb`)
  const engine = touch(join(engineDir, 'stream-engine.exe'))
  const runInput = writeFrozenProject(runDir)
  const bytes = readFileSync(runInput)
  const warnings = []
  const run = prepareAsciiRun({
    mode: 'eVoxelEB', engine, args: [runInput], cwd: engineDir, runDir, runInput, sharedRoots: [], identify,
    warn: (text) => warnings.push(text),
    createAlias: (target, { errors }) => { errors.push({ root: 'C:\\x', reason: 'EPERM：operation not permitted' }); return null }
  })
  assert.equal(run.engine, engine)
  assert.deepEqual(run.args, [runInput])
  assert.equal(run.cwd, engineDir)
  assert.equal(run.active, false)
  assert.deepEqual(readFileSync(runInput), bytes, '没有别名时不改写冻结工程')
  assert.equal(warnings.length, 1, '失败只给一条警告')
  assert.match(warnings[0], /EPERM/)
  assert.match(warnings[0], /引擎目录/)
  assert.match(warnings[0], /运行目录/)
  assert.equal(run.record.aliases.length, 0)
  assert.ok(run.record.fallback.length >= 2)
  assert.equal(run.mapper().push('RESULT\tx'), 'RESULT\tx')
  run.dispose()
})

test('the feature stays off for the env switch, non-3D modes and other platforms', windowsOnly, () => {
  const runDir = join(root, `${NON_ASCII}-off-run`)
  const engine = join(root, `引擎${NON_ASCII}-off`, 'stream-engine.exe')
  const runInput = writeFrozenProject(runDir)
  const bytes = readFileSync(runInput)
  const base = { engine, args: [runInput], cwd: dirname(engine), runDir, runInput, sharedRoots: [], identify,
    warn: () => assert.fail('不应有警告'), createAlias: () => assert.fail('不应创建别名') }
  for (const override of [{ env: { STREAM_STUDIO_ASCII_ALIAS: '0' }, mode: 'eFacetRT' }, { mode: 'ePixelRT' }, { mode: 'eFacetRT', platform: 'linux' }]) {
    const run = prepareAsciiRun({ ...base, ...override })
    assert.equal(run.active, false, JSON.stringify(override))
    assert.equal(run.engine, engine)
    assert.equal(run.args, base.args)
    assert.equal(run.cwd, base.cwd)
    assert.equal(run.record, null)
    assert.deepEqual(readFileSync(runInput), bytes)
  }
})

test('a normal process exit still restores the frozen project and removes the junctions', windowsOnly, () => {
  const runDir = join(root, `${NON_ASCII}-exit`, 'runs', 'id')
  const engine = join(root, 'ascii-engine', 'stream-engine.exe')
  const runInput = writeFrozenProject(runDir)
  const original = readFileSync(runInput, 'utf8')
  const script = `
    import { prepareAsciiRun } from ${JSON.stringify(new URL('../server/ascii-path.mjs', import.meta.url).href)}
    const run = prepareAsciiRun({ mode: 'eRaytracing', engine: ${JSON.stringify(engine)}, args: [${JSON.stringify(runInput)}],
      cwd: ${JSON.stringify(dirname(engine))}, runDir: ${JSON.stringify(runDir)}, runInput: ${JSON.stringify(runInput)}, sharedRoots: [] })
    console.log(JSON.stringify(run.record.aliases.map((item) => item.alias)))
    process.exit(0) // 引擎的 close 事件还没来得及触发就退出
  `
  const child = spawnSync(process.execPath, ['--input-type=module', '-e', script], { encoding: 'utf8' })
  assert.equal(child.status, 0, child.stderr)
  const aliases = JSON.parse(child.stdout.trim().split('\n').pop())
  assert.ok(aliases.length >= 1)
  for (const alias of aliases) assert.equal(existsSync(alias), false, `${alias} 应已在退出时删除`)
  assert.equal(readFileSync(runInput, 'utf8'), original, '冻结工程在退出时恢复为真实路径')
  assert.equal(existsSync(join(runDir, 'input', 'seproject.json')), true)
})

test('abandon (spawn never happened) restores the project and releases the aliases', windowsOnly, () => {
  const runDir = join(root, `${NON_ASCII}-abandon`, 'runs', 'id')
  const engine = join(root, 'ascii-engine', 'stream-engine.exe')
  const runInput = writeFrozenProject(runDir)
  const original = readFileSync(runInput, 'utf8')
  const before = activeAliasLinks().length
  const run = prepareAsciiRun({ mode: 'eRaytracing', engine, args: [runInput], cwd: dirname(engine), runDir, runInput, sharedRoots: [], identify })
  assert.equal(run.active, true)
  assert.equal(activeAliasLinks().length, before + 1)
  assert.notEqual(readFileSync(runInput, 'utf8'), original)
  run.abandon()
  assert.equal(readFileSync(runInput, 'utf8'), original)
  assert.equal(activeAliasLinks().length, before)
})

// ---------------------------------------------------------------------------
// 6b. 冻结资源副本的文件名
// ---------------------------------------------------------------------------

test('frozen copies of external files get ASCII-only names even when the source file name is Chinese', () => {
  const external = join(root, `外部${NON_ASCII}`)
  mkdirSync(external, { recursive: true })
  const objFile = join(external, `玉米${NON_ASCII}.obj`)
  const positionFile = join(external, '位置.txt')
  copyFileSync(new URL('../assets/obj-library/crop/maize-growth/maize_stage_04.obj', import.meta.url), objFile)
  copyFileSync(new URL('../tests/001-maize/crop_gpp_npp/positions/maize_field_position.txt', import.meta.url), positionFile)
  const project = normalizeProject(JSON.parse(readFileSync(new URL('../tests/001-maize/crop_gpp_npp/project.json', import.meta.url), 'utf8')))
  Object.assign(project.configuration.objects.items[0], { fileName: objFile, positionFile })
  const prepared = prepareRuntimeSceneProject(join(external, 'project.json'), project, {
    engineMode: 'raytracing', resolveAssetPath: (value) => resolve(value), terrainHeight: () => 0, sharedAssetRoots: []
  })
  try {
    const copied = prepared.frozenAssets.filter((asset) => !asset.shared)
    assert.ok(copied.length >= 1)
    for (const asset of copied) {
      assert.equal(isAsciiPath(asset.path), true, asset.path)
      assert.equal(existsSync(join(dirname(prepared.inputPath), asset.path)), true, '副本存在于运行目录的 input 下')
    }
    assert.ok(copied.some((asset) => /^assets\/asset-\d+-_\.obj$/.test(asset.path)), JSON.stringify(copied.map((asset) => asset.path)))
    // ASCII 文件名保持原样（与旧实现一致）：OBJ 之外的普通名称不受影响。
    const frozen = JSON.parse(readFileSync(prepared.inputPath, 'utf8')).modes.raytracing.configuration
    assert.equal(isAsciiPath(JSON.stringify(frozen.objects.items.map((item) => [item.fileName, item.positionFile]))), true)
  } finally { prepared.cleanup() }
})

// ---------------------------------------------------------------------------
// 7. /api/run 端到端（假引擎）
// ---------------------------------------------------------------------------


let base
before(async () => {
  await new Promise((resolveListen) => server.listen(0, '127.0.0.1', resolveListen))
  base = `http://127.0.0.1:${server.address().port}`
})
after(() => {
  stopEngines()
  server.close()
  server.closeAllConnections?.()
})

// SSE 事件收集器：后台持续读取，waitFor 轮询谓词。
async function openEvents() {
  const controller = new AbortController()
  const response = await fetch(base + '/api/events', { signal: controller.signal })
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  const events = []
  let carry = ''
  void (async () => {
    try {
      for (;;) {
        const { value, done } = await reader.read()
        if (done) break
        const parts = (carry + value).split('\n\n')
        carry = parts.pop()
        for (const part of parts.filter((line) => line.startsWith('data: '))) events.push(JSON.parse(part.slice(6)))
      }
    } catch {}
  })()
  return {
    events,
    close: () => controller.abort(),
    async waitFor(predicate, ms = 20000) {
      const deadline = Date.now() + ms
      while (Date.now() < deadline) {
        const found = events.find(predicate)
        if (found) return found
        await new Promise((resolveWait) => setTimeout(resolveWait, 25))
      }
      throw new Error(`等待事件超时：${JSON.stringify(events.slice(-5))}`)
    }
  }
}

function writeProject(directory, mode) {
  mkdirSync(directory, { recursive: true })
  const project = createDefaultProject({ mode, name: 'ascii-alias' })
  Object.assign(project.configuration.control, { computeBackend: 'native-cpu' }) // 非面元模式跳过 ENVI 转换
  Object.assign(project.configuration.meteo, { path: meteorology, start: 0, end: 1 })
  Object.assign(project.configuration.sensor, { x: 2, y: 2, bands: '10500' })
  const path = join(directory, 'project.json')
  writeFileSync(path, stringifyProject(project))
  return path
}

async function post(path, body) {
  const response = await fetch(base + path, { method: 'POST', headers: { 'content-type': 'application/json', origin: base }, body: JSON.stringify(body) })
  return { status: response.status, payload: await response.json() }
}

// 运行一次：返回 { payload, closed, manifest, observed, stdout, stderr, events }。
async function runOnce({ mode = 'eRaytracing', projectDir, executable, env = {}, stopWhenObserved = false, midRun } = {}) {
  const input = writeProject(projectDir, mode)
  const saved = {}
  for (const [key, value] of Object.entries(env)) { saved[key] = process.env[key]; process.env[key] = value }
  const collector = await openEvents()
  try {
    const launch = await post('/api/run', { mode, inputPath: input, ...(executable ? { executable } : {}) })
    assert.equal(launch.status, 200, JSON.stringify(launch.payload))
    const { payload } = launch
    const observedPath = join(payload.outputDir, 'observed.json')
    let mid = null
    if (stopWhenObserved) {
      for (let waited = 0; !existsSync(observedPath) && waited < 8000; waited += 25) await new Promise((resolveWait) => setTimeout(resolveWait, 25))
      assert.equal(existsSync(observedPath), true, '假引擎没有写出 observed.json')
      if (midRun) mid = await midRun(payload)
      assert.equal((await post('/api/stop', {})).payload.stopped, true)
    }
    const closed = await collector.waitFor((event) => event.type === 'closed' && event.runId === payload.runId)
    const manifest = JSON.parse(readFileSync(join(payload.outputDir, 'run-manifest.json'), 'utf8'))
    const text = (type) => collector.events.filter((event) => event.type === type).map((event) => event.text).join('')
    return {
      payload, closed, manifest, input, mid, events: collector.events, stdout: text('stdout'), stderr: text('stderr'),
      observed: existsSync(observedPath) ? JSON.parse(readFileSync(observedPath, 'utf8')) : null
    }
  } finally {
    collector.close()
    for (const [key, value] of Object.entries(saved)) { if (value === undefined) delete process.env[key]; else process.env[key] = value }
  }
}

// 运行结束后：别名已全部释放（没有残留 junction），冻结工程恢复为真实路径。
function assertCleanAfterRun(result) {
  assert.equal(activeAliasLinks().length, 0, '别名必须在运行结束后释放')
  for (const item of result.manifest.asciiAlias?.aliases || []) assert.equal(existsSync(item.alias), false, `别名 ${item.alias} 应已删除`)
  const frozenPath = join(result.payload.outputDir, 'input', 'seproject.json')
  const frozen = readFileSync(frozenPath, 'utf8')
  const outDir = JSON.parse(frozen).modes[result.observed.mode].configuration.outDir
  assert.equal(resolve(outDir).toLowerCase(), resolve(result.payload.outputDir).toLowerCase(), '冻结工程里的 outDir 恢复为真实路径')
  assert.equal(result.manifest.runtimeInput.sha256, sha256(frozenPath), 'manifest.runtimeInput 与恢复后的冻结工程一致')
  for (const item of result.manifest.asciiAlias?.aliases || []) assert.equal(frozen.includes(item.alias.replaceAll('\\', '\\\\')), false, '冻结工程里不应残留别名路径')
}

test('FacetRT with a non-ASCII project and engine directory: the engine only sees ASCII paths, results land in the real directory', { ...windowsOnly, timeout: 30000 }, async () => {
  const projectDir = join(root, `${NON_ASCII}-facet`)
  const executable = join(unicodeEngineDir, 'stream-engine.exe')
  const result = await runOnce({ mode: 'eFacetRT', projectDir, executable })
  // 结果后处理（facet-tiff 会先复核冻结工程哈希）读到的是恢复后的真实路径版本：运行以 completed 结束并生成 TIFF。
  assert.equal(result.closed.status, 'completed', result.closed.error)
  assert.equal(result.closed.hasImages, true)
  assert.ok(result.manifest.completed.products.some((name) => /\.tiff?$/i.test(name)))
  const { observed, manifest, payload } = result
  assert.ok(observed, `引擎没有运行：${result.stderr}`)
  // 引擎看到的一切都是纯 ASCII。
  for (const [name, value] of [['argv', observed.argv[0]], ['cwd', observed.cwd], ['outDir', observed.outDir], ['execPath', observed.execPath]]) {
    assert.equal(isAsciiPath(value), true, `${name} 应为纯 ASCII：${value}`)
  }
  assert.equal(observed.meteoReadable, true, '冻结的气象文件经别名按相对路径可读')
  // 产物（observed.json 是引擎经别名写入 outDir 的）落在真实运行目录；运行目录本身含非 ASCII 字符。
  assert.equal(isAsciiPath(payload.outputDir), false)
  assert.equal(existsSync(join(payload.outputDir, 'observed.json')), true)
  // 日志与 manifest 使用真实路径。
  assert.ok(result.stdout.includes(`RESULT\t${payload.outputDir}\\result.json`), result.stdout)
  const diagnostics = result.stdout.split('\n').find((line) => line.startsWith('diagnostics='))
  assert.equal(JSON.parse(diagnostics.slice('diagnostics='.length)), `${payload.outputDir}\\diag.json`)
  assert.ok(result.stderr.includes(`note: ${payload.outputDir}`), result.stderr)
  assert.equal(result.stdout.includes(observed.outDir), false, '日志里不应出现别名路径')
  assert.deepEqual(manifest.command, [executable, join(payload.outputDir, 'input', 'seproject.json')])
  assert.deepEqual(manifest.asciiAlias.aliases.map((item) => item.role).sort(), ['engine', 'run'])
  for (const item of manifest.asciiAlias.aliases) {
    assert.equal(isAsciiPath(item.alias), true)
    assert.equal(isAsciiPath(item.real), false)
  }
  assert.equal(manifest.asciiAlias.rewrittenPaths >= 1, true)
  assert.equal(result.stdout.includes('警告：'), false)
  assertCleanAfterRun(result)
  // 结果后处理（facet-tiff 会复核冻结工程哈希）读到的是恢复后的文件：失败原因里不能是“已被修改”。
  assert.doesNotMatch(String(manifest.error || ''), /已被修改或丢失/)
})

test('Raytracing with a non-ASCII project directory: working directory is aliased, run completes', { ...windowsOnly, timeout: 30000 }, async () => {
  const result = await runOnce({ mode: 'eRaytracing', projectDir: join(root, `${NON_ASCII}-ray`) })
  const { observed, manifest } = result
  assert.equal(result.closed.status, 'completed', result.closed.error)
  assert.equal(isAsciiPath(observed.cwd), true, observed.cwd)
  assert.equal(isAsciiPath(observed.argv[0]), true)
  assert.equal(isAsciiPath(observed.outDir), true)
  assert.deepEqual(manifest.asciiAlias.aliases.map((item) => item.role).sort(), ['cwd', 'run'].sort())
  assert.equal(manifest.status, 'completed')
  assertCleanAfterRun(result)
})

test('control: STREAM_STUDIO_ASCII_ALIAS=0 leaves the original non-ASCII paths in place', { ...windowsOnly, timeout: 30000 }, async () => {
  const result = await runOnce({ mode: 'eRaytracing', projectDir: join(root, `${NON_ASCII}-off`), env: { STREAM_STUDIO_ASCII_ALIAS: '0' } })
  assert.equal(isAsciiPath(result.observed.argv[0]), false, '关闭别名后引擎收到原始（非 ASCII）路径')
  assert.equal(isAsciiPath(result.observed.outDir), false)
  assert.equal(result.manifest.asciiAlias, undefined)
  assert.equal(result.closed.status, 'completed')
  assert.equal(activeAliasLinks().length, 0)
})

test('control: ASCII paths run exactly as before (same command, untouched frozen project, no alias record)', { ...windowsOnly, timeout: 30000 }, async () => {
  const result = await runOnce({ mode: 'eRaytracing', projectDir: join(root, 'ascii-project') })
  const { observed, manifest, payload } = result
  const input = join(payload.outputDir, 'input', 'seproject.json')
  assert.equal(resolve(observed.argv[0]).toLowerCase(), resolve(input).toLowerCase())
  assert.equal(resolve(observed.outDir).toLowerCase(), resolve(payload.outputDir).toLowerCase())
  assert.equal(manifest.asciiAlias, undefined)
  assert.deepEqual(manifest.command, [join(asciiEngineDir, 'stream-engine.exe'), input])
  assert.equal(result.closed.status, 'completed')
  assert.equal(result.stdout.includes('警告：'), false)
  assert.equal(manifest.runtimeInput.sha256, sha256(input))
  assert.equal(activeAliasLinks().length, 0)
  // 没有别名时 spawn 的参数与旧实现完全相同：命令行里没有任何别名（assertCleanAfterRun 会检查 outDir 即真实路径）。
  assertCleanAfterRun(result)
})

test('stopping a run releases the aliases and restores the frozen project; the run records the aliased hash meanwhile', { ...windowsOnly, timeout: 30000 }, async () => {
  const result = await runOnce({
    mode: 'eRaytracing', projectDir: join(root, `${NON_ASCII}-stop`), env: { STREAM_STUDIO_TEST_ENGINE_HANG: '1' }, stopWhenObserved: true,
    midRun: async (payload) => {
      const frozenPath = join(payload.outputDir, 'input', 'seproject.json')
      const running = JSON.parse(readFileSync(join(payload.outputDir, 'run-manifest.json'), 'utf8'))
      return { runningHash: running.runtimeInput.sha256, diskHash: sha256(frozenPath), aliases: running.asciiAlias.aliases, frozen: readFileSync(frozenPath, 'utf8') }
    }
  })
  // 运行期间：磁盘上是别名路径，manifest.runtimeInput 与之一致（FacetEB 逐节点出图的 verifyFrozenRunInputs 才不会误报“已被修改”）。
  assert.equal(result.mid.runningHash, result.mid.diskHash)
  assert.ok(result.mid.aliases.length >= 1)
  assert.ok(result.mid.frozen.includes(result.mid.aliases.find((item) => item.role === 'run').alias.replaceAll('\\', '\\\\')))
  assert.equal(result.closed.status, 'stopped')
  assertCleanAfterRun(result)
  assert.notEqual(result.manifest.runtimeInput.sha256, result.mid.runningHash, '结束后 runtimeInput 回到真实路径版本的哈希')
})

test('junction creation failure falls back to the original paths with one warning and the run still completes', { ...windowsOnly, timeout: 30000 }, async () => {
  const original = fs.symlinkSync
  fs.symlinkSync = () => { throw Object.assign(new Error('operation not permitted (simulated network drive)'), { code: 'EPERM' }) }
  syncBuiltinESMExports()
  let result
  try { result = await runOnce({ mode: 'eRaytracing', projectDir: join(root, `${NON_ASCII}-nolink`) }) } finally {
    fs.symlinkSync = original
    syncBuiltinESMExports()
  }
  assert.equal(result.closed.status, 'completed', result.closed.error)
  assert.equal(isAsciiPath(result.observed.argv[0]), false, '回退到原路径')
  assert.equal(isAsciiPath(result.observed.outDir), false)
  const warnings = result.events.filter((event) => event.type === 'stdout' && !event.engine && String(event.text).startsWith('警告：'))
  assert.equal(warnings.length, 1)
  assert.match(warnings[0].text, /EPERM/)
  assert.deepEqual(result.manifest.asciiAlias.aliases, [])
  assert.ok(result.manifest.asciiAlias.fallback.length >= 1)
  assert.equal(result.manifest.runtimeInput.sha256, sha256(join(result.payload.outputDir, 'input', 'seproject.json')))
  assert.equal(activeAliasLinks().length, 0)
})
