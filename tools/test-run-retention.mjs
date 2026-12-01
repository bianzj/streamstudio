// 运行目录保留策略（server/run-retention.mjs）的单元测试与一次服务端集成测试。
import assert from 'node:assert/strict'
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, test } from 'node:test'
import { pruneRuns, pruneRunsInBackground, retentionLimits, setRunPinned } from '../server/run-retention.mjs'

const root = mkdtempSync(join(tmpdir(), 'run-retention-'))
after(() => rmSync(root, { recursive: true, force: true }))
let counter = 0
const newRuns = () => { const directory = join(root, `case-${++counter}`, 'runs'); mkdirSync(directory, { recursive: true }); return directory }
const minutes = (value) => new Date(Date.UTC(2026, 11, 1, 0, value)).toISOString()

// 造一个运行目录：startedAt 用“第 minute 分钟”，bytes 为产物大小。
function makeRun(runs, name, { minute, kind = 'histream-run', status = 'completed', bytes = 1000, pinned, manifest = true, extra = {} } = {}) {
  const directory = join(runs, name)
  mkdirSync(join(directory, 'input'), { recursive: true })
  writeFileSync(join(directory, 'result.bin'), Buffer.alloc(bytes))
  if (manifest) {
    writeFileSync(join(directory, 'run-manifest.json'), JSON.stringify({
      kind, runId: name, status, startedAt: minutes(minute ?? counter), updatedAt: minutes(minute ?? counter),
      ...(pinned ? { pinned: true } : {}), ...extra
    }))
  }
  return directory
}
const names = (runs) => readdirSync(runs).sort()

test('limits: defaults, valid values, zero disables, invalid values fall back with a warning', () => {
  assert.deepEqual({ ...retentionLimits({}), warnings: [] }, { keepCount: 30, maxBytes: 50 * 1024 ** 3, warnings: [] })
  const custom = retentionLimits({ STREAM_STUDIO_RUNS_KEEP: '5', STREAM_STUDIO_RUNS_MAX_GB: '0.5' })
  assert.equal(custom.keepCount, 5)
  assert.equal(custom.maxBytes, Math.floor(0.5 * 1024 ** 3))
  const off = retentionLimits({ STREAM_STUDIO_RUNS_KEEP: '0', STREAM_STUDIO_RUNS_MAX_GB: '0' })
  assert.equal(off.keepCount, 0)
  assert.equal(off.maxBytes, 0)
  const bad = retentionLimits({ STREAM_STUDIO_RUNS_KEEP: 'many', STREAM_STUDIO_RUNS_MAX_GB: '-3' })
  assert.equal(bad.keepCount, 30)
  assert.equal(bad.maxBytes, 50 * 1024 ** 3)
  assert.equal(bad.warnings.length, 2)
})

test('count limit removes the oldest runs and keeps the newest ones', async () => {
  const runs = newRuns()
  for (let index = 1; index <= 5; index += 1) makeRun(runs, `run-${index}`, { minute: index })
  const report = await pruneRuns({ runsDirectory: runs, keepCount: 3 })
  assert.deepEqual(names(runs), ['run-3', 'run-4', 'run-5'])
  assert.equal(report.removed.length, 2)
  assert.equal(report.kept, 3)
  assert.ok(report.freedBytes >= 2000)
})

test('size limit removes the oldest runs until the total fits, never the newest one', async () => {
  const runs = newRuns()
  for (let index = 1; index <= 4; index += 1) makeRun(runs, `run-${index}`, { minute: index, bytes: 10000 })
  await pruneRuns({ runsDirectory: runs, maxBytes: 25000 })
  assert.deepEqual(names(runs), ['run-3', 'run-4'])
  // 上限小于一次运行时，最新的一次仍然保留。
  await pruneRuns({ runsDirectory: runs, maxBytes: 1 })
  assert.deepEqual(names(runs), ['run-4'])
})

test('count and size limits apply together', async () => {
  const runs = newRuns()
  for (let index = 1; index <= 6; index += 1) makeRun(runs, `run-${index}`, { minute: index, bytes: 10000 })
  await pruneRuns({ runsDirectory: runs, keepCount: 5, maxBytes: 35000 })
  assert.deepEqual(names(runs), ['run-4', 'run-5', 'run-6'])
})

test('pinned, protected, running and unrecognised directories are never removed', async () => {
  const runs = newRuns()
  makeRun(runs, 'old-pinned', { minute: 1, pinned: true })
  makeRun(runs, 'old-protected', { minute: 2 })
  makeRun(runs, 'old-running', { minute: 3, status: 'running', extra: { updatedAt: new Date().toISOString() } })
  makeRun(runs, 'old-preparing', { minute: 4, status: 'preparing', extra: { updatedAt: new Date().toISOString() } })
  makeRun(runs, 'no-manifest', { minute: 5, manifest: false })
  makeRun(runs, 'alien-kind', { minute: 6, kind: 'something-else' })
  writeFileSync(join(runs, 'stray-file.txt'), 'keep me')
  writeFileSync(join(runs, 'broken'), '')
  mkdirSync(join(runs, 'broken-manifest'))
  writeFileSync(join(runs, 'broken-manifest', 'run-manifest.json'), '{ not json')
  makeRun(runs, 'doomed-1', { minute: 7 })
  makeRun(runs, 'doomed-2', { minute: 8 })
  makeRun(runs, 'newest', { minute: 9 })
  const report = await pruneRuns({ runsDirectory: runs, keepCount: 1, protect: ['old-protected'] })
  assert.deepEqual(report.removed.map(item => item.dir.split(/[\\/]/).pop()).sort(), ['doomed-1', 'doomed-2'])
  for (const kept of ['old-pinned', 'old-protected', 'old-running', 'old-preparing', 'no-manifest', 'alien-kind', 'stray-file.txt', 'broken', 'broken-manifest', 'newest']) {
    assert.ok(existsSync(join(runs, kept)), `${kept} must survive`)
  }
})

test('a protected runId (not only the directory name) is respected', async () => {
  const runs = newRuns()
  makeRun(runs, 'dir-a', { minute: 1, extra: { runId: 'the-current-run' } })
  makeRun(runs, 'dir-b', { minute: 2 })
  await pruneRuns({ runsDirectory: runs, keepCount: 1, protect: ['the-current-run'] })
  assert.deepEqual(names(runs), ['dir-a', 'dir-b'])
})

test('a "running" manifest nobody has touched for days is crash residue and can be removed', async () => {
  const runs = newRuns()
  makeRun(runs, 'ghost', { minute: 1, status: 'running', extra: { updatedAt: '2020-01-01T00:00:00.000Z' } })
  makeRun(runs, 'fresh', { minute: 2 })
  // manifest 文件本身的 mtime 是“刚刚”，所以只靠 updatedAt 判不了——用 now 参数把时钟拨到几天以后。
  await pruneRuns({ runsDirectory: runs, keepCount: 1, now: Date.now() + 5 * 24 * 3600 * 1000 })
  assert.deepEqual(names(runs), ['fresh'])
})

test('links are never followed: a junction inside a run keeps its target, a linked run directory is left alone', async () => {
  const runs = newRuns()
  const outside = join(root, `outside-${counter}`)
  mkdirSync(outside)
  writeFileSync(join(outside, 'sentinel.txt'), 'must survive')
  const doomed = makeRun(runs, 'doomed', { minute: 1 })
  symlinkSync(outside, join(doomed, 'link-to-outside'), 'junction')
  // 一个被链接进来的“运行目录”：看起来像运行，但它是链接，不是 runs 的真实子目录。
  const realElsewhere = join(root, `elsewhere-${counter}`)
  makeRun(realElsewhere, 'linked-run', { minute: 0 })
  symlinkSync(join(realElsewhere, 'linked-run'), join(runs, 'linked-run'), 'junction')
  makeRun(runs, 'newest', { minute: 5 })
  await pruneRuns({ runsDirectory: runs, keepCount: 1 })
  assert.ok(!existsSync(doomed), 'the doomed run is gone')
  assert.equal(readFileSync(join(outside, 'sentinel.txt'), 'utf8'), 'must survive')
  assert.ok(existsSync(join(realElsewhere, 'linked-run', 'result.bin')), 'the link target was not touched')
  assert.ok(existsSync(join(runs, 'newest')))
})

test('a failing removal is reported and the others are still removed', async () => {
  const runs = newRuns()
  for (let index = 1; index <= 4; index += 1) makeRun(runs, `run-${index}`, { minute: index })
  const lines = []
  const report = await pruneRuns({
    runsDirectory: runs, keepCount: 1, log: (text) => lines.push(text),
    remove: async (path, options) => {
      if (path.endsWith('run-1')) throw new Error('目录被占用')
      return (await import('node:fs/promises')).rm(path, options)
    }
  })
  assert.deepEqual(names(runs), ['run-1', 'run-4'])
  assert.equal(report.skipped.length, 1)
  assert.match(report.skipped[0].reason, /被占用/)
  assert.ok(lines.some(line => line.includes('run-1')))
})

test('both limits 0 means nothing is ever removed; a missing runs directory is not an error', async () => {
  const runs = newRuns()
  for (let index = 1; index <= 3; index += 1) makeRun(runs, `run-${index}`, { minute: index })
  const report = await pruneRuns({ runsDirectory: runs, keepCount: 0, maxBytes: 0 })
  assert.equal(report.removed.length, 0)
  assert.deepEqual(names(runs), ['run-1', 'run-2', 'run-3'])
  const missing = await pruneRuns({ runsDirectory: join(root, 'does-not-exist'), keepCount: 1 })
  assert.deepEqual(missing.removed, [])
})

test('background pruning reports what it removed and honours the environment settings', async () => {
  const runs = newRuns()
  for (let index = 1; index <= 4; index += 1) makeRun(runs, `run-${index}`, { minute: index })
  const lines = []
  const report = await pruneRunsInBackground({
    runsDirectory: runs, protect: ['run-4'], notify: (text) => lines.push(text),
    env: { STREAM_STUDIO_RUNS_KEEP: '2', STREAM_STUDIO_RUNS_MAX_GB: '0' }
  })
  assert.equal(report.removed.length, 2)
  assert.ok(lines.some(line => /已清理 2 个旧运行/.test(line)), lines.join('|'))
  const disabled = await pruneRunsInBackground({ runsDirectory: runs, env: { STREAM_STUDIO_RUNS_KEEP: '0', STREAM_STUDIO_RUNS_MAX_GB: '0' } })
  assert.equal(disabled, null)
  assert.deepEqual(names(runs), ['run-3', 'run-4'])
  const warned = []
  await pruneRunsInBackground({ runsDirectory: runs, notify: (text) => warned.push(text), env: { STREAM_STUDIO_RUNS_KEEP: 'abc' } })
  assert.ok(warned.some(line => line.includes('STREAM_STUDIO_RUNS_KEEP')))
})

test('pin and unpin go through the manifest and are refused for directories that are not runs', async () => {
  const runs = newRuns()
  const directory = makeRun(runs, 'run-a', { minute: 1 })
  assert.equal(await setRunPinned(directory, true), true)
  assert.equal(JSON.parse(readFileSync(join(directory, 'run-manifest.json'), 'utf8')).pinned, true)
  makeRun(runs, 'run-b', { minute: 2 })
  await pruneRuns({ runsDirectory: runs, keepCount: 1 })
  assert.ok(existsSync(directory), 'a pinned run survives the pruning')
  assert.equal(await setRunPinned(directory, false), false)
  assert.equal('pinned' in JSON.parse(readFileSync(join(directory, 'run-manifest.json'), 'utf8')), false)
  await assert.rejects(setRunPinned(join(runs, 'missing'), true), /找不到/)
  const plain = join(runs, 'plain-dir')
  mkdirSync(plain)
  await assert.rejects(setRunPinned(plain, true), /不是本程序的运行目录/)
  assert.ok(!existsSync(join(plain, 'run-manifest.json')), 'no manifest may be created in a foreign directory')
})
