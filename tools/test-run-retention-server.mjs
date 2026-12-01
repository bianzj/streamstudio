// 运行目录保留策略的服务端集成测试：用假引擎连续运行多次，确认旧运行被清理、当前运行从不被清理、固定的运行保留。
import assert from 'node:assert/strict'
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, before, test } from 'node:test'
import { createDefaultProject, stringifyProject } from '../src/renderer/src/project-schema.js'

const root = mkdtempSync(join(tmpdir(), 'run-retention-server-'))
const engineDir = join(root, 'engine')
mkdirSync(engineDir)
copyFileSync(process.execPath, join(engineDir, 'stream-engine.exe'))
const shim = join(engineDir, 'engine-shim.cjs')
writeFileSync(shim, `
  if (!require('node:worker_threads').isMainThread || require('node:path').basename(process.execPath) !== 'stream-engine.exe') return
  require('node:module').runMain = () => {
    const { copyFileSync, mkdirSync, readFileSync } = require('node:fs')
    const { join, dirname } = require('node:path')
    const project = JSON.parse(readFileSync(process.argv[1], 'utf8'))
    const output = project.modes[project.mode].configuration.outDir
    const fixture = JSON.parse(process.env.STREAM_STUDIO_TEST_ENGINE_FIXTURE)
    for (const [name, value] of Object.entries(fixture.files)) {
      const path = join(output, name)
      mkdirSync(dirname(path), { recursive: true })
      copyFileSync(value, path)
    }
    process.exit(fixture.code)
  }
`)
process.env.NODE_OPTIONS = `--require "${shim.replaceAll('\\', '/')}"`
process.env.STREAM_STUDIO_SERVER_AUTOSTART = '0'
process.env.STREAM_STUDIO_RESOURCE_ROOT = root
process.env.STREAM_STUDIO_TASK_WORKERS = '0'
process.env.STREAM_STUDIO_RUNS_KEEP = '2'
process.env.STREAM_STUDIO_RUNS_MAX_GB = '0'
const { server, stopEngines, convertEnviToTiff } = await import('../server.mjs')

const meteorology = join(root, 'meteo.txt')
copyFileSync(new URL('../tests/001-maize/crop_gpp_npp/meteorology/meteo_crop_48.txt', import.meta.url), meteorology)
const envi = join(root, 'native-source.hdr')
writeFileSync(envi, 'ENVI\nsamples = 2\nlines = 2\nbands = 1\ndata type = 4\ninterleave = bsq\n')
writeFileSync(join(root, 'native-source.img'), Buffer.from(new Float32Array([300, 301, 302, 303]).buffer))
const tiff = convertEnviToTiff(envi, 'eVoxelEB')

const projectDir = join(root, 'project')
mkdirSync(projectDir)
const inputPath = join(projectDir, 'project.json')
const runsDirectory = join(projectDir, 'output', 'runs')
let base
before(async () => {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  base = `http://127.0.0.1:${server.address().port}`
  const project = createDefaultProject({ mode: 'eVoxelRT', name: 'retention' })
  Object.assign(project.configuration.control, { computeBackend: 'native-cpu' })
  Object.assign(project.configuration.meteo, { path: meteorology, start: 0, end: 2 })
  Object.assign(project.configuration.sensor, { x: 2, y: 2, bands: '550' })
  writeFileSync(inputPath, stringifyProject(project))
  process.env.STREAM_STUDIO_TEST_ENGINE_FIXTURE = JSON.stringify({
    code: 0, files: { 'SZA=30.00_SAA=135.00_VZA=0.00_VAA=0.00.tif': tiff }
  })
})
after(() => {
  stopEngines()
  server.close()
  server.closeAllConnections?.()
  rmSync(root, { recursive: true, force: true })
})

const post = (path, body) => fetch(base + path, {
  method: 'POST', headers: { 'content-type': 'application/json', origin: base }, body: JSON.stringify(body)
})

// 运行一次并等到 closed 事件；同时收集运行日志里的清理提示。
async function runOnce() {
  const controller = new AbortController()
  const sse = await fetch(base + '/api/events', { signal: controller.signal })
  const stream = sse.body.pipeThrough(new TextDecoderStream()).getReader()
  const notices = []
  try {
    const launch = await post('/api/run', { mode: 'eVoxelRT', inputPath })
    const payload = await launch.json()
    assert.equal(launch.status, 200, JSON.stringify(payload))
    let carry = ''
    for (;;) {
      const { value, done } = await stream.read()
      assert.equal(done, false)
      const parts = (carry + value).split('\n\n')
      carry = parts.pop()
      for (const part of parts.filter(line => line.startsWith('data: '))) {
        const item = JSON.parse(part.slice(6))
        if (item.type === 'stdout' && /已清理/.test(item.text || '')) notices.push(item.text)
        if (item.type === 'closed' && item.runId === payload.runId) return { runId: payload.runId, event: item, notices }
      }
    }
  } finally { controller.abort() }
}
const remaining = () => (existsSync(runsDirectory) ? readdirSync(runsDirectory).sort() : [])
// 清理在后台进行；最多等 5 秒让它落地。
async function settle(predicate) {
  for (let attempt = 0; attempt < 50; attempt += 1) {
    if (predicate(remaining())) return
    await new Promise(resolve => setTimeout(resolve, 100))
  }
}

test('four runs with STREAM_STUDIO_RUNS_KEEP=2 leave only the newest two, and a run is never pruned while it is the current one', async () => {
  const seen = []
  const notices = []
  for (let index = 0; index < 4; index += 1) {
    const result = await runOnce()
    assert.equal(result.event.status, 'completed', JSON.stringify(result.event))
    seen.push(result.runId)
    notices.push(...result.notices)
    // 刚结束的这次运行必须还在（它是当前运行，或是最新的两次之一）。
    assert.ok(existsSync(join(runsDirectory, result.runId)), `run ${index + 1} must still exist right after it finished`)
    await new Promise(resolve => setTimeout(resolve, 20))   // runId 带毫秒时间戳，保证先后顺序
  }
  await settle(list => list.length <= 2)
  assert.deepEqual(remaining(), seen.slice(2).sort(), 'only the two newest runs remain')
  assert.ok(notices.length >= 1 && notices.every(text => /已清理 \d+ 个旧运行/.test(text)), `expected a cleanup notice, got ${JSON.stringify(notices)}`)
})

test('a pinned run survives later runs, and the pin API refuses directories outside the project', async () => {
  const [oldest] = remaining()
  const pinTarget = join(runsDirectory, oldest)
  const scope = { workspace: 'scene', projectPath: inputPath }
  const pinned = await post('/api/project/runs/pin', { ...scope, outputDir: pinTarget, pinned: true })
  assert.equal(pinned.status, 200, await pinned.clone().text())
  assert.equal((await pinned.json()).pinned, true)
  const outsider = mkdtempSync(join(root, 'outsider-'))
  const refused = await post('/api/project/runs/pin', { ...scope, outputDir: outsider, pinned: true })
  assert.equal(refused.status, 400)
  assert.match((await refused.json()).error, /不属于所选工程/)
  for (let index = 0; index < 3; index += 1) await runOnce()
  await settle(list => list.length <= 3)
  assert.ok(remaining().includes(oldest), 'the pinned run is still there')
  assert.equal(remaining().length, 3, 'two newest + the pinned one')
  const listing = await (await post('/api/project/runs', { ...scope })).json()
  assert.equal(listing.runs.find(run => run.outputDir.toLowerCase().endsWith(oldest.toLowerCase()))?.pinned, true)
})
