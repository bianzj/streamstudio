// ==========================================================================
// 文件：tools/test-review-fixes-20261126.mjs
// 功能：针对 2026-11-26 审阅修复的轻量回归测试（不启动 HiStream/STREAM 引擎）。
// 覆盖：工程校验、结果路径访问限制、ByteLru 淘汰、STREAM RT 直散比/组分温度单位。
// 运行：node --test tools/test-review-fixes-20261126.mjs
// ==========================================================================

import assert from 'node:assert/strict'
import { mkdtempSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { Group } from 'three'

import { createDefaultProject, validateProject } from '../src/renderer/src/project-schema.js'
import { loadXmlScene } from '../src/renderer/src/scene-loader.js'
import { ByteLru, resultCacheBudgets } from '../server/result-cache.mjs'
import { runTaskOnce } from '../server/task-pool.mjs'
import { createProjectStore, validateEnergy } from '../server/stream/config.mjs'

test('scene objects and the DEM surface use the same elevation for missing samples', async () => {
  const { configuration: config } = createDefaultProject({ sceneX: 10, sceneY: 10 })
  Object.assign(config.scene, { terrain: true,
    demInfo: { minimum: -100, terrainWidth: 2, terrainHeight: 2, terrainValues: [-100, -60, -80, null] } })
  config.objects.items = [{ name: 'test box', type: 'Building', fileName: 'test.obj', dimensions: [1, 1, 1] }]
  const world = new Group()
  const api = { readText: async () => ({ content: 'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n' }) }
  const messages = []
  await loadXmlScene({ api, world, config, log: text => messages.push(text) })
  const object = world.children.find(item => item.userData.projectObject)
  assert.ok(object, messages.join('\n'))
  assert.equal(object.position.y - object.userData.projectVerticalAnchor, 15)
})

test('validateProject rejects non-positive scene dimensions used by /api/run', () => {
  const project = createDefaultProject({ name: 'bad', mode: 'eFacetRT', sceneX: 60, sceneY: 60, sceneHeight: 20, voxelSize: 1 })
  project.configuration.scene.x = 0
  const result = validateProject(project)
  assert.equal(result.valid, false)
  assert.match(result.errors.join('；'), /场景尺寸无效/)
})

test('energy-balance projects validate and retain a custom convergence limit', () => {
  for (const mode of ['eVoxelEB', 'eFacetEB']) {
    const project = createDefaultProject({ mode })
    assert.equal(project.configuration.control.maxUnconvergedFraction, 0.5)
    project.configuration.control.maxUnconvergedFraction = 0.32
    assert.equal(validateProject(project).project.configuration.control.maxUnconvergedFraction, 0.32)
    project.configuration.control.maxUnconvergedFraction = 0.009
    assert.match(validateProject(project).errors.join(' '), /未收敛可疑阈值/)
  }
  for (const limit of [0.01, 0.5, 1]) assert.doesNotThrow(() => validateEnergy({ maxUnconvergedFraction: limit }))
  for (const limit of [-1, 0.009, 1.001, true]) assert.throws(() => validateEnergy({ maxUnconvergedFraction: limit }), /maxUnconvergedFraction/)
})

test('ByteLru.resize never leaves the cache over its byte limit', () => {
  const cache = new ByteLru(100)
  cache.set('a', 'A', 20, [])
  cache.set('b', 'B', 20, [])
  cache.resize('a', 95)
  assert.ok(cache.bytes <= cache.limit)
  assert.equal(cache.entries.has('a'), false)
})

test('result caches split one budget across the server and workers', () => {
  const total = 512 * 1024 * 1024
  assert.deepEqual(resultCacheBudgets(0, {}), { main: total, worker: 0 })
  for (const workers of [2, 8]) {
    const { main, worker } = resultCacheBudgets(workers, {})
    assert.equal(main + worker * workers, total)
    assert.ok(main >= worker && main - worker <= workers)
  }
  assert.deepEqual(resultCacheBudgets(2, { STREAM_STUDIO_RESULT_CACHE_MB: '0' }), { main: 0, worker: 0 })
})

test('a one-shot task without an inline fallback fails if its worker cannot start', async () => {
  await assert.rejects(runTaskOnce({
    task: 'facet-tiff',
    createWorker() { throw new Error('worker could not start') }
  }), /worker could not start/)
})

test('STREAM RT forwards diffuseFraction and rejects Celsius component temperatures', () => {
  const dir = mkdtempSync(join(tmpdir(), 'ssfix-'))
  const raster = join(dir, 'type.tif')
  writeFileSync(raster, 'x')
  const store = createProjectStore({ normalizeHostPath: (value) => value, windowsPath: (value) => value, forcingDirectories: () => [] })
  const scene = {
    overpass: '2019-08-15T02:30:00Z',
    optical: { enabled: true, bands: [{ center: 600, fwhm: 10 }] },
    thermal: { enabled: true, bands: [{ center: 11, fwhm: 1 }] },
    surface: { type: { file: raster }, lai: { value: 2 }, soilMoisture: { file: raster } },
    view: { vza: { value: 0 }, vaa: { value: 0 } },
    temperature: {
      mode: 'rt',
      components: { soilSunlit: { value: 300 }, soilShaded: { value: 295 }, leafSunlit: { value: 305 }, leafShaded: { value: 298 } },
      energy: { diffuseFraction: 0.6 }
    }
  }
  const config = store.buildEngineConfig(scene, { outputDir: dir, dataDir: dir })
  assert.equal(config.temperature.energy.diffuseFraction, 0.6)
  scene.temperature.components.soilSunlit = { value: 25 }
  assert.throws(() => store.buildEngineConfig(scene, { outputDir: dir, dataDir: dir }), /150–400 K/)
})

// 服务端路径限制：任意绝对路径不能通过 /api/results/read。
test('server rejects result reads outside project output/run directories', async () => {
  process.env.STREAM_STUDIO_SERVER_AUTOSTART = '0'
  const module = await import('../server.mjs')
  await new Promise((resolve, reject) => {
    module.server.once('error', reject)
    module.server.listen(0, '127.0.0.1', resolve)
  })
  try {
    const url = `http://127.0.0.1:${module.server.address().port}/api/results/read`
    const response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path: join(tmpdir(), 'not-a-result.txt') })
    })
    assert.equal(response.status, 400)
  } finally {
    await new Promise((resolve) => module.server.close(resolve))
  }
})
