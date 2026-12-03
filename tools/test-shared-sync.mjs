// ==========================================================================
// 文件：test-shared-sync.mjs
// 功能：三维场景与二维影像之间共用信息同步规则（src/renderer/src/shared-sync.js）的单元测试。
// 运行：node --test tools/test-shared-sync.mjs
// ==========================================================================
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { applySceneShared, applyStreamShared, reconcile, readSceneShared, readStreamShared, describeShared } from '../src/renderer/src/shared-sync.js'
import { createDefaultProject, parseProjectJson } from '../src/renderer/src/project-schema.js'
import { sceneProjectToUnified, parseUnifiedProject, streamProjectToUnified, stringifyUnifiedProject, unifiedToSceneProject, unifiedToStreamScene } from '../src/renderer/src/project-unified.js'
import { createForcingPanel } from '../src/renderer/src/stream/forcing-panel.js'

test('scene project identifiers migrate while keeping the original inputs and solver', () => {
  const raw = createDefaultProject({ mode: 'eFacetRT' })
  raw.format = 'histream-project'
  raw.configuration.meteo.path = 'HiStream 内置气象数据'
  const project = parseProjectJson(JSON.stringify(raw))
  assert.equal(project.format, 'stream-engine-project')
  // Codex 曾用过的过渡名 stream-engine-scene 同样读取并改写为新名。
  assert.equal(parseProjectJson(JSON.stringify({ ...raw, format: 'stream-engine-scene' })).format, 'stream-engine-project')
  assert.equal(project.configuration.meteo.path, 'defined/meteo.txt')
  const unified = sceneProjectToUnified(project)
  const old = { ...unified, schemaVersion: 1, engines: { histream: { ...unified.engines.scene, mode: 'eVoxelRT' } } }
  const written = JSON.parse(stringifyUnifiedProject(parseUnifiedProject(JSON.stringify(old))))
  assert.equal(written.schemaVersion, 2)
  assert.equal(written.engines.scene.mode, 'eVoxelRT')
  assert.equal(written.engines.histream, undefined)
  assert.equal(unifiedToSceneProject(written).mode, 'eVoxelRT')
})

test('the latest forcing preset alone may update the form', async () => {
  const form = { temperature: {} }
  const choices = new Map(['station-csv', 'gldas'].map(id => [id, Promise.withResolvers()]))
  let commits = 0
  const panel = createForcingPanel({ api: { forcingPreset: id => choices.get(id).promise }, getForm: () => form,
    getProject: () => null, markDirty: () => { commits += 1 }, root: { querySelector: () => null } })
  const choose = value => panel.onChange({ target: { dataset: { fmSource: '' }, value } })
  const resolve = async (id, metadata) => {
    choices.get(id).resolve({ metadata })
    await new Promise(done => setImmediate(done))
  }
  choose('station-csv')
  choose('gldas')
  await resolve('gldas', { name: 'GLDAS', form: 'gridded' })
  await resolve('station-csv', { name: 'Stations', form: 'station' })
  assert.equal(panel.currentDocument().name, 'GLDAS')
  assert.equal(form.temperature.forcing.metadata, 'gldas')
  assert.equal(commits, 1)
})

test('switching projects reloads even an identically named forcing metadata file', async () => {
  const old = Promise.withResolvers(), next = Promise.withResolvers()
  let project = { path: 'a/project.json' }
  let form = { temperature: { forcing: { metadata: 'forcing-metadata.json' } } }
  const panel = createForcingPanel({ api: { readForcingMetadata: ({ projectPath }) => projectPath.startsWith('a/') ? old.promise : next.promise },
    getForm: () => form, getProject: () => project, markDirty: () => assert.fail('read should not persist'), root: { querySelector: () => null } })
  panel.afterRender()
  project = { path: 'b/project.json' }
  form = structuredClone(form)
  panel.afterRender()
  next.resolve({ exists: true, metadata: { name: 'B', form: 'gridded' } })
  await new Promise(done => setImmediate(done))
  old.resolve({ exists: true, metadata: { name: 'A', form: 'station' } })
  await new Promise(done => setImmediate(done))
  assert.equal(panel.currentDocument().name, 'B')
  assert.equal(panel.isStation(), false)
})

test('unified projects preserve deliberate DEM clears and invalidate stale metadata when the selected DEM changes', () => {
  const scene = createDefaultProject()
  Object.assign(scene.configuration.scene, { demFile: 'old.tif', demInfo: { minimum: 10 } })
  const prior = sceneProjectToUnified(scene)
  const reopened = unifiedToSceneProject(prior)
  Object.assign(reopened.configuration.scene, { demFile: '', demInfo: null })
  const withoutDem = sceneProjectToUnified(reopened, prior)
  assert.equal(withoutDem.shared.location.dem.file, '')
  assert.equal(withoutDem.shared.location.demInfo, null)
  const pixels = unifiedToStreamScene(prior)
  pixels.surface.dem = null
  const withoutPixelDem = streamProjectToUnified(pixels, prior)
  assert.equal(withoutPixelDem.shared.location.dem.file, '')
  assert.equal(withoutPixelDem.shared.location.demInfo, null)
  delete pixels.surface.dem
  const unspecified = streamProjectToUnified(pixels, prior)
  assert.equal(unspecified.shared.location.dem.file, 'old.tif')
  assert.equal(unspecified.shared.location.demInfo.minimum, 10)
  pixels.surface.dem = { file: 'old.tif', band: 2 }
  assert.equal(streamProjectToUnified(pixels, prior).shared.location.demInfo, null)
})

// 统一工程的 STREAM 转换以前会丢掉 inversion / assimilation（文档标为“一旦接通就是 P0”）。
test('unified project keeps the STREAM retrieval and assimilation settings in a round trip', () => {
  const scene = {
    name: 'image01', overpass: '2019-08-15T02:30:00Z', displayTimezone: 8,
    surface: { type: { file: 'type.tif' } },
    inversion: { target: 'lsct', observations: [{ kind: 'lst', value: { file: 'a.tif' } }], window: 5 },
    assimilation: { mode: 'assimilate', joint: false, observation: 'lst', data: 'obs.tif', optical: '', views: [] }
  }
  const unified = streamProjectToUnified(scene)
  assert.equal(unified.engines.stream.inversion.target, 'lsct')
  assert.equal(unified.engines.stream.assimilation.data, 'obs.tif')
  const back = unifiedToStreamScene(unified)
  assert.equal(back.inversion.window, 5)
  assert.equal(back.assimilation.observation, 'lst')
  // a scene without them does not grow empty sections
  assert.equal('inversion' in streamProjectToUnified({ name: 'x' }).engines.stream, false)
})

const sceneConfig = () => ({ meteo: { latitude: 40, longitude: 116, timezone: 8, year: 2019 }, sensor: { vza: 0, vaa: 0 } })
const form = (extra = {}) => ({
  displayTimezone: 8,
  surface: { latitude: { mode: 'value', file: '', value: '', band: '' }, longitude: { mode: 'value', file: '', value: '', band: '' } },
  view: { vza: { mode: 'value', file: '', value: 0, band: '' }, vaa: { mode: 'value', file: '', value: 0, band: '' } },
  ...extra
})

test('read: both sides expose the same five shared fields; raster-file fields and empty constants are skipped', () => {
  assert.deepEqual(readSceneShared(sceneConfig()), { latitude: 40, longitude: 116, timezone: 8, vza: 0, vaa: 0 })
  assert.deepEqual(readStreamShared(form()), { timezone: 8, vza: 0, vaa: 0 })  // latitude/longitude are empty (georef) -> not shared
  const withRaster = form({ view: { vza: { mode: 'file', file: 'vza.tif', value: '' }, vaa: { mode: 'value', value: '30' } } })
  assert.deepEqual(readStreamShared(withRaster), { timezone: 8, vaa: 30 })
  assert.deepEqual(readSceneShared(null), {})
})

test('reconcile: only fields changed since the last sync are pushed; the other side keeps its own values', () => {
  const snapshot = { latitude: 40, longitude: 116, timezone: 8, vza: 0, vaa: 0 }
  const from = { latitude: 31.2, longitude: 116, timezone: 8, vza: 0, vaa: 0 }
  const to = { timezone: 0, vza: 25, vaa: 90 }  // the 2D side was set up on its own
  assert.deepEqual(reconcile(from, snapshot, to), { latitude: 31.2 })  // timezone/vza/vaa of the 2D side are NOT overwritten by 3D defaults
})

test('reconcile: nothing is pushed when nothing changed, or when the other side already has the value', () => {
  const snapshot = { latitude: 40, timezone: 8 }
  assert.deepEqual(reconcile({ latitude: 40, timezone: 8 }, snapshot, { latitude: 10 }), {})
  assert.deepEqual(reconcile({ latitude: 41, timezone: 8 }, snapshot, { latitude: 41 }), {})
  assert.deepEqual(reconcile({ latitude: 41.0000000001 }, { latitude: 41 }, {}), {})  // float noise is not a change
})

test('reconcile: a missing snapshot key counts as changed (first value ever seen)', () => {
  assert.deepEqual(reconcile({ timezone: 9 }, {}, { timezone: 8 }), { timezone: 9 })
  assert.deepEqual(reconcile({ timezone: 9 }, undefined, {}), { timezone: 9 })
})

test('apply to the 3D config writes meteo/sensor fields and reports what it wrote', () => {
  const config = sceneConfig()
  const applied = applySceneShared(config, { latitude: 30, timezone: 9, vza: 20 })
  assert.deepEqual(applied.sort(), ['latitude', 'timezone', 'vza'])
  assert.equal(config.meteo.latitude, 30)
  assert.equal(config.meteo.timezone, 9)
  assert.equal(config.sensor.vza, 20)
  assert.equal(config.meteo.longitude, 116)  // untouched
})

test('apply to the 2D form writes constants but never overwrites a raster-file field', () => {
  const target = form({ view: { vza: { mode: 'file', file: 'vza.tif', value: '', band: '' }, vaa: { mode: 'value', value: 0, file: '', band: '' } } })
  const applied = applyStreamShared(target, { latitude: 35, longitude: 110, timezone: 9, vza: 20, vaa: 45 })
  assert.deepEqual(applied.sort(), ['latitude', 'longitude', 'timezone', 'vaa'])  // vza skipped: it points to a raster
  assert.equal(target.view.vza.file, 'vza.tif')
  assert.equal(target.view.vza.mode, 'file')
  assert.equal(target.view.vaa.value, 45)
  assert.equal(target.surface.latitude.value, 35)
  assert.equal(target.displayTimezone, 9)
})

test('round trip 3D -> 2D -> 3D: an edit made in 2D reaches 3D, an untouched 3D value does not bounce back', () => {
  const config = sceneConfig()
  const target = form()
  let snapshot3d = readSceneShared(config)
  let snapshot2d = readStreamShared(target)
  // edit in 3D, switch to 2D
  config.meteo.timezone = 9
  let patch = reconcile(readSceneShared(config), snapshot3d, readStreamShared(target))
  assert.deepEqual(patch, { timezone: 9 })
  applyStreamShared(target, patch)
  snapshot3d = readSceneShared(config); snapshot2d = readStreamShared(target)
  // edit in 2D (observation zenith), switch back to 3D
  target.view.vza.value = 35
  patch = reconcile(readStreamShared(target), snapshot2d, readSceneShared(config))
  assert.deepEqual(patch, { vza: 35 })
  applySceneShared(config, patch)
  assert.equal(config.sensor.vza, 35)
  assert.equal(config.meteo.timezone, 9)
  assert.equal(describeShared(['timezone', 'vza']), '时区、观测天顶角')
})
