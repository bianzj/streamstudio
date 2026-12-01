import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, test } from 'node:test'
import { createProjectStore, mapStreamScenePaths } from '../server/stream/config.mjs'
import { pixelHistoryConfig } from '../server/run-history.mjs'

const root = mkdtempSync(join(tmpdir(), 'stream-split-window-'))
after(() => rmSync(root, { recursive: true }))
const raster = join(root, 'thermal.tif')
const coefficients = join(root, 'coefficients.json')
for (const path of [raster, coefficients]) writeFileSync(path, '')
const store = createProjectStore({ normalizeHostPath: path => path, windowsPath: path => path })
const inversion = {
  target: 'split-window', coefficients,
  btShort: { file: raster, band: 1 }, btLong: { file: raster, band: 2 },
  emissivityShort: { file: raster, band: 3 }, emissivityLong: { file: raster, band: 4 },
  waterVapour: { value: 2.7 }, vza: { value: 54 }, mask: { file: raster, band: 5 }
}
const compile = scene => store.buildEngineConfig({ overpass: '2017-05-17T11:17:13Z', ...scene }, { dataDir: root, outputDir: root })

test('split-window uses its own observation grid and needs no simulation or background', () => {
  const result = compile({ inversion, temperature: { mode: 'eb' }, optical: { enabled: true } })
  assert.deepEqual(result.inversion, inversion)
  assert.equal(result.temperature.mode, 'rt')
  assert.equal(result.optical?.enabled ?? false, false)
  const history = pixelHistoryConfig(result)
  assert.equal(history.config.method, 'split-window')
  assert.equal(history.observationFrame, null)
})

test('split-window forwards TiRT inputs and rejects incomplete or contradictory emissivity settings', () => {
  const tirt = { lai: { value: 2 }, soilShort: { value: .96 }, soilLong: { value: .97 },
    leafShort: { value: .98 }, leafLong: { value: .98 },
    sza: { value: 30 }, saa: { value: 135 }, vaa: { value: 250 } }
  const { emissivityShort, emissivityLong, ...observation } = inversion
  assert.deepEqual(compile({ inversion: { ...observation, tirt } }).inversion.tirt, tirt)
  assert.throws(() => compile({ inversion: { ...observation, tirt: { ...tirt, lai: {} } } }), /LAI/)
  assert.throws(() => compile({ inversion: { ...inversion, tirt } }), /发射率/)
  assert.throws(() => compile({ inversion: { ...inversion, emissivityShort: {} } }), /发射率/)
})

test('project save and load rewrite all split-window input paths', () => {
  const scene = { inversion: { ...structuredClone(inversion), tirt: { lai: { file: 'lai' } } } }
  mapStreamScenePaths(scene, path => 'mapped/' + path)
  for (const key of ['btShort', 'btLong', 'emissivityShort', 'emissivityLong', 'mask'])
    assert.equal(scene.inversion[key].file, 'mapped/' + raster)
  assert.equal(scene.inversion.coefficients, 'mapped/' + coefficients)
  assert.equal(scene.inversion.tirt.lai.file, 'mapped/lai')
})

test('the STREAM toolbar exposes retrieval and assimilation as separate actions', () => {
  const shell = readFileSync(new URL('../src/renderer/index.html', import.meta.url), 'utf8')
  assert.match(shell, />反演<\/button>\s*<div[^>]*>\s*<button[^>]*data-stream-command="lst-inversion"[^>]*><span>地表温度反演<\/span>/)
  assert.match(shell, />同化<\/button>\s*<div[^>]*>\s*<button[^>]*data-stream-command="assimilate"/)
})
