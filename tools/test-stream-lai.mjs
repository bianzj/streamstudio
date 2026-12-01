import assert from 'node:assert/strict'
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, test } from 'node:test'
import { createProjectStore, mapStreamScenePaths } from '../server/stream/config.mjs'

const folder = mkdtempSync(join(tmpdir(), 'stream-lai-'))
after(() => rmSync(folder, { recursive: true }))
const file = join(folder, 'input.tif')
writeFileSync(file, '')
const store = createProjectStore({ normalizeHostPath: value => value, windowsPath: value => value })
const inversion = { target: 'lai', reflectance: file, laiMask: { file } }
const parameters = {
  overpass: '2020-06-01T03:00:00Z', surface: { type: { file } },
  view: { vza: { value: 10 }, vaa: { value: 100 } },
  optical: { bands: [{ name: 'red', center: 665, fwhm: 10 }, { name: 'NIR', center: 865, fwhm: 10 }] },
  temperature: { mode: 'eb' }, thermal: { enabled: true }, inversion
}
const compile = value => store.buildEngineConfig(value, { dataDir: folder, outputDir: folder })

test('optical LAI uses a single reflectance stack and no input LAI or thermal background', () => {
  const config = compile(parameters)
  assert.deepEqual(config.inversion, inversion)
  assert.equal(config.temperature.mode, 'rt')
  assert.equal(config.optical.enabled, true)
  assert.equal(config.thermal.enabled, false)
  assert.equal(config.surface.lai, undefined)
  assert.throws(() => compile({ ...parameters, optical: { bands: parameters.optical.bands.slice(0, 1) } }), /两个光学波段/)
  assert.throws(() => compile({ ...parameters, inversion: { target: 'lai' } }), /反射率/)
  const project = { inversion: structuredClone(inversion) }
  mapStreamScenePaths(project, value => 'mapped/' + value)
  assert.equal(project.inversion.reflectance, 'mapped/' + file)
  assert.equal(project.inversion.laiMask.file, 'mapped/' + file)
})

test('main menu orders LST then LAI and the workspace keeps analysis settings in the left column (no extra window)', () => {
  const html = readFileSync(new URL('../src/renderer/index.html', import.meta.url), 'utf8')
  assert.match(html, /data-stream-command="lst-inversion"[^\n]*\n\s*<button[^>]*data-stream-command="lai-inversion"><span>叶面积指数反演<\/span>/)
  const workspace = readFileSync(new URL('../src/renderer/src/stream/workspace.js', import.meta.url), 'utf8')
  // 2026-12-01: retrieval / assimilation settings are groups of the left column, not a dialog or a separate window.
  assert.doesNotMatch(workspace, /<dialog/)
  assert.doesNotMatch(workspace, /showModal\(\)|\.show\(\)/)
  assert.match(workspace, /<div class="sw-group-label"><span>\$\{escapeHtml\(retrievalTitle\(\)\)\}<\/span><small>反演设置<\/small><\/div>/)
})

test('Cab uses the optical stack with prescribed LAI and the existing PROSPECT path', () => {
  const source = { ...parameters, inversion: { ...inversion, target: 'cab' } }
  assert.throws(() => compile(source), /LAI/)
  const config = compile({ ...source, surface: { ...source.surface, lai: { value: 2 } } })
  assert.equal(config.inversion.target, 'cab')
  assert.deepEqual(config.surface.lai, { value: 2 })
  assert.equal(config.temperature.mode, 'rt')
  assert.equal(config.optical.enabled, true)
  assert.equal(config.thermal.enabled, false)
})

test('the next retrieval choices are leaf chlorophyll and component temperature', () => {
  const html = readFileSync(new URL('../src/renderer/index.html', import.meta.url), 'utf8')
  assert.match(html, /data-stream-command="lai-inversion"[^\n]*\n\s*<button[^>]*data-stream-command="cab-inversion"><span>叶绿素反演<\/span>[^\n]*\n\s*<button[^>]*data-stream-command="lsct-inversion"><span>地表组分温度反演<\/span>/)
})
