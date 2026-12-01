import assert from 'node:assert/strict'
import test from 'node:test'
import { comparableRunProducts, sameRunHistoryProject } from '../src/renderer/src/run-history.js'

test('a run history response belongs only to the same named project and workspace', () => {
  const current = { workspace: 'scene', projectPath: 'C:\\study\\project.json', outputRoot: 'C:\\results' }
  assert(sameRunHistoryProject(current, { ...current }))
  assert(!sameRunHistoryProject(current, { ...current, projectPath: 'C:\\study\\project-maize1.json' }))
  assert(!sameRunHistoryProject(current, { ...current, workspace: 'pixel' }))
  assert(!sameRunHistoryProject(current, { ...current, outputRoot: 'C:\\other-results' }))
  assert(!sameRunHistoryProject({}, {}))
})

const brightness = {
  key: 'brightness', label: 'Brightness temperature', filePath: 'a.tif',
  unit: 'K', observationKey: 'UTC/grid/view/spectral-response', bands: ['10.9 μm']
}
const first = { outputDir: 'run-a', mode: 'pixeleb', products: [brightness] }

test('comparison requires distinct runs and declared matching product semantics', () => {
  const secondProduct = { ...brightness, filePath: 'b.tif' }
  const second = { outputDir: 'run-b', mode: 'pixeleb', products: [secondProduct] }
  assert.deepEqual(comparableRunProducts(first, second), [{ first: brightness, second: secondProduct }])
  assert.deepEqual(comparableRunProducts(first, first), [])
  assert.deepEqual(comparableRunProducts(first, { ...second, mode: 'pixelrt' }), [])
  for (const change of [{ unit: '°C' }, { observationKey: 'different-view' }, { observationKey: '' }, { bands: ['12 μm'] }]) {
    assert.deepEqual(comparableRunProducts(first, { ...second, products: [{ ...secondProduct, ...change }] }), [])
  }
})
