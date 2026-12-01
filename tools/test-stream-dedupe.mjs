// ==========================================================================
// 文件：tools/test-stream-dedupe.mjs
// 功能：校验影像提交去重键：同一输出根 + 同一配置（字段顺序、嵌套顺序无关）得到同一摘要；
//       输出根或任一配置值不同则摘要不同。队列复用本身在 server/stream/index.mjs 中实现。
// 用法：node --test tools/test-stream-dedupe.mjs
// ==========================================================================

import assert from 'node:assert/strict'
import test from 'node:test'
import { submissionKey } from '../server/stream/index.mjs'

const scene = {
  name: 'image01',
  overpass: '2026-01-01T03:00:00Z',
  region: { enabled: true, startRow: 0, endRow: 4, startColumn: 0, endColumn: 4 },
  surface: { type: { file: 'inputs/type.tif', band: 1 }, lai: { value: 2.5 } },
  temperature: { mode: 'eb', components: { soilSunlit: { value: 310 } } }
}

test('同一配置、不同字段顺序得到同一去重键', () => {
  const reordered = {
    temperature: { components: { soilSunlit: { value: 310 } }, mode: 'eb' },
    surface: { lai: { value: 2.5 }, type: { band: 1, file: 'inputs/type.tif' } },
    region: { endColumn: 4, startColumn: 0, endRow: 4, startRow: 0, enabled: true },
    overpass: '2026-01-01T03:00:00Z',
    name: 'image01'
  }
  assert.equal(submissionKey('C:/out', scene), submissionKey('C:/out', reordered))
})

test('任一配置值变化都会改变去重键', () => {
  const changed = structuredClone(scene)
  changed.region.endRow = 2
  assert.notEqual(submissionKey('C:/out', scene), submissionKey('C:/out', changed))
})

test('输出根不同则去重键不同', () => {
  assert.notEqual(submissionKey('C:/out-a', scene), submissionKey('C:/out-b', scene))
})

test('数组顺序有意义（不同顺序视为不同配置）', () => {
  const first = { bands: ['a', 'b'] }
  const second = { bands: ['b', 'a'] }
  assert.notEqual(submissionKey('C:/out', first), submissionKey('C:/out', second))
})
