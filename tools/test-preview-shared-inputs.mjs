// ==========================================================================
// 文件：test-preview-shared-inputs.mjs
// 功能：打开仓库内测试工程时，三维预览读取共享输入库（tests/inputs）的回归测试。
// 背景：tests/ 布局（2026-11-27 起）让 001–004 的工程用 ../inputs/<哈希>/… 引用共享 OBJ、位置文件和纹理，
//   运行时 SHARED_ASSET_ROOTS 已把 tests/inputs 当共享只读库，但预览接口
//   /api/project/read 与 /api/project/image 的白名单只有“当前工程 + assets”，
//   结果打开工程后预览被全部拒绝（“只能读取当前工程或 Stream Studio assets 目录中的资源”）。
// 覆盖：
//   1. 共享库内的 OBJ / 位置文件 / 图像可以预览（相对工程目录的 ../inputs/…）
//   2. 边界不放宽：工程目录与共享库之外的文件、tests 下其他目录、
//      经 ../ 或指向库外的 junction 逃逸的文件仍被拒绝
// 运行：node --test tools/test-preview-shared-inputs.mjs
// 说明：server.mjs 以 STREAM_STUDIO_SERVER_AUTOSTART=0 导入，HTTP 用例临时监听 127.0.0.1:0。
// ==========================================================================

import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

const root = mkdtempSync(join(tmpdir(), 'preview-shared-'))
process.env.STREAM_STUDIO_SERVER_AUTOSTART = '0'
process.env.STREAM_STUDIO_DATA_ROOT = join(root, 'data')
process.env.STREAM_STUDIO_RESOURCE_ROOT = root
process.env.STREAM_STUDIO_TASK_WORKERS = '0'
const { server, stopEngines } = await import(new URL('../server.mjs', import.meta.url))

const OBJ = 'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n'
const outside = join(root, 'outside')
const shared = join(root, 'tests', 'inputs', 'abc123')
const otherCase = join(root, 'tests', '002-other')
let base
let projectPath

before(async () => {
  mkdirSync(outside, { recursive: true })
  mkdirSync(shared, { recursive: true })
  mkdirSync(otherCase, { recursive: true })
  writeFileSync(join(outside, 'secret.obj'), OBJ)
  writeFileSync(join(shared, 'shape.obj'), OBJ)
  writeFileSync(join(shared, 'position-0.txt'), '0 0 0 1 0\n')
  writeFileSync(join(shared, 'tex_variance.jpg'), Buffer.from([0xff, 0xd8, 0xff, 0xd9]))
  writeFileSync(join(otherCase, 'private.obj'), OBJ)
  await new Promise((done) => server.listen(0, '127.0.0.1', done))
  base = `http://127.0.0.1:${server.address().port}`
  const created = await post('/api/project/create', { directory: join(root, 'tests'), name: '001-demo', mode: 'eVoxelRT' })
  assert.equal(created.status, 201, JSON.stringify(created.data))
  projectPath = created.data.projectPath
  const opened = await post('/api/project/open', { path: projectPath })
  assert.equal(opened.status, 200, JSON.stringify(opened.data))
})
after(() => {
  stopEngines()
  server.close()
  server.closeAllConnections?.()
  rmSync(root, { recursive: true, force: true })
})

async function post(path, payload) {
  const response = await fetch(base + path, { method: 'POST', headers: { 'content-type': 'application/json', origin: base }, body: JSON.stringify(payload) })
  return { status: response.status, data: await response.json() }
}
const read = (path) => post('/api/project/read', { path })
const image = async (path) => {
  const response = await fetch(`${base}/api/project/image?path=${encodeURIComponent(path)}`)
  return { status: response.status, bytes: Buffer.from(await response.arrayBuffer()) }
}

test('preview reads OBJ and position files from the shared tests/inputs library through ../inputs', async () => {
  const obj = await read('../inputs/abc123/shape.obj')
  assert.equal(obj.status, 200, JSON.stringify(obj.data))
  assert.equal(obj.data.content, OBJ)
  const positions = await read('../inputs/abc123/position-0.txt')
  assert.equal(positions.status, 200, JSON.stringify(positions.data))
  assert.equal(positions.data.content, '0 0 0 1 0\n')
})

test('texture preview reads images from the shared tests/inputs library', async () => {
  const result = await image('../inputs/abc123/tex_variance.jpg')
  assert.equal(result.status, 200, result.bytes.toString())
  assert.deepEqual([...result.bytes], [0xff, 0xd8, 0xff, 0xd9])
})

test('the whitelist is not widened beyond the project, assets and tests/inputs', async () => {
  // 工程目录与共享库之外
  assert.equal((await read('../../outside/secret.obj')).status, 400)
  assert.equal((await read(join(outside, 'secret.obj'))).status, 400)
  // 从共享库内用 .. 逃出
  assert.equal((await read('../inputs/abc123/../../../outside/secret.obj')).status, 400)
  // tests 下其他目录不属于共享输入库
  const sibling = await read('../002-other/private.obj')
  assert.equal(sibling.status, 400)
  assert.match(sibling.data.error, /只能读取当前工程/)
  assert.equal((await image('../../outside/secret.obj')).status, 400)
})

test('a junction inside tests/inputs that points outside the library is still rejected', async (t) => {
  try { symlinkSync(outside, join(shared, 'escape'), 'junction') }
  catch (error) { return t.skip(`cannot create junction/symlink: ${error.code || error.message}`) }
  const result = await read('../inputs/abc123/escape/secret.obj')
  assert.equal(result.status, 400, JSON.stringify(result.data))
  assert.match(result.data.error, /只能读取当前工程/)
})
