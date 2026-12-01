// ==========================================================================
// 文件：test-server-fixes-20261125.mjs
// 功能：server.mjs 的回归测试（node:test，不需要原生引擎或浏览器）。
// 主要模块：
//   1. enviMetadata：`key={...}`（`=` 后无空白且值以 { 开头）也能解析，其余写法的结果与旧正则一致
//   2. convertEnviToTiff：头文件写成 `band names={a,b}` 时波段名进入 TIFF，转换成功后 Voxel 模式删除 ENVI 原文件
//   3. 输出文件名的时间/角度标记：outputTimeToken 与旧实现逐值一致（随机抽样），典型值固定
//   4. /api/project/import-dem：超过 64MB（含 base64 预检）统一报“超过 64MB”，正常 ASC 可导入
//   5. /api/defaults、/api/stream/status 和 USD 导入使用同一个引擎
// 运行：node --test tools/test-server-fixes-20261125.mjs
// 说明：server.mjs 以 STREAM_STUDIO_SERVER_AUTOSTART=0 导入，HTTP 用例临时监听 127.0.0.1:0。
// ==========================================================================

import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { createDefaultProject, stringifyProject } from '../src/renderer/src/project-schema.js'

const root = mkdtempSync(join(tmpdir(), 'server-fixes-'))
const engineDir = join(root, 'engine')
const engine = join(engineDir, 'stream-engine.exe')
mkdirSync(engineDir)
copyFileSync(process.execPath, engine)
process.env.STREAM_STUDIO_SERVER_AUTOSTART = '0'
process.env.STREAM_STUDIO_DATA_ROOT = join(root, 'data')
process.env.STREAM_STUDIO_RESOURCE_ROOT = root
const serverModule = await import(new URL('../server.mjs', import.meta.url))
const { server, stopEngines, convertEnviToTiff, enviMetadata, outputAngleToken, outputTimeToken, outputTiffName } = serverModule
let base
before(async () => {
  await new Promise((done) => server.listen(0, '127.0.0.1', done))
  base = `http://127.0.0.1:${server.address().port}`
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

// 模块 1：ENVI 头解析。
test('enviMetadata parses key={...} as well as key = {...}', () => {
  const header = [
    'ENVI',
    'description = {',
    ' File Imported into ENVI.} ',
    'samples = 4',
    'lines   = 3',
    'bands={2}',
    'band names={alpha,beta}',
    'Data Type = 4',
    'wavelength = { 400, 500 }',
    'interleave=bsq',
    ''
  ].join('\r\n')
  const meta = enviMetadata(header)
  assert.equal(meta.samples, '4')
  assert.equal(meta.lines, '3')
  assert.equal(meta.bands, '{2}')
  assert.equal(meta['band names'], '{alpha,beta}')
  assert.equal(meta['data type'], '4')
  assert.equal(meta.wavelength, '{ 400, 500 }')
  assert.equal(meta.interleave, 'bsq')
  // 多行花括号块只取 = 所在行（旧行为），续行不含 = 因而被忽略。
  assert.equal(meta.description, '{')
})

// 模块 2：ENVI → TIFF 转换（Voxel 模式转换后删除原文件）。
test('convertEnviToTiff reads band names written without spaces and removes the ENVI pair for voxel modes', () => {
  const directory = join(root, 'envi')
  mkdirSync(directory, { recursive: true })
  const stem = 'SZA=30.00_SAA=120.00_VZA=0.00_VAA=0.00'
  const header = join(directory, `${stem}.hdr`)
  const image = join(directory, `${stem}.img`)
  writeFileSync(header, ['ENVI', 'samples = 2', 'lines = 2', 'bands = 2', 'header offset = 0', 'data type = 4',
    'interleave = bsq', 'byte order = 0', 'band names={alpha,beta}', ''].join('\n'))
  writeFileSync(image, Buffer.from(new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]).buffer))
  const tiff = convertEnviToTiff(header, 'eVoxelRT')
  assert.equal(tiff, join(directory, `${stem}_v.tif`))
  assert.ok(readFileSync(tiff).includes('HiStream image bands: {alpha, beta}'))
  assert.equal(existsSync(header), false)
  assert.equal(existsSync(image), false)
})

// 模块 3：文件名标记。reference* 是修复前 server.mjs 的实现，用来逐值比对。
function referenceTimeToken(julianTime) {
  const value = Number(julianTime)
  if (!Number.isFinite(value)) return ''
  let day = Math.floor(value)
  let minutes = Math.round((value - day) * 1440)
  if (minutes >= 1440) { day += Math.floor(minutes / 1440); minutes %= 1440 }
  if (minutes < 0) minutes = 0
  const hour = String(Math.floor(minutes / 60)).padStart(2, '0')
  const minute = String(minutes % 60).padStart(2, '0')
  return 'DOY' + day + '_' + hour + '-' + minute
}
function referenceAngleToken(value) {
  const number = Number(value)
  return Number.isFinite(number) ? number.toFixed(2) : '0.00'
}

test('output time/angle tokens keep the previous naming', () => {
  assert.equal(outputTimeToken(195.5), 'DOY195_12-00')
  assert.equal(outputTimeToken(195.9999999), 'DOY196_00-00')
  assert.equal(outputTimeToken(Number.NaN), '')
  assert.equal(outputAngleToken('x'), '0.00')
  assert.equal(outputAngleToken(12.345), (12.345).toFixed(2))
  let seed = 12345
  const random = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648
  for (let index = 0; index < 5000; index += 1) {
    const julian = Math.floor(random() * 366) + random()
    assert.equal(outputTimeToken(julian), referenceTimeToken(julian), String(julian))
    const angle = (random() - 0.5) * 720
    assert.equal(outputAngleToken(angle), referenceAngleToken(angle), String(angle))
  }
  assert.equal(outputTiffName('eVoxelEB', { julianTime: 195.5, vza: '0.00', vaa: '0.00' }), 'T=DOY195_12-00_VZA=0.00_VAA=0.00_v.tif')
  assert.equal(outputTiffName('eFacetRT', { sza: 30, saa: 120, vza: 10, vaa: 20 }), 'SZA=30.00_SAA=120.00_VZA=10.00_VAA=20.00_f.tif')
})

// 模块 4：DEM 导入大小限制。
test('import-dem rejects oversize payloads with one consistent 64MB message', async () => {
  const created = await post('/api/project/create', { directory: join(root, 'projects'), name: 'dem', mode: 'eVoxelRT' })
  assert.equal(created.status, 201, JSON.stringify(created.data))
  const projectPath = created.data.projectPath
  // 64 MiB 解码后恰为上限；多一个字符的 base64（> 上限推出的字符数）在解码前就被拒绝。
  const limitChars = Math.ceil(64 * 1024 * 1024 / 3) * 4
  const tooLong = await post('/api/project/import-dem', { projectPath, name: 'big.asc', contentBase64: 'A'.repeat(limitChars + 1) })
  assert.equal(tooLong.status, 400)
  assert.match(tooLong.data.error, /超过 64MB/)
  const tooBig = await post('/api/project/import-dem', { projectPath, name: 'big.asc', contentBase64: 'A'.repeat(limitChars) })
  assert.equal(tooBig.status, 400)
  assert.match(tooBig.data.error, /超过 64MB/)
  const asc = ['ncols 3', 'nrows 3', 'xllcorner 0', 'yllcorner 0', 'cellsize 10', 'NODATA_value -9999',
    '1 2 3', '4 5 6', '7 8 9', ''].join('\n')
  const ok = await post('/api/project/import-dem', { projectPath, name: 'small.asc', contentBase64: Buffer.from(asc).toString('base64') })
  assert.equal(ok.status, 201, JSON.stringify(ok.data))
  assert.equal(ok.data.relativePath, 'terrain/small.asc')
})

test('3D and pixel APIs report the same packaged engine', async () => {
  const defaults = await (await fetch(base + '/api/defaults')).json()
  const streamStatus = await (await fetch(base + '/api/stream/status')).json()
  assert.equal(defaults.executable, engine)
  assert.equal(defaults.executableExists, true)
  assert.equal(defaults.radiosityExecutable, engine)
  assert.equal(defaults.radiosityExecutableExists, true)
  assert.equal(defaults.streamExecutable, engine)
  assert.equal(streamStatus.executable, engine)
  assert.equal(streamStatus.executableExists, true)
})

test('the 3D workspace uses the selected project JSON and keeps project.json as the directory default', async () => {
  const directory = join(root, 'canonical-entry')
  mkdirSync(directory)
  const canonical = join(directory, 'project.json')
  const variant = join(directory, 'project-maize1.json')
  const mode = 'eVoxelEB'
  const mainSource = stringifyProject(createDefaultProject({ name: 'Main project', mode }))
  const maize = createDefaultProject({ name: 'Maize 1', mode })
  Object.assign(maize.configuration.meteo, { start: 2, end: 5 })
  maize.configuration.outDir = join(directory, 'maize-output')
  const variantSource = stringifyProject(maize)
  writeFileSync(canonical, mainSource)
  writeFileSync(variant, variantSource)
  writeFileSync(join(directory, 'project.usd'), '#usda 1.0\n# Main project\n')

  for (const path of [directory, canonical]) {
    const opened = await post('/api/project/open', { path })
    assert.equal(opened.status, 200, JSON.stringify(opened.data))
    assert.equal(opened.data.projectPath, canonical)
    assert.equal(opened.data.project.name, 'Main project')
  }
  const opened = await post('/api/project/open', { path: variant })
  assert.equal(opened.status, 200, JSON.stringify(opened.data))
  assert.equal(opened.data.projectPath, variant)
  assert.equal(opened.data.project.name, 'Maize 1')
  assert.equal(readFileSync(join(directory, `project-maize1.v${maize.schemaVersion}.json`), 'utf8'), variantSource)

  const preflight = await post('/api/run/preflight', { inputPath: variant, mode })
  assert.equal(preflight.status, 200, JSON.stringify(preflight.data))
  assert.equal(preflight.data.nodes, 3)

  const saved = await post('/api/project/save', {
    path: variant, project: { ...opened.data.project, name: 'Updated maize' }
  })
  assert.equal(saved.status, 200, JSON.stringify(saved.data))
  assert.equal(saved.data.projectPath, variant)
  assert.equal(JSON.parse(readFileSync(variant, 'utf8')).name, 'Updated maize')
  assert.equal(readFileSync(canonical, 'utf8'), mainSource)
  assert.equal(readFileSync(join(directory, 'project.usd'), 'utf8'), '#usda 1.0\n# Main project\n')
  assert.equal(saved.data.usd?.path, join(directory, 'project-maize1.usd'), JSON.stringify(saved.data.usd))
  const reopened = await post('/api/project/open', { path: saved.data.usd.path })
  assert.equal(reopened.status, 200, JSON.stringify(reopened.data))
  assert.equal(reopened.data.projectPath, variant)
  assert.equal(reopened.data.project.name, 'Updated maize')

  const report = join(directory, 'summary.json')
  writeFileSync(report, '{"status":"completed"}')
  assert.equal((await post('/api/project/open', { path: report })).status, 400)
})

test('external USD is imported through the packaged engine usd read command', async () => {
  const sceneDir = join(root, 'external-scene')
  mkdirSync(sceneDir)
  const source = join(sceneDir, 'scene.usda')
  writeFileSync(source, '#usda 1.0\n')
  // The copied Node executable dispatches the extensionless script from its working directory.
  writeFileSync(join(engineDir, 'usd'), String.raw`
const { mkdirSync, readFileSync, writeFileSync } = require('node:fs')
const { join } = require('node:path')
const [command, input, output] = process.argv.slice(2)
if (command !== 'read' || readFileSync(input, 'utf8') !== '#usda 1.0\n') process.exit(64)
mkdirSync(output, { recursive: true })
const objFile = join(output, 'mesh.obj')
writeFileSync(objFile, 'v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
const manifest = join(output, 'usd-import.json')
writeFileSync(manifest, JSON.stringify({
  geometries: [{ id: 'mesh', name: 'mesh', objFile, meshes: [] }],
  placements: [{ geometry: 'mesh', north: 1, east: 2, y: 3, scale: 1, rotation: 0 }]
}))
console.log('HISTREAM_USD\t' + manifest)
`)
  const opened = await post('/api/project/open', { path: source, mode: 'eVoxelRT' })
  assert.equal(opened.status, 200, JSON.stringify(opened.data))
  assert.equal(opened.data.usdSource, source)
  assert.equal(opened.data.usdImport.objects, 1)
  assert.equal(opened.data.usdImport.instances, 1)
})
