import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, symlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createHash } from 'node:crypto'
import { createDefaultProject } from '../src/renderer/src/project-schema.js'
import { pixelHistoryConfig, sceneHistoryConfig } from '../server/run-history.mjs'
import { fakeEngine, makeService, waitFor } from './stream-server-test-helpers.mjs'

const repo = dirname(dirname(fileURLToPath(import.meta.url)))
const root = mkdtempSync(join(tmpdir(), 'studio-project-history-'))
const shared = join(root, 'shared')
const json = (p, value) => writeFileSync(p, JSON.stringify(value))
const source = path => ({ path, sha256: createHash('sha256').update(readFileSync(path)).digest('hex') })
process.env.STREAM_STUDIO_SERVER_AUTOSTART = '0'
process.env.STREAM_STUDIO_DATA_ROOT = join(root, 'data')
const { server, stopEngines, convertEnviToTiff } = await import('../server.mjs')
let base
before(async () => {
  await new Promise(done => server.listen(0, '127.0.0.1', done))
  base = 'http://127.0.0.1:' + server.address().port
})
after(async () => {
  stopEngines()
  server.closeAllConnections?.()
  await new Promise(done => server.close(done))
  rmSync(root, { recursive: true, force: true })
})
async function post(path, value) {
  const r = await fetch(base + path, { method:'POST', headers:{'content-type':'application/json', origin:base}, body:JSON.stringify(value) })
  return { status:r.status, data:await r.json() }
}
function run(dir, manifest) {
  mkdirSync(dir, { recursive:true })
  json(join(dir, 'run-manifest.json'), { runId:dir.split(/[\\/]/).pop(), outputDir:dir, status:'completed', ...manifest })
  return dir
}

test('shared root filters by the selected file, manifest kind and directory identity; unbound or linked runs stay out', async () => {
  const a = join(root, 'renamed-scene.json'), b = join(root, 'other.json')
  const project = createDefaultProject()
  project.configuration.outDir = shared
  json(a, project)
  json(b, project) // byte-identical projects still have distinct owners
  const p = join(shared, 'runs')
  const old = { kind:'histream-run', mode:'eFacetEB', sourceInput:source(a), startedAt:'2026-01-01',
    completed:{ nodes:[{ node:3, totalUnits:20, failedUnits:1, convergenceStatus:'warning' }] } }
  run(join(p, 'old'), {...old, outputDir:undefined})
  run(join(p, 'current'), {...old, startedAt:'2026-02-01', mode:'eVoxelRT'})
  run(join(p, 'foreign'), {...old, sourceInput:source(b)})
  run(join(p, 'missing'), {...old, sourceInput:null})
  run(join(p, 'moved'), {...old, outputDir:join(p, 'old')})
  run(join(p, 'pixel'), {...old, kind:'stream-image-run'})
  run(join(p, 'ambiguous'), {...old, projectPath:b})
  symlinkSync(join(p, 'old'), join(p, 'linked'), 'junction')
  const body = {workspace:'scene', projectPath:a, outputRoot:shared}
  const r = await post('/api/project/runs', body)
  assert.equal(r.status, 200, JSON.stringify(r.data))
  assert.deepEqual(r.data.runs.map(x => x.runId), ['current','old'])
  const row = r.data.runs[1]
  assert.equal(row.convergence, 'warning')
  assert.equal(row.convergenceDetail.nodeIndex, 3)
  assert.equal(row.configHash, '')
  assert.equal(row.projectHash, source(a).sha256)
  assert.equal((await post('/api/project/run-products', {...body, outputDir:join(p, 'foreign')})).status, 400)
  assert.equal((await post('/api/project/runs/pin', {...body, outputDir:join(p, 'foreign'), pinned:true})).status, 400)
  assert.equal((await post('/api/project/runs/pin', {...body, outputDir:join(p, 'current'), pinned:true})).status, 200)
  assert.equal(JSON.parse(readFileSync(join(p, 'current', 'run-manifest.json'), 'utf8')).pinned, true)
  assert.equal((await post('/api/project/runs', {...body, outputRoot:root})).status, 400)
  assert.equal((await post('/api/project/runs', {...body, workspace:'pixel'})).status, 400)
})

test('effective fingerprints track scientific settings independently of run directories', () => {
  const c = createDefaultProject().configuration
  const a = sceneHistoryConfig('eFacetEB', c)
  c.outDir = shared
  assert.equal(sceneHistoryConfig('eFacetEB', c).configHash, a.configHash)
  c.materials.find(x => x.name === 'leaf_c4').params.Vcmax = 65
  const b = sceneHistoryConfig('eFacetEB', c)
  assert.notEqual(b.configHash, a.configHash)
  assert.equal(b.config.leafVcmax.leaf_c4, 65)
  assert.deepEqual(b.observationFrame, a.observationFrame)
})

test('owned pixel products use actual TIFF bands, CRS/affine and observation geometry; mismatches and missing evidence are suppressed', async () => {
  const projectPath = join(root,'pixel-alt.json')
  const scene = JSON.parse(readFileSync(join(repo,'tests/005-modis-beijing-eb/project.json'))).scene
  json(projectPath,{ kind:'stream-image-project', schemaVersion:2, scene:{...scene, outputRoot:shared} })
  const name = 'tir_brightness_temperature.tif'
  const image = join(repo,'tests/005-modis-beijing-eb/reference',name)
  const manifest = { kind:'stream-image-run', mode:'eb', projectPath, products:[name,'../outside.tif'] }
  const ctx = { workspace:'pixel', projectPath }
  const variants = [scene, ...Array.from({ length: 5 }, () => structuredClone(scene))]
  variants[1].temperature.energy.soilResistance.value += 20
  variants[2].overpass = '2019-07-15T06:00:00Z'
  variants[3].view.vza = {file:'view.tif',band:1}
  variants[4].optical.bands[0].center += 5
  variants[5].thermal.bands[0].fwhm += 0.1
  const results = []
  for (const [i, variant] of variants.entries()) {
    const dir = run(join(shared,'pixel-'+i),{...manifest,...pixelHistoryConfig(variant)})
    copyFileSync(image,join(dir,name))
    const r = await post('/api/project/run-products',{...ctx,outputDir:dir})
    assert.equal(r.status, 200, JSON.stringify(r.data))
    results.push(r.data.products)
  }
  assert.equal(results[0].length, 1)
  assert.equal(results[0][0].unit, 'K')
  assert.deepEqual(results[0][0].bandUnits,results[0][0].bands.map(()=>'K'))
  assert.match(results[0][0].bands[0], /brightness temperature/)
  assert.equal(results[0][0].observationKey, results[1][0].observationKey)
  assert.notEqual(results[0][0].observationKey, results[2][0].observationKey)
  assert.deepEqual(results[3], [])
  assert.equal(results[0][0].observationKey, results[4][0].observationKey)
  assert.notEqual(results[0][0].observationKey, results[5][0].observationKey)
  const shifted = join(shared,'pixel-1',name)
  const bytes = readFileSync(shifted)
  const ifd = bytes.readUInt32LE(4)
  const tags = Array.from({ length: bytes.readUInt16LE(ifd) }, (_, i) => ifd + 2 + 12*i)
  const tie = tags.find(i => bytes.readUInt16LE(i) === 33922)
  const originX = bytes.readUInt32LE(tie+8) + 3*8
  bytes.writeDoubleLE(bytes.readDoubleLE(originX)+0.1, originX)
  writeFileSync(shifted,bytes)
  const moved = await post('/api/project/run-products',{...ctx,outputDir:dirname(shifted)})
  assert.notEqual(moved.data.products[0].observationKey,results[0][0].observationKey)
  bytes.writeUInt16LE(65000,tie) // replace the GeoTIFF tie point with an unknown private tag
  writeFileSync(shifted,bytes)
  const noGrid = await post('/api/project/run-products',{...ctx,outputDir:dirname(shifted)})
  assert.deepEqual(noGrid.data.products,[])
  const list = await post('/api/project/runs',ctx)
  assert.equal(list.data.runs.length, variants.length)
  assert.equal(list.data.runs.find(x=>x.runId==='pixel-1').config.soilResistance.value,220)
  assert.notEqual(list.data.runs[0].configHash, list.data.runs[1].configHash)
})

test('local scene images use their frozen camera and turn off comparison if registration is missing', async () => {
  const projectPath = join(root,'scene-camera.json')
  const project = createDefaultProject()
  project.configuration.outDir = shared
  project.configuration.sensor.x = 2
  project.configuration.sensor.y = 2
  json(projectPath,project)
  const ctx = { workspace:'scene',projectPath }
  const keys = []
  for (const [i, cameraX] of [1,2,null].entries()) {
    project.configuration.sensor.positionX = cameraX
    const mode = 'eVoxelRT'
    const metadata = sceneHistoryConfig(mode,project.configuration)
    if (cameraX == null) delete metadata.observationFrame
    const stem = 'SZA=30.00_SAA=120.00_VZA=0.00_VAA=0.00'
    const dir = run(join(shared,'runs','camera-'+i),{ kind:'histream-run', mode,sourceInput:source(projectPath),...metadata,
      completed:{ products:[stem+'_v.tif'] } })
    writeFileSync(join(dir,stem+'.hdr'),'ENVI\nsamples = 2\nlines = 2\nbands = 2\nband names = {Reflectance [-] @ 650 nm, Spectral radiance [W m-2 sr-1 um-1] @ 10500 nm}\n')
    writeFileSync(join(dir,stem+'.img'),Buffer.from(new Float32Array([0.1,0.3,0.2,0.4,8,9,7,10]).buffer))
    convertEnviToTiff(join(dir,stem+'.hdr'),mode)
    const r = await post('/api/project/run-products',{...ctx,outputDir:dir})
    assert.equal(r.status,200)
    if (cameraX != null) assert.deepEqual(r.data.products[0].bandUnits,['-','W m-2 sr-1 um-1'])
    keys.push(r.data.products[0]?.observationKey || '')
  }
  assert.ok(keys[0] && keys[1])
  assert.notEqual(keys[0],keys[1])
  assert.equal(keys[2],'')
})

test('pixel submit binds the nested projectPath after validation and resolves its relative inputs', async () => {
  const work = join(root,'submit')
  mkdirSync(work)
  const resource = fakeEngine(work, 'stub', 'process.exit(0)')
  const {service, call, events} = await makeService({ resourceRoot:resource, modelRoot:join(resource,'models'), documentsRoot:work })
  const projectPath = join(work,'renamed.json')
  const scene = { name:'rt', outputRoot:shared, surface:{type:{file:'input.tif'},lai:{value:2},soilMoisture:{value:0.2}},
    view:{vza:{value:0},vaa:{value:0}}, optical:{enabled:false}, thermal:{enabled:true,bands:[{name:'T',center:10.5,fwhm:0.5}]},
    overpass:'2019-07-15T04:00:00Z', temperature:{mode:'rt',components:Object.fromEntries(['soilSunlit','soilShaded','leafSunlit','leafShaded'].map(k=>[k,{value:300}]))} }
  writeFileSync(join(work,'input.tif'),'')
  json(projectPath,{ kind:'stream-image-project',schemaVersion:2, scene })
  try {
    const bad = await call('POST','/api/stream/run',{scene:{...scene,projectPath,outputRoot:root}})
    assert.equal(bad.status,400)
    const ok = await call('POST','/api/stream/run',{scene:{...scene,projectPath}})
    assert.equal(ok.status,200,JSON.stringify(ok.payload))
    await waitFor(()=>events.some(e=>e.type==='job-closed'),'pixel job completes')
    const dir = join(shared,readdirSync(shared).find(d=>d.startsWith('rt_')))
    const manifest = JSON.parse(readFileSync(join(dir,'run-manifest.json')))
    assert.equal(manifest.status,'completed')
    assert.equal(manifest.sourceInput.sha256,source(projectPath).sha256)
    const frozen = JSON.parse(readFileSync(join(dir,'seproject.json'))).modes.pixelrt
    assert.equal(frozen.surface.type.file,join(work,'input.tif'))
    const r = await post('/api/project/runs',{workspace:'pixel',projectPath})
    assert.equal(r.data.runs.length,1)
    assert.equal(r.data.runs[0].mode,'rt')
  } finally { service.shutdown() }
})
