// ==========================================================================
// 文件：test-assimilation-config.mjs
// 功能：STREAM 同化/热红外配置编译的单元测试（Node 内置 test runner）。验证 server/stream/config.mjs
//       的 buildEngineConfig 对同化选项的转发与校验，以及 mapStreamScenePaths 的路径改写
// 运行：node --test tools/test-assimilation-config.mjs（仅检查配置，不运行原生引擎，输入文件为空文件）
// 主要用例：
//   1. 显式误差、QA、波长与来源标识被原样转发到引擎配置
//   2. 非法或相互矛盾的同化参数被拒绝（抛错）
//   3. mapStreamScenePaths 改写同化块内所有文件路径（含 views 列表）
//   4. RT 模式：土壤发射率设置转发、常量几何范围检查（2026-11-20 新增）、反射天空长波选项
// 与其他文件：配套原生契约测试 test-assimilation-contract.py（见 docs/ls4t-interop-20261106.md）。
// ==========================================================================

import assert from 'node:assert/strict'
import { test, after } from 'node:test'
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { createProjectStore, localToUtc, mapStreamScenePaths } from '../server/stream/config.mjs'

const dir = mkdtempSync(join(tmpdir(), 'stream-assimilation-contract-'))
after(() => rmSync(dir, { recursive: true }))
const file = join(dir, 'input.tif')
writeFileSync(file, '') // Config validation only; native tests exercise real rasters.
const store = createProjectStore({ normalizeHostPath: p => p, windowsPath: p => p })
// 夹具：最小可编译的同化场景（4 个温度分量常数 300 K，光学/热红外关闭），extra 覆盖 assimilation 字段。
const scene = extra => ({ overpass: '2019-07-15T04:00:00Z', locationSource: 'input',
  surface: { type: { file }, lai: { value: 2 }, latitude: { value: 40 }, longitude: { value: 116 } },
  view: { vza: { value: 0 }, vaa: { value: 0 } }, optical: { enabled: false }, thermal: { enabled: false },
  temperature: { mode: 'rt', components: Object.fromEntries(['soilSunlit','soilShaded','leafSunlit','leafShaded'].map(k => [k, { value: 300 }])) },
  assimilation: { mode: 'assimilate', observation: 'components', data: file, ...extra } })
const compile = extra => store.buildEngineConfig(scene(extra), { outputDir: dir, dataDir: dir })

test('forward explicit errors, QA, wavelength and provenance', () => {
  const as = compile({ uncertainty: file, qa: file, sigmaComponentK: 3, rejectQaBits: 256,
    lstWavelengthUm: 12, observationLevel: 'surface', sourceIds: ['scene'], priorSourceIds: ['forecast'] }).assimilation
  assert.equal(as.uncertainty, file)
  assert.equal(as.qa, file)
  assert.equal(as.sigmaComponentK, 3)
  assert.equal(as.lstWavelengthUm, 12)
  assert.deepEqual(as.sourceIds, ['scene'])
})
test('invalid optional assimilation values are repaired with a warning', () => {
  const cases = [
    [{ sigmaComponentK: 0 }, /sigmaComponentK/, as => as.sigmaComponentK === undefined],
    [{ rejectQaBits: 1.2 }, /rejectQaBits/, as => as.rejectQaBits === undefined],
    [{ lstWavelengthUm: 0 }, /lstWavelengthUm/, as => as.lstWavelengthUm === undefined],
    [{ uncertainty: file, covariance: file }, /covariance/, as => as.covariance === undefined && as.uncertainty === file]
  ]
  for (const [extra, pattern, repaired] of cases) {
    const input = scene(extra)
    const as = store.buildEngineConfig(input, { outputDir: dir, dataDir: dir }).assimilation
    assert.ok(repaired(as), JSON.stringify(extra))
    assert.ok(store.sceneWarnings(input).some(text => pattern.test(text)), JSON.stringify(extra))
  }
})
test('reject unsupported observation levels and dependent observation/prior sources', () => {
  const toa = scene({ observation: 'brightness', observationLevel: 'toa' })
  toa.thermal = { enabled: true, bands: [{ name: 'T', center: 10.5, fwhm: 0.5 }] }
  assert.throws(() => store.buildEngineConfig(toa, { outputDir: dir, dataDir: dir }), /observationLevel.*canopy/)
  assert.throws(() => compile({ observationLevel: 'canopy' }), /observationLevel.*surface/)
  assert.throws(() => compile({ sourceIds: ['scene'], priorSourceIds: ['scene'] }), /source IDs.*重叠/)
  assert.throws(() => compile({ sourceIds: ['scene'], priorSourceIds: ['scene', ''] }), /priorSourceIds/)
  assert.throws(() => compile({ observationLevel: 'toa', data: join(dir, 'missing.tif') }), /observationLevel/)
})
// 2026-12-01：adoptRejectBits（输出侧掩膜）原样转发；非 uint16 整数被忽略并告警。
test('adoptRejectBits is forwarded; invalid values are dropped with a warning', () => {
  assert.equal(compile({ adoptRejectBits: 0 }).assimilation.adoptRejectBits, 0)
  assert.equal(compile({ adoptRejectBits: 20 }).assimilation.adoptRejectBits, 20)
  assert.equal(compile({}).assimilation.adoptRejectBits, undefined) // engine default (bits 2 and 4)
  for (const bad of [-1, 1.5, 70000, '4']) {
    const input = scene({ adoptRejectBits: bad })
    assert.equal(store.buildEngineConfig(input, { outputDir: dir, dataDir: dir }).assimilation.adoptRejectBits, undefined)
    assert.ok(store.sceneWarnings(input).some(text => /adoptRejectBits/.test(text)))
  }
})
// 同化与 LST/LSCT 反演同时给出：以同化为准，反演被忽略并告警（既不报错，也不再静默丢弃）。
test('assimilation together with an LST/LSCT retrieval keeps the assimilation and warns', () => {
  const input = scene({})
  input.inversion = { target: 'lsct' }
  const config = store.buildEngineConfig(input, { outputDir: dir, dataDir: dir })
  assert.equal(config.assimilation.observation, 'components')
  assert.equal(config.inversion, undefined)
  assert.ok(store.sceneWarnings(input).some(text => /反演.*忽略/.test(text)))
  input.inversion = { target: 'none' }
  assert.deepEqual(store.sceneWarnings(input), [])
})
// 观测文件不可用：退回直接模拟（不再拒绝）；其余任务（这里是热红外）照常运行。
test('an unusable observation file falls back to plain simulation with a warning', () => {
  const input = scene({ data: join(dir, 'missing.tif') })
  input.thermal = { enabled: true, bands: [{ name: 'T', center: 10.5, fwhm: 0.5 }] }
  const config = store.buildEngineConfig(input, { outputDir: dir, dataDir: dir })
  assert.equal(config.assimilation, undefined)
  assert.ok(store.sceneWarnings(input).some(text => /同化观测文件不可用/.test(text)))
})
// 重复视角、不可用的可选文件被忽略，主观测照常同化。
test('duplicate views and missing optional files are dropped, the analysis still runs', () => {
  const input = scene({ uncertainty: join(dir, 'gone.tif'),
    views: [{ data: file, vza: { value: 10 }, vaa: { value: 0 } }] })
  input.assimilation.observation = 'brightness'
  input.thermal = { enabled: true, bands: [{ name: 'T', center: 10.5, fwhm: 0.5 }] }
  const as = store.buildEngineConfig(input, { outputDir: dir, dataDir: dir }).assimilation
  assert.equal(as.uncertainty, undefined)
  assert.equal(as.views, undefined)
  const warnings = store.sceneWarnings(input)
  assert.ok(warnings.some(text => /uncertainty 文件不可用/.test(text)))
  assert.ok(warnings.some(text => /重复使用了同一个亮温文件/.test(text)))
})
test('joint assimilation falls back to a plain analysis without PixelEB or optical observations', () => {
  const rt = scene({ joint: true })
  assert.equal(compile({ joint: true }).assimilation.joint, undefined)
  assert.ok(store.sceneWarnings(rt).some(text => /协同同化/.test(text)))
  const input = scene({ joint: true })
  const pack = fileURLToPath(new URL('../tests/005-modis-beijing-eb/era5/era5-pack.json', import.meta.url))
  input.temperature = { mode: 'eb', era5: { pack } }
  input.optical = { enabled: true, bands: [{ name: 'red', center: 665, fwhm: 20 }] }
  const build = () => store.buildEngineConfig(input, { outputDir: dir, dataDir: dir })
  assert.equal(build().assimilation.joint, undefined)  // no optical observation file -> plain analysis
  input.assimilation.optical = file
  assert.equal(build().assimilation.joint, true)
})
test('rewrite every assimilation file path', () => {
  const input = { assimilation: { data: 'a', uncertainty: 'b', qa: 'c', optical: 'd',
    opticalUncertainty: 'e', opticalQa: 'f', views: [{ data: 'g', uncertainty: 'h', qa: 'i' }] } }
  mapStreamScenePaths(input, p => `mapped/${p}`)
  assert.equal(input.assimilation.uncertainty, 'mapped/b')
  assert.equal(input.assimilation.opticalQa, 'mapped/f')
  assert.equal(input.assimilation.views[0].uncertainty, 'mapped/h')
})
test('legacy local dates reject invalid calendar days and preserve valid time zone conversion', () => {
  assert.equal(localToUtc('2024-02-29', '7:30', 8), '2024-02-28T23:30:00Z')
  assert.equal(localToUtc('2019-02-29', '07:30', 8), '')
  assert.equal(localToUtc('2024-01-31', '24:00', 8), '')
  assert.equal(localToUtc('2024-01-31', '07:60', 8), '')
})
test('map relative paths in spatially explicit terrain inputs', () => {
  const terrain = { mode: 'ridge', slope: { file: 'slope.tif' }, aspect: { file: 'aspect.tif' }, density: { file: 'density.tif' } }
  const { surface } = mapStreamScenePaths({ surface: { terrain } }, path => `mapped/${path}`)
  assert.equal(surface.terrain.slope.file, 'mapped/slope.tif')
  assert.equal(surface.terrain.aspect.file, 'mapped/aspect.tif')
  assert.equal(surface.terrain.density.file, 'mapped/density.tif')
})
// 2026-11-20: RT runs forward the soil emissivity settings; constant geometry is range-checked; reflected sky.
// 夹具：RT（正向辐射传输）场景——去掉同化块，打开一个热红外通道（中心 10.5 µm，半宽 0.5 µm）。
const rtScene = extra => ({ ...scene({}), assimilation: undefined, thermal: { enabled: true, bands: [{ name: 'T', center: 10.5, fwhm: 0.5 }] }, ...extra })
const compileRt = extra => store.buildEngineConfig(rtScene(extra), { outputDir: dir, dataDir: dir })
test('RT mode writes the soil emissivity settings', () => {
  const temperature = { ...rtScene({}).temperature, energy: { soilEmissivityModel: 'constant', soilEmissivityK: 2, surfaceTemperatureNormalisation: 'directional', soilEmissivity: 0.96 } }
  const energy = compileRt({ temperature }).temperature.energy
  assert.deepEqual(energy, { soilEmissivityModel: 'constant', soilEmissivityK: 2, surfaceTemperatureNormalisation: 'directional', soilEmissivity: 0.96 })
  assert.equal(compileRt({}).temperature.energy.soilEmissivityModel, 'hapke')
})
// 常量几何的范围：vza 120、vaa 400、纬度 200 被拒绝；经度 300 被接受（经度不做范围拒绝的原因待核对）。
test('reject out-of-range constant geometry', () => {
  assert.throws(() => compileRt({ view: { vza: { value: 120 }, vaa: { value: 0 } } }))
  assert.throws(() => compileRt({ view: { vza: { value: 0 }, vaa: { value: 400 } } }))
  assert.throws(() => compileRt({ surface: { ...rtScene({}).surface, latitude: { value: 200 } } }))
  assert.doesNotThrow(() => compileRt({ surface: { ...rtScene({}).surface, longitude: { value: 300 } } }))
})
test('reflected sky options', () => {
  assert.equal(compileRt({}).skyLongwave, undefined)
  assert.deepEqual(compileRt({ skyLongwave: { mode: 'none' } }).skyLongwave, { mode: 'none' })
  assert.deepEqual(compileRt({ skyLongwave: { value: 350 } }).skyLongwave, { value: 350 })
  assert.throws(() => compileRt({ skyLongwave: { value: 900 } }))
})
