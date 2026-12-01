import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { resolve } from 'node:path'
import test from 'node:test'
import { fileURLToPath } from 'node:url'
import { createDefaultProject, projectToXml } from '../src/renderer/src/project-schema.js'
import { histreamProjectToUnified, parseUnifiedProject, stringifyUnifiedProject, unifiedToHistreamProject } from '../src/renderer/src/project-unified.js'

const root = fileURLToPath(new URL('../', import.meta.url))
const runtime = resolve(root, process.env.STREAM_NATIVE_TEST_RUNTIME || 'models/bin_x64/Release')
const extension = process.platform === 'win32' ? '.exe' : ''
const pixelModes = ['pixelrt', 'pixeleb']
const sceneModes = ['voxelrt', 'voxeleb', 'facetrt', 'faceteb', 'raytracing']
const missingInput = resolve(runtime, 'missing-native-options-fixture', 'project.json')
assert.equal(existsSync(missingInput), false)

function run(...args) {
  const result = spawnSync(resolve(runtime, 'stream-engine' + extension), args, { encoding: 'utf8', windowsHide: true })
  if (result.error) throw result.error
  return result
}

test('one executable reports all seven solver modes and the common options', () => {
  const result = run('--capabilities')
  assert.equal(result.status, 0, result.stderr)
  const capabilities = JSON.parse(result.stdout)
  assert.deepEqual(capabilities.modes, [...pixelModes, ...sceneModes])
  assert.deepEqual(capabilities.runOptions, ['--backend', '--threads'])
  assert.equal(capabilities.threadsOverride, true)
  assert.equal(typeof capabilities.pixelVulkan, 'boolean')
  assert.equal('pixelVulkanThermal' in capabilities, false, 'the capability is band-driven and no longer named after thermal observation')
  if (capabilities.pixelVulkan) {
    assert.deepEqual(capabilities.pixelVulkanRequirements.bandsMicrometres, [3, 20])
    assert.equal(capabilities.pixelVulkanRequirements.otherBands, 'cpu')
    assert.equal(capabilities.pixelVulkanRequirements.fallback, 'cpu')
  }
  assert.deepEqual(capabilities.nativeCpuSolvers, ['voxelrt', 'voxeleb', 'raytracing'])
})

test('all seven modes accept --backend and --threads in either order', () => {
  for (const [modes, readError] of [[pixelModes, 1], [sceneModes, 4]]) {
    for (const mode of modes) {
      for (const options of [['--backend', 'cpu', '--threads', '2'], ['--threads', '2', '--backend', 'cpu']]) {
        const result = run(mode, missingInput, ...options)
        assert.equal(result.status, readError, result.stderr)
        assert.match(result.stderr, /project\.json|读取|打开|initialization failed/i)
      }
    }
  }
})

test('rejects invalid, missing or conflicting options before reading the input', () => {
  for (const [mode, usageCode] of [['pixelrt', 2], ['voxelrt', 64]]) {
    for (const options of [['--backend', 'unknown'], ['--backend'], ['--backend', 'cpu', '--backend', 'gpu'],
      ['--threads', '0'], ['--threads', '2', '--threads', '4']]) {
      assert.equal(run(mode, missingInput, ...options).status, usageCode)
    }
  }
  assert.equal(run('pixelrt', missingInput, '--backend', 'vk-cpu').status, 2)
  assert.equal(run('facetrt', missingInput, '--backend', 'vk-cpu').status, 64)
  assert.equal(run('pixelrt', missingInput, '--backend', 'cpu', '--thermal-vulkan').status, 2)
  assert.equal(run('voxelrt', missingInput, '--backend', 'gpu', '--native-cpu').status, 64)
})

test('previous mode names and backend flags still reach input loading', () => {
  assert.equal(run('run', missingInput, '--thermal-vulkan', '--threads', '2').status, 1)
  assert.equal(run('eVoxelRT', missingInput, '--native-cpu', '--threads', '2').status, 4)
  assert.equal(run('eFacetRT', missingInput, 'result.json', '--threads', '2').status, 4)
})

test('seproject selects a mode and reports a missing configuration section', t => {
  const directory = mkdtempSync(resolve(tmpdir(), 'stream-engine-project-'))
  t.after(() => rmSync(directory, { recursive: true, force: true }))
  const input = resolve(directory, 'seproject.json')
  for (const mode of [...pixelModes, ...sceneModes]) {
    writeFileSync(input, '\uFEFF' + JSON.stringify({ format: 'stream-engine-project', schemaVersion: 1, mode, modes: {} }))
    const result = run(input, '--backend', 'cpu')
    assert.notEqual(result.status, 0)
    assert.ok(result.stderr.includes('modes.' + mode), result.stderr)
  }
})

test('file-only execution requires a supported top-level mode', t => {
  const directory = mkdtempSync(resolve(tmpdir(), 'stream-engine-project-mode-'))
  t.after(() => rmSync(directory, { recursive: true, force: true }))
  const input = resolve(directory, 'seproject.json')
  for (const mode of [undefined, 'unknown', 1]) {
    writeFileSync(input, JSON.stringify({ format: 'stream-engine-project', schemaVersion: 1, mode, modes: { pixelrt: {} } }))
    const result = run(input)
    assert.notEqual(result.status, 0)
    assert.match(result.stderr, /top-level mode/)
  }
})

test('scene CPU backend survives saving and reopening a unified project', () => {
  for (const backend of ['native-cpu', 'cpu', 'auto', 'gpu']) {
    const project = createDefaultProject({ mode: 'eFacetEB' })
    project.configuration.control.computeBackend = backend
    project.configuration.control.facetBackend = 'auto'
    const saved = parseUnifiedProject(stringifyUnifiedProject(histreamProjectToUnified(project)))
    const reopened = unifiedToHistreamProject(saved)
    assert.equal(reopened.configuration.control.computeBackend, backend)
    assert.equal(reopened.configuration.control.facetBackend, 'auto')
    assert.ok(projectToXml(reopened).includes(`<computeBackend>${backend}</computeBackend>`))
  }
})

test('file-only scene execution selects the native CPU solvers and respects a CLI override', t => {
  const directory = mkdtempSync(resolve(tmpdir(), 'stream-engine-scene-backend-'))
  t.after(() => rmSync(directory, { recursive: true, force: true }))
  const input = resolve(directory, 'seproject.json')
  for (const [mode, projectMode, name] of [
    ['voxelrt', 'eVoxelRT', 'VoxelRT'], ['voxeleb', 'eVoxelEB', 'VoxelEB'], ['raytracing', 'eRaytracing', 'RayTracing']
  ]) {
    const project = createDefaultProject({ mode: projectMode, sceneX: 4, sceneY: 4, sceneHeight: 2 })
    const configuration = project.configuration
    configuration.objects = []
    configuration.control.computeBackend = 'native-cpu'
    configuration.control.samples = 2
    configuration.control.skyboxEnabled = true
    configuration.control.gpu = 2147483647
    writeFileSync(input, JSON.stringify({ format: 'stream-engine-project', schemaVersion: 1, mode, modes: { [mode]: { configuration } } }))

    // A deliberately unsupported setting produces a mode-specific diagnostic before Vulkan initialization.
    const result = run(input)
    assert.equal(result.status, 4, result.stderr + result.stdout)
    assert.ok(result.stderr.includes(`${name} native CPU:`), result.stderr + result.stdout)
    if (mode === 'voxelrt') {
      const override = run(input, '--backend', 'gpu')
      assert.equal(override.status, 4, override.stderr + override.stdout)
      assert.match(override.stderr, /Vulkan|GPU index/)
    }
  }
})

test('file-only native VoxelRT writes a GeoTIFF without a Vulkan device', t => {
  const directory = mkdtempSync(resolve(tmpdir(), 'stream-engine-voxelrt-cpu-'))
  t.after(() => rmSync(directory, { recursive: true, force: true }))
  const input = resolve(directory, 'seproject.json')
  const { configuration } = createDefaultProject({ mode: 'eVoxelRT', sceneX: 4, sceneY: 4, sceneHeight: 2 })
  configuration.objects = []
  configuration.scene.background.angularEffectStrength = 0
  const soil = configuration.spectra.find(spectrum => spectrum.name === 'soil')
  Object.assign(soil, { model: 'Constant', transmittance: 0 })
  Object.assign(configuration.control, { computeBackend: 'native-cpu', samples: 1, cpuThreads: 1, radiationSolver: 'traditional' })
  Object.assign(configuration.sensor, { x: 2, y: 2, bands: '550' })
  writeFileSync(input, JSON.stringify({ format: 'stream-engine-project', schemaVersion: 1, mode: 'voxelrt', modes: { voxelrt: { configuration } } }))
  const result = run(input)
  assert.equal(result.status, 0, result.stderr + result.stdout)
  assert.match(result.stdout, /^NATIVE_STAGE_BACKENDS\t.*"backend":"cpu"/m)
  assert.ok(readdirSync(resolve(directory, 'output')).some(name => name.endsWith('.tif')))
})

test('pixelrt uses relative input paths and its own default output directory', t => {
  const directory = mkdtempSync(resolve(tmpdir(), 'stream-engine-pixel-project-'))
  t.after(() => rmSync(directory, { recursive: true, force: true }))
  writeFileSync(resolve(directory, 'type.bin'), Buffer.from([16]))
  writeFileSync(resolve(directory, 'type.vrt'), `<VRTDataset rasterXSize="1" rasterYSize="1">
    <SRS>EPSG:4326</SRS><GeoTransform>116.4,0.01,0,39.9,0,-0.01</GeoTransform>
    <VRTRasterBand dataType="Byte" band="1" subClass="VRTRawRasterBand">
      <SourceFilename relativeToVRT="1">type.bin</SourceFilename>
      <ImageOffset>0</ImageOffset><PixelOffset>1</PixelOffset><LineOffset>1</LineOffset>
    </VRTRasterBand>
  </VRTDataset>`)
  const input = resolve(directory, 'seproject.json')
  writeFileSync(input, JSON.stringify({
    format: 'stream-engine-project', schemaVersion: 1, mode: 'pixelrt', modes: {
      pixelrt: {
        overpass: '2019-08-15T02:55:00Z',
        surface: { type: { file: 'type.vrt' }, lai: { value: 0 }, soilMoisture: { value: 0.25 } },
        view: { vza: { value: 0 }, vaa: { value: 0 } },
        thermal: { enabled: true, bands: [{ name: 'B10', center: 10.9 }] },
        temperature: { components: {
          leafSunlit: { value: 300 }, leafShaded: { value: 296 },
          soilSunlit: { value: 303 }, soilShaded: { value: 298 }
        } }
      },
      pixeleb: { thermal: false }
    }
  }))
  const result = run(input, '--backend', 'cpu', '--threads', '1')
  assert.equal(result.status, 0, result.stderr)
  assert.ok(existsSync(resolve(directory, 'output/pixelrt/tir_brightness_temperature.tif')))
  assert.equal(existsSync(resolve(directory, 'output/pixeleb')), false)
})

// Pixel Vulkan acceleration is band-driven and never a reason to fail: 3-20 um bands go to the GPU when it can take them,
// everything else (and every unsupported situation) runs on the CPU with the reason reported.
function writePixelProject(directory, bandSections) {
  writeFileSync(resolve(directory, 'type.bin'), Buffer.from([16]))
  writeFileSync(resolve(directory, 'type.vrt'), `<VRTDataset rasterXSize="1" rasterYSize="1">
    <SRS>EPSG:4326</SRS><GeoTransform>116.4,0.01,0,39.9,0,-0.01</GeoTransform>
    <VRTRasterBand dataType="Byte" band="1" subClass="VRTRawRasterBand">
      <SourceFilename relativeToVRT="1">type.bin</SourceFilename>
      <ImageOffset>0</ImageOffset><PixelOffset>1</PixelOffset><LineOffset>1</LineOffset>
    </VRTRasterBand>
  </VRTDataset>`)
  const input = resolve(directory, 'seproject.json')
  writeFileSync(input, JSON.stringify({
    format: 'stream-engine-project', schemaVersion: 1, mode: 'pixelrt', modes: {
      pixelrt: {
        overpass: '2019-08-15T02:55:00Z',
        surface: { type: { file: 'type.vrt' }, lai: { value: 0 }, soilMoisture: { value: 0.25 } },
        view: { vza: { value: 0 }, vaa: { value: 0 } },
        ...bandSections,
        temperature: { components: {
          leafSunlit: { value: 300 }, leafShaded: { value: 296 },
          soilSunlit: { value: 303 }, soilShaded: { value: 298 }
        } }
      }
    }
  }))
  return input
}

test('pixel --backend gpu runs with 3-20 um bands whether or not a Vulkan device is usable', t => {
  const directory = mkdtempSync(resolve(tmpdir(), 'stream-engine-pixel-gpu-'))
  t.after(() => rmSync(directory, { recursive: true, force: true }))
  const input = writePixelProject(directory, { thermal: { enabled: true, bands: [{ name: 'B10', center: 10.9 }] } })
  const result = run(input, '--backend', 'gpu', '--threads', '1')
  assert.equal(result.status, 0, result.stderr + result.stdout)
  assert.ok(existsSync(resolve(directory, 'output/pixelrt/tir_brightness_temperature.tif')))
  assert.match(result.stdout, /Vulkan 加速设备：|Vulkan 加速不可用（/, 'the run says whether the accelerator was used')
})

test('pixel --backend gpu without any 3-20 um band falls back to the CPU and says why, instead of failing', t => {
  const directory = mkdtempSync(resolve(tmpdir(), 'stream-engine-pixel-optical-'))
  t.after(() => rmSync(directory, { recursive: true, force: true }))
  const input = writePixelProject(directory, { optical: { enabled: true, bands: [{ name: 'red', center: 660 }] } })
  const result = run(input, '--backend', 'gpu', '--threads', '1')
  assert.equal(result.status, 0, result.stderr + result.stdout)
  assert.match(result.stdout, /Vulkan 加速不可用（没有 3–20 µm 的波段需要加速），改用 CPU 计算/)
  const summary = JSON.parse(readFileSync(resolve(directory, 'output/pixelrt/scene_summary.json'), 'utf8'))
  assert.ok(summary.warnings.some(text => text.includes('没有 3–20 µm 的波段需要加速')), JSON.stringify(summary.warnings))
  // auto 是“能用就用”，不写 warnings（只写日志）。
  const auto = run(input, '--backend', 'auto', '--threads', '1')
  assert.equal(auto.status, 0, auto.stderr + auto.stdout)
  const autoSummary = JSON.parse(readFileSync(resolve(directory, 'output/pixelrt/scene_summary.json'), 'utf8'))
  assert.equal((autoSummary.warnings || []).some(text => text.includes('Vulkan')), false)
})