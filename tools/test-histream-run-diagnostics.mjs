import assert from 'node:assert/strict'
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { after, before, test } from 'node:test'
import { createDefaultProject, stringifyProject } from '../src/renderer/src/project-schema.js'

const root = mkdtempSync(join(tmpdir(), 'histream-run-diagnostics-'))
const engineDir = join(root, 'engine')
mkdirSync(engineDir)
copyFileSync(process.execPath, join(engineDir, 'stream-engine.exe'))
const shim = join(engineDir, 'engine-shim.cjs')
writeFileSync(shim, `
  if (!require('node:worker_threads').isMainThread || require('node:path').basename(process.execPath) !== 'stream-engine.exe') return
  require('node:module').runMain = () => {
    const { copyFileSync, mkdirSync, readFileSync, writeFileSync } = require('node:fs')
    const { join } = require('node:path')
    const project = JSON.parse(readFileSync(process.argv[1], 'utf8'))
    const config = project.modes[project.mode].configuration
    const output = config.outDir
    const fixture = JSON.parse(process.env.STREAM_STUDIO_TEST_ENGINE_FIXTURE)
    for (const [name, value] of Object.entries(fixture.files)) {
      const path = join(output, name)
      mkdirSync(require('node:path').dirname(path), { recursive: true })
      if (name.endsWith('.tif')) copyFileSync(value, path)
      else writeFileSync(path, typeof value === 'string' ? value : JSON.stringify(value))
    }
    process.exit(fixture.code)
  }
`)
process.env.NODE_OPTIONS = `--require "${shim.replaceAll('\\', '/')}"`
process.env.STREAM_STUDIO_SERVER_AUTOSTART = '0'
process.env.STREAM_STUDIO_RESOURCE_ROOT = root
process.env.STREAM_STUDIO_TASK_WORKERS = '0'
const { server, stopEngines, convertEnviToTiff, installProcessGuards } = await import('../server.mjs')

const meteorology = join(root, 'meteo.txt')
copyFileSync(new URL('../tests/001-maize/crop_gpp_npp/meteorology/meteo_crop_48.txt', import.meta.url), meteorology)
const envi = join(root, 'native-source.hdr')
writeFileSync(envi, 'ENVI\nsamples = 2\nlines = 2\nbands = 1\ndata type = 4\ninterleave = bsq\n')
writeFileSync(join(root, 'native-source.img'), Buffer.from(new Float32Array([300, 301, 302, 303]).buffer))
const nativeTiff = convertEnviToTiff(envi, 'eVoxelEB')

let base
before(async () => {
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve))
  base = `http://127.0.0.1:${server.address().port}`
})
after(() => {
  stopEngines()
  server.close()
  server.closeAllConnections?.()
  rmSync(root, { recursive: true, force: true })
})

async function run(name, { mode = 'eFacetEB', computeBackend = 'gpu', backendOverride, processOutput = false, code, files }) {
  const inputPath = join(root, name, 'project.json')
  mkdirSync(join(root, name))
  const project = createDefaultProject({ mode, name })
  Object.assign(project.configuration.control, { computeBackend })
  Object.assign(project.configuration.meteo, { path: meteorology, start: 0, end: 2 })
  Object.assign(project.configuration.sensor, { x: 2, y: 2, bands: '10500', energyProcess: processOutput })
  writeFileSync(inputPath, stringifyProject(project))
  process.env.STREAM_STUDIO_TEST_ENGINE_FIXTURE = JSON.stringify({ code, files })
  if (backendOverride) process.env.HISTREAM_COMPUTE_BACKEND = backendOverride
  else delete process.env.HISTREAM_COMPUTE_BACKEND
  const controller = new AbortController()
  const sse = await fetch(base + '/api/events', { signal: controller.signal })
  const stream = sse.body.pipeThrough(new TextDecoderStream()).getReader()
  try {
    const launch = await fetch(base + '/api/run', {
      method: 'POST', headers: { 'content-type': 'application/json', origin: base }, body: JSON.stringify({ mode, inputPath })
    })
    const payload = await launch.json()
    assert.equal(launch.status, 200, JSON.stringify(payload))
    let carry = '', event
    const stderr = []
    while (!event) {
      const { value, done } = await stream.read()
      assert.equal(done, false)
      const lines = (carry + value).split('\n\n')
      carry = lines.pop()
      for (const line of lines.filter(line => line.startsWith('data: '))) {
        const item = JSON.parse(line.slice(6))
        if (item.type === 'stderr') stderr.push(item.text)
        if (item.type === 'closed' && item.runId === payload.runId) event = item
      }
    }
    const manifest = JSON.parse(readFileSync(join(payload.outputDir, 'run-manifest.json'), 'utf8'))
    const results = await fetch(base + '/api/results/list', {
      method: 'POST', headers: { 'content-type': 'application/json', origin: base }, body: JSON.stringify({ path: payload.outputDir })
    })
    assert.equal(results.status, 200, await results.clone().text())
    return { event, manifest, files: (await results.json()).files, stderr: stderr.join('') }
  } finally {
    controller.abort()
  }
}

const verification = {
  status: 'MISMATCH', sameRadiativeInputs: true, mode: 'strict', evaluations: 12, updates: 3,
  mismatches: [{ class_field: 'leaf.latentHeat', count: 4, maxDifference: 0.5, firstOrWorstNode: 1 }]
}
const geometry = {
  facetCount: 1, backend: 'test', quantity: 'spectral radiance', units: 'W m-2 sr-1 um-1',
  vertexPositions: [-30, 0, -30, -30, 0, 30, 30, 0, -30], wavelengths: [10500],
  sunlit: [1, 1], radiosity: [1, 1], lightEnhancement: [1, 1], temperature: [300, 300], bandRadiosity: [1, 1]
}

test('FacetEB exposes an audit mismatch and keeps valid displayable output', { timeout: 20000 }, async () => {
  const { event, manifest, files, stderr } = await run('audit', {
    code: 3, processOutput: true,
    files: {
      'faceteb_run.json': { completed: [{ node: 0, converged: true }, { node: 1, converged: true }], energyVerification: verification },
      'faceteb.json': geometry,
      'process/faceteb_incomplete.json': { kind: 'facet-energy-process', geometry: 'facet', geometryFile: '../faceteb.json', dataFile: 'missing.bin' }
    }
  })
  assert.equal(event.status, 'audit_mismatch', event.error || stderr)
  assert.equal(event.code, 3)
  assert.deepEqual(event.energyVerification, verification)
  assert.equal(event.hasResults, true)
  assert.equal(manifest.status, event.status)
  assert.deepEqual(manifest.energyVerification, verification)
  assert.equal(manifest.completed.nodeCount, 2)
  assert.ok(files.some(file => file.kind === 'tiff' && file.runStatus === 'audit_mismatch'))
  assert.ok(files.some(file => file.kind === 'facet' && file.runStatus === 'audit_mismatch'))
  assert.ok(files.every(file => !file.path.endsWith('faceteb_incomplete.json')))
})

test('FacetEB resource exit code remains failed without the audit index', { timeout: 20000 }, async () => {
  const { event, manifest, stderr } = await run('resources', { code: 3, files: {} })
  assert.equal(event.status, 'failed')
  assert.equal(event.code, 3, stderr)
  assert.equal(manifest.status, 'failed')
  assert.equal(manifest.energyVerification, undefined)
})

test('FacetEB preserves the audit classification when geometry is absent', { timeout: 20000 }, async () => {
  const index = { 'faceteb_run.json': { energyVerification: verification } }
  const { event, manifest } = await run('audit-without-geometry', { code: 3, files: index })
  assert.equal(event.status, 'audit_mismatch')
  assert.equal(event.hasResults, false)
  assert.equal(manifest.status, 'audit_mismatch')
  const tiff = 'T=DOY195_12-00_VZA=0.00_VAA=0.00_f.tif'
  const retained = await run('audit-with-existing-tiff', { code: 3, files: { ...index, [tiff]: nativeTiff } })
  assert.equal(retained.event.status, 'audit_mismatch')
  assert.equal(retained.event.hasResults, true)
  assert.deepEqual(retained.files.map(file => file.name), [tiff])
})

test('FacetEB requires the audit exit code and gives export errors priority', { timeout: 20000 }, async () => {
  const files = {
    'faceteb_run.json': { energyVerification: verification },
    'faceteb.json': 'Invalid final result'
  }
  const { event: engineFailure } = await run('audit-engine-failure', { code: 1, processOutput: true, files })
  assert.equal(engineFailure.status, 'failed')
  const { event: exportFailure } = await run('audit-export-failure', { code: 3, processOutput: true, files })
  assert.equal(exportFailure.status, 'failed')
  assert.equal(exportFailure.code, 1)
  assert.ok(exportFailure.error)
  assert.deepEqual(exportFailure.energyVerification, verification)
})

function nodeDiagnostic(node, stateCommitted) {
  return {
    schemaVersion: 1, kind: 'voxel-energy-balance-diagnostics', backend: 'cpu', node,
    julianTime: 195.5 + node / 48, soilMethod: 2, temperatureIterations: 8,
    budgetResidualToleranceWm2: 2, budgetResidualWithinTolerance: stateCommitted, stateCommitted,
    unit: 'W m-2', actualState: 'sunlit', sunlit: { residual: stateCommitted ? -0.7 : -7 },
    shaded: { residual: 1.2 }, soilProfileC: [20, 20]
  }
}

test('native CPU VoxelEB keeps committed node TIFFs and reports the first failed node', { timeout: 20000 }, async () => {
  const tiff = 'T=DOY195_12-00_VZA=0.00_VAA=0.00_v.tif'
  const { event, manifest, files } = await run('voxel-with-results', {
    mode: 'eVoxelEB', computeBackend: 'native-cpu', code: 2,
    files: {
      [tiff]: nativeTiff,
      'T=DOY195_12-00_VZA=0.00_VAA=0.00.hdr': 'never convert ENVI for the native CPU VoxelEB path',
      'diagnostics/energy_balance_node=0.json': nodeDiagnostic(0, true),
      'diagnostics/energy_balance_node=1.json': nodeDiagnostic(1, false)
    }
  })
  assert.equal(event.status, 'non_converged')
  assert.equal(event.computeBackend, 'native-cpu')
  assert.equal(event.hasResults, true)
  assert.equal(event.completedNodeCount, 1)
  assert.deepEqual(event.failedNodes.map(node => node.node), [1])
  assert.equal(manifest.computeBackend, 'native-cpu')
  assert.deepEqual(manifest.completed.nodes.map(node => node.node), [0])
  assert.equal(manifest.completed.nodeCount, 1)
  assert.deepEqual(manifest.failedNodes, event.failedNodes)
  assert.deepEqual(files.map(file => file.name), [tiff])
})

test('native CPU VoxelEB reports zero completed nodes when the first node fails', { timeout: 20000 }, async () => {
  const { event, manifest, files } = await run('voxel-first-fails', {
    mode: 'eVoxelEB', computeBackend: 'native-cpu', code: 2,
    files: { 'diagnostics/energy_balance_node=0.json': nodeDiagnostic(0, false) }
  })
  assert.equal(event.status, 'non_converged')
  assert.equal(event.hasResults, false)
  assert.equal(event.completedNodeCount, 0)
  assert.equal(manifest.completed.nodeCount, 0)
  assert.deepEqual(event.failedNodes.map(node => node.node), [0])
  assert.deepEqual(files, [])
})

test('VoxelEB requires a convergence diagnostic to accept exit code 2 on Vulkan', { timeout: 20000 }, async () => {
  const { event, manifest } = await run('voxel-gpu', {
    mode: 'eVoxelEB', code: 2, files: { 'diagnostics/energy_balance_node=0.json': nodeDiagnostic(0, false) }
  })
  assert.equal(event.status, 'failed')
  assert.equal(manifest.status, 'failed')
})

test('Vulkan VoxelEB keeps warning nodes and aborts only at the next threshold crossing', { timeout: 20000 }, async () => {
  const tiff = 'T=DOY195_12-00_VZA=0.00_VAA=0.00_v.tif'
  const nodeReport = (node, failed, stateCommitted, convergenceStatus) => ({
    ...nodeDiagnostic(node, stateCommitted), backend: 'vulkan', budgetResidualWithinTolerance: false,
    failedUnits: failed, totalUnits: 100, unconvergedFraction: failed / 100, maxUnconvergedFraction: 0.5, convergenceStatus
  })
  const files = { [tiff]: nativeTiff, 'diagnostics/energy_balance_node=0.json': nodeReport(0, 50, true, 'warning') }
  const warned = await run('voxel-soft-threshold', { mode: 'eVoxelEB', code: 2, files })
  assert.equal(warned.event.status, 'non_converged')
  assert.equal(warned.event.completedNodeCount, 1)
  assert.equal(warned.manifest.completed.nodes[0].unconvergedFraction, 0.5)
  const aborted = await run('voxel-above-threshold', { mode: 'eVoxelEB', code: 6,
    files: { ...files, 'diagnostics/energy_balance_node=1.json': nodeReport(1, 51, false, 'aborted') } })
  assert.equal(aborted.event.status, 'convergence_aborted')
  assert.equal(aborted.event.convergenceStoppedNode.node, 1)
  assert.equal(aborted.event.convergenceStoppedNode.unconvergedFraction, 0.51)
  assert.equal(aborted.event.completedNodeCount, 1)
  assert.deepEqual(aborted.files.map(file => file.name), [tiff])
})

test('FacetEB aborts a threshold crossing and exposes prior committed results', { timeout: 20000 }, async () => {
  const tiff = 'T=DOY195_12-00_VZA=0.00_VAA=0.00_f.tif'
  const stopped = { node: 1, failedUnits: 51, totalUnits: 100, unconvergedFraction: 0.51,
    maxUnconvergedFraction: 0.5, convergenceStatus: 'aborted' }
  const result = await run('facet-convergence-threshold', { code: 6, files: {
    [tiff]: nativeTiff, 'faceteb_run.json': { completed: [{ node: 0, convergenceStatus: 'passed' }], stopped }
  } })
  assert.equal(result.event.status, 'convergence_aborted')
  assert.deepEqual(result.manifest.convergenceStoppedNode, stopped)
  assert.deepEqual(result.manifest.completed.nodes.map(node => node.node), [0])
  assert.deepEqual(result.files.map(file => file.name), [tiff])
})

test('VoxelEB uses the effective backend when an environment override is present', { timeout: 20000 }, async () => {
  const files = { 'diagnostics/energy_balance_node=0.json': nodeDiagnostic(0, false) }
  const { event: gpu } = await run('forced-gpu', { mode: 'eVoxelEB', computeBackend: 'native-cpu', backendOverride: 'gpu', code: 2, files })
  assert.equal(gpu.status, 'failed')
  assert.equal(gpu.computeBackend, 'gpu')
  const { event: cpu } = await run('forced-native', { mode: 'eVoxelEB', backendOverride: 'native-cpu', code: 2, files })
  assert.equal(cpu.status, 'non_converged')
  assert.equal(cpu.computeBackend, 'native-cpu')
})

test('VoxelEB engine failure midway keeps the nodes already written and converts them to TIFF', { timeout: 20000 }, async () => {
  // 引擎在第 2 个节点崩溃（退出码 1）：第 1 个节点已写出 ENVI。状态仍是 failed，但结果不能丢。
  const stem = 'T=DOY195_12-00_VZA=0.00_VAA=0.00'
  const { event, manifest, files } = await run('voxel-engine-failure', {
    mode: 'eVoxelEB', code: 1,
    files: {
      [`${stem}.hdr`]: 'ENVI\nsamples = 2\nlines = 2\nbands = 1\ndata type = 4\ninterleave = bsq\n',
      [`${stem}.img`]: 'ABCDABCDABCDABCD',   // 16 字节 = 2×2 个 float32（0x44434241 ≈ 780.06）
      'diagnostics/energy_balance_node=0.json': nodeDiagnostic(0, true)
    }
  })
  assert.equal(event.status, 'failed')
  assert.equal(event.code, 1)
  assert.equal(event.hasResults, true)
  assert.equal(event.partialResults, true)
  assert.equal(event.completedNodeCount, 1)
  assert.equal(manifest.status, 'failed')
  assert.equal(manifest.partialResults, true)
  assert.ok(files.some(file => file.kind === 'tiff'), JSON.stringify(files.map(file => file.name)))
})

test('engine failure without any written result stays a plain failure', { timeout: 20000 }, async () => {
  const { event, manifest, files } = await run('voxel-engine-failure-empty', { mode: 'eVoxelEB', code: 1, files: {} })
  assert.equal(event.status, 'failed')
  assert.equal(event.hasResults, false)
  assert.equal(event.partialResults, undefined)
  assert.equal(manifest.partialResults, undefined)
  assert.deepEqual(files, [])
})

test('FacetEB engine failure midway keeps the node TIFFs already exported', { timeout: 20000 }, async () => {
  const tiff = 'T=DOY195_12-00_VZA=0.00_VAA=0.00_f.tif'
  const { event, manifest, files } = await run('facet-engine-failure', {
    code: 1, files: { [tiff]: nativeTiff, 'faceteb_run.json': { completed: [{ node: 0, convergenceStatus: 'passed' }] } }
  })
  assert.equal(event.status, 'failed')
  assert.equal(event.hasResults, true)
  assert.equal(event.partialResults, true)
  assert.equal(event.completedNodeCount, 1)
  assert.deepEqual(manifest.completed.nodes.map(node => node.node), [0])
  assert.deepEqual(files.map(file => file.name), [tiff])
})

test('process guards log stray rejections and exceptions instead of letting them end the service', () => {
  const lines = []
  const rejections = process.listenerCount('unhandledRejection')
  const exceptions = process.listenerCount('uncaughtException')
  const uninstall = installProcessGuards((message) => lines.push(message))
  try {
    assert.equal(process.listenerCount('unhandledRejection'), rejections + 1)
    assert.equal(process.listenerCount('uncaughtException'), exceptions + 1)
    assert.equal(installProcessGuards(() => {}), uninstall, 'installing twice must not stack listeners')
    assert.equal(process.listenerCount('unhandledRejection'), rejections + 1)
    // 直接调用我们自己装的监听器（最后一个）：process.emit 还会触发 node:test 的监听器，把测试本身判失败。
    process.listeners('unhandledRejection').at(-1)(new Error('stray rejection'))
    process.listeners('uncaughtException').at(-1)(new Error('stray exception'), 'uncaughtException')
    assert.equal(lines.length, 2)
    assert.match(lines[0], /stray rejection/)
    assert.match(lines[1], /stray exception/)
  } finally {
    uninstall()
  }
  assert.equal(process.listenerCount('unhandledRejection'), rejections)
  assert.equal(process.listenerCount('uncaughtException'), exceptions)
})

for (const mode of ['eVoxelRT', 'eRaytracing']) {
  test(`${mode} skips ENVI conversion on its native CPU backend`, { timeout: 20000 }, async () => {
    const tiff = 'SZA=30.00_SAA=0.00_VZA=0.00_VAA=0.00.tif'
    const { event, files } = await run(mode, {
      mode, computeBackend: 'native-cpu', code: 0, files: {
        [tiff]: nativeTiff, 'SZA=30.00_SAA=0.00_VZA=0.00_VAA=0.00.hdr': 'invalid ENVI header'
      }
    })
    assert.equal(event.status, 'completed')
    assert.deepEqual(files.map(file => file.name), [tiff])
  })
}
