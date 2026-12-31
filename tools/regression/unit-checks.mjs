// ==========================================================================
// 文件：tools/regression/unit-checks.mjs
// 功能：StreamStudio 的无引擎纯 JS 单元测试集合，由 tools/regression/run.mjs 在静态阶段调用。
// 覆盖：
//   - B2-2：stressWiltingWetness / stressCriticalWetness 成对校验
//   - B2-3：parseObservations 科学计数法与 nan 不被误判为表头
//   - B2-5：unreachableNonAsciiPackFile 按父目录缓存 8.3 短路径
//   - C2-1：normalizeUnified 保留旧统一 FacetEB 工程的 couplingIterations 缺省（60）
//   - C2-2：splitVehicleObj 提升顶点前规范化负顶点索引
//   - P2-4：createPythonBridge 异步非阻塞探测与并发去重
//   - C1-9：中心投影传感器高度 ≤ 0 时 validateProject 给出 warning（不阻断）
//   - B2-1：三维运行清理不碰影像运行；影像运行默认不清理
//   - 2026-12-15：Python 输出 JSON 提取、srf 校验、cca/cant 别名、统一工程像元段往返、BigTIFF 头部
//   - 2026-12-15：工程模式协议归一、大气参数范围统一、三尺度热红外 / 有效像元判据
//   - 2026-12-16：三维 FacetEB 反演 Sellers/Johansen 土壤方法缩放、无 Python 时分裂窗全路径引擎回退
//   - 2026-12-26：内置外墙层序（外层→保温→结构层）与传热系数、分层土壤初温校验
// ==========================================================================

import assert from 'node:assert/strict'
import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { johansenSoilThermal, parseObservations, scaleProject, sellersSoilResistance } from '../../server/facet-inversion.mjs'
import { createPythonBridge, lastJsonObject, splitWindowScene } from '../../server/python-bridge.mjs'
import { imageRunPruneEnabled, pruneRuns, SCENE_RUN_KINDS } from '../../server/run-retention.mjs'
import { createProjectStore } from '../../server/stream/config.mjs'
import { readTiffHeader } from '../../server/stream/rasters.mjs'
import { unreachableNonAsciiPackFile } from '../../server/stream/index.mjs'
import { canReadForwardResult, ENGINE_SOLVERS, engineProjectSection, isEngineProject, isPixelSolver, isSceneSolver, legacySolverMode, normalizeSolverMode, SOLVER_IDS, solverLabel, stringifyEngineProject } from '../../server/engine-project.mjs'
import { familyOf, MODEL_FAMILIES, solverName, temperatureSource } from '../../src/renderer/src/model-families.js'
import { createDefaultProject, normalizeProject, normalizeProjectMode, perspectiveSensorHeightError, PROJECT_MODES, projectToXml, splitVehicleObj, validateProject } from '../../src/renderer/src/project-schema.js'
import { createUnifiedProject, normalizeUnified, streamProjectToUnified, unifiedToSceneProject, unifiedToStreamScene } from '../../src/renderer/src/project-unified.js'
import { generate as checkProtocolFiles } from '../generate-engine-protocol.mjs'
// 2026-12-15：协议归一、大气范围、三尺度判据的针对性检查。
import { THREE_DIMENSIONAL_MODES } from '../../server/ascii-path.mjs'
import { ATMOSPHERE_RANGES, backgroundSoilState, brightnessTemperature, clampAtmosphereValue, methodDefault, PHOTOSYNTHESIS_CHOICES, planckRadiance } from '../../src/renderer/src/param-defaults.js'
import { methodOptionsHtml, sceneMethodSettings, soilWaterProblems, streamEnergyMethods } from '../../src/renderer/src/method-options.js'
import { bandToNm, extractPixelParameters, isThermalBand, isValidPixel } from '../run-multiscale-rt.mjs'
import { isThermalBandNm } from '../../server/scene-retrieval/observation.mjs'

// 执行服务和模型契约检查并汇总失败原因。
export async function runUnitChecks() {
  const failures = []
  let total = 0
  // 捕获单项异常，保留名称并继续其他检查。
  const run = async (name, fn) => {
    ++total
    try { await fn() } catch (error) { failures.push(`${name}: ${error.message}`) }
  }

  await run('scene defaults: new, missing and explicit control values', () => {
    const standard = { voxelCollisionOrders: 3, shortwaveScatteringOrders: 2, soilInertiaHistory: 'full', radiationSolver: 'accelerated' }
    const custom = { voxelCollisionOrders: 5, shortwaveScatteringOrders: 1, soilInertiaHistory: 'truncated', radiationSolver: 'traditional' }
    const scene = createDefaultProject(), unified = createUnifiedProject()
    const check = (project, expected) => {
      for (const [key, value] of Object.entries(expected)) assert.equal(project.configuration.control[key], value, key)
    }
    check(scene, standard)
    check(unifiedToSceneProject(unified), standard)
    const walls = scene.configuration.materials.filter(m => m.type === 'Building' && m.params.wallMode === 'wall')
    assert.ok(walls.length > 0 && walls.every(m => m.params.indoorTemperature === 22))
    for (const control of [scene.configuration.control, unified.engines.scene.control]) {
      for (const key of Object.keys(standard)) delete control[key]
    }
    check(normalizeProject(scene), standard)
    check(unifiedToSceneProject(unified), standard)
    Object.assign(scene.configuration.control, custom)
    Object.assign(unified.engines.scene.control, custom)
    check(normalizeProject(scene), custom)
    check(unifiedToSceneProject(unified), custom)
  })

  await run('B2-2 wetness pair', () => {
    // 测试中原样传递本机及显示路径。
    const store = createProjectStore({ normalizeHostPath: (x) => x, windowsPath: (x) => x })
    const good = store.sceneWarnings({ surface: {}, temperature: { mode: 'eb', energy: { stressWiltingWetness: 0.7, stressCriticalWetness: 0.9 } } })
    assert.equal(good.filter((w) => /stress(Wilting|Critical)Wetness/.test(w)).length, 0)
    const bad = store.sceneWarnings({ surface: {}, temperature: { mode: 'eb', energy: { stressWiltingWetness: 0.8, stressCriticalWetness: 0.5 } } })
    assert.ok(bad.some((w) => /stress(Wilting|Critical)Wetness/.test(w)))
  })

  // 2026-12-27：cb6f 是 STREAM 的备选，缺省仍为 collatz；三维引擎不提供，写了就回退并警告。
  await run('photosynthesisModel cb6f option', () => {
    assert.equal(methodDefault('photosynthesisModel'), 'collatz')
    const warnings = []
    assert.equal(sceneMethodSettings({ control: { photosynthesisModel: 'cb6f' } }, (w) => warnings.push(w)).control.photosynthesisModel, 'collatz')
    assert.equal(warnings.length, 1)
    assert.equal(sceneMethodSettings({ control: { photosynthesisModel: 'md12' } }).control.photosynthesisModel, 'md12')
    assert.equal(streamEnergyMethods({ photosynthesisModel: 'cb6f', cb6fVqmaxRatio: 5 }).photosynthesisModel, 'cb6f')
    assert.equal(streamEnergyMethods({}).photosynthesisModel, undefined)
    // 提取选项值，核查对外提供的方法清单。
    const values = (html) => [...html.matchAll(/value="([^"]+)"/g)].map((m) => m[1])
    assert.deepEqual(values(methodOptionsHtml('photosynthesisModel', 'collatz', {}, PHOTOSYNTHESIS_CHOICES.stream)), ['collatz', 'cb6f'])
    assert.deepEqual(values(methodOptionsHtml('photosynthesisModel', 'collatz', {}, PHOTOSYNTHESIS_CHOICES.scene)), ['collatz', 'md12'])
    assert.deepEqual(values(methodOptionsHtml('photosynthesisModel', 'md12', {}, PHOTOSYNTHESIS_CHOICES.stream)), ['collatz', 'cb6f', 'md12'])
    // 测试中原样传递本机及显示路径。
    const store = createProjectStore({ normalizeHostPath: (x) => x, windowsPath: (x) => x })
    const known = store.sceneWarnings({ surface: {}, temperature: { mode: 'eb', energy: { photosynthesisModel: 'cb6f', cb6fVqmaxRatio: 3.5 } } })
    assert.equal(known.filter((w) => /cb6f|photosynthesisModel/i.test(w)).length, 0)
  })

  await run('B2-3 observation CSV header', () => {
    const sci = parseObservations('23,leaf,temperature,3.0e+02,0.5\n24,ground,temperature,310,0.5')
    assert.equal(sci.observations.length, 2)
    assert.equal(sci.observations[0].value, 300)
    const nanRow = parseObservations('23,leaf,temperature,nan,0.5\n24,ground,temperature,310,0.5')
    assert.equal(nanRow.observations.length, 1)
    assert.equal(nanRow.observations[0].node, 24)
    const hdr = parseObservations('node,class,field,value,sigma\n23,leaf,temperature,300,0.5')
    assert.equal(hdr.observations.length, 1)
  })

  await run('B2-5 short-path directory cache', () => {
    const dir = mkdtempSync(join(tmpdir(), 'ss-中文-'))
    try {
      const f1 = join(dir, 'era5_2023_01.nc')
      const f2 = join(dir, 'era5_2023_02.nc')
      const f3 = join(dir, 'era5_2023_03.nc')
      writeFileSync(f1, '')
      writeFileSync(f2, '')
      writeFileSync(f3, '')
      const pack = join(dir, 'pack.json')
      writeFileSync(pack, JSON.stringify({ files: [{ path: 'era5_2023_01.nc' }, { path: 'era5_2023_02.nc' }, { path: 'era5_2023_03.nc' }] }))
      let calls = 0
      const bad = unreachableNonAsciiPackFile(pack, {
        // 用固定短路径记录别名查询次数。
        shortName: () => { calls += 1; return 'C:\\SHORT~1' }
      })
      assert.equal(bad, '')
      assert.equal(calls, 1, `expected 1 directory lookup, got ${calls}`)
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  await run('C2-1 unified FacetEB default couplingIterations', () => {
    const unified = normalizeUnified({
      format: 'stream-studio-project',
      schemaVersion: 2,
      engines: { scene: { enabled: true, mode: 'eFacetEB', control: {} } }
    })
    assert.equal(unified.engines.scene.control.couplingIterations, 60)
    const voxel = normalizeUnified({
      format: 'stream-studio-project',
      schemaVersion: 2,
      engines: { scene: { enabled: true, mode: 'eVoxelEB', control: {} } }
    })
    assert.equal(voxel.engines.scene.control.couplingIterations, 20)
  })

  await run('C2-2 splitVehicleObj negative indices', () => {
    const obj = [
      'g Headlight', 'v 0 0 2', 'v 1 0 2', 'v 0.5 0 2.5', 'f -3 -2 -1',
      'g Taillight', 'v 0 0 -2', 'v 1 0 -2', 'v 0.5 0 -2.5', 'f -3 -2 -1',
      'g Windows',
      'v 0 1 1', 'v 1 1 1', 'v 0.5 1.5 0.5', 'f -3 -2 -1',
      'v 0 1 -1', 'v 1 1 -1', 'v 0.5 1.5 -0.5', 'f -3 -2 -1',
      'g Body_other', 'v 99 99 99', 'v 98 98 98', 'v 97 97 97', 'f -3 -2 -1'
    ].join('\n')
    const sp = splitVehicleObj(obj)
    assert.ok(sp.split.Windows?.includes('Windows_front') && sp.split.Windows?.includes('Windows_rear'))
    assert.ok(!sp.content.includes('f -'))
  })

  await run('python-bridge async deduplication', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'ss-pybridge-'))
    const fakePy = join(dir, 'python.exe')
    writeFileSync(fakePy, '')
    try {
      let probeCalls = 0
      const bridge = createPythonBridge({
        env: { STREAM_PYTHON: fakePy },
        // 模拟耗时探测并统计实际启动次数。
        run: async () => {
          probeCalls += 1
          await new Promise((r) => setTimeout(r, 20))
          return { status: 0, stdout: '2.0.0\n', stderr: '' }
        }
      })
      const [a, b] = await Promise.all([bridge.interpreter(), bridge.interpreter()])
      assert.equal(a.executable, fakePy)
      assert.equal(b.executable, fakePy)
      assert.equal(probeCalls, 1, `concurrent probes must deduplicate, got ${probeCalls}`)
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  // C1-9：中心投影传感器高度 ≤ 0 必须被发现（validateProject 记 warning、不阻断打开；界面运行前阻断）。
  await run('C1-9 perspective sensor height', () => {
    const base = createDefaultProject()
    // 只替换传感器配置，复用其余工程字段。
    const withSensor = (sensor) => ({ ...base, configuration: { ...base.configuration, sensor: { ...base.configuration.sensor, ...sensor } } })
    for (const height of [0, -5, '']) {
      const result = validateProject(withSensor({ projection: 'perspective', height }))
      assert.ok(result.warnings.some((w) => /中心投影传感器高度/.test(w)), `height ${JSON.stringify(height)} should warn`)
      assert.ok(!result.errors.some((e) => /中心投影传感器高度/.test(e)), 'must not block opening/saving')
      assert.ok(perspectiveSensorHeightError(result.project.configuration.sensor))
    }
    const ok = validateProject(withSensor({ projection: 'perspective', height: 3000 }))
    assert.ok(!ok.warnings.some((w) => /中心投影传感器高度/.test(w)))
    // 平行投影不使用该高度，不提示。
    assert.equal(perspectiveSensorHeightError({ projection: 'parallel', height: 0 }), '')
  })

  // B2-1：三维运行的清理只动三维运行；影像运行默认不清理（需 STREAM_STUDIO_IMAGE_RUNS_PRUNE=1）。
  await run('B2-1 image runs not pruned by scene retention', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'ss-runs-'))
    try {
      // 按类型和开始时间建立最小运行清单。
      const makeRun = (name, kind, startedAt) => {
        mkdirSync(join(dir, name))
        writeFileSync(join(dir, name, 'run-manifest.json'), JSON.stringify({ kind, runId: name, status: 'completed', startedAt }))
      }
      makeRun('img-old', 'stream-image-run', '2026-01-01T00:00:00Z')
      makeRun('scene-old', 'stream-3d-run', '2026-01-02T00:00:00Z')
      makeRun('scene-new', 'stream-3d-run', '2026-01-03T00:00:00Z')
      const report = await pruneRuns({ runsDirectory: dir, keepCount: 1, kinds: SCENE_RUN_KINDS })
      const removed = report.removed.map((r) => r.dir.split(/[\\/]/).pop())
      assert.deepEqual(removed, ['scene-old'])
      assert.ok(existsSync(join(dir, 'img-old')), 'image run must survive scene pruning')
      assert.equal(imageRunPruneEnabled({}), false)
      assert.equal(imageRunPruneEnabled({ STREAM_STUDIO_IMAGE_RUNS_PRUNE: '1' }), true)
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  // 统一 7 求解器协议（protocol/engine.json → C++ / JS 一致性与 ePixelRT/ePixelEB 等别名）
  await run('unified 7-solver protocol and aliases', () => {
    assert.deepEqual(checkProtocolFiles({ check: true }), [], 'engine protocol generated files are stale')
    assert.deepEqual([...SOLVER_IDS], ['facetrt', 'faceteb', 'voxelrt', 'voxeleb', 'pixelrt', 'pixeleb', 'raytracing'])
    for (const [alias, expected] of [
      ['ePixelRT', 'pixelrt'], ['pixel-rt', 'pixelrt'], ['PixelRT', 'pixelrt'],
      ['ePixelEB', 'pixeleb'], ['pixel-eb', 'pixeleb'], ['PixelEB', 'pixeleb'],
      ['eFacetRT', 'facetrt'], ['FacetRT', 'facetrt'], ['facet-rt', 'facetrt'],
      ['eVoxelEB', 'voxeleb'], ['VoxelEB', 'voxeleb'], ['eRaytracing', 'raytracing']
    ]) {
      assert.equal(normalizeSolverMode(alias), expected, `alias ${alias}`)
    }
    assert.equal(legacySolverMode('pixelrt'), 'ePixelRT')
    assert.equal(legacySolverMode('pixeleb'), 'ePixelEB')
    assert.equal(isPixelSolver('ePixelRT'), true)
    assert.equal(isSceneSolver('ePixelRT'), false)
    assert.equal(isSceneSolver('facetrt'), true)
    assert.equal(familyOf('ePixelEB'), 'pixel')
    assert.equal(solverName('ePixelRT'), 'PixelRT')
    assert.equal(solverLabel('voxeleb'), 'VoxelEB')
    assert.equal(temperatureSource('ePixelRT'), '给定组分温度')
    assert.equal(temperatureSource('ePixelEB'), '气象驱动求解温度')
    const se = JSON.parse(stringifyEngineProject('ePixelRT', { ePixelRT: { a: 1 }, eFacetRT: { b: 2 } }))
    assert.equal(se.mode, 'pixelrt')
    assert.deepEqual(Object.keys(se.modes).sort(), ['facetrt', 'pixelrt'])
    // 引擎按文档顺序选择第一个对象；标准名不能覆盖在前的别名，数组和 null 不算对象。
    for (const { id, legacy, aliases } of ENGINE_SOLVERS) {
      const first = { source: legacy }
      const modes = { [aliases.at(-1)]: [], [legacy]: first, [id]: { source: id } }
      const warnings = []
      const saved = JSON.parse(stringifyEngineProject(legacy, modes, (message) => warnings.push(message)))
      assert.equal(warnings.length, 1)
      assert.ok(warnings[0].endsWith(`modes.${legacy}`))
      const invalidFirst = { modes: { [id]: null, [legacy]: first } }
      assert.equal(engineProjectSection(invalidFirst, id, (message) => warnings.push(message)), first)
      assert.equal(warnings.length, 2)
      assert.deepEqual(saved.modes, { [id]: first })
      for (const alias of aliases) {
        assert.equal(engineProjectSection({ modes }, alias, null), first)
        assert.deepEqual(engineProjectSection(saved, ` ${alias.toUpperCase()} `), first)
        assert.equal(engineProjectSection({ modes: { [id]: null } }, alias), undefined)
      }
    }
    assert.equal(isEngineProject({ ...se, modes: [] }), false)
    assert.equal(engineProjectSection(se, 'unknown'), undefined)
    assert.deepEqual([0, 1, 2, 6, null].map(canReadForwardResult), [true, false, true, false, false])
    assert.deepEqual(scaleProject({ modes: { 'facet-eb': { configuration: {} } } }, [], []).project.modes['facet-eb'].configuration, { soilMoistureUnit: 'm3/m3' })
  })

  // 多光谱/高光谱第一要务配置校验：400–2500 nm、512 波段、外部 SRF、PROSPECT-D Car/Anth 与大气 TOA
  await run('optical-first hyperspectral 512 bands 400-2500nm config', () => {
    const dir = mkdtempSync(join(tmpdir(), 'ss-hyper-'))
    try {
      const typeFile = join(dir, 'type.tif')
      writeFileSync(typeFile, '')
      // 测试中原样传递本机及显示路径。
      const store = createProjectStore({ normalizeHostPath: (x) => x, windowsPath: (x) => x })
      const hyperBands = Array.from({ length: 211 }, (_, i) => ({
        name: `H${i + 1}`, center: 400 + i * 10, fwhm: 10
      }))
      hyperBands[0].srf = [[395, 0], [400, 1], [405, 0]]
      const cfg = store.buildEngineConfig({
        overpass: '2020-07-01T03:00:00Z',
        surface: {
          type: { file: typeFile },
          lai: { value: 2.0 },
          car: { value: 10 },
          anth: { value: 3 }
        },
        view: { vza: { value: 0 }, vaa: { value: 0 } },
        optical: { enabled: true, nonVegetationSpectra: true, terrainSlope: true, bands: hyperBands },
        thermal: { enabled: false, bands: [] },
        atmosphere: { enabled: true, model: 'midlatitude-summer', aerosol: 'rural', waterVapor: 2.0, visibility: 23, sensorAltitude: 700000 },
        temperature: { mode: 'rt' }
      }, { outputDir: dir, dataDir: dir })
      assert.equal(cfg.optical.bands.length, 211)
      assert.equal(cfg.optical.bands[210].center, 2500)
      assert.equal(cfg.optical.bands[0].srf.length, 3)
      assert.equal(cfg.surface.car.value, 10)
      assert.equal(cfg.surface.anth.value, 3)
      assert.equal(cfg.atmosphere.enabled, true)

      const pixelSM = (soilMoisture) => store.buildEngineConfig({
        overpass: '2020-07-01T03:00:00Z',
        surface: { type: { file: typeFile }, lai: { value: 2 }, soilMoisture },
        view: { vza: { value: 0 }, vaa: { value: 0 } },
        optical: { enabled: true, bands: hyperBands.slice(1, 3) }, temperature: { mode: 'rt' }
      }, { outputDir: dir, dataDir: dir }).surface.soilMoisture.value
      for (const value of [0, 0.25, 1]) {
        assert.equal(pixelSM(value), value)
        assert.equal(pixelSM({ value }), value)
      }
      for (const value of [-0.01, 1.01, 25]) {
        assert.throws(() => pixelSM(value), /soilMoisture/)
        assert.throws(() => pixelSM({ value }), /soilMoisture/)
      }

      const tooMany = Array.from({ length: 513 }, (_, i) => ({ name: `B${i + 1}`, center: 400 + i * 4, fwhm: 4 }))
      assert.throws(() => store.buildEngineConfig({
        overpass: '2020-07-01T03:00:00Z',
        surface: { type: { file: typeFile }, lai: { value: 2.0 } },
        view: { vza: { value: 0 }, vaa: { value: 0 } },
        optical: { enabled: true, bands: tooMany },
        thermal: { enabled: false, bands: [] },
        temperature: { mode: 'rt' }
      }, { outputDir: dir, dataDir: dir }), /512/)

      assert.throws(() => store.buildEngineConfig({
        overpass: '2020-07-01T03:00:00Z',
        surface: { type: { file: typeFile }, lai: { value: 2.0 } },
        view: { vza: { value: 0 }, vaa: { value: 0 } },
        optical: { enabled: true, bands: [{ name: 'Bad', center: 2501, fwhm: 10 }] },
        thermal: { enabled: false, bands: [] },
        temperature: { mode: 'rt' }
      }, { outputDir: dir, dataDir: dir }), /2500/)
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  // 2026-12-15：审阅修复的无引擎检查——Python 输出 JSON 提取、srf 结构校验、cca/cant 别名、
  //   统一工程像元段未知字段往返（atmosphere 与三维大气分开存放）、BigTIFF 头部读取。
  await run('2026-12-15 review fixes', () => {
    assert.deepEqual(lastJsonObject('UserWarning: {x\n{"a":{"b":"}"},"c":[1]}\n'), { a: { b: '}' }, c: [1] })
    const dir = mkdtempSync(join(tmpdir(), 'ss-review-'))
    try {
      const typeFile = join(dir, 'type.tif')
      writeFileSync(typeFile, '')
      // 测试中原样传递本机及显示路径。
      const store = createProjectStore({ normalizeHostPath: (x) => x, windowsPath: (x) => x })
      // 组合待检波段与地表覆盖项，其他观测条件保持不变。
      const scene = (band, surface = {}) => ({ overpass: '2020-07-01T03:00:00Z', surface: { type: { file: typeFile }, lai: { value: 2 }, ...surface },
        view: { vza: { value: 0 }, vaa: { value: 0 } }, optical: { enabled: true, bands: [band] }, thermal: { enabled: false, bands: [] }, temperature: { mode: 'rt' } })
      const cfg = store.buildEngineConfig(scene({ name: 'B', center: 600, fwhm: 10 }, { cca: { value: 8 }, cant: { value: 2 } }), { outputDir: dir, dataDir: dir })
      assert.equal(cfg.surface.car.value, 8)
      assert.equal(cfg.surface.anth.value, 2)
      for (const srf of [[[600, 1]], [[600, -1], [610, 1]], [[600, 0], [610, 0]], [[600, 'x'], [610, 1]]])
        assert.throws(() => store.buildEngineConfig(scene({ name: 'B', center: 600, fwhm: 10, srf }), { outputDir: dir, dataDir: dir }), /srf/)
      // BigTIFF：头 16 字节 + IFD（3 个条目，值内联）
      const big = Buffer.alloc(16 + 8 + 3 * 20 + 8)
      big.write('II', 0); big.writeUInt16LE(43, 2); big.writeUInt16LE(8, 4); big.writeBigUInt64LE(16n, 8); big.writeBigUInt64LE(3n, 16)
      ;[[256, 4, 9], [257, 4, 4], [277, 3, 2]].forEach(([tag, type, value], index) => {
        const at = 24 + index * 20
        big.writeUInt16LE(tag, at); big.writeUInt16LE(type, at + 2); big.writeBigUInt64LE(1n, at + 4)
        if (type === 3) big.writeUInt16LE(value, at + 12); else big.writeUInt32LE(value, at + 12)
      })
      const bigPath = join(dir, 'big.tif')
      writeFileSync(bigPath, big)
      const header = readTiffHeader(bigPath)
      assert.equal(header.width, 9); assert.equal(header.height, 4); assert.equal(header.bands, 2)
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
    const unified = streamProjectToUnified({ overpass: '2020-07-01T03:00:00Z', atmosphere: { enabled: true, model: 'tropical' }, microwave: { enabled: true }, futureField: 1 },
      { shared: { atmosphere: { model: 'midlatitude-winter' } } })
    assert.equal(unified.shared.atmosphere.model, 'midlatitude-winter')
    const back = unifiedToStreamScene(unified)
    assert.equal(back.atmosphere.model, 'tropical')
    assert.equal(back.microwave.enabled, true)
    assert.equal(back.futureField, 1)
  })

  // 2026-12-15：工程模式按统一协议归一（标准名 / 别名 → e*）；推导出的模式表与原手写表一致。
  await run('2026-12-15 project mode protocol normalization', () => {
    for (const [input, expected] of [['facetrt', 'eFacetRT'], ['FacetRT', 'eFacetRT'], ['voxel-rt', 'eVoxelRT'], ['eVoxelEB', 'eVoxelEB'],
      ['faceteb', 'eFacetEB'], ['RayTracing', 'eRaytracing'], ['pixelrt', ''], ['bogus', '']]) assert.equal(normalizeProjectMode(input), expected, input)
    assert.deepEqual([...PROJECT_MODES].sort(), ['eFacetEB', 'eFacetRT', 'eRaytracing', 'eVoxelEB', 'eVoxelRT'])
    assert.deepEqual([...THREE_DIMENSIONAL_MODES].sort(), ['eFacetEB', 'eFacetRT', 'eRaytracing', 'eVoxelEB', 'eVoxelRT'])
    assert.equal(createDefaultProject({ mode: 'facetrt' }).mode, 'eFacetRT')
    assert.equal(normalizeProject({ mode: 'voxel-rt' }).mode, 'eVoxelRT')
    const invalid = validateProject({ ...createDefaultProject(), mode: 'nope' })
    assert.ok(invalid.warnings.some((w) => /运行模式“nope”无效/.test(w)))
    assert.ok(!validateProject({ ...createDefaultProject(), mode: 'facet-eb' }).warnings.some((w) => /运行模式/.test(w)))
    assert.deepEqual(JSON.parse(JSON.stringify(MODEL_FAMILIES)), {
      facet: { radiation: 'eFacetRT', energy: 'eFacetEB' }, voxel: { radiation: 'eVoxelRT', energy: 'eVoxelEB' },
      pixel: { radiation: 'pixel-rt', energy: 'pixel-eb' }, ray: { radiation: 'eRaytracing' } })
  })

  // 2026-12-15：大气参数范围三维 / 像元同值（0–20 g cm⁻²、0.5–200 km）；0 水汽是有效值。
  await run('2026-12-15 atmosphere ranges', () => {
    assert.equal(clampAtmosphereValue('waterVapor', 0), 0)
    assert.equal(clampAtmosphereValue('waterVapor', 25), 20)
    assert.equal(clampAtmosphereValue('waterVapor', ''), ATMOSPHERE_RANGES.waterVapor.default)
    assert.equal(clampAtmosphereValue('visibility', 0.1), 0.5)
    assert.equal(clampAtmosphereValue('visibility', 300), 200)
    const project = normalizeProject({ ...createDefaultProject(), configuration: { ...createDefaultProject().configuration, atmosphere: { enabled: true, waterVapor: 10, visibility: 100 } } })
    assert.equal(project.configuration.atmosphere.waterVapor, 10)
    assert.equal(project.configuration.atmosphere.visibility, 100)
  })

  // 2026-12-15：三尺度调度的热红外判据（μm→nm 后 > 2500 nm）与有效像元判据（VoxelRT 光学 0 = 未覆盖）。
  await run('2026-12-15 multiscale band/pixel criteria', () => {
    assert.equal(isThermalBand(2500), false)
    assert.equal(isThermalBand(2600), true)
    assert.equal(isThermalBand(10.5), true)
    assert.equal(isThermalBand(0.865), false)
    for (const [um, nm, thermal] of [[0.865, 865, false], [2.5, 2500, false], [2.501, 2501, true], [10.5, 10500, true], [50, 50000, true]]) {
      assert.equal(bandToNm(um), nm)
      assert.equal(isThermalBand(um), thermal)
      assert.equal(isThermalBandNm(nm), thermal)
    }
    for (const um of [3.8, 10.5, 12]) {
      for (const kelvin of [180, 273.15, 340]) {
        const radiance = planckRadiance(kelvin, um)
        assert.ok(Math.abs(brightnessTemperature(radiance, um) - kelvin) < 1e-10)
      }
    }
    assert.ok(Number.isNaN(brightnessTemperature(0, 10.5)))
    assert.equal(isValidPixel(0, 'optical', true), false)
    assert.equal(isValidPixel(0, 'optical'), true)
    assert.equal(isValidPixel(Number.NaN, 'optical'), false)
    assert.equal(isValidPixel(0, 'bt'), false)
    assert.equal(isValidPixel(300, 'bt'), true)
  })

  // 2026-12-16：三维 FacetEB 反演在 2.3.0+ 默认 Sellers / Johansen 土壤方法下按等效值缩放并切换为 constant（保持体积热容）。
  await run('2026-12-16 facet-inversion Sellers/Johansen scaling', () => {
    const rssEff = sellersSoilResistance(0.25, 0.45)
    const johEff = johansenSoilThermal(0.45, 0.25)
    assert.ok(Math.abs(rssEff - Math.exp(8.206 - 4.255 * (0.25 / 0.45))) < 1e-10)
    assert.ok(johEff.conductivity > 1.0 && johEff.conductivity < 2.0)
    assert.ok(Math.abs(johEff.volumetricCapacity - ((1 - 0.45) * 2e6 + 0.25 * 4.186e6)) < 1e-3)
    const seproject = {
      modes: {
        faceteb: {
          configuration: {
            materials: [
              { name: 'soil_default', type: 'Soil', params: { SMC: 0.25, Satwater: 0.45, cs: 1200 } },
              { name: 'soil_const', type: 'Soil', params: { SMC: 0.25, Satwater: 0.45, soilResistanceMethod: 'constant', rss: 600, soilThermalMethod: 'constant', lambdas: 1.2, cs: 1000, rhos: 1500 } },
              { name: 'leaf_crop', type: 'Vegetation', params: { Vcmax: 60, m: 4 } }
            ]
          }
        }
      }
    }
    const { project, touched } = scaleProject(seproject, ['surfaceResistance', 'thermalConductivity', 'vcmax'], [Math.log(0.7), Math.log(1.4), Math.log(1.2)])
    const mats = project.modes.faceteb.configuration.materials
    // 默认 Sellers/Johansen 土壤：即使未给 rss/lambdas，也应按等效值缩放并切为 constant，且 cs*rhos 保持 Johansen 体积热容
    assert.equal(mats[0].params.soilResistanceMethod, 'constant')
    assert.equal(mats[0].params.soilThermalMethod, 'constant')
    assert.ok(Math.abs(mats[0].params.rss - rssEff * 0.7) < 1e-9)
    assert.ok(Math.abs(mats[0].params.lambdas - johEff.conductivity * 1.4) < 1e-9)
    assert.ok(Math.abs(mats[0].params.cs * mats[0].params.rhos - johEff.volumetricCapacity) < 1e-3)
    assert.equal(touched.surfaceResistance[0].sourceMethod, 'sellers')
    assert.equal(touched.thermalConductivity[0].sourceMethod, 'johansen')
    // 显式 constant 土壤：直接缩放给定值，不覆盖热容
    assert.ok(Math.abs(mats[1].params.rss - 420) < 1e-9)
    assert.ok(Math.abs(mats[1].params.lambdas - 1.68) < 1e-9)
    assert.equal(mats[1].params.rhos, 1500)
    assert.equal(touched.surfaceResistance[1].sourceMethod, undefined)
    // 叶片参数照常缩放
    assert.ok(Math.abs(mats[2].params.Vcmax - 72) < 1e-9)
  })

  // 2026-12-16：无 Python 安装包下，分裂窗 C++ 回退支持直接发射率、TiRT 四组分与缺几何/发射率常数降级，并准确列出可回退任务。
  await run('2026-12-16 no-Python split-window engine fallback', async () => {
    const base = { baseDir: 'C:\\tmp', parameters: { coefficients: 'sw.json' }, inputs: { btShort: { file: 'b1.tif' }, btLong: { file: 'b2.tif' }, waterVapour: { value: 2 }, vza: { value: 10 } } }
    // 1. TiRT 四组分（缺叶片发射率自动补 0.975 并标 degraded）
    const tirt = splitWindowScene({
      ...base,
      inputs: { ...base.inputs, soilEmissivityShort: { value: 0.955 }, soilEmissivityLong: { value: 0.965 }, lai: { value: 2.0 }, sza: { value: 30 }, saa: { value: 140 }, vaa: { value: 160 } }
    })
    assert.ok(!tirt.error && tirt.scene?.inversion?.tirt)
    assert.equal(tirt.scene.inversion.tirt.leafShort.value, 0.975)
    assert.equal(tirt.scene.inversion.tirt.hotspot, 0.2)
    assert.ok(tirt.degraded.some((d) => d.code === 'leaf-emissivity-default'))
    // 2. 缺太阳几何：按常数发射率降级而非报错
    const noSun = splitWindowScene({
      ...base,
      inputs: { ...base.inputs, soilEmissivityShort: { value: 0.955 }, soilEmissivityLong: { value: 0.965 }, lai: { value: 2.0 } }
    })
    assert.ok(!noSun.error && noSun.scene?.inversion?.emissivityShort?.value === 0.97)
    assert.ok(noSun.degraded.some((d) => d.code === 'emissivity-geometry-default'))
    // 3. 完全不给发射率：按常数降级
    const noEmis = splitWindowScene(base)
    assert.ok(!noEmis.error && noEmis.scene?.inversion?.emissivityLong?.value === 0.975)
    assert.ok(noEmis.degraded.some((d) => d.code === 'emissivity-default'))
    // 4. 禁用 Python 时桥接正确报告状态、列出回退任务并生成引擎回退计划；无引擎实现的任务报清晰错误
    const bridge = createPythonBridge({ env: { STREAM_STUDIO_PYTHON_DISABLED: '1' } })
    const st = await bridge.status()
    assert.equal(st.available, false)
    assert.ok(st.engineFallbackTasks.includes('inv.split_window'))
    const taskList = await bridge.tasks()
    assert.equal(taskList.pythonAvailable, false)
    assert.ok(taskList.tasks.some((t) => t.name === 'inv.split_window' && t.engineFallback))
    const plan = await bridge.plan({
      kind: 'stream-python-request', schemaVersion: 1,
      task: 'inv.split_window', outputDir: 'C:\\tmp\\out', ...base,
      inputs: { ...base.inputs, soilEmissivityShort: { value: 0.955 }, soilEmissivityLong: { value: 0.965 }, lai: { value: 2.0 }, sza: { value: 30 }, saa: { value: 140 }, vaa: { value: 160 } }
    })
    assert.equal(plan.mode, 'engine')
    assert.ok(plan.scene?.inversion?.tirt)
    assert.ok(plan.degraded.some((d) => d.code === 'engine-fallback'))
    await assert.rejects(
      () => bridge.plan({ kind: 'stream-python-request', schemaVersion: 1, task: 'inv.lsct2', outputDir: 'C:\\tmp\\out', inputs: {}, parameters: {} }),
      (err) => err?.code === 'python-unavailable' && /STREAM_PYTHON/.test(err.message)
    )
  })

  await run('soil state: bound material wins, presets agree, unrelated spectra stay independent', () => {
    const p = createDefaultProject(), c = p.configuration, bg = c.scene.background
    const material = c.materials.find(m => m.name === bg.materialName)
    const spectrum = c.spectra.find(s => s.name === bg.spectralName)
    for (const id of ['soil_dry', 'soil_wet']) {
      const m = c.materials.find(m => m.name === id), s = c.spectra.find(s => s.name === `${id}_spectral`)
      assert.equal(s.params.SMC, m.params.SMC, id)
      assert.ok(m.params.SMC <= m.params.Satwater)
    }
    const other = structuredClone(spectrum)
    other.name = 'independent-soil'
    other.params.SMC = 0.14
    c.spectra.push(other)
    spectrum.params.SMC = 0.08
    for (const value of [0, 0.35]) {
      material.params.SMC = value
      const normalized = normalizeProject(p)
      assert.equal(extractPixelParameters(normalized).soilMoisture, value)
      assert.equal(extractPixelParameters(normalizeProject(normalized)).soilMoisture, value)
      assert.equal(normalized.configuration.spectra.find(s => s.name === bg.spectralName).params.SMC, 0.08)
      assert.equal(normalized.configuration.spectra.find(s => s.name === other.name).params.SMC, 0.14)
    }
    delete material.params.SMC
    assert.equal(extractPixelParameters(normalizeProject(p)).soilMoisture, 0.08)
    delete spectrum.params.SMC
    assert.equal(extractPixelParameters(normalizeProject(p)).soilMoisture, 0.25)
  })

  await run('soil water: saturation inherits the bound soil unless explicitly overridden', () => {
    const p = createDefaultProject(), c = p.configuration, bg = c.scene.background
    const material = c.materials.find(m => m.name === bg.materialName)
    material.params.Satwater = 0.52
    c.scene.soilWater = { enabled: true, initialTheta: [0.49, 0.32, 0.3] }
    const warnings = () => validateProject(p).warnings.filter(w => w.includes('初始含水量不能大于饱和含水量'))
    assert.equal(warnings().length, 0)
    c.scene.soilWater.saturation = 0.41
    assert.equal(warnings().length, 1)
    assert.equal(soilWaterProblems({ initialTheta: [0.44, 0.32, 0.3] }).length, 0)
    for (const energyModel of ['wood', 'photovoltaic']) {
      material.energyModel = energyModel
      material.params.SMC = 0
      assert.equal(backgroundSoilState(c).saturation, 0.45)
      assert.equal(extractPixelParameters(p).soilMoisture, 0.25)
    }
  })

  await run('soil volume fraction: project migration and RT bridge', () => {
    const p = createDefaultProject(), c = p.configuration
    const soil = c.spectra.find((s) => s.name === c.scene.background.spectralName)
    // 此处专测光谱回退的单位校验，材料显式值优先的情况另测。
    delete c.materials.find(m => m.name === c.scene.background.materialName).params.SMC
    assert.equal(c.soilMoistureUnit, 'm3/m3')
    assert.equal(soil.params.SMC, 0.25)
    for (const value of [0, 0.0025, 0.25, 1]) {
      soil.params.SMC = value
      assert.equal(extractPixelParameters(normalizeProject(p)).soilMoisture, value)
    }
    soil.params.SMC = 25
    assert.throws(() => normalizeProject(p), /SMC/)
    for (const unit of [null, '', '%']) {
      c.soilMoistureUnit = unit
      assert.throws(() => normalizeProject(p), /soilMoistureUnit/)
    }
    delete c.soilMoistureUnit
    assert.throws(() => extractPixelParameters(p), /SMC/)
    const converted = normalizeProject(p)
    assert.deepEqual(extractPixelParameters(normalizeProject(converted)).soilMoistureSource, {
      projectValue: 0.25, bridgeValue: 0.25, unit: 'm³/m³', defaulted: false, migrated: true
    })
  })

  // 2026-12-16：三维反演 soilMoisture 联动缩放 Soil 材质与 BSM 光谱 SMC，以及 scene/tower 全场景观测解析。
  await run('2026-12-16 facet-inversion soilMoisture & scene class', () => {
    // 仅用于验证旧工程导入：历史百分数不能流入新工程、求解记录或二次缩放。
    const seproject = {
      modes: {
        faceteb: {
          configuration: {
            materials: [
              { name: 'soil_pct', type: 'Soil', params: { SMC: 25, Satwater: 0.45 } },
              { name: 'soil_frac', type: 'Soil', params: { SMC: 0.25, Satwater: 0.45 } }
            ],
            spectra: [
              { name: 'soil_bsm', model: 'BSM', params: { SMC: 25 } },
              { name: 'leaf_p', model: 'Prospect', params: { Cab: 40 } }
            ]
          }
        }
      }
    }
    const { project, touched } = scaleProject(seproject, ['soilMoisture'], [Math.log(0.6)])
    const cfg = project.modes.faceteb.configuration
    assert.equal(cfg.soilMoistureUnit, 'm3/m3')
    assert.ok(Math.abs(cfg.materials[0].params.SMC - 0.15) < 1e-9)
    assert.ok(Math.abs(cfg.materials[1].params.SMC - 0.15) < 1e-9)
    assert.ok(Math.abs(cfg.spectra[0].params.SMC - 0.15) < 1e-9)
    const marked = structuredClone(seproject)
    marked.modes.faceteb.configuration.soilMoistureUnit = 'm3/m3'
    assert.throws(() => scaleProject(marked, ['soilMoisture'], [0]), /SMC|体积含水量/)
    assert.equal(scaleProject(project, ['soilMoisture'], [0]).project.modes.faceteb.configuration.spectra[0].params.SMC, cfg.spectra[0].params.SMC)
    // Sellers/Johansen 未被强行切为 constant，以便 SMC 联动驱动阻抗与热物性
    assert.equal(cfg.materials[0].params.soilResistanceMethod, undefined)
    assert.equal(touched.soilMoisture.length, 3)
    assert.ok(touched.soilMoisture.every((t) => t.original === 0.25 && Math.abs(t.value - 0.15) < 1e-9))
    // 极大倍率夹到反演上限 0.70 m³/m³
    const clamped = scaleProject(seproject, ['soilMoisture'], [Math.log(10)]).project.modes.faceteb.configuration
    assert.ok(Math.abs(clamped.materials[0].params.SMC - 0.7) < 1e-9)
    assert.ok(Math.abs(clamped.materials[1].params.SMC - 0.7) < 1e-9)
    // scene / tower / all 观测解析
    const obs = parseObservations('node,class,field,value,sigma\n23,scene,temperature,303.2,0.5\n23,tower,LE,210,15\n23,all,H,90,15')
    assert.equal(obs.warnings.length, 0)
    assert.equal(obs.observations.length, 3)
    assert.ok(obs.observations.every((o) => o.class === 'scene'))
    assert.equal(obs.observations[1].field, 'latentHeat')
    assert.equal(obs.observations[2].field, 'sensibleHeat')
  })

  await run('wall layer precedence and homogeneous defaults', () => {
    for (const mode of ['eFacetEB', 'eVoxelEB']) {
      const project = createDefaultProject({ mode })
      const wall = project.configuration.materials.find(m => m.name === 'building_surface')
      const problems = () => {
        const { errors, warnings } = validateProject(project)
        return [...errors, ...warnings].filter(t => t.includes('墙体') && t.includes(wall.name))
      }
      Object.assign(wall.params, { thickness: 0, cs: 0, rhos: 0, lambdas: 0 })
      assert.deepEqual(problems(), [])
      wall.params.layers[0].lambda = 0
      assert.equal(problems().length, 1)
      wall.params = { wallMode: 'wall', layers: [] }
      assert.deepEqual(problems(), [])
      const xml = projectToXml(project).match(/<soilSet name="building_surface">[^]*?<\/soilSet>/)[0]
      assert.match(xml, /<cs>1000<\/cs><rhos>1000<\/rhos><lambdas>1\.5<\/lambdas>/)
      assert.match(xml, /<thickness>0\.5<\/thickness><indoorTemperature>22<\/indoorTemperature>/)
      assert.doesNotMatch(xml, /<wallLayers>/)
      wall.params.cs = 0
      assert.equal(problems().length, 1)
    }
  })

  // 2026-12-26：内置外墙由外到内为外层、保温、结构层、内抹灰；分层土壤初温无效时只警告。
  await run('2026-12-26 wall layer order & soil temperature profile', () => {
    const project = createDefaultProject({ mode: 'eFacetEB' })
    // 按材料名称查找墙体配置。
    const wall = (name) => project.configuration.materials.find((m) => m.name === name).params
    // 由表面热阻和材料分层热阻计算传热系数。
    const u = (p) => 1 / (0.04 + 0.13 + p.layers.reduce((sum, l) => sum + l.thickness / l.lambda, 0))
    for (const [name, expected] of [['building_surface', 0.43], ['building_wall_etics', 0.43], ['building_wall_brick', 0.38]]) {
      const p = wall(name)
      assert.equal(p.layers.length, 4)
      assert.ok(p.layers[1].lambda < 0.05 && p.layers[2].thickness >= 0.2 && p.layers[2].rho >= 1800)
      assert.ok(Math.abs(p.layers.reduce((sum, l) => sum + l.thickness, 0) - p.thickness) < 1e-9)
      assert.ok(Math.abs(u(p) - expected) < 0.005, `${name} U = ${u(p)}`)
      assert.equal(p.indoorTemperature, 22)
    }
    // 将土温剖面经工程规范化后检查是否产生校验警告。
    const warned = (profile) => {
      const copy = structuredClone(project)
      if (profile !== undefined) copy.configuration.meteo.soilTemperatureProfile = profile
      const normalized = normalizeProject(copy)
      assert.deepEqual(normalized.configuration.meteo.soilTemperatureProfile, profile)
      return validateProject(normalized).warnings.some((w) => w.includes('soilTemperatureProfile'))
    }
    assert.equal(warned(undefined), false)
    assert.equal(warned([{ depth: 0.035, temperature: 256 }, { depth: 1.775, temperature: 279 }]), false)
    assert.equal(warned([{ depth: 0.2, temperature: 256 }, { depth: 0.1, temperature: 279 }]), true)
    assert.equal(warned([{ depth: 0.1, temperature: -17 }]), true)
    assert.equal(warned('256'), true)
  })

  return { total, failures }
}
