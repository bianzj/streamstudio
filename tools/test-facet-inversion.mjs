// 三维 FacetEB 参数反演（server/facet-inversion.mjs）中不需要引擎的部分：观测解析、工程缩放、线性代数、合成观测。
// 运行：node --test tools/test-facet-inversion.mjs
import assert from 'node:assert/strict'
import { test } from 'node:test'
import { inverse, parseObservations, scaleProject, solve, syntheticObservations } from '../server/facet-inversion.mjs'

test('observations: CSV with header, aliases, default sigma; bad rows are skipped with warnings', () => {
  const { observations, warnings } = parseObservations('# comment\nnode,class,field,value,sigma\n23,leaf,temperature,301.5,0.2\n24,soil,LE,120,\nDOY214_12-20,ground,g,80,5\n23,roof,temperature,300,1\n23,leaf,T,abc,1\n')
  assert.equal(observations.length, 3)
  assert.deepEqual(observations[0], { node: 23, class: 'leaf', field: 'temperature', value: 301.5, sigma: 0.2 })
  assert.equal(observations[1].class, 'ground')
  assert.equal(observations[1].field, 'latentHeat')
  assert.equal(observations[1].sigma, 20)                       // flux default
  assert.equal(observations[2].node, 'DOY214_12-20')            // time token kept as text
  assert.equal(observations[2].field, 'surfaceHeatFlux')
  assert.equal(warnings.length, 2)
  // headerless CSV and arrays
  assert.equal(parseObservations('23,leaf,temperature,300').observations[0].sigma, 0.5)
  assert.equal(parseObservations([{ node: 1, class: 'leaf', field: 'sensibleHeat', value: 10 }]).observations.length, 1)
  assert.equal(parseObservations(42).observations.length, 0)
})

test('scaleProject multiplies leaf and soil materials only, without touching the input', () => {
  const seproject = { modes: { faceteb: { configuration: { materials: [
    { name: 'leaf', type: 'Vegetation', energyModel: '', params: { Vcmax: 60, m: 4 } },
    { name: 'wood', type: 'Vegetation', energyModel: 'wood', params: { rss: 1e9, lambdas: 0.14 } },
    { name: 'soil', type: 'Soil', params: { rss: 2000, lambdas: 1 } },
    { name: 'ship', type: 'Ship', params: { rss: 4000, lambdas: 10 } }] } } } }
  const { project, touched } = scaleProject(seproject, ['vcmax', 'surfaceResistance', 'thermalConductivity'], [Math.log(1.5), Math.log(0.5), 0])
  const m = Object.fromEntries(project.modes.faceteb.configuration.materials.map((x) => [x.name, x.params]))
  assert.ok(Math.abs(m.leaf.Vcmax - 90) < 1e-9)
  assert.equal(m.leaf.m, 4)
  assert.equal(m.wood.rss, 1e9)
  assert.ok(Math.abs(m.soil.rss - 1000) < 1e-9)
  assert.equal(m.ship.rss, 4000)
  assert.equal(seproject.modes.faceteb.configuration.materials[0].params.Vcmax, 60)
  assert.deepEqual(touched.vcmax.map((x) => x.material), ['leaf'])
  assert.throws(() => scaleProject({ modes: {} }, ['vcmax'], [0]), /faceteb/)
})

test('linear algebra: solve and inverse with pivoting', () => {
  const A = [[0, 2, 1], [1, 1, 0], [3, 0, 1]]
  const x = solve(A, [5, 3, 6])
  ;[[0, 2, 1], [1, 1, 0], [3, 0, 1]].forEach((row, i) => assert.ok(Math.abs(row.reduce((s, v, j) => s + v * x[j], 0) - [5, 3, 6][i]) < 1e-12))
  const inv = inverse([[4, 1], [1, 3]])
  assert.ok(Math.abs(inv[0][0] - 3 / 11) < 1e-12 && Math.abs(inv[0][1] + 1 / 11) < 1e-12)
  assert.throws(() => solve([[1, 2], [2, 4]], [1, 2]), /奇异/)
})

test('synthetic observations are reproducible and use the requested sigma', () => {
  const run = { nodes: [{ node: 23, means: { leaf: { temperature: 300 }, ground: { temperature: 310 } } }] }
  const specs = [{ class: 'leaf', field: 'temperature', sigma: 0.3 }, { class: 'ground', field: 'temperature', sigma: 0.5 }]
  const a = syntheticObservations(run, specs, 5), b = syntheticObservations(run, specs, 5), c = syntheticObservations(run, specs, 6)
  assert.deepEqual(a, b)
  assert.notDeepEqual(a, c)
  assert.equal(a.length, 2)
  assert.ok(Math.abs(a[0].value - 300) < 0.3 * 6 && a[1].sigma === 0.5)
})
