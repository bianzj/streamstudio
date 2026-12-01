import assert from 'node:assert/strict'
import test from 'node:test'
import { fileURLToPath } from 'node:url'
import { createProjectStore } from '../server/stream/config.mjs'
import { createDefaultProject, createMaterialPresets, normalizeProject, projectToXml, validateProject } from '../src/renderer/src/project-schema.js'

test('LIBERTY is an independent pine-needle preset and survives the engine project conversion', () => {
  const spectra = createMaterialPresets().spectra
  assert.equal(spectra.find((entry) => entry.name === 'conifer_needle').model, 'Prospect')
  const pine = spectra.find((entry) => entry.name === 'pine_needle_liberty')
  assert.equal(pine?.model, 'Liberty')
  const project = createDefaultProject({ mode: 'eFacetRT' })
  const selected = project.configuration.spectra.find((entry) => entry.name === pine.name)
  selected.params.chlorophyll = 285
  assert.equal(normalizeProject(project).configuration.spectra.find((entry) => entry.name === pine.name).params.chlorophyll, 285)
  assert.match(projectToXml(project), /<spectral[^>]*name="pine_needle_liberty"[^>]*type="Liberty">[\s\S]*?<chlorophyll>285<\/chlorophyll>/)
})

test('invalid LIBERTY input and porous coverage are rejected before a run', () => {
  const project = createDefaultProject({ mode: 'eFacetRT' })
  const pine = project.configuration.spectra.find((entry) => entry.name === 'pine_needle_liberty')
  assert.ok(pine)
  pine.params.cellDiameter = 0
  pine.openness = 0.2
  const { errors } = validateProject(project)
  assert.ok(errors.some((error) => error.includes('LIBERTY') && error.includes('cellDiameter')))
  assert.ok(errors.some((error) => error.includes('开孔率') && error.includes(pine.name)))
})

test('PixelRT and PixelEB forward the needle-leaf model and reject invalid selections', () => {
  const store = createProjectStore({ normalizeHostPath: (p) => p, windowsPath: (p) => p })
  for (const mode of ['rt', 'eb']) {
    const scene = {
      overpass: '2019-07-15T04:00:00Z',
      surface: { type: { file: fileURLToPath(import.meta.url) }, lai: { value: 2 } },
      view: { vza: { value: 0 }, vaa: { value: 0 } },
      optical: { enabled: true, bands: [{ name: 'NIR', center: 850, fwhm: 10 }] },
      temperature: { mode, components: Object.fromEntries(['soilSunlit', 'soilShaded', 'leafSunlit', 'leafShaded'].map((key) => [key, { value: 300 }])),
        era5: { pack: fileURLToPath(new URL('../tests/005-modis-beijing-eb/era5/era5-pack.json', import.meta.url)) } }
    }
    const options = { outputDir: '.', dataDir: '.' }
    assert.equal(store.buildEngineConfig(scene, options).surface.needleLeafModel, undefined)
    scene.surface.needleLeafModel = 'Liberty'
    assert.equal(store.buildEngineConfig(scene, options).surface.needleLeafModel, 'Liberty')
    scene.surface.needleLeafModel = 'Prospect'
    assert.equal(store.buildEngineConfig(scene, options).surface.needleLeafModel, 'Prospect')
    scene.surface.needleLeafModel = 'Unknown'
    assert.throws(() => store.buildEngineConfig(scene, options), /needleLeafModel/)
  }
})
