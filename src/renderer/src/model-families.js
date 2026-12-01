// Solver IDs are persisted by each workbench. Family preferences are UI-only,
// so opening a project never needs to alter its format or its saved configuration.
export const MODEL_FAMILIES = {
  facet: { radiation: 'eFacetRT', energy: 'eFacetEB' },
  voxel: { radiation: 'eVoxelRT', energy: 'eVoxelEB' },
  pixel: { radiation: 'pixel-rt', energy: 'pixel-eb' },
  ray: { radiation: 'eRaytracing' }
}

export function familyOf(mode) {
  return Object.keys(MODEL_FAMILIES).find((key) => {
    const model = MODEL_FAMILIES[key]
    return model.radiation === mode || (model.energy && model.energy === mode)
  })
}

export function solverName(mode) {
  if (mode === 'pixel-eb') return 'PixelEB'
  if (mode === 'pixel-rt') return 'PixelRT'
  if (mode === 'eRaytracing') return 'RayTracing'
  return mode.replace(/^e/, '')
}

export function temperatureSource(mode) {
  if (mode === 'eRaytracing') return '不求解能量平衡'
  if (mode === MODEL_FAMILIES[familyOf(mode)]?.energy) return '气象驱动求解温度'
  return mode === 'pixel-rt' ? '给定组分温度' : '材质预设温度'
}

export function createModelSelection(initialMode) {
  const remembered = new Map()
  function remember(mode) {
    const family = familyOf(mode)
    if (family) remembered.set(family, mode)
  }
  remember(initialMode)
  return {
    remember,
    modeFor(family) { return remembered.get(family) || MODEL_FAMILIES[family]?.radiation }
  }
}
