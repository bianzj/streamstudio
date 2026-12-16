// Solver IDs are persisted by each workbench. Family preferences are UI-only,
// so opening a project never needs to alter its format or its saved configuration.
// Canonical solver metadata comes from protocol/engine.json (engine-protocol.generated.js).
import { ENGINE_SOLVERS, normalizeSolverMode, solverDescriptor, solverLabel } from './engine-protocol.generated.js'

// 2026-12-15：由统一协议推导（不再手写求解器列表）：family → { radiation: RT 求解器的 ui 名, energy: EB 求解器的 ui 名 }，
//   结果与原手写表相同（facet/voxel 用 e* 名、pixel 用 pixel-rt/pixel-eb、ray 只有 radiation）。
export const MODEL_FAMILIES = Object.freeze(ENGINE_SOLVERS.reduce((families, solver) => {
  const slot = solver.physics === 'eb' ? 'energy' : 'radiation'
  families[solver.family] = { ...(families[solver.family] || {}), [slot]: solver.ui }
  return families
}, {}))

export function familyOf(mode) {
  return solverDescriptor(mode)?.family
}

export function solverName(mode) {
  return solverLabel(mode)
}

export function temperatureSource(mode) {
  const solver = solverDescriptor(mode)
  if (!solver) return '材质预设温度'
  if (solver.id === 'raytracing') return '不求解能量平衡'
  if (solver.physics === 'eb') return '气象驱动求解温度'
  return solver.domain === 'pixel' ? '给定组分温度' : '材质预设温度'
}

export function createModelSelection(initialMode) {
  const remembered = new Map()
  function remember(mode) {
    const solver = solverDescriptor(mode)
    if (solver) remembered.set(solver.family, solver.ui)
  }
  remember(initialMode)
  return {
    remember,
    canonicalOf(mode) { return normalizeSolverMode(mode) },
    modeFor(family) { return remembered.get(family) || MODEL_FAMILIES[family]?.radiation }
  }
}
