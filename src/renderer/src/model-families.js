// 界面按协议中的模型族与物理过程选择求解器；每个工作台独立记忆最近一次选择。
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

// 通过协议别名查模型族；未识别时返回undefined。
export function familyOf(mode) {
  return solverDescriptor(mode)?.family
}

// 优先显示协议中的标签；未知模式保留输入文本。
export function solverName(mode) {
  return solverLabel(mode)
}

// 区分能量平衡计算、给定组分温度、材质预设和纯光追。
export function temperatureSource(mode) {
  const solver = solverDescriptor(mode)
  if (!solver) return '材质预设温度'
  if (solver.id === 'raytracing') return '不求解能量平衡'
  if (solver.physics === 'eb') return '气象驱动求解温度'
  return solver.domain === 'pixel' ? '给定组分温度' : '材质预设温度'
}

// 用初始模式建立独立的族内选择记录，不写工程文件。
export function createModelSelection(initialMode) {
  const remembered = new Map()
  // 仅记录可识别求解器的界面名称，未知值不覆盖历史。
  function remember(mode) {
    const solver = solverDescriptor(mode)
    if (solver) remembered.set(solver.family, solver.ui)
  }
  remember(initialMode)
  return {
    remember,
    // 将界面名、旧名或别名转换为协议标识。
    canonicalOf(mode) { return normalizeSolverMode(mode) },
    // 优先恢复该族上次选择，否则从辐射传输开始。
    modeFor(family) { return remembered.get(family) || MODEL_FAMILIES[family]?.radiation }
  }
}
