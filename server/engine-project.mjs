import {
  ENGINE_SOLVERS,
  SOLVER_IDS,
  isPixelSolver,
  isSceneSolver,
  legacySolverMode,
  normalizeSolverMode,
  solverLabel
} from '../src/renderer/src/engine-protocol.generated.js'

export const SEPROJECT_FILE = 'seproject.json'
export const SEPROJECT_FORMAT = 'stream-engine-project'

export {
  ENGINE_SOLVERS,
  SOLVER_IDS,
  isPixelSolver,
  isSceneSolver,
  legacySolverMode,
  normalizeSolverMode,
  solverLabel
}

// 三维场景工程与引擎输入同名（stream-engine-project），按结构区分：引擎输入有 modes 对象、没有 configuration。
export function isEngineProject(document) {
  return document?.format === SEPROJECT_FORMAT && Boolean(document.modes) && typeof document.modes === 'object' && !document.configuration
}

// 统一将顶层 mode 与 modes 的键名规范化为 7 大求解器小写标准名（接受 ePixelRT / eFacetRT 等别名）。
export function stringifyEngineProject(mode, modes) {
  const canonicalMode = normalizeSolverMode(mode) || String(mode ?? '')
  const normalizedModes = {}
  for (const [key, value] of Object.entries(modes || {})) {
    normalizedModes[normalizeSolverMode(key) || key] = value
  }
  return JSON.stringify({ format: SEPROJECT_FORMAT, schemaVersion: 1, mode: canonicalMode, modes: normalizedModes }, null, 2) + '\n'
}
