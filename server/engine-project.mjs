// 服务端工程协议：统一场景、影像与反演对同一 modes 配置段的选择和写回。
import {
  ENGINE_EXIT,
  ENGINE_SOLVERS,
  SOLVER_IDS,
  isPixelSolver,
  isSceneSolver,
  legacySolverMode,
  normalizeSolverMode,
  solverDescriptor,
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
  solverDescriptor,
  solverLabel
}

// 引擎配置段必须是 JSON 对象；数组和 null 不能遮住后面的合法别名。
const isSection = (value) => value !== null && typeof value === 'object' && !Array.isArray(value)

// 三维场景工程与引擎输入同名（stream-engine-project），按结构区分：引擎输入有 modes 对象、没有 configuration。
export function isEngineProject(document) {
  return document?.format === SEPROJECT_FORMAT && isSection(document.modes) && !document.configuration
}

// 与 shared/io/seproject.cpp 的 readSeProjectMode 一致：按文档顺序取首个对象，不能优先取标准拼写。
// 未识别的扩展键保留原名；写回时即使值无效也不静默删除，留给引擎校验。
function canonicalSections(modes, warn, requestedId) {
  const sections = Object.create(null)
  const names = Object.create(null)
  for (const [name, value] of Object.entries(modes ?? {})) {
    const id = normalizeSolverMode(name) || name
    if (requestedId && id !== requestedId) continue
    ;(names[id] ??= []).push(name)
    if (!isSection(sections[id])) sections[id] = value
  }
  // 无效别名也计入冲突；只有找到可用对象时才按模式汇总一次警告。
  for (const [id, keys] of Object.entries(names)) {
    if (keys.length < 2 || !isSection(sections[id])) continue
    const selected = keys.find((key) => isSection(modes[key]))
    warn?.(`模式 ${id} 的配置重复（${keys.join('、')}），沿用首个有效对象 modes.${selected}`)
  }
  return sections
}

// 返回原配置对象的引用，允许反演在工程副本中更新它；未知模式或缺少有效段时返回 undefined。
export function engineProjectSection(project, mode, warn = console.warn) {
  const id = normalizeSolverMode(mode)
  if (!id || !isSection(project?.modes)) return undefined
  const section = canonicalSections(project.modes, warn, id)[id]
  return isSection(section) ? section : undefined
}

// 正向反演可以读取未完全收敛的节点，但中止、超时和其他错误不能作为可用结果。
export function canReadForwardResult(code) {
  return code === ENGINE_EXIT.ok || code === ENGINE_EXIT.nonConverged
}

// 统一将顶层 mode 与 modes 的键名规范化为 7 大求解器小写标准名（接受 ePixelRT / eFacetRT 等别名）。
export function stringifyEngineProject(mode, modes, warn = console.warn) {
  const canonicalMode = normalizeSolverMode(mode) || String(mode ?? '')
  const normalizedModes = canonicalSections(modes, warn)
  return JSON.stringify({ format: SEPROJECT_FORMAT, schemaVersion: 1, mode: canonicalMode, modes: normalizedModes }, null, 2) + '\n'
}
