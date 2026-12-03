export const SEPROJECT_FILE = 'seproject.json'
export const SEPROJECT_FORMAT = 'stream-engine-project'

// 三维场景工程与引擎输入同名（stream-engine-project），按结构区分：引擎输入有 modes 对象、没有 configuration。
export function isEngineProject(document) {
  return document?.format === SEPROJECT_FORMAT && Boolean(document.modes) && typeof document.modes === 'object' && !document.configuration
}

export function stringifyEngineProject(mode, modes) {
  return JSON.stringify({ format: SEPROJECT_FORMAT, schemaVersion: 1, mode, modes }, null, 2) + '\n'
}
