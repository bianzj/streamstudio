// AUTO-GENERATED FILE. DO NOT EDIT.
// Source: protocol/engine.json
// Regenerate: node tools/generate-engine-protocol.mjs

/** 引擎进程退出码（服务端与引擎共用同一份定义）。 */
export const ENGINE_EXIT = Object.freeze({
  ok: 0,
  failed: 1,
  nonConverged: 2,
  resources: 3,
  initialization: 4,
  deviceQuery: 5,
  convergenceAborted: 6,
  usage: 64
})

/** 能量平衡收敛判定的阈值与退出码。 */
export const ENERGY_CONVERGENCE = Object.freeze({
  normalUnconvergedFraction: 0.01,
  defaultMaxUnconvergedFraction: 0.5,
  warningExitCode: 2,
  abortExitCode: 6
})
