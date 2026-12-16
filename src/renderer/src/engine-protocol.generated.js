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

/** 统一的 7 大正向求解器元数据（Facet / Voxel / Pixel × RT / EB + RayTracing）。 */
export const ENGINE_SOLVERS = Object.freeze([
  Object.freeze({ id: "facetrt", family: "facet", physics: "rt", domain: "scene", label: "FacetRT", legacy: "eFacetRT", ui: "eFacetRT", aliases: Object.freeze(["facetrt","efacetrt","facet-rt"]) }),
  Object.freeze({ id: "faceteb", family: "facet", physics: "eb", domain: "scene", label: "FacetEB", legacy: "eFacetEB", ui: "eFacetEB", aliases: Object.freeze(["faceteb","efaceteb","facet-eb"]) }),
  Object.freeze({ id: "voxelrt", family: "voxel", physics: "rt", domain: "scene", label: "VoxelRT", legacy: "eVoxelRT", ui: "eVoxelRT", aliases: Object.freeze(["voxelrt","evoxelrt","voxel-rt"]) }),
  Object.freeze({ id: "voxeleb", family: "voxel", physics: "eb", domain: "scene", label: "VoxelEB", legacy: "eVoxelEB", ui: "eVoxelEB", aliases: Object.freeze(["voxeleb","evoxeleb","voxel-eb"]) }),
  Object.freeze({ id: "pixelrt", family: "pixel", physics: "rt", domain: "pixel", label: "PixelRT", legacy: "ePixelRT", ui: "pixel-rt", aliases: Object.freeze(["pixelrt","epixelrt","pixel-rt"]) }),
  Object.freeze({ id: "pixeleb", family: "pixel", physics: "eb", domain: "pixel", label: "PixelEB", legacy: "ePixelEB", ui: "pixel-eb", aliases: Object.freeze(["pixeleb","epixeleb","pixel-eb"]) }),
  Object.freeze({ id: "raytracing", family: "ray", physics: "rt", domain: "scene", label: "RayTracing", legacy: "eRaytracing", ui: "eRaytracing", aliases: Object.freeze(["raytracing","eraytracing","ray-tracing"]) })
])

export const SOLVER_IDS = Object.freeze(["facetrt", "faceteb", "voxelrt", "voxeleb", "pixelrt", "pixeleb", "raytracing"])

const SOLVER_BY_ALIAS = new Map()
for (const solver of ENGINE_SOLVERS) {
  for (const alias of solver.aliases) SOLVER_BY_ALIAS.set(alias, solver)
}

export function solverDescriptor(mode) {
  return SOLVER_BY_ALIAS.get(String(mode ?? '').trim().toLowerCase()) || null
}

export function normalizeSolverMode(mode) {
  return solverDescriptor(mode)?.id || ''
}

export function legacySolverMode(mode) {
  return solverDescriptor(mode)?.legacy || ''
}

export function solverLabel(mode) {
  return solverDescriptor(mode)?.label || String(mode ?? '')
}

export function isPixelSolver(mode) {
  return solverDescriptor(mode)?.domain === 'pixel'
}

export function isSceneSolver(mode) {
  return solverDescriptor(mode)?.domain === 'scene'
}
