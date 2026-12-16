// ==========================================================================
// 文件：tools/generate-engine-protocol.mjs
// 功能：由 protocol/engine.json 生成两处常量：C++ 头（引擎）与 JS 模块（服务端/前端），
//       使退出码、能量平衡阈值与 7 大求解器命名/别名只有一个真相，避免 JS 与 C++ 静默漂移。
// 用法：node tools/generate-engine-protocol.mjs           # 写入生成文件
//       node tools/generate-engine-protocol.mjs --check   # 只校验是否最新（测试用）
// 输出：
//   models/engine/shared/physics/engine_protocol_generated.h
//   src/renderer/src/engine-protocol.generated.js
// 约定：生成文件带 AUTO-GENERATED 头，禁止手改；改协议请改 protocol/engine.json。
// ==========================================================================

import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const PROJECT_ROOT = dirname(dirname(fileURLToPath(import.meta.url)))
export const PROTOCOL_PATH = join(PROJECT_ROOT, 'protocol', 'engine.json')
export const HEADER_PATH = join(PROJECT_ROOT, 'models', 'engine', 'shared', 'physics', 'engine_protocol_generated.h')
export const MODULE_PATH = join(PROJECT_ROOT, 'src', 'renderer', 'src', 'engine-protocol.generated.js')

const number = (value) => (Object.is(value, -0) ? '0' : String(value))
const cppStr = (value) => JSON.stringify(String(value))

// 读取并做最小校验：缺字段或类型不对直接失败，避免生成半截常量。
export function readProtocol() {
  const protocol = JSON.parse(readFileSync(PROTOCOL_PATH, 'utf8'))
  const exits = protocol.exitCodes || {}
  const energy = protocol.energyConvergence || {}
  const solvers = protocol.solvers
  const requiredExits = ['ok', 'failed', 'nonConverged', 'resources', 'initialization', 'deviceQuery', 'convergenceAborted', 'usage']
  for (const key of requiredExits) {
    if (!Number.isInteger(exits[key]) || exits[key] < 0) throw new Error(`protocol.exitCodes.${key} 必须是非负整数`)
  }
  for (const key of ['normalUnconvergedFraction', 'defaultMaxUnconvergedFraction']) {
    const value = energy[key]
    if (typeof value !== 'number' || !(value > 0) || value > 1) throw new Error(`protocol.energyConvergence.${key} 必须在 (0, 1]`)
  }
  for (const key of ['warningExitCode', 'abortExitCode']) {
    if (!Number.isInteger(energy[key])) throw new Error(`protocol.energyConvergence.${key} 必须是整数`)
  }
  if (energy.normalUnconvergedFraction > energy.defaultMaxUnconvergedFraction) {
    throw new Error('protocol: normalUnconvergedFraction 不能大于 defaultMaxUnconvergedFraction')
  }
  if (!Array.isArray(solvers) || solvers.length === 0) {
    throw new Error('protocol.solvers 必须是非空数组')
  }
  const seenIds = new Set()
  const seenAliases = new Set()
  for (const solver of solvers) {
    for (const key of ['id', 'family', 'physics', 'domain', 'label', 'legacy', 'ui']) {
      if (typeof solver?.[key] !== 'string' || !solver[key].trim()) {
        throw new Error(`protocol.solvers 项缺少字符串字段 ${key}`)
      }
    }
    if (!['scene', 'pixel'].includes(solver.domain)) {
      throw new Error(`protocol.solvers.${solver.id}.domain 须为 scene 或 pixel`)
    }
    if (seenIds.has(solver.id)) throw new Error(`protocol.solvers 重复 id: ${solver.id}`)
    seenIds.add(solver.id)
    const aliases = Array.isArray(solver.aliases) ? solver.aliases : [solver.id]
    for (const alias of aliases) {
      const lowered = String(alias).trim().toLowerCase()
      if (!lowered) continue
      if (seenAliases.has(lowered)) throw new Error(`protocol.solvers 重复别名: ${lowered}`)
      seenAliases.add(lowered)
    }
  }
  return protocol
}

// C++ 头：常量与 7 大求解器统一查找表放在 stream_engine::protocol，供引擎 CLI、seproject 与核心共用。
export function renderHeader(protocol) {
  const exits = protocol.exitCodes
  const energy = protocol.energyConvergence
  const solvers = protocol.solvers
  const solverRows = solvers.map((s) =>
    `  {${cppStr(s.id)}, ${cppStr(s.family)}, ${cppStr(s.physics)}, ${cppStr(s.domain)}, ${cppStr(s.label)}, ${cppStr(s.legacy)}},`
  )
  const idRows = solvers.map((s) => cppStr(s.id)).join(', ')
  const aliasPairs = []
  for (const s of solvers) {
    const all = new Set([s.id, s.legacy, s.label, s.ui, ...(s.aliases || [])].map((v) => String(v).trim().toLowerCase()))
    for (const alias of all) aliasPairs.push(`  {${cppStr(alias)}, ${cppStr(s.id)}},`)
  }
  const lines = [
    '// AUTO-GENERATED FILE. DO NOT EDIT.',
    '// Source: protocol/engine.json',
    '// Regenerate: node tools/generate-engine-protocol.mjs',
    '#pragma once',
    '',
    '#include <array>',
    '#include <string_view>',
    '',
    'namespace stream_engine {',
    'namespace protocol {',
    '',
    `inline constexpr int kExitOk = ${number(exits.ok)};`,
    `inline constexpr int kExitFailed = ${number(exits.failed)};`,
    `inline constexpr int kExitNonConverged = ${number(exits.nonConverged)};`,
    `inline constexpr int kExitResources = ${number(exits.resources)};`,
    `inline constexpr int kExitInitialization = ${number(exits.initialization)};`,
    `inline constexpr int kExitDeviceQuery = ${number(exits.deviceQuery)};`,
    `inline constexpr int kExitConvergenceAborted = ${number(exits.convergenceAborted)};`,
    `inline constexpr int kExitUsage = ${number(exits.usage)};`,
    '',
    `inline constexpr double kNormalUnconvergedFraction = ${number(energy.normalUnconvergedFraction)};`,
    `inline constexpr double kDefaultMaxUnconvergedFraction = ${number(energy.defaultMaxUnconvergedFraction)};`,
    `inline constexpr int kConvergenceWarningExit = ${number(energy.warningExitCode)};`,
    `inline constexpr int kConvergenceAbortExit = ${number(energy.abortExitCode)};`,
    '',
    'struct SolverDescriptor {',
    '  std::string_view id;',
    '  std::string_view family;',
    '  std::string_view physics;',
    '  std::string_view domain;',
    '  std::string_view label;',
    '  std::string_view legacy;',
    '};',
    '',
    `inline constexpr std::array<SolverDescriptor, ${solvers.length}> kSolvers = {{`,
    ...solverRows,
    '}};',
    '',
    `inline constexpr std::array<std::string_view, ${solvers.length}> kSolverIds = {${idRows}};`,
    '',
    'struct SolverAlias {',
    '  std::string_view alias;',
    '  std::string_view id;',
    '};',
    '',
    `inline constexpr std::array<SolverAlias, ${aliasPairs.length}> kSolverAliases = {{`,
    ...aliasPairs,
    '}};',
    '',
    'inline bool asciiEqualsIgnoreCase(std::string_view a, std::string_view b) noexcept {',
    '  if (a.size() != b.size()) return false;',
    '  for (std::size_t i = 0; i < a.size(); ++i) {',
    "    const char ca = (a[i] >= 'A' && a[i] <= 'Z') ? static_cast<char>(a[i] + ('a' - 'A')) : a[i];",
    "    const char cb = (b[i] >= 'A' && b[i] <= 'Z') ? static_cast<char>(b[i] + ('a' - 'A')) : b[i];",
    '    if (ca != cb) return false;',
    '  }',
    '  return true;',
    '}',
    '',
    'inline const SolverDescriptor* findSolver(std::string_view raw) noexcept {',
    '  for (const auto& pair : kSolverAliases) {',
    '    if (asciiEqualsIgnoreCase(raw, pair.alias)) {',
    '      for (const auto& solver : kSolvers) {',
    '        if (solver.id == pair.id) return &solver;',
    '      }',
    '    }',
    '  }',
    '  return nullptr;',
    '}',
    '',
    'inline std::string_view canonicalSolverMode(std::string_view raw) noexcept {',
    '  const auto* solver = findSolver(raw);',
    '  return solver ? solver->id : std::string_view{};',
    '}',
    '',
    'inline std::string_view legacySolverMode(std::string_view raw) noexcept {',
    '  const auto* solver = findSolver(raw);',
    '  return solver ? solver->legacy : std::string_view{};',
    '}',
    '',
    'inline bool isPixelSolver(std::string_view raw) noexcept {',
    '  const auto* solver = findSolver(raw);',
    '  return solver != nullptr && solver->domain == "pixel";',
    '}',
    '',
    'inline bool isSceneSolver(std::string_view raw) noexcept {',
    '  const auto* solver = findSolver(raw);',
    '  return solver != nullptr && solver->domain == "scene";',
    '}',
    '',
    '} // namespace protocol',
    '} // namespace stream_engine',
    ''
  ]
  return lines.join('\n')
}

// JS 模块：服务端与前端共用（Vite 会把它打进前端包）。
export function renderModule(protocol) {
  const exits = protocol.exitCodes
  const energy = protocol.energyConvergence
  const solvers = protocol.solvers
  const exitObject = Object.entries(exits).map(([key, value]) => `  ${key}: ${number(value)}`).join(',\n')
  const energyObject = [
    `  normalUnconvergedFraction: ${number(energy.normalUnconvergedFraction)}`,
    `  defaultMaxUnconvergedFraction: ${number(energy.defaultMaxUnconvergedFraction)}`,
    `  warningExitCode: ${number(energy.warningExitCode)}`,
    `  abortExitCode: ${number(energy.abortExitCode)}`
  ].join(',\n')
  const solverLines = solvers.map((s) => {
    const aliases = [...new Set([s.id, s.legacy, s.label, s.ui, ...(s.aliases || [])].map((v) => String(v).trim().toLowerCase()))]
    return `  Object.freeze({ id: ${JSON.stringify(s.id)}, family: ${JSON.stringify(s.family)}, physics: ${JSON.stringify(s.physics)}, domain: ${JSON.stringify(s.domain)}, label: ${JSON.stringify(s.label)}, legacy: ${JSON.stringify(s.legacy)}, ui: ${JSON.stringify(s.ui)}, aliases: Object.freeze(${JSON.stringify(aliases)}) })`
  }).join(',\n')
  const idList = solvers.map((s) => JSON.stringify(s.id)).join(', ')
  return [
    '// AUTO-GENERATED FILE. DO NOT EDIT.',
    '// Source: protocol/engine.json',
    '// Regenerate: node tools/generate-engine-protocol.mjs',
    '',
    '/** 引擎进程退出码（服务端与引擎共用同一份定义）。 */',
    'export const ENGINE_EXIT = Object.freeze({',
    exitObject,
    '})',
    '',
    '/** 能量平衡收敛判定的阈值与退出码。 */',
    'export const ENERGY_CONVERGENCE = Object.freeze({',
    energyObject,
    '})',
    '',
    '/** 统一的 7 大正向求解器元数据（Facet / Voxel / Pixel × RT / EB + RayTracing）。 */',
    'export const ENGINE_SOLVERS = Object.freeze([',
    solverLines,
    '])',
    '',
    `export const SOLVER_IDS = Object.freeze([${idList}])`,
    '',
    'const SOLVER_BY_ALIAS = new Map()',
    'for (const solver of ENGINE_SOLVERS) {',
    '  for (const alias of solver.aliases) SOLVER_BY_ALIAS.set(alias, solver)',
    '}',
    '',
    'export function solverDescriptor(mode) {',
    "  return SOLVER_BY_ALIAS.get(String(mode ?? '').trim().toLowerCase()) || null",
    '}',
    '',
    'export function normalizeSolverMode(mode) {',
    "  return solverDescriptor(mode)?.id || ''",
    '}',
    '',
    'export function legacySolverMode(mode) {',
    "  return solverDescriptor(mode)?.legacy || ''",
    '}',
    '',
    'export function solverLabel(mode) {',
    "  return solverDescriptor(mode)?.label || String(mode ?? '')",
    '}',
    '',
    'export function isPixelSolver(mode) {',
    "  return solverDescriptor(mode)?.domain === 'pixel'",
    '}',
    '',
    'export function isSceneSolver(mode) {',
    "  return solverDescriptor(mode)?.domain === 'scene'",
    '}',
    ''
  ].join('\n')
}

export function expectedFiles(protocol = readProtocol()) {
  return [
    { path: HEADER_PATH, content: renderHeader(protocol) },
    { path: MODULE_PATH, content: renderModule(protocol) }
  ]
}

// 作用：写入生成文件；--check 时只比对，返回不一致的文件列表（测试用）。
export function generate({ check = false } = {}) {
  const files = expectedFiles()
  const stale = []
  for (const file of files) {
    if (check) {
      let current = ''
      try { current = readFileSync(file.path, 'utf8') } catch {}
      if (current !== file.content) stale.push(resolve(file.path))
    } else {
      writeFileSync(file.path, file.content, 'utf8')
    }
  }
  return stale
}

if (process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url))) {
  const check = process.argv.includes('--check')
  const stale = generate({ check })
  if (check) {
    if (stale.length) {
      console.error('engine protocol 生成文件不是最新：\n' + stale.map((path) => '  ' + path).join('\n'))
      console.error('请运行：node tools/generate-engine-protocol.mjs')
      process.exit(1)
    }
    console.log('engine protocol: OK')
  } else {
    console.log('engine protocol: 已生成 ' + expectedFiles().map((file) => file.path).join(', '))
  }
}
