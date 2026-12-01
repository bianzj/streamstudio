// ==========================================================================
// 文件：tools/generate-engine-protocol.mjs
// 功能：由 protocol/engine.json 生成两处常量：C++ 头（引擎）与 JS 模块（服务端/前端），
//       使退出码与能量平衡阈值只有一个真相，避免 JS 与 C++ 各写一份后静默漂移。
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

// 读取并做最小校验：缺字段或类型不对直接失败，避免生成半截常量。
export function readProtocol() {
  const protocol = JSON.parse(readFileSync(PROTOCOL_PATH, 'utf8'))
  const exits = protocol.exitCodes || {}
  const energy = protocol.energyConvergence || {}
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
  return protocol
}

// C++ 头：常量放在 stream_engine::protocol，供 energy_convergence.h 等别名引用。
export function renderHeader(protocol) {
  const exits = protocol.exitCodes
  const energy = protocol.energyConvergence
  const lines = [
    '// AUTO-GENERATED FILE. DO NOT EDIT.',
    '// Source: protocol/engine.json',
    '// Regenerate: node tools/generate-engine-protocol.mjs',
    '#pragma once',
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
  const exitObject = Object.entries(exits).map(([key, value]) => `  ${key}: ${number(value)}`).join(',\n')
  const energyObject = [
    `  normalUnconvergedFraction: ${number(energy.normalUnconvergedFraction)}`,
    `  defaultMaxUnconvergedFraction: ${number(energy.defaultMaxUnconvergedFraction)}`,
    `  warningExitCode: ${number(energy.warningExitCode)}`,
    `  abortExitCode: ${number(energy.abortExitCode)}`
  ].join(',\n')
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
