// ==========================================================================
// 文件：tools/test-engine-protocol.mjs
// 功能：校验“引擎协议单一真相”：protocol/engine.json 与两份生成文件（C++ 头、JS 模块）一致，
//       且 JS 侧常量的取值与 JSON 相同。任何手改生成文件、或改了 JSON 忘记重新生成，都会失败。
// 用法：node --test tools/test-engine-protocol.mjs（已纳入 npm test）
// ==========================================================================

import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync } from 'node:fs'
import { ENERGY_CONVERGENCE, ENGINE_EXIT } from '../src/renderer/src/engine-protocol.generated.js'
import { MODULE_PATH, HEADER_PATH, PROTOCOL_PATH, expectedFiles, generate } from './generate-engine-protocol.mjs'

test('生成文件与 protocol/engine.json 一致（未手改、未过期）', () => {
  assert.deepEqual(generate({ check: true }), [], '生成文件不是最新：运行 node tools/generate-engine-protocol.mjs')
})

test('JS 模块导出的退出码与 JSON 完全一致', () => {
  const protocol = JSON.parse(readFileSync(PROTOCOL_PATH, 'utf8'))
  assert.deepEqual({ ...ENGINE_EXIT }, protocol.exitCodes)
})

test('JS 模块导出的收敛阈值与 JSON 完全一致', () => {
  const protocol = JSON.parse(readFileSync(PROTOCOL_PATH, 'utf8'))
  assert.deepEqual({ ...ENERGY_CONVERGENCE }, protocol.energyConvergence)
})

test('C++ 头包含全部退出码与阈值常量', () => {
  const header = readFileSync(HEADER_PATH, 'utf8')
  for (const name of ['kExitOk', 'kExitFailed', 'kExitNonConverged', 'kExitResources', 'kExitInitialization',
    'kExitDeviceQuery', 'kExitConvergenceAborted', 'kExitUsage',
    'kNormalUnconvergedFraction', 'kDefaultMaxUnconvergedFraction', 'kConvergenceWarningExit', 'kConvergenceAbortExit']) {
    assert.match(header, new RegExp(`inline constexpr [a-z]+ ${name} = `), `缺少常量 ${name}`)
  }
})

test('两份生成文件的路径在仓库内且可读', () => {
  assert.match(HEADER_PATH, /engine_protocol_generated\.h$/)
  assert.match(MODULE_PATH, /engine-protocol\.generated\.js$/)
  assert.ok(expectedFiles().every((file) => file.content.length > 100))
})
