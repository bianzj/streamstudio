// ==========================================================================
// 文件：src/renderer/src/energy-convergence.js
// 功能：能量平衡收敛判定的共享常量与显示工具。阈值不在此定义，而是来自
//       protocol/engine.json 生成的 engine-protocol.generated.js（与 C++ 同源）。
// 主要导出：
//   NORMAL_UNCONVERGED_FRACTION / DEFAULT_MAX_UNCONVERGED_FRACTION —— 阈值
//   isMaxUnconvergedFraction(value) —— 校验用户输入（1%–100%）
//   convergencePercent(value) —— 百分比显示（去掉多余的 0）
// 与其他文件：server/stream/config.mjs、server/stream/index.mjs、workspace.js、main.js 引用。
// ==========================================================================

import { ENERGY_CONVERGENCE } from './engine-protocol.generated.js'

export const NORMAL_UNCONVERGED_FRACTION = ENERGY_CONVERGENCE.normalUnconvergedFraction
export const DEFAULT_MAX_UNCONVERGED_FRACTION = ENERGY_CONVERGENCE.defaultMaxUnconvergedFraction

// 按比例而非百分数校验上限；区间含正常阈值和1。
export const isMaxUnconvergedFraction = (value) =>
  typeof value === 'number' && value >= NORMAL_UNCONVERGED_FRACTION && value <= 1

// 换算为本地化百分数，最多保留四位小数。
export function convergencePercent(value) {
  return `${(value * 100).toLocaleString(undefined, { maximumFractionDigits: 4 })}%`
}
