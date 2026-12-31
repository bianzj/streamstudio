// ==========================================================================
// 文件：tools/scene-retrieval.mjs
// 功能：三维场景驱动多尺度反演的命令行入口（server/scene-retrieval/index.mjs）。
// 用法：
//   node tools/scene-retrieval.mjs run  <retrieval-config.json> [--out <dir>] [--backend gpu|cpu|auto]
//   node tools/scene-retrieval.mjs osse <osse-config.json>      [--out <dir>] [--backend gpu|cpu|auto]
//   配置格式见 docs/scene-retrieval.md。结果目录里有 retrieval.json（或 osse.json）与全部产品。
// ==========================================================================
import { resolve } from 'node:path'
import { readRetrievalConfig, runSceneRetrieval, runSceneRetrievalOsse } from '../server/scene-retrieval/index.mjs'

const [command, configPath, ...rest] = process.argv.slice(2)
if (!['run', 'osse'].includes(command) || !configPath) {
  console.log('用法：node tools/scene-retrieval.mjs run|osse <config.json> [--out <dir>] [--backend gpu|cpu|auto]')
  process.exit(command ? 64 : 0)
}
const controller = new AbortController()
process.on('SIGINT', () => controller.abort())
// 将带有时间标记的反演进度输出到控制台。
const log = (text) => console.log(`[${new Date().toISOString().slice(11, 19)}] ${text}`)
try {
  const config = readRetrievalConfig(resolve(configPath))
  for (let i = 0; i < rest.length; i += 2) {
    const [flag, value] = [rest[i], rest[i + 1]]
    if (flag === '--out' && value && !value.startsWith('--')) config.outputDir = resolve(value)
    else if (flag === '--backend' && ['gpu', 'cpu', 'auto'].includes(value)) config.backend = value
    else throw new Error(`不支持或缺少参数值：${flag}`)
  }
  if (command === 'osse') {
    const osse = await runSceneRetrievalOsse(config, { log, signal: controller.signal })
    // 退出码按参数恢复判据（预设真值 vs 反演结果）；旧的自洽检查（覆盖率、χ²）仍写在 osse.json 的 passed / checks。
    process.exitCode = osse.recoveryPassed ? 0 : 1
  } else {
    const { summary } = await runSceneRetrieval(config, { log, signal: controller.signal })
    process.exitCode = ({ converged: 0, completed: 0, stopped: 130, degraded: 3, 'degraded-pixel-only': 3 })[summary.status] ?? 2
  }
} catch (error) {
  console.error(`失败：${error.message}`)
  process.exitCode = 2
}
