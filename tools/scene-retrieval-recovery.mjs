// ==========================================================================
// 文件：tools/scene-retrieval-recovery.mjs
// 功能：三维场景反演的标准测试流程——参数恢复测试（模拟数据 + 小误差）。
//   每个算例：同一引擎按预设真值生成合成观测，加小噪声（光学 σ = max(0.002, 1% 反射率)，热红外 0.1 K），
//   用缺省方法（可微神经代理，只用代理，不跑有限差分）反演，只比较预设真值与反演结果（判据见
//   server/scene-retrieval/index.mjs 的 RECOVERY_CRITERIA，说明见 docs/scene-retrieval.md 第 5 节）。
// 用法：node tools/scene-retrieval-recovery.mjs [算例名 …] [--out <dir>]
//   算例在 tests/013-scene-retrieval/recovery/*.json；缺省全部运行，输出 .test/scene-retrieval-recovery/<算例>/。
// 退出码：0 全部通过，1 有算例未通过，2 运行失败。
// ==========================================================================
import { readdirSync, writeFileSync, mkdirSync } from 'node:fs'
import { basename, join, resolve } from 'node:path'
import { readRetrievalConfig, runSceneRetrievalOsse } from '../server/scene-retrieval/index.mjs'

const root = resolve(import.meta.dirname, '..')
const caseDir = join(root, 'tests', '013-scene-retrieval', 'recovery')
const args = process.argv.slice(2)
let outRoot = join(root, '.test', 'scene-retrieval-recovery')
const wanted = []
for (let i = 0; i < args.length; i += 1) {
  if (args[i] === '--out') outRoot = resolve(args[++i])
  else wanted.push(args[i])
}
const cases = readdirSync(caseDir).filter((f) => f.endsWith('.json')).map((f) => basename(f, '.json'))
  .filter((name) => !wanted.length || wanted.includes(name))
if (!cases.length) { console.error(`没有算例（${caseDir}）`); process.exit(2) }

// 给整批恢复实验的进度附加时间戳。
const log = (text) => console.log(`[${new Date().toISOString().slice(11, 19)}] ${text}`)
const results = []
let failed = false, crashed = false
for (const name of cases) {
  const config = readRetrievalConfig(join(caseDir, `${name}.json`))
  config.outputDir = join(outRoot, name)
  log(`==== ${name}`)
  const started = Date.now()
  try {
    // 缩进单个试验内部的运行日志。
    const osse = await runSceneRetrievalOsse(config, { log: (t) => log(`  ${t}`) })
    const seconds = (Date.now() - started) / 1000
    results.push({ name, passed: osse.recoveryPassed === true, seconds, runs: osse.runs, method: osse.method, recovery: osse.recovery })
    if (!osse.recoveryPassed) failed = true
  } catch (error) {
    crashed = true
    results.push({ name, passed: false, error: error.message })
    log(`  失败：${error.message}`)
  }
}

console.log('\n参数恢复测试汇总（预设真值 vs 反演结果）')
for (const r of results) {
  if (r.error) { console.log(`  ${r.name}: 运行失败 — ${r.error}`); continue }
  const methods = Object.entries(r.method || {}).filter(([k]) => !/Jacobian$/.test(k)).map(([k, v]) => `${k}=${v}`).join('，')
  console.log(`  ${r.name}: ${r.passed ? '通过' : '未通过'}（${r.runs} 次引擎运行，${r.seconds.toFixed(0)} s，方法 ${methods}）`)
  for (const [stage, rec] of Object.entries(r.recovery || {})) for (const [type, v] of Object.entries(rec.byType)) {
    const rel = v.criterion.kind === 'relative'
    // 按验收类型显示相对百分比或绝对误差。
    const fmt = (e) => (rel ? `${(100 * e).toFixed(1)}%` : `${e.toFixed(3)}${v.criterion.unit ? ` ${v.criterion.unit}` : ''}`)
    console.log(`    ${stage}.${type}（${v.count}）误差中位 ${fmt(v.medianError)}、最大 ${fmt(v.maxError)}；判据 ${fmt(v.criterion.median)}/${fmt(v.criterion.max)}；恢复率中位 ${Number(v.medianRecovery).toFixed(2)} — ${v.passed === null ? '不可辨识（只报告）' : v.passed ? '通过' : '未通过'}`)
  }
}
mkdirSync(outRoot, { recursive: true })
writeFileSync(join(outRoot, 'summary.json'), JSON.stringify({ kind: 'stream-scene-retrieval-recovery', date: new Date().toISOString(), results }, null, 1), 'utf8')
process.exit(crashed ? 2 : failed ? 1 : 0)
