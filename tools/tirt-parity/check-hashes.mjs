#!/usr/bin/env node
// ==========================================================================
// 文件：tools/tirt-parity/check-hashes.mjs（2026-12-06，审计 A4）
// 功能：只读核对 TiRT 对照参考文件的来源是否仍是当前的 TiRT：读 models/engine/tests/stream/data/tirt_parity_t*.txt 文件头
//   （tools/tirt-parity/tirt_provenance.py 写的 "# tirt-commit"、"# tirt-worktree"、"# sha256 <相对路径> <哈希>"），
//   逐个计算 TiRT 目录下对应文件的 SHA-256 比对。
// 判定：TiRT 目录不存在 → 跳过（退出码 0，打印 SKIP）；任何一个文件的哈希不一致、文件已不存在、参考文件没有 sha256 行
//   或缺 tirt-commit 行（旧格式）→ 失败（退出码 1），提示用 generate_tN.py 重新生成该批参考值并重跑对照。
//   记录的提交号与 TiRT 当前 HEAD 不同但哈希全部一致时只提示，不算失败（依赖文件没有变）。
// 用法：node tools/tirt-parity/check-hashes.mjs [--tirt <TiRT 目录>]；目录缺省取环境变量 STREAM_TIRT_ROOT，再缺省 C:\work\tirt。
// 说明：不写任何文件，不调用 Python；读 TiRT 的 git HEAD 只读 .git 下的文本文件。
// ==========================================================================
import { createHash } from 'node:crypto'
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..')
const args = process.argv.slice(2)
const flag = args.indexOf('--tirt')
// 优先使用环境变量指定的 TiRT 参照源码目录。
export const tirtRoot = () => resolve(process.env.STREAM_TIRT_ROOT || 'C:\\work\\tirt')
const tirt = flag >= 0 ? resolve(args[flag + 1]) : tirtRoot()
const data = join(root, 'models', 'engine', 'tests', 'stream', 'data')

// 只读取 .git/HEAD（及其指向的 ref 或 packed-refs），得到当前提交号；读不到返回 ''。
function headCommit(dir) {
  try {
    let git = join(dir, '.git')
    if (statSync(git).isFile()) git = resolve(dir, readFileSync(git, 'utf8').replace(/^gitdir:\s*/, '').trim())
    const head = readFileSync(join(git, 'HEAD'), 'utf8').trim()
    if (!head.startsWith('ref:')) return head
    const ref = head.slice(4).trim()
    if (existsSync(join(git, ref))) return readFileSync(join(git, ref), 'utf8').trim()
    const packed = readFileSync(join(git, 'packed-refs'), 'utf8').split(/\r?\n/).find((line) => line.endsWith(` ${ref}`))
    return packed ? packed.split(' ')[0] : ''
  } catch { return '' }
}

if (!existsSync(join(tirt, 'base'))) {
  console.log(`SKIP: TiRT not found at ${tirt} (set STREAM_TIRT_ROOT); reference hashes not checked`)
  process.exit(0)
}
const head = headCommit(tirt)
const references = readdirSync(data).filter((name) => /^tirt_parity_t.*\.txt$/.test(name)).sort()
let failures = 0
const stale = []
for (const name of references) {
  const header = readFileSync(join(data, name), 'utf8').split(/\r?\n/).filter((line) => line.startsWith('#'))
  const commit = header.find((line) => line.startsWith('# tirt-commit '))?.slice('# tirt-commit '.length).trim()
  const entries = header.filter((line) => line.startsWith('# sha256 ')).map((line) => line.slice('# sha256 '.length).trim().split(/\s+/))
  const problems = []
  if (!commit) problems.push('no "# tirt-commit" line (old header format)')
  if (!entries.length) problems.push('no "# sha256" lines')
  for (const [relative, expected] of entries) {
    const file = join(tirt, relative)
    if (!existsSync(file)) { problems.push(`${relative}: missing in TiRT`); continue }
    const actual = createHash('sha256').update(readFileSync(file)).digest('hex')
    if (actual !== expected) problems.push(`${relative}: sha256 ${actual.slice(0, 12)}… != recorded ${String(expected).slice(0, 12)}…`)
  }
  const note = commit && head && commit !== head ? ` (recorded commit ${commit.slice(0, 9)}, TiRT HEAD ${head.slice(0, 9)})` : ''
  if (problems.length) {
    failures += problems.length
    stale.push(name)
    console.log(`FAIL ${name}${note}`)
    for (const problem of problems) console.log(`     ${problem}`)
  } else {
    console.log(`ok   ${name}: ${entries.length} TiRT files unchanged${note}`)
  }
}
if (!references.length) { console.log(`FAIL: no tirt_parity_t*.txt in ${data}`); failures++ }
if (failures) {
  const batches = stale.map((name) => name.replace(/^tirt_parity_(.*)\.txt$/, '$1'))
  console.log(`\nTiRT has changed since these references were generated (${stale.join(', ')}).` +
    `\nRegenerate: python tools/tirt-parity/generate_<batch>.py for ${batches.join(', ')}; then run` +
    `\npowershell -ExecutionPolicy Bypass -File tools/tirt-parity/build-check.ps1 and follow models/engine/docs/stream-porting.md` +
    `\n("研究 → 业务替换流程") if the engine has to follow TiRT.`)
  process.exit(1)
}
console.log(`TiRT reference hashes: ${references.length} files, all unchanged (TiRT ${tirt}${head ? `, HEAD ${head.slice(0, 9)}` : ''})`)
