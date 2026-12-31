// ==========================================================================
// 文件：tools/check-non-ascii-run.mjs
// 功能：用真实引擎验证“三维运行遇到非 ASCII 路径”的问题与 server/ascii-path.mjs 的 junction 别名修复。
//       （集成检查脚本，不属于 npm test；需要一份可运行的真实引擎目录，且不会触碰仓库里的 Release 目录。）
// 做法：在工作目录下建几种布局，各自通过服务端 /api/run 跑同一个很小的三维案例，每种布局各跑两次：
//         别名关闭（STREAM_STUDIO_ASCII_ALIAS=0，对照，非 ASCII 布局应当失败）与默认开启（应当成功并产出 TIFF）。
//       布局：ascii   工程与引擎目录全是 ASCII（基线）
//             project 工程目录含中文 + U+1F600，引擎目录 ASCII
//             engine  引擎目录含中文 + U+1F600（把引擎副本复制进去），工程目录 ASCII
//             install 资源根（引擎副本 + 共享 assets 库）与工程目录都含中文 + U+1F600（模拟装在含中文用户名的目录）
//       本机代码页为 936（GBK）时，中文能过而 emoji 不能表示，所以用 U+1F600 复现；英文代码页系统上中文本身就会失败。
// 用法：node tools/check-non-ascii-run.mjs --engine <含 stream-engine.exe 与全部 DLL 的目录> --project <GUI 工程目录（含 project.json）>
//         [--mode eRaytracing] [--work <工作目录，缺省在系统临时目录>] [--only ascii,project,engine,install] [--keep]
//       --keep 保留工作目录（含各次运行的输出）供检查；缺省结束后清理（先摘掉 junction，只删链接不删目标）。
// 环境：服务端按 STREAM_STUDIO_RESOURCE_ROOT 定位引擎（<资源根>\engine\stream-engine.exe）并读取共享库（<资源根>\assets）；
//       本脚本为每次运行启动一个独立的 node 子进程设置这些环境变量，引擎目录只读使用，不改动。
// 退出码：别名开启的任一运行失败、或基线失败 → 1；对照没能复现失败只给提示（可能是该布局在本机代码页下恰好可用）。
// ==========================================================================

import { spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { cpSync, existsSync, lstatSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, symlinkSync, unlinkSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const NON_ASCII = '😀中文'
const argv = process.argv.slice(2)
// 读取带值的命令行选项，未指定时交给各路径的默认配置处理。
const option = (name) => { const index = argv.indexOf(name); return index >= 0 ? argv[index + 1] : undefined }

if (option('--child')) {
  await childMain(JSON.parse(readFileSync(option('--child'), 'utf8')))
  process.exit(0)
}

// ---------------------------------------------------------------------------
// 子进程：按 spec 配好环境变量后加载 server.mjs，经 /api/run 跑一次，把结果以 CHECK-RESULT 行打印出来。
// ---------------------------------------------------------------------------
async function childMain(spec) {
  process.env.STREAM_STUDIO_RESOURCE_ROOT = spec.resourceRoot
  process.env.STREAM_STUDIO_SERVER_AUTOSTART = '0'
  process.env.STREAM_STUDIO_TASK_WORKERS = '0'
  if (spec.executable) process.env.STREAM_STUDIO_ENGINE_ALLOWLIST = spec.executable
  if (spec.alias) delete process.env.STREAM_STUDIO_ASCII_ALIAS
  else process.env.STREAM_STUDIO_ASCII_ALIAS = '0'
  const { server, stopEngines } = await import(pathToFileURL(join(REPO, 'server.mjs')).href)
  await new Promise((done) => server.listen(0, '127.0.0.1', done))
  const base = `http://127.0.0.1:${server.address().port}`
  const events = []
  const controller = new AbortController()
  const reader = (await fetch(base + '/api/events', { signal: controller.signal })).body.pipeThrough(new TextDecoderStream()).getReader()
  void (async () => {
    let carry = ''
    try {
      for (;;) {
        const { value, done } = await reader.read()
        if (done) break
        const parts = (carry + value).split('\n\n')
        carry = parts.pop()
        for (const part of parts.filter((line) => line.startsWith('data: '))) events.push(JSON.parse(part.slice(6)))
      }
    } catch {}
  })()
  const result = { scenario: spec.scenario, alias: spec.alias, inputPath: spec.inputPath, executable: spec.executable || '' }
  try {
    const response = await fetch(base + '/api/run', {
      method: 'POST', headers: { 'content-type': 'application/json', origin: base },
      body: JSON.stringify({ mode: spec.mode, inputPath: spec.inputPath, executable: spec.executable })
    })
    const launch = await response.json()
    if (response.status !== 200) {
      Object.assign(result, { status: 'rejected', error: launch.error })
    } else {
      const deadline = Date.now() + spec.timeoutMs
      let closed
      while (!closed && Date.now() < deadline) {
        closed = events.find((event) => event.type === 'closed' && event.runId === launch.runId)
        if (!closed) await new Promise((done) => setTimeout(done, 50))
      }
      const manifest = JSON.parse(readFileSync(join(launch.outputDir, 'run-manifest.json'), 'utf8'))
      const tiffs = readdirSync(launch.outputDir).filter((name) => /\.tiff?$/i.test(name))
        .map((name) => ({ name, bytes: statSync(join(launch.outputDir, name)).size, sha256: createHash('sha256').update(readFileSync(join(launch.outputDir, name))).digest('hex').slice(0, 16) }))
      // 将同类事件按接收顺序拼回原始输出，避免分块切断诊断行。
      const text = (type) => events.filter((event) => event.type === type).map((event) => event.text).join('')
      // 兼容 Windows 与 Unix 换行符，去除空行和行首尾空白。
      const lines = (value) => value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean)
      const frozen = JSON.parse(readFileSync(join(launch.outputDir, 'input', 'seproject.json'), 'utf8'))
      const frozenOutDir = frozen.modes?.[frozen.mode]?.configuration?.outDir
      Object.assign(result, {
        status: closed?.status || 'timeout', code: closed?.code, error: closed?.error || manifest.error, elapsedMs: closed?.elapsed,
        outputDir: launch.outputDir, tiffs, hasImages: closed?.hasImages, command: manifest.command,
        asciiAlias: manifest.asciiAlias,
        aliasesReleased: (manifest.asciiAlias?.aliases || []).every((item) => !existsSync(item.alias)),
        frozenOutDirIsReal: frozenOutDir ? resolve(frozenOutDir).toLowerCase() === resolve(launch.outputDir).toLowerCase() : null,
        warnings: events.filter((event) => event.type === 'stdout' && !event.engine && String(event.text).startsWith('警告：')).map((event) => event.text),
        engineStdoutTail: lines(text('stdout')).slice(-6), engineStderrTail: lines(text('stderr')).slice(-6),
        resultLines: lines(text('stdout')).filter((line) => /^(RESULT|GeoTIFF output|Statistics output)/.test(line)).slice(0, 4)
      })
    }
  } catch (error) {
    result.status = 'script-error'
    result.error = error.stack || String(error)
  }
  console.log('CHECK-RESULT ' + JSON.stringify(result))
  controller.abort()
  stopEngines()
  server.close()
  server.closeAllConnections?.()
}

// ---------------------------------------------------------------------------
// 主进程：搭建布局、逐个运行、汇总。
// ---------------------------------------------------------------------------
const engineDirectory = option('--engine') && resolve(option('--engine'))
const projectSource = option('--project') && resolve(option('--project'))
if (!engineDirectory || !projectSource) {
  console.error('用法：node tools/check-non-ascii-run.mjs --engine <引擎目录> --project <工程目录> [--mode eRaytracing] [--work <目录>] [--only ascii,project,engine,install] [--keep]')
  process.exit(64)
}
if (!existsSync(join(engineDirectory, 'stream-engine.exe'))) { console.error(`找不到引擎：${join(engineDirectory, 'stream-engine.exe')}`); process.exit(64) }
if (!existsSync(join(projectSource, 'project.json'))) { console.error(`找不到工程：${join(projectSource, 'project.json')}`); process.exit(64) }
if (/[\\/]models[\\/]bin_x64[\\/]/i.test(engineDirectory)) { console.error('拒绝使用仓库 models/bin_x64 下的引擎（可能被占用）；请先复制一份引擎目录'); process.exit(64) }

const mode = option('--mode') || 'eRaytracing'
const only = (option('--only') || 'ascii,project,engine,install').split(',')
const keep = argv.includes('--keep')
const work = option('--work') ? resolve(option('--work')) : mkdtempSync(join(tmpdir(), 'ascii-alias-check-'))
// 清理时会整个删除工作目录，所以只接受不存在或为空的目录，避免误删用户已有内容。
if (existsSync(work) && readdirSync(work).length) { console.error(`工作目录必须不存在或为空：${work}`); process.exit(64) }
mkdirSync(work, { recursive: true })
const links = [] // 本脚本创建的 junction（清理时先摘除，再删目录，绝不让递归删除跟进链接）
// 建立目录联接并登记链接路径，清理时只移除联接而不删除源资源。
const junction = (target, link) => { mkdirSync(dirname(link), { recursive: true }); symlinkSync(target, link, 'junction'); links.push(link) }
const assetsDirectory = join(REPO, 'assets')

// 布局：每个运行 = { resourceRoot, projectDir, executable? }
const layouts = {}
const asciiRes = join(work, 'ascii-res')
junction(engineDirectory, join(asciiRes, 'engine')) // 引擎只读使用：ASCII 路径下的 junction 指向原目录
junction(assetsDirectory, join(asciiRes, 'assets'))
const unicodeRes = join(work, `引擎${NON_ASCII}`)
const needUnicodeEngine = only.some((name) => ['engine', 'install'].includes(name))
if (needUnicodeEngine) {
  console.log(`复制引擎副本到含非 ASCII 字符的目录：${join(unicodeRes, 'engine')} …`)
  cpSync(engineDirectory, join(unicodeRes, 'engine'), { recursive: true })
  junction(assetsDirectory, join(unicodeRes, 'assets'))
}
layouts.ascii = { resourceRoot: asciiRes, projectDir: join(work, 'ascii-project') }
layouts.project = { resourceRoot: asciiRes, projectDir: join(work, `工程${NON_ASCII}`, 'project') }
layouts.engine = { resourceRoot: asciiRes, projectDir: join(work, 'ascii-project-2'), executable: join(unicodeRes, 'engine', 'stream-engine.exe') }
layouts.install = { resourceRoot: unicodeRes, projectDir: join(work, `工程${NON_ASCII}`, 'project-install') }
for (const name of only) if (!layouts[name]) { console.error(`未知布局：${name}`); process.exit(64) }

// 判断路径的每个字符是否都能由七位 ASCII 表示。
const isAscii = (value) => /^[\x00-\x7f]*$/.test(String(value))
const rows = []
for (const name of only) {
  const layout = layouts[name]
  cpSync(projectSource, layout.projectDir, { recursive: true })
  rmSync(join(layout.projectDir, 'output'), { recursive: true, force: true })
  for (const alias of [false, true]) {
    const spec = {
      scenario: name, alias, mode, resourceRoot: layout.resourceRoot, inputPath: join(layout.projectDir, 'project.json'),
      executable: layout.executable || join(layout.resourceRoot, 'engine', 'stream-engine.exe'), timeoutMs: 5 * 60 * 1000
    }
    const specPath = join(work, `spec-${name}-${alias ? 'on' : 'off'}.json`)
    writeFileSync(specPath, JSON.stringify(spec))
    console.log(`\n=== 运行 ${name} / 别名${alias ? '开启（默认）' : '关闭（STREAM_STUDIO_ASCII_ALIAS=0）'} ===`)
    const child = spawnSync(process.execPath, [fileURLToPath(import.meta.url), '--child', specPath], { encoding: 'utf8', timeout: 6 * 60 * 1000, maxBuffer: 64 * 1024 * 1024 })
    const line = String(child.stdout).split(/\r?\n/).find((item) => item.startsWith('CHECK-RESULT '))
    const result = line ? JSON.parse(line.slice('CHECK-RESULT '.length)) : { scenario: name, alias, status: 'no-result', error: String(child.stderr).slice(-600) }
    rows.push(result)
    console.log(`输入路径含非 ASCII：${!isAscii(spec.inputPath)}；引擎路径含非 ASCII：${!isAscii(spec.executable)}`)
    console.log(`状态：${result.status}（退出码 ${result.code ?? '-'}，耗时 ${result.elapsedMs ?? '-'} ms）`)
    if (result.outputDir) console.log(`运行目录（真实路径）：${result.outputDir}`)
    if (result.tiffs?.length) {
      const shown = result.tiffs.slice(0, 2).map((item) => `${item.name}（${item.bytes} B，sha256 ${item.sha256}…）`).join('；')
      console.log(`TIFF：共 ${result.tiffs.length} 个：${shown}${result.tiffs.length > 2 ? ' …' : ''}`)
    }
    if (result.asciiAlias) {
      console.log(`manifest.asciiAlias：${result.asciiAlias.aliases.map((item) => `${item.role}: ${item.alias} → ${item.real}`).join(' | ') || '（无别名）'}；`
        + `别名已释放=${result.aliasesReleased}；冻结工程 outDir 已恢复为真实路径=${result.frozenOutDirIsReal}`)
      if (result.asciiAlias.fallback) console.log(`回退：${JSON.stringify(result.asciiAlias.fallback)}`)
    }
    for (const warning of result.warnings || []) console.log(`运行日志警告：${warning}`)
    if (result.status !== 'completed') {
      console.log(`错误：${result.error || '(无)'}`)
      for (const item of [...(result.engineStdoutTail || []), ...(result.engineStderrTail || [])].slice(-8)) console.log(`  引擎输出：${item}`)
    } else for (const item of result.resultLines || []) console.log(`  引擎输出：${item}`)
  }
}

// 汇总。
console.log('\n=================== 汇总 ===================')
const verdicts = []
for (const name of only) {
  const off = rows.find((item) => item.scenario === name && item.alias === false)
  const on = rows.find((item) => item.scenario === name && item.alias === true)
  // 成功 = 引擎正常结束或带收敛警告（non_converged 等同样保留并导出结果）且产出了 TIFF。
  const produced = (item) => ['completed', 'non_converged'].includes(item?.status) && item.tiffs?.length > 0
  const okOn = produced(on) && on.frozenOutDirIsReal !== false && (on.asciiAlias ? on.aliasesReleased : true)
  const reproduced = name === 'ascii' ? produced(off) : !produced(off)
  // 信息项：别名开启时的 TIFF 与 ASCII 基线是否逐字节一致（确定性采样的案例应当一致；随机序列不同的案例可能不同）。
  const baseline = rows.find((item) => item.scenario === 'ascii' && item.alias === false)
  const same = baseline?.tiffs?.length && on?.tiffs?.length
    ? on.tiffs.map((item) => item.sha256).join() === baseline.tiffs.map((item) => item.sha256).join() : null
  verdicts.push({ name, okOn, reproduced })
  console.log(`${name.padEnd(8)} 别名关闭：${(off?.status || '-').padEnd(10)} TIFF ${off?.tiffs?.length ?? 0}   别名开启：${(on?.status || '-').padEnd(10)} TIFF ${on?.tiffs?.length ?? 0}`
    + `   ${name === 'ascii' ? (produced(off) ? '基线正常' : '基线失败！') : (reproduced ? '对照复现了失败' : '提示：对照没有失败（该布局在本机代码页下可用）')}  ${okOn ? '修复有效' : '开启别名仍失败！'}`
    + (same === null ? '' : `  TIFF 与基线${same ? '逐字节一致' : '不同（可能是随机序列/时间戳差异）'}`))
}

// 清理：先摘除本脚本创建的 junction（只删链接），确认目标仍在，再删除工作目录。
if (keep) console.log(`\n已保留工作目录：${work}`)
else {
  for (const link of links) { try { if (lstatSync(link).isSymbolicLink()) unlinkSync(link) } catch {} }
  // 仍有链接没摘掉时绝不递归删除（递归删除可能跟进 junction）。
  const remaining = links.filter((link) => { try { return lstatSync(link).isSymbolicLink() } catch { return false } })
  if (remaining.length) { console.error(`无法摘除 junction，已保留工作目录：${work}（${remaining.join('；')}）`); process.exit(2) }
  rmSync(work, { recursive: true, force: true })
  const intact = existsSync(join(engineDirectory, 'stream-engine.exe')) && existsSync(assetsDirectory)
  console.log(`\n已清理工作目录；引擎目录与 assets 库${intact ? '完好' : '丢失！请立即检查'}。`)
  if (!intact) process.exit(2)
}
process.exit(verdicts.some((item) => !item.okOn) || verdicts.some((item) => item.name === 'ascii' && !item.reproduced) ? 1 : 0)
