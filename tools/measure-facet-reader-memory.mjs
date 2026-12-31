// ==========================================================================
// 文件：tools/measure-facet-reader-memory.mjs
// 功能：面元结果读取器的峰值内存对比（改前 / 改后）。生成一个合成的大结果（JSON 与二进制格式各一个，
//       缺省各约 400 MB），在独立的子进程里分别用“改前实现”和当前的 server/facet-result.mjs 完整读取
//       （readFacetResult）与三维显示抽样（sampleFacetResult），报告每次读取的峰值 RSS 增量。
// 运行：node tools/measure-facet-reader-memory.mjs [选项]      （耗时数分钟，不放进 npm test）
//   --json-mb <N>      JSON 数据集大小，缺省 400（约 300–500 之间合适）
//   --binary-mb <N>    二进制数据集（.bin）大小，缺省 400
//   --dir <目录>        数据集存放目录，缺省 <系统临时目录>/facet-reader-memory；已存在且大小合适则复用
//   --before <路径>     改前实现（facet-result.mjs 的旧副本），缺省 C:\work\streamsim\scratch\facet-result.before.mjs
//                       或环境变量 FACET_RESULT_BEFORE；缺失时只测当前实现
//   --only json|binary  只测一种格式；--ops read,sample 选择操作；--keep 结束后保留数据集
// 方法：每次读取都在全新的 `node --expose-gc` 子进程里进行（互不污染）。子进程先 gc、记录基线 RSS，再启动一个采样线程
//       （每 5 ms 取一次 process.memoryUsage.rss()，主线程同步读文件时它仍在运行），读取完成后报告
//       “峰值 RSS − 基线 RSS”；同时给出 process.resourceUsage().maxRSS 作交叉验证，以及对结果数组求和得到的校验和
//       （改前改后必须相同）。验收口径：改后额外峰值 − 所需数组 < 0.5 × 文件大小。
// ==========================================================================

import { spawnSync } from 'node:child_process'
import { closeSync, existsSync, mkdirSync, openSync, readFileSync, rmSync, statSync, writeFileSync, writeSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'
import { Worker } from 'node:worker_threads'

const MB = 1024 * 1024
const BANDS = 3
// 每个面元的数值个数：vertexPositions 9 + 9 个指标 × 2 个面 + bandRadiosity 2×波段 + bandStates 4×波段。
const VALUES_PER_FACET = 9 + 9 * 2 + 2 * BANDS + 4 * BANDS
const METRIC_KEYS = ['sunlit', 'radiosity', 'lightEnhancement', 'temperature', 'netRadiation', 'sensibleHeat', 'latentHeat', 'storageHeat', 'photovoltaicPower']

// 读取带值选项；选项未出现时才使用传入的默认值。
const argument = (name, fallback) => {
  const index = process.argv.indexOf('--' + name)
  return index >= 0 ? process.argv[index + 1] : fallback
}
// 判断无参数开关是否出现在命令行中，不消费后续参数。
const flag = (name) => process.argv.includes('--' + name)

// ==========================================================================
// 子进程：读取并测量
// ==========================================================================

// 在独立进程执行一次读取或抽样，通过并行采样线程记录同步操作期间的 RSS 峰值。
async function runChild() {
  const [implementation, operation, path] = process.argv.slice(3)
  const reader = await import(pathToFileURL(implementation).href)
  const shared = new SharedArrayBuffer(16)
  const peak = new Float64Array(shared, 0, 1)
  const flags = new Int32Array(shared, 8, 2) // [0] 停止，[1] 请求清零峰值
  // 采样线程：主线程同步读文件期间事件循环被占用，只有独立线程能记录峰值。
  const sampler = new Worker(`
    const { workerData } = require('node:worker_threads')
    const peak = new Float64Array(workerData.shared, 0, 1)
    const flags = new Int32Array(workerData.shared, 8, 2)
    const sleeper = new Int32Array(new SharedArrayBuffer(4))
    while (Atomics.load(flags, 0) === 0) {
      if (Atomics.exchange(flags, 1, 0) === 1) peak[0] = 0
      const rss = process.memoryUsage.rss()
      if (rss > peak[0]) peak[0] = rss
      Atomics.wait(sleeper, 0, 0, 5)
    }
  `, { eval: true, workerData: { shared } })
  while (!(peak[0] > 0)) await new Promise((resolve) => setTimeout(resolve, 5))
  for (let round = 0; round < 3; round += 1) globalThis.gc()
  await new Promise((resolve) => setTimeout(resolve, 50))
  const baseline = process.memoryUsage().rss
  Atomics.store(flags, 1, 1)
  while (Atomics.load(flags, 1) !== 0) await new Promise((resolve) => setTimeout(resolve, 2))

  const started = performance.now()
  let result
  let error = ''
  try {
    result = operation === 'sample' ? reader.sampleFacetResult(path, 1000000) : reader.readFacetResult(path)
  } catch (failure) {
    error = failure.message
  }
  const seconds = (performance.now() - started) / 1000
  await new Promise((resolve) => setTimeout(resolve, 20)) // 让采样线程至少再采一次
  const peakRss = peak[0]
  const retainedRss = process.memoryUsage().rss
  Atomics.store(flags, 0, 1)
  await sampler.terminate()

  // 结果数组的字节数与校验和（逐个数值求和，改前改后必须相同）。
  let arrayBytes = 0
  let checksum = 0
  // 按类型数组的实际字节数或普通数组的双精度估算累计大小，并累加数值作结果校验。
  const add = (values) => {
    if (!values) return
    arrayBytes += ArrayBuffer.isView(values) ? values.byteLength : values.length * 8
    let sum = 0
    for (let index = 0; index < values.length; index += 1) sum += values[index]
    checksum += sum
  }
  if (result) {
    add(result.vertexPositions)
    for (const metric of result.metrics) add(Array.isArray(metric) ? metric[2] : metric.values)
    add(result.bandRadiosity)
    add(result.bandStates)
    checksum += (result.iterations ?? 0) + (result.maxDelta ?? 0) + (result.facetCount ?? 0)
  }
  console.log(JSON.stringify({
    error, seconds, baselineMb: baseline / MB, peakMb: peakRss / MB, extraPeakMb: (peakRss - baseline) / MB,
    retainedExtraMb: (retainedRss - baseline) / MB, maxRssMb: process.resourceUsage().maxRSS / 1024, arrayMb: arrayBytes / MB, checksum
  }))
}

// ==========================================================================
// 数据集生成（流式写盘，生成本身不占大内存）
// ==========================================================================

// 返回带私有 32 位状态的确定性随机数发生器，保证测试数据可复现。
function lcg(seed) {
  let state = seed >>> 0
  return () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 4294967296 }
}

// 数值文本池：9 位有效数字、去掉尾随零（与引擎的 to_chars general 9 相近），含正负与 e 记数法。
function numberPool() {
  const random = lcg(2026)
  return Array.from({ length: 1 << 16 }, () => {
    const magnitude = random() < 0.9 ? 1000 : random() < 0.5 ? 1e-6 : 1e12
    return String(Number(((random() - 0.35) * magnitude).toPrecision(9)))
  })
}

// 按目标体积估算面元数量，按字段流式生成 JSON，避免在内存中拼接整个文件。
function writeJsonDataset(path, megabytes) {
  const pool = numberPool()
  const averageBytes = pool.reduce((sum, text) => sum + text.length + 1, 0) / pool.length
  const facetCount = Math.max(1000, Math.round(megabytes * MB / (VALUES_PER_FACET * averageBytes)))
  const fd = openSync(path, 'w')
  const mask = pool.length - 1
  // 分批从数字池选取文本写入数组，使用不同偏移区分字段的数据序列。
  const writeArray = (key, count, salt) => {
    writeSync(fd, `"${key}":[`)
    const batch = 1 << 16
    for (let start = 0; start < count; start += batch) {
      const end = Math.min(count, start + batch)
      const parts = new Array(end - start)
      for (let index = start; index < end; index += 1) parts[index - start] = pool[(index * 31 + salt) & mask]
      writeSync(fd, (start ? ',' : '') + parts.join(','))
    }
    writeSync(fd, ']')
  }
  try {
    writeSync(fd, `{"backend":"HiStream Facet RT-EB coupled (measure)","facetCount":${facetCount},"quantity":"spectral radiance","units":"W m-2 sr-1 um-1",`)
    writeArray('vertexPositions', facetCount * 9, 1)
    writeSync(fd, `,"graph":{"directedEdges":12345},"timing":{"totalMs":1.5},"iterations":7,"maxDelta":0.0125,"wavelengths":[450,550,650],`)
    METRIC_KEYS.forEach((key, index) => { writeArray(key, facetCount * 2, 100 + index); writeSync(fd, ',') })
    writeArray('bandRadiosity', facetCount * 2 * BANDS, 200)
    writeSync(fd, ',')
    writeArray('bandStates', facetCount * 4 * BANDS, 300)
    writeSync(fd, '}\n')
  } finally {
    closeSync(fd)
  }
  return facetCount
}

// 同时生成二进制数组载荷与描述其偏移、形状的 JSON 清单。
function writeBinaryDataset(path, megabytes) {
  const facetCount = Math.max(1000, Math.round(megabytes * MB / (VALUES_PER_FACET * 4)))
  const binaryPath = path.replace(/\.json$/i, '.bin')
  const fd = openSync(binaryPath, 'w')
  const random = lcg(2027)
  const meta = {
    backend: 'HiStream Facet RT-EB coupled (measure)', facetCount, quantity: 'spectral radiance', units: 'W m-2 sr-1 um-1',
    iterations: 7, maxDelta: 0.0125, wavelengths: [450, 550, 650]
  }
  let offset = 0
  // 将数组起点补齐到 16 字节边界，并记录本字段在二进制文件中的布局。
  const writeArray = (key, count, shape) => {
    const padding = (16 - (offset % 16)) % 16
    if (padding) { writeSync(fd, Buffer.alloc(padding)); offset += padding }
    meta[key] = { file: binaryPath.split(/[\\/]/).pop(), offset, length: count, dtype: 'float32', shape }
    const batch = 1 << 20
    const values = new Float32Array(Math.min(batch, count))
    for (let start = 0; start < count; start += batch) {
      const length = Math.min(batch, count - start)
      for (let index = 0; index < length; index += 1) values[index] = (random() - 0.35) * 1000
      writeSync(fd, Buffer.from(values.buffer, 0, length * 4))
    }
    offset += count * 4
  }
  try {
    writeArray('vertexPositions', facetCount * 9, [facetCount, 3, 3])
    for (const key of METRIC_KEYS) writeArray(key, facetCount * 2, [facetCount * 2])
    writeArray('bandRadiosity', facetCount * 2 * BANDS, [BANDS, facetCount * 2])
    writeArray('bandStates', facetCount * 4 * BANDS, [BANDS, facetCount * 2, 2])
  } finally {
    closeSync(fd)
  }
  Object.assign(meta, { format: 'binary', formatVersion: 1, binaryFile: binaryPath.split(/[\\/]/).pop(), binaryBytes: offset })
  writeFileSync(path, JSON.stringify(meta))
  return facetCount
}

// 检查现有数据集体积，满足目标时复用，否则按指定格式重新生成。
function ensureDataset(directory, kind, megabytes) {
  const subdirectory = join(directory, kind)
  mkdirSync(subdirectory, { recursive: true })
  const path = join(subdirectory, 'facetrt.json')
  // 二进制模式把清单和伴随数据文件的字节数一并计入总大小。
  const sizeOf = () => statSync(path).size + (kind === 'binary' ? statSync(path.replace(/\.json$/i, '.bin')).size : 0)
  const stamp = join(subdirectory, 'dataset.json')
  if (existsSync(path) && existsSync(stamp) && JSON.parse(readFileSync(stamp, 'utf8')).megabytes === megabytes) {
    return { path, bytes: sizeOf(), reused: true, facetCount: JSON.parse(readFileSync(stamp, 'utf8')).facetCount }
  }
  const started = performance.now()
  const facetCount = kind === 'json' ? writeJsonDataset(path, megabytes) : writeBinaryDataset(path, megabytes)
  writeFileSync(stamp, JSON.stringify({ megabytes, facetCount }))
  console.log(`  已生成 ${kind} 数据集：${facetCount} 面元，${(sizeOf() / MB).toFixed(0)} MB，用时 ${((performance.now() - started) / 1000).toFixed(1)} s`)
  return { path, bytes: sizeOf(), reused: false, facetCount }
}

// ==========================================================================
// 父进程：调度子进程并汇总
// ==========================================================================

// 用启用显式 GC 的新 Node 进程执行单个测量组合，隔离前一轮内存状态。
function measure(implementation, operation, path) {
  const run = spawnSync(process.execPath, ['--expose-gc', fileURLToPath(import.meta.url), '--child', implementation, operation, path],
    { encoding: 'utf8', maxBuffer: 16 * MB })
  const line = (run.stdout || '').trim().split(/\r?\n/).pop()
  try { return JSON.parse(line) } catch { return { error: `子进程失败（退出码 ${run.status}）：${(run.stderr || run.stdout || '').slice(0, 300)}` } }
}

// 按数据格式、读取方式与实现版本组织测量，汇总峰值和一致性结果。
async function runParent() {
  const here = fileURLToPath(import.meta.url)
  const directory = argument('dir', join(tmpdir(), 'facet-reader-memory'))
  const jsonMb = Number(argument('json-mb', 400))
  const binaryMb = Number(argument('binary-mb', 400))
  const only = argument('only', '')
  const operations = argument('ops', 'read,sample').split(',').filter(Boolean)
  const beforeCandidate = argument('before', process.env.FACET_RESULT_BEFORE || 'C:\\work\\streamsim\\scratch\\facet-result.before.mjs')
  const implementations = [['改后（当前）', fileURLToPath(new URL('../server/facet-result.mjs', import.meta.url))]]
  if (existsSync(beforeCandidate)) implementations.unshift(['改前', beforeCandidate])
  else console.log(`提示：找不到改前实现 ${beforeCandidate}，只测当前实现。`)

  console.log(`Node ${process.version} ${process.platform}，数据目录 ${directory}`)
  const datasets = []
  if (only !== 'binary') datasets.push(['json', ensureDataset(directory, 'json', jsonMb)])
  if (only !== 'json') datasets.push(['binary', ensureDataset(directory, 'binary', binaryMb)])

  const rows = []
  for (const [kind, dataset] of datasets) {
    for (const operation of operations) {
      const row = { kind, operation, fileMb: dataset.bytes / MB, facetCount: dataset.facetCount, results: {} }
      for (const [label, implementation] of implementations) {
        console.log(`  测量：${kind} ${operation === 'read' ? '完整读取' : '三维抽样'} · ${label} …`)
        row.results[label] = measure(implementation, operation, dataset.path)
      }
      rows.push(row)
    }
  }

  // 将可用的测量值格式化为固定小数，缺失或非有限值显示为横线。
  const number = (value, digits = 0) => (Number.isFinite(value) ? value.toFixed(digits) : '-')
  console.log('\n结果（MB；额外峰值 = 采样到的峰值 RSS − 读取前基线 RSS；所需数组 = 返回结果里的数组字节数）')
  console.log('格式 / 操作      | 文件大小 | 实现        | 额外峰值 | maxRSS-基线 | 所需数组 | 峰值/文件 | (峰值−数组)/文件 | 用时 s | 备注')
  let failed = false
  for (const row of rows) {
    const baseChecksum = Object.values(row.results).find((result) => !result.error)?.checksum
    for (const [label, result] of Object.entries(row.results)) {
      const extra = result.extraPeakMb
      const ratio = extra / row.fileMb
      const overArrays = (extra - result.arrayMb) / row.fileMb
      const notes = []
      if (result.error) notes.push('失败：' + result.error)
      else if (baseChecksum !== undefined && result.checksum !== baseChecksum) notes.push('校验和与首个实现不同！')
      if (label.startsWith('改后') && !result.error && !(overArrays < 0.5)) { notes.push('未达验收（(峰值−数组)/文件 ≥ 0.5）'); failed = true }
      if (label.startsWith('改后') && result.error) failed = true
      console.log(`${(row.kind + ' ' + row.operation).padEnd(15)} | ${number(row.fileMb).padStart(8)} | ${label.padEnd(10)} | ${number(extra).padStart(8)} | ${number(result.maxRssMb - result.baselineMb).padStart(11)} | ${number(result.arrayMb).padStart(8)} | ${number(ratio, 2).padStart(9)} | ${number(overArrays, 2).padStart(16)} | ${number(result.seconds, 1).padStart(6)} | ${notes.join('；')}`)
    }
  }
  writeFileSync(join(directory, 'measure-result.json'), JSON.stringify({ node: process.version, platform: process.platform, rows }, null, 2))
  console.log(`\n明细已写入 ${join(directory, 'measure-result.json')}`)
  if (!flag('keep') && !argument('dir', '')) {
    rmSync(directory, { recursive: true, force: true })
    console.log('已删除临时数据集（加 --keep 保留）。')
  }
  if (failed) process.exitCode = 1
}

if (process.argv[2] === '--child') await runChild()
else await runParent()
