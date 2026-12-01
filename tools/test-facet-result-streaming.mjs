// ==========================================================================
// 文件：tools/test-facet-result-streaming.mjs
// 功能：面元结果读取器“流式 / 分片读取”改造的单元测试（node:test，不需要引擎、浏览器或 GPU，几秒内完成）。
// 覆盖：
//   1. JSON 格式读取器（server/facet-result.mjs 的 readFacetResult / sampleFacetResult）与改前整 Buffer 算法
//      （本文件内的 reference* 函数，逻辑原样取自改前实现）逐位一致：多种块大小、紧凑/缩进排版、几何模式、抽样；
//   2. 数字跨块边界：块大小取 1…64 字节的每一个，保证每种对齐下数值、键名都被切开过；
//   3. 非有限值容忍：null / nan / NaN / -nan / nan(ind) / inf / -inf / Infinity 读成 NaN 或 ±Infinity，
//      真正的垃圾文本仍然报“包含无效数值”；
//   4. 截断与损坏：文件在任意字节处被截断时，行为与改前一致（都报错或都读出相同结果），报错信息明确；
//   5. 定长记录文件的分片读取：RecordFileReader、loadVisibleSurfaceRecords、readFloat32LEFile；
//   6. server.mjs 的三维过程结果（/api/results/read，面元与体元）按偏移读取，与直接解码 .bin 的值一致；
//   7. server.mjs 的 FacetEB 耦合节点出图（facet-step worker）只读可见面的记录，TIFF 值与记录一一对应。
// 运行：node --test tools/test-facet-result-streaming.mjs
// 说明：块大小通过 options.chunkBytes（或环境变量 STREAM_STUDIO_FACET_READ_CHUNK_BYTES）注入；
//       峰值内存对比见 tools/measure-facet-reader-memory.mjs（耗时长，不放进 npm test）。
// ==========================================================================

import assert from 'node:assert/strict'
import { after, test } from 'node:test'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, truncateSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { Worker } from 'node:worker_threads'

const root = mkdtempSync(join(tmpdir(), 'facet-result-streaming-'))
process.env.STREAM_STUDIO_SERVER_AUTOSTART = '0'
process.env.STREAM_STUDIO_DATA_ROOT = join(root, 'data')
const reader = await import(new URL('../server/facet-result.mjs', import.meta.url))
let serverModule = null
after(() => {
  if (serverModule) {
    serverModule.stopEngines()
    serverModule.server.close()
    serverModule.server.closeAllConnections?.()
  }
  rmSync(root, { recursive: true, force: true })
})

// ---- 改前实现（整 Buffer 手工扫描）：作为逐位对照的参照 ---------------------------------------------------------------

// 与改前 readJsonFacetResult 的逻辑相同：整个文件读入一个 Buffer，在上面按键扫描并逐个数字解析。
function referenceReadJson(path, geometryOnly = false) {
  const source = readFileSync(path)
  const header = source.subarray(0, Math.min(source.length, 1 << 16)).toString('utf8')
  const facetCount = Number(header.match(/"facetCount"\s*:\s*(\d+)/)?.[1])
  if (!Number.isInteger(facetCount) || facetCount < 1) throw new Error('面元结果缺少有效的 facetCount')
  const quantity = String(header.match(/"quantity"\s*:\s*"([^"]*)"/)?.[1] || '')
  const units = String(header.match(/"units"\s*:\s*"([^"]*)"/)?.[1] || '')
  const backend = String(header.match(/"backend"\s*:\s*"([^"]*)"/)?.[1] || '')
  const surfaceCount = facetCount * 2
  const readScalar = (key) => {
    const keyOffset = source.indexOf('"' + key + '"')
    if (keyOffset < 0) return undefined
    const colon = source.indexOf(58, keyOffset)
    if (colon < 0) return undefined
    let end = colon + 1
    while (end < source.length && ![44, 10, 13, 125].includes(source[end])) end += 1
    const value = Number(source.toString('ascii', colon + 1, end).trim())
    return Number.isFinite(value) ? value : undefined
  }
  const iterations = readScalar('iterations')
  const maxDelta = readScalar('maxDelta')
  let searchFrom = 0
  const findArray = (key) => {
    const keyOffset = source.indexOf('"' + key + '"', searchFrom)
    if (keyOffset < 0) return -1
    const arrayOffset = source.indexOf(91, keyOffset)
    if (arrayOffset < 0) throw new Error('面元结果缺少 ' + key + ' 数组')
    searchFrom = keyOffset + key.length + 2
    return arrayOffset
  }
  const isSpace = (code) => code === 32 || code === 9 || code === 10 || code === 13
  const readFixed = (key, count) => {
    const arrayOffset = findArray(key)
    if (arrayOffset < 0) return null
    const values = new Float32Array(count)
    let position = arrayOffset + 1
    for (let index = 0; index < count; index += 1) {
      while (position < source.length && (isSpace(source[position]) || source[position] === 44)) position += 1
      if (position >= source.length) throw new Error(key + ' 数据不完整')
      const numberStart = position
      while (position < source.length && source[position] !== 44 && source[position] !== 93) position += 1
      if (position === numberStart) throw new Error(key + ' 数据不完整')
      const value = Number(source.toString('ascii', numberStart, position))
      if (!Number.isFinite(value)) throw new Error(key + ' 包含无效数值')
      values[index] = value
    }
    while (position < source.length && isSpace(source[position])) position += 1
    if (position >= source.length || source[position] !== 93) throw new Error(key + ' 数据不完整')
    return values
  }
  const readDynamic = (key) => {
    const arrayOffset = findArray(key)
    if (arrayOffset < 0) return null
    const values = []
    let position = arrayOffset + 1
    while (true) {
      while (position < source.length && (isSpace(source[position]) || source[position] === 44)) position += 1
      if (position >= source.length || source[position] === 93) break
      const numberStart = position
      while (position < source.length && source[position] !== 44 && source[position] !== 93) position += 1
      const value = Number(source.toString('ascii', numberStart, position))
      if (!Number.isFinite(value)) throw new Error(key + ' 包含无效数值')
      values.push(value)
    }
    return values
  }
  const arrays = {}
  arrays.vertexPositions = readFixed('vertexPositions', facetCount * 9)
  if (!arrays.vertexPositions) throw new Error('面元结果缺少完整的三角形坐标')
  if (geometryOnly) {
    const geometryWavelengths = (readDynamic('wavelengths') || []).filter((value) => Number.isFinite(value) && value > 0)
    return { facetCount, vertexPositions: arrays.vertexPositions, backend, metrics: [], bandRadiosity: new Float32Array(0), wavelengths: geometryWavelengths }
  }
  arrays.wavelengths = readDynamic('wavelengths')
  const metricKeys = ['sunlit', 'radiosity', 'lightEnhancement', 'temperature', 'netRadiation', 'sensibleHeat', 'latentHeat', 'storageHeat', 'photovoltaicPower']
  for (const key of metricKeys) arrays[key] = readFixed(key, surfaceCount)
  arrays.bandRadiosity = readFixed('bandRadiosity', surfaceCount * Math.max(1, (arrays.wavelengths || []).length))
  arrays.bandStates = readFixed('bandStates', facetCount * 4 * Math.max(1, (arrays.wavelengths || []).length))
  const wavelengths = (arrays.wavelengths || []).filter((value) => Number.isFinite(value) && value > 0)
  const bandRadiosity = arrays.bandRadiosity || new Float32Array(0)
  if (bandRadiosity.length && bandRadiosity.length < surfaceCount * Math.max(1, wavelengths.length)) throw new Error('面元多波段辐亮度数据不完整')
  const radianceResult = quantity.toLowerCase() === 'spectral radiance'
  const metricDefinitions = [
    ['radiosity', radianceResult ? '光谱辐亮度 [W m⁻² sr⁻¹ μm⁻¹]' : '辐射度', true],
    ['lightEnhancement', '光照增强', true],
    ['sunlit', '光照比例', true],
    ['temperature', '温度 [K]', false],
    ['netRadiation', '净辐射 [W m⁻²]', false],
    ['sensibleHeat', '显热 [W m⁻²]', false],
    ['latentHeat', '潜热 [W m⁻²]', false],
    ['storageHeat', '储热 [W m⁻²]', false],
    ['photovoltaicPower', '光伏功率 [W m⁻²]', false]
  ]
  const metrics = []
  for (const [id, name, required] of metricDefinitions) {
    const values = arrays[id]
    if (required && !values) throw new Error('面元结果缺少 ' + id + ' 数组')
    if (values) metrics.push([id, name, values])
  }
  return { facetCount, metrics, vertexPositions: arrays.vertexPositions, backend, iterations, maxDelta, wavelengths, bandRadiosity,
    bandStates: arrays.bandStates || new Float32Array(0), quantity, units }
}

// 与改前 sampleJsonFacetResult 的逻辑相同（每个数组都从文件头重新找键，抽样后提前结束）。
function referenceSampleJson(path, maximumFacets, geometryOnly = false) {
  const source = readFileSync(path)
  const header = source.subarray(0, Math.min(source.length, 65536)).toString('utf8')
  const sourceFacetCount = Number(header.match(/"facetCount"\s*:\s*(\d+)/)?.[1])
  if (!Number.isInteger(sourceFacetCount) || sourceFacetCount < 1) throw new Error('面元结果缺少有效的 facetCount')
  const facetCount = Math.min(sourceFacetCount, maximumFacets)
  const sourceFacets = new Uint32Array(facetCount)
  for (let sampledFacet = 0; sampledFacet < facetCount; sampledFacet += 1) {
    sourceFacets[sampledFacet] = facetCount === sourceFacetCount
      ? sampledFacet : Math.min(sourceFacetCount - 1, Math.floor(sampledFacet * sourceFacetCount / facetCount))
  }
  const isSpace = (code) => code === 32 || code === 9 || code === 10 || code === 13
  const sampleArray = (key, valuesPerFacet) => {
    const keyOffset = source.indexOf('"' + key + '"')
    const arrayOffset = keyOffset < 0 ? -1 : source.indexOf(91, keyOffset)
    if (arrayOffset < 0) throw new Error('面元结果缺少 ' + key + ' 数组')
    const values = new Array(facetCount * valuesPerFacet)
    let position = arrayOffset + 1
    let sourceValue = 0
    let sampledFacet = 0
    let targetStart = sourceFacets[0] * valuesPerFacet
    let targetEnd = targetStart + valuesPerFacet
    while (position < source.length && sampledFacet < facetCount) {
      while (position < source.length && (isSpace(source[position]) || source[position] === 44)) position += 1
      if (position >= source.length || source[position] === 93) break
      const numberStart = position
      while (position < source.length && source[position] !== 44 && source[position] !== 93) position += 1
      if (sourceValue >= targetStart && sourceValue < targetEnd) {
        const value = Number(source.toString('ascii', numberStart, position).trim())
        if (!Number.isFinite(value)) throw new Error(key + ' 包含无效数值')
        values[sampledFacet * valuesPerFacet + sourceValue - targetStart] = value
      }
      sourceValue += 1
      if (sourceValue === targetEnd) {
        sampledFacet += 1
        if (sampledFacet < facetCount) {
          targetStart = sourceFacets[sampledFacet] * valuesPerFacet
          targetEnd = targetStart + valuesPerFacet
        }
      }
    }
    if (sampledFacet !== facetCount) throw new Error(key + ' 数据不完整')
    return values
  }
  const scalar = (key) => {
    const keyOffset = source.indexOf('"' + key + '"')
    if (keyOffset < 0) return undefined
    const colon = source.indexOf(58, keyOffset)
    if (colon < 0) return undefined
    let end = colon + 1
    while (end < source.length && ![44, 10, 13, 125].includes(source[end])) end += 1
    const value = Number(source.toString('ascii', colon + 1, end).trim())
    return Number.isFinite(value) ? value : undefined
  }
  const backend = header.match(/"backend"\s*:\s*"([^"]*)"/)?.[1]
  const quantity = header.match(/"quantity"\s*:\s*"([^"]*)"/)?.[1] || ''
  const units = header.match(/"units"\s*:\s*"([^"]*)"/)?.[1] || ''
  const radiosityLabel = quantity.toLowerCase() === 'spectral radiance'
    ? '光谱辐亮度 [W m⁻² sr⁻¹ μm⁻¹]' : `辐射度${units ? ` [${units.replaceAll('-2', '⁻²')}]` : ' [W m⁻²]'}`
  const vertexPositions = sampleArray('vertexPositions', 9)
  const metricDefinitions = [
    ['radiosity', radiosityLabel, true], ['lightEnhancement', '光照增强 [-]', true], ['sunlit', '光照比例 [-]', true],
    ['temperature', '温度 [K]'], ['netRadiation', '净辐射 [W m⁻²]'], ['sensibleHeat', '显热 [W m⁻²]'],
    ['latentHeat', '潜热 [W m⁻²]'], ['storageHeat', '储热 [W m⁻²]']
  ]
  const metrics = metricDefinitions.filter(([key, , required]) => {
    const exists = source.indexOf('"' + key + '"') >= 0
    if (required && !exists && !geometryOnly) throw new Error('面元结果缺少 ' + key + ' 数组')
    return exists && !geometryOnly
  }).map(([id, label]) => ({ id, label, values: sampleArray(id, 2) }))
  return { kind: 'facet', path, facetCount, sourceFacetCount, sampled: facetCount < sourceFacetCount, metrics, vertexPositions, backend,
    iterations: scalar('iterations'), maxDelta: scalar('maxDelta') }
}

// ---- 合成面元结果 JSON（键顺序与引擎写出顺序一致：标量、vertexPositions、graph、timing、iterations、wavelengths、各指标）---------

function lcg(seed) {
  let state = seed >>> 0
  return () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 4294967296 }
}

// 数值文本：覆盖引擎的 9 位有效数字（含 e 记数法）、整数、负零、很大/很小、超过 15 位有效数字以及 Number() 才能解析的写法，
// 保证快速解析路径与回退路径都被走到。
function numberText(random) {
  const sign = random() < 0.45 ? -1 : 1
  const pick = random()
  if (pick < 0.04) return '0'
  if (pick < 0.07) return '-0'
  if (pick < 0.14) return String(Math.round(random() * 1000) * sign)
  if (pick < 0.22) return (sign * random() * 1e-6).toPrecision(9)
  if (pick < 0.27) return (sign * random() * 1e22).toPrecision(9)
  if (pick < 0.30) return (sign * random()).toPrecision(17)
  if (pick < 0.32) return '1e-30'
  if (pick < 0.34) return '.5'
  if (pick < 0.36) return '7.'
  if (pick < 0.38) return '1E3'
  if (pick < 0.40) return '+7.25'
  return (sign * random() * 1000).toPrecision(9)
}

const METRIC_KEYS = ['sunlit', 'radiosity', 'lightEnhancement', 'temperature', 'netRadiation', 'sensibleHeat', 'latentHeat', 'storageHeat', 'photovoltaicPower']

// 作用：生成面元结果 JSON 文本。
// 参数：n 面元数；bands 波段数；pretty 缩进排版（每个数值独占一行）；tokens[键] = { 下标: 文本 } 覆盖指定位置的数值文本；
//       order 覆盖数组写出顺序；wavelengthsText 覆盖波长数组文本；省略 metrics 里的键即模拟引擎不写该数组。
function facetJsonText(n, bands, seed, { pretty = false, tokens = {}, order = null, metrics = METRIC_KEYS, wavelengthsText = null, skip = [] } = {}) {
  const random = lcg(seed)
  const separator = pretty ? ',\n    ' : ','
  const array = (key, count) => {
    // 无论是否被覆盖都消耗一次随机数，保证覆盖前后其余位置的数值不变。
    const items = Array.from({ length: count }, (_, index) => { const generated = numberText(random); return tokens[key]?.[index] ?? generated })
    return pretty ? `[\n    ${items.join(separator)}\n  ]` : `[${items.join(separator)}]`
  }
  const wavelengths = wavelengthsText ?? `[${Array.from({ length: bands }, (_, band) => 450 + 100 * band).join(',')}]`
  const bandCount = Math.max(1, (wavelengthsText ? JSON.parse(wavelengthsText.replace(/\b(?:null|nan|NaN|inf|-inf)\b/g, '0')).length : bands))
  const sections = {
    vertexPositions: () => array('vertexPositions', n * 9),
    wavelengths: () => wavelengths,
    bandRadiosity: () => array('bandRadiosity', 2 * n * bandCount),
    bandStates: () => array('bandStates', 4 * n * bandCount)
  }
  for (const key of METRIC_KEYS) sections[key] = () => array(key, 2 * n)
  const arrayKeys = (order ?? ['vertexPositions', 'wavelengths', ...metrics.filter((key) => METRIC_KEYS.includes(key)), 'bandRadiosity', 'bandStates'])
    .filter((key) => !skip.includes(key))
  // 引擎先写 vertexPositions，其后依次是 graph、timing（含嵌套的 "iterations"）、顶层 iterations / maxDelta，最后是其余数组。
  const head = `{\n  "backend": "HiStream Facet RT-EB coupled (test)",\n  "facetCount": ${n},\n  "quantity": "spectral radiance",\n  "units": "W m-2 sr-1 um-1",\n`
  const body = []
  let emittedMiddle = false
  const middle = `  "graph": {"directedEdges":12345,"closureError":1e-05,"lowerBoundary":{"escape":0.5}},\n` +
    `  "timing": {"totalMs":1.5,"bandSolves":[{"band":0,"thermal":false,"warmStart":false,"iterations":5,"ms":1.25}],"outputWriteMs":0.5},\n` +
    `  "iterations": 7,\n  "maxDelta": 0.0125`
  for (const key of arrayKeys) {
    body.push(`  "${key}": ${sections[key]()}`)
    if (!emittedMiddle && key === 'vertexPositions') { body.push(middle); emittedMiddle = true }
  }
  if (!emittedMiddle) body.unshift(middle)
  return head + body.join(',\n') + '\n}\n'
}

let fileCounter = 0
function writeFacet(text, label = 'facet') {
  const directory = join(root, `${label}-${fileCounter += 1}`)
  mkdirSync(directory, { recursive: true })
  const path = join(directory, 'facetrt.json')
  writeFileSync(path, text, 'utf8')
  return path
}

// Float32Array 逐元素比较（Object.is：区分 +0 / -0，NaN 视为相等）。NaN 的尾数位在 JS 里经 float→double→float 转换时
// 是否被“安静化”取决于 V8 的执行层级，改前改后的实现都一样，不属于读取器能保证的内容，因此不按字节比较。
function sameBits(actual, expected, label) {
  assert.ok(actual instanceof Float32Array, label + ' 应为 Float32Array')
  assert.equal(actual.length, expected.length, label + ' length')
  for (let index = 0; index < expected.length; index += 1) {
    if (!Object.is(actual[index], expected[index])) assert.fail(`${label}[${index}] ${actual[index]} != ${expected[index]}（逐位不同）`)
  }
}
function sameDoubles(actual, expected, label) {
  assert.equal(actual.length, expected.length, label + ' length')
  for (let index = 0; index < expected.length; index += 1) {
    if (!Object.is(actual[index], expected[index])) assert.fail(`${label}[${index}] ${actual[index]} != ${expected[index]}`)
  }
}
function assertSameFacetResult(actual, expected, label) {
  assert.deepEqual(Object.keys(actual), Object.keys(expected), label + ' 键')
  for (const key of ['facetCount', 'backend', 'quantity', 'units', 'iterations', 'maxDelta']) assert.equal(actual[key], expected[key], `${label} ${key}`)
  assert.deepEqual(actual.wavelengths, expected.wavelengths, label + ' wavelengths')
  sameBits(actual.vertexPositions, expected.vertexPositions, label + ' vertexPositions')
  assert.deepEqual(actual.metrics.map(([id, name]) => [id, name]), expected.metrics.map(([id, name]) => [id, name]), label + ' 指标清单')
  for (let index = 0; index < expected.metrics.length; index += 1) sameBits(actual.metrics[index][2], expected.metrics[index][2], `${label} ${expected.metrics[index][0]}`)
  sameBits(actual.bandRadiosity, expected.bandRadiosity, label + ' bandRadiosity')
  // 几何模式的返回值没有 bandStates 字段。
  if (expected.bandStates !== undefined) sameBits(actual.bandStates, expected.bandStates, label + ' bandStates')
  else assert.equal(actual.bandStates, undefined, label + ' 几何模式不应有 bandStates')
}
function assertSameSample(actual, expected, label) {
  for (const key of ['kind', 'path', 'facetCount', 'sourceFacetCount', 'sampled', 'backend', 'iterations', 'maxDelta']) assert.equal(actual[key], expected[key], `${label} ${key}`)
  sameDoubles(actual.vertexPositions, expected.vertexPositions, label + ' vertexPositions')
  assert.deepEqual(actual.metrics.map(({ id, label: text }) => [id, text]), expected.metrics.map(({ id, label: text }) => [id, text]), label + ' 指标清单')
  for (let index = 0; index < expected.metrics.length; index += 1) sameDoubles(actual.metrics[index].values, expected.metrics[index].values, `${label} ${expected.metrics[index].id}`)
}
// 旧实现与新实现要么都抛错，要么结果相同。返回 { threw }。
function compareRead(path, geometryOnly, options, label) {
  let expected, expectedError, actual, actualError
  try { expected = referenceReadJson(path, geometryOnly) } catch (error) { expectedError = error }
  try { actual = reader.readFacetResult(path, geometryOnly, options) } catch (error) { actualError = error }
  assert.equal(Boolean(actualError), Boolean(expectedError), `${label}：新旧实现的成败不一致（新：${actualError?.message}；旧：${expectedError?.message}）`)
  if (!actualError) assertSameFacetResult(actual, expected, label)
  return { threw: Boolean(actualError), error: actualError }
}

const CHUNK_SIZES = [1, 2, 3, 5, 7, 16, 64, 1000, 4096, 4097, undefined]

// ---- 1. 与改前实现逐位一致 ---------------------------------------------------------------------------------------------

test('JSON 读取与改前整 Buffer 算法逐位一致（块大小 × 紧凑/缩进排版 × 完整/几何模式）', () => {
  for (const pretty of [false, true]) {
    const path = writeFacet(facetJsonText(12, 2, 11, { pretty }))
    const expected = referenceReadJson(path)
    const expectedGeometry = referenceReadJson(path, true)
    assert.equal(expected.iterations, 5, '先出现的 timing.bandSolves[].iterations 优先（改前行为，保持不变）')
    assert.equal(expected.maxDelta, 0.0125)
    for (const chunkBytes of CHUNK_SIZES) {
      const label = `pretty=${pretty} chunk=${chunkBytes}`
      assertSameFacetResult(reader.readFacetResult(path, false, { chunkBytes }), expected, label)
      assertSameFacetResult(reader.readFacetResult(path, true, { chunkBytes }), expectedGeometry, label + ' 几何')
    }
  }
})

test('数字与键名在任意位置跨块边界：块大小 1…64 字节逐一验证', () => {
  const path = writeFacet(facetJsonText(3, 2, 21))
  const expected = referenceReadJson(path)
  const expectedGeometry = referenceReadJson(path, true)
  const expectedSample = referenceSampleJson(path, 2)
  for (let chunkBytes = 1; chunkBytes <= 64; chunkBytes += 1) {
    assertSameFacetResult(reader.readFacetResult(path, false, { chunkBytes }), expected, `chunk=${chunkBytes}`)
    assertSameFacetResult(reader.readFacetResult(path, true, { chunkBytes }), expectedGeometry, `chunk=${chunkBytes} 几何`)
    assertSameSample(reader.sampleFacetResult(path, 2, false, { chunkBytes }), expectedSample, `chunk=${chunkBytes} 抽样`)
  }
})

test('环境变量 STREAM_STUDIO_FACET_READ_CHUNK_BYTES 与 options.chunkBytes 都能设置块大小', () => {
  assert.equal(reader.facetReadChunkBytes(), 8 * 1024 * 1024)
  assert.equal(reader.facetReadChunkBytes(0), 8 * 1024 * 1024)
  assert.equal(reader.facetReadChunkBytes(7), 7)
  assert.equal(reader.facetReadChunkBytes(1e12), 256 * 1024 * 1024)
  const path = writeFacet(facetJsonText(5, 2, 31))
  const expected = referenceReadJson(path)
  const previous = process.env.STREAM_STUDIO_FACET_READ_CHUNK_BYTES
  process.env.STREAM_STUDIO_FACET_READ_CHUNK_BYTES = '3'
  try {
    assert.equal(reader.facetReadChunkBytes(), 3)
    assertSameFacetResult(reader.readFacetResult(path), expected, '环境变量块大小 3')
    assert.equal(reader.facetReadChunkBytes(9), 9, 'options 优先于环境变量')
  } finally {
    if (previous === undefined) delete process.env.STREAM_STUDIO_FACET_READ_CHUNK_BYTES
    else process.env.STREAM_STUDIO_FACET_READ_CHUNK_BYTES = previous
  }
})

test('抽样读取与改前算法逐位一致（不抽样 / 抽样 / 只取几何，多种块大小）', () => {
  for (const pretty of [false, true]) {
    const path = writeFacet(facetJsonText(40, 3, 41, { pretty }))
    for (const [maximum, geometryOnly] of [[100, false], [7, false], [1, false], [13, true], [40, true]]) {
      const expected = referenceSampleJson(path, maximum, geometryOnly)
      for (const chunkBytes of [1, 5, 13, 64, 4097, undefined]) {
        assertSameSample(reader.sampleFacetResult(path, maximum, geometryOnly, { chunkBytes }), expected, `max=${maximum} geometry=${geometryOnly} chunk=${chunkBytes} pretty=${pretty}`)
      }
    }
  }
})

test('数组顺序不限；引擎不写的可选数组（温度、通量等）缺席时与改前一致', () => {
  // 只有必需指标 + bandRadiosity / bandStates（FacetRT 的真实布局）。
  const minimal = writeFacet(facetJsonText(6, 2, 51, { metrics: ['sunlit', 'radiosity', 'lightEnhancement'] }))
  assertSameFacetResult(reader.readFacetResult(minimal, false, { chunkBytes: 11 }), referenceReadJson(minimal), '仅必需指标')
  assert.equal(reader.readFacetResult(minimal).metrics.length, 3)
  // 缺 bandRadiosity / bandStates：返回空数组。
  const noBands = writeFacet(facetJsonText(6, 2, 52, { skip: ['bandRadiosity', 'bandStates'] }))
  assertSameFacetResult(reader.readFacetResult(noBands, false, { chunkBytes: 9 }), referenceReadJson(noBands), '无 band 数组')
  // 打乱指标顺序：改前会因“单向扫描”报缺少数组，现在按键匹配，与顺序无关；数值与顺序正常时的结果相同。
  const ordered = writeFacet(facetJsonText(6, 2, 53))
  const shuffled = writeFacet(facetJsonText(6, 2, 53, {
    order: ['vertexPositions', 'wavelengths', 'radiosity', 'sunlit', 'lightEnhancement', 'bandStates', 'temperature', 'netRadiation',
      'sensibleHeat', 'latentHeat', 'storageHeat', 'photovoltaicPower', 'bandRadiosity']
  }))
  const fromOrdered = reader.readFacetResult(ordered)
  const fromShuffled = reader.readFacetResult(shuffled, false, { chunkBytes: 17 })
  assert.deepEqual(fromShuffled.metrics.map(([id]) => id), fromOrdered.metrics.map(([id]) => id), '指标清单顺序固定')
  assert.equal(fromShuffled.facetCount, 6)
  assert.equal(fromShuffled.metrics.length, 9)
  // wavelengths 写在 bandRadiosity 之后且多于 1 个波段：无法确定个数，明确指出 wavelengths 的问题（而不是读出垃圾）。
  const late = writeFacet(facetJsonText(4, 3, 54, { order: ['vertexPositions', 'sunlit', 'radiosity', 'lightEnhancement', 'bandRadiosity', 'bandStates', 'wavelengths'] }))
  assert.throws(() => reader.readFacetResult(late), /bandRadiosity 之前没有读到 wavelengths.*无法确定波段数/)
})

// ---- 2. 非有限值容忍 -----------------------------------------------------------------------------------------------------

const SPECIAL_TOKENS = [
  ['null', Number.NaN], ['nan', Number.NaN], ['NaN', Number.NaN], ['-nan', Number.NaN], ['nan(ind)', Number.NaN], ['-nan(ind)', Number.NaN],
  ['-NaN', Number.NaN], ['1.#QNAN', Number.NaN], ['-1.#IND', Number.NaN],
  ['inf', Infinity], ['-inf', -Infinity], ['+inf', Infinity], ['Infinity', Infinity], ['-Infinity', -Infinity], ['INF', Infinity], ['1.#INF', Infinity],
  ['1e999', Infinity], ['-1e999', -Infinity]
]

test('null / nan / inf 等非有限值读成 NaN / ±Infinity，不再整体抛“包含无效数值”', () => {
  const n = 5 // 每个指标 10 个数，vertexPositions 45 个
  const place = (offset) => Object.fromEntries(SPECIAL_TOKENS.map(([text], index) => [offset + index, text]))
  const tokens = { vertexPositions: place(3), radiosity: { 0: 'nan', 9: '-inf' }, sunlit: { 4: 'null' }, temperature: { 2: 'Infinity' }, bandRadiosity: { 1: 'nan(ind)' } }
  const path = writeFacet(facetJsonText(n, 1, 61, { tokens }))
  for (const chunkBytes of [1, 4, 7, undefined]) {
    const result = reader.readFacetResult(path, false, { chunkBytes })
    SPECIAL_TOKENS.forEach(([text, expected], index) => {
      assert.ok(Object.is(result.vertexPositions[3 + index], expected), `vertexPositions[${3 + index}] 文本 ${text} 应为 ${expected}，实际 ${result.vertexPositions[3 + index]}`)
    })
    const metric = (id) => result.metrics.find(([name]) => name === id)[2]
    assert.ok(Number.isNaN(metric('radiosity')[0]) && metric('radiosity')[9] === -Infinity)
    assert.ok(Number.isNaN(metric('sunlit')[4]))
    assert.equal(metric('temperature')[2], Infinity)
    assert.ok(Number.isNaN(result.bandRadiosity[1]))
    // 非特殊位置的值不受影响：与改前算法逐位一致（把特殊文本换回普通数后比较）。
    const plain = writeFacet(facetJsonText(n, 1, 61, {}))
    const baseline = referenceReadJson(plain)
    assert.equal(result.facetCount, baseline.facetCount)
    sameBits(result.vertexPositions.subarray(0, 3), baseline.vertexPositions.subarray(0, 3), '特殊值之前的数值')
    sameBits(result.vertexPositions.subarray(3 + SPECIAL_TOKENS.length), baseline.vertexPositions.subarray(3 + SPECIAL_TOKENS.length), '特殊值之后的数值')
  }
  // 改前遇到这些文本整体失败；确认参照实现确实会抛，说明本测试在测新增的容忍行为。
  assert.throws(() => referenceReadJson(path), /包含无效数值/)
})

test('wavelengths 与抽样路径同样容忍非有限值；几何模式只取有限的正波长', () => {
  const tokens = { vertexPositions: { 0: 'nan', 10: '-inf', 17: 'null' }, radiosity: { 1: 'inf', 3: 'nan' } }
  const path = writeFacet(facetJsonText(2, 3, 71, { tokens, wavelengthsText: '[450,nan,650,null]' }))
  const full = reader.readFacetResult(path, false, { chunkBytes: 5 })
  assert.deepEqual(full.wavelengths, [450, 650])
  assert.equal(full.bandRadiosity.length, 4 * 4, 'bandRadiosity 按原始 4 个波长条目个数读取')
  assert.deepEqual(reader.readFacetResult(path, true, { chunkBytes: 5 }).wavelengths, [450, 650])
  assert.ok(Number.isNaN(full.vertexPositions[0]) && full.vertexPositions[10] === -Infinity && Number.isNaN(full.vertexPositions[17]))
  const sampled = reader.sampleFacetResult(path, 2, false, { chunkBytes: 3 })
  assert.ok(Number.isNaN(sampled.vertexPositions[0]) && sampled.vertexPositions[10] === -Infinity)
  const radiosity = sampled.metrics.find(({ id }) => id === 'radiosity').values
  assert.equal(radiosity[1], Infinity)
  assert.ok(Number.isNaN(radiosity[3]))
  // 抽样只解析被选面元的数值：未被选中位置的垃圾文本被跳过（与改前一致）。
  const skipped = writeFacet(facetJsonText(4, 1, 72, { tokens: { sunlit: { 3: 'garbage?' } } }))
  assertSameSample(reader.sampleFacetResult(skipped, 2, false, { chunkBytes: 6 }), referenceSampleJson(skipped, 2), '抽样跳过垃圾位置')
})

test('真正的垃圾文本仍报“包含无效数值”，并指出数组名与位置', () => {
  for (const [key, index, text] of [['radiosity', 2, 'abc'], ['vertexPositions', 0, '--1'], ['temperature', 5, '1 2'], ['lightEnhancement', 1, '0x']]) {
    const path = writeFacet(facetJsonText(4, 1, 81, { tokens: { [key]: { [index]: text } } }))
    for (const chunkBytes of [3, undefined]) {
      assert.throws(() => reader.readFacetResult(path, false, { chunkBytes }), (error) => {
        assert.match(error.message, /包含无效数值/)
        assert.ok(error.message.includes(key), error.message)
        assert.ok(error.message.includes(`第 ${index + 1} 个`), error.message)
        return true
      })
    }
  }
  const sampled = writeFacet(facetJsonText(4, 1, 82, { tokens: { sunlit: { 0: 'abc' } } }))
  assert.throws(() => reader.sampleFacetResult(sampled, 4), /sunlit 包含无效数值/)
})

test('数值解析：快速路径与 Number() 逐位一致，并识别特殊文本', () => {
  const random = lcg(99)
  const parse = (text) => reader.parseFacetNumberBytes(Buffer.from(text, 'latin1'), 0, text.length)
  const samples = ['0', '-0', '1', '-1', '123456789', '0.1', '.5', '5.', '1e5', '1E-5', '1e+22', '1e-22', '9007199254740993', '123456789012345678',
    '0.000000000000000000001234', '1.5e300', '5e-324', '4.9e-324', '1e23', '0.30000000000000004', '  7  ', '1_0', '1e', 'e5', '', '-', '.']
  for (let index = 0; index < 20000; index += 1) samples.push(numberText(random))
  for (let index = 0; index < 5000; index += 1) samples.push(String((random() - 0.5) * 10 ** Math.floor(random() * 40 - 20)))
  for (const text of samples) {
    const expected = Number(text.trim() === '' ? 'x' : text)
    const actual = parse(text)
    if (Number.isNaN(expected)) assert.equal(actual, undefined, `文本 ${JSON.stringify(text)} 应判为无效`)
    else assert.ok(Object.is(actual, expected), `文本 ${JSON.stringify(text)}：${actual} != ${expected}`)
  }
  for (const [text, expected] of SPECIAL_TOKENS) assert.ok(Object.is(parse(text), expected), text)
  assert.equal(parse('nan 1'), undefined)
  assert.equal(parse('infinite'), undefined)
  assert.equal(parse('nullish'), undefined)
})

// ---- 3. 截断与损坏 -------------------------------------------------------------------------------------------------------

test('文件在任意字节处被截断：行为与改前一致，新实现只会更严格（被截断的数值不再当成完整值）', () => {
  const text = facetJsonText(2, 2, 91)
  const bytes = Buffer.from(text, 'utf8')
  const directory = join(root, 'truncate-sweep')
  mkdirSync(directory, { recursive: true })
  const path = join(directory, 'facetrt.json')
  let threw = 0
  // 数据区（vertexPositions 起）每 2 字节一个截断点（奇偶两种对齐都会遇到；已另用逐字节扫描验证过一次），表头区每 7 字节一个。
  const dataStart = text.indexOf('"vertexPositions"') - 4
  for (let cut = 0; cut <= bytes.length; cut += (cut < dataStart ? 7 : 2)) {
    writeFileSync(path, bytes.subarray(0, cut))
    // 完整读取：新旧实现要么都报错，要么结果逐位相同（改前对完整读取本来就要求数组个数恰好、以 ']' 结尾）。
    for (const chunkBytes of (cut % 4 === 0 || cut === bytes.length ? [3, undefined] : [3])) {
      const outcome = compareRead(path, false, { chunkBytes }, `截断于 ${cut}/${bytes.length} 字节 chunk=${chunkBytes}`)
      if (outcome.threw) { threw += 1; assert.match(outcome.error.message, /facetCount|缺少|不完整|无效|三角形/, `报错信息不明确：${outcome.error.message}`) }
    }
    if (cut % 3 !== 0 && cut !== bytes.length) continue // 抽样与几何模式每 3 个截断点检查一次，控制耗时
    // 抽样：改前在最后一个被选数值恰好被截断时会把半个数值当成完整值读出；新实现报“数据不完整”。
    // 因此只要求：改前报错则新实现必须报错；新实现读出时与改前逐位相同。
    let expected, expectedError, actual, actualError
    try { expected = referenceSampleJson(path, 2) } catch (error) { expectedError = error }
    try { actual = reader.sampleFacetResult(path, 2) } catch (error) { actualError = error }
    if (expectedError) assert.ok(actualError, `抽样截断于 ${cut}：改前报错，新实现不应读出结果`)
    if (!actualError) assertSameSample(actual, expected, `抽样截断于 ${cut}`)
    // 几何模式：同样不允许比改前宽松（改前对 wavelengths 数组中途结束会静默返回部分波长，现在报“不完整”）。
    let geometryExpectedError, geometryActual, geometryActualError
    try { referenceReadJson(path, true) } catch (error) { geometryExpectedError = error }
    try { geometryActual = reader.readFacetResult(path, true, { chunkBytes: 3 }) } catch (error) { geometryActualError = error }
    if (geometryExpectedError) assert.ok(geometryActualError, `几何模式截断于 ${cut} 改前报错，新实现不应返回结果`)
    if (geometryActual) assertSameFacetResult(geometryActual, referenceReadJson(path, true), `几何模式截断于 ${cut}`)
  }
  assert.ok(threw > bytes.length / 4, '大部分截断位置应当报错')
  writeFileSync(path, bytes)
  assert.equal(compareRead(path, false, { chunkBytes: 3 }, '完整文件').threw, false, '完整文件应当能读出')
})

test('损坏的报错信息明确：截断在数组中途 / 缺少数组 / 个数不符 / 空文件 / 表头损坏', () => {
  const text = facetJsonText(4, 1, 101)
  const cutAt = (marker, extra = 0) => text.slice(0, text.indexOf(marker) + extra)
  const read = (content, options) => reader.readFacetResult(writeFacet(content), false, options)
  // 截断在 radiosity 数组中途（数值被切成一半）。
  assert.throws(() => read(cutAt('"radiosity"', 40)), /radiosity 数据不完整.*被截断/)
  assert.throws(() => read(cutAt('"radiosity"', 40), { chunkBytes: 2 }), /radiosity 数据不完整.*被截断/)
  // 截断在 vertexPositions 数组中途。
  assert.throws(() => read(cutAt('"vertexPositions"', 60)), /vertexPositions 数据不完整/)
  // 截断位置落在数值中间或分隔符处都要明确指出“文件在第 N 个数值附近结束”（块大小 7，数值一定会被块边界切开）。
  for (let extra = 20; extra <= 60; extra += 1) {
    assert.throws(() => read(cutAt('"radiosity"', extra), { chunkBytes: 7 }), /radiosity 数据不完整：文件在第 \d+ 个数值附近结束/, `radiosity 后 ${extra} 字节处截断`)
  }
  // wavelengths（个数不定的数组）被截断：改前会静默返回读到的部分波长，现在报错。完整读取与只取几何都一样。
  for (let extra = 16; extra <= 19; extra += 1) {
    const truncated = writeFacet(cutAt('"wavelengths"', extra))
    assert.throws(() => reader.readFacetResult(truncated, true, { chunkBytes: 5 }), /wavelengths 数据不完整：文件在第 \d+ 个数值附近结束/, `wavelengths 后 ${extra} 字节处截断`)
    assert.throws(() => reader.readFacetResult(truncated, false), /wavelengths 数据不完整/)
  }
  // 截断在两个数组之间：必需数组缺失。
  assert.throws(() => read(cutAt('"radiosity"')), /缺少 radiosity 数组/)
  // 没有任何数组。
  assert.throws(() => read(text.slice(0, text.indexOf('"vertexPositions"'))), /缺少完整的三角形坐标/)
  // 键存在但后面没有 '['（文件在写出键之后立即结束）。
  assert.throws(() => read(cutAt('"sunlit"', 8)), /缺少 sunlit 数组/)
  // 个数与面元数不符：比预期少 / 多。
  assert.throws(() => read(text.replace(/("sunlit": \[)([^,\]]+),/, (match, open) => open)), /sunlit 数据不完整：只有 7 个数值，应为 8 个/)
  assert.throws(() => read(text.replace(/("sunlit": \[)/, (match) => match + '1,')), /sunlit 数据不完整：数值个数与面元数不符/)
  // 空文件、没有 facetCount、facetCount 无效。
  assert.throws(() => read(''), /缺少有效的 facetCount/)
  assert.throws(() => read(text.replace('"facetCount": 4', '"facetCount": 0')), /缺少有效的 facetCount/)
  // facetCount 被改成极大值：不去分配巨大数组，直接说明数据装不下。
  assert.throws(() => read(text.replace('"facetCount": 4', '"facetCount": 900000000')), /vertexPositions 数据不完整：文件仅 \d+ 字节/)
  assert.throws(() => reader.readFacetResult(join(root, '不存在', 'facetrt.json')), /找不到面元结果/)
})

test('单个“数值”超过 4096 字节（文件损坏）明确报错，而不是无限读取', () => {
  const text = facetJsonText(2, 1, 111, { tokens: { vertexPositions: { 4: '1'.repeat(6000) } } })
  assert.throws(() => reader.readFacetResult(writeFacet(text), false, { chunkBytes: 1024 }), /超过 4096 字节的单个数值/)
})

// ---- 4. 定长记录文件的分片读取 ---------------------------------------------------------------------------------------------

function writeFloats(name, count, seed) {
  const random = lcg(seed)
  const bits = new Uint32Array(count)
  for (let index = 0; index < count; index += 1) bits[index] = Math.floor(random() * 4294967296)
  // 混入非规格化数、负零、无穷与带有效载荷的 NaN，验证逐位保持。
  if (count > 6) { bits[0] = 0x80000000; bits[1] = 0x7f800000; bits[2] = 0xff800000; bits[3] = 0x7fc00001; bits[4] = 0x00000001; bits[5] = 0x7f800001 }
  const path = join(root, name)
  writeFileSync(path, Buffer.from(bits.buffer))
  return { path, whole: Buffer.from(bits.buffer), bits }
}
// 有限的中等大小 float32（可经 JSON 往返而不改变数值），用于需要经 HTTP 返回的数据。
function writeFiniteFloats(name, count, seed) {
  const random = lcg(seed)
  const values = Float32Array.from({ length: count }, () => Math.fround((random() - 0.5) * 2000 + 0.25))
  const path = join(root, name)
  const whole = Buffer.from(values.buffer)
  writeFileSync(path, whole)
  return { path, whole, values }
}
const sameFloat = (actual, expected, label) => assert.ok(Object.is(actual, expected), `${label}: ${actual} != ${expected}`)

test('RecordFileReader：密集 / 稀疏策略、窗口滑动、越界与截断', () => {
  const { path, whole } = writeFloats('records.bin', 5000, 5)
  const recordFloats = 5
  const recordBytes = recordFloats * 4
  for (const [options, label] of [[{ windowBytes: 64 }, '小窗口密集'], [{ windowBytes: 64, strideBytes: 1e6 }, '稀疏'], [{}, '缺省']]) {
    const file = new reader.RecordFileReader(path, options)
    try {
      assert.equal(file.length, whole.length)
      const random = lcg(7)
      const order = Array.from({ length: 400 }, () => Math.floor(random() * 1000))
      for (const record of [...order.slice().sort((a, b) => a - b), ...order]) { // 先升序，再随机（含回退）
        file.ensure(record * recordBytes, recordBytes)
        for (let field = 0; field < recordFloats; field += 1) {
          sameFloat(file.floatAt(record * recordBytes + field * 4), whole.readFloatLE(record * recordBytes + field * 4), `${label} 记录 ${record} 字段 ${field}`)
        }
      }
      // 不先 ensure 也能取值（自动补读）。
      sameFloat(file.floatAt(4 * 3), whole.readFloatLE(12), label + ' 自动补读')
      sameFloat(file.floatAt(whole.length - 4), whole.readFloatLE(whole.length - 4), label + ' 末尾')
      assert.throws(() => file.floatAt(whole.length), RangeError)
      assert.throws(() => file.floatAt(-4), RangeError)
      assert.throws(() => file.floatAt(Number.NaN), RangeError)
      assert.throws(() => file.ensure(whole.length - 8, 16), RangeError)
    } finally { file.close() }
    file.close() // 重复关闭无副作用
  }
  // 文件在读取期间被截断：报“数据不完整”而不是读出垃圾。
  const shrinking = writeFloats('shrinking.bin', 1000, 6)
  const file = new reader.RecordFileReader(shrinking.path, { windowBytes: 64 })
  try {
    file.ensure(0, 20)
    truncateSync(shrinking.path, 100)
    assert.throws(() => file.ensure(2000, 20), /数据不完整/)
  } finally { file.close() }
})

test('loadVisibleSurfaceRecords 取出的记录与整文件读入后逐位相同（含重复面、无数据像元、稀疏大文件）', () => {
  for (const [surfaceCount, recordFloats, pixelCount, label] of [[50, 7, 30, '密集小文件'], [20000, 40, 12, '稀疏（间隔 > 64 KB）'], [3000, 11, 4000, '像元多于面']]) {
    const { path, whole } = writeFloats(`surfaces-${surfaceCount}.bin`, surfaceCount * recordFloats, surfaceCount)
    const random = lcg(surfaceCount)
    const image = new Int32Array(pixelCount)
    for (let pixel = 0; pixel < pixelCount; pixel += 1) image[pixel] = random() < 0.2 ? -1 : Math.floor(random() * surfaceCount)
    const visible = reader.loadVisibleSurfaceRecords(path, image, recordFloats, surfaceCount)
    assert.equal(visible.recordFloats, recordFloats)
    assert.equal(visible.slotImage.length, pixelCount)
    const distinct = new Set(Array.from(image).filter((side) => side >= 0)).size
    assert.equal(visible.records.length, distinct * recordFloats, label + ' 只读可见面的记录')
    for (let pixel = 0; pixel < pixelCount; pixel += 1) {
      if (image[pixel] < 0) { assert.equal(visible.slotImage[pixel], -1); continue }
      for (let field = 0; field < recordFloats; field += 1) {
        sameFloat(visible.records[visible.slotImage[pixel] * recordFloats + field], whole.readFloatLE((image[pixel] * recordFloats + field) * 4), `${label} 像元 ${pixel} 字段 ${field}`)
      }
    }
  }
  // 没有可见像元：不打开文件也不报错。
  const empty = reader.loadVisibleSurfaceRecords(join(root, '不存在.bin'), new Int32Array(8).fill(-1), 5, 10)
  assert.equal(empty.records.length, 0)
  assert.ok(empty.slotImage.every((slot) => slot === -1))
  // 面序号越界、文件比记录短：明确报错。
  const { path } = writeFloats('surfaces-short.bin', 100, 3)
  assert.throws(() => reader.loadVisibleSurfaceRecords(path, Int32Array.of(0, 11), 5, 10), RangeError)
  assert.throws(() => reader.loadVisibleSurfaceRecords(path, Int32Array.of(0, 30), 5, 40), /越界|超出|数据不完整/)
})

test('readFloat32LEFile 分块读入与整文件解码逐位相同；文件过短报“数据不完整”', () => {
  const { path, whole } = writeFloats('floats.bin', 3001, 8)
  const expected = new Float32Array(3001)
  for (let index = 0; index < expected.length; index += 1) expected[index] = whole.readFloatLE(index * 4)
  for (const chunkBytes of [4, 5, 12, 4096, undefined]) sameBits(reader.readFloat32LEFile(path, 3001, { chunkBytes }), expected, `chunk=${chunkBytes}`)
  sameBits(reader.readFloat32LEFile(path, 10), expected.subarray(0, 10), '只取前 10 个')
  assert.equal(reader.readFloat32LEFile(path, 0).length, 0)
  assert.throws(() => reader.readFloat32LEFile(path, 3002), /数据不完整/)
})

// ---- 5. server.mjs：三维过程结果按偏移读取 --------------------------------------------------------------------------------

test('/api/results/read：面元与体元过程结果按偏移读取，值与直接解码 .bin 一致', async () => {
  serverModule = await import(new URL('../server.mjs', import.meta.url))
  const { server } = serverModule
  await new Promise((resolveListen) => server.listen(0, '127.0.0.1', resolveListen))
  const base = `http://127.0.0.1:${server.address().port}`
  const readResult = async (path) => {
    const response = await fetch(base + '/api/results/read', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ path }) })
    const body = await response.json()
    assert.equal(response.status, 200, JSON.stringify(body))
    return body
  }
  const runDirectory = join(root, 'process-run')
  mkdirSync(runDirectory, { recursive: true })

  // 面元：几何来自 faceteb.json（JSON 格式，经新的流式抽样读取），每面元正反 2 条记录，字段取记录中的不同偏移。
  const facets = 300
  const recordFloats = 6
  writeFileSync(join(runDirectory, 'faceteb.json'), facetJsonText(facets, 1, 121), 'utf8')
  const facetData = writeFiniteFloats('process-run/faceteb_T=12-00.bin', facets * 2 * recordFloats, 122)
  writeFileSync(join(runDirectory, 'faceteb_T=12-00.json'), JSON.stringify({
    kind: 'facet-energy-process', geometry: 'facet', facetCount: facets, geometryFile: 'faceteb.json', dataFile: 'faceteb_T=12-00.bin',
    recordFloats, processType: 'energy', time: '12-00', node: 3, fields: [{ id: 'late', label: '后字段', offset: 5 }, { id: 'early', offset: 1 }]
  }))
  const facet = await readResult(join(runDirectory, 'faceteb_T=12-00.json'))
  assert.equal(facet.kind, 'facet')
  assert.equal(facet.facetCount, facets)
  assert.equal(facet.metrics.length, 2)
  assert.equal(facet.metrics[0].label, '后字段')
  assert.equal(facet.node, 3)
  const geometry = referenceSampleJson(join(runDirectory, 'faceteb.json'), 1000000, true)
  for (let index = 0; index < geometry.vertexPositions.length; index += 1) assert.ok(facet.vertexPositions[index] === geometry.vertexPositions[index], `vertexPositions[${index}]`) // -0 经 JSON 变成 0，用 === 比较
  for (let sample = 0; sample < facets; sample += 1) {
    for (let side = 0; side < 2; side += 1) {
      const record = (sample * 2 + side) * recordFloats
      assert.equal(facet.metrics[0].values[sample * 2 + side], facetData.whole.readFloatLE((record + 5) * 4), `面元 ${sample} 面 ${side} late`)
      assert.equal(facet.metrics[1].values[sample * 2 + side], facetData.whole.readFloatLE((record + 1) * 4), `面元 ${sample} 面 ${side} early`)
    }
  }

  // 体元：位置取记录的第 0/1/2 个 float，温度取第 3 个，土壤分层取第 4、5 个。
  const voxels = 400
  const voxelRecordFloats = 7
  const voxelData = writeFiniteFloats('process-run/voxeleb_T=12-00.bin', voxels * voxelRecordFloats, 123)
  writeFileSync(join(runDirectory, 'voxeleb_T=12-00.json'), JSON.stringify({
    kind: 'voxel-energy-process', geometry: 'voxel', voxelCount: voxels, dataFile: 'voxeleb_T=12-00.bin', recordFloats: voxelRecordFloats,
    voxelSize: 2, positionOffsets: [0, 1, 2], processType: 'energy', time: '12-00', node: 3,
    fields: [{ id: 'temperature', label: '温度', offset: 3 }], soilProfile: { layerCount: 2, offsets: [4, 5], depths: [0.1, 0.5] }
  }))
  const voxel = await readResult(join(runDirectory, 'voxeleb_T=12-00.json'))
  assert.equal(voxel.kind, 'voxel')
  assert.equal(voxel.voxelCount, voxels)
  assert.equal(voxel.voxelSize, 2)
  assert.deepEqual(voxel.soilProfile.depths, [0.1, 0.5])
  for (let index = 0; index < voxels; index += 1) {
    const record = index * voxelRecordFloats
    for (let axis = 0; axis < 3; axis += 1) assert.equal(voxel.voxelPositions[index * 3 + axis], voxelData.whole.readFloatLE((record + axis) * 4))
    assert.equal(voxel.metrics[0].values[index], voxelData.whole.readFloatLE((record + 3) * 4))
    assert.equal(voxel.soilProfile.values[0][index], voxelData.whole.readFloatLE((record + 4) * 4))
    assert.equal(voxel.soilProfile.values[1][index], voxelData.whole.readFloatLE((record + 5) * 4))
  }

  // 数据文件比元数据声明的短：报“二进制数据不完整”。
  writeFileSync(join(runDirectory, 'short.json'), JSON.stringify({
    kind: 'voxel-energy-process', geometry: 'voxel', voxelCount: voxels, dataFile: 'short.bin', recordFloats: voxelRecordFloats, fields: [{ id: 'temperature', offset: 3 }]
  }))
  writeFileSync(join(runDirectory, 'short.bin'), voxelData.whole.subarray(0, 4000))
  const response = await fetch(base + '/api/results/read', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ path: join(runDirectory, 'short.json') }) })
  assert.equal(response.status, 400)
  assert.match((await response.json()).error, /体元过程二进制数据不完整/)
  rmSync(join(runDirectory, 'short.bin'))
})

// ---- 6. server.mjs：FacetEB 耦合节点出图只读可见面的记录 -----------------------------------------------------------------------

// 读取 writeFloatTiff 写出的单条带、像素交错 float32 TIFF。
function readFloatTiff(path) {
  const bytes = readFileSync(path)
  const tags = {}
  for (let index = 0; index < bytes.readUInt16LE(8); index += 1) {
    const offset = 10 + index * 12
    tags[bytes.readUInt16LE(offset)] = bytes.readUInt32LE(offset + 8)
  }
  const values = new Float32Array(tags[256] * tags[257] * tags[277])
  for (let index = 0; index < values.length; index += 1) values[index] = bytes.readFloatLE(tags[273] + index * 4)
  return { width: tags[256], height: tags[257], samples: tags[277], values }
}

function runFacetStepWorker(workerData) {
  return new Promise((resolveRun, rejectRun) => {
    const worker = new Worker(new URL('../server.mjs', import.meta.url), { workerData: { kind: 'facet-step', ...workerData }, execArgv: [] })
    let result, failure
    worker.on('message', (message) => { result = message })
    worker.on('error', (error) => { failure = error })
    worker.on('exit', (code) => (failure || !result ? rejectRun(failure || new Error('节点出图线程异常结束：' + code)) : resolveRun(result)))
  })
}

test('FacetEB 耦合节点出图：只读可见面的记录，TIFF 值与记录一一对应，出图后节点文件被删除', async () => {
  const { createDefaultProject, stringifyProject, sensorBandValues } = await import('../src/renderer/src/project-schema.js')
  const grid = 8
  const size = 24
  // 太阳在地平线之上（平整地面无遮挡，全部受光）与之下（全部背阴）：直射 / 阴影两个字段的选择必须与光照状态一致。
  for (const [temperature, solarZenith] of [[true, 30], [false, 30], [true, 120], [false, 120]]) {
    const sunlit = solarZenith < 90
    const directory = join(root, `step-export-${temperature}-${solarZenith}`)
    mkdirSync(join(directory, '.facet_steps'), { recursive: true })
    const project = createDefaultProject({ mode: 'eFacetEB', name: 'step-export' })
    Object.assign(project.configuration.sensor, { x: size, y: size, temperature, image: true })
    writeFileSync(join(directory, 'project.json'), stringifyProject(project))
    const bands = sensorBandValues(project.configuration.sensor)
    // 平铺整个场景的 grid×grid 个方格，每格 2 个三角形（面元序号 = (i·grid + j)·2 + 三角形号）。
    const { x: sceneX, y: sceneY } = project.configuration.scene
    const vertices = []
    for (let i = 0; i < grid; i += 1) {
      for (let j = 0; j < grid; j += 1) {
        const x0 = -sceneX / 2 + i * sceneX / grid, x1 = x0 + sceneX / grid, z0 = -sceneY / 2 + j * sceneY / grid, z1 = z0 + sceneY / grid
        vertices.push(x0, 0, z0, x1, 0, z0, x0, 0, z1, x1, 0, z0, x1, 0, z1, x0, 0, z1)
      }
    }
    const facetCount = grid * grid * 2
    writeFileSync(join(directory, 'faceteb.json'), JSON.stringify({
      backend: 'HiStream Facet RT-EB coupled (test)', facetCount, quantity: 'spectral radiance', units: 'W m-2 sr-1 um-1', vertexPositions: vertices, wavelengths: bands
    }))
    // 节点文件：每个面（面元×2+面）一条记录，值 = 面序号×1000 + 字段号 + 0.5（float32 精确可表示），可从影像值反推取的是哪条记录的哪个字段。
    const recordFloats = 11 + 2 * bands.length
    const surfaceCount = facetCount * 2
    const records = new Float32Array(surfaceCount * recordFloats)
    for (let surface = 0; surface < surfaceCount; surface += 1) for (let field = 0; field < recordFloats; field += 1) records[surface * recordFloats + field] = surface * 1000 + field + 0.5
    const stepFile = join(directory, '.facet_steps', 'energy_T=DOY195_12-00.bin')
    writeFileSync(stepFile, Buffer.from(records.buffer))
    const result = await runFacetStepWorker({
      jsonPath: join(directory, 'faceteb.json'), inputPath: join(directory, 'project.json'),
      step: { node: 11, token: 'DOY195_12-00', julianTime: 195.5, solarZenith, solarAzimuth: 135 }
    })
    const tiff = readFloatTiff(result.tifPath)
    assert.equal(tiff.width, size)
    assert.equal(tiff.samples, temperature ? 1 : bands.length)
    assert.equal(result.visiblePixels, size * size, '平铺整个场景，每个像元都应看到一个面')
    const cellOf = (pixelRow, pixelColumn) => {
      const surface = Math.floor(tiff.values[(pixelRow * size + pixelColumn) * tiff.samples] / 1000)
      const cell = (surface >> 1) >> 1
      return [Math.floor(cell / grid), cell % grid]
    }
    for (let pixel = 0; pixel < size * size; pixel += 1) {
      const first = tiff.values[pixel * tiff.samples]
      const surface = Math.floor(first / 1000)
      assert.ok(surface >= 0 && surface < surfaceCount, `像元 ${pixel} 的面序号 ${surface} 无效`)
      const firstField = first - surface * 1000 - 0.5
      assert.ok(temperature ? (firstField === 9 || firstField === 10) : (firstField === 11 || firstField === 12), `像元 ${pixel} 取到了意外的字段 ${firstField}`)
      const shaded = temperature ? firstField === 10 : firstField === 12
      assert.equal(shaded, !sunlit, `像元 ${pixel} 的光照状态与太阳高度不符`)
      for (let band = 0; band < tiff.samples; band += 1) {
        const expectedField = temperature ? (shaded ? 10 : 9) : 11 + 2 * band + (shaded ? 1 : 0)
        assert.equal(tiff.values[pixel * tiff.samples + band], surface * 1000 + expectedField + 0.5, `像元 ${pixel} 波段 ${band}`)
      }
    }
    // 平行投影俯视：影像中心看到场景中心的方格，四个角看到四个角上的方格。
    const [centerRow, centerColumn] = cellOf(size / 2, size / 2)
    assert.ok(Math.abs(centerRow - grid / 2) <= 1 && Math.abs(centerColumn - grid / 2) <= 1, `影像中心看到方格 (${centerRow}, ${centerColumn})`)
    for (const [row, column] of [[0, 0], [0, size - 1], [size - 1, 0], [size - 1, size - 1]]) {
      const [cellRow, cellColumn] = cellOf(row, column)
      assert.ok((cellRow <= 1 || cellRow >= grid - 2) && (cellColumn <= 1 || cellColumn >= grid - 2), `影像角点 (${row}, ${column}) 看到方格 (${cellRow}, ${cellColumn})`)
    }
    assert.equal(existsSync(stepFile), false, '出图成功后节点文件应被删除（读取时不持有句柄）')
  }
})