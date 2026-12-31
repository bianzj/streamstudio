// ==========================================================================
// 文件：server/facet-result.mjs
// 功能：FacetRT / FacetEB 结果文件（facetrt.json / faceteb.json）读取器，同时支持
//       control.facetOutputFormat = json（旧格式，整文件内联数组）与 binary（元数据 JSON + float32 旁路 .bin，
//       规范见 docs/facet-binary-output.md）。两种格式返回完全相同的结果形状。
// 导出：readFacetResult（完整类型化数组）、sampleFacetResult（三维显示抽样）、isFacetResultFile、
//       facetResultFormat、facetResultCount、facetSidecarFiles / facetResultBytes / copyFacetSidecars /
//       removeFacetResult（旁路文件管理）、MAX_RESULT_BYTES、
//       facetReadChunkBytes / parseFacetNumberBytes（流式读取的块大小与数值解析）、
//       assertResultFileSize、RecordFileReader / loadVisibleSurfaceRecords / readFloat32LEFile（定长记录文件的分片读取，供 server.mjs 使用）。
// 说明：JSON 格式的读取为流式（按块读盘、增量解析，不再把整个文件读进内存），解析结果与改前逐位一致；
//       二进制格式一直按偏移分片读取。过程数据 .bin、FacetEB 节点 .bin 等定长记录文件也只读取用得到的记录。
// ==========================================================================

import { closeSync, copyFileSync, existsSync, fstatSync, openSync, readFileSync, readSync, statSync, unlinkSync } from 'node:fs'
import { basename, dirname, join, resolve } from 'node:path'

// 单个结果文件（JSON，或二进制格式中的单个数组）超过该字节数时拒绝读取。
export const MAX_RESULT_BYTES = Number(process.env.STREAM_STUDIO_MAX_RESULT_BYTES) || 8 * 1024 * 1024 * 1024
// 三维显示的面元/体元采样上限（仅用于前端显示；磁盘上的结果保留全部面元）。
export const THREE_DIMENSIONAL_FACET_SAMPLE_LIMIT = 1000000

// ==========================================================================
// 大文件读取（流式 / 按偏移分片）
// 面元结果（facetrt.json / faceteb.json）和三维过程数据可达数 GB。读取器不再把整个文件放进一个 Buffer
// （改前峰值内存≈文件大小 + 全部数组），而是按块顺序读盘、增量解析，额外内存只剩一个块缓冲区
// 与调用方确实要用到的数组。
// ==========================================================================

// 流式读取的块大小：缺省 8 MiB；可由环境变量 STREAM_STUDIO_FACET_READ_CHUNK_BYTES 或调用方的 options.chunkBytes 覆盖
// （单元测试用很小的值覆盖块边界）。
const DEFAULT_READ_CHUNK_BYTES = 8 * 1024 * 1024
const MAX_READ_CHUNK_BYTES = 256 * 1024 * 1024
// 单个数值 / 键名 / 标量文本允许跨块保留的最大字节数；超过说明文件已损坏（正常数值不会超过 30 字节）。
const TOKEN_CARRY_BYTES = 4096

// 解析读取块的字节预算并处理无效设置。
export function facetReadChunkBytes(override) {
  const value = Math.floor(Number(override ?? process.env.STREAM_STUDIO_FACET_READ_CHUNK_BYTES))
  return value >= 1 ? Math.min(value, MAX_READ_CHUNK_BYTES) : DEFAULT_READ_CHUNK_BYTES
}

// 按量级把字节数格式化成诊断文本。
const bytesLabel = (bytes) => (bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(1)} GB`
  : bytes >= 1024 ** 2 ? `${(bytes / 1024 ** 2).toFixed(0)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`)

// 文件超过 MAX_RESULT_BYTES 时拒绝（与改前整文件读入时的提示相同）；返回文件字节数。
// 读取已改为流式 / 分片，内存不再随文件大小增长；这里保留上限是为了保持“单个结果文件上限”这一对外行为不变。
export function assertResultFileSize(path) {
  const { size } = statSync(path)
  if (size > MAX_RESULT_BYTES) {
    throw new Error(`结果文件 ${bytesLabel(size)} 超过上限 ${bytesLabel(MAX_RESULT_BYTES)}，请减少面元数量或简化 OBJ`)
  }
  return size
}

// 2026-12-15：删除无调用者的 readLargeFileSync（整文件读入 Buffer；读取早已改为流式 / 分片）。

// --------------------------------------------------------------------------
// 数值解析：与 Number(文本) 逐位一致，同时容忍引擎 JSON 写出端可能出现的非有限值。
// --------------------------------------------------------------------------

// 10 的 0..22 次幂都能被 double 精确表示；尾数 < 2^53 时“尾数 × 10^k”或“尾数 / 10^k”只有一次舍入，
// 结果等于 Number() 的正确舍入值（Clinger 快速路径）。不满足条件（有效数字过多、指数过大、含其他字符）
// 返回 NaN 哨兵，由调用方回退到 Number(文本)。
const POWERS_OF_TEN = Array.from({ length: 23 }, (_, power) => Number('1e' + power))
// 直接扫描缓冲区内的十进制字段，避免常见数字转字符串。
function fastDecimal(buffer, start, end) {
  let index = start
  let negative = false
  if (buffer[index] === 45) { negative = true; index += 1 }
  let mantissa = 0
  let scale = 0
  let digits = 0
  let seenDot = false
  for (; index < end; index += 1) {
    const code = buffer[index]
    if (code >= 48 && code <= 57) {
      if (mantissa > 9e14) return Number.NaN
      mantissa = mantissa * 10 + (code - 48)
      digits += 1
      if (seenDot) scale += 1
    } else if (code === 46 && !seenDot) {
      seenDot = true
    } else break
  }
  if (digits === 0) return Number.NaN
  let exponent = 0
  if (index < end) {
    if ((buffer[index] | 32) !== 101) return Number.NaN // 只接受 e / E
    index += 1
    let exponentNegative = false
    if (buffer[index] === 45) { exponentNegative = true; index += 1 } else if (buffer[index] === 43) index += 1
    let exponentDigits = 0
    for (; index < end; index += 1) {
      const code = buffer[index]
      if (code < 48 || code > 57 || exponentDigits >= 4) return Number.NaN
      exponent = exponent * 10 + (code - 48)
      exponentDigits += 1
    }
    if (exponentDigits === 0) return Number.NaN
    if (exponentNegative) exponent = -exponent
  }
  if (mantissa === 0) return negative ? -0 : 0
  const power = exponent - scale
  let value
  if (power === 0) value = mantissa
  else if (power > 0 && power <= 22) value = mantissa * POWERS_OF_TEN[power]
  else if (power < 0 && power >= -22) value = mantissa / POWERS_OF_TEN[-power]
  else return Number.NaN
  return negative ? -value : value
}

// 引擎的 JSON 写出端（C++ 流式输出 / to_chars）遇到非有限值可能写出 nan、-nan、nan(ind)、inf、-inf，
// 其他语言的写出端可能写 NaN、Infinity、null、MSVC 旧运行库的 1.#QNAN 等；读取器统一读成 NaN 或 ±Infinity。
const NAN_TOKEN = /^(?:null|[+-]?(?:nan(?:\(.*\))?|1\.#(?:qnan|snan|ind)))$/i
const INFINITY_TOKEN = /^([+-]?)(?:inf|infinity|1\.#inf)$/i

// 作用：把 buffer[start,end) 的 ASCII 文本解析成数值。
// 输出：有限数、NaN 或 ±Infinity；无法识别的文本（真正的损坏）返回 undefined，由调用方带着数组名报错。
// 说明：普通十进制走快速路径（不创建字符串）；其余回退 Number(文本)，结果与改前逐位相同。
export function parseFacetNumberBytes(buffer, start, end) {
  if (!(end > start)) return undefined
  const fast = fastDecimal(buffer, start, end)
  if (fast === fast) return fast
  const text = buffer.toString('latin1', start, end)
  const value = Number(text)
  if (value === value) return value
  if (NAN_TOKEN.test(text)) return Number.NaN
  const infinity = INFINITY_TOKEN.exec(text)
  if (infinity) return infinity[1] === '-' ? -Infinity : Infinity
  return undefined
}

// 报告出错字段、从一开始的序号和原始数值片段。
const invalidNumberError = (key, index, buffer, start, end) =>
  new Error(`${key} 包含无效数值（第 ${index + 1} 个：“${buffer.toString('latin1', start, Math.min(end, start + 32))}”），结果文件可能已损坏`)

// --------------------------------------------------------------------------
// 流式 JSON 扫描器：按块读盘，在原始字节上匹配 "键名" 并逐个元素解析数组。
// 与改前的整 Buffer 扫描语义一致：键按原始字节 `"键名"` 匹配（不做完整的 JSON 词法分析），
// 数组从键后的第一个 '[' 开始，元素以 ',' 或 ']' 分隔，分隔符前后的空白被忽略。
// --------------------------------------------------------------------------

// 把一组键名整理成按首字节索引的匹配表；span 为判定一个键所需的最少字节数（引号 + 键名 + 引号）。
function keyLookup(keys) {
  const byFirstByte = new Array(256)
  let longest = 0
  for (const key of keys) {
    const bytes = Buffer.from(key, 'latin1')
    longest = Math.max(longest, bytes.length)
    ;(byFirstByte[bytes[0]] ||= []).push({ key, bytes })
  }
  return { byFirstByte, span: longest + 2 }
}

// 以固定大小的缓冲区扫描面元 JSON，避免整文件驻留。
class JsonChunkScanner {
  // 打开只读文件并初始化分块扫描状态。
  constructor(path, chunkBytes) {
    this.path = path
    this.fd = openSync(path, 'r')
    try { this.size = fstatSync(this.fd).size } catch (error) { closeSync(this.fd); throw error }
    // 小文件只分配与文件相当的缓冲区（块大小不超过文件大小）。
    this.chunk = Math.max(1, Math.min(facetReadChunkBytes(chunkBytes), this.size))
    this.buffer = Buffer.allocUnsafe(this.chunk + TOKEN_CARRY_BYTES)
    this.view = this.buffer.subarray(0, 0) // 只覆盖有效字节，保证 indexOf 不会越过 end 命中残留数据
    this.end = 0 // 缓冲区内有效字节数
    this.pos = 0 // 当前解析位置
    this.filePosition = 0 // 下一次读文件的偏移
    this.eof = false
  }

  // 释放文件描述符，重复关闭不再操作。
  close() {
    if (this.fd === undefined) return
    try { closeSync(this.fd) } catch { /* 已读完，关闭失败不影响结果 */ }
    this.fd = undefined
  }

  // 丢弃缓冲区里 keep 之前的字节，把 [keep, end) 移到开头，再追加读入至多一块；返回读到的字节数（0 = 文件结束）。
  fill(keep) {
    const carried = this.end - keep
    if (carried > TOKEN_CARRY_BYTES) {
      throw new Error(`面元结果中出现超过 ${TOKEN_CARRY_BYTES} 字节的单个数值或键名，文件可能已损坏：${basename(this.path)}`)
    }
    if (keep > 0) this.buffer.copyWithin(0, keep, this.end)
    this.end = carried
    let total = 0
    while (total < this.chunk) {
      const read = readSync(this.fd, this.buffer, this.end + total, this.chunk - total, this.filePosition + total)
      if (read <= 0) { this.eof = true; break }
      total += read
    }
    this.end += total
    this.filePosition += total
    this.view = this.buffer.subarray(0, this.end)
    return total
  }

  // 保证 pos 之后至少有 count 个字节可用（文件结束时可能更少）。
  ensure(count) {
    while (this.end - this.pos < count && !this.eof) {
      this.fill(this.pos)
      this.pos = 0
    }
  }

  // 作用：从当前位置向后找下一个属于 lookup 的键 `"键名"`；返回键名并把 pos 置于结尾引号之后，文件结束返回 null。
  nextKey(lookup) {
    const buffer = this.buffer
    for (;;) {
      const quote = this.view.indexOf(34, this.pos)
      if (quote < 0) {
        if (this.fill(this.end) === 0) { this.pos = 0; return null }
        this.pos = 0
        continue
      }
      // 引号后面的字节不足以判定键名时先补读（引号及其后内容保留在缓冲区开头）。
      if (this.end - quote < lookup.span && !this.eof) {
        this.fill(quote)
        this.pos = 0
        continue
      }
      this.pos = quote + 1
      const candidates = lookup.byFirstByte[buffer[quote + 1]]
      if (!candidates) continue
      for (const { key, bytes } of candidates) {
        const last = quote + 1 + bytes.length
        if (last >= this.end || buffer[last] !== 34) continue
        let matched = true
        for (let offset = 0; offset < bytes.length; offset += 1) {
          if (buffer[quote + 1 + offset] !== bytes[offset]) { matched = false; break }
        }
        if (matched) { this.pos = last + 1; return key }
      }
    }
  }

  // 定位当前位置之后的第一个 '['（与改前一致：键与 '[' 之间的内容不检查）；pos 置于 '[' 之后。文件结束返回 false。
  openArray() {
    for (;;) {
      const bracket = this.view.indexOf(91, this.pos)
      if (bracket >= 0) { this.pos = bracket + 1; return true }
      if (this.fill(this.end) === 0) { this.pos = 0; return false }
      this.pos = 0
    }
  }

  // 作用：逐个读取当前数组（pos 在 '[' 之后）的元素。
  // 输入：onValue(buffer, start, end, index)——元素文本位于 buffer[start,end)（已去掉首尾空白）；返回 false 表示已拿够，
  //       提前结束（pos 停在该元素之后，数组其余部分留给后续扫描跳过）。
  // 输出：{ count, closed }：count 为已交给 onValue 的元素个数，closed 表示读到了结尾的 ']'。
  // 说明：文件在数组中途结束（被截断）抛“数据不完整”；元素跨块边界时把残余字节移到缓冲区开头继续读。
  eachElement(key, onValue) {
    const buffer = this.buffer
    let index = 0
    let pos = this.pos
    for (;;) {
      let end = this.end
      while (pos < end) {
        const code = buffer[pos]
        if (code === 32 || code === 44 || code === 10 || code === 13 || code === 9) pos += 1
        else break
      }
      if (pos >= end) {
        if (this.fill(end) === 0) throw this.incomplete(key, index)
        pos = 0
        continue
      }
      if (buffer[pos] === 93) { this.pos = pos + 1; return { count: index, closed: true } }
      let tokenStart = pos
      let cursor = pos
      for (;;) {
        end = this.end
        while (cursor < end) {
          const code = buffer[cursor]
          if (code === 44 || code === 93) break
          cursor += 1
        }
        if (cursor < end) break
        // 块尾仍没遇到分隔符：数值可能跨块，保留 [tokenStart, end) 继续读。
        const got = this.fill(tokenStart)
        cursor -= tokenStart
        tokenStart = 0
        if (got === 0) throw this.incomplete(key, index)
      }
      let tokenEnd = cursor
      while (tokenEnd > tokenStart && buffer[tokenEnd - 1] <= 32) tokenEnd -= 1
      const more = onValue(buffer, tokenStart, tokenEnd, index)
      index += 1
      pos = cursor
      if (more === false) { this.pos = pos; return { count: index, closed: false } }
    }
  }

  // 构造包含字段名及截断位置的错误。
  incomplete(key, index) {
    return new Error(`${key} 数据不完整：文件在第 ${index + 1} 个数值附近结束，结果文件可能在写出过程中被截断：${basename(this.path)}`)
  }

  // 读取刚匹配到的键之后的标量（冒号之后到 , 换行 } 为止，与改前一致）；不移动 pos。非有限或缺失返回 undefined。
  peekScalar() {
    this.ensure(TOKEN_CARRY_BYTES)
    const window = this.view.subarray(this.pos, Math.min(this.end, this.pos + TOKEN_CARRY_BYTES))
    const colon = window.indexOf(58)
    if (colon < 0) return undefined
    let stop = colon + 1
    while (stop < window.length && window[stop] !== 44 && window[stop] !== 10 && window[stop] !== 13 && window[stop] !== 125) stop += 1
    if (stop >= window.length && window.length >= TOKEN_CARRY_BYTES) return undefined // 过长，不可能是数值
    const value = Number(window.toString('ascii', colon + 1, stop).trim())
    return Number.isFinite(value) ? value : undefined
  }
}

// 单遍扫描：依次找 keys 中尚未处理的键，找到后交给 handlers[key](key) 读取其数组或标量，
// 每个键只处理第一次出现；全部处理完（或文件结束）即停止。键的出现顺序不限。
function scanKeys(scanner, keys, handlers) {
  const pending = new Set(keys)
  while (pending.size) {
    const key = scanner.nextKey(keyLookup(pending))
    if (key === null) break
    pending.delete(key)
    handlers[key](key)
  }
}

// 读取固定个数的数组为 Float32Array。个数必须恰好等于 count（与改前一致），否则报“数据不完整”。
function readFixedArray(scanner, key, count) {
  if (!scanner.openArray()) throw new Error('面元结果缺少 ' + key + ' 数组')
  // 每个数值至少占 1 字节，两个数值之间还有 1 个分隔符；放不下说明文件被截断或表头已损坏，不去分配巨大的数组。
  if (count * 2 - 1 > scanner.size) {
    throw new Error(`${key} 数据不完整：文件仅 ${scanner.size} 字节，装不下 ${count} 个数值，结果文件可能被截断：${basename(scanner.path)}`)
  }
  const values = new Float32Array(count)
  let overflow = false
  const { count: seen } = scanner.eachElement(key, (buffer, start, end, index) => {
    if (index >= count) { overflow = true; return false }
    const value = parseFacetNumberBytes(buffer, start, end)
    if (value === undefined) throw invalidNumberError(key, index, buffer, start, end)
    values[index] = value
    return true
  })
  if (overflow) throw new Error(`${key} 数据不完整：数值个数与面元数不符（多于预期的 ${count} 个）`)
  if (seen < count) throw new Error(`${key} 数据不完整：只有 ${seen} 个数值，应为 ${count} 个，结果文件可能被截断：${basename(scanner.path)}`)
  return values
}

// 读取个数不定的数组（wavelengths）为普通数组。
function readDynamicArray(scanner, key) {
  if (!scanner.openArray()) throw new Error('面元结果缺少 ' + key + ' 数组')
  const values = []
  scanner.eachElement(key, (buffer, start, end, index) => {
    const value = parseFacetNumberBytes(buffer, start, end)
    if (value === undefined) throw invalidNumberError(key, index, buffer, start, end)
    values.push(value)
    return true
  })
  return values
}

// 抽样读取数组：按升序的面元序号 sourceFacets，每面元取 valuesPerFacet 个值（其余元素只跳过不解析）。
// 取够最后一个被选面元即提前结束，数组后面的部分不再解析（与改前一致）；返回普通数组（double）。
function sampleArray(scanner, key, valuesPerFacet, sourceFacets, facetCount) {
  if (!scanner.openArray()) throw new Error('面元结果缺少 ' + key + ' 数组')
  const values = new Array(facetCount * valuesPerFacet)
  if (facetCount === 0) return values
  let sampledFacet = 0
  let targetStart = sourceFacets[0] * valuesPerFacet
  let targetEnd = targetStart + valuesPerFacet
  scanner.eachElement(key, (buffer, start, end, sourceValue) => {
    if (sourceValue >= targetStart && sourceValue < targetEnd) {
      const value = parseFacetNumberBytes(buffer, start, end)
      if (value === undefined) throw invalidNumberError(key, sourceValue, buffer, start, end)
      values[sampledFacet * valuesPerFacet + sourceValue - targetStart] = value
    }
    if (sourceValue + 1 === targetEnd) {
      sampledFacet += 1
      if (sampledFacet >= facetCount) return false
      targetStart = sourceFacets[sampledFacet] * valuesPerFacet
      targetEnd = targetStart + valuesPerFacet
    }
    return true
  })
  if (sampledFacet !== facetCount) throw new Error(`${key} 数据不完整：数组在第 ${sampledFacet + 1} 个抽样面元之前结束，结果文件可能被截断：${basename(scanner.path)}`)
  return values
}

// 文件内的写入顺序：sunlit, radiosity, lightEnhancement, temperature, ...（读取与顺序无关，仅列出需要的键）。
const FACET_METRIC_KEYS = ['sunlit', 'radiosity', 'lightEnhancement', 'temperature', 'netRadiation', 'sensibleHeat', 'latentHeat', 'storageHeat', 'photovoltaicPower']

// 作用：读取 FacetRT/FacetEB 引擎写出的面元结果 JSON（可达数 GB），返回类型化数组形式的完整结果。
// 输入：jsonPath；geometryOnly=true 时只读几何（vertexPositions）和 wavelengths，用于逐步导出的几何文件；
//       options.chunkBytes 覆盖流式读取的块大小（测试用）。
// 输出：{ facetCount, metrics:[[id,name,Float32Array]], vertexPositions(facetCount×9), backend, iterations,
//       maxDelta, wavelengths, bandRadiosity, bandStates, quantity, units }。
// 说明：不把整个文件转成 JS 字符串（受 V8 字符串长度上限限制），也不把整个文件读进内存：按块（缺省 8 MiB）顺序读盘，
//       在块上匹配键并逐个数字解析进 Float32Array，峰值内存≈一个块 + 各数组（改前≈文件大小 + 各数组）。
//       每面元有正反两个面（surfaceCount = 2·facetCount），指标数组按 (面元, 面) 交错。
//       数值位置的 null / nan / inf 等非有限值读成 NaN / ±Infinity，不再整体报错；缺少数组、被截断、元素个数不符仍报错。
function readJsonFacetResult(jsonPath, geometryOnly = false, options = {}) {
  if (!existsSync(jsonPath)) throw new Error(`找不到面元结果：${jsonPath}`)
  assertResultFileSize(jsonPath)
  const header = readHead(jsonPath)
  const facetCount = Number(header.match(/"facetCount"\s*:\s*(\d+)/)?.[1])
  if (!Number.isInteger(facetCount) || facetCount < 1) throw new Error('面元结果缺少有效的 facetCount')
  const quantity = String(header.match(/"quantity"\s*:\s*"([^"]*)"/)?.[1] || '')
  const units = String(header.match(/"units"\s*:\s*"([^"]*)"/)?.[1] || '')
  const backend = String(header.match(/"backend"\s*:\s*"([^"]*)"/)?.[1] || '')
  const surfaceCount = facetCount * 2

  const arrays = {}
  const scalars = {}
  let rawWavelengths = null
  // bandRadiosity / bandStates 的个数取决于 wavelengths；引擎总是先写 wavelengths。若它们先出现（或没有 wavelengths），
  // 按 1 个波段读；个数对不上时明确指出是 wavelengths 的问题，而不是只报一个莫名其妙的“数据不完整”。
  let bandsAssumed = false
  // 波长尚未读取时标记波段数为暂定值。
  const bandCount = () => {
    if (rawWavelengths === null) bandsAssumed = true
    return Math.max(1, (rawWavelengths || []).length)
  }
  // 按每波段元素数和已知波长数读取数值数组。
  const readBandArray = (key, valuesPerBand) => {
    const assumed = rawWavelengths === null
    try {
      arrays[key] = readFixedArray(scanner, key, valuesPerBand * bandCount())
    } catch (error) {
      if (!assumed) throw error
      throw new Error(`${key} 之前没有读到 wavelengths（缺少该数组，或写在 ${key} 之后），无法确定波段数：${error.message}`)
    }
  }
  const handlers = {
    // 每个三角形读取三个顶点共九个坐标分量。
    vertexPositions: (key) => { arrays.vertexPositions = readFixedArray(scanner, key, facetCount * 9) },
    // 读取可变长度的波长列表。
    wavelengths: (key) => { rawWavelengths = readDynamicArray(scanner, key) },
    // 记录求解迭代次数标量。
    iterations: (key) => { scalars[key] = scanner.peekScalar() },
    // 记录最大变化量标量。
    maxDelta: (key) => { scalars[key] = scanner.peekScalar() },
    // 每波段读取各面的辐射度。
    bandRadiosity: (key) => readBandArray(key, surfaceCount),
    // 每波段按面元读取四项状态量。
    bandStates: (key) => readBandArray(key, facetCount * 4)
  }
  // 为每个表面读取一个固定长度字段值。
  for (const key of FACET_METRIC_KEYS) handlers[key] = (name) => { arrays[name] = readFixedArray(scanner, name, surfaceCount) }
  const keys = geometryOnly
    ? ['vertexPositions', 'wavelengths']
    : ['vertexPositions', 'wavelengths', ...FACET_METRIC_KEYS, 'bandRadiosity', 'bandStates', 'iterations', 'maxDelta']

  const scanner = new JsonChunkScanner(jsonPath, options.chunkBytes)
  try {
    scanKeys(scanner, keys, handlers)
  } finally {
    scanner.close()
  }
  if (!arrays.vertexPositions) throw new Error('面元结果缺少完整的三角形坐标（未找到 vertexPositions 数组，结果文件可能被截断）')
  if (bandsAssumed && rawWavelengths && rawWavelengths.length > 1) {
    throw new Error('面元结果中 wavelengths 写在 bandRadiosity / bandStates 之后，无法确定波段数；请用当前引擎重新运行模拟')
  }
  if (geometryOnly) {
    // The FacetEB step-sync geometry file may also carry the engine's actual
    // band list ("wavelengths", written after vertexPositions); use it when present.
    const geometryWavelengths = (rawWavelengths || []).filter((value) => Number.isFinite(value) && value > 0)
    return { facetCount, vertexPositions: arrays.vertexPositions, backend, metrics: [], bandRadiosity: new Float32Array(0), wavelengths: geometryWavelengths }
  }
  const wavelengths = (rawWavelengths || []).filter((value) => Number.isFinite(value) && value > 0)
  return assembleFacetResult({
    facetCount, surfaceCount, quantity, units, backend, arrays, vertexPositions: arrays.vertexPositions, wavelengths,
    iterations: scalars.iterations, maxDelta: scalars.maxDelta
  })
}

// 作用：为三维显示读取面元结果的等间隔抽样（面元数超过 maximumFacets 时抽样），返回普通数组。
// 输出：{ kind:'facet', facetCount(抽样后), sourceFacetCount, sampled, metrics:[{id,label,values}],
//       vertexPositions, backend, iterations, maxDelta }。
// 说明：单遍流式扫描，只解析落在被选面元范围内的数值，其余仅跳过，避免一次性解析数 GB 数据；
//       不把文件读进内存，额外内存只有一个块缓冲区与抽样结果。
//       抽样序号 = floor(i·N/n)（保持在 [0,N-1]）；每面元的指标有正反 2 个值。
function sampleJsonFacetResult(jsonPath, maximumFacets = THREE_DIMENSIONAL_FACET_SAMPLE_LIMIT, geometryOnly = false, options = {}) {
  if (!existsSync(jsonPath)) throw new Error('找不到面元结果：' + jsonPath)
  assertResultFileSize(jsonPath)
  const header = readHead(jsonPath)
  const sourceFacetCount = Number(header.match(/"facetCount"\s*:\s*(\d+)/)?.[1])
  if (!Number.isInteger(sourceFacetCount) || sourceFacetCount < 1) throw new Error('面元结果缺少有效的 facetCount')
  const facetCount = Math.min(sourceFacetCount, maximumFacets)
  const sourceFacets = new Uint32Array(facetCount)
  for (let sampledFacet = 0; sampledFacet < facetCount; sampledFacet += 1) {
    sourceFacets[sampledFacet] = facetCount === sourceFacetCount
      ? sampledFacet
      : Math.min(sourceFacetCount - 1, Math.floor(sampledFacet * sourceFacetCount / facetCount))
  }
  const backend = header.match(/"backend"\s*:\s*"([^"]*)"/)?.[1]
  const quantity = header.match(/"quantity"\s*:\s*"([^"]*)"/)?.[1] || ''
  const units = header.match(/"units"\s*:\s*"([^"]*)"/)?.[1] || ''
  const radiosityLabel = quantity.toLowerCase() === 'spectral radiance'
    ? '光谱辐亮度 [W m⁻² sr⁻¹ μm⁻¹]'
    : `辐射度${units ? ` [${units.replaceAll('-2', '⁻²')}]` : ' [W m⁻²]'}`
  // 指标清单（第三项为必需）；geometryOnly 时不读任何指标。此处没有光伏功率项（与 readRadiosityResult 不同）。
  const metricDefinitions = [
    ['radiosity', radiosityLabel, true],
    ['lightEnhancement', '光照增强 [-]', true],
    ['sunlit', '光照比例 [-]', true],
    ['temperature', '温度 [K]'],
    ['netRadiation', '净辐射 [W m⁻²]'],
    ['sensibleHeat', '显热 [W m⁻²]'],
    ['latentHeat', '潜热 [W m⁻²]'],
    ['storageHeat', '储热 [W m⁻²]']
  ]

  const sampled = {}
  const scalars = {}
  const handlers = {
    // 只抽取选中三角形的九个坐标分量。
    vertexPositions: (key) => { sampled[key] = sampleArray(scanner, key, 9, sourceFacets, facetCount) },
    // 保留原始运行的迭代次数。
    iterations: (key) => { scalars[key] = scanner.peekScalar() },
    // 保留原始运行的最大变化量。
    maxDelta: (key) => { scalars[key] = scanner.peekScalar() }
  }
  // 按面元索引同时抽取正反面字段。
  for (const [key] of metricDefinitions) handlers[key] = (name) => { sampled[name] = sampleArray(scanner, name, 2, sourceFacets, facetCount) }
  const keys = ['vertexPositions', ...(geometryOnly ? [] : metricDefinitions.map(([key]) => key)), 'iterations', 'maxDelta']

  const scanner = new JsonChunkScanner(jsonPath, options.chunkBytes)
  try {
    scanKeys(scanner, keys, handlers)
  } finally {
    scanner.close()
  }
  if (!sampled.vertexPositions) throw new Error('面元结果缺少 vertexPositions 数组（结果文件可能被截断）')
  const metrics = metricDefinitions.filter(([key, , required]) => {
    const exists = sampled[key] !== undefined
    if (required && !exists && !geometryOnly) throw new Error('面元结果缺少 ' + key + ' 数组（结果文件可能被截断）')
    return exists && !geometryOnly
  }).map(([id, label]) => ({ id, label, values: sampled[id] }))

  return {
    kind: 'facet',
    path: jsonPath,
    facetCount,
    sourceFacetCount,
    sampled: facetCount < sourceFacetCount,
    metrics,
    vertexPositions: sampled.vertexPositions,
    backend,
    iterations: scalars.iterations,
    maxDelta: scalars.maxDelta
  }
}

// 通过读前 64 KB 头部判断一个 JSON 是不是面元结果（含 backend、facetCount、vertexPositions）；出错返回 false。
function isJsonFacetResultFile(path) {
  let descriptor
  try {
    descriptor = openSync(path, 'r')
    const sample = Buffer.alloc(Math.min(65536, statSync(path).size))
    readSync(descriptor, sample, 0, sample.length, 0)
    const header = sample.toString('utf8')
    return /"backend"\s*:/.test(header) &&
      /"facetCount"\s*:\s*\d+/.test(header) &&
      /"vertexPositions"\s*:\s*\[/.test(header)
  } catch {
    return false
  } finally {
    if (descriptor != null) closeSync(descriptor)
  }
}


// ==========================================================================
// 二进制格式（control.facetOutputFormat = "binary"，规范见 docs/facet-binary-output.md）。
// JSON 只含元数据、小数组和描述符 { file, offset, length, dtype:"float32", shape }；大数组在同目录 .bin 中
// （小端 float32，起点 16 字节对齐）。下面的读取器返回与 JSON 路径完全相同的结果形状，
// 并且只读取调用方需要的数组（几何模式只读 vertexPositions，抽样只读被选面元所在的数据块），
// 因此多 GB 结果不会整体进入内存。
// ==========================================================================

const BINARY_META_MAX_BYTES = 64 * 1024 * 1024
const SAMPLE_WINDOW_BYTES = 8 * 1024 * 1024
const SAMPLE_DENSE_BYTES = 64 * 1024
const HEAD_BYTES = 65536
const isLittleEndianHost = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1

// 限量读取文件头用于识别结果格式。
function readHead(path, bytes = HEAD_BYTES) {
  const fd = openSync(path, 'r')
  try {
    const buffer = Buffer.alloc(Math.min(bytes, statSync(path).size))
    const read = readSync(fd, buffer, 0, buffer.length, 0)
    return buffer.toString('utf8', 0, read)
  } finally { closeSync(fd) }
}

// 区分旁路数组描述符和普通内联值。
const isDescriptor = (value) => Boolean(value) && typeof value === 'object' && !Array.isArray(value) && typeof value.dtype === 'string'
const BINARY_HEAD_PATTERN = /"format"\s*:\s*"binary"/
const INLINE_GEOMETRY_PATTERN = /"vertexPositions"\s*:\s*\[/

// 作用：判定面元结果 JSON 的格式（'binary' | 'json'）。不整体读取大文件：
// 先看前 64 KB（format 字段或内联的 vertexPositions 数组），不能判定且文件不大时才解析整个 JSON。
export function facetResultFormat(path) {
  const head = readHead(path)
  if (BINARY_HEAD_PATTERN.test(head)) return 'binary'
  if (INLINE_GEOMETRY_PATTERN.test(head)) return 'json'
  const size = statSync(path).size
  if (size > BINARY_META_MAX_BYTES) return 'json'
  try {
    const meta = JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, ''))
    return meta?.format === 'binary' || isDescriptor(meta?.vertexPositions) ? 'binary' : 'json'
  } catch { return 'json' }
}

// 二进制结果的元数据（小 JSON），按 (size, mtime) 缓存最近几个。
const binaryMetaCache = new Map()
// 利用文件属性校验并复用二进制元数据缓存。
function readBinaryMeta(path) {
  const info = statSync(path)
  const cached = binaryMetaCache.get(path)
  if (cached && cached.size === info.size && cached.mtimeMs === info.mtimeMs) return cached.meta
  if (info.size > BINARY_META_MAX_BYTES) throw new Error(`面元结果元数据 ${(info.size / 1048576).toFixed(0)} MB 过大，不像二进制格式的 JSON：${basename(path)}`)
  const meta = JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, ''))
  if (!meta || typeof meta !== 'object') throw new Error('面元结果元数据格式错误')
  if (meta.format !== undefined && meta.format !== 'binary') throw new Error(`不支持的面元结果格式：${meta.format}`)
  if (Number(meta.formatVersion) > 1) throw new Error(`面元结果二进制格式版本 ${meta.formatVersion} 高于本程序支持的版本 1，请升级 Stream Studio`)
  if (binaryMetaCache.size >= 8) binaryMetaCache.delete(binaryMetaCache.keys().next().value)
  binaryMetaCache.set(path, { size: info.size, mtimeMs: info.mtimeMs, meta })
  return meta
}

// 旁路文件名必须是与 JSON 同目录的纯文件名（拒绝路径分隔符，防止元数据指向任意文件）。
function sidecarName(value) {
  const name = String(value || '')
  if (!name || name !== basename(name) || name === '.' || name === '..' || /[\\/:]/.test(name)) throw new Error('面元结果引用了无效的旁路文件名：' + name)
  return name
}

// 元数据中所有被引用的旁路文件（绝对路径，去重，只含存在的文件名合法者）。JSON 格式返回空数组。
export function facetSidecarFiles(jsonPath) {
  try {
    if (!existsSync(jsonPath) || facetResultFormat(jsonPath) !== 'binary') return []
    const meta = readBinaryMeta(jsonPath)
    const names = new Set()
    // 登记通过名称校验的旁路文件，跳过无效项。
    const add = (value) => { try { names.add(sidecarName(value)) } catch {} }
    if (meta.binaryFile) add(meta.binaryFile)
    for (const value of Object.values(meta)) if (isDescriptor(value) && value.file) add(value.file)
    return [...names].map((name) => join(dirname(jsonPath), name))
  } catch { return [] }
}

// 结果在磁盘上的总字节数（JSON + 旁路文件）。
export function facetResultBytes(jsonPath) {
  let total = statSync(jsonPath).size
  for (const path of facetSidecarFiles(jsonPath)) { try { total += statSync(path).size } catch {} }
  return total
}

// 把旁路文件复制到 destinationDirectory（保持文件名，JSON 用文件名引用）；目标已存在且大小相同则跳过。
export function copyFacetSidecars(jsonPath, destinationDirectory) {
  const copied = []
  for (const source of facetSidecarFiles(jsonPath)) {
    if (!existsSync(source)) continue
    const target = join(destinationDirectory, basename(source))
    if (resolve(target) === resolve(source)) continue
    if (existsSync(target) && statSync(target).size === statSync(source).size) continue
    copyFileSync(source, target)
    copied.push(target)
  }
  return copied
}

// 删除结果 JSON 及其旁路文件。旁路文件先于 JSON 删除（需要读 JSON 才知道名字）；同主名的 .bin 也一并清理。
export function removeFacetResult(jsonPath) {
  const targets = new Set(facetSidecarFiles(jsonPath))
  targets.add(jsonPath.replace(/\.json$/i, '.bin'))
  let removed = 0
  for (const path of targets) {
    if (path !== jsonPath && existsSync(path)) { try { unlinkSync(path); removed += 1 } catch {} }
  }
  if (existsSync(jsonPath)) { unlinkSync(jsonPath); removed += 1 }
  return removed
}

// 只读元数据得到面元数；JSON 格式读前 4 KB；失败返回 0。
export function facetResultCount(jsonPath) {
  try {
    const head = readHead(jsonPath, 4096)
    const count = Number(head.match(/"facetCount"\s*:\s*(\d+)/)?.[1])
    if (count > 0) return count
    if (facetResultFormat(jsonPath) === 'binary') return Number(readBinaryMeta(jsonPath).facetCount) || 0
    return 0
  } catch { return 0 }
}

// 旁路文件读取器：按需打开、同一次读取内复用文件句柄。
class SidecarReader {
  // 为结果目录创建可复用的文件句柄表。
  constructor(directory) { this.directory = directory; this.files = new Map() }
  // 验证旁路文件名并复用已打开的句柄。
  open(file) {
    const name = sidecarName(file)
    let entry = this.files.get(name)
    if (!entry) {
      const path = join(this.directory, name)
      if (!existsSync(path)) throw new Error('缺少面元结果旁路文件：' + name)
      entry = { fd: openSync(path, 'r'), size: statSync(path).size, name }
      this.files.set(name, entry)
    }
    return entry
  }
  // 关闭并清空本次读取持有的全部句柄。
  close() { for (const { fd } of this.files.values()) { try { closeSync(fd) } catch {} } this.files.clear() }
}

// 校验描述符并返回 { entry, offset, length }。
function resolveDescriptor(reader, descriptor, key) {
  if (descriptor.dtype !== 'float32') throw new Error(`${key} 的数据类型 ${descriptor.dtype} 不受支持（仅 float32）`)
  if (!isLittleEndianHost) throw new Error('二进制面元结果为小端存储，本机不是小端')
  const offset = Number(descriptor.offset)
  const length = Number(descriptor.length)
  if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(length) || length < 0) throw new Error(`${key} 的描述符无效`)
  if (Array.isArray(descriptor.shape) && descriptor.shape.reduce((product, value) => product * Number(value), 1) !== length) {
    throw new Error(`${key} 的 shape 与 length 不一致`)
  }
  const entry = reader.open(descriptor.file)
  if (offset + length * 4 > entry.size) throw new Error(`${key} 数据不完整（${entry.name} 比元数据短）`)
  return { entry, offset, length }
}

// 从指定偏移循环读取，防止短读造成记录缺失。
function readFully(fd, buffer, bytes, position) {
  let done = 0
  while (done < bytes) {
    const read = readSync(fd, buffer, done, Math.min(bytes - done, 1 << 30), position + done)
    if (read <= 0) throw new Error('二进制面元结果读取到文件末尾，数据不完整')
    done += read
  }
}

// 读取一个字段的前 expected 个 float（描述符或内联数组），严格要求元素数相等；字段缺失返回 null。
function readFloatField(reader, meta, key, expected) {
  const field = meta[key]
  if (field === undefined || field === null) return null
  if (Array.isArray(field)) {
    if (field.length !== expected) throw new Error(key + ' 数据不完整')
    const values = new Float32Array(expected)
    for (let index = 0; index < expected; index += 1) {
      const value = Number(field[index])
      if (!Number.isFinite(value)) throw new Error(key + ' 包含无效数值')
      values[index] = value
    }
    return values
  }
  if (!isDescriptor(field)) throw new Error(key + ' 字段格式无效')
  const { entry, offset, length } = resolveDescriptor(reader, field, key)
  if (length !== expected) throw new Error(key + ' 数据不完整')
  if (length * 4 > MAX_RESULT_BYTES) throw new Error(`${key} 数组 ${(length * 4 / 1024 ** 3).toFixed(1)} GB 超过上限 ${(MAX_RESULT_BYTES / 1024 ** 3).toFixed(0)} GB，请减少面元数量或简化 OBJ`)
  const values = new Float32Array(expected)
  readFully(entry.fd, Buffer.from(values.buffer, values.byteOffset, values.byteLength), values.byteLength, offset)
  return values
}

// 读取小数组（wavelengths 等，通常内联）为普通数组；描述符形式也支持。
function readSmallArray(reader, meta, key) {
  const field = meta[key]
  if (field === undefined || field === null) return null
  if (Array.isArray(field)) return field.map(Number)
  if (isDescriptor(field)) return Array.from(readFloatField(reader, meta, key, Number(field.length)))
  return null
}

// 校验面元数并整理二进制结果头部字段。
const binaryHeader = (meta) => {
  const facetCount = Number(meta.facetCount)
  if (!Number.isInteger(facetCount) || facetCount < 1) throw new Error('面元结果缺少有效的 facetCount')
  // 只保留字符串元数据，不把缺失值转成文本。
  const text = (value) => (typeof value === 'string' ? value : '')
  return { facetCount, quantity: text(meta.quantity), units: text(meta.units), backend: text(meta.backend) }
}
// 缺失或非有限标量保留为未定义。
const finiteOrUndefined = (value) => (Number.isFinite(Number(value)) && value !== null && value !== '' ? Number(value) : undefined)

// 按描述符装载面元结果，支持仅读几何数据。
function readBinaryFacetResult(jsonPath, geometryOnly) {
  const meta = readBinaryMeta(jsonPath)
  const { facetCount, quantity, units, backend } = binaryHeader(meta)
  const surfaceCount = facetCount * 2
  const reader = new SidecarReader(dirname(jsonPath))
  try {
    const vertexPositions = readFloatField(reader, meta, 'vertexPositions', facetCount * 9)
    if (!vertexPositions) throw new Error('面元结果缺少完整的三角形坐标')
    if (geometryOnly) {
      const geometryWavelengths = (readSmallArray(reader, meta, 'wavelengths') || []).filter((value) => Number.isFinite(value) && value > 0)
      return { facetCount, vertexPositions, backend, metrics: [], bandRadiosity: new Float32Array(0), wavelengths: geometryWavelengths }
    }
    const rawWavelengths = readSmallArray(reader, meta, 'wavelengths')
    const bandCount = Math.max(1, (rawWavelengths || []).length)
    const arrays = {}
    for (const key of ['sunlit', 'radiosity', 'lightEnhancement', 'temperature', 'netRadiation', 'sensibleHeat', 'latentHeat', 'storageHeat', 'photovoltaicPower']) {
      arrays[key] = readFloatField(reader, meta, key, surfaceCount)
    }
    arrays.bandRadiosity = readFloatField(reader, meta, 'bandRadiosity', surfaceCount * bandCount)
    arrays.bandStates = readFloatField(reader, meta, 'bandStates', facetCount * 4 * bandCount)
    const wavelengths = (rawWavelengths || []).filter((value) => Number.isFinite(value) && value > 0)
    return assembleFacetResult({ facetCount, surfaceCount, quantity, units, backend, arrays, vertexPositions, wavelengths,
      iterations: finiteOrUndefined(meta.iterations), maxDelta: finiteOrUndefined(meta.maxDelta) })
  } finally { reader.close() }
}

// 与 JSON 路径共用的指标清单与结果整形（readJsonFacetResult 里的同名步骤）。
function assembleFacetResult({ facetCount, surfaceCount, quantity, units, backend, arrays, vertexPositions, wavelengths, iterations, maxDelta }) {
  const bandRadiosity = arrays.bandRadiosity || new Float32Array(0)
  if (bandRadiosity.length && bandRadiosity.length < surfaceCount * Math.max(1, wavelengths.length)) {
    throw new Error('面元多波段辐亮度数据不完整')
  }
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
  return { facetCount, metrics, vertexPositions, backend, iterations, maxDelta, wavelengths, bandRadiosity,
    bandStates: arrays.bandStates || new Float32Array(0), quantity, units }
}

// 按升序的面元序号 sourceFacets 从描述符数组中取每面元 perFacet 个值，返回普通数组。
// 密集抽样（相邻被选记录间隔 ≤ 64 KB）一次读入最多 8 MB 的连续窗口；稀疏抽样每条记录单独读取。
function sampleFloatDescriptor(reader, descriptor, key, perFacet, sourceFacets, sourceFacetCount) {
  const { entry, offset, length } = resolveDescriptor(reader, descriptor, key)
  if (length < sourceFacetCount * perFacet) throw new Error(key + ' 数据不完整')
  const recordBytes = perFacet * 4
  const buffer = Buffer.allocUnsafe(Math.max(SAMPLE_WINDOW_BYTES, recordBytes))
  const maximumRecords = Math.floor(buffer.length / recordBytes)
  const values = new Array(sourceFacets.length * perFacet)
  let firstRecord = 0
  let endRecord = 0
  for (let sample = 0; sample < sourceFacets.length; sample += 1) {
    const record = sourceFacets[sample]
    if (record < firstRecord || record >= endRecord) {
      const next = sample + 1 < sourceFacets.length ? sourceFacets[sample + 1] : -1
      endRecord = next > record && (next - record) * recordBytes <= SAMPLE_DENSE_BYTES
        ? Math.min(record + maximumRecords, sourceFacetCount) : record + 1
      firstRecord = record
      readFully(entry.fd, buffer, (endRecord - firstRecord) * recordBytes, offset + record * recordBytes)
    }
    const base = (record - firstRecord) * recordBytes
    for (let value = 0; value < perFacet; value += 1) values[sample * perFacet + value] = buffer.readFloatLE(base + value * 4)
  }
  return values
}

// 按面元上限从旁路文件中抽取显示所需数据。
function sampleBinaryFacetResult(jsonPath, maximumFacets, geometryOnly) {
  const meta = readBinaryMeta(jsonPath)
  const { facetCount: sourceFacetCount, quantity, units, backend } = binaryHeader(meta)
  const facetCount = Math.min(sourceFacetCount, maximumFacets)
  const sourceFacets = new Uint32Array(facetCount)
  for (let sampled = 0; sampled < facetCount; sampled += 1) {
    sourceFacets[sampled] = facetCount === sourceFacetCount
      ? sampled : Math.min(sourceFacetCount - 1, Math.floor(sampled * sourceFacetCount / facetCount))
  }
  const reader = new SidecarReader(dirname(jsonPath))
  try {
    // 按单面元元素数读取选中的字段片段。
    const sampleField = (key, perFacet) => {
      const field = meta[key]
      if (field === undefined || field === null) throw new Error('面元结果缺少 ' + key + ' 数组')
      if (isDescriptor(field)) return sampleFloatDescriptor(reader, field, key, perFacet, sourceFacets, sourceFacetCount)
      if (!Array.isArray(field) || field.length < sourceFacetCount * perFacet) throw new Error(key + ' 数据不完整')
      const values = new Array(facetCount * perFacet)
      for (let sampled = 0; sampled < facetCount; sampled += 1) {
        for (let value = 0; value < perFacet; value += 1) {
          const number = Number(field[sourceFacets[sampled] * perFacet + value])
          if (!Number.isFinite(number)) throw new Error(key + ' 包含无效数值')
          values[sampled * perFacet + value] = number
        }
      }
      return values
    }
    const radiosityLabel = quantity.toLowerCase() === 'spectral radiance'
      ? '光谱辐亮度 [W m⁻² sr⁻¹ μm⁻¹]'
      : `辐射度${units ? ` [${units.replaceAll('-2', '⁻²')}]` : ' [W m⁻²]'}`
    const vertexPositions = sampleField('vertexPositions', 9)
    const metricDefinitions = [
      ['radiosity', radiosityLabel, true],
      ['lightEnhancement', '光照增强 [-]', true],
      ['sunlit', '光照比例 [-]', true],
      ['temperature', '温度 [K]'],
      ['netRadiation', '净辐射 [W m⁻²]'],
      ['sensibleHeat', '显热 [W m⁻²]'],
      ['latentHeat', '潜热 [W m⁻²]'],
      ['storageHeat', '储热 [W m⁻²]']
    ]
    const metrics = metricDefinitions.filter(([key, , required]) => {
      const exists = meta[key] !== undefined && meta[key] !== null
      if (required && !exists && !geometryOnly) throw new Error('面元结果缺少 ' + key + ' 数组')
      return exists && !geometryOnly
    }).map(([id, label]) => ({ id, label, values: sampleField(id, 2) }))
    return {
      kind: 'facet', path: jsonPath, facetCount, sourceFacetCount, sampled: facetCount < sourceFacetCount,
      metrics, vertexPositions, backend: backend || undefined,
      iterations: finiteOrUndefined(meta.iterations), maxDelta: finiteOrUndefined(meta.maxDelta)
    }
  } finally { reader.close() }
}

// ==========================================================================
// 对外入口：自动识别 JSON / 二进制格式，返回与旧函数相同的结果形状。
// ==========================================================================

// 作用：读取完整面元结果（类型化数组）。geometryOnly=true 时只读几何与 wavelengths。
// options.chunkBytes 只影响 JSON 格式的流式读取块大小（测试用；缺省见 facetReadChunkBytes）。
export function readFacetResult(jsonPath, geometryOnly = false, options = {}) {
  if (!existsSync(jsonPath)) throw new Error(`找不到面元结果：${jsonPath}`)
  return facetResultFormat(jsonPath) === 'binary'
    ? readBinaryFacetResult(jsonPath, geometryOnly) : readJsonFacetResult(jsonPath, geometryOnly, options)
}

// 作用：三维显示用的等间隔抽样（普通数组）。options 同 readFacetResult。
export function sampleFacetResult(jsonPath, maximumFacets = THREE_DIMENSIONAL_FACET_SAMPLE_LIMIT, geometryOnly = false, options = {}) {
  if (!existsSync(jsonPath)) throw new Error('找不到面元结果：' + jsonPath)
  return facetResultFormat(jsonPath) === 'binary'
    ? sampleBinaryFacetResult(jsonPath, maximumFacets, geometryOnly) : sampleJsonFacetResult(jsonPath, maximumFacets, geometryOnly, options)
}

// 作用：判断一个 .json 是否为面元结果（JSON 或二进制格式）。读取失败返回 false。
export function isFacetResultFile(path) {
  try {
    if (isJsonFacetResultFile(path)) return true
    const size = statSync(path).size
    if (size > BINARY_META_MAX_BYTES) return false
    const head = readHead(path)
    if (!BINARY_HEAD_PATTERN.test(head) && !/"vertexPositions"\s*:\s*\{/.test(head) && size > HEAD_BYTES) return false
    const meta = JSON.parse(readFileSync(path, 'utf8').replace(/^\uFEFF/, ''))
    return Boolean(meta) && typeof meta === 'object' && meta.format === 'binary' &&
      Number.isInteger(Number(meta.facetCount)) && Number(meta.facetCount) >= 1 &&
      (isDescriptor(meta.vertexPositions) || Array.isArray(meta.vertexPositions))
  } catch { return false }
}

// ==========================================================================
// 定长记录文件的分片读取（供 server.mjs 使用）：三维过程数据 .bin、FacetEB 节点 energy_T=*.bin、ENVI .img。
// 这些文件可达数百 MB 到数 GB，原先都是整文件读进内存再按偏移取值；现在只读调用方用得到的部分，
// 峰值额外内存与文件大小无关（一个窗口缓冲区 + 调用方真正需要的数值）。
// ==========================================================================

const RECORD_WINDOW_BYTES = 8 * 1024 * 1024
// 相邻两次读取的记录间隔不超过该字节数时，一次读入一个大窗口；更稀疏时每条记录单独读取。
const RECORD_DENSE_GAP_BYTES = 64 * 1024

// 从 position 起精确读 bytes 字节到 buffer 开头；文件提前结束（被截断或在读取期间被改写）则抛错。
function readExactly(fd, buffer, bytes, position, name) {
  let done = 0
  while (done < bytes) {
    const read = readSync(fd, buffer, done, Math.min(bytes - done, 1 << 30), position + done)
    if (read <= 0) throw new Error(`结果文件读取到文件末尾，数据不完整：${name}`)
    done += read
  }
}

// 作用：对一个定长记录（float32 小端）文件按偏移读取窗口。
// 用法：reader.ensure(记录起点, 记录字节数) 把整条记录读入窗口，再用 reader.floatAt(文件内字节位置) 取值
//   （位置不在窗口内会自动补读，越过文件末尾抛 RangeError）。
// strideBytes：调用方预计相邻两次访问的间隔；不超过 64 KB（密集）时一次读入最多 8 MiB 的连续窗口，
//   更稀疏（如只抽样 1000 个面元）时每次只读所需的那几条记录。缺省按密集处理。
// length：文件字节数（与 Buffer.length 同义，便于沿用原来的长度校验）。用完必须 close()。
export class RecordFileReader {
  // 配置记录读取窗口及记录步长，按需填充缓冲区。
  constructor(path, { windowBytes = RECORD_WINDOW_BYTES, strideBytes = 0 } = {}) {
    this.path = path
    this.name = basename(path)
    this.fd = openSync(path, 'r')
    try { this.size = fstatSync(this.fd).size } catch (error) { closeSync(this.fd); throw error }
    this.windowBytes = Math.max(4, Math.floor(windowBytes))
    this.dense = !(strideBytes > RECORD_DENSE_GAP_BYTES)
    this.buffer = Buffer.alloc(0)
    this.start = 0
    this.end = 0
  }

  // 返回源文件字节数而非记录条数。
  get length() { return this.size }

  // 保证文件区间 [offset, offset+length) 在当前窗口内；不在则从 offset 起读入新窗口。
  ensure(offset, length) {
    if (offset >= this.start && offset + length <= this.end) return
    if (!(offset >= 0) || !(length >= 0) || offset + length > this.size) {
      throw new RangeError(`读取位置 ${offset}（长度 ${length}）超出结果文件长度 ${this.size}：${this.name}`)
    }
    const span = Math.min(this.size - offset, this.dense ? Math.max(length, this.windowBytes) : length)
    if (this.buffer.length < span) this.buffer = Buffer.allocUnsafe(span)
    this.start = offset
    this.end = offset // 读取失败时不留下半个窗口
    readExactly(this.fd, this.buffer, span, offset, this.name)
    this.end = offset + span
  }

  // 取 position 处的 float32。位置不在当前窗口时自动补读（正常用法是先对整条记录 ensure，字段取值都命中窗口）。
  floatAt(position) {
    if (!(position >= this.start && position + 4 <= this.end)) this.ensure(position, 4)
    return this.buffer.readFloatLE(position - this.start)
  }

  // 调用方得知相邻访问的间隔后更新读取策略（见构造参数 strideBytes）。
  setStride(strideBytes) { this.dense = !(strideBytes > RECORD_DENSE_GAP_BYTES) }

  // 幂等释放记录读取器的只读句柄。
  close() {
    if (this.fd === undefined) return
    try { closeSync(this.fd) } catch { /* 只读文件，关闭失败不影响结果 */ }
    this.fd = undefined
    this.buffer = Buffer.alloc(0)
    this.start = this.end = 0
  }
}

// 作用：读取 FacetEB 耦合节点文件（每个“面元×正反面”一条 recordFloats 个 float32 的定长记录）里
//       当前影像中可见的那些面的记录，不读入整个文件。
// 输入：surfaceIndexImage：每像元的面序号（面元×2+面），<0 为无数据；surfaceCount：面总数（2×面元数）。
// 输出：{ slotImage(Int32Array，每像元对应的记录槽，无数据为 -1), records(Float32Array，distinct×recordFloats), recordFloats }；
//       像元 p 的第 k 个字段 = records[slotImage[p] × recordFloats + k]，与整文件读入后 readFloatLE(面序号×记录字节 + k×4) 逐位相同。
// 说明：按面序号升序读取（像元按“面序号、像元号”排序），峰值额外内存 ≈ 可见面的记录 + 8 字节 × 可见像元（排序键），
//       与文件大小无关；读完立即关闭文件（Windows 上随后可以删除它）。
export function loadVisibleSurfaceRecords(path, surfaceIndexImage, recordFloats, surfaceCount) {
  const pixelCount = surfaceIndexImage.length
  const recordBytes = recordFloats * 4
  let visible = 0
  for (let pixel = 0; pixel < pixelCount; pixel += 1) {
    const side = surfaceIndexImage[pixel]
    if (side < 0) continue
    if (side >= surfaceCount) throw new RangeError(`像元引用的面序号 ${side} 超出结果的面数 ${surfaceCount}：${basename(path)}`)
    visible += 1
  }
  const slotImage = new Int32Array(pixelCount).fill(-1)
  if (visible === 0) return { slotImage, records: new Float32Array(0), recordFloats }
  // 排序键 = 面序号 × 像元数 + 像元号（< 2^53），Float64Array 的无比较器排序是数值升序且很快。
  const keys = new Float64Array(visible)
  let filled = 0
  for (let pixel = 0; pixel < pixelCount; pixel += 1) {
    const side = surfaceIndexImage[pixel]
    if (side >= 0) { keys[filled] = side * pixelCount + pixel; filled += 1 }
  }
  keys.sort()
  // 由排序键还原 (面序号, 像元号)，结果放在 decodedSide / decodedPixel（避免为每个键分配数组）。
  let decodedSide = 0
  let decodedPixel = 0
  // 从压缩键中拆出表面编号与像素索引。
  const decode = (key) => {
    let side = Math.floor(key / pixelCount)
    let pixel = key - side * pixelCount
    if (pixel >= pixelCount) { side += 1; pixel -= pixelCount } else if (pixel < 0) { side -= 1; pixel += pixelCount }
    decodedSide = side
    decodedPixel = pixel
  }
  let distinct = 0
  let previousSide = -1
  for (let index = 0; index < keys.length; index += 1) {
    decode(keys[index])
    if (decodedSide !== previousSide) { distinct += 1; previousSide = decodedSide }
  }
  decode(keys[0])
  const firstSide = decodedSide
  decode(keys[keys.length - 1])
  const lastSide = decodedSide
  const records = new Float32Array(distinct * recordFloats)
  const recordBytesView = Buffer.from(records.buffer, records.byteOffset, records.byteLength)
  const reader = new RecordFileReader(path, { strideBytes: (lastSide - firstSide + 1) * recordBytes / distinct })
  try {
    let slot = -1
    previousSide = -1
    for (let index = 0; index < keys.length; index += 1) {
      decode(keys[index])
      if (decodedSide !== previousSide) {
        previousSide = decodedSide
        slot += 1
        const offset = decodedSide * recordBytes
        reader.ensure(offset, recordBytes)
        reader.buffer.copy(recordBytesView, slot * recordBytes, offset - reader.start, offset - reader.start + recordBytes)
      }
      slotImage[decodedPixel] = slot
    }
  } finally {
    reader.close()
  }
  return { slotImage, records, recordFloats }
}

// 作用：把一个 float32 小端文件的前 count 个值分块读入 Float32Array（ENVI .img 等）。
// 说明：逐值用 readFloatLE 解码，与整文件读入后的解码方式逐位相同；不再同时持有“整文件 Buffer + 结果数组”。
export function readFloat32LEFile(path, count, { chunkBytes } = {}) {
  const values = new Float32Array(count)
  const chunkValues = Math.max(1, Math.floor(facetReadChunkBytes(chunkBytes) / 4))
  const buffer = Buffer.allocUnsafe(Math.min(count, chunkValues) * 4)
  const descriptor = openSync(path, 'r')
  try {
    let done = 0
    while (done < count) {
      const wanted = Math.min(chunkValues, count - done)
      readExactly(descriptor, buffer, wanted * 4, done * 4, basename(path))
      for (let index = 0; index < wanted; index += 1) values[done + index] = buffer.readFloatLE(index * 4)
      done += wanted
    }
  } finally {
    closeSync(descriptor)
  }
  return values
}