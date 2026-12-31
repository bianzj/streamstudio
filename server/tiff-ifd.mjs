// ==========================================================================
// 文件：tiff-ifd.mjs
// 功能：TIFF / BigTIFF 的按需读取与 IFD 解析（2026-12-15 新增）。
//   server.mjs 的 readTiff / readTiffBands 与 server/stream/rasters.mjs 的 readTiffHeader 共用这一份实现，
//   不再各自解析（此前 rasters.mjs 对 SSHORT/SLONG/RATIONAL 解析有误，且两处都不支持 BigTIFF）。
// 主要接口：
//   - openFileReader(path)：fs.openSync + readSync 按偏移区间读取，不把整个文件读入内存
//   - readTiffDirectory(reader, { tags, maxFieldBytes })：解析首个 IFD，返回 { littleEndian, bigTiff, tags }
//   - tiffTypeSize(type)：字段类型 → 单值字节数
// 约定：BigTIFF（魔数 43）的偏移与计数为 64 位，用 BigInt 读出后转 Number，超过 2^53 报错；
//   条目 20 字节，值域 8 字节内联；字段类型 16/17/18 = LONG8/SLONG8/IFD8。
//   未知字段类型的标签跳过（健壮优先），不让整幅影像读不出来。
// ==========================================================================
import { closeSync, fstatSync, openSync, readSync } from 'node:fs'

// 2026-12-15：TIFF 字段类型 → 单值字节数（1–12 经典类型，13 IFD，16/17/18 BigTIFF 的 LONG8/SLONG8/IFD8）。
export const tiffTypeSize = (type) => ({ 1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8, 17: 8, 18: 8 })[type] || 0

const MAX_SAFE = BigInt(Number.MAX_SAFE_INTEGER)

// 2026-12-15：按需读取文件区间（避免把数 GB 的影像整个 readFileSync 进内存）。调用方用完须 close()。
export function openFileReader(path) {
  const fd = openSync(path, 'r')
  let closed = false
  try {
    const info = fstatSync(fd)
    const size = info.size
    return {
      size,
      mtimeMs: info.mtimeMs,
      // 校验偏移与长度后按需读取文件片段。
      read(offset, length) {
        if (!Number.isSafeInteger(offset) || !Number.isSafeInteger(length) || offset < 0 || length < 0 || offset + length > size)
          throw new Error('TIFF 字段或图像数据越界')
        const buffer = Buffer.allocUnsafe(length)
        let done = 0
        while (done < length) {
          const count = readSync(fd, buffer, done, length - done, offset + done)
          if (!count) throw new Error('TIFF 数据读取不完整（文件可能被截断或正在写入）')
          done += count
        }
        return buffer
      },
      // 只在首次关闭时释放文件描述符。
      close() { if (!closed) { closed = true; closeSync(fd) } }
    }
  } catch (error) {
    closeSync(fd)
    throw error
  }
}

// 作用：按字节序读取一个字段的全部值。ASCII 返回去掉结尾 NUL 的字符串，其余返回数值数组
// （RATIONAL 以 分子/分母 求值，分母 0 时按 1；64 位整数超过 2^53 报错）。
function decodeTiffField(data, type, count, littleEndian) {
  if (type === 2) return data.toString('utf8').replace(/\0+$/, '')
  const size = tiffTypeSize(type)
  const values = new Array(count)
  for (let index = 0; index < count; index += 1) {
    const offset = index * size
    let value
    switch (type) {
      case 1: case 7: value = data[offset]; break
      case 3: value = littleEndian ? data.readUInt16LE(offset) : data.readUInt16BE(offset); break
      case 4: case 13: value = littleEndian ? data.readUInt32LE(offset) : data.readUInt32BE(offset); break
      case 5: {
        const numerator = littleEndian ? data.readUInt32LE(offset) : data.readUInt32BE(offset)
        const denominator = littleEndian ? data.readUInt32LE(offset + 4) : data.readUInt32BE(offset + 4)
        value = numerator / (denominator || 1); break
      }
      case 6: value = data.readInt8(offset); break
      case 8: value = littleEndian ? data.readInt16LE(offset) : data.readInt16BE(offset); break
      case 9: value = littleEndian ? data.readInt32LE(offset) : data.readInt32BE(offset); break
      case 10: {
        const numerator = littleEndian ? data.readInt32LE(offset) : data.readInt32BE(offset)
        const denominator = littleEndian ? data.readInt32LE(offset + 4) : data.readInt32BE(offset + 4)
        value = numerator / (denominator || 1); break
      }
      case 11: value = littleEndian ? data.readFloatLE(offset) : data.readFloatBE(offset); break
      case 12: value = littleEndian ? data.readDoubleLE(offset) : data.readDoubleBE(offset); break
      case 16: case 18: {
        const big = littleEndian ? data.readBigUInt64LE(offset) : data.readBigUInt64BE(offset)
        if (big > MAX_SAFE) throw new Error('BigTIFF 64 位字段值超过 2^53，无法读取')
        value = Number(big); break
      }
      case 17: {
        const big = littleEndian ? data.readBigInt64LE(offset) : data.readBigInt64BE(offset)
        if (big > MAX_SAFE || big < -MAX_SAFE) throw new Error('BigTIFF 64 位字段值超过 2^53，无法读取')
        value = Number(big); break
      }
      default: throw new Error(`不支持 TIFF 字段类型 ${type}`)
    }
    values[index] = value
  }
  return values
}

// 2026-12-15：解析首个 IFD（经典 TIFF 与 BigTIFF）。
// 输入：reader（openFileReader 的返回值）；options.tags 为需要的标签集合（缺省全部），maxFieldBytes 为单字段上限。
// 输出：{ littleEndian, bigTiff, tags: Map<标签, 字符串|数值数组> }。
export function readTiffDirectory(reader, { tags: wanted = null, maxFieldBytes = 512 * 1024 * 1024 } = {}) {
  if (reader.size < 8) throw new Error('TIFF 文件头不完整')
  const head = reader.read(0, Math.min(16, reader.size))
  const order = head.toString('ascii', 0, 2)
  if (order !== 'II' && order !== 'MM') throw new Error('不是有效的 TIFF 文件')
  const littleEndian = order === 'II'
  // 按 TIFF 字节序解析无符号短整数。
  const u16 = (buffer, offset) => littleEndian ? buffer.readUInt16LE(offset) : buffer.readUInt16BE(offset)
  // 按 TIFF 字节序解析无符号长整数。
  const u32 = (buffer, offset) => littleEndian ? buffer.readUInt32LE(offset) : buffer.readUInt32BE(offset)
  // 读取 BigTIFF 的无符号 64 位值并检查数值表示范围。
  const u64 = (buffer, offset) => {
    const value = littleEndian ? buffer.readBigUInt64LE(offset) : buffer.readBigUInt64BE(offset)
    if (value > MAX_SAFE) throw new Error('BigTIFF 偏移或计数超过 2^53，无法读取')
    return Number(value)
  }
  const magic = u16(head, 2)
  let bigTiff = false
  let ifdOffset
  if (magic === 42) ifdOffset = u32(head, 4)
  else if (magic === 43) {
    if (head.length < 16 || u16(head, 4) !== 8 || u16(head, 6) !== 0) throw new Error('BigTIFF 文件头无效')
    bigTiff = true
    ifdOffset = u64(head, 8)
  } else throw new Error(`不是有效的 TIFF 文件（版本号 ${magic}）`)
  const countBytes = bigTiff ? 8 : 2
  const entryBytes = bigTiff ? 20 : 12
  const inlineBytes = bigTiff ? 8 : 4
  if (ifdOffset < 8 || ifdOffset + countBytes > reader.size) throw new Error('TIFF IFD 偏移无效')
  const countBuffer = reader.read(ifdOffset, countBytes)
  const entryCount = bigTiff ? u64(countBuffer, 0) : u16(countBuffer, 0)
  if (ifdOffset + countBytes + entryCount * entryBytes > reader.size) throw new Error('TIFF IFD 不完整')
  const entries = reader.read(ifdOffset + countBytes, entryCount * entryBytes)
  const tags = new Map()
  for (let index = 0; index < entryCount; index += 1) {
    const at = index * entryBytes
    const tag = u16(entries, at)
    if (wanted && !wanted.has(tag)) continue
    const type = u16(entries, at + 2)
    const size = tiffTypeSize(type)
    if (!size) continue   // 未知字段类型：跳过该标签（健壮优先）
    const count = bigTiff ? u64(entries, at + 4) : u32(entries, at + 4)
    const total = size * count
    if (!Number.isSafeInteger(total) || total > maxFieldBytes) throw new Error('TIFF 元数据字段过大')
    const valueField = at + (bigTiff ? 12 : 8)
    const data = total <= inlineBytes
      ? entries.subarray(valueField, valueField + total)
      : reader.read(bigTiff ? u64(entries, valueField) : u32(entries, valueField), total)
    tags.set(tag, decodeTiffField(data, type, count, littleEndian))
  }
  return { littleEndian, bigTiff, tags }
}
