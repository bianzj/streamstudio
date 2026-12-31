// ==========================================================================
// 文件：pe-imports.mjs
// 功能：读取 Windows PE（.exe/.dll）的导入表（含延迟导入），供打包时核对引擎运行库是否齐全。
// 用法：peImports(buffer) → { imports: [...], delayImports: [...] }；不是 PE 时返回两个空数组。
// 只读文件头与导入目录，不加载、不执行 DLL；格式不合法时抛出带原因的错误。
// ==========================================================================

// 作用：解析 PE 导入表。buffer 为整个文件内容（Buffer）。
export function peImports(buffer) {
  const empty = { imports: [], delayImports: [] }
  if (buffer.length < 0x40 || buffer.readUInt16LE(0) !== 0x5a4d) return empty
  const pe = buffer.readUInt32LE(0x3c)
  if (pe + 24 > buffer.length || buffer.readUInt32LE(pe) !== 0x00004550) return empty
  const sectionCount = buffer.readUInt16LE(pe + 6)
  const optionalSize = buffer.readUInt16LE(pe + 20)
  const optional = pe + 24
  const magic = buffer.readUInt16LE(optional)
  if (magic !== 0x10b && magic !== 0x20b) throw new Error(`未知的 PE 可选头类型 0x${magic.toString(16)}`)
  const directories = optional + (magic === 0x20b ? 112 : 96)
  const sections = []
  for (let index = 0; index < sectionCount; index++) {
    const offset = optional + optionalSize + 40 * index
    sections.push({
      address: buffer.readUInt32LE(offset + 12),
      size: Math.max(buffer.readUInt32LE(offset + 8), buffer.readUInt32LE(offset + 16)),
      raw: buffer.readUInt32LE(offset + 20)
    })
  }
  // 依据节表把导入目录的相对虚拟地址换算为文件内偏移。
  const fileOffset = (rva) => {
    for (const section of sections) {
      if (rva >= section.address && rva < section.address + section.size) return rva - section.address + section.raw
    }
    throw new Error(`导入表地址 0x${rva.toString(16)} 不在任何节内`)
  }
  // 从给定偏移读到首个零字节或文件末尾，得到导入库名。
  const cString = (offset) => {
    let end = offset
    while (end < buffer.length && buffer[end] !== 0) end++
    return buffer.toString('latin1', offset, end)
  }
  // 由目录编号、表项大小与名称字段偏移区分常规导入表和延迟导入表。
  const readTable = (directoryIndex, entrySize, nameField) => {
    const rva = buffer.readUInt32LE(directories + 8 * directoryIndex)
    if (!rva) return []
    const names = []
    for (let offset = fileOffset(rva); offset + entrySize <= buffer.length; offset += entrySize) {
      const nameRva = buffer.readUInt32LE(offset + nameField)
      if (!nameRva) break
      names.push(cString(fileOffset(nameRva)))
    }
    return names
  }
  // 目录 1 为普通导入（IMAGE_IMPORT_DESCRIPTOR，20 字节，名字在 +12）；
  // 目录 13 为延迟导入（IMAGE_DELAYLOAD_DESCRIPTOR，32 字节，名字在 +4）。
  return { imports: readTable(1, 20, 12), delayImports: readTable(13, 32, 4) }
}
