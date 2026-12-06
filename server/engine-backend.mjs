// ==========================================================================
// 文件：server/engine-backend.mjs
// 功能：从引擎标准输出里取出“实际使用的计算后端”（2026-12-05）。
// 引擎（三维 Voxel/RayTracing 在 appsetting.cpp，Facet 在 facetrtcore.cpp）建好设备后打印一行：
//   STREAM_ENGINE_BACKEND<TAB>{"requested":"auto","kind":"gpu|cpu","device":"…","radiation":…,"energy":…,"fallback":"…"}
// fallback 非空表示实际后端与请求不同（auto 回退到 CPU、GPU 序号越界改用 GPU 0、GPU 能量内核不可用等）。
// createBackendTracker().push(text) 接收任意分块的输出文本（内部按行缓冲），result() 返回最后一次解析到的记录或 null。
// ==========================================================================

const PREFIX = 'STREAM_ENGINE_BACKEND\t'

export function createBackendTracker() {
  let carry = ''
  let record = null
  const parseLine = (line) => {
    const index = line.indexOf(PREFIX)
    if (index < 0) return
    try {
      const value = JSON.parse(line.slice(index + PREFIX.length).trim())
      if (value && typeof value === 'object' && !Array.isArray(value)) record = value
    } catch { /* 半行或格式不对：忽略，不影响运行 */ }
  }
  return {
    push(text) {
      if (!text) return
      const lines = (carry + String(text)).split(/\r?\n/)
      carry = lines.pop() ?? ''
      if (carry.length > 65536) carry = '' // 异常长的无换行输出不是协议行
      for (const line of lines) parseLine(line)
    },
    flush() { if (carry) { parseLine(carry); carry = '' } },
    result() { return record }
  }
}

// 作用：把记录转成给用户看的提示；没有回退时返回空串。
export function backendFallbackWarning(record) {
  const reason = String(record?.fallback || '').trim()
  if (!reason) return ''
  const actual = record.kind === 'cpu' ? 'CPU' : 'GPU'
  const device = record.device ? `（${record.device}）` : ''
  return `计算后端已自动回退，本次实际使用 ${actual}${device}：${reason}`
}
