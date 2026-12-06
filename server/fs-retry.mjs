// ==========================================================================
// 文件：fs-retry.mjs
// 功能：Windows 上“文件被短暂占用”时的同步重试（杀毒软件、索引器、同步盘、Excel 打开统计表等）。
// renameSyncRetry：renameSync 遇 EPERM/EBUSY/EACCES 时短暂等待后重试，最终仍失败才抛出原错误。
// 说明：用 Atomics.wait 同步等待（不占 CPU）；只用于清单、统计表、TIFF 发布这类小而关键的改名。
// ==========================================================================
import { renameSync } from 'node:fs'

const TRANSIENT_CODES = new Set(['EPERM', 'EBUSY', 'EACCES'])
const sleeper = new Int32Array(new SharedArrayBuffer(4))

// 作用：同步休眠 milliseconds 毫秒。
function sleepSync(milliseconds) {
  Atomics.wait(sleeper, 0, 0, milliseconds)
}

// 作用：带重试的 renameSync。attempts 为总尝试次数，delayMs 为首次等待（之后每次加倍，上限 1 s）。
export function renameSyncRetry(from, to, { attempts = 6, delayMs = 50 } = {}) {
  let delay = delayMs
  for (let attempt = 1; ; attempt += 1) {
    try {
      renameSync(from, to)
      return
    } catch (error) {
      if (attempt >= attempts || !TRANSIENT_CODES.has(error?.code)) throw error
      sleepSync(delay)
      delay = Math.min(delay * 2, 1000)
    }
  }
}
