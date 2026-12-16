// ==========================================================================
// 文件：server/process-tree.mjs（2026-12-15）
// 功能：结束子进程及其整个进程树。Windows 上 child.kill() 只结束直接子进程（python.exe 再起的工作进程、
//   cmd 包装的引擎会残留），因此用 `taskkill /PID <pid> /T /F`；taskkill 失败时退回 child.kill()。
// 使用者：server/stream/index.mjs（影像任务停止 / 超时）、server/python-bridge.mjs（spawnAsync 超时）。
// ==========================================================================
import { spawn } from 'node:child_process'

// 2026-12-15：由 server/stream/index.mjs 的 killChildTree 提取为共用实现。
export function killProcessTree(child) {
  if (!child || child.exitCode !== null) return
  if (!child.pid) {
    try { child.kill() } catch {}
    return
  }
  if (process.platform === 'win32') {
    try {
      spawn('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true, stdio: 'ignore' })
        .on('error', () => { try { child.kill() } catch {} })
        .on('close', (code) => { if (code !== 0) { try { child.kill() } catch {} } })
    } catch { try { child.kill() } catch {} }
  } else {
    try { child.kill('SIGTERM') } catch {}
  }
}
