// ==========================================================================
// 文件：stream/api.js
// 功能：STREAM 影像工作区的 HTTP 客户端与服务端事件通道（/api/stream/*）
// 主要模块：
//   1. request/post：来自 ../http.js，统一把网络错误、非 JSON 响应、HTTP 错误转成 Error
//   2. streamApi：运行/停止、文件选择与检查、栅格读取、工程、ERA5、气象强迫元数据等接口
//   3. streamApi.onEvent：订阅 /api/stream/events（SSE），返回取消订阅函数
// 数据流：stream/*.js 界面模块 → streamApi → 本地服务 server/stream/index.mjs
// 关系：request/post 与 web-api.js 共用 ../http.js（此前各有一份重复实现，已合并）
// ==========================================================================

import { request, post } from '../http.js'

// HTTP client and event channel of the STREAM image workspace (/api/stream/*).

// 模块：streamApi 接口表。status 与 forcingPresets 使用 GET，onEvent 建立 SSE 连接，其他接口使用 POST + JSON。
export const streamApi = {
  // 查询影像工作区当前任务状态。
  status: () => request('/api/stream/status'),
  // 将影像工程包装为scene提交给运行接口。
  run: (scene) => post('/api/stream/run', { scene }),
  // 按任务标识停止对应计算。
  stop: (id) => post('/api/stream/stop', { id }),
  // 打开文件或目录选择器，等待用户操作时不设超时。
  pick: (kind = 'file') => post('/api/stream/pick', { kind }, undefined, { timeoutMs: 0 }),
  // 批量检查输入路径，最长等待三分钟。
  inspect: (paths) => post('/api/stream/inspect', { paths }, undefined, { timeoutMs: 180_000 }),
  // 按路径和波段索引请求栅格数据，默认首个波段。
  raster: (path, band = 0) => post('/api/stream/raster', { path, band }, undefined, { timeoutMs: 300_000 }),
  // 在给定输出根目录查询历史运行。
  runs: (outputRoot) => post('/api/stream/runs', { outputRoot }),
  // 获取单次运行输出目录的详情。
  runInfo: (outputDir) => post('/api/stream/run-info', { outputDir }),
  // 2026-12-15：bands 为当前显示波段（高光谱产品服务端只算代表波段与这些波段）。
  classStats: (outputDir, bands = []) => post('/api/stream/class-stats', { outputDir, bands }, undefined, { timeoutMs: 300_000 }),
  // 向影像工程接口提交待打开路径。
  openProject: (path) => post('/api/stream/project/open', { path }),
  // 将工程内容和保存选项交给服务端。
  saveProject: (data) => post('/api/stream/project/save', data),
  // 列出ERA5数据包，并传入额外需要纳入的条目。
  era5Packs: (include = []) => post('/api/stream/era5/list', { include }),
  // 登记ERA5数据包，预留五分钟处理时间。
  registerEra5: (data) => post('/api/stream/era5/register', data, undefined, { timeoutMs: 300_000 }),
  // 按路径请求移除ERA5登记项。
  removeEra5: (path) => post('/api/stream/era5/remove', { path }),
  // Weather-forcing metadata (docs/forcing-metadata.md)
  forcingPresets: () => request('/api/stream/forcing/presets'),
  // 按名称读取一个气象驱动预设的详情。
  forcingPreset: (name) => post('/api/stream/forcing/preset', { name }),
  // 提交驱动数据和描述信息进行检查，尚不登记。
  checkForcing: (data) => post('/api/stream/forcing/check', data, undefined, { timeoutMs: 180_000 }),
  // 将气象驱动数据登记到服务端。
  registerForcing: (data) => post('/api/stream/forcing/register', data, undefined, { timeoutMs: 300_000 }),
  // 保存驱动变量、单位等元数据描述。
  saveForcingMetadata: (data) => post('/api/stream/forcing/metadata/save', data),
  // 读取指定气象驱动的元数据。
  readForcingMetadata: (data) => post('/api/stream/forcing/metadata/read', data),
  // 复用主工作台的系统路径打开接口。
  openPath: (path) => post('/api/open', { path }),
  // 订阅影像工作区事件；返回关闭该连接的清理函数。
  onEvent(callback) {
    // DEFERRED[低] 错误处理: 没有 onerror/onopen 处理，断线重连对调用方完全不可见，也无法在重连后触发状态重新同步；建议：onopen 时回调一个 { type: 'reconnected' } 事件（或在 status 事件中同步），连续失败时提示用户 —— 重连后的状态再同步已由服务端补发的 status 事件在 workspace.js 的 handleEvent 中修复；再新增 reconnected 事件类型会引入调用方未处理的新契约，断线提示也属新增文案，本轮不动
    const events = new EventSource('/api/stream/events')
    // 过滤无效JSON，只把解析成功的事件交给工作区。
    events.onmessage = (event) => {
      let payload
      try { payload = JSON.parse(event.data) } catch { return }
      callback(payload)
    }
    return () => events.close()
  }
}
