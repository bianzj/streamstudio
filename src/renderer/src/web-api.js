// ==========================================================================
// 文件：web-api.js
// 功能：主界面（非 STREAM 工作区）访问本地服务 /api/* 的统一客户端 webApi
// 主要模块：
//   1. 二进制结果解码 decodeBinaryResult（SSR1 格式，见 server/result-cache.mjs）
//   2. request/post：对共用 http.js 的薄封装（带二进制结果解码器）
//   3. chooseFile：浏览器文件选择对话框，读取文本内容
//   4. webApi：工程/示例/导入/保存/结果读取与对比/运行控制/仿真事件订阅
// 数据流：界面模块 → webApi → server.mjs 中的 HTTP 接口；仿真进度经 SSE（/api/events）推回
// 关系：自定义引擎路径通过 storage.js 的 appStorage 保存（键 streamStudioExecutable）
// ==========================================================================

import { appStorage } from './storage.js'
import { request as httpRequest, post as httpPost } from './http.js'

// 结果读取接口的二进制格式（见 server/result-cache.mjs）：
// 'SSR1' | uint32 头长度 | 头 JSON { value, buffers } | 8 字节对齐的 Float32/Float64 数据块。
// 头 JSON 里的 { $ssBuffer: i } 换成对应的类型化数组；其余字段与 JSON 响应完全相同。
const BINARY_RESULT_TYPE = 'application/vnd.stream-studio.result-v1'

// 作用：解码 SSR1 二进制响应（小端）：魔数、头长度、头 JSON、8 字节对齐的数据区。
// 输出：与 JSON 响应同构的对象，其中 { $ssBuffer: i } 被替换为对应类型化数组（零拷贝视图）。
function decodeBinaryResult(buffer) {
  const bytes = new Uint8Array(buffer)
  if (String.fromCharCode(...bytes.subarray(0, 4)) !== 'SSR1') throw new Error('二进制结果格式无效')
  const headerLength = new DataView(buffer).getUint32(4, true)
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + headerLength)))
  // 数据区起点向上对齐到 8 字节，Float64Array 要求偏移按 8 字节对齐
  const dataStart = Math.ceil((8 + headerLength) / 8) * 8
  const arrays = header.buffers.map(({ type, offset, length }) => type === 'f64'
    ? new Float64Array(buffer, dataStart + offset, length)
    : new Float32Array(buffer, dataStart + offset, length))
  // 递归还原数组和对象，仅以单键缓冲区引用替换为类型化视图。
  const revive = (value) => {
    if (Array.isArray(value)) return value.map(revive)
    if (value && typeof value === 'object') {
      if (Number.isInteger(value.$ssBuffer) && Object.keys(value).length === 1) return arrays[value.$ssBuffer]
      for (const key of Object.keys(value)) value[key] = revive(value[key])
    }
    return value
  }
  return revive(header.value)
}

// 作用：发起请求；响应为二进制结果类型时走 decodeBinaryResult，否则按 JSON 解析。
// 失败时抛出带中文提示的 Error（服务端 error 字段优先），实现见 http.js。
const BINARY = { type: BINARY_RESULT_TYPE, decode: decodeBinaryResult }
// 为普通请求注册SSR1响应解码器。
const request = (path, options) => httpRequest(path, options, BINARY)
// 发送JSON请求，允许调用方覆盖超时等选项。
const post = (path, value = {}, extraOptions) => httpPost(path, value, BINARY, extraOptions)

// 作用：弹出浏览器文件选择框，返回 { path: 文件名, content: 文本 }；取消或读取失败返回 null。
// 注意：浏览器拿不到真实路径，path 只是文件名。
function chooseFile(accept) {
  return new Promise((resolve) => {
    const input = document.createElement('input')
    input.type = 'file'
    input.accept = accept
    // 用户取消选择时返回空结果，不抛出异常。
    input.oncancel = () => resolve(null)
    // 仅读取首个文件的文本和文件名，读取失败时返回空结果。
    input.onchange = async () => {
      const file = input.files?.[0]
      if (!file) return resolve(null)
      try {
        resolve({ path: file.name, content: await file.text() })
      } catch (error) {
        console.warn('[web-api] 读取文件失败', file.name, error)
        resolve(null)
      }
    }
    input.click()
  })
}

// 界面当前打开的三维工程（project.json 路径）。2026-12-05：导入、读取、保存等工程内操作都带上它，
// 服务端按它定位工程目录，而不是按服务端自己记的“当前工程”——两者可能分叉（运行中新建工程、
// 另存为期间又有修改等），原先会把导入的 OBJ/纹理写进另一个工程。
let projectContext = ''
// 有活动工程时把请求绑定到其路径，避免服务端选中其他工程。
const withProject = (value = {}) => (projectContext ? { ...value, projectPath: projectContext } : value)

// 模块：webApi 接口表。多数为 POST + JSON；readResult 通过 Accept 头请求二进制格式。
export const webApi = {
  // 跟随界面切换工程，传空值时解除绑定。
  setProjectContext: (path) => { projectContext = String(path || '') },
  // 供调用方在异步操作前记录当前工程路径。
  projectContext: () => projectContext,
  // 读取服务端提供的启动缺省配置。
  defaults: () => request('/api/defaults'),
  // 按引擎路径查询可用设备，允许显式请求刷新。
  devices: (executable, refresh = false) => request(`/api/devices?${new URLSearchParams({ executable: executable || '', refresh: refresh ? '1' : '0' })}`),
  // 按指定模式打开工程文件或目录。
  openProject: (path, mode) => post('/api/project/open', { path, mode }),
  // 读取服务端内置示例目录。
  listExamples: () => request('/api/examples'),
  // 传入示例标识和目标目录以打开指定案例。
  openExample: (id, directory) => post('/api/examples/open', { id, directory }),
  // 上次使用的自定义引擎路径，仅用于预填对话框；没有时为空串。
  savedExecutable: () => appStorage.getItem('streamStudioExecutable') || '',
  // 记住自定义引擎路径，空路径表示清除。
  saveExecutable: (path) => {
    if (path) appStorage.setItem('streamStudioExecutable', path)
    else appStorage.removeItem('streamStudioExecutable')
  },
  // 等待原生工程选择对话框，不设超时；取消或无路径时返回null。
  chooseXml: async (mode) => {
    const result = await post('/api/project/pick', { mode }, { timeoutMs: 0 })
    if (!result?.path || result.cancelled) return null
    return result
  },
  // 由服务端按提交的工程描述创建工程。
  createProject: (project) => post('/api/project/create', project),
  // 在浏览器中按文本读取OBJ，尚不写入工程。
  chooseObj: () => chooseFile('.obj,text/plain'),
  // 将模型名称和文本导入当前工程，给大模型留出五分钟。
  importObj: ({ name, content }) => post('/api/project/import-obj', withProject({ name, content }), { timeoutMs: 300_000 }),
  // 在当前工程内为指定模型生成篷布覆盖物。
  generateTarpCover: ({ fileName, name }) => post('/api/project/tarp-cover', withProject({ fileName, name }), { timeoutMs: 300_000 }),
  // 将气象文本和文件名一起交给当前工程。
  importMeteo: ({ name, content }) => post('/api/project/import-meteo', withProject({ name, content })),
  // 以Base64提交高程数据，显式工程路径优先于当前界面路径。
  importDem: ({ name, contentBase64, projectPath }) => post('/api/project/import-dem', { name, contentBase64, projectPath: projectPath || projectContext }, { timeoutMs: 300_000 }),
  // 按指定或当前工程解析高程文件并查询元数据。
  inspectDem: ({ path, projectPath }) => post('/api/project/dem-info', { path, projectPath: projectPath || projectContext }),
  // 将光谱文本写入当前工程的资源范围。
  importSpectrum: ({ name, content }) => post('/api/project/import-spectrum', withProject({ name, content })),
  // 以Base64提交纹理，避免把二进制内容当作文本解码。
  importTexture: ({ name, contentBase64 }) => post('/api/project/import-texture', withProject({ name, contentBase64 }), { timeoutMs: 300_000 }),
  // 为分布数据附加活动工程路径后保存。
  saveDistribution: (data) => post("/api/project/distribution", withProject(data)),
  // 在当前工程上下文内读取相对路径指向的文本。
  readText: (path) => post('/api/project/read', withProject({ path })),
  // 工程内图像预览地址（带当前工程，服务端据此解析相对路径）。
  projectImageUrl: (path) => `/api/project/image?${new URLSearchParams({ path: String(path || ''), ...(projectContext ? { projectPath: projectContext } : {}) })}`,
  // 提交目标路径、序列化内容及工程对象，保留原工程上下文。
  saveXml: ({ path, content, project }) => post('/api/project/save', withProject({ path, content, project })),
  // 把另存请求直接交给服务端，不用当前路径覆盖新目标。
  saveProjectAs: (project) => post('/api/project/save-as', project),
  // 请求系统打开路径，成功后以空字符串结束。
  openPath: async (path) => { await post('/api/open', { path }); return '' },
  // 按文档标识请求服务端打开帮助资料。
  openHelpDocument: (document) => post('/api/help/open', { document }),
  // 列出指定路径下可供工作台读取的结果。
  listResults: (path) => post('/api/results/list', { path }),
  // 获取结果路径对应的碳水分析数据。
  carbonWater: (path) => post('/api/results/carbon-water', { path }),
  // 按路径和类别批量删除结果，默认仅针对影像。
  deleteResults: (path, kind = 'image') => post('/api/results/delete-all', { path, kind }),
  // 请求单个波段，优先接受SSR1二进制数据并兼容JSON。
  readResult: (path, band = 0) => request('/api/results/read', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: `${BINARY_RESULT_TYPE}, application/json` },
    body: JSON.stringify({ path, band }),
    timeoutMs: 300_000
  }),
  // 请求限长边的多波段预览帧，默认上限1280像素。
  resultFrame: (path, bands = [], maximumSide = 1280) => request('/api/results/frame', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: `${BINARY_RESULT_TYPE}, application/json` },
    body: JSON.stringify({ path, bands, maximumSide }),
    timeoutMs: 300_000
  }),
  // 对比两份结果的同一波段，默认最多返回4000个散点。
  compareResults: (firstPath, secondPath, band = 0, maxScatterPoints = 4000) => post('/api/results/change', { firstPath, secondPath, band, maxScatterPoints }, { timeoutMs: 300_000 }),
  // 查询场景代理的可用信息。
  sceneProxyInfo: () => request('/api/scene-proxy/info'),
  // 向场景代理提交计算请求，超时上限五分钟。
  runSceneProxy: (data) => post('/api/scene-proxy/run', data, { timeoutMs: 300_000 }),
  // 提交仿真任务，后续进度由事件流推送。
  run: (data) => post('/api/run', data, { timeoutMs: 300_000 }),
  // 在正式提交前请求服务端检查运行参数。
  preflight: (data) => post('/api/run/preflight', data, { timeoutMs: 300_000 }),
  // 请求服务端停止当前仿真，不关闭事件流。
  stop: () => post('/api/stop'),
  // 请求服务端重置运行状态。
  reset: () => post('/api/reset'),
  // 说明：订阅仿真事件流（SSE），忽略无法解析的消息；返回关闭连接的函数。
  onSimulationEvent: (callback) => {
    const events = new EventSource('/api/events')
    // 仅转交可解析的JSON事件，忽略损坏的消息。
    events.onmessage = (event) => {
      let payload
      try { payload = JSON.parse(event.data) } catch { return }
      callback(payload)
    }
    return () => events.close()
  }
}
