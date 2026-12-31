// ==========================================================================
// 文件：stream-server-test-helpers.mjs
// 功能：STREAM 服务端测试共用的夹具：不经 socket 直接驱动路由表（makeService），以及“假引擎”
//   （用 node.exe 模拟 stream-engine.exe 的启动和退出）。
// 使用者：test-stream-server-bugs-20261124.mjs、test-stream-server-review-20261124.mjs。
// ==========================================================================

import { copyFileSync, mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { after } from 'node:test'
import { createStreamService } from '../server/stream/index.mjs'

// 测试环境不做平台路径变换。
const identity = (path) => path
const initialNodeOptions = process.env.NODE_OPTIONS
let usingFakeEngine = false
after(() => {
  if (!usingFakeEngine) return
  if (initialNodeOptions === undefined) delete process.env.NODE_OPTIONS
  else process.env.NODE_OPTIONS = initialNodeOptions
})

// 作用：创建服务实例，返回 { service, call, events }。
//   call(method, path, data) 把 data 作为请求体直接调用 service.handle，返回 json() 回调捕获的 { status, payload }；
//   events 为订阅 /api/stream/events（SSE）后收到的全部事件对象（按到达顺序）。
export async function makeService({ resourceRoot, modelRoot, documentsRoot }) {
  let next = {}, reply = null
  const service = createStreamService({ resourceRoot, modelRoot, normalizeHostPath: identity, windowsPath: identity, documentsRoot,
    // 把状态码和响应体记在内存中供调用方断言；以最近一次调用传入的数据模拟请求体；此夹具不提供栅格读取，误调用时立即报错。
    json: (_response, status, payload) => { reply = { status, payload }; return true }, body: async () => next, readTiff: () => { throw new Error('unused') } })
  // 通过模拟请求直接调用路由，返回捕获的响应。
  const call = async (method, path, data = {}) => {
    next = data; reply = null
    // 模拟请求对象的事件订阅接口，不建立连接。
    await service.handle({ method, on() {} }, {}, new URL(`http://localhost${path}`))
    return reply
  }
  const events = []
  // 为事件流提供无网络副作用的请求对象。
  await service.handle({ method: 'GET', on() {} }, {
    // 忽略模拟响应头和事件注册。
    writeHead() {}, on() {},
    // 按事件流空行分隔符拆解写入的消息。
    write(line) { for (const part of String(line).split('\n\n')) if (part.startsWith('data: ')) events.push(JSON.parse(part.slice(6))) }
  }, new URL('http://localhost/api/stream/events'))
  return { service, call, events }
}

// 用预加载脚本替换 Node 主入口，使项目路径仍按引擎的命令行参数传给测试脚本。
export function fakeEngine(root, name, script) {
  const resource = join(root, name)
  mkdirSync(join(resource, 'engine', 'stream-defined'), { recursive: true })
  copyFileSync(process.execPath, join(resource, 'engine', 'stream-engine.exe'))
  writeFileSync(join(resource, 'engine', 'stream-defined', 'classes.json'), '{}')
  writeFileSync(join(resource, 'engine', 'fake-engine-run.cjs'), script)
  writeFileSync(join(resource, 'engine', 'fake-engine.cjs'), 'require("node:module").runMain = () => require("./fake-engine-run.cjs")\n')
  process.env.NODE_OPTIONS = [initialNodeOptions, '--require ./fake-engine.cjs'].filter(Boolean).join(' ')
  usingFakeEngine = true
  return resource
}

// 作用：等待 predicate() 为真，最多 timeoutMs；超时抛错（附 label）。
export async function waitFor(predicate, label, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error(`等待超时：${label}`)
    await new Promise((done) => setTimeout(done, 50))
  }
}
