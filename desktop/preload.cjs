// 只向渲染页暴露桌面设置的读、写、删除接口，不暴露通用 IPC 通道。
const { contextBridge, ipcRenderer } = require('electron')

// 同步调用主进程的设置处理器；失败时将错误抛给存储封装。
function request(operation, key, value) {
  const result = ipcRenderer.sendSync('stream-studio:settings', operation, key, value)
  if (!result?.ok) throw new Error(result?.error || '无法保存桌面设置')
  return result
}

contextBridge.exposeInMainWorld('streamStudioSettings', {
  // 保留主进程的known标记，区分未迁移的键与已经删除的键。
  read: (key) => request('get', String(key)),
  // 和浏览器存储一样，把键和值都转换成字符串再写入。
  setItem: (key, value) => { request('set', String(key), String(value)) },
  // 请求删除指定键，避免渲染进程直接访问设置文件。
  removeItem: (key) => { request('remove', String(key)) }
})
