// ==========================================================================
// 文件：storage.js
// 功能：渲染进程的键值持久化封装 appStorage，桌面版与浏览器版共用同一接口
// 主要模块：
//   1. desktop 句柄：来自 desktop/preload.cjs 暴露的 window.streamStudioSettings
//   2. appStorage.getItem/setItem/removeItem：桌面版走主进程设置，网页版走 localStorage
// 数据流：调用方（如 web-api.js 的 saveExecutable）→ appStorage → 主进程设置文件 / localStorage
// 注意：桌面版首次读到未记录的键时，会把 localStorage 中的旧值迁移到桌面设置；
//       setItem 失败只告警并返回 false，不抛异常
// ==========================================================================

// Desktop state lives outside the HTTP origin; web deployments keep using the
// browser's storage. Migrate legacy values only when this origin has them.
const desktop = window.streamStudioSettings
const LEGACY_SETTINGS = {
  streamStudioExampleDirectory: 'histreamExampleDirectory',
  streamStudioProjectDirectory: 'histreamProjectDirectory',
  streamStudioExecutable: 'histreamExecutable'
}

// 模块：appStorage（键值存取）。getItem 返回字符串或 null；setItem 返回是否写入成功。
export const appStorage = {
  // 先读当前键；未知时尝试迁移旧键，桌面已知的删除标记优先于浏览器副本。
  getItem(key) {
    const legacy = LEGACY_SETTINGS[key]
    if (!desktop) {
      const stored = window.localStorage.getItem(key)
      if (stored !== null || !legacy) return stored
      const previous = window.localStorage.getItem(legacy)
      if (previous !== null) this.setItem(key, previous)
      return previous
    }
    const stored = desktop.read(key)
    if (stored.known) return stored.value
    if (legacy) {
      const previous = desktop.read(legacy)
      if (previous.known) {
        if (previous.value === null) desktop.removeItem(key)
        else desktop.setItem(key, previous.value)
        return previous.value
      }
    }
    // 步骤：桌面设置中没有该键时，尝试从旧版 localStorage 迁移（localStorage 不可用则忽略）
    let previous = null
    try { previous = window.localStorage.getItem(key) ?? (legacy ? window.localStorage.getItem(legacy) : null) } catch {}
    if (previous !== null) desktop.setItem(key, previous)
    return previous
  },
  // 桌面通过设置桥写入；浏览器写入成功后清理对应旧键，异常返回false。
  setItem(key, value) {
    try {
      if (desktop) desktop.setItem(key, value)
      else {
        window.localStorage.setItem(key, value)
        if (LEGACY_SETTINGS[key]) window.localStorage.removeItem(LEGACY_SETTINGS[key])
      }
      return true
    } catch (error) {
      console.warn('[storage] 写入失败', key, error)
      return false
    }
  },
  // 桌面交由主进程处理；浏览器同时移除新旧键以免下次迁回。
  removeItem(key) {
    if (desktop) desktop.removeItem(key)
    else {
      window.localStorage.removeItem(key)
      if (LEGACY_SETTINGS[key]) window.localStorage.removeItem(LEGACY_SETTINGS[key])
    }
  }
}
