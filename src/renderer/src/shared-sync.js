// ==========================================================================
// 文件：shared-sync.js
// 功能：三维场景与二维影像之间的共享字段同步；读取和差异计算不改输入，apply 函数原地更新目标，不访问 DOM。
// 共用信息只取统一工程共享层（project-unified.js）里两边语义一致、且当前能落到两边具体字段的部分：
//   纬度、经度、时区、观测天顶角、观测方位角。
// 不在其中的：过境时刻（只存在于二维影像，三维只有年份与手动设置的太阳角）、天空（二维影像按过境时刻与位置逐像元
//   计算太阳，没有手动太阳角）、DEM 文件（三维读取 DEM 有载入副作用，暂不跨视图推送）。
// 规则：切换视图时，只把“离开的一侧自上次同步以来改过”的字段推给另一侧，另一侧自己的值不被默认值覆盖；
//   每一侧各记一份上次同步后的快照（snapshot），用快照判断“改过”。
// ==========================================================================

export const SHARED_KEYS = ['latitude', 'longitude', 'timezone', 'vza', 'vaa']
export const SHARED_LABELS = { latitude: '纬度', longitude: '经度', timezone: '时区', vza: '观测天顶角', vaa: '观测方位角' }

// 排除缺值和空白字符串，避免数值转换把它们当作零。
const finite = (value) => value !== null && value !== undefined && String(value).trim() !== '' && Number.isFinite(Number(value))
// 不可用的值标为undefined，后续不参与同步。
const number = (value) => (finite(value) ? Number(value) : undefined)
// 忽略小于1e-9的浮点偏差，避免视图切换时反复覆写。
const same = (a, b) => a === b || (a !== undefined && b !== undefined && Math.abs(a - b) < 1e-9)
// 仅移除缺失字段，保留零经纬度和零角度。
const clean = (object) => Object.fromEntries(Object.entries(object).filter(([, value]) => value !== undefined))

// 三维工程配置（configuration）里的共用字段。
export function readSceneShared(config) {
  const meteo = (config && config.meteo) || {}
  const sensor = (config && config.sensor) || {}
  return clean({
    latitude: number(meteo.latitude), longitude: number(meteo.longitude), timezone: number(meteo.timezone),
    vza: number(sensor.vza), vaa: number(sensor.vaa)
  })
}

// 把 patch 写进三维工程配置；返回实际写入的键。
export function applySceneShared(config, patch) {
  const applied = []
  if (!config) return applied
  config.meteo = config.meteo || {}
  config.sensor = config.sensor || {}
  const targets = { latitude: [config.meteo, 'latitude'], longitude: [config.meteo, 'longitude'], timezone: [config.meteo, 'timezone'], vza: [config.sensor, 'vza'], vaa: [config.sensor, 'vaa'] }
  for (const key of SHARED_KEYS) {
    if (patch[key] === undefined) continue
    const [holder, field] = targets[key]
    holder[field] = patch[key]
    applied.push(key)
  }
  return applied
}

// 二维影像表单（工作台 form）里的共用字段。栅格文件形态的字段没有“一个值”，不参与同步。
const constantOf = (field) => (field && field.mode !== 'file' ? number(field.value) : undefined)
// 汇总表单中的常量位置、显示时区和观测角，跳过文件型字段。
export function readStreamShared(form) {
  const surface = (form && form.surface) || {}
  const view = (form && form.view) || {}
  return clean({
    latitude: constantOf(surface.latitude), longitude: constantOf(surface.longitude), timezone: number(form && form.displayTimezone),
    vza: constantOf(view.vza), vaa: constantOf(view.vaa)
  })
}

// 把 patch 写进二维影像表单；已经指向栅格文件的字段保持不动。返回实际写入的键。
export function applyStreamShared(form, patch) {
  const applied = []
  if (!form) return applied
  form.surface = form.surface || {}
  form.view = form.view || {}
  // 保留文件绑定；其余字段切到常量模式并报告是否成功。
  const setConstant = (holder, field, value) => {
    const current = holder[field]
    if (current && current.mode === 'file') return false
    holder[field] = { file: '', band: '', ...(current || {}), mode: 'value', value }
    return true
  }
  if (patch.latitude !== undefined && setConstant(form.surface, 'latitude', patch.latitude)) applied.push('latitude')
  if (patch.longitude !== undefined && setConstant(form.surface, 'longitude', patch.longitude)) applied.push('longitude')
  if (patch.timezone !== undefined) { form.displayTimezone = patch.timezone; applied.push('timezone') }
  if (patch.vza !== undefined && setConstant(form.view, 'vza', patch.vza)) applied.push('vza')
  if (patch.vaa !== undefined && setConstant(form.view, 'vaa', patch.vaa)) applied.push('vaa')
  return applied
}

// 计算要推给对方的字段：离开一侧（from）自 fromSnapshot 以来改过、且对方（to）当前值不同的键。
export function reconcile(from, fromSnapshot, to) {
  const patch = {}
  const snapshot = fromSnapshot || {}
  for (const key of SHARED_KEYS) {
    const value = from[key]
    if (value === undefined) continue
    if (snapshot[key] !== undefined && same(value, snapshot[key])) continue  // 自上次同步没改过
    if (to[key] !== undefined && same(to[key], value)) continue              // 对方已经是这个值
    patch[key] = value
  }
  return patch
}

// 给提示用：把键列表转成中文。
export const describeShared = (keys) => keys.map((key) => SHARED_LABELS[key]).join('、')
