// ==========================================================================
// 文件：src/renderer/src/method-options.js
// 功能：2026-12-09 方法选项恢复与键名统一（C:\work\streamsim\scratch\param-audit\method-options-decisions.md）。
//   1. 各方法键的界面文字（推荐项排第一并标“（推荐）”；隐藏项只在旧工程用到时以“（旧工程设置）”出现，避免丢值）。
//   2. methodOptionsHtml：生成下拉选项（界面可选值 + 当前隐藏值）。
//   3. 旧键 / 旧取值 → 新键 / 新取值的别名转换：
//      sceneMethodSettings / sceneMaterialMethods（三维工程：FacetEB / VoxelEB 的 control、light、scene.background、材质 params），
//      streamEnergyMethods（STREAM 影像工程：temperature.energy 与 surface.urban[]）。
// 约定：纯函数，不引入 fs 或 DOM（浏览器与 server/stream/config.mjs 共用）。取值与默认只在 param-defaults.js 的
//   METHOD_OPTIONS 定义；未知取值回退推荐值并给出警告（健壮优先，决定文档用户规则 4），不报错。
// ==========================================================================

import { FORMULA_DEFAULTS, METHOD_OPTIONS, methodDefault } from './param-defaults.js'

// 界面文字（中文；英文在 i18n.js）。键与 METHOD_OPTIONS 一致；stabilityCorrection 的取值用字符串 'true'/'false'/'prescribedL'。
export const METHOD_LABELS = Object.freeze({
  stabilityCorrection: { true: 'Monin–Obukhov 修正（推荐）', false: '中性大气（旧工程设置）', prescribedL: '给定 Obukhov 长度（旧工程设置）' },
  heatRoughnessMethod: { formula: '按地类公式（推荐）', constant: '常数 kB⁻¹' },
  urbanRoughnessMethod: { macdonald: 'Macdonald 形态法（推荐）', ruleOfThumb: '经验比例 d = 0.7h、z0 = 0.1h' },
  longwaveFallback: { prata: 'Prata 1996（推荐）', brutsaert: 'Brutsaert 1975', swinbank: 'Swinbank 1963（旧工程设置）', none: '不估算（旧工程设置）' },
  skyAngularModel: { isotropic: '各向同性（推荐）', angular: '随天顶角变化' },
  canopyResistanceNetwork: { ground: '地面面积串联（推荐）', scope: 'SCOPE (LAI+1) 网络（旧工程设置）' },
  soilBottomBoundary: { zeroFlux: '零通量（推荐）', fixedTemperature: '固定深层温度（旧工程设置）' },
  soilResistanceMethod: { sellers: 'Sellers 1992（随含水量，推荐）', constant: '常数（用上面的 rss）' },
  soilThermalMethod: { johansen: 'Johansen（随含水量，推荐）', constant: '常数（用上面的 λ、cs·rhos）' },
  soilHeatMethod: { surface: '表面热历史（推荐）', depth: '多层土柱 0–3 m', direct: '瞬时 G = 0.35·Rn（旧工程设置）' },
  photosynthesisModel: { collatz: 'Collatz（推荐）', md12: 'MD12（Farquhar）' },
  diffuseSplit: { erbs: '逐节点：实测列或 Erbs（推荐）', fixed: '固定比例' },
  soilEmissivityModel: { hapke: 'Hapke 角度效应（推荐）', constant: '各向同性常数' }
})

const escapeOption = (value) => String(value ?? '').replace(/[&<>'"]/g, (char) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' })[char])

// 作用：某方法键的取值是否为隐藏项（不在界面下拉里出现）。
export const isHiddenMethod = (key, value) => METHOD_OPTIONS[key].values.includes(value) && !METHOD_OPTIONS[key].ui.includes(value)

// 作用：生成 <option> 列表：界面可选值（推荐在前）；当前值是隐藏项时追加一项，保证读旧工程时不丢设置。
// labels 可覆盖个别文字（例如 STREAM 只有部分取值可用时）。
export function methodOptionsHtml(key, current, labels = {}) {
  const spec = METHOD_OPTIONS[key]
  const text = { ...METHOD_LABELS[key], ...labels }
  const values = spec.ui.includes(current) || !spec.values.includes(current) ? spec.ui : [...spec.ui, current]
  const selected = spec.values.includes(current) ? current : spec.values[0]
  return values.map((value) => `<option value="${escapeOption(String(value))}"${value === selected ? ' selected' : ''}>${escapeOption(text[String(value)] ?? String(value))}</option>`).join('')
}

// 作用：把下拉的字符串取值转回方法值（stabilityCorrection 转回布尔）。
export function methodFromOption(key, text) {
  if (key === 'stabilityCorrection') return text === 'prescribedL' ? 'prescribedL' : text !== 'false'
  return METHOD_OPTIONS[key].values.includes(text) ? text : methodDefault(key)
}

const isObject = (value) => Boolean(value) && typeof value === 'object' && !Array.isArray(value)
const blank = (value) => value === undefined || value === null || (typeof value === 'string' && value.trim() === '')

// 作用：取一个方法键的值。given 为新键的值，alias 为旧键换算出的值（可为 undefined）。
//   新键缺失 → 用别名，再缺 → 推荐值；新键给了但不是可用取值 → 用别名或推荐值并警告。
function chooseMethod(key, given, alias, warn, where) {
  if (blank(given)) return alias ?? methodDefault(key)
  const value = typeof given === 'string' ? given.trim() : given
  if (METHOD_OPTIONS[key].values.includes(value)) return value
  const fallback = alias ?? methodDefault(key)
  warn(`${where}${key} = ${JSON.stringify(given)} 不是可用取值（${METHOD_OPTIONS[key].values.join(' / ')}），已按 ${fallback} 处理`)
  return fallback
}

// stabilityCorrection：布尔；也接受 1/0、"true"/"false" 等写法；隐藏值 "prescribedL"（VoxelEB 旧工程“取 XML 里的 L”）。
function stabilityValue(given, warn, where) {
  if (blank(given)) return methodDefault('stabilityCorrection')
  if (given === true || given === false || given === 'prescribedL') return given
  const text = String(given).trim().toLowerCase()
  if (['1', 'true', 'on', 'most'].includes(text)) return true
  if (['0', 'false', 'off', 'neutral'].includes(text)) return false
  if (text === 'prescribedl') return 'prescribedL'
  warn(`${where}stabilityCorrection = ${JSON.stringify(given)} 不是可用取值（true / false / prescribedL），已按 true 处理`)
  return true
}

// 旧整数编码 → 新取值。
const SOIL_HEAT_ALIASES = { 0: 'direct', 1: 'surface', 2: 'depth' }
const PHOTOSYNTHESIS_ALIASES = { 0: 'collatz', 1: 'md12' }
const integerAlias = (table, value) => {
  if (blank(value)) return undefined
  const number = Math.round(Number(value))
  return Number.isFinite(number) ? table[number] : undefined
}
const textAlias = (value, table) => {
  if (blank(value)) return undefined
  return table[String(value).trim().toLowerCase()]
}

// 作用：kB⁻¹ 方法与常数值（决定 #2）。只写正数 heatRoughnessKb 而无方法键 → constant；
//   constant 无值 → ln 10 = 2.302585092994046（FacetEB / VoxelEB；STREAM 传 fillConstant = false，由引擎按地类常数表 heatRoughnessKbConstant 取值）；
//   超过 25 → 夹到 25 并警告。formula 时不返回数值（不再写出，避免旧引擎把它当覆盖）。
export function heatRoughnessSettings(method, kb, warn = () => {}, where = '', fillConstant = true) {
  const number = Number(kb)
  const given = !blank(kb) && Number.isFinite(number) && number > 0
  const resolved = chooseMethod('heatRoughnessMethod', method, given ? 'constant' : undefined, warn, where)
  if (resolved !== 'constant') return { heatRoughnessMethod: resolved }
  if (!given && !fillConstant) return { heatRoughnessMethod: 'constant' }
  let value = given ? number : FORMULA_DEFAULTS.heatRoughnessKbConstant
  if (value > FORMULA_DEFAULTS.heatRoughnessKbMax) {
    warn(`${where}heatRoughnessKb = ${number} 超过上限 ${FORMULA_DEFAULTS.heatRoughnessKbMax}，已按 ${FORMULA_DEFAULTS.heatRoughnessKbMax} 处理`)
    value = FORMULA_DEFAULTS.heatRoughnessKbMax
  }
  return { heatRoughnessMethod: 'constant', heatRoughnessKb: value }
}

// 作用：三维工程（FacetEB / VoxelEB）方法键的别名转换。输入 configuration（旧或新工程），
//   返回 { control, light, background }：各节应写出的新键与取值（缺字段给推荐值）。旧键由调用方删除：
//   control.soilTemperatureMethod、control.vegetationTemperatureMethod、light.diffuseFractionMode、
//   scene.background.heterogeneityEnabled（材质见 sceneMaterialMethods）。
export function sceneMethodSettings(configuration = {}, warn = () => {}) {
  const control = isObject(configuration.control) ? configuration.control : {}
  const light = isObject(configuration.light) ? configuration.light : {}
  const background = isObject(configuration.scene?.background) ? configuration.scene.background : {}
  const materials = Array.isArray(configuration.materials) ? configuration.materials : []
  const soilMaterial = materials.find((item) => item?.type === 'Soil' && isObject(item.params) && !blank(item.params.method))
  const where = 'control.'
  return {
    control: {
      stabilityCorrection: stabilityValue(control.stabilityCorrection, warn, where),
      ...heatRoughnessSettings(control.heatRoughnessMethod, control.heatRoughnessKb, warn, where),
      urbanRoughnessMethod: chooseMethod('urbanRoughnessMethod', control.urbanRoughnessMethod, undefined, warn, where),
      longwaveFallback: chooseMethod('longwaveFallback', control.longwaveFallback, undefined, warn, where),
      skyAngularModel: chooseMethod('skyAngularModel', control.skyAngularModel, undefined, warn, where),
      canopyResistanceNetwork: chooseMethod('canopyResistanceNetwork', control.canopyResistanceNetwork, undefined, warn, where),
      soilBottomBoundary: chooseMethod('soilBottomBoundary', control.soilBottomBoundary, undefined, warn, where),
      // 决定 #10：旧 control.soilTemperatureMethod（缺时取第一个 Soil 材质的 params.method）0/1/2 = direct/surface/depth。
      soilHeatMethod: chooseMethod('soilHeatMethod', control.soilHeatMethod,
        integerAlias(SOIL_HEAT_ALIASES, control.soilTemperatureMethod) ?? integerAlias(SOIL_HEAT_ALIASES, soilMaterial?.params?.method), warn, where),
      // 决定 #11：旧 control.vegetationTemperatureMethod 0/1 = collatz/md12。
      photosynthesisModel: chooseMethod('photosynthesisModel', control.photosynthesisModel,
        integerAlias(PHOTOSYNTHESIS_ALIASES, control.vegetationTemperatureMethod), warn, where)
    },
    // 决定 #12：旧 light.diffuseFractionMode（fixed / erbs）；两者都缺 → erbs。
    light: {
      diffuseSplit: chooseMethod('diffuseSplit', light.diffuseSplit, textAlias(light.diffuseFractionMode, { erbs: 'erbs', fixed: 'fixed' }), warn, 'light.')
    },
    // 决定 #13：旧 scene.background.heterogeneityEnabled（true = Hapke，false = None）；两者都缺 → hapke。
    background: {
      soilEmissivityModel: chooseMethod('soilEmissivityModel', background.soilEmissivityModel,
        background.heterogeneityEnabled === true ? 'hapke' : background.heterogeneityEnabled === false ? 'constant'
          : textAlias(background.heterogeneityEnabled, { hapke: 'hapke', none: 'constant', lambert: 'constant', true: 'hapke', false: 'constant' }),
        warn, 'scene.background.')
    }
  }
}

// 作用：三维工程材质 params 的别名转换（决定 #8、#9、#10）。rssMethod → soilResistanceMethod，
//   thermalMethod → soilThermalMethod；Soil 材质缺字段补推荐值；params.method（旧的逐材质土壤热方法，引擎一直以
//   control 为准）删除，由 control.soilHeatMethod 统一给出。返回新的 params（不改输入）。
export function sceneMaterialMethods(item = {}, warn = () => {}) {
  if (!isObject(item.params)) return item.params
  const params = { ...item.params }
  const soil = item.type === 'Soil'
  const where = `材质 ${item.name || ''} 的 params.`
  if (soil || !blank(params.soilResistanceMethod) || !blank(params.rssMethod)) {
    params.soilResistanceMethod = chooseMethod('soilResistanceMethod', params.soilResistanceMethod,
      textAlias(params.rssMethod, { sellers: 'sellers', constant: 'constant' }), warn, where)
  }
  if (soil || !blank(params.soilThermalMethod) || !blank(params.thermalMethod)) {
    params.soilThermalMethod = chooseMethod('soilThermalMethod', params.soilThermalMethod,
      textAlias(params.thermalMethod, { johansen: 'johansen', moisture: 'johansen', constant: 'constant' }), warn, where)
  }
  delete params.rssMethod
  delete params.thermalMethod
  delete params.method
  return params
}

// 作用：STREAM 影像工程 temperature.energy 的别名转换（决定 #1–#13 的 STREAM 部分），返回新的 energy 对象（不改输入）。
//   旧键：soilThermal（moisture = johansen）→ soilThermalMethod；soilResistance.method → soilResistanceMethod
//   （只写 soilResistance.value 而无方法 → constant；常数值键仍为 soilResistance.value）；diffuseFraction = −1 → diffuseSplit = erbs，
//   0–1 且无 diffuseSplit → fixed；只写正数 heatRoughnessKb → heatRoughnessMethod = constant（上限 25，超出夹到 25 并警告）；
//   indoorConvection → indoorHeatTransferCoefficient（STREAM 城市参数在 surface.urban[]，见 streamUrbanMethods）。
//   新键只在工程写了时保留（未写的由引擎缺省 = 推荐值决定）；取值无效时删除并警告（引擎用推荐值）。
export function streamEnergyMethods(source, warn = () => {}) {
  if (!isObject(source)) return source
  const energy = { ...source }
  const where = 'temperature.energy.'
  const keep = (key, alias) => {
    const given = energy[key]
    if (blank(given) && alias === undefined) { delete energy[key]; return }
    energy[key] = chooseMethod(key, given, alias, warn, where)
  }
  // 决定 #9
  keep('soilThermalMethod', textAlias(energy.soilThermal, { moisture: 'johansen', johansen: 'johansen', constant: 'constant' }))
  delete energy.soilThermal
  // 决定 #8
  const resistance = isObject(energy.soilResistance) ? { ...energy.soilResistance } : undefined
  const resistanceValue = resistance && !blank(resistance.value) && Number.isFinite(Number(resistance.value)) ? Number(resistance.value) : undefined
  const resistanceAlias = textAlias(resistance?.method, { sellers: 'sellers', constant: 'constant' })
    ?? (resistanceValue !== undefined && blank(resistance?.method) && blank(energy.soilResistanceMethod) ? 'constant' : undefined)
  keep('soilResistanceMethod', resistanceAlias)
  if (resistance) {
    delete resistance.method
    if (resistanceValue === undefined) delete resistance.value
    if (Object.keys(resistance).length) energy.soilResistance = resistance
    else delete energy.soilResistance
  }
  // 决定 #12：−1 为旧的 Erbs 哨兵；固定比例值仍为 diffuseFraction。
  const fraction = !blank(energy.diffuseFraction) && Number.isFinite(Number(energy.diffuseFraction)) ? Number(energy.diffuseFraction) : undefined
  const splitAlias = fraction === -1 ? 'erbs' : fraction !== undefined && fraction >= 0 && fraction <= 1 ? 'fixed' : undefined
  keep('diffuseSplit', blank(energy.diffuseSplit) ? splitAlias : undefined)
  if (fraction === -1) delete energy.diffuseFraction
  // 决定 #2
  if (!blank(energy.heatRoughnessMethod) || (!blank(energy.heatRoughnessKb) && Number(energy.heatRoughnessKb) > 0)) {
    const settings = heatRoughnessSettings(energy.heatRoughnessMethod, energy.heatRoughnessKb, warn, where, false)
    delete energy.heatRoughnessKb
    Object.assign(energy, settings)
  } else delete energy.heatRoughnessKb
  // 决定 #1：STREAM 只有 true / false（prescribedL 只在 VoxelEB 旧工程有意义）。
  if (!blank(energy.stabilityCorrection)) {
    const value = stabilityValue(energy.stabilityCorrection, warn, where)
    if (value === 'prescribedL') warn(`${where}stabilityCorrection = "prescribedL" 只用于 VoxelEB 旧工程，STREAM 已按 true 处理`)
    energy.stabilityCorrection = value !== false
  } else delete energy.stabilityCorrection
  for (const key of ['urbanRoughnessMethod', 'longwaveFallback', 'skyAngularModel', 'canopyResistanceNetwork', 'soilBottomBoundary',
    'soilHeatMethod', 'photosynthesisModel', 'soilEmissivityModel']) keep(key)
  return energy
}

// 作用：STREAM 城市参数条目的别名转换（决定 #14）：indoorConvection → indoorHeatTransferCoefficient（隐藏参数，缺省 7.69）。
export function streamUrbanMethods(entry) {
  if (!isObject(entry)) return entry
  const next = { ...entry }
  if (blank(next.indoorHeatTransferCoefficient) && !blank(next.indoorConvection)) next.indoorHeatTransferCoefficient = next.indoorConvection
  delete next.indoorConvection
  return next
}
