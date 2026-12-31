// ==========================================================================
// 文件：src/renderer/src/method-options.js
// 功能：2026-12-09 方法选项恢复与键名统一（docs/param-audit/method-options-decisions.md）。
//   1. 各方法键的界面文字（推荐项排第一并标“（推荐）”；隐藏项只在旧工程用到时以“（旧工程设置）”出现，避免丢值）。
//   2. methodOptionsHtml：生成下拉选项（界面可选值 + 当前隐藏值）。
//   3. 旧键 / 旧取值 → 新键 / 新取值的别名转换：
//      sceneMethodSettings / sceneMaterialMethods（三维工程：FacetEB / VoxelEB 的 control、light、scene.background、材质 params），
//      streamEnergyMethods（STREAM 影像工程：temperature.energy 与 surface.urban[]）。
// 约定：纯函数，不引入 fs 或 DOM（浏览器与 server/stream/config.mjs 共用）。取值与默认只在 param-defaults.js 的
//   METHOD_OPTIONS 定义；无效的新方法值告警后优先回退有效别名，否则取推荐值。
// ==========================================================================

import { FORMULA_DEFAULTS, METHOD_OPTIONS, methodDefault, SOIL_WATER_METHOD_KEYS, SOIL_WATER_NUMBERS } from './param-defaults.js'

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
  photosynthesisModel: { collatz: 'Collatz（推荐）', md12: 'MD12（Farquhar）', cb6f: 'CB6F（Johnson–Berry 2021）' },
  diffuseSplit: { erbs: '逐节点：实测列或 Erbs（推荐）', fixed: '固定比例' },
  soilEmissivityModel: { hapke: 'Hapke 角度效应（推荐）', constant: '各向同性常数' },
  leafStressTarget: { vcmaxG0: 'Vcmax 与 g0（推荐）', vcmax: '仅 Vcmax（旧工程设置）' },
  infiltration: { 'green-ampt': 'Green–Ampt（推荐）', constant: '固定上限' },
  percolation: { campbell: 'Campbell（推荐）', capped: '固定上限' },
  lateralFlow: { routing: '逐列汇流（推荐）', none: '不计算' },
  ponding: { 'fill-spill': '洼地蓄满后溢流（推荐）', none: '不积水' },
  boundary: { open: '可流出场景（推荐）', closed: '封闭' },
  interception: { bucket: '水桶法（推荐）', none: '不计算' },
  wetCanopy: { deardorff: 'Deardorff 1978（推荐）', none: '不区分干湿叶' },
  overlandFlow: { kinematic: 'Manning 漫流（推荐）', instant: '瞬时汇流（旧工程设置）' },
  soilSpectrum: { 'per-column': '逐列含水量（推荐）', 'field-mean': '全场平均（旧工程设置）' }
})

// 同时转义选项文字和属性值，避免标签或引号改变下拉结构。
const escapeOption = (value) => String(value ?? '').replace(/[&<>'"]/g, (char) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' })[char])

// 作用：某方法键的取值是否为隐藏项（不在界面下拉里出现）。
export const isHiddenMethod = (key, value) => METHOD_OPTIONS[key].values.includes(value) && !METHOD_OPTIONS[key].ui.includes(value)

// 作用：生成 <option> 列表：界面可选值（推荐在前）；当前值是隐藏项时追加一项，保证读旧工程时不丢设置。
// labels 可覆盖个别文字，choices 可替换界面可选值（例如 STREAM 与三维引擎实现的取值不同时）。
export function methodOptionsHtml(key, current, labels = {}, choices = METHOD_OPTIONS[key].ui) {
  const spec = METHOD_OPTIONS[key]
  const text = { ...METHOD_LABELS[key], ...labels }
  const values = choices.includes(current) || !spec.values.includes(current) ? choices : [...choices, current]
  const selected = spec.values.includes(current) ? current : spec.values[0]
  return values.map((value) => `<option value="${escapeOption(String(value))}"${value === selected ? ' selected' : ''}>${escapeOption(text[String(value)] ?? String(value))}</option>`).join('')
}

// 作用：把下拉的字符串取值转回方法值（stabilityCorrection 转回布尔）。
export function methodFromOption(key, text) {
  if (key === 'stabilityCorrection') return text === 'prescribedL' ? 'prescribedL' : text !== 'false'
  return METHOD_OPTIONS[key].values.includes(text) ? text : methodDefault(key)
}

// 配置节必须是非空对象，数组另行按行处理。
const isObject = (value) => Boolean(value) && typeof value === 'object' && !Array.isArray(value)
// 数值 0 和布尔 false 都可能是有效旧设置，不按缺失处理。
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
// 三维材质和像元能量配置使用同一组土壤别名；缺键是否写入默认值仍由各自的容器决定。
const SOIL_RESISTANCE_ALIASES = Object.freeze({ sellers: 'sellers', constant: 'constant' })
const SOIL_THERMAL_ALIASES = Object.freeze({ johansen: 'johansen', moisture: 'johansen', constant: 'constant' })

// 先排除空值再取整查表，避免空字符串被当作旧方法 0。
const integerAlias = (table, value) => {
  if (blank(value)) return undefined
  const number = Math.round(Number(value))
  return Number.isFinite(number) ? table[number] : undefined
}
// 旧文本键忽略大小写和首尾空白。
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
  // cb6f 只有 STREAM 实现：三维工程写了就按 collatz 并警告（与引擎 method_options.h 相同）。
  const scenePhotosynthesis = (value) => {
    if (value !== 'cb6f') return value
    warn('control.photosynthesisModel = "cb6f" 只有 STREAM 像元引擎实现，三维引擎已按 collatz 处理')
    return methodDefault('photosynthesisModel')
  }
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
      photosynthesisModel: scenePhotosynthesis(chooseMethod('photosynthesisModel', control.photosynthesisModel,
        integerAlias(PHOTOSYNTHESIS_ALIASES, control.vegetationTemperatureMethod), warn, where))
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
      textAlias(params.rssMethod, SOIL_RESISTANCE_ALIASES), warn, where)
  }
  if (soil || !blank(params.soilThermalMethod) || !blank(params.thermalMethod)) {
    params.soilThermalMethod = chooseMethod('soilThermalMethod', params.soilThermalMethod,
      textAlias(params.thermalMethod, SOIL_THERMAL_ALIASES), warn, where)
  }
  delete params.rssMethod
  delete params.thermalMethod
  delete params.method
  return params
}

// 作用：规整 configuration.scene.soilWater（VoxelEB 土壤水柱）。没有这一节的工程返回 undefined（保持不启用）。
//   引擎遇到类型不对的键会整体退回固定含水量，所以这里把无效键删掉（由引擎取缺省）并给出警告；不补写缺省值，不认识的键原样保留。
export function soilWaterSettings(source, warn = () => {}) {
  if (!isObject(source)) return undefined
  const where = 'scene.soilWater.'
  const next = { ...source }
  if (next.enabled !== undefined) next.enabled = !(next.enabled === false || next.enabled === 0 || String(next.enabled).trim().toLowerCase() === 'false')
  for (const key of SOIL_WATER_METHOD_KEYS) {
    if (blank(next[key])) delete next[key]
    else next[key] = chooseMethod(key, next[key], undefined, warn, where)
  }
  for (const [key, [, low, high]] of Object.entries(SOIL_WATER_NUMBERS)) {
    if (blank(next[key])) { delete next[key]; continue }
    const value = Number(next[key])
    if (Number.isFinite(value) && value >= low && value <= high) next[key] = value
    else { warn(`${where}${key} = ${JSON.stringify(next[key])} 超出 ${low}–${high}，已改用缺省值`); delete next[key] }
  }
  for (const key of ['compensate', 'irrigationAboveCanopy']) if (next[key] !== undefined && typeof next[key] !== 'boolean') delete next[key]
  for (const [key, valid] of [['thicknessM', (v) => v > 0], ['initialTheta', (v) => v >= 0 && v <= 1]]) {
    if (next[key] === undefined) continue
    const values = Array.isArray(next[key]) && next[key].length === 3 && !next[key].some(blank) ? next[key].map(Number) : []
    if (values.length === 3 && values.every((v) => Number.isFinite(v) && valid(v))) next[key] = values
    else { warn(`${where}${key} 须为三个有效数值，已改用缺省值`); delete next[key] }
  }
  if (next.inputs !== undefined) {
    // 单次降雨、灌溉量限制到 0–100000 mm；非有限值按零计。
    const amount = (value) => { const number = Number(value); return Number.isFinite(number) && number > 0 ? Math.min(1e5, number) : 0 }
    const rows = (Array.isArray(next.inputs) ? next.inputs : []).filter(isObject)
    next.inputs = rows.filter((row) => !blank(row.node) && Number.isInteger(Number(row.node)) && Number(row.node) >= 0)
      .map((row) => ({ ...row, node: Number(row.node), rainMm: amount(row.rainMm), irrigationMm: amount(row.irrigationMm) }))
    if (next.inputs.length !== rows.length) warn(`${where}inputs 有 ${rows.length - next.inputs.length} 行节点号无效，已忽略`)
  }
  return next
}

// 作用：列出会让引擎放弃水量平衡、退回固定含水量的参数问题（空数组 = 可用）。界面、保存校验与运行前提示共用。
export function soilWaterProblems(settings, saturation = SOIL_WATER_NUMBERS.saturation[0]) {
  if (!isObject(settings) || settings.enabled === false) return []
  // 用与引擎一致的缺省值检查阈值顺序，不把缺省写回工程。
  const value = (key) => settings[key] ?? (key === 'saturation' ? saturation : SOIL_WATER_NUMBERS[key][0])
  const problems = []
  if (!(value('wiltingPoint') < value('fieldCapacity') && value('fieldCapacity') < value('saturation'))) problems.push('土壤水参数须满足：萎蔫点 < 田间持水量 < 饱和含水量')
  if (!(value('stressWiltingWetness') < value('stressCriticalWetness'))) problems.push('水分胁迫阈值须满足：完全胁迫 < 开始胁迫')
  if (settings.initialTheta?.some((theta) => theta > value('saturation'))) problems.push('初始含水量不能大于饱和含水量')
  return problems
}

// 作用：STREAM 影像工程 temperature.energy 的别名转换（决定 #1–#13 的 STREAM 部分），返回新的 energy 对象（不改输入）。
//   旧键：soilThermal（moisture = johansen）→ soilThermalMethod；soilResistance.method → soilResistanceMethod
//   （只写 soilResistance.value 而无方法 → constant；常数值键仍为 soilResistance.value）；diffuseFraction = −1 → diffuseSplit = erbs，
//   0–1 且无 diffuseSplit → fixed；只写正数 heatRoughnessKb → heatRoughnessMethod = constant（上限 25，超出夹到 25 并警告）；
//   indoorConvection → indoorHeatTransferCoefficient（STREAM 城市参数在 surface.urban[]，见 streamUrbanMethods）。
//   未提供新键或有效别名时由引擎补缺省；新键无效时告警并写回有效别名或推荐值。
export function streamEnergyMethods(source, warn = () => {}) {
  if (!isObject(source)) return source
  const energy = { ...source }
  const where = 'temperature.energy.'
  // 新旧键都缺时保留像元工程的稀疏表示，避免显式写入引擎缺省值。
  const keep = (key, alias) => {
    const given = energy[key]
    if (blank(given) && alias === undefined) { delete energy[key]; return }
    energy[key] = chooseMethod(key, given, alias, warn, where)
  }
  // 决定 #9
  keep('soilThermalMethod', textAlias(energy.soilThermal, SOIL_THERMAL_ALIASES))
  delete energy.soilThermal
  // 决定 #8
  const resistance = isObject(energy.soilResistance) ? { ...energy.soilResistance } : undefined
  const resistanceValue = resistance && !blank(resistance.value) && Number.isFinite(Number(resistance.value)) ? Number(resistance.value) : undefined
  const resistanceAlias = textAlias(resistance?.method, SOIL_RESISTANCE_ALIASES)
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
