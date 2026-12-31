// ==========================================================================
// 文件：carbon-water-panel.js
// 功能：右侧检查器里的“水循环”“碳循环”两个面板。每个面板分两页：
//   过程：读最近一次运行的逐节点诊断，画剖面图和时间序列；运行期间保留上一次的结果；
//   设置：水循环写 configuration.scene.soilWater（只有 VoxelEB 使用）；
//         碳循环写 control.photosynthesisModel、meteo.Ca 和叶片材质的光合参数。
// 数据：api.carbonWater(目录) → server/carbon-water.mjs。
// 口径（界面必须写明，不能混用）：
//   水量是场景平均的 mm/节点；叶片通量是各叶片体元的未加权平均，按叶面积；
//   冠层总光合（grossPhotosynthesis）按地面面积，只有启用土壤水平衡的运行才有。
//   引擎没有茎、根和土壤呼吸，所以不给 NEE，界面标为“未模拟”。
// ==========================================================================
import { SCENE_FALLBACKS, SOIL_WATER_NUMBERS, SOIL_WATER_THICKNESS, methodDefault, PHOTOSYNTHESIS_CHOICES, backgroundSoilState } from './param-defaults.js'
import { isHiddenMethod, methodFromOption, methodOptionsHtml, soilWaterProblems } from './method-options.js'
import { getLocale, t } from './i18n.js'

const COLOR = {
  rain: '#1f4e96', irrigation: '#5b9be0', transpiration: '#2f8f5b', soil: '#b98232', canopy: '#2a9d9d', drainage: '#64748b',
  layers: ['#c98a3c', '#8a5a2b', '#4a3423'], sunlit: '#2f8f5b', shaded: '#1d5c70', respiration: '#c4622d'
}
const GRAMS_PER_MICROMOLE = 12.011e-6
const PANELS = ['water', 'carbon']

// 转义诊断文字中的特殊字符，避免改变面板标记结构。
const escapeHtml = (value) => String(value ?? '').replace(/[&<>'"]/g, (char) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' })[char])
// 只接受有限数值，避免缺测值和数字字符串被当作实测量。
const known = (value) => typeof value === 'number' && Number.isFinite(value)
// 累加有效样本；全缺测返回null而不是虚假的零通量。
const total = (values) => (values.some(known) ? values.reduce((sum, value) => sum + (known(value) ? value : 0), 0) : null)
// 对有效样本做等权平均，缺测样本不计入分母。
const average = (values) => { const list = values.filter(known); return list.length ? list.reduce((a, b) => a + b, 0) / list.length : null }
// 缺测显示破折号，低于显示精度的小量保留符号并标明上界。
function format(value, digits = 2) {
  if (!known(value)) return '—'
  if (value !== 0 && Math.abs(value) < 0.5 * 10 ** -digits) return `${value < 0 ? '−' : ''}<${(10 ** -digits).toFixed(digits)}`
  return value.toLocaleString(getLocale(), { minimumFractionDigits: digits, maximumFractionDigits: digits })
}
// 把小数年积日换算到分钟，处理进位到次日的情形；无日期则显示节点号。
function timeLabel(node) {
  if (!known(node?.doy)) return `${t('节点')} ${node?.node ?? '—'}`
  const minutes = Math.round((node.doy % 1) * 1440)
  const day = Math.floor(node.doy) + (minutes >= 1440 ? 1 : 0)
  const clock = minutes % 1440
  return `DOY ${day} ${String(Math.floor(clock / 60)).padStart(2, '0')}:${String(clock % 60).padStart(2, '0')}`
}

// ---------- 图 ----------
const WIDTH = 360
const LEFT = 34
const RIGHT = 8

// 按数据量级选取刻度上界，非正范围至少保留一个单位。
function niceMaximum(value) {
  if (!(value > 0)) return 1
  const base = 10 ** Math.floor(Math.log10(value))
  return [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].map((step) => step * base).find((step) => step >= value * 0.999)
}
// 以三位有效数字生成刻度文字，去除尾随零。
function axisText(value) { return Number(value.toPrecision(3)).toString() }

// 时间序列图。series：{ label, color, values, dash }；stacked 为真画堆叠柱，否则画折线（缺值断开）。limits 为水平参考线。
function chart({ nodes, series, height = 104, stacked = false, limits = [], minimum = 0, unit, selected }) {
  const top = 8
  const bottom = 18
  const inner = height - top - bottom
  const step = (WIDTH - LEFT - RIGHT) / Math.max(1, nodes.length)
  // 将节点索引映射到对应柱或时间格的水平中心。
  const x = (index) => LEFT + step * (index + 0.5)
  const all = stacked ? nodes.map((_, i) => total(series.map((item) => Math.max(0, item.values[i] ?? 0)))) : series.flatMap((item) => item.values)
  const values = [...all, ...limits.map((item) => item.value)].filter(known)
  const high = niceMaximum(Math.max(0, ...values))
  const low = Math.min(minimum, ...values) < 0 ? -niceMaximum(-Math.min(...values)) : 0
  // 把数值区间映射到向下为正的SVG绘图区。
  const y = (value) => top + inner * (1 - (value - low) / (high - low))
  const grid = [...new Set([low, 0, high / 2, high])].filter((value) => value >= 0 || -low > 0.12 * (high - low)).map((value) => `<line x1="${LEFT}" x2="${WIDTH - RIGHT}" y1="${y(value)}" y2="${y(value)}" class="cw-grid"/><text x="${LEFT - 5}" y="${y(value) + 3}" text-anchor="end">${axisText(value)}</text>`).join('')
  const marks = stacked
    ? nodes.map((_, i) => {
      let base = 0
      return series.map((item) => {
        const value = Math.max(0, item.values[i] ?? 0)
        if (!value) return ''
        const rect = `<rect x="${x(i) - step * 0.36}" width="${Math.max(1, step * 0.72)}" y="${y(base + value)}" height="${Math.max(0.6, y(base) - y(base + value))}" fill="${item.color}"/>`
        base += value
        return rect
      }).join('')
    }).join('')
    : series.map((item) => {
      let pen = false
      const path = item.values.map((value, i) => {
        if (!known(value)) { pen = false; return '' }
        const command = `${pen ? 'L' : 'M'}${x(i).toFixed(1)} ${y(value).toFixed(1)}`
        pen = true
        return command
      }).join('')
      const dots = nodes.length <= 2 ? item.values.map((value, i) => (known(value) ? `<circle cx="${x(i)}" cy="${y(value)}" r="2.5" fill="${item.color}"/>` : '')).join('') : ''
      return `<path d="${path}" fill="none" stroke="${item.color}" stroke-width="1.8" ${item.dash ? 'stroke-dasharray="4 3"' : ''}/>${dots}`
    }).join('')
  const references = limits.map((item) => `<line x1="${LEFT}" x2="${WIDTH - RIGHT}" y1="${y(item.value)}" y2="${y(item.value)}" class="cw-limit"/><text x="${WIDTH - RIGHT}" y="${y(item.value) - 3}" text-anchor="end">${t(item.label)}</text>`).join('')
  const ends = nodes.length > 1 ? [[0, 'start'], [nodes.length - 1, 'end']] : [[0, 'middle']]
  const labels = ends.map(([i, anchor]) => `<text x="${anchor === 'start' ? LEFT : anchor === 'end' ? WIDTH - RIGHT : x(i)}" y="${height - 4}" text-anchor="${anchor}">${timeLabel(nodes[i])}</text>`).join('')
  const cursor = `<line class="cw-cursor" x1="0" x2="0" y1="${top}" y2="${top + inner}" transform="translate(${selected >= 0 ? x(selected) : -10} 0)"/>`
  const legend = series.map((item) => `<span><i ${item.dash ? `class="dash" style="border-color:${item.color}"` : `style="background:${item.color}"`}></i>${t(item.label)}</span>`).join('')
  return `<div class="cw-legend">${legend}<em>${unit}</em></div><svg class="cw-chart" viewBox="0 0 ${WIDTH} ${height}" data-cw-chart data-count="${nodes.length}" role="img" aria-label="${escapeHtml(series.map((item) => t(item.label)).join(getLocale() === 'zh-CN' ? '、' : ', '))}">${grid}${references}${marks}${cursor}${labels}</svg>`
}

// 竖直箭头：粗细按数值相对 scale 缩放；数值为 0 或缺失时画细虚线，不让人误以为有通量。
function arrow({ x, from, to, value, scale, color, label, digits = 2, textY }) {
  const active = known(value) && value > 0
  const width = active ? 2 + 10 * Math.min(1, value / scale) : 1
  const direction = to > from ? 1 : -1
  const head = active ? 5 + width * 0.55 : 4
  const tip = to - direction * head
  return `<g><line x1="${x}" x2="${x}" y1="${from}" y2="${tip}" stroke="${active ? color : '#a9b6c4'}" stroke-width="${width}" ${active ? '' : 'stroke-dasharray="2 3"'}/><path d="M${x - head} ${tip}L${x} ${to}L${x + head} ${tip}Z" fill="${active ? color : '#a9b6c4'}"/><text x="${x}" y="${textY}" text-anchor="middle" class="cw-value">${format(value, digits)}</text><text x="${x}" y="${textY + 12}" text-anchor="middle">${t(label)}</text></g>`
}

// 水循环剖面：上方为进出冠层与地表的水量，下方为三层土壤（填充 = 含水量 / 饱和含水量）。
function waterDiagram(water, limits) {
  const evaporation = total([water.evaporationMm, water.pondEvaporationMm])
  const flows = [water.rainMm, water.irrigationMm, water.transpirationMm, evaporation, water.interceptionEvaporationMm, water.deepDrainageMm]
  const scale = Math.max(1e-9, ...flows.filter(known))
  const ground = 104
  const items = [
    { x: 38, from: 34, to: ground - 2, value: water.rainMm, color: COLOR.rain, label: '降雨', textY: 13 },
    { x: 106, from: 34, to: ground - 2, value: water.irrigationMm, color: COLOR.irrigation, label: '灌溉', textY: 13 },
    { x: 180, from: ground - 2, to: 34, value: water.transpirationMm, color: COLOR.transpiration, label: '蒸腾', textY: 13 },
    { x: 250, from: ground - 2, to: 34, value: evaporation, color: COLOR.soil, label: '土壤蒸发', textY: 13 },
    { x: 322, from: ground - 2, to: 34, value: water.interceptionEvaporationMm, color: COLOR.canopy, label: '截留蒸发', textY: 13 }
  ]
  let depth = 0
  const heights = [30, 40, 50]
  let y = ground
  const layers = limits.thickness.map((thickness, index) => {
    const theta = water.thetaEnd?.[index]
    const height = heights[index]
    const range = `${Math.round(depth * 100)}–${Math.round((depth + thickness) * 100)} cm`
    depth += thickness
    const share = known(theta) ? Math.max(0, Math.min(1, theta / limits.saturation)) : 0
    // 以饱和含水量为满宽，生成该土层阈值对应的竖线。
    const mark = (value) => `<line x1="${WIDTH * value / limits.saturation}" x2="${WIDTH * value / limits.saturation}" y1="${y}" y2="${y + height}" class="cw-mark"/>`
    const svg = `<rect x="0" y="${y}" width="${WIDTH}" height="${height}" fill="${['#ead9c0', '#dcc4a2', '#cbae88'][index]}"/><rect x="0" y="${y}" width="${WIDTH * share}" height="${height}" fill="#8fb9e8"/>${mark(limits.wilting)}${mark(limits.field)}<text x="8" y="${y + height / 2 + 4}" class="cw-soil">${range}</text><text x="${WIDTH - 8}" y="${y + height / 2 + 4}" text-anchor="end" class="cw-soil cw-value">${format(theta, 3)}</text>`
    y += height
    return svg
  }).join('')
  const marks = `<text x="${WIDTH * limits.wilting / limits.saturation}" y="${y + 12}" text-anchor="middle">${t('萎蔫点')}</text><text x="${WIDTH * limits.field / limits.saturation}" y="${y + 12}" text-anchor="middle">${t('田间持水量')}</text>`
  return `<svg class="cw-diagram" viewBox="0 0 ${WIDTH} ${y + 18}" role="img" aria-label="${escapeHtml(t('水量收支剖面'))}">${layers}<line x1="0" x2="${WIDTH}" y1="${ground}" y2="${ground}" class="cw-ground"/>${items.map((item) => arrow({ ...item, scale })).join('')}${marks}</svg>`
}

// 碳循环剖面：受光叶与阴影叶各一组（总光合向下、暗呼吸向上）；引擎没有的呼吸项用虚线框标“未模拟”。
function carbonDiagram(leaf) {
  const groups = [['受光叶', leaf.gppSunlit, leaf.netAssimilationSunlit, 90, COLOR.sunlit], ['阴影叶', leaf.gppShaded, leaf.netAssimilationShaded, 270, COLOR.shaded]]
  const scale = Math.max(1e-9, ...groups.map((item) => item[1]).filter(known))
  const ground = 172
  const leaves = groups.map(([label, gross, net, x, color]) => {
    const respiration = known(gross) && known(net) ? gross - net : null
    return `${arrow({ x: x - 36, from: 34, to: 92, value: gross, scale, color, label: '总光合', textY: 13 })}${arrow({ x: x + 36, from: 92, to: 34, value: respiration, scale, color: COLOR.respiration, label: '暗呼吸', textY: 13 })}<path d="M${x - 66} 112C${x - 40} 88 ${x + 40} 88 ${x + 66} 112C${x + 40} 136 ${x - 40} 136 ${x - 66} 112Z" fill="${color}" opacity=".16"/><text x="${x}" y="109" text-anchor="middle" class="cw-value">${format(net)}</text><text x="${x}" y="122" text-anchor="middle">${t(label)} ${t('净同化')}</text>`
  }).join('')
  // 茎在地上，根与土壤在地下。
  const missing = [['茎呼吸', 111, ground - 30, 138], ['根呼吸', 14, ground + 9, 158], ['土壤呼吸', 188, ground + 9, 158]]
  const boxes = missing.map(([label, x, y, width]) => `<rect x="${x}" y="${y}" width="${width}" height="24" rx="4" class="cw-missing"/><text x="${x + width / 2}" y="${y + 16}" text-anchor="middle">${t(label)} ${t('未模拟')}</text>`).join('')
  return `<svg class="cw-diagram" viewBox="0 0 ${WIDTH} ${ground + 44}" role="img" aria-label="${escapeHtml(t('叶片碳通量'))}"><rect x="0" y="${ground}" width="${WIDTH}" height="44" fill="#ead9c0" opacity=".5"/><line x1="0" x2="${WIDTH}" y1="${ground}" y2="${ground}" class="cw-ground"/>${leaves}${boxes}</svg>`
}

// ---------- 面板 ----------
// deps：$、api、field、inputUnit、switchRow、getState、commit（写回工程并刷新徽标）、rerender（重画检查器）、
//       openMaterial(index)、switchToVoxel()。
export function createCarbonWaterPanels(deps) {
  const { $, api, field, inputUnit, switchRow, getState, commit, rerender } = deps
  const ui = { tab: { water: '', carbon: '' }, scope: 'all', index: 0, leafMaterial: '', open: new Set() }
  const store = { key: '', data: null, error: '', loading: false, request: 0 }

  // 从当前工作台取得诊断目录，未设置时返回空串。
  const directory = () => getState().outputDir || ''
  // 联合工程代次和输出路径识别数据源，避免同目录重开后复用旧诊断。
  const sourceKey = () => `${getState().projectGeneration}|${directory()}`
  // 仅在碳循环或水循环面板可见时允许局部刷新。
  const isOpen = () => PANELS.includes(getState().panel)
  // 优先保留手选页签，首次进入按是否有对应诊断选择过程或设置。
  const tabOf = (panel) => ui.tab[panel] || (panel === 'water' ? (store.data?.hasWater ? 'process' : 'settings') : (store.data?.hasLeaf ? 'process' : 'settings'))

  // 按数据源缓存异步诊断，运行中尽量保留已有结果。
  function load(force = false) {
    const key = sourceKey()
    if (getState().running && store.data && store.key.startsWith(`${getState().projectGeneration}|`)) return
    if (!getState().inputPath || !directory() || (!force && (store.key === key))) return
    const request = ++store.request
    Object.assign(store, { key, loading: true, error: '', data: force && store.key === key ? store.data : null })
    api.carbonWater(directory()).then((data) => {
      if (request !== store.request) return
      Object.assign(store, { data, loading: false })
      ui.index = Math.min(ui.index, Math.max(0, data.nodes.length - 1))
      // 正在“设置”页时不重画，避免打断输入。
      if (isOpen() && ui.tab[getState().panel] !== 'settings') rerender()
    }).catch((error) => {
      if (request !== store.request) return
      Object.assign(store, { data: null, loading: false, error: error.message })
      if (isOpen()) rerender()
    })
  }
  // 清除缓存标识；面板可见时立即强制重读。
  function invalidate() {
    store.key = ''
    if (isOpen()) load(true)
  }

  // 生成当前循环面板的页签和选中态。
  const tabs = (panel) => `<div class="cw-tabs segmented" role="group" aria-label="${escapeHtml(t('面板内容'))}">${[['process', '过程'], ['settings', '设置']].map(([id, label]) => `<button type="button" data-cw-tab="${id}" class="${tabOf(panel) === id ? 'active' : ''}" aria-pressed="${tabOf(panel) === id}">${t(label)}</button>`).join('')}</div>`
  // 用本地化标题包装一组检查器内容。
  const group = (title, content) => `<div class="property-group"><h3>${t(title)}</h3>${content}</div>`
  // 按警告级别选择提示样式并翻译说明文字。
  const notice = (text, warning = false) => `<div class="notice${warning ? ' warning' : ''}">${t(text)}</div>`
  // 将格式化数值、可选单位和指标名组合为摘要卡片。
  const metric = (value, unit, label) => `<div class="metric"><strong>${value}${unit ? ` <span>${unit}</span>` : ''}</strong><small>${t(label)}</small></div>`

  // 显示诊断对应的运行信息，并提示无法读取的文件。
  function runBar() {
    const { data } = store
    const started = data?.run?.startedAt ? new Date(data.run.startedAt).toLocaleString(getLocale(), { hour12: false }) : ''
    const text = [started, `${data.nodes.length} ${t('个时刻')}`].filter(Boolean).join(getLocale() === 'zh-CN' ? '，' : ', ')
    return `<div class="cw-run"><span title="${escapeHtml(data.directory)}" data-i18n-ignore>${escapeHtml(text)}</span><button type="button" class="text-button" id="cwReload">${t('重新读取')}</button></div>${data.run?.status && data.run.status !== 'completed' ? notice('这次运行没有正常完成，下面只包含已写出的时刻。', true) : ''}${data.skipped ? notice('部分诊断文件无法读取，已跳过。', true) : ''}`
  }
  // 在全程汇总和单节点查看之间切换，单节点模式显示时刻选择器。
  function scopeBar(nodes, allLabel) {
    const single = ui.scope === 'node'
    return `<div class="cw-scope"><div class="segmented" role="group" aria-label="${escapeHtml(t('时间范围'))}"><button type="button" data-cw-scope="all" class="${single ? '' : 'active'}" aria-pressed="${!single}">${t(allLabel)}</button><button type="button" data-cw-scope="node" class="${single ? 'active' : ''}" aria-pressed="${single}">${t('单个时刻')}</button></div><output id="cwTime">${single ? timeLabel(nodes[ui.index]) : ''}</output></div><input class="range cw-slider" id="cwNode" type="range" min="0" max="${Math.max(0, nodes.length - 1)}" step="1" value="${ui.index}" aria-label="${escapeHtml(t('选择时刻'))}" ${single ? '' : 'hidden'}>`
  }
  // 按工程、运行和读取状态解释缺少诊断的原因，并提供重读入口。
  function emptyProcess(panel) {
    if (!getState().inputPath) return group('最近一次运行', notice('请先打开工程。'))
    if (store.loading) return group('最近一次运行', notice('正在读取运行结果…'))
    if (store.error) return group('最近一次运行', notice(store.error, true) + `<button type="button" class="button ghost cw-wide" id="cwReload">${t('重新读取')}</button>`)
    const text = panel === 'water'
      ? '还没有水量数据。在“设置”中启用土壤水平衡，用体元能量平衡（VoxelEB）运行后显示。'
      : '还没有碳通量数据。用体元能量平衡（VoxelEB）运行后显示。'
    return group('最近一次运行', notice(text) + `<button type="button" class="button ghost cw-wide" id="cwReload">${t('重新读取')}</button>`)
  }

  // ----- 水循环：过程 -----
  const waterNodes = () => (store.data?.nodes || []).filter((item) => item.water)
  // 仅保留带叶片诊断的节点，避免把缺测节点计入叶片统计。
  const leafNodes = () => (store.data?.nodes || []).filter((item) => item.leaf)
  // 从本次运行参数取得饱和、田间持水和萎蔫阈值。
  function waterLimits() {
    const settings = store.data?.soilWater || {}
    // 运行记录缺少有效阈值时回退到土壤水参数表的首项。
    const value = (key) => (known(settings[key]) ? settings[key] : SOIL_WATER_NUMBERS[key][0])
    return { thickness: Array.isArray(settings.thicknessM) && settings.thicknessM.length === 3 ? settings.thicknessM : SOIL_WATER_THICKNESS,
      saturation: value('saturation'), field: value('fieldCapacity'), wilting: value('wiltingPoint') }
  }
  // 单节点直接取诊断；全程累加通量并用首末边界确定蓄水状态。
  function waterView(nodes) {
    if (ui.scope === 'node') return nodes[ui.index].water
    const last = nodes.at(-1).water
    const first = nodes[0].water
    // 按指定水量字段沿时间轴累加，保留全缺测标记。
    const sum = (key) => total(nodes.map((item) => item.water[key]))
    return { ...last, ...Object.fromEntries(['rainMm', 'irrigationMm', 'condensationMm', 'transpirationMm', 'evaporationMm', 'pondEvaporationMm',
      'interceptionEvaporationMm', 'deepDrainageMm', 'boundaryOutflowMm', 'balanceResidualMm'].map((key) => [key, sum(key)])),
    storageBeforeMm: first.storageBeforeMm, canopyStorageBeforeMm: first.canopyStorageBeforeMm, pendingRunOnBeforeMm: first.pendingRunOnBeforeMm, pondBeforeMm: first.pondBeforeMm }
  }
  // 展示所选时段水量收支、蓄水变化和闭合误差。
  function waterDetail(nodes) {
    const water = waterView(nodes)
    const change = total([['storageAfterMm', 'storageBeforeMm'], ['canopyStorageAfterMm', 'canopyStorageBeforeMm'], ['pendingRunOnAfterMm', 'pendingRunOnBeforeMm'], ['pondAfterMm', 'pondBeforeMm']]
      .map(([after, before]) => (known(water[after]) && known(water[before]) ? water[after] - water[before] : null)))
    const stress = ui.scope === 'node' ? water.stress : average(nodes.map((item) => item.water.stress))
    return `${waterDiagram(water, waterLimits())}<div class="metric-grid cw-metrics">${metric(format(change), 'mm', '储水变化')}${metric(format(water.deepDrainageMm), 'mm', '深层渗漏')}${metric(format(water.boundaryOutflowMm), 'mm', '流出场景')}${metric(format(water.condensationMm), 'mm', '凝结')}${metric(format(stress), '', '水分胁迫系数')}${metric(known(water.balanceResidualMm) ? (Math.abs(water.balanceResidualMm) < 1e-6 ? '0' : water.balanceResidualMm.toExponential(1)) : '—', 'mm', '收支误差')}</div>`
  }
  // 组合逐时收支与分层含水量图表，缺少记录时转为状态提示。
  function waterProcess() {
    const nodes = waterNodes()
    if (!nodes.length) return emptyProcess('water')
    ui.index = Math.min(ui.index, nodes.length - 1)
    const selected = ui.scope === 'node' ? ui.index : -1
    // 保持节点顺序，从水量诊断抽取单个字段的序列。
    const pick = (key) => nodes.map((item) => item.water[key])
    const limits = waterLimits()
    const degraded = nodes.filter((item) => item.water.degraded).length
    const inputs = [...pick('rainMm'), ...pick('irrigationMm')].some((value) => value > 0)
    return `<div class="property-group">${runBar()}${scopeBar(nodes, '整段累计')}<div id="cwDetail">${waterDetail(nodes)}</div>${notice('场景平均水量，单位 mm。土层填充为时段末含水量占饱和含水量的比例，右侧数字为体积含水量（m³/m³）；胁迫系数 1 为不缺水。')}${degraded ? notice('部分时刻的水量求解已降级，数值仅供参考。', true) : ''}</div>
      ${inputs ? group('降雨与灌溉', chart({ nodes, stacked: true, height: 78, unit: 'mm', selected, series: [{ label: '降雨', color: COLOR.rain, values: pick('rainMm') }, { label: '灌溉', color: COLOR.irrigation, values: pick('irrigationMm') }] })) : ''}
      ${group('蒸散', chart({ nodes, stacked: true, unit: 'mm', selected, series: [{ label: '蒸腾', color: COLOR.transpiration, values: pick('transpirationMm') }, { label: '土壤蒸发', color: COLOR.soil, values: nodes.map(({ water }) => total([water.evaporationMm, water.pondEvaporationMm])) }, { label: '截留蒸发', color: COLOR.canopy, values: pick('interceptionEvaporationMm') }] }))}
      ${group('分层含水量', chart({ nodes, height: 128, unit: 'm³/m³', selected, limits: [{ label: '田间持水量', value: limits.field }, { label: '萎蔫点', value: limits.wilting }], series: ['表层', '中层', '深层'].map((label, layer) => ({ label, color: COLOR.layers[layer], values: nodes.map((item) => item.water.thetaEnd?.[layer] ?? null) })) }))}`
  }

  // ----- 碳循环：过程 -----
  function leafView(nodes) {
    if (ui.scope === 'node') return nodes[ui.index].leaf
    return Object.fromEntries(['gppSunlit', 'gppShaded', 'netAssimilationSunlit', 'netAssimilationShaded'].map((key) => [key, average(nodes.map((item) => item.leaf[key]))]))
  }
  // 把当前时段的叶片汇总交给碳循环示意图。
  function carbonDetail(nodes) { return carbonDiagram(leafView(nodes)) }
  // 分开展示按叶面积和地面面积计量的光合数据，并提示缺失项。
  function carbonProcess() {
    const nodes = leafNodes()
    if (!store.data?.hasLeaf) return emptyProcess('carbon')
    ui.index = Math.min(ui.index, nodes.length - 1)
    const selected = ui.scope === 'node' ? ui.index : -1
    // 提取叶片诊断的单项序列，不混入土壤水数据。
    const pick = (key) => nodes.map((item) => item.leaf[key])
    // 仅在同一节点的两个叶片量都有效时作差，否则保留缺口。
    const minus = (a, b) => nodes.map(({ leaf }) => (known(leaf[a]) && known(leaf[b]) ? leaf[a] - leaf[b] : null))
    const canopy = nodes.map((item) => item.water?.grossPhotosynthesis ?? null)
    const carbon = total(nodes.map(({ water }) => (known(water?.grossPhotosynthesis) && known(water?.stepSeconds) ? water.grossPhotosynthesis * water.stepSeconds * GRAMS_PER_MICROMOLE : null)))
    const leafUnit = 'µmol CO₂ m⁻² s⁻¹'
    return `<div class="property-group">${runBar()}${scopeBar(nodes, '整段平均')}<div id="cwDetail">${carbonDetail(nodes)}</div>${notice('叶片通量按叶面积计，单位 µmol CO₂ m⁻² s⁻¹，是各叶片体元的未加权平均，不是冠层总量。净同化 = 总光合 − 叶片暗呼吸。')}${notice('引擎不计算茎、根和土壤呼吸，因此不提供生态系统净交换（NEE）。', true)}</div>
      ${group('叶片总光合与净同化', chart({ nodes, height: 128, unit: leafUnit, selected, minimum: 0, series: [{ label: '受光叶总光合', color: COLOR.sunlit, values: pick('gppSunlit') }, { label: '受光叶净同化', color: COLOR.sunlit, dash: true, values: pick('netAssimilationSunlit') }, { label: '阴影叶总光合', color: COLOR.shaded, values: pick('gppShaded') }, { label: '阴影叶净同化', color: COLOR.shaded, dash: true, values: pick('netAssimilationShaded') }] }))}
      ${group('叶片暗呼吸', chart({ nodes, height: 92, unit: leafUnit, selected, series: [{ label: '受光叶', color: COLOR.respiration, values: minus('gppSunlit', 'netAssimilationSunlit') }, { label: '阴影叶', color: '#7a4a35', values: minus('gppShaded', 'netAssimilationShaded') }] }))}
      ${group('冠层总光合', canopy.some(known) ? `<div class="metric-grid cw-metrics">${metric(format(average(canopy)), leafUnit, '整段平均')}${metric(format(carbon), 'g C m⁻²', '整段累计')}</div>${chart({ nodes, height: 104, unit: leafUnit, selected, series: [{ label: '冠层总光合', color: COLOR.sunlit, values: canopy }] })}${notice('冠层总光合按地面面积计，已乘叶面积密度求和。')}` : notice('按地面面积的冠层总光合只在启用土壤水平衡的运行中输出，可在“水循环”中启用。'))}`
  }

  // ----- 设置 -----
  // 从土壤水参数表读取输入上下限并绑定字段键。
  function numberField(settings, key, label, unit, { step = 'any', fallback = SOIL_WATER_NUMBERS[key][0] } = {}) {
    const [, low, high] = SOIL_WATER_NUMBERS[key]
    return field(label, inputUnit(`cw_${key}`, settings[key] ?? '', unit, `type="number" min="${low}" max="${high}" step="${step}" placeholder="${fallback}" data-cw-number="${key}"`))
  }
  // 当前方法未设置时用推荐值生成下拉选项。
  const methodField = (settings, key, label) => field(label, `<select class="select" data-cw-method="${key}" aria-label="${escapeHtml(t(label))}">${methodOptionsHtml(key, settings[key] ?? methodDefault(key))}</select>`)
  // 为水循环参数组生成可折叠的设置区。
  const section = (id, title, content) => `<details class="property-group cw-section" data-cw-section="${id}" ${ui.open.has(id) ? 'open' : ''}><summary>${t(title)}</summary>${content}</details>`
  // 将三层参数按层号排列，共用一个单位标识。
  const triple = (label, key, values, unit, attrs) => `<div class="cw-triple"><span>${t(label)}</span>${values.map((value, i) => `<input class="input" type="number" value="${value}" ${attrs} data-cw-triple="${key}" data-layer="${i}" aria-label="${escapeHtml(`${t(label)} ${i + 1}`)}">`).join('')}<em>${unit}</em></div>`

  // 依求解器和已选水文过程组织可配置的土壤水字段。
  function waterSettings(c) {
    const mode = getState().mode
    const settings = c.scene.soilWater
    const enabled = Boolean(settings) && settings.enabled !== false
    const only = mode === 'eVoxelEB' ? '' : `${notice('土壤水平衡只用于体元能量平衡（VoxelEB），当前模式不计算。')}<button type="button" class="button ghost cw-wide" id="cwVoxel">${t('切换到体元能量平衡')}</button>`
    const main = group('土壤水平衡', `${only}${switchRow('计算土壤水平衡', 'cwWaterSwitch', enabled, !getState().inputPath)}${enabled ? '' : notice('关闭时土壤含水量固定为材质中的 SMC。启用后逐列计算三层土壤水，并影响蒸发、蒸腾和光合。')}<div id="cwProblems">${problemsHtml(c)}</div>`)
    if (!enabled) return main
    // 读取当前水文方法，缺失时采用共享定义中的推荐项。
    const value = (key) => settings[key] ?? methodDefault(key)
    const initial = settings.initialTheta
    const { smc, saturation } = backgroundSoilState(c)
    const ks = settings.infiltrationMmDay ?? SOIL_WATER_NUMBERS.infiltrationMmDay[0]
    const start = Number(c.meteo.start) || 0
    const end = Math.max(start + 1, Number(c.meteo.end) || 0) - 1
    const rows = (settings.inputs || []).map((row, i) => `<tr><td><input class="input" type="number" min="0" step="1" value="${row.node}" data-cw-input="node" data-row="${i}" aria-label="${escapeHtml(t('节点'))}"></td><td><input class="input" type="number" min="0" step="any" value="${row.rainMm || 0}" data-cw-input="rainMm" data-row="${i}" aria-label="${escapeHtml(t('降雨'))}"></td><td><input class="input" type="number" min="0" step="any" value="${row.irrigationMm || 0}" data-cw-input="irrigationMm" data-row="${i}" aria-label="${escapeHtml(t('灌溉'))}"></td><td><button type="button" class="text-button" data-cw-remove="${i}">${t('删除')}</button></td></tr>`).join('')
    const outside = (settings.inputs || []).some((row) => row.node < start || row.node > end)
    return `${main}
      ${group('降雨与灌溉', `${rows ? `<table class="cw-inputs"><thead><tr><th>${t('节点')}</th><th>${t('降雨')} mm</th><th>${t('灌溉')} mm</th><th></th></tr></thead><tbody>${rows}</tbody></table>` : ''}<button type="button" class="button ghost cw-wide" id="cwAddInput">${t('添加一次降雨或灌溉')}</button>${outside ? notice('有的节点不在本次模拟的时间范围内，不会生效。', true) : ''}<div class="notice">${t('节点号与气象文件的行号一致，从 0 开始；当前模拟节点')} ${start}–${end}</div>`)}
      ${group('分层土壤', `<div class="cw-triple cw-triple-head"><span></span><b>${t('表层')}</b><b>${t('中层')}</b><b>${t('深层')}</b><em></em></div>${triple('厚度', 'thicknessM', settings.thicknessM || SOIL_WATER_THICKNESS, 'm', 'min="0.001" step="any"')}${initial ? triple('初始含水量', 'initialTheta', initial, 'm³/m³', 'min="0" max="1" step="0.01"') : ''}${field('初始含水量来源', `<select class="select" id="cwInitial"><option value="material" ${initial ? '' : 'selected'}>${t('土壤材质 SMC')}</option><option value="layers" ${initial ? 'selected' : ''}>${t('逐层填写')}</option></select>`)}${initial ? '' : `<div class="notice">${t('背景土壤的 SMC 为')} ${format(smc, 2)} m³/m³</div>`}${numberField(settings, 'rootDepthM', '根系深度', 'm')}`)}
      ${group('持水特性', `${numberField(settings, 'saturation', '饱和含水量', 'm³/m³', { step: 0.01, fallback: saturation })}${numberField(settings, 'fieldCapacity', '田间持水量', 'm³/m³', { step: 0.01 })}${numberField(settings, 'wiltingPoint', '萎蔫点', 'm³/m³', { step: 0.01 })}`)}
      ${section('flow', '入渗与下渗', `${methodField(settings, 'infiltration', '入渗')}${value('infiltration') === 'constant' ? numberField(settings, 'infiltrationMmDay', '入渗上限', 'mm/d') : numberField(settings, 'wettingFrontSuctionMm', '湿润锋吸力', 'mm')}${methodField(settings, 'percolation', '层间下渗')}${value('percolation') === 'capped' ? numberField(settings, 'drainageMmDay', '下渗上限', 'mm/d') : numberField(settings, 'campbellB', 'Campbell b', '')}${value('infiltration') === 'green-ampt' || value('percolation') === 'campbell' ? numberField(settings, 'saturatedConductivityMmDay', '饱和导水率', 'mm/d', { fallback: ks }) : ''}`)}
      ${section('surface', '地表径流与积水', `${methodField(settings, 'lateralFlow', '侧向汇流')}${methodField(settings, 'ponding', '地表积水')}${value('ponding') === 'fill-spill' ? `${methodField(settings, 'boundary', '场景边界')}${numberField(settings, 'depressionStorageMm', '微地形蓄水', 'mm')}` : ''}${value('lateralFlow') === 'routing' && value('ponding') === 'fill-spill' ? numberField(settings, 'manningN', '糙率 Manning n', '') : ''}${isHiddenMethod('overlandFlow', settings.overlandFlow) ? methodField(settings, 'overlandFlow', '地表漫流') : ''}${c.scene.terrain ? notice('有地形时需用 GPU 计算；原生 CPU 只支持平地。') : ''}`)}
      ${section('canopy', '冠层截留与水分胁迫', `${methodField(settings, 'interception', '冠层截留')}${value('interception') === 'bucket' ? `${numberField(settings, 'interceptionPerLai', '单位叶面积截留', 'mm')}${methodField(settings, 'wetCanopy', '湿叶蒸发')}${switchRow('灌溉经过冠层（喷灌）', 'cwAboveCanopy', settings.irrigationAboveCanopy === true)}` : ''}${numberField(settings, 'stressCriticalWetness', '开始胁迫的湿润度', '0–1', { step: 0.05 })}${numberField(settings, 'stressWiltingWetness', '完全胁迫的湿润度', '0–1', { step: 0.05 })}${isHiddenMethod('soilSpectrum', settings.soilSpectrum) ? methodField(settings, 'soilSpectrum', '土壤光谱') : ''}`)}`
  }
  // 将跨字段约束错误及退回固定含水量的后果显示给用户。
  function problemsHtml(c) {
    const problems = soilWaterProblems(c.scene.soilWater, backgroundSoilState(c).saturation)
    return problems.length ? `<div class="notice warning">${problems.map((text) => t(text)).join('<br>')}<br>${t('修正前引擎会改用固定含水量，不计算水量平衡。')}</div>` : ''
  }

  // 优先列出场景正在使用的叶材质，没有引用时列出全部叶材质。
  function leafMaterials(c) {
    const used = new Set((c.objects?.items || []).flatMap((item) => [item.materialName, ...(item.meshes || []).map((mesh) => mesh.materialName)]))
    const leaves = (c.materials || []).filter((item) => item.type === 'Vegetation' && !item.energyModel)
    const inScene = leaves.filter((item) => used.has(item.name))
    return { list: inScene.length ? inScene : leaves, inScene: inScene.length > 0 }
  }
  // 按面板记忆的名称选择叶材质，失效后回到候选首项。
  const leafMaterial = (c) => { const { list } = leafMaterials(c); return list.find((item) => item.name === ui.leafMaterial) || list[0] }
  const LEAF_NUMBERS = [['Vcmax', '最大羧化速率 Vcmax25', 'µmol m⁻² s⁻¹', 0, 500], ['Rdparam', '暗呼吸系数 Rd/Vcmax', '', 0, 1], ['m', '气孔斜率 m', '', 0, 100], ['BallBerry', '最小气孔导度 g0', 'mol m⁻² s⁻¹', 0, 5]]
  // 按求解模式和叶材质生成光合参数，并说明与土壤水分的耦合条件。
  function carbonSettings(c) {
    const mode = getState().mode
    const energy = mode === 'eVoxelEB' || mode === 'eFacetEB'
    const only = mode === 'eVoxelEB' ? '' : energy
      ? notice('面元能量平衡（FacetEB）用这些参数计算气孔与蒸腾，但不输出碳通量；要看碳通量请用 VoxelEB。')
      : `${notice('光合只在能量平衡模式中计算，当前模式不使用这些参数。')}<button type="button" class="button ghost cw-wide" id="cwVoxel">${t('切换到体元能量平衡')}</button>`
    const { list, inScene } = leafMaterials(c)
    const material = leafMaterial(c)
    const params = material?.params || {}
    const leaf = material
      ? `${field('叶片材质', `<select class="select" id="cwLeaf">${list.map((item) => `<option value="${escapeHtml(item.name)}" ${item === material ? 'selected' : ''}>${escapeHtml(item.label || item.name)}</option>`).join('')}</select>`)}${field('光合途径', `<select class="select" id="cwLeafType"><option value="3" ${Number(params.Type) === 4 ? '' : 'selected'}>C3</option><option value="4" ${Number(params.Type) === 4 ? 'selected' : ''}>C4</option></select>`)}${LEAF_NUMBERS.map(([key, label, unit, low, high]) => field(label, inputUnit(`cwLeaf_${key}`, params[key] ?? '', unit, `type="number" min="${low}" max="${high}" step="any" data-cw-leaf="${key}"`))).join('')}<button type="button" class="button ghost cw-wide" id="cwLeafAll">${t('编辑全部叶片参数')}</button>${inScene ? '' : notice('场景对象没有使用叶片材质，这些参数不会影响本次计算。', true)}`
      : notice('材质库中没有叶片材质。')
    return `${only ? `<div class="property-group">${only}</div>` : ''}
      ${group('光合模型', `${field('光合模型', `<select class="select" id="photosynthesisModel">${methodOptionsHtml('photosynthesisModel', c.control.photosynthesisModel ?? methodDefault('photosynthesisModel'), {}, PHOTOSYNTHESIS_CHOICES.scene)}</select>`)}${field('大气 CO₂ 浓度', inputUnit('meteoCa', c.meteo.Ca ?? SCENE_FALLBACKS.co2, 'ppm', 'type="number" min="100" max="2000" step="1"'))}${notice('光合模型：Collatz 对应 SCOPE biochemical，MD12 对应 SCOPE biochemical_MD12（Farquhar 型）。')}`)}
      ${group('叶片光合参数', leaf)}
      ${group('与水循环的关系', notice(c.scene.soilWater && c.scene.soilWater.enabled !== false && mode === 'eVoxelEB' ? (c.control.leafStressTarget === 'vcmax' ? '土壤水平衡已启用：缺水时降低 Vcmax。' : '土壤水平衡已启用：缺水时同时降低 Vcmax 和最小气孔导度。') : '土壤水平衡未启用：光合不随土壤变干而下降，可在“水循环”中启用。'))}`
  }

  // 触发诊断读取，按面板类型与页签选择过程或设置内容。
  function html(panel, c) {
    load()
    const settings = tabOf(panel) === 'settings'
    const content = panel === 'water' ? (settings ? waterSettings(c) : waterProcess()) : (settings ? carbonSettings(c) : carbonProcess())
    return `<div class="cw-panel">${tabs(panel)}${content}</div>`
  }

  // ----- 事件 -----
  // 换时刻只重画剖面和游标，不重画整个检查器，拖动滑块时不丢焦点。
  function updateNode(root, nodes, detail) {
    $('#cwDetail').innerHTML = detail(nodes)
    $('#cwTime').textContent = timeLabel(nodes[ui.index])
    $('#cwNode').value = String(ui.index)
    const step = (WIDTH - LEFT - RIGHT) / Math.max(1, nodes.length)
    root.querySelectorAll('.cw-cursor').forEach((line) => line.setAttribute('transform', `translate(${LEFT + step * (ui.index + 0.5)} 0)`))
  }
  // 绑定诊断重读、时段选择和图表拖动定位。
  function bindProcess(panel, root) {
    $('#cwReload')?.addEventListener('click', () => { load(true); rerender() })
    if (!$('#cwNode')) return
    const nodes = panel === 'water' ? waterNodes() : leafNodes()
    const detail = panel === 'water' ? waterDetail : carbonDetail
    root.querySelectorAll('[data-cw-scope]').forEach((button) => button.addEventListener('click', () => { ui.scope = button.dataset.cwScope; rerender() }))
    $('#cwNode').addEventListener('input', (event) => { ui.index = Number(event.target.value); updateNode(root, nodes, detail) })
    root.querySelectorAll('[data-cw-chart]').forEach((svg) => {
      // 把指针在图表中的水平位置换算为节点索引并刷新详情。
      const choose = (event) => {
        const box = svg.getBoundingClientRect()
        const x = (event.clientX - box.left) / box.width * WIDTH
        const index = Math.max(0, Math.min(nodes.length - 1, Math.floor((x - LEFT) / (WIDTH - LEFT - RIGHT) * nodes.length)))
        if (ui.scope !== 'node') { ui.scope = 'node'; ui.index = index; rerender() } else if (index !== ui.index) { ui.index = index; updateNode(root, nodes, detail) }
      }
      svg.addEventListener('pointerdown', choose)
      svg.addEventListener('pointermove', (event) => { if (event.buttons === 1) choose(event) })
    })
  }
  // 数值输入：留空 = 删除该键（用占位符里的缺省）；超范围夹到边界；无效恢复原值。
  function readNumber(input) {
    if (input.value.trim() === '') return input.validity.badInput ? null : undefined
    const value = Number(input.value)
    if (!Number.isFinite(value)) return null
    const low = input.min === '' ? -Infinity : Number(input.min)
    const high = input.max === '' ? Infinity : Number(input.max)
    return Math.max(low, Math.min(high, value))
  }
  // 将水文开关、参数及逐节点输入的编辑操作写回工程。
  function bindWater(c, root) {
    const settings = c.scene.soilWater
    // 提交修改；结构变化时重绘面板，否则只刷新参数校验提示。
    const save = (again = false) => {
      commit()
      if (again) rerender()
      else if ($('#cwProblems')) $('#cwProblems').innerHTML = problemsHtml(c)
    }
    $('#cwWaterSwitch')?.addEventListener('click', () => {
      if (settings) settings.enabled = settings.enabled === false
      // 留空时跟随背景材质，避免首次启用后固化为独立覆盖值。
      else c.scene.soilWater = { enabled: true }
      save(true)
    })
    if (!settings) return
    root.querySelectorAll('[data-cw-number]').forEach((input) => input.addEventListener('change', () => {
      const key = input.dataset.cwNumber
      const value = readNumber(input)
      if (value === null) { input.value = settings[key] ?? ''; return }
      if (value === undefined) delete settings[key]
      else { settings[key] = value; input.value = String(value) }
      save()
    }))
    root.querySelectorAll('[data-cw-method]').forEach((select) => select.addEventListener('change', () => { settings[select.dataset.cwMethod] = methodFromOption(select.dataset.cwMethod, select.value); save(true) }))
    root.querySelectorAll('[data-cw-triple]').forEach((input) => input.addEventListener('change', () => {
      const key = input.dataset.cwTriple
      const layer = Number(input.dataset.layer)
      const values = [...(settings[key] || SOIL_WATER_THICKNESS)]
      const value = readNumber(input)
      if (!known(value)) { input.value = String(values[layer]); return }
      values[layer] = value
      settings[key] = values
      input.value = String(value)
      save()
    }))
    $('#cwInitial')?.addEventListener('change', (event) => {
      const { smc } = backgroundSoilState(c)
      if (event.target.value === 'layers') settings.initialTheta = [smc, smc, smc]
      else delete settings.initialTheta
      save(true)
    })
    $('#cwAboveCanopy')?.addEventListener('click', () => { settings.irrigationAboveCanopy = settings.irrigationAboveCanopy !== true; save(true) })
    $('#cwAddInput')?.addEventListener('click', () => {
      const rows = settings.inputs || (settings.inputs = [])
      const start = Number(c.meteo.start) || 0
      rows.push({ node: rows.length ? Math.max(...rows.map((row) => row.node)) + 1 : start, rainMm: 0, irrigationMm: 0 })
      save(true)
      root.ownerDocument.querySelector(`[data-cw-input="node"][data-row="${rows.length - 1}"]`)?.focus()
    })
    root.querySelectorAll('[data-cw-input]').forEach((input) => input.addEventListener('change', () => {
      const row = settings.inputs[Number(input.dataset.row)]
      const key = input.dataset.cwInput
      const value = readNumber(input)
      const next = known(value) ? (key === 'node' ? Math.round(value) : value) : row[key]
      // 引擎对同一节点只取最后一行，这里直接不允许重复。
      row[key] = key === 'node' && settings.inputs.some((item) => item !== row && item.node === next) ? row.node : next
      input.value = String(row[key])
      save(key === 'node')
    }))
    root.querySelectorAll('[data-cw-remove]').forEach((button) => button.addEventListener('click', () => { settings.inputs.splice(Number(button.dataset.cwRemove), 1); save(true) }))
  }
  // 绑定大气二氧化碳、光合模型及当前叶材质的编辑操作。
  function bindCarbon(c, root) {
    $('#meteoCa')?.addEventListener('change', (event) => {
      const value = readNumber(event.target)
      if (known(value)) { c.meteo.Ca = value; commit() }
      event.target.value = String(c.meteo.Ca ?? SCENE_FALLBACKS.co2)
    })
    $('#cwLeaf')?.addEventListener('change', (event) => { ui.leafMaterial = event.target.value; rerender() })
    const material = leafMaterial(c)
    if (!material) return
    const params = material.params || (material.params = {})
    $('#cwLeafType')?.addEventListener('change', (event) => { params.Type = Number(event.target.value); commit() })
    root.querySelectorAll('[data-cw-leaf]').forEach((input) => input.addEventListener('change', () => {
      const value = readNumber(input)
      if (known(value)) { params[input.dataset.cwLeaf] = value; commit() }
      input.value = String(params[input.dataset.cwLeaf] ?? '')
    }))
    $('#cwLeafAll')?.addEventListener('click', () => deps.openMaterial(c.materials.indexOf(material)))
  }
  // 面板挂载后按页签连接相应事件，未挂载时不操作DOM。
  function bind(panel, c) {
    const root = $('.cw-panel')
    if (!root) return
    root.querySelectorAll('[data-cw-tab]').forEach((button) => button.addEventListener('click', () => { ui.tab[panel] = button.dataset.cwTab; rerender() }))
    root.querySelectorAll('[data-cw-section]').forEach((item) => item.addEventListener('toggle', () => { ui.open[item.open ? 'add' : 'delete'](item.dataset.cwSection) }))
    $('#cwVoxel')?.addEventListener('click', () => deps.switchToVoxel())
    if (tabOf(panel) === 'process') bindProcess(panel, root)
    else if (panel === 'water') bindWater(c, root)
    else bindCarbon(c, root)
  }

  // 左侧导航徽标。
  function badges(c, mode) {
    return {
      water: t(mode !== 'eVoxelEB' ? '仅 VoxelEB' : c.scene.soilWater && c.scene.soilWater.enabled !== false ? '已启用' : '关闭'),
      carbon: mode === 'eVoxelEB' || mode === 'eFacetEB' ? (c.control.photosynthesisModel === 'md12' ? 'MD12' : 'Collatz') : t('需能量平衡')
    }
  }
  return { html, bind, badges, invalidate, /* 判断检查器是否由碳水模块接管。 */ isCyclePanel: (panel) => PANELS.includes(panel) }
}
