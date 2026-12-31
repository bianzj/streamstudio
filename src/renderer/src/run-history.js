// 三维和影像工作台共用的运行历史对话框：按工程隔离异步响应，只配对观测定义一致的产品。
import { post } from './http.js'
import { solverLabel } from './engine-protocol.generated.js'
import { convergencePercent } from './energy-convergence.js'

const LEGACY_PIXEL_SHORTHAND = { rt: 'PixelRT', eb: 'PixelEB' }
const STATUS_LABELS = {
  preparing: '正在准备', queued: '排队中', running: '运行中', completed: '已完成',
  non_converged: '有未收敛单元', convergence_aborted: '超过阈值中止',
  audit_mismatch: '能量审计不一致', failed: '失败', stopped: '已停止'
}
const CONFIG_LABELS = {
  projection: '投影方式', imageWidth: '影像宽度', imageHeight: '影像高度',
  bands: '波段', nodeStart: '起始气象节点', nodeEnd: '结束气象节点',
  samples: '采样数', threads: 'CPU 线程数', leafVcmax: '叶片 Vcmax',
  overpass: '过境 UTC', view: '观测角', region: '计算范围',
  opticalBands: '光学波段', thermalBands: '热红外波段', soilResistance: '土壤表面阻力'
}
// 兼容历史像元简写rt和eb，其余模式交给协议标签表。
const solverName = (mode) => LEGACY_PIXEL_SHORTHAND[String(mode).toLowerCase()] || solverLabel(mode)
// 翻译已知任务状态，未知非空状态原样显示。
const statusLabel = (status) => STATUS_LABELS[status] || status || '未知'

// 只有工作区、非空工程路径和输出根目录都相同才允许复用历史。
export function sameRunHistoryProject(first, second) {
  return Boolean(first?.projectPath && second?.projectPath
    && first.workspace === second.workspace && first.projectPath === second.projectPath
    && first.outputRoot === second.outputRoot)
}

// 不同运行目录、同一模式下按产品键、单位、观测键和有序波段匹配不同文件。
export function comparableRunProducts(first, second) {
  if (!first?.outputDir || !second?.outputDir || first.outputDir === second.outputDir || first.mode !== second.mode) return []
  return (first.products || []).flatMap((product) => {
    if (!product.filePath || !product.key || !product.unit || !product.observationKey || !product.bands?.length) return []
    const match = (second.products || []).find((candidate) => candidate.filePath && candidate.filePath !== product.filePath
      && product.key === candidate.key && product.unit === candidate.unit && product.observationKey === candidate.observationKey
      && product.bands.length === candidate.bands?.length && product.bands.every((band, index) => band === candidate.bands[index]))
    return match ? [{ first: product, second: match }] : []
  })
}

// 按页面语言显示有效时间，无日期或解析失败时显示破折号。
function timeLabel(date) {
  const value = new Date(date)
  return date && Number.isFinite(value.valueOf()) ? value.toLocaleString(document.documentElement.lang || 'zh-CN') : '—'
}

// 兼容新旧执行记录，优先显示实际设备或后端信息。
function executionLabel(run) {
  const execution = run.execution
  return (typeof execution === 'string' ? execution : execution?.device || execution?.backend)
    || run.computeBackend || run.backend || run.device || '—'
}

const CONVERGENCE_LABELS = { passed: '已收敛', warning: '有未收敛单元', aborted: '超过阈值中止' }
// 三维节点的时间是年积日小数（214.3889），换算成“DOY 214 09:20”；其他格式原样显示。
function nodeTimeLabel(time) {
  const day = Number(time)
  if (time == null || time === '' || !Number.isFinite(day) || day < 1 || day >= 367) return time ? String(time) : ''
  const minutes = Math.round(day * 1440)
  const pad = (value) => String(value).padStart(2, '0')
  return `DOY ${Math.floor(minutes / 1440)} ${pad(Math.floor(minutes / 60) % 24)}:${pad(minutes % 60)}`
}

// 收敛结论后面附未收敛比例最高的时刻及其单元数；节点按比例判定，所以“已收敛”仍可能有少量未收敛单元。
function convergenceLabel(run) {
  const value = run.convergence
  const detail = run.convergenceDetail
  if (detail?.totalUnits > 0 && Number.isFinite(detail.failedUnits)) {
    const status = CONVERGENCE_LABELS[value] || ''
    if (!detail.failedUnits) return status || '已收敛'
    const when = nodeTimeLabel(detail.time) || (Number.isInteger(detail.nodeIndex) ? `#${detail.nodeIndex + 1}` : '')
    return [status, `未收敛单元最多 ${detail.failedUnits.toLocaleString()} / ${detail.totalUnits.toLocaleString()}（${convergencePercent(detail.failedUnits / detail.totalUnits)}）`,
      when && `出现在 ${when}`].filter(Boolean).join(' · ')
  }
  if (typeof value === 'string') return CONVERGENCE_LABELS[value] || value
  if (value?.totalUnits > 0 && Number.isFinite(value.failedUnits)) {
    return `${value.failedUnits.toLocaleString()} / ${value.totalUnits.toLocaleString()}`
  }
  return '—'
}

// 将一组名称和值作为定义列表条目插入，路径等可用等宽字体。
function addDetail(list, name, value, monospace = false) {
  const label = document.createElement('dt')
  label.textContent = name
  const text = document.createElement('dd')
  text.textContent = value || '—'
  if (monospace) text.className = 'run-history-mono'
  list.append(label, text)
}

// 创建可重复打开的历史对话框，管理运行选择、产品配对和差值请求。
export function createRunHistory({ context, openRun }) {
  const dialog = document.createElement('dialog')
  dialog.className = 'project-dialog run-history-dialog'
  dialog.setAttribute('aria-labelledby', 'runHistoryTitle')
  dialog.innerHTML = `
    <header>
      <div><h2 id="runHistoryTitle">运行历史</h2><p data-history-project></p></div>
      <form method="dialog"><button class="button ghost" autofocus>关闭</button></form>
    </header>
    <div class="run-history-body">
      <p data-history-status role="status"></p>
      <div class="run-history-pair" data-history-pair hidden>
        <section>
          <label>基准运行 A<select class="select" data-history-a></select></label>
          <dl data-history-details-a></dl>
          <button class="button ghost" type="button" data-history-open-a>打开 A 的结果</button>
        </section>
        <section>
          <label>对照运行 B<select class="select" data-history-b></select></label>
          <dl data-history-details-b></dl>
          <button class="button ghost" type="button" data-history-open-b>打开 B 的结果</button>
        </section>
      </div>
      <section class="run-history-compare" data-history-compare hidden>
        <h3>配置与结果对比</h3>
        <p data-history-changes></p>
        <ul class="run-history-config-changes" data-history-config hidden></ul>
        <div class="run-history-compare-options" data-history-options hidden>
          <label>共同产品<select class="select" data-history-product></select></label>
          <label>波段<select class="select" data-history-band></select></label>
          <button class="button primary" type="button" data-history-compute>计算差值 B − A</button>
        </div>
        <p data-history-comparison role="status"></p>
        <dl class="run-history-statistics" data-history-statistics></dl>
        <figure data-history-map hidden>
          <canvas data-history-difference aria-label="差值图"></canvas>
          <figcaption>蓝色表示 B 小于 A，红色表示 B 大于 A。</figcaption>
        </figure>
      </section>
    </div>
    <footer><button class="button ghost" type="button" data-history-refresh>刷新</button></footer>`
  document.body.append(dialog)
  // 按数据属性定位当前对话框中的控件。
  const find = (key) => dialog.querySelector(`[data-history-${key}]`)
  const selects = [find('a'), find('b')]
  const openButtons = [find('open-a'), find('open-b')]
  const configurationChange = find('changes')
  const configurationFields = find('config')
  const productSelect = find('product')
  const bandSelect = find('band')
  const computation = find('compute')
  const comparisonMessage = find('comparison')
  const statistics = find('statistics')
  const difference = find('difference')
  const differenceMap = find('map')
  let requestId = 0
  let productRequestId = 0
  let comparisonId = 0
  let activeContext = null
  let runs = []
  let pairs = []

  // 通过选项索引取得运行记录，未选择时返回null而不是首条。
  const selected = (index) => selects[index].value === '' ? null : runs[Number(selects[index].value)]
  // 检查对话框、请求代次和工程上下文，避免迟到的响应覆盖新内容。
  const current = (id) => dialog.open && id === requestId && sameRunHistoryProject(activeContext, context())

  // 使在途对比失效并清除旧图表，按波段可用性更新计算按钮。
  function clearComparison() {
    comparisonId += 1
    computation.disabled = !bandSelect.options.length
    comparisonMessage.textContent = ''
    statistics.replaceChildren()
    differenceMap.hidden = true
  }

  // 按当前产品对重建波段列表，清空上一波段的差值。
  function selectBands() {
    bandSelect.replaceChildren(...(pairs[Number(productSelect.value)]?.first.bands ?? []).map((band, index) => new Option(band, index)))
    clearComparison()
  }

  // 加载候选运行的产品，按请求代次丢弃过期的配对结果。
  async function refreshProducts(a, b) {
    const id = ++productRequestId
    const historyId = requestId
    pairs = []
    productSelect.replaceChildren()
    find('options').hidden = true
    selectBands()
    if (!a || !b || a.outputDir === b.outputDir) return
    if (a.mode !== b.mode) {
      comparisonMessage.textContent = '求解器不同，可核对配置和质量记录。'
      return
    }
    comparisonMessage.textContent = '正在核对共同产品…'
    try {
      const [left, right] = await Promise.all([a, b].map((run) => post('/api/project/run-products', {
        ...activeContext, outputDir: run.outputDir
      })))
      if (!current(historyId) || id !== productRequestId) return
      pairs = comparableRunProducts({ ...a, products: left.products }, { ...b, products: right.products })
      productSelect.replaceChildren(...pairs.map(({ first }, index) => new Option(`${first.label || first.key} · ${first.unit}`, index)))
      find('options').hidden = !pairs.length
      selectBands()
      if (!pairs.length) comparisonMessage.textContent = '未找到单位、波段和观测条件均可核对的共同产品。'
    } catch (error) {
      if (current(historyId) && id === productRequestId) comparisonMessage.textContent = error.message
    }
  }

  // 刷新两侧选择器、运行详情和可配对的输出产品。
  function render() {
    for (let index = 0; index < selects.length; index += 1) {
      const run = selected(index)
      const list = find(index === 0 ? 'details-a' : 'details-b')
      list.replaceChildren()
      openButtons[index].disabled = !run || ['running', 'queued', 'preparing'].includes(run.status)
      if (!run) continue
      addDetail(list, '求解器', solverName(run.mode))
      addDetail(list, '状态', statusLabel(run.status))
      addDetail(list, '开始时间', timeLabel(run.startedAt))
      addDetail(list, '设备', executionLabel(run))
      addDetail(list, '收敛质量', convergenceLabel(run))
      addDetail(list, '工程内容 SHA-256', run.projectHash || '—', true)
      addDetail(list, '运行配置 SHA-256', run.configHash || '—', true)
      addDetail(list, '引擎', run.engine?.path || run.engine || '—', true)
      addDetail(list, '输出目录', run.outputDir, true)
    }
    const [a, b] = [selected(0), selected(1)]
    find('compare').hidden = !a || !b || a.outputDir === b.outputDir
    if (a?.projectHash && b?.projectHash) configurationChange.textContent = a.projectHash === b.projectHash
      ? '两次运行的工程文件内容一致。' : '两次运行的工程文件内容不同。'
    else configurationChange.textContent = '部分旧记录缺少工程指纹。'
    configurationFields.replaceChildren()
    if (a?.config && b?.config) {
      for (const key of Object.keys(a.config)) {
        if (!(key in b.config)) continue
        const [before, after] = [a.config[key], b.config[key]].map((value) =>
          value == null ? '—' : typeof value === 'string' ? value : JSON.stringify(value))
        if (before === after) continue
        const row = document.createElement('li')
        const label = document.createElement('strong')
        label.textContent = CONFIG_LABELS[key] || key
        row.append(label, `  ${before} → ${after}`)
        configurationFields.append(row)
      }
    }
    configurationFields.hidden = !configurationFields.childElementCount
    void refreshProducts(a, b)
  }

  // 快照当前工程，异步读取该工程的运行历史并刷新界面。
  async function refresh() {
    const snapshot = context()
    const id = ++requestId
    comparisonId += 1
    activeContext = snapshot
    const status = find('status')
    find('pair').hidden = true
    find('compare').hidden = true
    const projectPath = snapshot?.projectPath
    find('project').textContent = projectPath || ''
    if (!projectPath) {
      status.textContent = '请先打开或保存当前工程。'
      return
    }
    status.textContent = '正在读取运行记录…'
    try {
      const response = await post('/api/project/runs', snapshot)
      if (!current(id)) return
      runs = response.runs
      const choices = runs.map((run) => `${timeLabel(run.startedAt)} · ${solverName(run.mode)} · ${statusLabel(run.status)}`)
      for (const select of selects) select.replaceChildren(new Option('请选择运行', ''),
        ...choices.map((choice, index) => new Option(choice, index)))
      selects[0].value = runs.length > 1 ? '1' : runs.length ? '0' : ''
      selects[1].value = runs.length > 1 ? '0' : ''
      find('pair').hidden = !runs.length
      status.textContent = runs.length ? '' : '当前工程暂无可归属的运行记录。'
      render()
    } catch (error) {
      if (current(id)) status.textContent = error.message
    }
  }

  selects.forEach((select) => select.addEventListener('change', render))
  productSelect.addEventListener('change', selectBands)
  bandSelect.addEventListener('change', clearComparison)

  openButtons.forEach((button, index) => button.addEventListener('click', async () => {
    if (!current(requestId)) return
    const run = selected(index)
    const project = activeContext
    dialog.close()
    try { await openRun({ ...run, workspace: project.workspace }) } catch (error) {
      if (sameRunHistoryProject(project, context()) && !dialog.open) {
        dialog.showModal()
        void refresh().then(() => {
          if (dialog.open && sameRunHistoryProject(project, context())) find('status').textContent = error.message
        })
      }
    }
  }))
  computation.addEventListener('click', async () => {
    if (!current(requestId)) return
    const pair = pairs[Number(productSelect.value)]
    if (!pair) return
    const id = ++comparisonId
    const historyId = requestId
    const band = Number(bandSelect.value)
    computation.disabled = true
    statistics.replaceChildren()
    differenceMap.hidden = true
    comparisonMessage.textContent = '正在比较栅格…'
    try {
      const result = await post('/api/results/change', { firstPath: pair.first.filePath, secondPath: pair.second.filePath, band })
      if (!current(historyId) || id !== comparisonId) return
      comparisonMessage.textContent = ''
      const unit = pair.first.bandUnits?.[band] || pair.first.unit
      // 统计量按页面语言保留至多六位有效数字并附单位。
      const value = (number) => `${number.toLocaleString(document.documentElement.lang || 'zh-CN', { maximumSignificantDigits: 6 })} ${unit}`
      addDetail(statistics, '共同有效像元', result.validPixels.toLocaleString())
      addDetail(statistics, '平均差值 B − A', value(result.meanDifference))
      addDetail(statistics, '平均绝对差', value(result.mae))
      addDetail(statistics, '均方根差', value(result.rmse))
      if (result.differencePixels) {
        const pixels = Uint8ClampedArray.from(atob(result.differencePixels), (character) => character.charCodeAt(0))
        difference.width = result.previewWidth
        difference.height = result.previewHeight
        difference.getContext('2d').putImageData(new ImageData(pixels, difference.width, difference.height), 0, 0)
        differenceMap.hidden = false
      }
    } catch (error) {
      if (current(historyId) && id === comparisonId) comparisonMessage.textContent = error.message
    } finally {
      if (current(historyId) && id === comparisonId) computation.disabled = false
    }
  })
  find('refresh').addEventListener('click', refresh)
  dialog.addEventListener('close', () => {
    if (!dialog.open) requestId += 1
  })

  return {
    // 复用现有弹窗，每次打开都重新请求历史记录。
    open() {
      if (!dialog.open) dialog.showModal()
      void refresh()
    }
  }
}
