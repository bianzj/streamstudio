import { post } from './http.js'

const SOLVER_NAMES = {
  facetrt: 'FacetRT', faceteb: 'FacetEB', voxelrt: 'VoxelRT', voxeleb: 'VoxelEB',
  raytracing: 'RayTracing', pixelrt: 'PixelRT', pixeleb: 'PixelEB', rt: 'PixelRT', eb: 'PixelEB'
}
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
const solverName = (mode) => SOLVER_NAMES[String(mode).toLowerCase().replace(/^e(?=facet|voxel|ray)/, '')] || mode
const statusLabel = (status) => STATUS_LABELS[status] || status || '未知'

export function sameRunHistoryProject(first, second) {
  return Boolean(first?.projectPath && second?.projectPath
    && first.workspace === second.workspace && first.projectPath === second.projectPath
    && first.outputRoot === second.outputRoot)
}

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

function timeLabel(date) {
  const value = new Date(date)
  return date && Number.isFinite(value.valueOf()) ? value.toLocaleString(document.documentElement.lang || 'zh-CN') : '—'
}

function executionLabel(run) {
  const execution = run.execution
  return (typeof execution === 'string' ? execution : execution?.device || execution?.backend)
    || run.computeBackend || run.backend || run.device || '—'
}

function convergenceLabel(run) {
  const value = run.convergence
  const detail = run.convergenceDetail
  if (detail?.totalUnits > 0 && Number.isFinite(detail.failedUnits)) {
    return [`${detail.failedUnits.toLocaleString()} / ${detail.totalUnits.toLocaleString()}`,
      detail.time || (Number.isInteger(detail.nodeIndex) ? `#${detail.nodeIndex + 1}` : '')].filter(Boolean).join(' · ')
  }
  if (typeof value === 'string') return { passed: '已收敛', warning: '有未收敛单元', aborted: '超过阈值中止' }[value] || value
  if (value?.totalUnits > 0 && Number.isFinite(value.failedUnits)) {
    return `${value.failedUnits.toLocaleString()} / ${value.totalUnits.toLocaleString()}`
  }
  return '—'
}

function addDetail(list, name, value, monospace = false) {
  const label = document.createElement('dt')
  label.textContent = name
  const text = document.createElement('dd')
  text.textContent = value || '—'
  if (monospace) text.className = 'run-history-mono'
  list.append(label, text)
}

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

  const selected = (index) => selects[index].value === '' ? null : runs[Number(selects[index].value)]
  const current = (id) => dialog.open && id === requestId && sameRunHistoryProject(activeContext, context())

  function clearComparison() {
    comparisonId += 1
    computation.disabled = !bandSelect.options.length
    comparisonMessage.textContent = ''
    statistics.replaceChildren()
    differenceMap.hidden = true
  }

  function selectBands() {
    bandSelect.replaceChildren(...(pairs[Number(productSelect.value)]?.first.bands ?? []).map((band, index) => new Option(band, index)))
    clearComparison()
  }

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
    open() {
      if (!dialog.open) dialog.showModal()
      void refresh()
    }
  }
}
