// ==========================================================================
// 文件：facet-inversion-panel.js
// 功能：三维场景 · FacetEB 参数反演与 OSSE 自检的右栏面板（2026-12-03）。
//   调用服务端 /api/inversion3d/*（server/facet-inversion.mjs）：引擎残差 + 引擎内切线的 Levenberg–Marquardt。
// 界面：参数勾选、先验倍数、最多引擎运行次数、观测（CSV 文本或本地文件）、运行 / OSSE / 停止、进度日志与结果表。
// 健壮优先：服务端失败只在面板里显示原因，不影响三维视口与其他功能；轮询失败静默重试。
// ==========================================================================
import { post, request } from './http.js'
import { FACET_INVERSION_PRIOR } from './param-defaults.js'

const PARAMETERS = [
  ['vcmax', '叶片 Vcmax', true], ['ballBerrySlope', '气孔斜率 m', false],
  ['surfaceResistance', '土壤表面阻抗', true], ['thermalConductivity', '土壤导热率', false],
  ['soilMoisture', '土壤含水量 SMC', false]
]
const EXAMPLE = '# node,class,field,value,sigma（node 为引擎节点号或时间标记；class 为 leaf / ground / scene；\n#  field：temperature, sunlitTemperature, shadedTemperature, latentHeat, sensibleHeat, netRadiation, surfaceHeatFlux）\nnode,class,field,value,sigma\n'
const TEMPLATE_CSV = [
  'node,class,field,value,sigma',
  '23,leaf,temperature,301.5,0.5',
  '23,ground,temperature,312.0,0.5',
  '23,scene,latentHeat,240.0,15'
].join('\n') + '\n'
// 转义反演结果中的文本和属性值，避免路径等内容改变页面结构。
const escapeHtml = (text) => String(text ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c])
// 有限数值按指定位数展示，缺失或非数值显示破折号。
const fmt = (value, digits = 3) => (Number.isFinite(value) ? Number(value).toFixed(digits) : '—')

// 作用：把面板渲染进 host；getInputPath() 返回当前三维工程路径；t 为界面翻译函数。
// beforeStart()（可选，2026-12-05）：开始前调用，返回 false 则不开始。反演读取磁盘上的 project.json，
//   主界面用它在有未保存修改时先保存（否则结果与屏幕上的配置不对应）。
// openAnalysisProject(path)（可选，2026-12-16）：点击结果卡片上的“打开分析工程”时直接加载估计参数工程。
export function renderFacetInversionPanel(host, { getInputPath, t = (s) => s, toast = () => {}, beforeStart = async () => true, openAnalysisProject = null }) {
  if (!host) return
  // 面板已渲染过：调用第一次渲染时登记的 refresh（它闭包里的 $、timer 属于第一次渲染）。
  // 2026-12-05 前这里直接调本次调用里的 refresh，用到尚未初始化的 $/timer，每次都抛 ReferenceError。
  if (host.dataset.ready === '1') { void host.fiRefresh?.(); return }
  host.dataset.ready = '1'
  host.innerHTML = `
    <div class="fi-panel">
      <fieldset class="fi-group"><legend>${escapeHtml(t('反演参数（对全场景乘性缩放）'))}</legend>
        ${PARAMETERS.map(([id, label, on]) => `<label class="fi-check"><input type="checkbox" name="fiParam" value="${id}" ${on ? 'checked' : ''}> ${escapeHtml(t(label))}</label>`).join('')}
      </fieldset>
      <p class="sw-note">${escapeHtml(t('勾选“土壤含水量 SMC”时联动 Sellers 阻抗、Johansen 热物性与 BSM 土壤光谱；单独反演土壤阻抗/导热率时按当前含水量等效值缩放并固定为 constant。'))}</p>
      <div class="fi-row">
        <label title="${escapeHtml(t('先验倍数') + ` ${FACET_INVERSION_PRIOR.min}–${FACET_INVERSION_PRIOR.max}，缺省 ${FACET_INVERSION_PRIOR.default}`)}">${escapeHtml(t('先验倍数'))}<input class="input" id="fiPrior" type="number" min="${FACET_INVERSION_PRIOR.min}" max="${FACET_INVERSION_PRIOR.max}" step="0.05" value="${FACET_INVERSION_PRIOR.default}"></label>
        <label>${escapeHtml(t('最多引擎运行'))}<input class="input" id="fiMaxRuns" type="number" min="2" max="60" step="1" value="10"></label>
      </div>
      <label class="fi-obs">${escapeHtml(t('观测（CSV）'))}
        <textarea class="input" id="fiObs" rows="6" spellcheck="false" placeholder="${escapeHtml(EXAMPLE)}"></textarea>
      </label>
      <div class="fi-row">
        <label class="button ghost fi-file">${escapeHtml(t('从文件读取…'))}<input id="fiObsFile" type="file" accept=".csv,.txt" hidden></label>
        <button class="button ghost" type="button" id="fiFillTemplate">${escapeHtml(t('填入格式示例'))}</button>
      </div>
      <div class="sw-card-actions">
        <button class="button primary" type="button" id="fiRun">${escapeHtml(t('运行三维反演'))}</button>
        <button class="button ghost" type="button" id="fiOsse" title="${escapeHtml(t('用已知缩放系数生成合成观测再反演，检查能否找回真值'))}">${escapeHtml(t('OSSE 自检'))}</button>
        <button class="button ghost" type="button" id="fiStop" disabled>${escapeHtml(t('停止'))}</button>
      </div>
      <p class="sw-note" id="fiStatus"></p>
      <div id="fiResult"></div>
      <details id="fiLogBox"><summary>${escapeHtml(t('运行日志'))}</summary><pre class="fi-log" id="fiLog"></pre></details>
    </div>`
  // 将反演控件的查询范围限定在面板容器内。
  const $ = (selector) => host.querySelector(selector)
  // 收集已勾选的反演参数标识，用于请求校验与提交。
  const parameters = () => [...host.querySelectorAll('input[name=fiParam]:checked')].map((input) => input.value)
  $('#fiObsFile').addEventListener('change', async (event) => {
    const file = event.target.files?.[0]
    if (file) $('#fiObs').value = await file.text()
    event.target.value = ''
  })
  $('#fiFillTemplate').addEventListener('click', () => {
    $('#fiObs').value = TEMPLATE_CSV
  })
  $('#fiResult').addEventListener('click', async (event) => {
    const btn = event.target.closest('[data-open-analysis]')
    if (!btn || !openAnalysisProject) return
    const path = btn.dataset.openAnalysis
    if (!path) return
    try { await openAnalysisProject(path) } catch (error) { toast(t('无法打开分析工程'), error.message, 'error') }
  })
  // 校验工程和参数；正式反演另需观测CSV，自检则由服务端合成观测。
  const start = async (kind) => {
    const inputPath = getInputPath()
    if (!inputPath) { toast(t('请先打开三维工程'), '', 'error'); return }
    if (!parameters().length) { toast(t('至少选择一个反演参数'), '', 'error'); return }
    const payload = { inputPath, parameters: parameters(), priorFactor: Number($('#fiPrior').value) || FACET_INVERSION_PRIOR.default, maxRuns: Number($('#fiMaxRuns').value) || 10 }
    if (kind === 'invert') {
      const text = $('#fiObs').value.trim()
      if (!text) { toast(t('请填写或读取观测 CSV'), t('也可以先运行“OSSE 自检”，它会生成可直接使用的 observations.csv'), 'error'); return }
      payload.observations = text
    }
    try {
      if (await beforeStart() === false) return
      await post(kind === 'osse' ? '/api/inversion3d/osse' : '/api/inversion3d/start', { ...payload, inputPath: getInputPath() || payload.inputPath })
      poll()
    } catch (error) { toast(t('无法开始三维反演'), error.message, 'error') }
  }
  $('#fiRun').addEventListener('click', () => start('invert'))
  $('#fiOsse').addEventListener('click', () => start('osse'))
  $('#fiStop').addEventListener('click', async () => { try { await post('/api/inversion3d/stop') } catch {} })

  let timer = null
  // 每次刷新结束后仅为仍在进行的任务安排两秒后的下一轮。
  function poll() { clearTimeout(timer); refresh().finally(() => { if (host.dataset.active === '1') timer = setTimeout(poll, 2000) }) }
  // 用任务状态同步按钮、运行日志和结果，重进面板时恢复在途任务轮询。
  async function refresh() {
    let status
    try { status = await request('/api/inversion3d/status') } catch { return }
    const active = ['preparing', 'running'].includes(status.status)
    host.dataset.active = active ? '1' : '0'
    $('#fiRun').disabled = active
    $('#fiOsse').disabled = active
    $('#fiStop').disabled = !active
    const names = { idle: '', preparing: '准备输入…', running: '运行中…', completed: '已完成', failed: '失败', stopped: '已停止' }
    const runs = status.progress?.runs ? `（${t('已运行引擎')} ${status.progress.runs} ${t('次')}）` : ''
    $('#fiStatus').textContent = status.status === 'idle' ? '' : `${status.kind === 'osse' ? 'OSSE' : t('三维反演')}：${t(names[status.status] || status.status)}${runs}${status.error ? ` — ${status.error}` : ''}`
    $('#fiLog').textContent = (status.log || []).join('\n')
    $('#fiResult').innerHTML = status.result ? resultHtml(status.result, status.outputDir, t, Boolean(openAnalysisProject)) : ''
    if (status.result?.kind === 'stream-facet-osse' && !$('#fiObs').value.trim()) {
      $('#fiStatus').textContent += ` ${t('合成观测已写入')} ${status.outputDir}\\observations.csv`
    }
    if (active && !timer) poll()
  }
  host.fiRefresh = refresh
  refresh()
}

// 生成反演或自检结果摘要，包括警告、输出路径和可选分析工程入口。
function resultHtml(result, outputDir, t, canOpenAnalysis = false) {
  const warnings = (result.warnings || []).map((w) => `<li>${escapeHtml(w)}</li>`).join('')
  const notes = (result.notes || []).map((n) => `<p class="sw-note">${escapeHtml(n)}</p>`).join('')
  const jacLabel = result.jacobian === 'engine-tangent' ? t('引擎内切线')
    : result.jacobian === 'hybrid' ? t('引擎内切线 + 有限差分') : t('有限差分')
  if (result.kind === 'stream-facet-osse') {
    return `<p><strong>${escapeHtml(result.passed ? t('OSSE 通过') : t('OSSE 未通过'))}</strong>　χ²/m ${fmt(result.chi2PerObservation?.background, 2)} → ${fmt(result.chi2PerObservation?.analysis, 2)}　${escapeHtml(t('雅可比'))}：${escapeHtml(jacLabel)}</p>
      <table class="fi-table"><thead><tr><th>${escapeHtml(t('参数'))}</th><th>${escapeHtml(t('真值'))}</th><th>${escapeHtml(t('估计'))}</th><th>z</th></tr></thead><tbody>
      ${result.parameters.map((p) => `<tr><td>${escapeHtml(t(p.label))}</td><td>×${fmt(p.truth, 2)}</td><td>×${fmt(p.estimate)}</td><td>${fmt(p.z, 2)}</td></tr>`).join('')}
      </tbody></table><p class="sw-note">${escapeHtml(t(result.criteria))}；${escapeHtml(t(result.note))}</p>
      ${notes}${warnings ? `<ul class="fi-warn">${warnings}</ul>` : ''}<p class="sw-note">${escapeHtml(outputDir)}</p>`
  }
  const openBtn = result.analysisProject && canOpenAnalysis
    ? `<div class="sw-card-actions"><button class="button primary" type="button" data-open-analysis="${escapeHtml(result.analysisProject)}">${escapeHtml(t('打开分析工程'))}</button></div>`
    : ''
  return `<p>χ²/m ${fmt(result.chi2PerObservation?.background, 2)} → ${fmt(result.chi2PerObservation?.analysis, 2)}　${escapeHtml(t('雅可比'))}：${escapeHtml(jacLabel)}　${escapeHtml(t('引擎运行'))} ${result.runs}</p>
    <table class="fi-table"><thead><tr><th>${escapeHtml(t('参数'))}</th><th>${escapeHtml(t('缩放'))}</th><th>±1σ</th><th>${escapeHtml(t('不确定度下降'))}</th></tr></thead><tbody>
    ${result.parameters.map((p) => `<tr><td>${escapeHtml(t(p.label))}</td><td>×${fmt(p.scale)}</td><td>${p.scaleRange ? `${fmt(p.scaleRange[0], 2)}–${fmt(p.scaleRange[1], 2)}` : '—'}</td><td>${p.uncertaintyReduction === null ? '—' : `${Math.round(p.uncertaintyReduction * 100)}%`}</td></tr>`).join('')}
    </tbody></table>
    ${openBtn}
    ${notes}${warnings ? `<ul class="fi-warn">${warnings}</ul>` : ''}
    <p class="sw-note">${escapeHtml(result.analysisProject ? `${t('用估计参数的工程（可直接打开运行）')}：${result.analysisProject}` : outputDir)}</p>`
}
