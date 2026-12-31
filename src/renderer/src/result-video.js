// ==========================================================================
// 文件：result-video.js
// 功能：结果窗口的“动态视频”页。把一次运行里成序列的模拟影像（逐时刻 / 逐航点 / 逐角度的 TIFF）连成可播放、可导出的视频。
// 约定：
//   - 序列可使用模拟影像、土壤含水量、空气温度或水平风速。固定拉伸范围时可跨帧比较颜色；逐帧拉伸时需参照各帧色标；
//   - “平滑过渡”只在相邻两帧之间混合显示，不产生新的模拟数据，时间标签始终取最近的一帧模拟影像；
//   - 预览与导出用同一个 drawScene，所见即所得（1920×1080）；
//   - 个别帧读取失败时跳过并提示，不影响其余帧。
// 数据：api.resultFrame(路径, 波段, 最长边) → server.mjs /api/results/frame（原始浮点值）。
// ==========================================================================
import { COLORMAPS, buildLut } from './stream/workspace.js'
import { t } from './i18n.js'

const WIDTH = 1920
const HEIGHT = 1080
const MARGIN = 56
const FONT = '"Segoe UI Variable","Segoe UI","Microsoft YaHei UI","PingFang SC",sans-serif'
// 白底配色：画面背景、文字、曲线与时间轴。
const PAPER = '#ffffff'
const INK = '#17293d'
const DIM = '#5b6f84'
const TRACK = '#cbd6e1'
const PLAYED = '#0f72c7'
const ACCENT = '#c2570c'
const UNLIT = [241, 244, 247]   // 没有太阳光的反射率画面：浅灰底加文字说明，不画成黑块
const VALUE_BUDGET = 48e6   // 整段最多保留的浮点数个数（约 190 MB），超出时降低单帧分辨率
const END_HOLD = 0.8        // 循环播放时最后一帧停留的秒数

const PRODUCTS = [[/^soil_water/i, '土壤含水量'], [/^fluid_air_temperature/i, '空气温度'], [/^fluid_wind/i, '水平风速'], [/^(?:T|SZA)=/i, '模拟影像']]
const KIND_LABELS = { time: '时间序列', cruise: '巡航航点', angle: '观测角度' }
const luts = {}
// 按色带名延迟构建并缓存颜色查找表。
const lut = (name) => (luts[name] ||= buildLut(COLORMAPS[name].stops))

// ---------- 序列识别 ----------
function timeValue(text) {
  const match = String(text || '').match(/DOY\s*(\d+)\D+(\d{1,2})\D(\d{1,2})/i)
  return match ? Number(match[1]) + Number(match[2]) / 24 + Number(match[3]) / 1440 : Number(text)
}
// 将可识别的年积日和时刻转为帧标签，无法匹配时保留原文。
function timeText(text) {
  const match = String(text || '').match(/DOY\s*(\d+)\D+(\d{1,2})\D(\d{1,2})/i)
  return match ? `DOY ${match[1]}  ${match[2].padStart(2, '0')}:${match[3]}` : String(text || '')
}

// 作用：把结果文件列表归成序列 [{ key, kind, product, files, labels }]。只有至少 2 帧的才算。
export function findSequences(files) {
  const groups = new Map()
  // 按序列类型与分组键收集帧文件，避免不同维度混排。
  const add = (kind, key, file) => {
    const id = `${kind}|${key}`
    if (!groups.has(id)) groups.set(id, { key: id, kind, files: [] })
    groups.get(id).files.push(file)
  }
  for (const file of files) {
    if (file.kind !== 'tiff') continue
    const base = String(file.path)
    const point = file.name.match(/_P=(\d+)/i)?.[1]
    if (file.simulationTime) add('time', base.replace(`T=${file.simulationTime}`, 'T=*'), file)
    if (point !== undefined) add('cruise', base.replace(/_VZA=[^_]+_VAA=[^_]+?(?=_P=)/i, '').replace(/_P=\d+/i, '_P=*'), file)
    else if (file.viewZenith) add('angle', base.replace(/_VZA=-?[\d.]+(?=_)/i, '').replace(/_VAA=-?[\d.]+?(?=_|\.tiff?$)/i, ''), file)
  }
  const order = {
    // 按模拟时刻从早到晚排序，不依赖文件名顺序。
    time: (a, b) => timeValue(a.simulationTime) - timeValue(b.simulationTime),
    // 从文件名提取航点编号后按数值排序。
    cruise: (a, b) => Number(a.name.match(/_P=(\d+)/i)[1]) - Number(b.name.match(/_P=(\d+)/i)[1])
  }
  const label = {
    // 用模拟时间而非文件创建时间标记帧。
    time: (file) => timeText(file.simulationTime),
    // 将文件中的零基航点编号转换为从1开始的显示编号。
    cruise: (file) => `${t('航点')} ${Number(file.name.match(/_P=(\d+)/i)[1]) + 1}`,
    // 用观测天顶角与方位角共同标识当前视线。
    angle: (file) => `VZA ${Number(file.viewZenith)}°  VAA ${Number(file.viewAzimuth)}°`
  }
  // 主平面 / 垂直主平面：方位相差 180° 的观测属于同一平面，每个平面单独成一条，从一侧连续扫到另一侧；
  // 天底方向属于所有平面。平面多于 2 个（半球采样）时合成一条，按方位、天顶依次排列。
  const list = []
  for (const group of groups.values()) {
    if (group.kind !== 'angle') { list.push(group); continue }
    const oblique = group.files.filter((file) => Number(file.viewZenith) !== 0)
    const nadir = group.files.filter((file) => Number(file.viewZenith) === 0)
    // 将反向方位归并到同一观测平面，角度精度为0.01度。
    const plane = (file) => Math.round((((Number(file.viewAzimuth) % 180) + 180) % 180) * 100) / 100 % 180
    const planes = [...new Set(oblique.map(plane))].sort((a, b) => a - b)
    if (planes.length > 2) {
      group.files.sort((a, b) => Number(a.viewAzimuth) - Number(b.viewAzimuth) || Number(a.viewZenith) - Number(b.viewZenith))
      list.push(group)
      continue
    }
    for (const azimuth of planes) {
      // 依据方位角所在半圆为天顶角赋符号，便于沿观测平面排序。
      const signed = (file) => (((Number(file.viewAzimuth) % 360) + 360) % 360 < 180 ? 1 : -1) * Number(file.viewZenith)
      const files = [...oblique.filter((file) => plane(file) === azimuth), ...nadir.slice(0, 1)].sort((a, b) => signed(a) - signed(b))
      list.push({ key: `${group.key}|${azimuth}`, kind: 'angle', files })
    }
  }
  const result = []
  for (const group of list) {
    if (group.files.length < 2) continue
    if (group.kind !== 'angle') group.files.sort(order[group.kind])
    const name = group.files[0].name
    group.product = PRODUCTS.find(([pattern]) => pattern.test(name))?.[1] || name.split(/_?T=/i)[0]
    group.kindLabel = KIND_LABELS[group.kind]
    group.label = label[group.kind]
    result.push(group)
  }
  // 同一次运行里模拟影像排在前面；不同运行保持原来的新旧顺序。
  const runs = [...new Set(result.map((item) => item.files[0].runId || ''))]
  // 按运行顺序排列各序列，同一运行优先展示模拟影像。
  const rank = (item) => runs.indexOf(item.files[0].runId || '') * 10 + (item.product === '模拟影像' ? 0 : 1)
  return result.sort((a, b) => rank(a) - rank(b))
}

// ---------- 波段与画面 ----------
function describeBands(names) {
  return names.map((name, index) => {
    const wavelength = Number(name.match(/@\s*([\d.]+)\s*nm/i)?.[1])
    const unit = name.match(/\[([^\]]+)\]/)?.[1] || ''
    // 开尔文温度与热红外波段：用热色带，且 ≤ 0 的像元视为无效。
    const thermal = unit === 'K' || wavelength >= 3000
    const reflectance = /reflectance/i.test(name)
    const suffix = Number.isFinite(wavelength) ? (wavelength >= 3000 ? ` ${wavelength / 1000} µm` : ` ${wavelength} nm`) : ''
    const base = /brightness temperature/i.test(name) ? '热红外亮温' : /spectral radiance/i.test(name) ? '光谱辐亮度' : reflectance ? '反射率' : name.replace(/\s*\[[^\]]*\]/, '').replace(/\s*@.*$/, '')
    return { index, wavelength, thermal, reflectance, unit: unit === '-' ? '' : unit.replace(/\bum\b/g, 'µm').replace(/-([12])(?!\d)/g, (_, power) => (power === '1' ? '⁻¹' : '⁻²')), base, suffix }
  })
}
// 翻译波段基本名称并保留附加标记。
const bandTitle = (band) => t(band.base) + band.suffix

// 可选画面。每个画面由 1–2 个窗格组成：color = 三通道合成，scalar = 单波段加色带。
function availableViews(bands) {
  // 在指定光谱区间选出波长最接近目标的波段。
  const near = (low, high, target) => bands.filter((band) => band.wavelength >= low && band.wavelength <= high)
    .sort((a, b) => Math.abs(a.wavelength - target) - Math.abs(b.wavelength - target))[0]
  const blue = near(430, 520, 475), green = near(521, 600, 560), red = near(601, 700, 668), nir = near(760, 1000, 842)
  const thermal = bands.find((band) => band.thermal)
  const truth = red && green && blue && { type: 'color', title: '真彩色', bands: [red, green, blue], joint: true }
  const falseColor = nir && red && green && { type: 'color', title: '近红外假彩色', bands: [nir, red, green], joint: false }
  // 把单个波段封装为标量显示窗格。
  const scalar = (band) => ({ type: 'scalar', band })
  const views = []
  const color = truth || falseColor
  if (color && thermal) views.push({ label: `${color.title} + 热红外`, panes: [color, scalar(thermal)] })
  for (const item of [truth, falseColor]) if (item) views.push({ label: item.title, panes: [item] })
  for (const band of bands) views.push({ label: bandTitle(band), panes: [scalar(band)] })
  return views
}

// 裁掉整段所有帧、所有波段都没有数据的边缘，让影像占满画面；各帧尺寸不同时不裁。
function cropFrames(frames) {
  const { width, height } = frames[0]
  if (frames.some((frame) => frame.width !== width || frame.height !== height)) return
  let left = width, right = -1, top = height, bottom = -1
  for (const frame of frames) for (const values of frame.values.values()) {
    for (let y = 0, i = 0; y < height; y += 1) for (let x = 0; x < width; x += 1, i += 1) {
      if (Number.isNaN(values[i])) continue
      if (x < left) left = x
      if (x > right) right = x
      if (y < top) top = y
      if (y > bottom) bottom = y
    }
  }
  const w = right - left + 1, h = bottom - top + 1
  if (right < 0 || (w === width && h === height)) return
  for (const frame of frames) {
    for (const [band, values] of frame.values) {
      const output = new Float32Array(w * h)
      for (let y = 0; y < h; y += 1) output.set(values.subarray((top + y) * width + left, (top + y) * width + left + w), y * w)
      frame.values.set(band, output)
    }
    frame.width = w; frame.height = h
  }
}

// 跨帧按步长采样有效像元并排序估计分位数，无可用值则返回null。
function percentiles(arrays, fractions, accept) {
  const count = arrays.reduce((sum, array) => sum + array.length, 0)
  const stride = Math.max(1, Math.floor(count / 400000))
  const sample = []
  for (const array of arrays) for (let i = 0; i < array.length; i += stride) if (Number.isFinite(array[i]) && accept(array[i])) sample.push(array[i])
  if (!sample.length) return null
  const sorted = Float32Array.from(sample).sort()
  return fractions.map((fraction) => sorted[Math.round((sorted.length - 1) * fraction)])
}

// 根据色标跨度选择零至三位小数，避免相邻刻度无法区分。
function valueText(value, span) {
  const digits = span >= 20 ? 0 : span >= 2 ? 1 : span >= 0.2 ? 2 : 3
  return value.toFixed(digits)
}

// ---------- 播放器 ----------
export function createResultVideo({ host, sequence, api, toast, escapeHtml }) {
  let disposed = false
  let raf = 0
  let playing = false
  let position = 0
  let lastTick = 0
  let recording = null
  let frames = []
  let views = []
  let settings = { view: 0, colormap: '', range: 'all', speed: 6, smooth: true }
  let skipped = 0
  const surfaces = new Map()   // 每帧每窗格着色后的小画布
  let ranges = []
  let curve = null

  host.innerHTML = `<div class="video-player"><div class="video-loading" role="status">正在读取影像…</div></div>`
  const root = host.firstElementChild
  // 只在当前播放器根节点下查询控件。
  const find = (selector) => root.querySelector(selector)

  // 先读取帧信息生成可用显示方案，再加载选中方案所需像元。
  async function load() {
    const info = await api.resultFrame(sequence.files[0].path, [], 0)
    const bands = describeBands(info.bandNames)
    views = availableViews(bands)
    if (!views.length) throw new Error('影像中没有可显示的波段')
    await loadView()
  }

  // 只读当前画面用到的波段；切换画面时重新读取。
  async function loadView() {
    const token = (loadView.token = (loadView.token || 0) + 1)
    pause()
    const view = views[settings.view]
    const wanted = [...new Set(view.panes.flatMap((pane) => (pane.type === 'color' ? pane.bands : [pane.band]).map((band) => band.index)))]
    const pixels = VALUE_BUDGET / (sequence.files.length * wanted.length)
    const maximumSide = Math.max(128, Math.min(1280, Math.floor(Math.sqrt(pixels))))
    const loaded = new Array(sequence.files.length)
    let next = 0, done = 0, failed = 0, lastError = ''
    // 从共享索引领取帧读取任务，视图失效时停止并更新加载进度。
    const worker = async () => {
      while (next < sequence.files.length && !disposed && token === loadView.token) {
        const index = next++
        const file = sequence.files[index]
        try {
          const frame = await api.resultFrame(file.path, wanted, maximumSide)
          loaded[index] = { label: sequence.label(file), time: sequence.kind === 'time' ? timeValue(file.simulationTime) : index,
            width: frame.width, height: frame.height, values: new Map(wanted.map((band, i) => [band, frame.values[i] instanceof Float32Array ? frame.values[i] : Float32Array.from(frame.values[i], (v) => (v === null ? NaN : v))])) }
        } catch (error) { failed += 1; lastError = error.message }
        done += 1
        const status = find('.video-loading')
        if (status) status.textContent = `${t('正在读取影像')} ${done} / ${sequence.files.length}`
      }
    }
    if (!find('.video-loading')) find('.video-stage')?.insertAdjacentHTML('beforeend', '<div class="video-loading" role="status"></div>')
    await Promise.all(Array.from({ length: 4 }, worker))
    if (disposed || token !== loadView.token) return
    frames = loaded.filter(Boolean)
    skipped = failed
    if (!frames.length) throw new Error(lastError || '影像读取失败')
    cropFrames(frames)
    position = Math.min(position, frames.length - 1)
    prepare()
    if (!find('.video-stage')) build()
    find('.video-loading')?.remove()
    syncControls()
    draw()
    if (!window.matchMedia('(prefers-reduced-motion: reduce)').matches) play()
  }

  // 整段统一的拉伸范围与底部曲线。
  function prepare() {
    surfaces.clear()
    const view = views[settings.view]
    ranges = view.panes.map((pane) => {
      if (pane.type === 'color') {
        // 真彩色三个通道共用一个上限，保持地物本来的颜色；假彩色近红外远亮于可见光，各通道分别拉伸。
        const high = (bands) => percentiles(frames.flatMap((frame) => bands.map((band) => frame.values.get(band.index))), [0.99], (v) => v > 0)?.[0] || 1
        return pane.joint ? [0, 1, 2].map(((value) => () => [0, value])(high(pane.bands))) : pane.bands.map((band) => [0, high([band])])
      }
      return scalarRange(pane, frames)
    })
    const scalar = view.panes.find((pane) => pane.type === 'scalar')
    curve = null
    if (scalar) {
      const values = frames.map((frame) => {
        let sum = 0, count = 0
        for (const v of frame.values.get(scalar.band.index)) if (Number.isFinite(v) && (!scalar.band.thermal || v > 0)) { sum += v; count += 1 }
        return count ? sum / count : NaN
      })
      if (values.filter(Number.isFinite).length > 1) curve = { band: scalar.band, values }
    }
  }
  // 从所选帧估计单波段色标范围，常量场向两侧各扩展0.5。
  function scalarRange(pane, list) {
    const range = percentiles(list.map((frame) => frame.values.get(pane.band.index)), [0.01, 0.99], (v) => !pane.band.thermal || v > 0) || [0, 1]
    return range[1] > range[0] ? range : [range[0] - 0.5, range[0] + 0.5]
  }
  // 优先采用手选色带，否则区分热红外、反射率和其他标量。
  const paneMap = (pane) => settings.colormap || (pane.band.thermal ? 'inferno' : pane.band.reflectance ? 'gray' : 'viridis')
  // 仅在逐帧拉伸的标量窗格重算范围，其余沿用序列范围。
  const paneRange = (pane, paneIndex, frame) => (settings.range === 'frame' && pane.type === 'scalar' ? (frame.ranges ||= {})[pane.band.index] ||= scalarRange(pane, [frame]) : ranges[paneIndex])

  // 按帧和窗格缓存着色结果，避免重复绘制时再次转换像元。
  function surface(frameIndex, paneIndex) {
    const key = `${frameIndex}|${paneIndex}`
    if (surfaces.has(key)) return surfaces.get(key)
    const frame = frames[frameIndex]
    const pane = views[settings.view].panes[paneIndex]
    const canvas = document.createElement('canvas')
    canvas.width = frame.width; canvas.height = frame.height
    const context = canvas.getContext('2d')
    const image = context.createImageData(frame.width, frame.height)
    const data = image.data
    let lit = false
    if (pane.type === 'color') {
      pane.bands.forEach((band, channel) => {
        const values = frame.values.get(band.index)
        const [, high] = ranges[paneIndex][channel]
        for (let i = 0; i < values.length; i += 1) {
          const v = values[i]
          if (v > 0) { lit = true; data[i * 4 + channel] = 255 * Math.min(1, v / high) ** (1 / 1.6) }
        }
      })
      // 所有通道都没有数据的像元留透明，露出白底。
      const channels = pane.bands.map((band) => frame.values.get(band.index))
      for (let i = 0; i < channels[0].length; i += 1) if (channels.some((values) => Number.isFinite(values[i]))) data[i * 4 + 3] = 255
    } else {
      const values = frame.values.get(pane.band.index)
      const [low, high] = paneRange(pane, paneIndex, frame)
      const table = lut(paneMap(pane))
      for (let i = 0; i < values.length; i += 1) {
        if (!Number.isFinite(values[i]) || (pane.band.thermal && values[i] <= 0)) continue
        const color = Math.round(255 * Math.max(0, Math.min(1, (values[i] - low) / (high - low))))
        data[i * 4] = table[color * 3]; data[i * 4 + 1] = table[color * 3 + 1]; data[i * 4 + 2] = table[color * 3 + 2]; data[i * 4 + 3] = 255
      }
    }
    if (pane.type === 'scalar') lit = !pane.band.reflectance || frame.values.get(pane.band.index).some((value) => value > 0)
    if (!lit) for (let i = 0; i < data.length; i += 4) { data[i] = UNLIT[0]; data[i + 1] = UNLIT[1]; data[i + 2] = UNLIT[2]; data[i + 3] = 255 }
    context.putImageData(image, 0, 0)
    const result = { canvas, lit }
    surfaces.set(key, result)
    return result
  }

  // ---------- 绘制 ----------
  function text(context, value, x, y, { size = 26, weight = 500, color = INK, align = 'left' } = {}) {
    context.font = `${weight} ${size}px ${FONT}`
    context.fillStyle = color
    context.textAlign = align
    context.textBaseline = 'alphabetic'
    context.fillText(value, x, y)
  }
  // 在画布上绘制固定位置的品牌标识。
  function brand(context) {
    const height = 40, y = 44, right = WIDTH - MARGIN
    context.font = `800 21px ${FONT}`
    const a = context.measureText('STREAM').width + 28, b = context.measureText('STUDIO').width + 28
    const x = right - a - b
    context.fillStyle = '#d53b36'; context.fillRect(x + a - 6, y, b + 6, height)
    context.fillStyle = '#0f72c7'; context.beginPath(); context.moveTo(x, y); context.lineTo(x + a + 6, y); context.lineTo(x + a - 6, y + height); context.lineTo(x, y + height); context.fill()
    context.strokeStyle = '#ffffff'; context.lineWidth = 3
    context.beginPath(); context.moveTo(x + a - 6, y + height); context.lineTo(x + a + 6, y); context.stroke()
    text(context, 'STREAM', x + 13, y + 28, { size: 21, weight: 800, color: '#fff' })
    text(context, 'STUDIO', x + a + 15, y + 28, { size: 21, weight: 800, color: '#fff' })
  }
  // 按连续播放位置绘制帧与时间轴，邻帧混合只影响显示。
  function drawScene(context, at) {
    const last = frames.length - 1
    const clamped = Math.max(0, Math.min(last, at))
    const nearest = Math.round(clamped)
    const base = settings.smooth ? Math.floor(clamped) : nearest
    const mix = settings.smooth ? clamped - base : 0
    const panes = views[settings.view].panes
    context.fillStyle = PAPER; context.fillRect(0, 0, WIDTH, HEIGHT)
    text(context, frames[nearest].label, MARGIN, 88, { size: 50, weight: 650 })
    brand(context)

    // 画面区：并排或上下排，取影像更大的一种。
    const top = 122, bottom = HEIGHT - (curve ? 196 : 96), gap = 48, caption = 44, bar = panes.some((pane) => pane.type === 'scalar') ? 66 : 0
    const { width: iw, height: ih } = frames[0]
    // 在可用画布内按行列布局计算保持宽高比的缩放系数。
    const fit = (columns, rows) => Math.min((WIDTH - 2 * MARGIN - gap * (columns - 1)) / columns / iw, ((bottom - top - 20 * (rows - 1)) / rows - caption - bar) / ih)
    const count = panes.length
    const inRow = count === 1 || fit(count, 1) >= fit(1, count)
    const scale = inRow ? fit(count, 1) : fit(1, count)
    const w = iw * scale, h = ih * scale
    const cell = h + caption + bar
    const totalWidth = inRow ? w * count + gap * (count - 1) : w
    const totalHeight = inRow ? cell : cell * count + 20 * (count - 1)
    const left = (WIDTH - totalWidth) / 2, start = top + (bottom - top - totalHeight) / 2
    context.imageSmoothingEnabled = true
    context.imageSmoothingQuality = 'high'
    panes.forEach((pane, index) => {
      const x = left + (inRow ? index * (w + gap) : 0), y = start + caption + (inRow ? 0 : index * (cell + 20))
      text(context, pane.type === 'color' ? t(pane.title) : bandTitle(pane.band), x, y - 14, { size: 27, weight: 600 })
      const first = surface(base, index)
      context.drawImage(first.canvas, x, y, w, h)
      if (mix > 0 && base < last) {
        context.globalAlpha = mix
        context.drawImage(surface(base + 1, index).canvas, x, y, w, h)
        context.globalAlpha = 1
      }
      context.strokeStyle = TRACK; context.lineWidth = 1.5; context.strokeRect(x, y, w, h)
      if (!surface(nearest, index).lit) {
        text(context, t('没有太阳光，反射率为 0'), x + w / 2, y + h / 2 + 9, { size: 26, color: DIM, align: 'center' })
      }
      if (pane.type === 'scalar') {
        const [low, high] = paneRange(pane, index, frames[nearest])
        const table = lut(paneMap(pane))
        for (let i = 0; i < 256; i += 1) {
          context.fillStyle = `rgb(${table[i * 3]},${table[i * 3 + 1]},${table[i * 3 + 2]})`
          context.fillRect(x + w * i / 256, y + h + 14, w / 256 + 1, 14)
        }
        context.strokeStyle = TRACK; context.lineWidth = 1.5; context.strokeRect(x, y + h + 14, w, 14)
        // 将色标相对位置换算为带单位的实际数值。
        const tick = (fraction) => `${valueText(low + (high - low) * fraction, high - low)}${fraction === 1 && pane.band.unit ? ` ${pane.band.unit}` : ''}`
        context.font = `500 22px ${FONT}`
        const middle = context.measureText(tick(1)).width + context.measureText(tick(0.5)).width / 2 + 16 < w / 2
        for (const [fraction, align] of [[0, 'left'], ...(middle ? [[0.5, 'center']] : []), [1, 'right']]) {
          text(context, tick(fraction), x + w * fraction, y + h + 56, { size: 22, color: DIM, align })
        }
      }
    })
    timeline(context, clamped, nearest)
  }
  // 底部时间轴：有数值波段时画整幅影像的平均值曲线，已播放部分加亮。
  function timeline(context, at, nearest) {
    const x0 = MARGIN, x1 = WIDTH - MARGIN
    const begin = frames[0].time, span = frames.at(-1).time - begin || 1
    // 按相邻模拟时刻插值，将连续帧索引映射到时间轴坐标。
    const xAt = (index) => {
      const i = Math.floor(index), f = index - i
      const time = frames[i].time + (i + 1 < frames.length ? (frames[i + 1].time - frames[i].time) * f : 0)
      return x0 + (x1 - x0) * (time - begin) / span
    }
    const baseY = HEIGHT - 48
    if (curve) {
      const finite = curve.values.filter(Number.isFinite)
      const low = Math.min(...finite), high = Math.max(...finite)
      // 将曲线值映射到绘图区，常量序列放在垂直中线。
      const yAt = (value) => baseY - 14 - 74 * (high > low ? (value - low) / (high - low) : 0.5)
      // 沿时间轴连接曲线有效点，在缺失处断开路径。
      const path = () => { let pen = false; context.beginPath(); curve.values.forEach((value, i) => { if (!Number.isFinite(value)) { pen = false; return } context[pen ? 'lineTo' : 'moveTo'](xAt(i), yAt(value)); pen = true }) }
      context.lineJoin = 'round'
      context.lineWidth = 3
      context.strokeStyle = TRACK; path(); context.stroke()
      context.save()
      context.beginPath(); context.rect(0, 0, xAt(at), HEIGHT); context.clip()
      context.strokeStyle = ACCENT; path(); context.stroke()
      context.restore()
      const current = curve.values[nearest]
      text(context, `${t('整幅平均')} ${bandTitle(curve.band)}`, x0, baseY - 108, { size: 22, color: DIM })
      if (Number.isFinite(current)) {
        text(context, `${current.toFixed(high - low >= 2 ? 1 : 3)}${curve.band.unit ? ` ${curve.band.unit}` : ''}`, x1, baseY - 106, { size: 28, weight: 650, color: ACCENT, align: 'right' })
        context.fillStyle = ACCENT; context.beginPath(); context.arc(xAt(nearest), yAt(current), 7, 0, 7); context.fill()
      }
    }
    context.fillStyle = TRACK; context.fillRect(x0, baseY, x1 - x0, 3)
    context.fillStyle = PLAYED; context.fillRect(x0, baseY, xAt(at) - x0, 3)
    text(context, frames[0].label, x0, baseY + 32, { size: 20, color: DIM })
    text(context, frames.at(-1).label, x1, baseY + 32, { size: 20, color: DIM, align: 'right' })
  }
  // 重绘预览画布，同步最近一帧的滑块与文字标签。
  function draw() {
    const canvas = find('canvas')
    if (!canvas || !frames.length) return
    drawScene(canvas.getContext('2d'), position)
    const slider = find('.video-slider')
    if (slider && document.activeElement !== slider) slider.value = String(position)
    slider?.setAttribute('aria-valuetext', frames[Math.round(Math.min(position, frames.length - 1))].label)
  }

  // ---------- 播放 ----------
  function tick(now) {
    if (disposed || !playing) return
    // 限幅：窗口被遮挡后第一帧间隔会很大；刚开始播放时 now 是本帧起始时刻，可能早于 lastTick。
    position += Math.max(0, Math.min(0.1, (now - lastTick) / 1000)) * settings.speed
    lastTick = now
    const end = frames.length - 1
    if (recording) {
      if (position >= end + 0.5 * settings.speed) { recording.finish(); return }
    } else if (position > end + END_HOLD * settings.speed) position = 0
    draw()
    if (recording) recording.progress(Math.min(1, position / end))
    raf = requestAnimationFrame(tick)
  }
  // 至少两帧时开始动画循环，防止重复调度播放回调。
  function play() {
    if (playing || frames.length < 2) return
    if (position >= frames.length - 1) position = 0
    playing = true
    lastTick = performance.now()
    raf = requestAnimationFrame(tick)
    syncPlay()
  }
  // 停止动画请求，限制当前位置到已有帧范围并更新按钮。
  function pause() {
    playing = false
    cancelAnimationFrame(raf)
    position = Math.min(position, Math.max(0, frames.length - 1))
    syncPlay()
  }
  // 根据播放状态切换图标和按钮标签。
  function syncPlay() {
    const button = find('.video-play')
    if (!button) return
    button.innerHTML = playing ? '<svg><use href="#i-pause"/></svg><span>暂停</span>' : '<svg><use href="#i-play"/></svg><span>播放</span>'
  }
  // 暂停后按整数帧偏移定位，超出范围时停在首尾帧。
  function step(offset) {
    pause()
    position = Math.max(0, Math.min(frames.length - 1, Math.round(position) + offset))
    draw()
  }

  // ---------- 导出 ----------
  // 从第一帧起按当前速度完整播放一遍并录制；优先 MP4（H.264），浏览器内核不支持时退回 WebM。
  function exportVideo() {
    if (recording) { recording.cancel(); return }
    const type = ['video/mp4;codecs=avc1.640028', 'video/mp4;codecs=avc1.42E01E', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm']
      .find((item) => window.MediaRecorder?.isTypeSupported(item))
    if (!type) { toast('无法导出视频', '当前环境不支持视频编码', 'error'); return }
    pause()
    position = 0
    draw()
    const stream = find('canvas').captureStream(30)
    let recorder
    try { recorder = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 16e6 }) } catch (error) { toast('无法导出视频', error.message, 'error'); return }
    const chunks = []
    let keep = false
    const button = find('.video-export')
    // 协调页面隐藏和恢复时的录制状态与动画时钟。
    const visibility = () => {
      if (recorder.state === 'inactive') return
      if (document.hidden) { cancelAnimationFrame(raf); recorder.pause() } else { recorder.resume(); lastTick = performance.now(); raf = requestAnimationFrame(tick) }
    }
    // 解除录制事件监听并恢复播放器控件及样式。
    const close = () => {
      document.removeEventListener('visibilitychange', visibility)
      stream.getTracks().forEach((track) => track.stop())
      recording = null
      pause()
      if (!disposed) { button.querySelector('span').textContent = '导出视频'; root.classList.remove('is-recording') }
    }
    // 只收集非空的编码数据块，待停止后统一导出。
    recorder.ondataavailable = (event) => { if (event.data.size) chunks.push(event.data) }
    // 提示录制错误并请求停止，设备已停止时直接清理。
    recorder.onerror = (event) => { toast('视频导出失败', event.error?.message || '', 'error'); if (recorder.state !== 'inactive') recorder.stop(); else close() }
    // 释放录制资源，仅在确认保留且有数据时创建下载链接。
    recorder.onstop = () => {
      close()
      if (!keep || !chunks.length) return
      const mp4 = type.startsWith('video/mp4')
      const link = document.createElement('a')
      link.href = URL.createObjectURL(new Blob(chunks, { type: type.split(';')[0] }))
      link.download = `stream_studio_${sequence.kind}_${frames[0].label}_${frames.at(-1).label}`.replace(/[^\w-]+/g, '_') + (mp4 ? '.mp4' : '.webm')
      link.click()
      setTimeout(() => URL.revokeObjectURL(link.href), 60000)
      toast('视频已导出', link.download)
    }
    recording = {
      // 标记录制结果可保存并停止播放和录制。
      finish: () => { keep = true; playing = false; if (recorder.state !== 'inactive') recorder.stop() },
      // 结束录制但不设置保存标志，避免下载未完成的视频。
      cancel: () => { if (recorder.state !== 'inactive') recorder.stop() },
      // 将导出比例换算为整数百分数并更新停止按钮。
      progress: (fraction) => { button.querySelector('span').textContent = `${t('停止导出')} ${Math.round(fraction * 100)}%` }
    }
    root.classList.add('is-recording')
    document.addEventListener('visibilitychange', visibility)
    recorder.start(1000)
    play()
  }

  // ---------- 控件 ----------
  function build() {
    // 转义选项值与名称，按当前设置标记选中项。
    const option = (value, label, selected) => `<option value="${escapeHtml(value)}" ${selected ? 'selected' : ''}>${escapeHtml(label)}</option>`
    root.innerHTML = `<div class="video-stage"><canvas width="${WIDTH}" height="${HEIGHT}" role="img" aria-label="模拟影像动态视频"></canvas></div>
      <div class="video-transport"><button class="button primary video-play" type="button"></button><input class="range video-slider" type="range" min="0" step="0.01" aria-label="播放位置"><button class="button ghost video-full" type="button">全屏</button><button class="button ghost video-export" type="button"><svg><use href="#i-import"/></svg><span>导出视频</span></button></div>
      <div class="video-options">
        <label><span>画面</span><select class="select" data-video="view">${views.map((view, i) => option(i, view.label, i === settings.view)).join('')}</select></label>
        <label><span>速度</span><select class="select" data-video="speed">${[2, 4, 6, 10, 15].map((value) => option(value, `每秒 ${value} 帧影像`, value === settings.speed)).join('')}</select></label>
        <label data-video-scalar><span>色带</span><select class="select" data-video="colormap">${option('', '自动', true)}${Object.entries(COLORMAPS).map(([key, map]) => option(key, map.label)).join('')}</select></label>
        <label data-video-scalar><span>色标范围</span><select class="select" data-video="range">${option('all', '整段统一（推荐）', true)}${option('frame', '逐帧拉伸')}</select></label>
        <label class="video-check"><input type="checkbox" data-video="smooth" checked><span>平滑过渡</span></label>
      </div>
      <p class="video-note"></p>`
    find('.video-play').addEventListener('click', () => { if (!recording) (playing ? pause : play)() })
    find('.video-export').addEventListener('click', exportVideo)
    find('.video-full').addEventListener('click', () => find('.video-stage').requestFullscreen?.().catch(() => {}))
    find('canvas').addEventListener('click', () => { if (!recording) (playing ? pause : play)() })
    const slider = find('.video-slider')
    slider.addEventListener('input', () => { pause(); position = Number(slider.value); draw() })
    slider.addEventListener('keydown', (event) => {
      const offset = { ArrowLeft: -1, ArrowRight: 1 }[event.key]
      if (offset) { event.preventDefault(); step(offset); slider.value = String(position) }
    })
    root.querySelectorAll('[data-video]').forEach((input) => input.addEventListener('change', () => {
      const key = input.dataset.video
      settings[key] = key === 'smooth' ? input.checked : ['view', 'speed'].includes(key) ? Number(input.value) : input.value
      if (key === 'view') { loadView().catch(fail); return }
      if (key === 'colormap' || key === 'range') surfaces.clear()
      draw()
    }))
  }
  // 使进度范围和播放控件与已加载的帧、过渡选项一致。
  function syncControls() {
    find('.video-slider').max = String(frames.length - 1)
    const scalar = views[settings.view].panes.some((pane) => pane.type === 'scalar')
    root.querySelectorAll('[data-video-scalar]').forEach((label) => { label.hidden = !scalar })
    find('.video-note').textContent = `${frames.length} ${t('帧模拟影像')}${skipped ? ` · ${skipped} ${t('帧读取失败，已跳过')}` : ''} · ${t('平滑过渡只混合相邻两帧的画面，不增加模拟数据。')}`
    syncPlay()
  }
  // 仅在播放器仍挂载时显示转义后的加载错误。
  function fail(error) {
    if (disposed) return
    root.innerHTML = `<div class="video-loading">${escapeHtml(error.message)}</div>`
  }
  // 页面语言变化后重绘已有画面，不重新加载影像。
  const relabel = () => { if (frames.length && find('.video-stage')) { syncControls(); draw() } }
  window.addEventListener('streamstudio:languagechange', relabel)
  load().catch(fail)

  return {
    // 停止播放并移除监听器，释放帧和着色缓存。
    dispose() {
      disposed = true
      playing = false
      cancelAnimationFrame(raf)
      recording?.cancel()
      window.removeEventListener('streamstudio:languagechange', relabel)
      surfaces.clear(); frames = []
    }
  }
}
