// ==========================================================================
// 文件：server/scene-retrieval/surrogate.mjs
// 功能：三维场景反演的可微神经代理（StreamSim 神经代理的场景反演版本，纯 JS，服务端直接可用，不需要 Python）。
//   - 代理：逐观测像元的 MLP 集成（线性旁路 + 两层 SiLU），每景一个模型，输出该景全部波段。
//     输入是像元支撑区与邻域环的可微特征：平均 LAI、冠层覆盖 Σw(1 − e^{−kL})、可见土壤含水量 Σw e^{−kL} θ、
//     平均含水量、覆盖加权 ln Cab、高度加权覆盖、Σw L²，邻域环按北/东/南/西四个象限分别给覆盖与高度加权覆盖
//     （阴影与斜视位移有方向性，由网络自己学哪个方向起作用，不需要太阳方位约定），再加全局状态（EB 的强迫与 Vcmax）。
//   - 可微：特征对状态的导数解析给出，网络对特征的导数用前向模式自动微分；两者链式相乘得到 ∂y/∂x（稀疏行）。
//   - 训练样本来自引擎运行：每次运行的每个观测像元是一条样本（背景 + 分层设计运行 + 迭代中的每次试探运行，在线增训）。
//   - 反演：代理 MAP 加引擎校正（与 python/stream-sim 路线 A 同一做法，并加一阶校正）：在当前引擎点 x_k，
//     y_c(x) = y_s(x) + [y_e(x_k) − y_s(x_k)] + C·(x − x_k)。C 是割线校正：用 x_k 附近已跑过的引擎运行（拒绝的试探步、
//     本地增训样本）拟合“引擎差 − 代理差”，逐观测行只在代理雅可比的非零列上做岭回归——使修正后的代理在 x_k 处
//     值与梯度都贴合引擎。在信赖域 |x − x_k|∞ ≤ r 内解 y_c 的 MAP，再跑一次引擎；代价下降则接受，否则 r 减半。
//   - 信赖域塌缩（代理梯度与引擎不符）时做本地增训：在 x_k 周围加几次随机符号扰动运行（加权进训练集并用于割线校正），
//     重置信赖域继续；轮数用完才停（stalled）。整个流程不使用有限差分雅可比。
//   - 后验：最终雅可比 = 代理自动微分 + 割线校正；用一次未参与拟合的引擎随机扰动核对（|J·δ − Δy|_W / |Δy|_W），
//     超过上限时仍给后验，但由调用方在 QA 中标 surrogate-jacobian-unverified。
// 健壮优先：代理留出检验不过、设计运行太少、信赖域塌缩等情况返回 fallback（附已运行中代价最低的引擎状态），
//   由调用方回退到着色有限差分 / 引擎切线，不中止。
// 局限：代理是“固定几何下的参数响应面”，每块、每阶段现训；邻域环是各向同性的，阴影方向的影响靠引擎校正吸收；
//   引擎校正的不动点只有在代理雅可比准确时才严格等于引擎 MAP（核对误差写进结果）。
// ==========================================================================

export const SURROGATE_DEFAULTS = Object.freeze({
  designRuns: 6,          // 背景之外的分层设计运行数（每次运行全部观测景）
  members: 3,             // 集成成员数
  hidden: 32,             // 隐层宽度
  steps: 1500,            // 初训梯度步数（每成员）
  refitSteps: 300,        // 每加一次引擎运行后的增训步数
  batch: 256,
  learningRate: 3e-3,
  weightDecay: 1e-4,
  maxIterations: 14,      // 引擎校正（外层）迭代上限
  innerIterations: 25,    // 代理上的 LM 迭代上限
  trustRegion: 0.5,       // 初始信赖域半径（状态空间，ln 或 K）
  maxTrustRegion: 1.5,
  minTrustRegion: 0.02,
  checkLimit: 0.15,       // 雅可比核对的相对误差上限（超过时后验仍给出但标 QA；林分 OSSE 中 30% 时后验 E[z²] ≈ 30）
  minR2: 0.5,             // 留出运行的中位 R² 下限（或留出 RMSE ≤ 观测 σ 中位）
  localRounds: 2,         // 信赖域塌缩时本地增训的轮数上限
  localRuns: 4,           // 每轮本地增训的引擎运行数
  probeStep: 0.1,         // 本地增训扰动幅度（状态空间，ln 或 K；与 checkStep 的一半取大者）
  localWeight: 4,         // 本地增训样本在训练中的权重
  secantRadius: 0.35,     // 割线校正使用的引擎运行范围 |x − x_k|∞
  secantRidge: 0.3,       // 割线校正的岭系数（相对 DᵀD 的平均对角）
  ringPixels: 40,         // 邻域环半径上限（细像元）
  k: 0.5,                 // 覆盖度特征的消光系数（G/cos θ 的典型值）
  seed: 7
})

const RING_QUADRANTS = ['N', 'E', 'S', 'W']
const BASE_FEATURES = ['laiMean', 'cover', 'visibleSoilMoisture', 'soilMoistureMean', 'coverLnCab', 'coverHeight', 'laiSquare',
  ...RING_QUADRANTS.flatMap((q) => [`ringCover${q}`, `ringCoverHeight${q}`])]
const RING0 = 7   // 第一个邻域环特征的下标
const NB = BASE_FEATURES.length

// 从固定种子创建可复现的均匀及正态抽样器。
function makeRng(seed) {
  let s = (Number(seed) >>> 0) || 1
  // 推进线性同余状态，避免抽到零端点。
  const uniform = () => { s = (s * 1664525 + 1013904223) >>> 0; return (s + 0.5) / 4294967296 }
  // 将一对均匀样本变换为正态样本。
  const gauss = () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform())
  return { uniform, gauss }
}

// ---------- MLP ----------
class Member {
  // 配置共享参数布局及各层前后向缓冲区。
  constructor(nIn, nOut, h, rng) {
    Object.assign(this, { nIn, nOut, h })
    this.oW1 = 0; this.ob1 = h * nIn; this.oW2 = this.ob1 + h; this.ob2 = this.oW2 + h * h
    this.oW3 = this.ob2 + h; this.ob3 = this.oW3 + nOut * h; this.oA = this.ob3 + nOut
    const total = this.oA + nOut * nIn
    this.p = new Float64Array(total); this.g = new Float64Array(total)
    this.m = new Float64Array(total); this.v = new Float64Array(total); this.t = 0
    for (let i = 0; i < h * nIn; i += 1) this.p[this.oW1 + i] = rng.gauss() / Math.sqrt(nIn)
    for (let i = 0; i < h * h; i += 1) this.p[this.oW2 + i] = rng.gauss() / Math.sqrt(h)
    for (let i = 0; i < nOut * h; i += 1) this.p[this.oW3 + i] = 0.1 * rng.gauss() / Math.sqrt(h)
    this.a1 = new Float64Array(h); this.d1 = new Float64Array(h); this.a2 = new Float64Array(h); this.d2 = new Float64Array(h)
    this.y = new Float64Array(nOut); this.dz2 = new Float64Array(h); this.dz1 = new Float64Array(h)
  }
  // 从指定样本偏移开始计算网络输出并缓存激活信息。
  forward(x, xo) {
    const { p, h, nIn, nOut, a1, d1, a2, d2, y } = this
    for (let j = 0; j < h; j += 1) {
      let s = p[this.ob1 + j]
      const row = this.oW1 + j * nIn
      for (let i = 0; i < nIn; i += 1) s += p[row + i] * x[xo + i]
      const sig = 1 / (1 + Math.exp(-s))
      a1[j] = s * sig; d1[j] = sig * (1 + s * (1 - sig))
    }
    for (let j = 0; j < h; j += 1) {
      let s = p[this.ob2 + j]
      const row = this.oW2 + j * h
      for (let i = 0; i < h; i += 1) s += p[row + i] * a1[i]
      const sig = 1 / (1 + Math.exp(-s))
      a2[j] = s * sig; d2[j] = sig * (1 + s * (1 - sig))
    }
    for (let o = 0; o < nOut; o += 1) {
      let s = p[this.ob3 + o]
      const row = this.oW3 + o * h, rowA = this.oA + o * nIn
      for (let j = 0; j < h; j += 1) s += p[row + j] * a2[j]
      for (let i = 0; i < nIn; i += 1) s += p[rowA + i] * x[xo + i]
      y[o] = s
    }
    return y
  }
  // 由输出梯度反传并累积网络梯度。
  backward(x, xo, dy) {
    const { p, g, h, nIn, nOut, a1, d1, a2, d2, dz2, dz1 } = this
    dz2.fill(0)
    for (let o = 0; o < nOut; o += 1) {
      const d = dy[o]
      if (d === 0) continue
      g[this.ob3 + o] += d
      const row = this.oW3 + o * h, rowA = this.oA + o * nIn
      for (let j = 0; j < h; j += 1) { g[row + j] += d * a2[j]; dz2[j] += p[row + j] * d }
      for (let i = 0; i < nIn; i += 1) g[rowA + i] += d * x[xo + i]
    }
    dz1.fill(0)
    for (let j = 0; j < h; j += 1) {
      const d = dz2[j] * d2[j]
      if (d === 0) continue
      g[this.ob2 + j] += d
      const row = this.oW2 + j * h
      for (let i = 0; i < h; i += 1) { g[row + i] += d * a1[i]; dz1[i] += p[row + i] * d }
    }
    for (let j = 0; j < h; j += 1) {
      const d = dz1[j] * d1[j]
      if (d === 0) continue
      g[this.ob1 + j] += d
      const row = this.oW1 + j * nIn
      for (let i = 0; i < nIn; i += 1) g[row + i] += d * x[xo + i]
    }
  }
  // 前向模式：在最近一次 forward 的点上求 ∂y/∂x（nOut × nIn，归一化单位），累加到 out。
  jacobianInto(out, scale) {
    const { p, h, nIn, nOut, d1, d2 } = this
    const T1 = new Float64Array(h * nIn), T2 = new Float64Array(h * nIn)
    for (let j = 0; j < h; j += 1) for (let k = 0; k < nIn; k += 1) T1[j * nIn + k] = d1[j] * p[this.oW1 + j * nIn + k]
    for (let j = 0; j < h; j += 1) {
      const row = this.oW2 + j * h
      for (let k = 0; k < nIn; k += 1) {
        let s = 0
        for (let i = 0; i < h; i += 1) s += p[row + i] * T1[i * nIn + k]
        T2[j * nIn + k] = d2[j] * s
      }
    }
    for (let o = 0; o < nOut; o += 1) {
      const row = this.oW3 + o * h, rowA = this.oA + o * nIn
      for (let k = 0; k < nIn; k += 1) {
        let s = p[rowA + k]
        for (let j = 0; j < h; j += 1) s += p[row + j] * T2[j * nIn + k]
        out[o * nIn + k] += scale * s
      }
    }
  }
  // 按步数修正一阶、二阶矩偏差并施加权重衰减。
  adam(lr, weightDecay) {
    this.t += 1
    const b1 = 0.9, b2 = 0.999, c1 = 1 - b1 ** this.t, c2 = 1 - b2 ** this.t
    const { p, g, m, v } = this
    for (let i = 0; i < p.length; i += 1) {
      const gi = g[i] + weightDecay * p[i]
      m[i] = b1 * m[i] + (1 - b1) * gi
      v[i] = b2 * v[i] + (1 - b2) * gi * gi
      p[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8)
    }
    g.fill(0)
  }
}

// 用多个神经网络估计同景多波段响应及成员间差异。
export class SurrogateEnsemble {
  // 合并训练配置并初始化集成成员。
  constructor(nIn, nOut, config = {}) {
    this.cfg = { ...SURROGATE_DEFAULTS, ...config }
    this.nIn = nIn; this.nOut = nOut
    const rng = makeRng(this.cfg.seed)
    this.rng = rng
    this.members = Array.from({ length: Math.max(1, Math.round(this.cfg.members)) }, () => new Member(nIn, nOut, Math.max(4, Math.round(this.cfg.hidden)), rng))
    this.norm = null
  }
  // samples：{ X: Float64Array(N·nIn), Y: Float64Array(N·nOut), M: Uint8Array(N·nOut) }
  setNormalization({ X, Y, M }) {
    const { nIn, nOut } = this, N = X.length / nIn
    const xm = new Float64Array(nIn), xs = new Float64Array(nIn), ym = new Float64Array(nOut), ys = new Float64Array(nOut)
    for (let k = 0; k < nIn; k += 1) {
      let s = 0, s2 = 0
      for (let i = 0; i < N; i += 1) { const v = X[i * nIn + k]; s += v; s2 += v * v }
      xm[k] = s / N; const sd = Math.sqrt(Math.max(0, s2 / N - xm[k] ** 2)); xs[k] = sd > 1e-9 * Math.max(1, Math.abs(xm[k])) ? sd : 1
    }
    for (let o = 0; o < nOut; o += 1) {
      let s = 0, s2 = 0, c = 0
      for (let i = 0; i < N; i += 1) if (M[i * nOut + o]) { const v = Y[i * nOut + o]; s += v; s2 += v * v; c += 1 }
      ym[o] = c ? s / c : 0; const sd = c ? Math.sqrt(Math.max(0, s2 / c - ym[o] ** 2)) : 0; ys[o] = sd > 1e-12 ? sd : 1
    }
    this.norm = { xm, xs, ym, ys }
  }
  // 建立样本归一化尺度后按指定步数训练成员。
  fit(samples, steps) {
    if (!this.norm) this.setNormalization(samples)
    const { nIn, nOut } = this, { xm, xs, ym, ys } = this.norm
    const N = samples.X.length / nIn
    if (!N) return
    const Xn = new Float64Array(N * nIn), Yn = new Float64Array(N * nOut)
    for (let i = 0; i < N; i += 1) {
      for (let k = 0; k < nIn; k += 1) Xn[i * nIn + k] = (samples.X[i * nIn + k] - xm[k]) / xs[k]
      for (let o = 0; o < nOut; o += 1) Yn[i * nOut + o] = samples.M[i * nOut + o] ? (samples.Y[i * nOut + o] - ym[o]) / ys[o] : 0
    }
    const B = Math.min(N, Math.max(1, Math.round(this.cfg.batch)))
    const dy = new Float64Array(nOut)
    for (const member of this.members) {
      for (let step = 0; step < steps; step += 1) {
        const lr = this.cfg.learningRate * (0.1 + 0.45 * (1 + Math.cos(Math.PI * step / steps)))
        let count = 0
        const picks = new Int32Array(B)
        for (let b = 0; b < B; b += 1) { picks[b] = Math.min(N - 1, Math.floor(this.rng.uniform() * N)); for (let o = 0; o < nOut; o += 1) count += samples.M[picks[b] * nOut + o] }
        if (!count) continue
        for (let b = 0; b < B; b += 1) {
          const i = picks[b]
          const y = member.forward(Xn, i * nIn)
          for (let o = 0; o < nOut; o += 1) dy[o] = samples.M[i * nOut + o] ? 2 * (y[o] - Yn[i * nOut + o]) / count : 0
          member.backward(Xn, i * nIn, dy)
        }
        member.adam(lr, this.cfg.weightDecay)
      }
    }
  }
  // 原始单位的预测与（可选）∂y/∂features（nOut × nIn，原始单位）。
  predict(features, withJacobian = false) {
    const { nIn, nOut } = this, { xm, xs, ym, ys } = this.norm
    const xn = new Float64Array(nIn)
    for (let k = 0; k < nIn; k += 1) xn[k] = (features[k] - xm[k]) / xs[k]
    const y = new Float64Array(nOut)
    const J = withJacobian ? new Float64Array(nOut * nIn) : null
    const scale = 1 / this.members.length
    for (const member of this.members) {
      const out = member.forward(xn, 0)
      for (let o = 0; o < nOut; o += 1) y[o] += scale * out[o]
      if (J) member.jacobianInto(J, scale)
    }
    for (let o = 0; o < nOut; o += 1) {
      y[o] = ym[o] + ys[o] * y[o]
      if (J) for (let k = 0; k < nIn; k += 1) J[o * nIn + k] *= ys[o] / xs[k]
    }
    return { y, J }
  }
}

// ---------- 支撑区与特征 ----------
// 作用：每个 (景 s, 聚合行 k) 的支撑单元表（按 (LAI 单元, 土壤单元, Cab 单元) 合并的权重与高度加权权重）与邻域环
//   （按象限 × LAI 单元合并；象限按细像元相对支撑区中心的方位：行向 = 北→南，列向 = 西→东）。
//   op：aggregationOperator 的结果；fine：{ width, height, pixel }；cellOf(f) → { lu, su, cu, h }（细像元 f 的单元归属与冠层高度）。
export function buildSupports(op, fine, cellOf, dilate, ringPixelsMax = SURROGATE_DEFAULTS.ringPixels, wanted = null) {
  const W = fine.width, H = fine.height
  const R = Math.max(1, Math.min(ringPixelsMax, Math.ceil(Math.max(0, dilate) / fine.pixel)))
  const supports = new Map()
  op.rows.forEach((row, k) => {
    if (wanted && !wanted.has(k)) return
    const cells = new Map(), inside = new Set()
    let total = 0, r0 = Infinity, r1 = -Infinity, c0 = Infinity, c1 = -Infinity, rc = 0, cc = 0
    for (let q = 0; q < row.fine.length; q += 1) {
      const f = row.fine[q], wt = row.weight[q]
      if (!(wt > 0)) continue
      inside.add(f); total += wt
      const r = Math.floor(f / W), c = f % W
      rc += wt * r; cc += wt * c
      if (r < r0) r0 = r; if (r > r1) r1 = r; if (c < c0) c0 = c; if (c > c1) c1 = c
      const cell = cellOf(f)
      const key = `${cell.lu}|${cell.su}|${cell.cu}`
      const e = cells.get(key) || { lu: cell.lu, su: cell.su, cu: cell.cu, w: 0, wh: 0 }
      e.w += wt; e.wh += wt * cell.h
      cells.set(key, e)
    }
    if (!(total > 0)) return
    rc /= total; cc /= total
    for (const e of cells.values()) { e.w /= total; e.wh /= total }
    const ring = new Map()
    const quadrantCount = [0, 0, 0, 0]
    for (let r = Math.max(0, r0 - R); r <= Math.min(H - 1, r1 + R); r += 1) for (let c = Math.max(0, c0 - R); c <= Math.min(W - 1, c1 + R); c += 1) {
      const f = r * W + c
      if (inside.has(f)) continue
      const cell = cellOf(f)
      const dr = r - rc, dc = c - cc
      const quadrant = Math.abs(dr) >= Math.abs(dc) ? (dr < 0 ? 0 : 2) : (dc > 0 ? 1 : 3)
      const key = `${quadrant}|${cell.lu}`
      const e = ring.get(key) || { lu: cell.lu, quadrant, w: 0, wh: 0 }
      e.w += 1; e.wh += cell.h
      ring.set(key, e)
      quadrantCount[quadrant] += 1
    }
    for (const e of ring.values()) { e.w /= quadrantCount[e.quadrant]; e.wh /= quadrantCount[e.quadrant] }
    supports.set(k, { cells: [...cells.values()], ring: [...ring.values()] })
  })
  return supports
}

// 作用：特征值与对状态的稀疏导数。access：
//   L(lu, x) → [LAI, 状态下标 | −1]（LAI = exp(x[下标])，d/dx = LAI）；T(su, x) → [θ, 下标 | −1]（θ = exp(x)）；
//   C(cu, x) → [ln Cab, 下标 | −1]（ln Cab = x）；globals：状态下标数组（特征 = x[下标]）。
//   extra（可选）：(support, x, withGrad) → { f: number[extraCount], g: Map(状态下标 → ∂f/∂x)[] | null }，追加阶段专用特征
//   （热红外阶段：各组分按可见权重加权的 Planck 辐亮度），extraCount 为其个数，extraNames 为名称。
export function featurize(support, access, x, k, withGrad) {
  const G = access.globals.length
  const nF = NB + G + (access.extraCount || 0)
  const f = new Float64Array(nF)
  const g = withGrad ? Array.from({ length: nF }, () => new Map()) : null
  // 稀疏累加有有效状态索引且非零的特征导数。
  const add = (feature, index, value) => { if (index >= 0 && value !== 0) g[feature].set(index, (g[feature].get(index) || 0) + value) }
  for (const cell of support.cells) {
    const [L, li] = access.L(cell.lu, x)
    const [T, ti] = access.T(cell.su, x)
    const [C, ci] = access.C(cell.cu, x)
    const e = Math.exp(-k * L), cover = 1 - e, w = cell.w
    f[0] += w * L; f[1] += w * cover; f[2] += w * e * T; f[3] += w * T; f[4] += w * cover * C; f[5] += cell.wh * cover; f[6] += w * L * L
    if (g) {
      // ∂/∂x_L（L = e^x ⇒ dL/dx = L）
      add(0, li, w * L); add(1, li, w * k * e * L); add(2, li, -w * k * e * L * T); add(4, li, w * k * e * L * C); add(5, li, cell.wh * k * e * L)
      add(6, li, 2 * w * L * L)
      // ∂/∂x_θ（θ = e^x）；∂/∂ ln Cab
      add(2, ti, w * e * T); add(3, ti, w * T)
      add(4, ci, w * cover)
    }
  }
  for (const cell of support.ring) {
    const [L, li] = access.L(cell.lu, x)
    const e = Math.exp(-k * L)
    const q = RING0 + 2 * (cell.quadrant ?? 0)
    f[q] += cell.w * (1 - e); f[q + 1] += cell.wh * (1 - e)
    if (g) { add(q, li, cell.w * k * e * L); add(q + 1, li, cell.wh * k * e * L) }
  }
  access.globals.forEach((index, j) => { f[NB + j] = x[index]; if (g) add(NB + j, index, 1) })
  if (access.extra) {
    const ex = access.extra(support, x, withGrad)
    for (let j = 0; j < access.extraCount; j += 1) {
      f[NB + G + j] = ex.f[j]
      if (g && ex.g) for (const [u, v] of ex.g[j]) add(NB + G + j, u, v)
    }
  }
  return { f, g }
}

// ---------- 稠密线性代数 ----------
function cholesky(A) {
  const n = A.length
  const L = Array.from({ length: n }, () => new Float64Array(n))
  for (let j = 0; j < n; j += 1) {
    let d = A[j][j]
    for (let k = 0; k < j; k += 1) d -= L[j][k] * L[j][k]
    if (!(d > 0)) throw new Error('法方程不正定')
    L[j][j] = Math.sqrt(d)
    for (let i = j + 1; i < n; i += 1) {
      let s = A[i][j]
      for (let k = 0; k < j; k += 1) s -= L[i][k] * L[j][k]
      L[i][j] = s / L[j][j]
    }
  }
  return L
}
// 用三角因子依次做前代与回代。
function solve(L, b) {
  const n = L.length, y = new Float64Array(n), x = new Float64Array(n)
  for (let i = 0; i < n; i += 1) { let s = b[i]; for (let k = 0; k < i; k += 1) s -= L[i][k] * y[k]; y[i] = s / L[i][i] }
  for (let i = n - 1; i >= 0; i -= 1) { let s = y[i]; for (let k = i + 1; k < n; k += 1) s -= L[k][i] * x[k]; x[i] = s / L[i][i] }
  return x
}

// ---------- 反演驱动（光学阶段 A 与 EB 阶段共用） ----------
// a：{
//   n, x0（背景状态，已跑过引擎）, initial（背景运行结果 { y }）, bounds(u) → [lo, hi]（状态空间）, designSd（Float64Array）,
//   m, yObs, w, rowRef[i] = { s, out, k }, scenes：[{ nOut, supports（buildSupports 的结果） }], access（featurize 用）,
//   cost(x, y) → { total, observation, background }, priorGrad(x) → Float64Array（B⁻¹(x − μ)）, priorHessianAdd(H),
//   realized(u, v)（引擎实际用到的状态值，缺省恒等，用于核对）, checkStep（Float64Array，核对扰动幅度）,
//   engine(x, tag) → { ok, y, aborted, budget, reason, … }, canRun(evaluations) → bool, onAccept(x, run, cost),
//   observationSigma（中位观测 σ，留出检验用）, config（SURROGATE_DEFAULTS 的覆盖）, log, warnings, signal, label }
// 返回 { ok, x, run, cost, J（稀疏行，J.complete 表示核对通过）, stop, iterations, history, info } 或
//   { ok: false, fallback: true, reason, best: { x, run, cost } | null, info, aborted?, budget? }
export async function surrogateRetrieval(a) {
  const cfg = { ...SURROGATE_DEFAULTS, ...(a.config || {}) }
  const log = a.log || (() => {})
  const label = a.label || '代理'
  const { n, m, yObs, w, rowRef, scenes, access } = a
  const started = Date.now()
  const rng = makeRng(cfg.seed + 101)
  const nF = NB + access.globals.length + (access.extraCount || 0)
  // realizeState(x)：引擎实际用到的状态（缺省恒等；光学阶段土壤含水量按 BSM 光谱量化级取整）。
  const realizeState = a.realizeState || ((v) => v)
  const info = { method: 'neural-surrogate', features: [...BASE_FEATURES, ...access.globals.map((u) => `state[${u}]`), ...(access.extraNames || [])], members: cfg.members, hidden: cfg.hidden,
    designRuns: 0, engineRuns: 0, samples: 0, holdout: null, check: null, trustRegion: [], fallbackReason: null }
  // (景, 行) → 观测向量下标与输出号。
  const groups = new Map()
  rowRef.forEach((ref, i) => {
    const key = `${ref.s}:${ref.k}`
    let g = groups.get(key)
    if (!g) { g = { s: ref.s, k: ref.k, rows: [], outs: [] }; groups.set(key, g) }
    g.rows.push(i); g.outs.push(ref.out)
  })
  const groupList = [...groups.values()].filter((g) => scenes[g.s].supports.has(g.k))
  if (!groupList.length) return { ok: false, fallback: true, reason: '没有可建代理的观测像元', best: null, info }
  const models = scenes.map((sc, s) => new SurrogateEnsemble(nF, sc.nOut, { ...cfg, seed: cfg.seed + 17 * s }))
  const data = scenes.map(() => ({ X: [], Y: [], M: [], run: [] }))
  // 按观测分组保存本次引擎评估的特征和目标。
  const addSamples = (x, y, runId) => {
    for (const g of groupList) {
      const { f } = featurize(scenes[g.s].supports.get(g.k), access, x, cfg.k, false)
      const Y = new Float64Array(scenes[g.s].nOut), M = new Uint8Array(scenes[g.s].nOut)
      g.rows.forEach((i, j) => { if (Number.isFinite(y[i])) { Y[g.outs[j]] = y[i]; M[g.outs[j]] = 1 } })
      const d = data[g.s]
      d.X.push(...f); d.Y.push(...Y); d.M.push(...M); d.run.push(runId)
      info.samples += 1
    }
  }
  // 打包指定景的训练数据，允许留出一次运行做验证。
  const packed = (s, excludeRun = null) => {
    const d = data[s], nOut = scenes[s].nOut
    const keep = d.run.map((r, i) => (r === excludeRun ? -1 : i)).filter((i) => i >= 0)
    const X = new Float64Array(keep.length * nF), Y = new Float64Array(keep.length * nOut), M = new Uint8Array(keep.length * nOut)
    keep.forEach((i, j) => {
      for (let q = 0; q < nF; q += 1) X[j * nF + q] = d.X[i * nF + q]
      for (let o = 0; o < nOut; o += 1) { Y[j * nOut + o] = d.Y[i * nOut + o]; M[j * nOut + o] = d.M[i * nOut + o] }
    })
    return { X, Y, M }
  }
  // 把各景代理预测映回观测向量，并按需计算梯度。
  const predictAll = (x, withGrad) => {
    const yS = new Float64Array(m).fill(NaN)
    const J = withGrad ? Array.from({ length: m }, () => new Map()) : null
    for (const g of groupList) {
      const { f, g: grads } = featurize(scenes[g.s].supports.get(g.k), access, x, cfg.k, withGrad)
      const { y, J: dy } = models[g.s].predict(f, withGrad)
      g.rows.forEach((i, j) => {
        const o = g.outs[j]
        yS[i] = y[o]
        if (!J) return
        const row = J[i]
        for (let q = 0; q < nF; q += 1) {
          const c = dy[o * nF + q]
          if (c === 0) continue
          for (const [u, v] of grads[q]) row.set(u, (row.get(u) || 0) + c * v)
        }
      })
    }
    return { yS, J }
  }
  const evaluations = []
  // weight：样本复制次数（本地增训样本加权，让代理在当前解附近更准）。
  const record = (x, run, tag, weight = 1) => {
    const cost = a.cost(x, run.y)
    evaluations.push({ x: Float64Array.from(x), run, cost, tag })
    // 训练特征用引擎实际用到的状态（如按光谱量化级取整的土壤含水量），代理学到的是引擎的真实响应。
    const xr = realizeState(x)
    for (let c = 0; c < Math.max(1, Math.round(weight)); c += 1) addSamples(xr, run.y, evaluations.length - 1)
    info.engineRuns += 1
    return cost
  }
  // 从已评估状态中选择总代价最小者。
  const bestEval = () => evaluations.reduce((b, e) => (!b || e.cost.total < b.cost.total ? e : b), null)
  // 保存代理降级原因及耗时，将控制权交还调用方。
  const fail = (reason, extra = {}) => {
    info.fallbackReason = reason
    info.seconds = (Date.now() - started) / 1000
    const best = bestEval()
    return { ok: false, fallback: true, reason, best: best ? { x: best.x, run: best.run, cost: best.cost } : null, info, ...extra }
  }
  record(a.x0, a.initial, 'background')

  // 1) 分层设计运行：每个单元在 ±√3·sd（与 sd 同方差的均匀分布）内分 K 层，层序逐单元随机排列。
  const K = Math.max(2, Math.round(cfg.designRuns))
  if (!a.canRun(K + 2)) return fail(`预算不足以训练代理（需要约 ${K + 2} 次正演）`, { budget: true })
  const strata = Array.from({ length: n }, () => {
    const order = Array.from({ length: K }, (_, j) => j)
    for (let j = K - 1; j > 0; j -= 1) { const r = Math.floor(rng.uniform() * (j + 1)); [order[j], order[r]] = [order[r], order[j]] }
    return order.map((j) => Math.sqrt(3) * (2 * (j + rng.uniform()) / K - 1))
  })
  for (let j = 0; j < K; j += 1) {
    if (a.signal?.aborted) return fail('已停止', { aborted: true })
    const x = Float64Array.from(a.x0, (v, u) => { const [lo, hi] = a.bounds(u); return Math.max(lo, Math.min(hi, v + a.designSd[u] * strata[u][j])) })
    const r = await a.engine(x, `sur-design-${String(j + 1).padStart(2, '0')}`)
    if (!r.ok) {
      if (r.aborted) return fail('已停止', { aborted: true })
      if (r.budget) return fail(r.reason, { budget: true })
      a.warnings?.push(`${label}：设计运行 ${j + 1} 失败（${r.reason}），跳过`)
      continue
    }
    record(x, r, `design-${j + 1}`)
    info.designRuns += 1
  }
  if (evaluations.length < 4) return fail(`有效设计运行太少（${evaluations.length - 1} 次）`)

  // 2) 留出最后一次设计运行检验，然后合并增训。
  const holdoutRun = evaluations.length - 1
  const holdout = { r2: [], rmse: [] }
  scenes.forEach((sc, s) => {
    const train = packed(s, holdoutRun)
    models[s].setNormalization(train)
    models[s].fit(train, cfg.steps)
  })
  const hx = evaluations[holdoutRun].x, hy = evaluations[holdoutRun].run.y
  const { yS: hPred } = predictAll(hx, false)
  scenes.forEach((sc, s) => {
    for (let o = 0; o < sc.nOut; o += 1) {
      const idx = rowRef.map((ref, i) => (ref.s === s && ref.out === o && Number.isFinite(hy[i]) && Number.isFinite(hPred[i]) ? i : -1)).filter((i) => i >= 0)
      if (idx.length < 2) continue
      const mean = idx.reduce((t, i) => t + hy[i], 0) / idx.length
      let se = 0, sv = 0
      for (const i of idx) { se += (hPred[i] - hy[i]) ** 2; sv += (hy[i] - mean) ** 2 }
      holdout.rmse.push(Math.sqrt(se / idx.length)); holdout.r2.push(sv > 0 ? 1 - se / sv : (se === 0 ? 1 : 0))
    }
  })
  // 排序求中位数，无样本时返回 NaN。
  const median = (v) => { if (!v.length) return NaN; const s = [...v].sort((p, q) => p - q); return s[Math.floor(s.length / 2)] }
  info.holdout = { medianR2: median(holdout.r2), medianRmse: median(holdout.rmse), observationSigma: a.observationSigma ?? null }
  for (let s = 0; s < scenes.length; s += 1) models[s].fit(packed(s), cfg.refitSteps)
  const passed = info.holdout.medianR2 >= cfg.minR2 || (Number.isFinite(a.observationSigma) && info.holdout.medianRmse <= a.observationSigma)
  log(`${label}：${info.designRuns} 次设计运行、${info.samples} 条样本；留出检验 R² 中位 ${Number(info.holdout.medianR2).toFixed(3)}，RMSE 中位 ${Number(info.holdout.medianRmse).toExponential(2)}`)
  if (!passed) {
    if (!cfg.required) return fail(`代理留出检验未过（R² 中位 ${Number(info.holdout.medianR2).toFixed(2)} < ${cfg.minR2}）`)
    // 只用代理（required）：不回退，继续用引擎校正 + 割线校正求解，结果标低技能。
    info.lowSkill = true
    a.warnings?.push(`${label}：代理留出检验偏低（R² 中位 ${Number(info.holdout.medianR2).toFixed(2)}），继续以引擎校正求解，结果标 surrogate-low-skill`)
  }

  // 3) 引擎校正的信赖域迭代。
  let best = bestEval()
  let r = cfg.trustRegion
  let stop = 'max-iterations', iterations = 0
  const history = []
  const innerIterations = n > 400 ? Math.min(cfg.innerIterations, 6) : cfg.innerIterations
  // 计算两个向量的最大分量绝对差。
  const maxAbs = (p, q) => { let s = 0; for (let u = 0; u < p.length; u += 1) s = Math.max(s, Math.abs(p[u] - q[u])); return s }
  // 割线校正：在 x_k 附近已跑过的引擎运行上拟合 C，使 y_s(x) + bias + C(x − x_k) 的梯度贴合引擎（逐行岭回归，只用代理雅可比的非零列）。
  const secantOf = (anchor, ySk, Jsk, exclude = null) => {
    const near = evaluations.filter((e) => e !== anchor && e !== exclude && maxAbs(e.x, anchor.x) <= cfg.secantRadius && maxAbs(e.x, anchor.x) > 1e-6)
    if (!near.length) return { C: null, count: 0 }
    const D = near.map((e) => Float64Array.from(e.x, (v, u) => v - anchor.x[u]))
    const R = near.map((e) => { const { yS } = predictAll(e.x, false); return Float64Array.from(e.run.y, (v, i) => (v - anchor.run.y[i]) - (yS[i] - ySk[i])) })
    const C = Array.from({ length: m }, () => new Map())
    for (let i = 0; i < m; i += 1) {
      const cols = [...Jsk[i].keys()]
      const p = cols.length
      if (!p) continue
      const A = Array.from({ length: p }, () => new Float64Array(p)), b = new Float64Array(p)
      let used = 0
      near.forEach((_, e) => {
        const res = R[e][i]
        if (!Number.isFinite(res)) return
        used += 1
        for (let q = 0; q < p; q += 1) {
          const dq = D[e][cols[q]]
          b[q] += dq * res
          for (let t = 0; t < p; t += 1) A[q][t] += dq * D[e][cols[t]]
        }
      })
      if (!used) continue
      let trace = 0
      for (let q = 0; q < p; q += 1) trace += A[q][q]
      if (!(trace > 0)) continue
      const ridge = cfg.secantRidge * trace / p + 1e-12
      for (let q = 0; q < p; q += 1) A[q][q] += ridge
      let c
      try { c = solve(cholesky(A), b) } catch { continue }
      cols.forEach((u, q) => { if (Number.isFinite(c[q]) && c[q] !== 0) C[i].set(u, c[q]) })
    }
    return { C, count: near.length }
  }
  // 在稀疏雅可比中累加局地修正。
  const addCorrection = (J, C) => {
    if (!C) return J
    J.forEach((row, i) => { for (const [u, c] of C[i]) row.set(u, (row.get(u) || 0) + c) })
    return J
  }
  // 本地增训：在当前解周围跑几次随机符号扰动（加权进训练集，也供割线校正使用）。
  let localRounds = 0
  // 围绕当前估计补充真实引擎样本进行局地细化。
  const localRefine = async () => {
    const runsWanted = Math.max(1, Math.round(cfg.localRuns))
    let added = 0
    for (let j = 0; j < runsWanted; j += 1) {
      if (a.signal?.aborted || !a.canRun(2)) break
      const xp = Float64Array.from(best.x, (v, u) => {
        const [lo, hi] = a.bounds(u)
        const h = Math.max(cfg.probeStep, 0.5 * (a.checkStep?.[u] || 0))
        return Math.max(lo, Math.min(hi, v + (rng.uniform() < 0.5 ? -1 : 1) * h * (0.5 + rng.uniform())))
      })
      const run = await a.engine(xp, `sur-local-${localRounds}-${j + 1}`)
      if (!run.ok) { if (run.aborted || run.budget) break; continue }
      record(xp, run, `local-${localRounds}-${j + 1}`, cfg.localWeight)
      added += 1
    }
    if (added) {
      for (let s = 0; s < scenes.length; s += 1) models[s].fit(packed(s), cfg.refitSteps)
      const candidate = bestEval()
      if (candidate !== best) { best = candidate; a.onAccept?.(best.x, best.run, best.cost) }
    }
    info.localRuns = (info.localRuns || 0) + added
    return added
  }
  // 由代理雅可比构造加权正规矩阵。
  const normal = (J) => {
    const H = Array.from({ length: n }, () => new Float64Array(n))
    J.forEach((row, i) => { const entries = [...row.entries()]; for (const [p, vp] of entries) for (const [q, vq] of entries) H[p][q] += vp * w[i] * vq })
    a.priorHessianAdd(H)
    return H
  }
  // 修正后的代理：y_c(x) = y_s(x) + bias + C(x − x_k)。
  const corrected = (x, yS, bias, C, xk) => {
    const y = Float64Array.from(yS, (v, i) => v + bias[i])
    if (C) for (let i = 0; i < m; i += 1) for (const [u, c] of C[i]) y[i] += c * (x[u] - xk[u])
    return a.cost(x, y).total
  }
  // 在给定信赖域内求解带偏差及导数校正的代理子问题。
  const innerSolve = (xk, bias, C, radius) => {
    const lo = Float64Array.from(xk, (v, u) => Math.max(a.bounds(u)[0], v - radius)), hi = Float64Array.from(xk, (v, u) => Math.min(a.bounds(u)[1], v + radius))
    let x = Float64Array.from(xk), lambda = 1e-3
    let { yS, J } = predictAll(x, true)
    addCorrection(J, C)
    let c = corrected(x, yS, bias, C, xk)
    const c0 = c
    for (let it = 0; it < innerIterations; it += 1) {
      const g = a.priorGrad(x)
      const yc = Float64Array.from(yS, (v, i) => v + bias[i])
      if (C) for (let i = 0; i < m; i += 1) for (const [u, cc] of C[i]) yc[i] += cc * (x[u] - xk[u])
      J.forEach((row, i) => { const res = w[i] * (yc[i] - yObs[i]); for (const [u, d] of row) g[u] += d * res })
      const H = normal(J)
      let moved = false
      for (let tries = 0; tries < 8; tries += 1) {
        let delta
        try { delta = solve(cholesky(H.map((row, p) => Float64Array.from(row, (v, q) => (p === q ? v * (1 + lambda) + 1e-12 : v)))), Float64Array.from(g, (v) => -v)) } catch { lambda *= 10; continue }
        const xn = Float64Array.from(x, (v, u) => Math.max(lo[u], Math.min(hi[u], v + delta[u])))
        if (Math.max(...xn.map((v, u) => Math.abs(v - x[u]))) < 1e-5) { tries = 99; break }
        const { yS: yn } = predictAll(xn, false)
        const cn = corrected(xn, yn, bias, C, xk)
        if (cn < c) { x = xn; c = cn; lambda = Math.max(1e-6, lambda / 3); moved = true; break }
        lambda *= 4
      }
      if (!moved) break
      ;({ yS, J } = predictAll(x, true))
      addCorrection(J, C)
    }
    return { x, predictedDecrease: c0 - c }
  }
  let secantCount = 0
  while (iterations < Math.max(1, Math.round(cfg.maxIterations))) {
    if (a.signal?.aborted) { stop = 'stopped'; break }
    if (!a.canRun(1)) { stop = 'max-runs'; break }
    const { yS, J: Jsk } = predictAll(best.x, true)
    const bias = Float64Array.from(best.run.y, (v, i) => v - yS[i])
    const { C, count } = secantOf(best, yS, Jsk)
    secantCount = count
    const { x: proposal, predictedDecrease } = innerSolve(best.x, bias, C, r)
    // 试探点取到引擎的量化格点上：代理看到的状态 = 引擎实际用到的状态（否则土壤小步在引擎里被取整成 0 或一整级）。
    const realized = realizeState(proposal)
    for (let u = 0; u < n; u += 1) { const [lo, hi] = a.bounds(u); proposal[u] = Math.max(lo, Math.min(hi, realized[u])) }
    const step = Math.max(...proposal.map((v, u) => Math.abs(v - best.x[u])))
    if (step < 1e-3) {
      // 修正后的代理在 x_k 已是驻点：若还没有割线校正（梯度只是代理的），先本地增训再判断。
      if (!count && localRounds < cfg.localRounds) { localRounds += 1; if (await localRefine()) { r = cfg.trustRegion; continue } }
      stop = 'converged'; break
    }
    iterations += 1
    const run = await a.engine(proposal, `sur-iter-${String(iterations).padStart(2, '0')}`)
    if (!run.ok) {
      if (run.aborted) { stop = 'stopped'; break }
      if (run.budget) { stop = 'max-runs'; break }
      a.warnings?.push(`${label}：第 ${iterations} 步引擎运行失败（${run.reason}），缩小信赖域`)
      r /= 2
      history.push({ iteration: iterations, failed: run.reason, trustRegion: r })
      if (r < cfg.minTrustRegion) { stop = 'stalled'; break }
      continue
    }
    const cost = record(proposal, run, `iter-${iterations}`)
    for (let s = 0; s < scenes.length; s += 1) models[s].fit(packed(s), cfg.refitSteps)
    const accepted = cost.total < best.cost.total
    const actual = best.cost.total - cost.total
    const rho = predictedDecrease > 0 ? actual / predictedDecrease : 0
    history.push({ iteration: iterations, cost: cost.total, accepted, rho, trustRegion: r, maxStep: step })
    log(`${label}第 ${iterations} 步：J = ${cost.total.toFixed(1)} ${accepted ? '接受' : '拒绝'}（ρ = ${rho.toFixed(2)}，信赖域 ${r.toFixed(3)}，最大步长 ${step.toFixed(3)}）`)
    info.trustRegion.push(r)
    if (accepted) {
      const relative = actual / Math.max(best.cost.total, 1e-12)
      best = evaluations[evaluations.length - 1]
      a.onAccept?.(best.x, best.run, best.cost)
      if (step >= 0.9 * r && rho > 0.25) r = Math.min(cfg.maxTrustRegion, 2 * r)
      else if (rho < 0.25) r /= 2
      if (relative < 1e-3) { stop = 'converged'; break }
    } else {
      r /= 2
      // 信赖域缩到下限仍找不到下降步：修正后的代理梯度与引擎仍不符（2026-12-18 林分 OSSE）。
      //   本地增训（加权样本 + 更多割线点）后重置信赖域；轮数用完才判 stalled。
      if (r < cfg.minTrustRegion) {
        if (localRounds < cfg.localRounds && a.canRun(2)) {
          localRounds += 1
          log(`${label}：信赖域塌缩，本地增训第 ${localRounds} 轮`)
          if (await localRefine()) { r = cfg.trustRegion / 2; continue }
        }
        stop = 'stalled'; break
      }
    }
  }

  // 4) 最终雅可比（代理自动微分 + 割线校正）与一次独立的引擎核对（核对运行不参与拟合）。
  const { yS: yFinal, J } = predictAll(best.x, true)
  const finalSecant = secantOf(best, yFinal, J)
  addCorrection(J, finalSecant.C)
  info.secantRuns = finalSecant.count
  info.localRounds = localRounds
  J.complete = false
  if (stop !== 'stopped' && a.canRun(1)) {
    const delta = Float64Array.from({ length: n }, (_, u) => (rng.uniform() < 0.5 ? -1 : 1) * a.checkStep[u])
    const xp = Float64Array.from(best.x, (v, u) => { const [lo, hi] = a.bounds(u); return Math.max(lo, Math.min(hi, v + delta[u])) })
    const run = await a.engine(xp, 'sur-check')
    if (run.ok) {
      const realized = a.realized || ((u, v) => v)
      let num = 0, den = 0
      for (let i = 0; i < m; i += 1) {
        let pred = 0
        for (const [u, d] of J[i]) pred += d * (realized(u, xp[u]) - realized(u, best.x[u]))
        const actual = run.y[i] - best.run.y[i]
        if (!Number.isFinite(actual)) continue
        num += w[i] * (pred - actual) ** 2; den += w[i] * actual ** 2
      }
      const relativeError = den > 0 ? Math.sqrt(num / den) : 0
      info.check = { relativeError, limit: cfg.checkLimit, passed: relativeError <= cfg.checkLimit }
      J.complete = info.check.passed
      info.engineRuns += 1
    } else info.check = { relativeError: null, passed: false, reason: run.reason }
  } else info.check = { relativeError: null, passed: false, reason: stop === 'stopped' ? '已停止' : '预算不足，未核对' }
  log(`${label}：${stop}，引擎 ${info.engineRuns} 次；雅可比核对 ${info.check.relativeError === null ? `未完成（${info.check.reason}）` : `${(100 * info.check.relativeError).toFixed(1)}%（上限 ${(100 * cfg.checkLimit).toFixed(0)}%）`}`)
  info.seconds = (Date.now() - started) / 1000
  info.stop = stop
  return { ok: true, x: best.x, run: best.run, cost: best.cost, J, stop, iterations, history, info }
}
