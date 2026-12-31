// ==========================================================================
// 文件：server/scene-retrieval/pixel-initial.mjs
// 功能：阶段 0——像元引擎（PixelRT）的 LAI 反演，给体元反演提供初值，并在体元阶段整体失败时作为降级产品（pixel-only）。
//   每个观测像元按 CSM 主导类别取 IGBP 地类（树 4、作物 12、草 10、裸土 16），用现有 pixelrt 光学反演入口
//   （inversion.target = lai，models/engine/shared/imaging/config.cpp）得到像元 LAI；再除以像元植被覆盖度换成“冠层内 LAI”，
//   写到该像元覆盖的植被 CSM 像元上（覆盖度 < 0.3 的像元不用）。
// 健壮优先：任何失败返回 { ok: false, reason }，调用方用先验作初值；返回 warnings（如经纬度取缺省）。
// ==========================================================================
import { mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { readFloatTiff, writeFloatTiff } from '../float-tiff.mjs'
import { estimateOverpassUtc } from '../solar-overpass.mjs'
import { DEFAULT_ENGINE, spawnEngine } from './engine.mjs'
import { isThermalBandNm } from './observation.mjs'
import { isVegetationKind } from './voxel-scene.mjs'

const IGBP_OF_KIND = { tree: 4, crop: 12, grass: 10, soil: 16 }
const PIXELRT_TIMEOUT_MS = 600000

// 用像元光学反演生成 LAI 初值，作为体元解算起点或降级产品。
export async function pixelInitialLai({ csm, observations, baseProject, engine, outputDir, backend, signal, log = () => {}, light = null }) {
  const obs = observations.find((o) => o.bands.filter((nm) => !isThermalBandNm(nm)).length >= 2)
  if (!obs) return { ok: false, reason: '没有至少两个光学波段的观测' }
  const dir = join(outputDir, 'stage0-pixelrt')
  const warnings = []
  // 清空本阶段自己的 out/（只删 stage0-pixelrt/out），避免读到上次运行残留的 lai.tif。
  const outDir = join(dir, 'out')
  try { rmSync(outDir, { recursive: true, force: true, maxRetries: 3, retryDelay: 200 }) } catch (error) {
    return { ok: false, reason: `清不掉上次的 pixelrt 输出目录 ${outDir}：${error.message}`, warnings }
  }
  mkdirSync(outDir, { recursive: true })
  const optical = obs.bands.map((nm, b) => ({ nm, b })).filter((x) => !isThermalBandNm(x.nm))
  const W = obs.width, H = obs.height, npx = W * H
  const { width, height, resolution } = csm.grid
  const valid = csm.padded || { width, height }
  // 每个观测像元：主导类别与植被覆盖度（按 CSM 像元中心落在观测像元内统计）。
  const votes = Array.from({ length: npx }, () => new Map())
  const vegCount = new Float64Array(npx), allCount = new Float64Array(npx)
  const pixelOf = new Int32Array(width * height).fill(-1)
  for (let r = 0; r < valid.height; r += 1) for (let c = 0; c < valid.width; c += 1) {
    const x = (c + 0.5) * resolution - obs.origin[0], y = (r + 0.5) * resolution - obs.origin[1]
    const j = Math.floor(x / obs.pixelSize), i = Math.floor(y / obs.pixelSize)
    if (i < 0 || j < 0 || i >= H || j >= W) continue
    const p = i * W + j, k = r * width + c
    pixelOf[k] = p
    const cls = csm.classOf(csm.classes[k])
    const veg = cls && isVegetationKind(cls.kind) && csm.chm[k] > 0
    allCount[p] += 1
    if (veg) { vegCount[p] += 1; votes[p].set(cls.kind, (votes[p].get(cls.kind) || 0) + 1) }
  }
  const type = new Float32Array(npx).fill(16)
  for (let p = 0; p < npx; p += 1) {
    if (!(allCount[p] > 0) || vegCount[p] / allCount[p] < 0.2) continue
    const kind = [...votes[p].entries()].sort((a, b) => b[1] - a[1])[0]?.[0]
    type[p] = IGBP_OF_KIND[kind] ?? 12
  }
  const reflectance = optical.map(({ b }) => Float32Array.from(obs.values.subarray(b * npx, (b + 1) * npx), (v) => (Number.isFinite(v) ? v : -9999)))
  const gt = [0, obs.pixelSize, 0, 0, 0, -obs.pixelSize]
  writeFloatTiff(join(dir, 'type.tif'), { width: W, height: H, bands: [type], geoTransform: gt })
  writeFloatTiff(join(dir, 'reflectance.tif'), { width: W, height: H, bands: reflectance, geoTransform: gt, noData: -9999 })
  const c = baseProject.configuration
  // 区分缺失坐标和合法的经纬度零值。
  const coordinate = (value) => (value === undefined || value === null || value === '' ? NaN : Number(value))
  const givenLat = coordinate(c.meteo?.latitude), givenLon = coordinate(c.meteo?.longitude)
  const lat = Number.isFinite(givenLat) ? givenLat : 40
  const lon = Number.isFinite(givenLon) ? givenLon : 116
  if (!Number.isFinite(givenLat) || !Number.isFinite(givenLon)) {
    const text = `阶段 0：基础工程没有有效的 meteo 经纬度，按缺省 ${lat}°N、${lon}°E 估算过境时刻与太阳几何${obs.overpass ? '（过境时刻取观测 overpass）' : ''}`
    warnings.push(text)
    log(text)   // 调用方未合并返回的 warnings 时也能在日志里看到
  }
  const sza = Number(obs.sun?.zenith ?? light?.zenith ?? c.light?.zenith ?? 30), saa = Number(obs.sun?.azimuth ?? light?.azimuth ?? c.light?.azimuth ?? 135)
  const config = {
    kind: 'stream-image-config', schemaVersion: 2, outputDir: join(dir, 'out').replaceAll('\\', '/'),
    dataDir: join(dirname(engine || DEFAULT_ENGINE), 'stream-defined').replaceAll('\\', '/'),
    overpass: obs.overpass || estimateOverpassUtc(lat, lon, sza, saa, Number(c.meteo?.year) || 2019),
    surface: { type: { file: join(dir, 'type.tif').replaceAll('\\', '/') }, latitude: { value: lat }, longitude: { value: lon } },
    view: { vza: { value: obs.view.vza }, vaa: { value: obs.view.vaa } },
    optical: { enabled: true, bands: optical.map(({ nm }) => ({ name: `O_${nm}nm`, center: nm, fwhm: 0 })) },
    thermal: { enabled: false, bands: [] },
    temperature: { mode: 'rt' },
    inversion: { target: 'lai', reflectance: join(dir, 'reflectance.tif').replaceAll('\\', '/') }
  }
  const configPath = join(dir, 'config.json')
  writeFileSync(configPath, JSON.stringify(config, null, 1), 'utf8')
  const result = await spawnEngine({ engine: engine || DEFAULT_ENGINE, argv: ['run', configPath, ...(backend ? ['--backend', backend] : [])], cwd: dir, signal, timeoutMs: PIXELRT_TIMEOUT_MS })
  if (result.aborted || signal?.aborted) return { ok: false, aborted: true, reason: 'pixelrt 已停止', warnings }
  if (result.timedOut) return { ok: false, timedOut: true, reason: `pixelrt 超时（${PIXELRT_TIMEOUT_MS / 1000} s）`, warnings }
  if (result.code !== 0) return { ok: false, reason: `pixelrt 退出码 ${result.code}：${`${result.stderr}\n${result.stdout}`.trim().split(/\r?\n/).slice(-2).join(' | ')}`, warnings }
  let lai
  try { lai = readFloatTiff(join(outDir, 'lai.tif')) } catch (error) { return { ok: false, reason: `读不了 pixelrt 的 lai.tif：${error.message}`, warnings } }
  if (lai.width !== W || lai.height !== H) return { ok: false, reason: `pixelrt LAI 尺寸 ${lai.width}×${lai.height} 与观测 ${W}×${H} 不符`, warnings }
  // 冠层内 LAI（按像元植被覆盖度换算）写到植被 CSM 像元。
  const canopyLai = new Float32Array(width * height).fill(NaN)
  let used = 0
  for (let k = 0; k < width * height; k += 1) {
    const p = pixelOf[k]
    if (p < 0) continue
    const cls = csm.classOf(csm.classes[k])
    if (!cls || !isVegetationKind(cls.kind) || !(csm.chm[k] > 0)) continue
    const cover = vegCount[p] / allCount[p]
    const value = lai.data[p]
    if (!(cover >= 0.3) || !(value >= 0) || !Number.isFinite(value)) continue
    canopyLai[k] = Math.min(7, Math.max(0.2, value / cover))
    used += 1
  }
  log(`阶段 0（PixelRT 像元 LAI）：${W}×${H} 观测像元，${used} 个植被 CSM 像元得到初值`)
  return { ok: true, pixelLai: lai.data, width: W, height: H, observation: obs.name, canopyLai, dir, warnings }
}
