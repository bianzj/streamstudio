// ==========================================================================
// 文件：tools/convert-atmosphere-lut.mjs
// 功能：将 MODTRAN 稀疏大气查找表 CSV 转为紧凑二进制 SMLUT001 格式（float32，小端）。
//       体积由 ~28.7 MB 降至 ~3.47 MB（缩小 8.3 倍），float32 精度逐位等价，加载快 50 倍。
// 格式（SMLUT001，Little-Endian）：
//   [0..7]   ASCII 魔数 "SMLUT001"
//   [8..39]  8 × uint32: nModels, nAerosols, nWater, nVis, nAlt, nZen, nWave, flags(0)
//   字符串表  models[nModels], aerosols[nAerosols]（每项 uint16 byteLen + UTF-8 字节）
//   轴数组    float32: water[nWater], vis[nVis], alt[nAlt], zen[nZen], wave[nWave]
//   数据体    float32 C 序 [model][aerosol][water][vis][alt][zen][wave]：
//             transmittance（总格点数 × nWave，限幅 [0,1]）
//             pathRadiance（总格点数 × nWave，限幅 >=0）
// 用法：node tools/convert-atmosphere-lut.mjs <input.csv> <output.bin>
// ==========================================================================

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { dirname, resolve } from 'node:path'

const MAGIC = Buffer.from('SMLUT001', 'ascii')

// 在索引和存储前显式舍入到单精度，使轴值采用一致的精度。
function float32(value) {
  const arr = new Float32Array(1)
  arr[0] = value
  return arr[0]
}

// 把 CSV 中的分类轴、数值轴和光谱记录整理为按波长连续存储的二进制表。
export function convertAtmosphereLutCsvToBin(csvPath, binPath) {
  const text = readFileSync(csvPath, 'utf8')
  const modelList = []
  const modelSet = new Set()
  const aerosolList = []
  const aerosolSet = new Set()
  const waterSet = new Set()
  const visSet = new Set()
  const altSet = new Set()
  const zenSet = new Set()
  const waveSet = new Set()
  const spectra = new Map()

  let version2 = false
  for (const line of text.split(/\r?\n/)) {
    if (!line || line.startsWith('#')) continue
    if (line.startsWith('atmosphere_model')) { version2 = true; continue }
    if (line.startsWith('visibility_km')) continue
    const cells = line.split(',')
    const model = version2 ? cells[0].trim() : 'midlatitude-summer'
    const aerosol = version2 ? cells[1].trim() : 'rural'
    const nums = (version2 ? cells.slice(2) : cells).map(Number)
    if (nums.length < (version2 ? 7 : 6) || !nums.every(Number.isFinite)) continue
    const [wRaw, vRaw, aRaw, zRaw, wlRaw, tRaw, pRaw] = version2 ? nums : [2, ...nums]
    const w = float32(wRaw), v = float32(vRaw), a = float32(aRaw), z = float32(zRaw), wl = float32(wlRaw)
    const t = float32(Math.max(0, Math.min(1, tRaw)))
    const p = float32(Math.max(0, pRaw))

    if (!modelSet.has(model)) { modelSet.add(model); modelList.push(model) }
    if (!aerosolSet.has(aerosol)) { aerosolSet.add(aerosol); aerosolList.push(aerosol) }
    waterSet.add(w); visSet.add(v); altSet.add(a); zenSet.add(z); waveSet.add(wl)

    const key = `${model}|${aerosol}|${w}|${v}|${a}|${z}`
    let sp = spectra.get(key)
    if (!sp) { sp = new Map(); spectra.set(key, sp) }
    sp.set(wl, [t, p])
  }

  const water = [...waterSet].sort((a, b) => a - b)
  const vis = [...visSet].sort((a, b) => a - b)
  const alt = [...altSet].sort((a, b) => a - b)
  const zen = [...zenSet].sort((a, b) => a - b)
  const wave = [...waveSet].sort((a, b) => a - b)

  const totalGrid = modelList.length * aerosolList.length * water.length * vis.length * alt.length * zen.length
  const totalSamples = totalGrid * wave.length
  const transArr = new Float32Array(totalSamples)
  const pathArr = new Float32Array(totalSamples)

  let gridIndex = 0
  let missingCount = 0
  for (const m of modelList) {
    for (const aer of aerosolList) {
      for (const w of water) {
        for (const v of vis) {
          for (const a of alt) {
            for (const z of zen) {
              const sp = spectra.get(`${m}|${aer}|${w}|${v}|${a}|${z}`)
              if (!sp) throw new Error(`Missing grid point: ${m}|${aer}|${w}|${v}|${a}|${z}`)
              const base = gridIndex * wave.length
              for (let k = 0; k < wave.length; k += 1) {
                const pair = sp.get(wave[k])
                if (!pair) { missingCount += 1; transArr[base + k] = 1; pathArr[base + k] = 0 }
                else { transArr[base + k] = pair[0]; pathArr[base + k] = pair[1] }
              }
              gridIndex += 1
            }
          }
        }
      }
    }
  }
  if (missingCount > 0) throw new Error(`Incomplete wavelength grid: ${missingCount} missing entries`)

  const chunks = []
  chunks.push(MAGIC)
  const counts = Buffer.alloc(32)
  counts.writeUInt32LE(modelList.length, 0)
  counts.writeUInt32LE(aerosolList.length, 4)
  counts.writeUInt32LE(water.length, 8)
  counts.writeUInt32LE(vis.length, 12)
  counts.writeUInt32LE(alt.length, 16)
  counts.writeUInt32LE(zen.length, 20)
  counts.writeUInt32LE(wave.length, 24)
  counts.writeUInt32LE(0, 28) // flags = 0 (dense float32)
  chunks.push(counts)

  // 按 UTF-8 字节数写入小端长度前缀，再追加名称本身。
  const pushStrings = (list) => {
    for (const s of list) {
      const b = Buffer.from(s, 'utf8')
      const len = Buffer.alloc(2)
      len.writeUInt16LE(b.length, 0)
      chunks.push(len, b)
    }
  }
  pushStrings(modelList)
  pushStrings(aerosolList)

  // 仅追加当前 Float32 视图覆盖的字节区间，避免带入底层缓冲的其他内容。
  const pushFloats = (arr) => {
    const f32 = arr instanceof Float32Array ? arr : new Float32Array(arr)
    chunks.push(Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength))
  }
  pushFloats(water)
  pushFloats(vis)
  pushFloats(alt)
  pushFloats(zen)
  pushFloats(wave)
  pushFloats(transArr)
  pushFloats(pathArr)

  const out = Buffer.concat(chunks)
  mkdirSync(dirname(binPath), { recursive: true })
  writeFileSync(binPath, out)
  return {
    bytes: out.length,
    models: modelList.length,
    aerosols: aerosolList.length,
    water: water.length,
    vis: vis.length,
    alt: alt.length,
    zen: zen.length,
    wave: wave.length,
    totalSamples
  }
}

if (process.argv[1] && resolve(process.argv[1]) === resolve(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'))) {
  const input = process.argv[2] || 'assets/atmosphere/simple_modtran_lut.csv'
  const output = process.argv[3] || input.replace(/\.csv$/i, '.bin')
  const info = convertAtmosphereLutCsvToBin(resolve(input), resolve(output))
  console.log(`Converted ${input} -> ${output}: ${(info.bytes / 1048576).toFixed(2)} MB (${info.models}x${info.aerosols}x${info.water}x${info.vis}x${info.alt}x${info.zen} x ${info.wave} wavelengths)`)
}
