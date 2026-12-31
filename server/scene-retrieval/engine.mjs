// ==========================================================================
// 文件：server/scene-retrieval/engine.mjs
// 功能：三维场景反演的一次体元正向运行：写逐列栅格 → 生成体元工程 → 运行时场景（tools/runtime-scene.mjs，与 /api/run
//   同一整理）→ stream-engine → 读影像。所有失败都返回 { ok: false, reason }，不抛出（健壮优先，由调用方降级或拒绝该步）。
// 影像约定：VoxelRT / VoxelEB 写 <outDir>/*_v.tif，波段按引擎排序、去重；光学为反射率，热红外为亮温 K；
//   未覆盖像元为 0（与 tools/run-multiscale-rt.mjs 的 isValidPixel 同一判据，光学 0 视为无数据）。
// ==========================================================================
import { spawn, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, isAbsolute, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { setTimeout as delay } from 'node:timers/promises'
import { prepareRuntimeSceneProject } from '../../tools/runtime-scene.mjs'
import { sensorBandValues } from '../../src/renderer/src/project-schema.js'
import { readFloatTiff } from '../float-tiff.mjs'
import { canReadForwardResult, solverDescriptor } from '../engine-project.mjs'
import { buildVoxelProject, writeColumnRasters } from './voxel-scene.mjs'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..')
export const DEFAULT_ENGINE = join(ROOT, 'models', 'bin_x64', 'Release', 'stream-engine.exe')

const active = new Set()
// 作用：结束全部正在运行的反演引擎（服务关闭或用户停止）。与 server.mjs stopEngines 同一写法：Windows 用 taskkill /T /F
//   同步等待整棵进程树结束（退出清理时异步 spawn 可能来不及执行，引擎成为孤儿进程继续占 GPU），其他平台 process.kill。
export function stopSceneRetrievalEngines() {
  for (const child of [...active]) {
    if (child.pid === undefined) continue
    if (process.platform === 'win32') {
      try { spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { windowsHide: true }) } catch { try { child.kill('SIGTERM') } catch { /* gone */ } }
    } else {
      try { process.kill(child.pid, 'SIGKILL') } catch { /* gone */ }
    }
  }
}

// 尽力清理单次试探目录，文件占用不应掩盖试探结果。
export function removeQuietly(path) {
  try { rmSync(path, { recursive: true, force: true, maxRetries: 3, retryDelay: 200 }) } catch { /* ignore */ }
}

// 资源路径：assets/… 指仓库（或安装包）资源库，其余相对基础工程目录（与 tools/regression/run.mjs 同一规则）。
export function defaultResolveAsset(value, baseDir, assetRoot = ROOT) {
  const host = String(value || '').trim()
  if (!host) return ''
  if (isAbsolute(host)) return resolve(host)
  const shared = /^assets[\\/]/i.test(host) ? resolve(assetRoot, host) : ''
  if (shared && existsSync(shared)) return shared
  if (shared && /\.csv$/i.test(shared)) {
    const bin = shared.replace(/\.csv$/i, '.bin')
    if (existsSync(bin)) return bin
  }
  return resolve(baseDir, host)
}

// 启动原生引擎并限制日志尾部长度，支持中止及超时。
export function spawnEngine({ engine, argv, cwd, signal, timeoutMs, env }) {
  if (signal?.aborted) return Promise.resolve({ code: null, aborted: true, stderr: '', stdout: '' })
  return new Promise((done) => {
    let stdout = '', stderr = '', settled = false, timer = null, timedOut = false
    let child
    try {
      child = spawn(engine, argv, { cwd, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, ...(env || {}) } })
    } catch (error) { done({ code: -1, stderr: error.message, stdout: '' }); return }
    active.add(child)
    // 按平台结束引擎进程或 Windows 子进程树。
    const kill = () => {
      try {
        if (process.platform === 'win32') spawn('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true }).on('error', () => child.kill())
        else child.kill('SIGKILL')
      } catch { /* gone */ }
    }
    // 只提交一次退出结果，同时释放定时器与取消监听。
    const finish = (result) => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      active.delete(child)
      signal?.removeEventListener('abort', kill)
      done(timedOut ? { ...result, code: -1, timedOut: true } : result)
    }
    signal?.addEventListener('abort', kill)
    if (timeoutMs > 0) timer = setTimeout(() => { timedOut = true; kill() }, timeoutMs)
    child.stdout.on('data', (chunk) => { stdout = (stdout + chunk).slice(-20000) })
    child.stderr.on('data', (chunk) => { stderr = (stderr + chunk).slice(-8000) })
    child.on('error', (error) => { if (child.pid === undefined) finish({ code: -1, stderr: error.message, stdout }) })
    child.on('close', (code) => finish({ code, stdout, stderr }))
  })
}

// 作用：一次体元正向。
//   options：{ engine, baseProject, baseDir（基础工程目录，用于相对资源）, csm, grid, geometry, columns（{lai,height,base,soilMoisture?}）,
//     dir（本次运行目录，先清空）, mode, sensor, light, control, vegetation, backend（auto|gpu|cpu）, threads, signal, timeoutMs,
//     keep（缺省 false：成功后只保留影像）, resolveAsset }
//   返回 { ok, image（readFloatTiff 结果）, tiff, seconds, warnings, log } 或 { ok: false, reason }。
export async function runVoxelForward(options) {
  const { csm, grid, geometry, columns, dir } = options
  const started = Date.now()
  const warnings = []
  let prepared = null
  try {
    // 先验证模型族，再清理运行目录；场景工程用旧名，引擎段名用协议 ID。
    const solver = solverDescriptor(options.mode || 'eVoxelRT')
    if (solver?.family !== 'voxel') throw new Error(`体元正向不支持模式 ${options.mode}`)
    removeQuietly(dir)
    const rasterDir = join(dir, 'rasters')
    const outDir = join(dir, 'out').replaceAll('\\', '/')
    mkdirSync(rasterDir, { recursive: true })
    mkdirSync(outDir, { recursive: true })
    const rasterFiles = writeColumnRasters(rasterDir, grid, {
      lai: columns.lai, vegetationHeight: columns.height, vegetationBase: columns.base, soilMoisture: columns.soilMoisture || null,
      cab: columns.cab || null,
      ...Object.fromEntries(Object.entries(columns.componentTemperatures || {}).map(([key, values]) => [`componentTemperatures.${key}`, values]))
    })
    const built = buildVoxelProject({ baseProject: options.baseProject, csm, grid, geometry, mode: solver.legacy,
      rasterFiles, sensor: options.sensor, light: options.light, control: options.control || {}, vegetation: options.vegetation || {}, outDir,
      profile: options.profile || null })
    warnings.push(...built.warnings)
    for (const placement of built.placements) writeFileSync(placement.file, `${placement.line}\n`, 'utf8')
    // 调用方的工程修改（能量平衡反演：强迫扰动后的气象文件、节点范围、材质参数缩放）。
    if (typeof options.mutateProject === 'function') options.mutateProject(built.project, dir)
    const baseDir = options.baseDir || ROOT
    const resolveAsset = options.resolveAsset || ((value, base) => defaultResolveAsset(value, base))
    const projectPath = join(dir, 'project.json')
    writeFileSync(projectPath, JSON.stringify(built.project), 'utf8')
    // 运行时目录建在本次运行目录里（prepare 以工程文件所在目录为根）；基础工程里的相对资源仍按基础工程目录解析。
    prepared = prepareRuntimeSceneProject(projectPath, built.project, { engineMode: solver.id, freezeAssets: false,
      // 绝对路径直接使用，相对资源按基础工程目录查找。
      resolveAssetPath: (value) => (isAbsolute(String(value || '')) ? resolve(String(value)) : resolveAsset(value, baseDir)) })
    const argv = [prepared.inputPath, '--backend', options.backend || 'auto']
    if (options.threads > 0) argv.push('--threads', String(options.threads))
    // 复用同一工程和启动参数执行单次尝试。
    const runOnce = () => spawnEngine({ engine: options.engine || DEFAULT_ENGINE, argv, cwd: dirname(prepared.inputPath),
      signal: options.signal, timeoutMs: options.timeoutMs || 0, env: options.env })
    let result = await runOnce()
    // GPU 设备丢失（Windows TDR 重置，2026-12-16 黑河 1.26 km × 1 m 体元场景反复出现）是暂时的：等待后重试，最多 2 次。
    for (let retry = 1; retry <= (options.maxDeviceRetries ?? 2) && !canReadForwardResult(result.code) && !result.timedOut && !options.signal?.aborted; retry += 1) {
      if (!/VK_ERROR_DEVICE_LOST|VkResult\s*=\s*-4\b/i.test(`${result.stderr}\n${result.stdout}`)) break
      warnings.push(`GPU 设备丢失，${10 * retry} s 后第 ${retry} 次重试`)
      try { await delay(10000 * retry, undefined, { signal: options.signal }) } catch (error) {
        if (!options.signal?.aborted) throw error
        break
      }
      if (options.signal?.aborted) break
      // 不把失败尝试留下的半成品当作重试结果。
      rmSync(outDir, { recursive: true, force: true })
      mkdirSync(outDir, { recursive: true })
      result = await runOnce()
    }
    const seconds = (Date.now() - started) / 1000
    if (options.signal?.aborted || result.aborted) return { ok: false, reason: '已停止', aborted: true, seconds, dir }
    if (!canReadForwardResult(result.code)) {
      const stderr = result.stderr.trim().split(/\r?\n/).slice(-3).join(' | ')
      const stdout = result.stdout.trim().split(/\r?\n/).slice(-3).join(' | ')
      return { ok: false, reason: result.timedOut ? '超时' : `引擎退出码 ${result.code}：${[stderr, stdout].filter(Boolean).join(' | ')}`, seconds, dir }
    }
    const tiffs = readdirSync(outDir).filter((f) => /_v\.tif$/i.test(f)).sort()
    if (!tiffs.length) return { ok: false, reason: '引擎没有写出体元影像（*_v.tif）', seconds, dir }
    // VoxelEB 每个节点一幅（T=DOY…），按名字排序即时间顺序；pick = 'last' 取最后节点（过境时刻）。
    const chosen = options.pick === 'last' ? tiffs.at(-1) : tiffs[0]
    if (tiffs.length > 1 && options.pick !== 'last') warnings.push(`输出目录有 ${tiffs.length} 个体元影像，取 ${chosen}`)
    const image = readFloatTiff(join(outDir, chosen))
    const sensor = built.project.configuration.sensor
    const expectedBands = sensorBandValues(sensor).length
    if (image.width !== sensor.x || image.height !== sensor.y || image.bands !== expectedBands)
      return { ok: false, reason: `引擎影像尺寸/波段不符：${image.width}×${image.height}×${image.bands}，预期 ${sensor.x}×${sensor.y}×${expectedBands}`, seconds, dir }
    const backendLine = /backend[=:\s]+(gpu|cpu|native-cpu)/i.exec(result.stdout)
    return { ok: true, image, tiff: join(outDir, chosen), seconds, warnings, exitCode: result.code, dir,
      backend: backendLine ? backendLine[1].toLowerCase() : null, stdoutTail: result.stdout.slice(-3000) }
  } catch (error) {
    return { ok: false, reason: `运行准备或读取失败：${error.message}`, aborted: options.signal?.aborted, seconds: (Date.now() - started) / 1000, dir }
  } finally {
    try { prepared?.cleanup() } catch { /* ignore */ }
  }
}
