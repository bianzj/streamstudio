// VoxelEB CPU 逐段推进：始终保留原起点和驱动前缀，断点兼容性由原生引擎判断。
import { spawn } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { createInterface } from 'node:readline'
import { fileURLToPath } from 'node:url'
import { parseArgs } from 'node:util'
import { ENGINE_EXIT } from '../src/renderer/src/engine-protocol.generated.js'
import { normalizeProject } from '../src/renderer/src/project-schema.js'
import { nativeEngineCandidates, resolveNativeEngine } from '../server/native-engine.mjs'
import { prepareRuntimeSceneProject } from './runtime-scene.mjs'

const root = fileURLToPath(new URL('../', import.meta.url))
const usage = 'node tools/voxel-eb-advance.mjs <体元 project.json> <新输出目录> [--end 结束节点(不含)] [--from 上期状态文件] [--water 水量配置] [--rt]'

// 解析阶段参数，保留原气象前缀并交给原生引擎判断能否续算。
async function advance() {
  const { positionals, values } = parseArgs({ allowPositionals: true, options: {
    end: { type: 'string' }, from: { type: 'string' }, help: { type: 'boolean' },
    water: { type: 'string' }, rt: { type: 'boolean' }
  } })
  if (values.help) { console.log(usage); return 0 }
  if (positionals.length !== 2) throw Error(usage)
  const [input, output] = positionals.map(path => resolve(path))
  const source = JSON.parse(readFileSync(input, 'utf8').replace(/^\uFEFF/, ''))
  const rt = values.rt || source.mode === 'eVoxelRT'
  if (!['eVoxelEB', 'eVoxelRT'].includes(source.mode) || (!rt && !source.configuration?.meteo)) throw Error('请提供 VoxelEB 或 VoxelRT 三维工程')
  if (rt && (values.from || values.end)) throw Error('VoxelRT 仅回放瞬时光学状态，请用 --water 传入节点报告，不接受 --from/--end')
  const project = normalizeProject(source)
  const config = project.configuration
  const end = rt ? null : Number(values.end ?? config.meteo.end)
  if (rt) {
    project.mode = 'eVoxelRT'
    Object.assign(config.sensor, { image: true, process: false, radiationProcess: false, energyProcess: false, albedo: false })
  } else if (!Number.isSafeInteger(end) || end <= config.meteo.start || end > config.meteo.end) throw Error('--end 必须大于起始节点且不超过工程结束节点')
  const engine = resolveNativeEngine(nativeEngineCandidates(root, join(root, 'models')))
  if (!existsSync(engine)) throw Error('找不到已构建的 stream-engine')
  if (existsSync(output)) throw Error('请使用新的分段目录，避免覆盖历史产品')
  const stateIn = values.from ? resolve(values.from) : null
  const stateOut = join(output, 'state.bin')
  const water = values.water ? resolve(values.water) : null
  if (!rt) config.meteo.end = end
  config.outDir = output.replaceAll('\\', '/')
  const prepared = prepareRuntimeSceneProject(input, project, { engineMode: rt ? 'voxelrt' : 'voxeleb' })
  try {
    mkdirSync(dirname(output), { recursive: true })
    mkdirSync(output)
    const env = { ...process.env, STREAM_ENGINE_VOXELEB_CHECKPOINT_OUT: stateOut }
    if (rt) delete env.STREAM_ENGINE_VOXELEB_CHECKPOINT_OUT
    if (water) env.STREAM_ENGINE_VOXEL_WATER = water
    else delete env.STREAM_ENGINE_VOXEL_WATER
    if (stateIn) env.STREAM_ENGINE_VOXELEB_CHECKPOINT_IN = stateIn
    else delete env.STREAM_ENGINE_VOXELEB_CHECKPOINT_IN
    const child = spawn(engine, [prepared.inputPath, '--backend', 'cpu'], {
      cwd: dirname(prepared.inputPath), env, stdio: ['ignore', 'pipe', 'pipe']
    })
    const events = []
    for (const stream of [child.stdout, child.stderr]) {
      createInterface({ input: stream }).on('line', line => {
        if (line.includes('VOXELEB_CHECKPOINT') || line.includes('VOXEL_WATER')) events.push(line)
        const target = stream === child.stdout ? process.stdout : process.stderr
        target.write(line + '\n')
      })
    }
    const code = await new Promise((done, fail) => child.once('error', fail).once('close', status => done(status ?? 1)))
    const saved = existsSync(stateOut)
    const restored = events.find(line => line.includes('\trestored\t'))
    const first = restored ? Number(restored.match(/\bnext=(\d+)/)?.[1]) : config.meteo.start
    const alreadyComplete = first === end && Boolean(restored)
    if (!rt && !saved && !alreadyComplete) console.warn('本段未写新断点；请检查引擎版本、场景支持范围及日志。')
    const manifest = { kind: rt ? 'voxel-rt-snapshot' : 'voxel-eb-segment', schemaVersion: 1, input, water,
      start: rt ? null : config.meteo.start, end, first: rt ? null : first, alreadyComplete, stateIn, stateOut: saved ? stateOut : null,
      nextState: saved ? stateOut : alreadyComplete ? stateIn : null,
      events, exitCode: code, convergenceWarning: code === ENGINE_EXIT.nonConverged }
    writeFileSync(join(output, 'segment.json'), JSON.stringify(manifest, null, 2) + '\n')
    return code
  } finally {
    prepared.cleanup()
  }
}

try { process.exitCode = await advance() } catch (error) { console.error(error.message); process.exitCode = 1 }
