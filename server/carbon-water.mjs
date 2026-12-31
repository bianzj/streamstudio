// ==========================================================================
// 文件：server/carbon-water.mjs
// 功能：汇总一次 VoxelEB 运行的逐节点水量与叶片碳通量诊断，供界面“水循环”“碳循环”面板使用（只读）。
// 数据来源（引擎写在 <运行目录>/diagnostics/）：
//   water_node=N.json                 场景平均水量收支（mm/节点）；只有启用 scene.soilWater 才有。
//   physiology_node=N_T=….json        叶片 GPP / 净同化的体元统计（按叶面积，未加权平均）。
// 约定：
//   - 目录本身没有诊断时取 runs/ 下最近一次有诊断的运行；
//   - 缺字段记 null（旧引擎没有截留、积水、边界出流等项），不补 0，由界面决定怎样显示；
//   - 单个文件损坏只跳过该文件并计数，不影响其他节点。
// ==========================================================================
import { existsSync, lstatSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { engineProjectSection, SEPROJECT_FILE } from './engine-project.mjs'
import { backgroundSoilState } from '../src/renderer/src/param-defaults.js'

const WATER_FILE = /^water_node=(\d+)\.json$/i
const PHYSIOLOGY_FILE = /^physiology_node=(\d+)(?:_.*)?\.json$/i

const WATER_FIELDS = ['stepSeconds', 'rainMm', 'irrigationMm', 'condensationMm', 'evaporationMm', 'pondEvaporationMm',
  'transpirationMm', 'interceptionEvaporationMm', 'deepDrainageMm', 'boundaryOutflowMm', 'runoffMm', 'infiltrationMm',
  'storageBeforeMm', 'storageAfterMm', 'canopyStorageBeforeMm', 'canopyStorageAfterMm', 'pendingRunOnBeforeMm',
  'pendingRunOnAfterMm', 'pondBeforeMm', 'pondAfterMm', 'balanceResidualMm', 'surfaceMoisture', 'rootMoisture', 'stress',
  'leafAreaIndex', 'grossPhotosynthesis']
const LEAF_FIELDS = ['gppSunlit', 'gppShaded', 'netAssimilationSunlit', 'netAssimilationShaded']

// 仅保留有限数值，缺失量不补零。
const finite = (value) => (typeof value === 'number' && Number.isFinite(value) ? value : null)
// 验证三个分量的数组并逐项规范化。
const triple = (value) => (Array.isArray(value) && value.length === 3 ? value.map(finite) : null)
// 按 UTF-8 读取并解析诊断 JSON。
const readJson = (path) => JSON.parse(readFileSync(path, 'utf8'))

// 只枚举水量与叶片生理节点文件，不可读时返回空列表。
function diagnosticFiles(directory) {
  try {
    return readdirSync(join(directory, 'diagnostics')).filter((name) => WATER_FILE.test(name) || PHYSIOLOGY_FILE.test(name))
  } catch { return [] }
}

// 作用：确定读哪个运行目录。exclude 为正在运行的输出目录（文件还没写完，不读）。
function diagnosticDirectory(directory, exclude) {
  const skipped = exclude ? resolve(exclude).toLowerCase() : ''
  // 跳过当前输出目录和没有诊断的候选项。
  const usable = (path) => resolve(path).toLowerCase() !== skipped && diagnosticFiles(path).length > 0
  if (usable(directory)) return directory
  const runs = join(directory, 'runs')
  try {
    if (!existsSync(runs) || lstatSync(runs).isSymbolicLink()) return null
    return readdirSync(runs, { withFileTypes: true })
      .filter((entry) => entry.isDirectory() && !entry.isSymbolicLink())
      .map((entry) => join(runs, entry.name))
      .filter(usable)
      .map((path) => ({ path, time: statSync(join(path, 'diagnostics')).mtimeMs }))
      .sort((a, b) => b.time - a.time)[0]?.path || null
  } catch { return null }
}

// 作用：该次运行实际使用的 soilWater 设置（冻结在 input/ 里）；读不到返回 null。
function frozenSoilWater(directory) {
  try {
    const project = readJson(join(directory, 'input', SEPROJECT_FILE))
    const configuration = engineProjectSection(project, 'voxeleb')?.configuration
    const settings = configuration?.scene?.soilWater
    if (!settings || typeof settings !== 'object' || Array.isArray(settings)) return null
    if (settings.enabled === false || Object.hasOwn(settings, 'saturation')) return settings
    // 引擎仅在水柱未指定饱和度时继承背景；过程图使用同一次运行冻结的材质。
    try {
      return { ...settings, saturation: backgroundSoilState(configuration).saturation }
    } catch { return settings } // 旧记录背景参数损坏时仍保留其余阈值。
  } catch {}
  return null
}

// 提取运行标识、状态和开始时间，清单不可用时返回空。
function runInfo(directory) {
  try {
    const manifest = readJson(join(directory, 'run-manifest.json'))
    return { id: manifest.runId || null, status: manifest.status || null, startedAt: manifest.startedAt || null }
  } catch { return null }
}

// 按节点合并水量与碳通量，统计损坏的诊断文件。
export function summarizeCarbonWater(requested, { exclude = '' } = {}) {
  const directory = diagnosticDirectory(requested, exclude)
  if (!directory) return { directory: requested, run: null, soilWater: null, nodes: [], hasWater: false, hasLeaf: false, skipped: 0 }
  const nodes = new Map()
  let skipped = 0
  // 同一节点复用记录，使水量和叶片数据能分次填入。
  const nodeRecord = (index) => {
    if (!nodes.has(index)) nodes.set(index, { node: index, doy: null, water: null, leaf: null })
    return nodes.get(index)
  }
  for (const name of diagnosticFiles(directory)) {
    try {
      const data = readJson(join(directory, 'diagnostics', name))
      const water = WATER_FILE.exec(name)
      if (water) {
        const record = nodeRecord(Number(water[1]))
        record.water = Object.fromEntries(WATER_FIELDS.map((key) => [key, finite(data[key])]))
        record.water.thetaAtSolve = triple(data.thetaAtSolve)
        record.water.thetaEnd = triple(data.thetaEnd)
        record.water.degraded = data.degraded === true
        record.doy = finite(data.doy) ?? record.doy
        continue
      }
      const record = nodeRecord(Number(PHYSIOLOGY_FILE.exec(name)[1]))
      const means = new Map((Array.isArray(data.fields) ? data.fields : []).map((field) => [field.id, finite(field.mean)]))
      record.leaf = Object.fromEntries(LEAF_FIELDS.map((key) => [key, means.get(key) ?? null]))
      record.leaf.valid = data.valid !== false
      record.doy ??= finite(data.julianTime)
    } catch { skipped += 1 }
  }
  const ordered = [...nodes.values()].sort((a, b) => a.node - b.node)
  return {
    directory, run: runInfo(directory), soilWater: frozenSoilWater(directory), nodes: ordered,
    hasWater: ordered.some((item) => item.water),
    hasLeaf: ordered.some((item) => item.leaf && LEAF_FIELDS.some((key) => item.leaf[key] !== null)),
    skipped
  }
}
