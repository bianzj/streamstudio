// ==========================================================================
// 文件：server/scene-retrieval/voxel-scene.mjs
// 功能：场景底座（CSM，见 csm.mjs）→ 体元工程（VoxelRT / VoxelEB）。三维场景反演的主线正向几何：
//   “栅格驱动的湍流冠层”——一个覆盖全场的湍流植被长方体（structureType = canopy），由引擎的逐列栅格参数
//   （configuration.scene.lai / vegetationHeight / vegetationBase / soilMoisture，models/engine/shared/geometry/surface_raster.h）
//   决定每个地面列的叶面积与冠层上下界。反演状态 → 逐列栅格 就是投影算子 P（见 projectColumns）。
// 约定：逐列栅格用引擎无地理参考的读法（见 columnToCsmIndex）；体元 x 指北、z 指东，平行投影影像与 CSM 同为北上。
//   列 LAI = 0 → 该列体元全部无叶（leafDensity < 0）；NaN 会让引擎回落到冠层参数密度，所以这里从不写 NaN。
// 限制（v1，在 notes/warnings 里写明）：只有一个湍流植被对象，叶片光谱、LIDF 与生理参数取第一个植被类别；
//   场景平地（CSM 的 DTM 起伏只记 warning）。逐列叶片参数（cab 等）与 DEM 地形在后续批次接入。
// ==========================================================================
import { writeFloatTiff } from '../float-tiff.mjs'
import { normalizeProject } from '../../src/renderer/src/project-schema.js'

// 每类缺省（冠长比：树冠底高 = 树高 × (1 − crownRatio)；作物/草地冠层从地面起）。
export const CLASS_KIND_DEFAULTS = Object.freeze({
  tree: { crownRatio: 0.6, laiPrior: 3.0, laiPriorSigmaLn: 0.5, laiObjectTauLn: 0.3 },
  crop: { crownRatio: 1.0, laiPrior: 2.5, laiPriorSigmaLn: 0.6, laiObjectTauLn: 0.3 },
  grass: { crownRatio: 1.0, laiPrior: 1.5, laiPriorSigmaLn: 0.6, laiObjectTauLn: 0.3 },
  soil: { crownRatio: 0, laiPrior: 0, laiPriorSigmaLn: 0, laiObjectTauLn: 0 }
})
// 树木、作物和草地按植被处理。
export const isVegetationKind = (kind) => kind === 'tree' || kind === 'crop' || kind === 'grass'
// LAI 上下限（状态取对数，超出时截断并记 at-bound）。
export const LAI_BOUNDS = Object.freeze({ min: 0.05, max: 10 })

// 作用：列网格。体元场景的 x 轴指北、z 轴指东（与 DEM 摆放 scene.cpp demHeightAboveMinimum 和体元平行投影影像一致：
//   影像第 0 行 = 最大 x = 北，影像列 = z = 东，即影像与 CSM 同为北上）。所以 scene.x = CSM 南北范围，scene.y = 东西范围。
//   nx = scene.x / voxel，nz = scene.y / voxel，与引擎 columnGrid 相同。
export function columnGridOf(csm, voxel) {
  const extentNorth = csm.grid.height * csm.grid.resolution
  const extentEast = csm.grid.width * csm.grid.resolution
  const nx = Math.max(1, Math.round(extentNorth / voxel))
  const nz = Math.max(1, Math.round(extentEast / voxel))
  return { nx, nz, voxel, sceneX: nx * voxel, sceneY: nz * voxel }
}

// 作用：逐列栅格像元 → CSM 像元的最近邻索引表。
//   逐列栅格按引擎无地理参考的读法（surface_raster.h 情形 B）：栅格列 c ↔ 体元 x 下标，第 0 行 ↔ 最大 z；数组下标 = r·nx + c。
//   体元 (xi = c, zi = nz − 1 − r) 的中心 → CSM 行 R（北 = 最大 x → R 从 x 的高端数起）、CSM 列 C（= z）。
//   注意：情形 B 的栅格相对地理方向是转置的，这里不能直接把 CSM 原样写给引擎（2026-12-16 用合成地块核对过影像方向）。
export function columnToCsmIndex(csm, grid) {
  const index = new Int32Array(grid.nx * grid.nz)
  const res = csm.grid.resolution
  for (let r = 0; r < grid.nz; r += 1) {
    const zi = grid.nz - 1 - r
    const C = Math.min(csm.grid.width - 1, Math.max(0, Math.floor(((zi + 0.5) * grid.voxel) / res)))
    for (let c = 0; c < grid.nx; c += 1) {
      const R = Math.min(csm.grid.height - 1, Math.max(0, Math.floor(((grid.nx - 1 - c + 0.5) * grid.voxel) / res)))
      index[r * grid.nx + c] = R * csm.grid.width + C
    }
  }
  return index
}

// 作用：投影算子 P。由每个支撑单元（对象 / 背景斑块 / 像元）的状态值，生成逐列栅格。
//   unitOfColumn：Int32Array，每列所属单元号（−1 = 非植被列）；laiOfUnit：每个单元的 LAI。
//   冠层上下界只取决于 CSM（不是反演量）。返回 { lai, height, base }（Float32Array，列网格）。
export function projectColumns({ grid, geometry, unitOfColumn, laiOfUnit }) {
  const n = grid.nx * grid.nz
  const lai = new Float32Array(n)
  for (let k = 0; k < n; k += 1) {
    const unit = unitOfColumn[k]
    lai[k] = unit >= 0 && geometry.vegetated[k] ? Math.max(0, Number(laiOfUnit[unit]) || 0) : 0
  }
  return { lai, height: geometry.height, base: geometry.base }
}

// 作用：由 CSM 得到每列的冠层几何（不随反演变化）：是否植被列、冠层顶高、底高。
//   冠层顶 = CHM（不足 1 个体元的植被列抬到 1 个体元，保证有体元承载）；底 = 顶 × (1 − crownRatio)。
export function columnGeometry(csm, grid, warnings = []) {
  const map = columnToCsmIndex(csm, grid)
  const n = grid.nx * grid.nz
  const vegetated = new Uint8Array(n)
  const height = new Float32Array(n)
  const base = new Float32Array(n)
  let raised = 0
  let maxTop = 0
  for (let k = 0; k < n; k += 1) {
    const i = map[k]
    const cls = csm.classOf(csm.classes[i])
    const chm = Number(csm.chm[i])
    if (!cls || !isVegetationKind(cls.kind) || !(chm > 0)) { height[k] = grid.voxel; base[k] = 0; continue }
    vegetated[k] = 1
    let top = chm
    if (top < grid.voxel) { top = grid.voxel; raised += 1 }
    const ratio = Math.min(1, Math.max(0.05, Number(cls.crownRatio ?? CLASS_KIND_DEFAULTS[cls.kind]?.crownRatio ?? 1)))
    // 属于对象的列：冠底取对象树高 × (1 − 冠长比)（整株同一冠底）；其余列按本列 CHM。
    const object = csm.instance[i] ? csm.objects[csm.objectIndex.get(csm.instance[i])] : null
    let bottom = (object && object.height > 0 ? object.height : top) * (1 - ratio)
    // 冠层至少占一个体元。
    if (top - bottom < grid.voxel) bottom = Math.max(0, top - grid.voxel)
    height[k] = top
    base[k] = bottom
    maxTop = Math.max(maxTop, top)
  }
  if (raised) warnings.push(`${raised} 个植被列的冠层高度不足 1 个体元（${grid.voxel} m），已按 1 个体元计`)
  return { vegetated, height, base, maxTop, csmIndex: map }
}

// 作用：写出一组逐列栅格（列网格尺寸、无地理参考，方向见文件头）。返回引擎键 → 文件。
export function writeColumnRasters(dir, grid, fields) {
  const files = {}
  for (const [key, values] of Object.entries(fields)) {
    if (!values) continue
    const file = `${dir}/${key}.tif`.replaceAll('\\', '/')
    writeFloatTiff(file, { width: grid.nx, height: grid.nz, bands: [values] })
    files[key] = file
  }
  return files
}

// 作用：生成体元工程。
//   baseProject：提供光谱、冠层、材质、气象、光照等库的三维工程（normalizeProject 后的对象）；
//   mode：'eVoxelRT' | 'eVoxelEB'；rasterFiles：writeColumnRasters 的返回；sensor：{ bands, vza, vaa, pixel（m）}；
//   light：{ zenith, azimuth, direct, diffuse, skyTemperature }（缺省取 baseProject）。
//   vegetation：{ spectralName, canopyName, materialName, thermalName }（缺省取第一个植被类别，再缺取工程里第一个
//   湍流冠层/叶片光谱）。返回 { project, warnings }。
export function buildVoxelProject({ baseProject, csm, grid, geometry, mode = 'eVoxelRT', rasterFiles, sensor, light = null,
  control = {}, vegetation = {}, outDir, profile = null }) {
  const warnings = []
  const project = normalizeProject(structuredClone(baseProject))
  project.mode = mode
  const c = project.configuration
  const voxel = grid.voxel
  const vegetationTop = Math.max(voxel, Math.ceil((geometry.maxTop + 1e-6) / voxel) * voxel)
  c.outDir = outDir
  c.scene = {
    ...c.scene,
    x: grid.sceneX, y: grid.sceneY, height: vegetationTop + 2 * voxel,
    offsetX: 0, offsetY: 0, offsetZ: 0, voxel,
    terrain: false, demFile: '', demInfo: null
  }
  for (const key of ['soilMoisture', 'lai', 'vegetationHeight', 'vegetationBase', 'ladFile', 'cab']) delete c.scene[key]
  if (rasterFiles.lai) c.scene.lai = { source: 'raster', file: rasterFiles.lai, resample: 'nearest',
    // 垂直剖面（lai.profile：uniform 缺省 / beta(profileA, profileB)）；uniform 不写键，与旧引擎完全相同。
    ...(profile?.type === 'beta' ? { profile: 'beta', profileA: Number(profile.a) || 2, profileB: Number(profile.b) || 2 } : {}) }
  if (rasterFiles.cab) c.scene.cab = { source: 'raster', file: rasterFiles.cab, resample: 'nearest' }
  if (rasterFiles.vegetationHeight) c.scene.vegetationHeight = { source: 'raster', file: rasterFiles.vegetationHeight, resample: 'nearest' }
  if (rasterFiles.vegetationBase) c.scene.vegetationBase = { source: 'raster', file: rasterFiles.vegetationBase, resample: 'nearest' }
  if (rasterFiles.soilMoisture) c.scene.soilMoisture = { source: 'raster', file: rasterFiles.soilMoisture, resample: 'nearest' }
  // 逐列组分温度（VoxelRT，K；组分名与像元引擎 temperature.components 相同）。
  delete c.scene.componentTemperatures
  const componentFiles = Object.entries(rasterFiles).filter(([key]) => key.startsWith('componentTemperatures.'))
  if (componentFiles.length) {
    c.scene.componentTemperatures = Object.fromEntries(componentFiles.map(([key, file]) =>
      [key.slice('componentTemperatures.'.length), { source: 'raster', file, resample: 'nearest' }]))
  }
  if (csm.dtmRelief > voxel) warnings.push(`CSM 的 DTM 起伏 ${csm.dtmRelief.toFixed(2)} m 大于体元尺寸，v1 按平地计算（地形在后续批次接入）`)

  // 植被：按“包围盒”放湍流长方体——每个对象一个（对象列的包围盒 × [最低冠底, 最高冠顶]），不属于对象的植被列按
  //   BOX_BLOCK × BOX_BLOCK 列分块各一个。2026-12-16 实测：一个覆盖全场、高到最高树顶的长方体会让空体元的代理面挤满 BVH，
  //   100 m 林分 0.5 m 体元单次 85 s；按包围盒放置只生成有冠层的体元。相邻包围盒可以重叠（同一列的叶面积只由逐列栅格决定）。
  const canopies = c.canopies || []
  const spectra = c.spectra || []
  // 优先使用存在的指定名称，否则按条件选择候选。
  const pick = (name, list, test) => (name && list.some((x) => x.name === name) ? name : (list.find(test)?.name || ''))
  const canopyName = pick(vegetation.canopyName, canopies, (x) => x.structureType === 'canopy' && Number(x.lai) > 0)
  const spectralName = pick(vegetation.spectralName, spectra, (x) => x.model === 'Prospect')
  const materialName = pick(vegetation.materialName, c.materials || [], (x) => x.type === 'Vegetation' && !x.energyModel)
  const thermalName = pick(vegetation.thermalName, c.thermals || [], (x) => /veget|leaf/i.test(x.name))
  if (!canopyName) warnings.push('基础工程里没有湍流冠层（structureType = canopy），植被体元将不承载 LAI 栅格')
  const boxes = canopyBoxes(csm, grid, geometry)
  const hasVegetation = boxes.length > 0
  const rasterDir = dirnameOf(rasterFiles.lai || outDir)
  const items = boxes.map((box, index) => ({
    name: `retrieval canopy ${index + 1}`, label: '反演冠层（栅格驱动）', type: 'Vegetation', materialName, canopyName, spectralName,
    thermalName, fileName: '', positionFile: `${rasterDir}/canopy_position_${index + 1}.txt`, shape: 'cube',
    dimensions: [box.sizeX, box.sizeY, box.sizeZ], instanceCount: 1
  }))
  // 位置文件行：x（北）z（东）y（高）缩放 旋转；长方体位置为其最小角（与回归算例 raster-lai 的 0 0 0 同一写法）。
  const placements = boxes.map((box, index) => ({ file: items[index].positionFile, line: `${box.x} ${box.z} ${box.y} 1 0` }))
  c.objects = { count: items.length, names: items.map((item) => item.name), items }
  void vegetationTop

  // 传感器：平行投影，像元 = sensor.pixel（缺省体元尺寸）。
  const pixel = Number(sensor.pixel) > 0 ? Number(sensor.pixel) : voxel
  Object.assign(c.sensor, {
    projection: 'parallel', principalPlane: false, hemisphere: false, cruiseEnabled: false,
    x: Math.max(1, Math.round(grid.sceneX / pixel)), y: Math.max(1, Math.round(grid.sceneY / pixel)),
    bands: sensor.bands.join(' '), continuousBands: false, vza: sensor.vza ?? 0, vaa: sensor.vaa ?? 0,
    positionX: grid.sceneX / 2, positionY: grid.sceneY / 2,
    image: true, temperature: true, process: false, radiationProcess: false, energyProcess: false, albedo: false
  })
  if (light) Object.assign(c.light, light)
  Object.assign(c.control, control)
  c.atmosphere = { ...(c.atmosphere || {}), enabled: false }
  return { project: normalizeProject(project), placements,
    hasVegetation, boxes, warnings, vegetation: { canopyName, spectralName, materialName, thermalName } }
}

const BOX_BLOCK = 16
// 作用：冠层包围盒（体元坐标、米）。分组：对象号（CSM instance）；其余植被列按 BOX_BLOCK 列分块。
//   每组：列下标范围 → x（北，= 栅格列 c）、z（东，= nz − 1 − 栅格行 r）；高度 [最低冠底, 最高冠顶] 对齐到体元。
export function canopyBoxes(csm, grid, geometry) {
  const groups = new Map()
  for (let r = 0; r < grid.nz; r += 1) for (let c = 0; c < grid.nx; c += 1) {
    const k = r * grid.nx + c
    if (!geometry.vegetated[k]) continue
    const id = csm.instance[geometry.csmIndex[k]]
    const zi = grid.nz - 1 - r
    const key = id ? `o${id}` : `b${Math.floor(c / BOX_BLOCK)}_${Math.floor(zi / BOX_BLOCK)}`
    let g = groups.get(key)
    if (!g) { g = { x0: c, x1: c, z0: zi, z1: zi, base: Infinity, top: 0 }; groups.set(key, g) }
    g.x0 = Math.min(g.x0, c); g.x1 = Math.max(g.x1, c); g.z0 = Math.min(g.z0, zi); g.z1 = Math.max(g.z1, zi)
    g.base = Math.min(g.base, geometry.base[k]); g.top = Math.max(g.top, geometry.height[k])
  }
  const v = grid.voxel
  // 将空间坐标舍入到体元尺度的整数倍。
  const snap = (value) => Math.round(value / v) * v
  return [...groups.values()].map((g) => {
    const y = Math.max(0, Math.floor(g.base / v + 1e-6) * v)
    const top = Math.max(y + v, Math.ceil(g.top / v - 1e-6) * v)
    return { x: snap(g.x0 * v), z: snap(g.z0 * v), y, sizeX: snap((g.x1 - g.x0 + 1) * v), sizeY: snap(top - y), sizeZ: snap((g.z1 - g.z0 + 1) * v) }
  })
}

// 统一斜杠后取路径的目录部分。
function dirnameOf(path) {
  const text = String(path).replaceAll('\\', '/')
  return text.slice(0, Math.max(0, text.lastIndexOf('/')))
}
