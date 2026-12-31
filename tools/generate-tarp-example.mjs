// ==========================================================================
// 文件：generate-tarp-example.mjs
// 功能：生成自包含的「篷布 / 遮阴棚 / 车辆」RayTracing 示例工程（project.json + 模型 + 位置 +
//       气象 + 光谱资源），用法：node tools/generate-tarp-example.mjs <输出目录>
// 主要模块/步骤：
//   1. 复制 assets/obj-library 中的 SUV、覆车模型、行道树到示例目录的 models/
//   2. lightTreeObj：把树的叶片三角形抽稀一半并按面积守恒放大，降低面元总数
//   3. shadeCanopyObj：程序化生成双坡遮阴棚（篷布网格 + 立柱/脊梁）OBJ
//   4. 写 positions/*.txt 与 meteorology/（取 meteo.txt 前 48 个节点）
//   5. 基于 createDefaultProject 配置传感器、光照、控制参数、气象、光谱变体、材料与热参数
//   6. 组装 5 个对象（裸车 / 覆盖车 / 棚下车 / 遮阴棚 / 行道树），拷贝被引用的 assets/ 文件
//   7. validateProject 校验后写 project.json 并打印各对象尺寸与实例数
// 数据流：assets/ 与 models/bin_x64/.../meteo.txt → 本脚本 → 输出目录（可直接用 Stream Studio 打开）
// 约定：OBJ 为 Y-up、单位 m；位置文件每行 x=北向、y=东向、z=高度、缩放、旋转（度）；
//       场景为 SCENE×SCENE m 的方形区域；示例固定太阳（DOY 214、13:50、怀来）。
// 与其他文件：依赖 src/renderer/src/project-schema.js 的工程默认值与校验。
// ==========================================================================

// Generates a self-contained tarp example: a bare SUV, a tarp-covered car and
// an SUV under a tarp shade canopy, side by side, with street trees to the north.
// OBJ files and every referenced assets/ file are copied into the output folder.
//   node tools/generate-tarp-example.mjs D:/examples/tarp_vehicle
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { createDefaultProject, stringifyProject, validateProject } from '../src/renderer/src/project-schema.js'

const projectRoot = join(dirname(fileURLToPath(import.meta.url)), '..')
if (!process.argv[2]) throw new Error('Usage: node tools/generate-tarp-example.mjs <output directory>')
const exampleRoot = resolve(process.argv[2])
for (const folder of ['models', 'positions', 'meteorology', 'spectral', 'terrain']) mkdirSync(join(exampleRoot, folder), { recursive: true })

// 常量：场景边长（m）与示例使用的模型相对路径（相对仓库根目录）。
const SCENE = 30
const SUV = 'assets/obj-library/vehicle/typical/modern_suv.obj'
const COVERED_CAR = 'assets/obj-library/vehicle/realistic/covered_car_realistic.obj'
const TREE = 'assets/obj-library/vegetation/typical/street_tree_realistic.obj'
// 作用：把仓库内的模型复制到示例目录 models/，返回工程内使用的相对路径。
const localModel = (source) => {
  const target = `models/${source.split('/').pop()}`
  copyFileSync(join(projectRoot, source), join(exampleRoot, target))
  return target
}

// Keeps every other leaf triangle and enlarges each kept one by 1/sqrt(keep)
// about its centroid, so leaf area is conserved while the facet count halves.
// Wood groups are copied unchanged; vertex and normal indices are renumbered.
// 作用：生成叶片抽稀后的树模型 OBJ（写入示例 models/，返回相对路径）。
// 输入：源 OBJ、叶片分组名匹配式 leafPattern、保留比例 keep；输出：*_light.obj。
// 说明：叶片三角形每 1/keep 个保留 1 个并绕质心放大 1/sqrt(keep)，叶面积基本守恒；
//       树枝/树干（非叶片）原样保留，仅重新编号顶点与法线；叶片顶点/法线逐面复制。
function lightTreeObj(source, leafPattern = /leaves/, keep = 0.5) {
  const lines = readFileSync(join(projectRoot, source), 'utf8').split(/\r?\n/)
  const out = [`# Leaf-thinned copy of ${source}: ${keep * 100}% of leaf triangles kept, each scaled to conserve leaf area`]
  // 步骤 1：vertices/normals 保存原文件全部顶点与法线；Map 记录非叶片元素的新编号。
  const vertices = [], normals = []
  const vertexMap = new Map(), normalMap = new Map()
  let leaf = false, leafIndex = 0, vCount = 0, vnCount = 0
  // 追加顶点并返回重建后从 1 开始的 OBJ 顶点索引。
  const emitVertex = (text) => { out.push(text); return ++vCount }
  // 法线使用独立的编号序列，不随顶点的删减直接重排。
  const emitNormal = (text) => { out.push(text); return ++vnCount }
  const scale = Math.sqrt(1 / keep)
  // 步骤 2：逐行处理。分组行更新 leaf 标志；非叶片的 v/vn 立即输出；面按 leaf 分支处理。
  for (const line of lines) {
    if (line.startsWith('o ') || line.startsWith('g ')) { leaf = leafPattern.test(line); out.push(line); continue }
    if (line.startsWith('v ')) {
      vertices.push(line)
      if (!leaf) vertexMap.set(vertices.length, emitVertex(line))
      continue
    }
    if (line.startsWith('vn ')) {
      normals.push(line)
      if (!leaf) normalMap.set(normals.length, emitNormal(line))
      continue
    }
    if (!line.startsWith('f ')) { if (line.startsWith('#')) out.push(line); continue }
    // 步骤 3：解析面的 v/vt/vn 引用；非叶片面按新编号输出，引用叶片顶点则报错。
    const refs = line.slice(2).trim().split(/\s+/).map((ref) => ref.split('/').map(Number))
    if (!leaf) {
      out.push('f ' + refs.map(([v, , vn]) => {
        if (!vertexMap.has(v) || (vn && !normalMap.has(vn))) throw new Error(`Wood face references a leaf vertex: ${line}`)
        return `${vertexMap.get(v)}//${normalMap.get(vn)}`
      }).join(' '))
      continue
    }
    // 步骤 4：叶片面只保留每 1/keep 个；保留的面绕质心放大后输出为新顶点/新法线。
    if (leafIndex++ % Math.round(1 / keep) !== 0) continue
    const parsed = refs.map(([v, , vn]) => ({ p: vertices[v - 1].split(/\s+/).slice(1).map(Number), n: normals[vn - 1] }))
    const centroid = [0, 1, 2].map((k) => parsed.reduce((sum, item) => sum + item.p[k], 0) / parsed.length)
    const ids = parsed.map(({ p, n }) => {
      const xyz = [0, 1, 2].map((k) => (centroid[k] + (p[k] - centroid[k]) * scale).toFixed(6))
      return `${emitVertex(`v ${xyz.join(' ')} ${p.slice(3).map((c) => c.toFixed(5)).join(' ')}`)}//${emitNormal(n)}`
    })
    out.push('f ' + ids.join(' '))
  }
  const target = `models/${source.split('/').pop().replace(/\.obj$/, '_light.obj')}`
  writeFileSync(join(exampleRoot, target), out.join('\n') + '\n', 'utf8')
  return target
}

// 作用：读取示例目录内 OBJ 的全部顶点，返回包围盒 min/max 与尺寸 size（m，保留 3 位）。
function objBounds(path) {
  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity]
  for (const line of readFileSync(join(exampleRoot, path), 'utf8').split('\n')) {
    if (!line.startsWith('v ')) continue
    const v = line.split(/\s+/).slice(1, 4).map(Number)
    for (let k = 0; k < 3; k += 1) { min[k] = Math.min(min[k], v[k]); max[k] = Math.max(max[k], v[k]) }
  }
  return { min, max, size: max.map((value, k) => Number((value - min[k]).toFixed(3))) }
}

// Shade canopy in OBJ Y-up: X across (width), Z along the car, gable ridge along Z.
// 作用：生成双坡遮阴棚 OBJ 文本，含 canopy_fabric（篷布网格）与 canopy_frame（立柱）两组。
// 参数（m）：width 棚宽、length 棚长、eave 檐口高、ridge 脊高、cell 篷布网格边长、post 立柱截面边长。
// 说明：篷布按 cell 划分为规则网格，高度随 |x| 线性下降，脊线沿 Z；每个方格拆成两个三角形。
function shadeCanopyObj({ width = 3.6, length = 6.4, eave = 2.4, ridge = 2.85, cell = 0.1, post = 0.06 } = {}) {
  const lines = ['# Stream Studio tarp shade canopy (generated by tools/generate-tarp-example.mjs)', '# Coordinates: Y-up, metres', 'o canopy_fabric', 'g canopy_fabric']
  // 步骤 1：篷布网格。nx × nz 个方格，顶点高度由 height(x) 给出（脊高 → 檐口高）。
  const nx = Math.round(width / cell), nz = Math.round(length / cell)
  // 由中心脊线到两侧檐口做对称线性插值，确定双坡棚顶高度。
  const height = (x) => ridge - (ridge - eave) * Math.abs(x) / (width / 2)
  for (let j = 0; j <= nz; j += 1) {
    for (let i = 0; i <= nx; i += 1) {
      const x = -width / 2 + i * width / nx, z = -length / 2 + j * length / nz
      lines.push(`v ${x.toFixed(4)} ${height(x).toFixed(4)} ${z.toFixed(4)}`)
    }
  }
  // 将网格列、行换成从 1 开始的顶点编号，每行比网格单元数多一个端点。
  const id = (i, j) => j * (nx + 1) + i + 1
  for (let j = 0; j < nz; j += 1) {
    for (let i = 0; i < nx; i += 1) {
      lines.push(`f ${id(i, j)} ${id(i, j + 1)} ${id(i + 1, j + 1)}`, `f ${id(i, j)} ${id(i + 1, j + 1)} ${id(i + 1, j)}`)
    }
  }
  // 步骤 2：立柱框架。base 为框架顶点编号起点（紧接篷布网格顶点之后），每个立方体 8 个顶点。
  let base = (nx + 1) * (nz + 1)
  lines.push('o canopy_frame', 'g canopy_frame')
  // 在给定底面中心和高度区间内生成矩形支撑构件。
  const box = (cx, cz, sx, sy0, sy1, sz) => {
    const corners = []
    for (const y of [sy0, sy1]) for (const [dx, dz] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) corners.push([cx + dx * sx / 2, y, cz + dz * sz / 2])
    for (const [x, y, z] of corners) lines.push(`v ${x.toFixed(4)} ${y.toFixed(4)} ${z.toFixed(4)}`)
    // 将构件局部编号加上已有顶点偏移，沿同一对角线拆出两个面。
    const q = (a, b, c, d) => lines.push(`f ${base + a} ${base + b} ${base + c}`, `f ${base + a} ${base + c} ${base + d}`)
    q(1, 2, 3, 4); q(5, 8, 7, 6); q(1, 5, 6, 2); q(2, 6, 7, 3); q(3, 7, 8, 4); q(4, 8, 5, 1)
    base += 8
  }
  // 四角立柱高到檐口，沿脊线两端的中间立柱高到屋脊（均略低 0.02 m，避免与篷布共面）。
  const px = width / 2 - post, pz = length / 2 - post
  for (const [x, z] of [[-px, -pz], [px, -pz], [px, pz], [-px, pz]]) box(x, z, post, 0, eave - 0.02, post)
  box(0, -pz, post, 0, ridge - 0.02, post)
  box(0, pz, post, 0, ridge - 0.02, post)
  return lines.join('\n') + '\n'
}

// 写出程序生成的遮阴棚模型。
writeFileSync(join(exampleRoot, 'models', 'shade_canopy.obj'), shadeCanopyObj(), 'utf8')

// Position files: x = north, y = east, z = height, scale, rotation (deg).
// Cars face east (OBJ +Z) and stand 7 m apart along the north axis.
// 模块：各对象的位置表（每行：x 北向、y 东向、z 高度、缩放、旋转角度），单位 m / 度。
const CAR_Y = 13
const placements = {
  bare_suv: [[7, CAR_Y, 0, 1, 0]],
  covered_car: [[14, CAR_Y, 0, 1, 0]],
  canopy_suv: [[21, CAR_Y, 0, 1, 0]],
  shade_canopy: [[21, CAR_Y, 0, 1, 0]],
  // Rows north and south of the cars plus columns west and east; crowns stay
  // at least ~1 m clear of the cars and the canopy. 20 leaf-thinned trees keep
  // the facet count (~0.66 M) under the 1 M facet-mode limit.
  trees: [
    [27.5, 4.5, 0, 0.78, 20], [27.8, 14, 0, 0.7, 140], [27.8, 23.5, 0, 0.82, 260],
    [2, 4, 0, 0.72, 310], [2, 13.5, 0, 0.68, 200], [2.5, 25.5, 0, 0.7, 75],
    [10.5, 3.5, 0, 0.74, 95], [17.5, 3, 0, 0.8, 165],
    [9, 24, 0, 0.76, 230], [17, 24.5, 0, 0.66, 35],
    [5.5, 28.5, 0, 0.62, 120], [13, 28.5, 0, 0.6, 285], [20.5, 28.5, 0, 0.64, 10],
    [28.5, 9, 0, 0.6, 205], [28.5, 18.5, 0, 0.62, 65],
    [1.5, 8.5, 0, 0.58, 150], [2, 19.5, 0, 0.62, 340],
    [6.5, 1, 0, 0.6, 250], [14, 0.8, 0, 0.58, 45], [22, 1, 0, 0.62, 180]
  ]
}
// 把位置行数组转成位置文件文本（同时用作 distribution.points）。
const pointsText = (rows) => rows.map((row) => row.join(' ')).join('\n')
for (const [name, rows] of Object.entries(placements)) {
  writeFileSync(join(exampleRoot, 'positions', `${name}_position.txt`), pointsText(rows) + '\n', 'utf8')
}

// 去除 BOM 与空行，跳过声明节点数的首行，将接下来的 48 条记录写入气象文件并以 48 开头。
// 按 EB 约定 [13,42) 对应零基节点 13–41，名义步长 1800 秒；本例默认 RayTracing 使用固定太阳角。
const meteoSource = readFileSync(join(projectRoot, 'models', 'bin_x64', 'Release', 'defined', 'meteo.txt'), 'utf8')
  .replace(/^\uFEFF/, '').split(/\r?\n/).filter((line) => line.trim())
const meteoNodes = meteoSource.slice(1, 49)
writeFileSync(join(exampleRoot, 'meteorology', 'meteo_doy214_48.txt'), `48\n${meteoNodes.join('\n')}\n`, 'utf8')

// 模块：工程配置。以默认工程为基础，覆盖传感器、光照、控制、气象；固定日期为 2019 年 DOY 214。
const project = createDefaultProject({ name: 'Tarp vehicle - covered car, shade canopy and trees', mode: 'eRaytracing', sceneX: SCENE, sceneY: SCENE, sceneHeight: 10, voxelSize: 0.25 })
project.createdAt = '2026-10-16T00:00:00.000Z'
project.updatedAt = project.createdAt
const c = project.configuration
c.outDir = 'output'
// 100 continuous bands, 400-2380 nm at 20 nm (discrete `bands` would be appended).
Object.assign(c.sensor, {
  x: 600, y: 600, bands: '', projection: 'parallel', vza: 0, vaa: 0,
  continuousBands: true, bandStart: 400, bandEnd: 2380, bandStep: 20,
  positionX: SCENE / 2, positionY: SCENE / 2, height: 500,
  image: true, temperature: false, radiationProcess: false, energyProcess: false, albedo: false
})
// Fixed sun for RayTracing/FacetRT: 13:50 local time, DOY 214, Huailai.
Object.assign(c.light, { zenith: 29.3, azimuth: 226, direct: 0.85, diffuse: 0.15 })
// Depth 16: shallower paths truncate NIR multiple scattering in the tree crowns.
Object.assign(c.control, { depth: 16, samples: 64, couplingIterations: 60, temperatureTolerance: 0.05, temperatureRelaxation: 0.5 })
Object.assign(c.meteo, {
  path: 'meteorology/meteo_doy214_48.txt', start: 13, end: 42, z: 10, Tsold: 296, SatWater: 0.45, dTime: 1800,
  latitude: 40.35, longitude: 115.78, year: 2019, timezone: 8
})

// 模块：光谱/纹理辅助构造函数。
// texture：亮度（方差）纹理；variant：带纹理的光谱文件变体；custom：单值反射率的自定义光谱。
const texture = (fileName, strength, repeatSize) => ({ enabled: true, fileName: `assets/texture-library/${fileName}`, strength, repeatSize })
const noTexture = { enabled: false, fileName: '', strength: 0.2, repeatSize: 2 }
// 以库内文件为光谱来源，关联热红外参数、预览和物理纹理设置。
const variant = (name, label, file, refTir, tauTir, preview, physical, extra = {}) => ({
  name, label, model: 'file', fileName: `assets/spectral-library/${file}.txt`, reflectance: '0.20', transmittance: '0.0', refTir, tauTir,
  previewTexture: { enabled: true, ...preview }, physicalTexture: physical, params: {}, ...extra
})
// 以直接指定的反射率构造自定义光谱，允许额外参数覆盖默认属性。
const custom = (name, label, reflectance, refTir, extra = {}) => ({
  name, label, model: 'custom', reflectance: String(reflectance), transmittance: '0.0', refTir, tauTir: 0, params: {},
  previewTexture: { enabled: false, preset: 'metal', repeatSize: 1.5 },
  physicalTexture: { enabled: false, fileName: '', strength: 0.2, repeatSize: 2 }, ...extra
})
// Each tarp has three spectrum + texture variants; pick one per mesh in the
// object attribute table (canopy_fabric / part_1__covered_car).
// Bare-soil ground: BSM spectrum with a 10 % coefficient of variation from soil mottling.
Object.assign(c.spectra.find((item) => item.name === 'soil'), {
  label: '典型土壤（BSM + 裸土斑块，CV 10%）',
  physicalTexture: { enabled: true, fileName: 'assets/texture-library/soil_mottling_variance.jpg', strength: 0.2, relativeStd: 0.1, repeatSize: 10 }
})
// 篷布光谱变体：覆车 A–D 与遮阴棚 A–D 各自在对象属性表中按网格选用一种。
const tarp = c.spectra.find((item) => item.name === 'tarp_olive_canvas')
Object.assign(tarp, variant('tarp_olive_canvas', '覆车篷布 方案A：军绿帆布 + 林地迷彩', 'tarp_olive_canvas', 0.10, 0,
  { preset: 'camouflage-woodland', repeatSize: 1.5 }, texture('camouflage_woodland_variance.jpg', 0.35, 1.5)))
c.spectra.push(
  variant('cover_desert_camo', '覆车篷布 方案B：荒漠沙色 + 荒漠迷彩', 'tarp_desert_tan', 0.09, 0,
    { preset: 'camouflage-desert', repeatSize: 1.5 }, texture('camouflage_desert_variance.jpg', 0.35, 1.5)),
  variant('cover_ir_digital', '覆车篷布 方案C：仿植被红外伪装布 + 数码迷彩', 'tarp_ir_camouflage_green', 0.06, 0,
    { preset: 'camouflage-digital', repeatSize: 1.6 }, texture('camouflage_digital_variance.jpg', 0.35, 1.6)),
  variant('canopy_tarp', '遮阴棚篷布 方案A：军绿帆布 + 帆布织纹', 'tarp_olive_canvas', 0.10, 0,
    { preset: 'canvas', repeatSize: 0.6 }, texture('canvas_weave_variance.jpg', 0.15, 0.5)),
  variant('canopy_white_stripes', '遮阴棚篷布 方案B：白色 PE 编织布 + 遮阳条纹', 'tarp_white_pe', 0.08, 0.10,
    { preset: 'stripes', repeatSize: 1.2 }, texture('stripes_variance.jpg', 0.4, 1.2)),
  variant('canopy_silver_crumpled', '遮阴棚篷布 方案C：镀铝反光膜 + 褶皱', 'tarp_silver_reflective', 0.72, 0,
    { preset: 'metal', repeatSize: 1 }, texture('crumpled_film_variance.jpg', 0.2, 2.0)),
  variant('shade_net_green_fiber', '遮阳网·绿色 HDPE（开孔 35%）', 'shade_net_green_fiber', 0.07, 0,
    { preset: 'shade-net', repeatSize: 0.3 }, { enabled: false, fileName: '', strength: 0.2, repeatSize: 2 }, { openness: 0.35 }),
  // 注意：下方 camo_class_* 是多光谱迷彩的分类光谱，由 classTexture 中的颜色 → spectralName 映射引用。
  // Class spectra for the multispectral camouflage (no brightness texture of their own).
  variant('camo_class_light_green', '迷彩类别·浅绿斑（仿植被伪装布）', 'tarp_ir_camouflage_green', 0.06, 0, { preset: 'canvas', repeatSize: 0.6 }, noTexture),
  variant('camo_class_dark_green', '迷彩类别·深绿斑（军绿帆布）', 'tarp_olive_canvas', 0.10, 0, { preset: 'canvas', repeatSize: 0.6 }, noTexture),
  variant('camo_class_brown', '迷彩类别·褐斑（仿土壤）', 'soil_dry_loam', 0.07, 0, { preset: 'canvas', repeatSize: 0.6 }, noTexture),
  variant('camo_class_black', '迷彩类别·黑斑（炭黑涂层）', 'shade_net_black_fiber', 0.06, 0, { preset: 'canvas', repeatSize: 0.6 }, noTexture),
  variant('cover_multispectral_woodland', '覆车篷布 方案D：多光谱林地迷彩（分类纹理）', 'tarp_olive_canvas', 0.10, 0,
    { preset: 'camouflage-woodland', repeatSize: 1.5 }, noTexture, {
      classTexture: { enabled: true, fileName: 'assets/texture-library/class_woodland_4.png', repeatSize: 1.5, classes: [
        { color: '#566334', spectralName: 'camo_class_light_green' },
        { color: '#34401f', spectralName: 'camo_class_dark_green' },
        { color: '#6e5232', spectralName: 'camo_class_brown' },
        { color: '#1e1f19', spectralName: 'camo_class_black' }
      ] }
    }),
  variant('canopy_net_damaged', '遮阴棚篷布 方案D：绿色遮阳网 + 破损（开孔率纹理）', 'shade_net_green_fiber', 0.07, 0,
    { preset: 'canvas', repeatSize: 0.6 }, noTexture, {
      opennessTexture: { enabled: true, fileName: 'assets/texture-library/openness_damaged_net.png', repeatSize: 3, minOpenness: 0.2, maxOpenness: 0.9, levels: 8 }
    }),
  custom('car_paint_white', '白色车漆', 0.70, 0.08),
  custom('car_trim_grey', '灰色饰件', 0.20, 0.08),
  custom('car_glass', '车窗/车灯玻璃', 0.08, 0.16),
  custom('tyre_rubber', '轮胎橡胶', 0.05, 0.06),
  custom('steel_frame', '镀锌钢管支架', 0.30, 0.30)
)
// 模块：材料与热参数（FacetEB 薄板模型 membrane）。
c.materials.push(
  // 0.8 mm steel ~ 3100 J m-2 K-1 plus trim and interior coupling; single shell, both sides convective.
  { name: 'thin_steel_shell', label: '薄钢壳（车身/支架，FacetEB 薄板）', type: 'Building', energyModel: 'membrane', params: { heatCapacityPerArea: 6000, convectiveScale: 1 } }
)
c.thermals.push({ name: 'canopy_temperature', label: '遮阴棚初始温度', sunlitTemperature: 315, shadedTemperature: 303 })

// 模块：对象表。mesh 描述 OBJ 内一个分组的光谱/热/材料/冠层绑定；suvMeshes 是 SUV 六个分组的默认绑定。
const mesh = (name, spectralName, thermalName, materialName, canopyName = 'rigid_body') => ({ name, spectralName, thermalName, materialName, canopyName })
// 为不同车辆实例分别生成车漆、车窗等部件的光谱和热材料绑定表。
const suvMeshes = () => [
  mesh('White', 'car_paint_white', 'vehicle_temperature', 'thin_steel_shell'),
  mesh('Windows', 'car_glass', 'vehicle_temperature', 'thin_steel_shell'),
  mesh('Black', 'tyre_rubber', 'vehicle_temperature', 'thin_steel_shell'),
  mesh('Grey', 'car_trim_grey', 'vehicle_temperature', 'thin_steel_shell'),
  mesh('Headlights', 'car_glass', 'vehicle_temperature', 'thin_steel_shell'),
  mesh('TailLights', 'car_glass', 'vehicle_temperature', 'thin_steel_shell')
]
// 作用：构造一个对象条目；dimensions 取自 OBJ 包围盒，分布模式为手动（manual）位置文件。
// 对象级 spectralName 等取第一个 mesh 的设置作为缺省值。
const object = (name, label, type, fileName, positions, meshes, extra = {}) => {
  const rows = placements[positions]
  return {
    name, label, type, fileName, positionFile: `positions/${positions}_position.txt`, shape: 'cube',
    dimensions: objBounds(fileName).size,
    spectralName: meshes[0].spectralName, thermalName: meshes[0].thermalName, materialName: meshes[0].materialName, canopyName: meshes[0].canopyName,
    meshes,
    distribution: { mode: 'manual', basis: 'count', count: rows.length, minX: 0, maxX: SCENE, minY: 0, maxY: SCENE, z: 0, scaleMin: 1, scaleMax: 1, seed: 1, offsetX: 0, offsetY: 0, offsetZ: 0, points: pointsText(rows) },
    instanceCount: rows.length,
    ...extra
  }
}
// 裸车与棚下车共用同一份 SUV 模型文件，仅位置文件不同。
const suvModel = localModel(SUV)
const items = [
  object('bare_suv', '裸车 SUV（对照）', 'Vehicle', suvModel, 'bare_suv', suvMeshes()),
  object('covered_car', '篷布覆盖车', 'Vehicle', localModel(COVERED_CAR), 'covered_car', [
    mesh('part_1__covered_car', 'tarp_olive_canvas', 'tarp_temperature', 'tarp_fabric'),
    mesh('part_2__covered_car', 'tyre_rubber', 'vehicle_temperature', 'thin_steel_shell')
  ]),
  object('canopy_suv', '遮阴棚下 SUV', 'Vehicle', suvModel, 'canopy_suv', suvMeshes()),
  object('shade_canopy', '篷布遮阴棚', 'Building', 'models/shade_canopy.obj', 'shade_canopy', [
    mesh('canopy_fabric', 'canopy_tarp', 'canopy_temperature', 'tarp_fabric'),
    mesh('canopy_frame', 'steel_frame', 'building_temperature', 'thin_steel_shell')
  ]),
  object('street_trees', '行道树', 'Vegetation', lightTreeObj(TREE), 'trees', [
    mesh('part_1__tree_small_02_branches', 'tree_wood', 'tree_wood_temperature', 'tree_branch_wood', 'tree_branch_rigid'),
    mesh('part_2__tree_small_02_leaves', 'broadleaf_tree_leaf', 'vegetation_temperature', 'leaf_c3', 'tree_leaf_canopy'),
    mesh('part_3__tree_small_02_trunk', 'tree_wood', 'tree_wood_temperature', 'tree_trunk_wood', 'tree_trunk_rigid')
  ])
]
c.objects = { count: items.length, names: items.map((item) => item.name), items }

// 模块：拷贝资源。收集光谱、纹理与大气 LUT 引用的 assets/ 文件，复制到示例目录以便独立分发。
// Keep "assets/..." paths and copy the files beside project.json; the server
// prefers a project-local copy over the shared Stream Studio resources.
const sharedAssets = new Set([c.atmosphere.lutFile])
for (const spectrum of c.spectra) {
  for (const file of [spectrum.fileName, spectrum.physicalTexture?.fileName, spectrum.classTexture?.fileName, spectrum.opennessTexture?.fileName]) if (file) sharedAssets.add(file)
}
for (const file of sharedAssets) {
  if (!String(file).startsWith('assets/')) continue
  mkdirSync(dirname(join(exampleRoot, file)), { recursive: true })
  copyFileSync(join(projectRoot, file), join(exampleRoot, file))
}

// 模块：校验并输出 project.json，最后打印各对象尺寸与实例数。
const validation = validateProject(project)
if (!validation.valid) throw new Error(validation.errors.join('; '))
writeFileSync(join(exampleRoot, 'project.json'), stringifyProject(project), 'utf8')
console.log(`Generated ${exampleRoot}`)
for (const item of items) console.log(`${item.name}: dimensions ${item.dimensions.join(' x ')} m, instances ${item.instanceCount}`)
console.log(`Copied ${sharedAssets.size} shared assets`)
