// ==========================================================================
// 文件：write-build-manifest.mjs
// 功能：构建完成后，在运行时目录写 build-manifest.json，记录本次构建所用源码与已部署着色器二进制的
//   SHA-256，用来判断"部署的引擎/着色器是否由当前源码构建"。命令行：
//   node tools/write-build-manifest.mjs [运行时目录，缺省 models/bin_x64/Release]。
// 主要步骤：
//   1. 收集源码清单（histream、stream、前端、服务端、部分 tools、package.json）并逐个算 SHA-256，
//      再对清单整体算 sourceTreeSha256
//   2. 列出 CMake 实际生成的 SPIR-V 模块（builtShaderModules，需与引擎的 stream-engine CMake 规则同步），
//      与运行时 shader/ 目录里实际存在的 .spv 比较：已构建、过期（stale，不是本次构建产物）、缺失（missing）
//   3. 读取 git 提交与工作区是否有改动（dirty）；Git 不可用时只告警
//   4. 记录 stream-engine 和运行时附带的文件（lavapipe 等）的哈希
//   5. 写 build-manifest.json（kind = stream-studio-build，schemaVersion 1），并向 stdout 打印摘要 JSON
// 关系：build-engine.ps1 在引擎构建后传入对应配置的运行时目录；环境变量 GIT_EXECUTABLE 可指定 git 路径。
//   检查清单里的 tools 文件（runtime-scene、surface-textures、png、tarp-cover、usd-export、usd-import）
//   是服务端运行时会用到的脚本，改动它们会改变 sourceTreeSha256。
// ==========================================================================

// Record the exact source and deployed shader binaries of a completed build.
import fs from 'node:fs'
import path from 'node:path'
import crypto from 'node:crypto'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const engineSource = path.join(root, 'models/engine')
const runtime = path.resolve(root, process.argv[2] || 'models/bin_x64/Release')
// 对文件原始字节计算 SHA-256 用于构建溯源。
const sha256 = file => crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex')
// 作用：递归列出 directory 下满足 predicate 的文件，按路径排序返回（保证清单顺序稳定、哈希可复现）。
function inventory(directory, predicate) {
  const files = []
  for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
    const file = path.join(directory, entry.name)
    if (entry.isDirectory()) files.push(...inventory(file, predicate))
    else if (entry.isFile() && predicate(file)) files.push(file)
  }
  return files.sort()
}
// 步骤 1：源码清单。包含构建脚本、histream 源码与着色器、stream 引擎源码与类别表、
//   前端（src/renderer）、服务端（server.mjs、server/）、被服务端使用的 tools 脚本与 package.json。
const sourceFiles = [
  ...inventory(engineSource, file => path.basename(file) === 'CMakeLists.txt' ||
    /\.(cpp|c|h|hpp|inl|glsl|comp|rgen|rchit|rint|rmiss|vert|frag|cmake|cpp\.in)$/.test(file)),
  ...['resources/shared/Esky_.dat', 'resources/shared/Esun_.dat',
    'resources/stream/classes.json', 'shared/optics/optipar_new.csv']
    .map(file => path.join(engineSource, file)),
  path.join(root, 'tests/003-urban/urban_block/meteorology/meteo_default.txt'),
  ...inventory(path.join(root, 'src/renderer'), p => /\.(js|html|css)$/.test(p)),
  path.join(root, 'server.mjs'),
  ...inventory(path.join(root, 'server'), p => /\.mjs$/.test(p)),
  ...['tools/runtime-scene.mjs', 'tools/surface-textures.mjs', 'tools/png.mjs',
    'tools/tarp-cover.mjs', 'tools/usd-export.mjs', 'tools/usd-import.mjs']
    .map(file => path.join(root, file)),
  path.join(root, 'package.json')
]
const sources = [...new Set(sourceFiles)]
  .map(file => ({ path: path.relative(root, file).replaceAll('\\', '/'), sha256: sha256(file) }))
// 步骤 2：着色器二进制核对（下方原有注释说明了 stale 与 missing 的含义）。
//   路径比较统一转小写；voxeleb 的 *_most 与 scattering_trace 为带宏变体的额外产物。
// SPIR-V modules the CMake build actually produces (keep in sync with
// models/engine/cmake/histream/CMakeLists.txt). The runtime shader/ directory also holds
// files that are copied, not compiled (copy-core-shaders.cmake never deletes
// deployed files), e.g. old shader/cases/VoxelTriTracing/*.spv; those are listed
// separately as staleShaderBinaries so "manifest matches" means "built from
// the current sources" and nothing else.
const facetShaders = ['visibility.vert', 'visibility.frag', 'visibility_resolve.comp', 'direct_resolve.comp',
  'visibility_rayquery.comp', 'direct_rayquery.comp', 'graph_build.comp', 'radiosity.comp', 'ground_mean.comp', 'incident.comp',
  'image.comp']
const builtShaderModules = new Set([
  ...['offline.rgen', 'closestHit.rchit', 'rmiss.rmiss', 'shadow.rmiss'].map(file => `raytracing/${file}.spv`),
  ...[...facetShaders, 'spectral.comp'].map(file => `facetrt/${file}.spv`),
  ...[...facetShaders, 'energy.comp'].map(file => `faceteb/${file}.spv`),
  ...['voxeleb', 'voxelrt'].flatMap(kind => fs.readdirSync(path.join(engineSource, kind, 'shader'))
    .filter(file => file.endsWith('.comp')).map(file => `${kind}/${file}.spv`)),
  // VoxelEB Monin-Obukhov variants compiled with -DVOXELEB_MOST (CMakeLists.txt).
  ...['aeresist', 'budget', 'evapo'].map(name => `voxeleb/${name}_most.comp.spv`),
  // VoxelEB scattering ray tracing stages compiled with -DSCATTER_TRACE_STAGE.
  'voxeleb/voxelrad_scattering_trace.comp.spv'
].map(file => file.toLowerCase()))
const deployedShaderBinaries = inventory(path.join(runtime, 'shader'), p => p.endsWith('.spv'))
  .map(file => ({ path: path.relative(runtime, file).replaceAll('\\', '/'), sha256: sha256(file) }))
// 去掉运行时路径前缀后核对是否为已编译着色器。
const isBuiltShader = entry => builtShaderModules.has(entry.path.replace(/^shader\//, '').toLowerCase())
const shaderBinaries = deployedShaderBinaries.filter(isBuiltShader)
const staleShaderBinaries = deployedShaderBinaries.filter(entry => !isBuiltShader(entry))
const missingShaderBinaries = [...builtShaderModules]
  .filter(module => !shaderBinaries.some(entry => entry.path.replace(/^shader\//, '').toLowerCase() === module))
if (staleShaderBinaries.length) console.warn(`write-build-manifest: ${staleShaderBinaries.length} deployed .spv not produced by this build (listed as staleShaderBinaries): ${staleShaderBinaries.map(entry => entry.path).join(', ')}`)
if (missingShaderBinaries.length) console.warn(`write-build-manifest: ${missingShaderBinaries.length} expected .spv missing from runtime: ${missingShaderBinaries.join(', ')}`)
// 步骤 3：记录 git HEAD 与工作区是否有未提交改动；失败时 commit 为空串、dirty 为 null。
let commit = '', dirty = null
const git = process.env.GIT_EXECUTABLE || 'git'
try {
  commit = execFileSync(git, ['rev-parse', 'HEAD'], { cwd: root, encoding: 'utf8' }).trim()
  dirty = Boolean(execFileSync(git, ['-c', 'core.safecrlf=false', 'status', '--porcelain=v1'], { cwd: root, encoding: 'utf8' }).trim())
} catch { console.warn('write-build-manifest: Git unavailable; set GIT_EXECUTABLE to record commit and dirty state.') }
// 步骤 4：引擎主程序与运行时附带二进制（只记录存在的文件）。
const engine = path.join(runtime, process.platform === 'win32' ? 'stream-engine.exe' : 'stream-engine')
const runtimeBinaries = ['defined/meteo.txt', 'defined/optipar.txt', 'defined/Esun_.dat', 'defined/Esky_.dat',
  'stream-defined/classes.json', 'lavapipe/vulkan_lvp.dll', 'lavapipe/lvp_icd.x86_64.json']
  .map(file => path.join(runtime, file))
  .filter(file => fs.existsSync(file))
  .map(file => ({ path: path.relative(runtime, file).replaceAll('\\', '/'), sha256: sha256(file) }))
// 步骤 4b：记录引擎自报的能力（--capabilities），并在像元 Vulkan 加速缺失时告警——
//   防止发版时“静默降级”（加速默认开启，只有显式 -DisableStreamVulkan 才会关闭）。读不到只告警，不影响清单。
let capabilities = null
try {
  const reported = JSON.parse(execFileSync(engine, ['--capabilities'], { cwd: runtime, encoding: 'utf8', timeout: 30000 }))
  capabilities = { modes: reported.modes, pixelVulkan: reported.pixelVulkan === true, usdImport: reported.usdImport === true }
  if (!capabilities.pixelVulkan) console.warn('write-build-manifest: this engine was built WITHOUT the pixel Vulkan accelerator (pixelVulkan=false). It is on by default; was -DisableStreamVulkan used?')
} catch (error) { console.warn(`write-build-manifest: could not read the engine capabilities: ${error.message}`) }
// 步骤 5：组装清单并写盘。sourceTreeSha256 = 对 sources 数组的 JSON 求哈希，用于一眼比较源码树是否变化。
const manifest = {
  kind: 'stream-studio-build', schemaVersion: 1,
  applicationVersion: JSON.parse(fs.readFileSync(path.join(root, 'package.json'), 'utf8')).version,
  createdAt: new Date().toISOString(), commit, dirty,
  sourceTreeSha256: crypto.createHash('sha256').update(JSON.stringify(sources)).digest('hex'),
  engine: { path: path.basename(engine), sha256: sha256(engine) }, capabilities,
  runtimeBinaries, sources, shaderBinaries, staleShaderBinaries, missingShaderBinaries
}
fs.writeFileSync(path.join(runtime, 'build-manifest.json'), JSON.stringify(manifest, null, 2) + '\n')
console.log(JSON.stringify({ version: manifest.applicationVersion, engineSHA256: manifest.engine.sha256,
  sourceTreeSHA256: manifest.sourceTreeSha256, shaderCount: shaderBinaries.length,
  pixelVulkan: capabilities?.pixelVulkan ?? null,
  staleShaderCount: staleShaderBinaries.length, missingShaderCount: missingShaderBinaries.length }))
