// ==========================================================================
// 文件：stage-package-assets.mjs
// 功能：打包前把 assets/ 整理到 .packaging/assets/（安装包使用的精简资源副本），
//       排除体积过大、生成产物与源数据，并同步重写 OBJ 库与 RAMI 库的 catalog.json；
//       另把 tests/catalog.json 列出的内置示例（2026-11-27 起位于 tests/ 下）整理到 .packaging/tests/，
//       保持 tests/<编号-名称>/<示例>/ 的相对布局（服务端按 <资源根>/tests 读取示例），不带 tests/inputs。
// 主要步骤：
//   1. scan：递归扫描 assets/，记录 >15 MiB 的 OBJ、_*_source 目录
//   2. findIncompleteRamiScenes：含超大 OBJ 的 RAMI 场景整体剔除（避免场景残缺）
//   3. copyTree：删除旧的 .packaging/assets 后复制，按 excluded() 规则跳过
//   4. rewriteObjCatalog / rewriteRamiCatalog：把被剔除的模型、场景从目录 JSON 中移除
//   5. stageExamples：按 tests/catalog.json 逐个复制示例目录（跳过 output、__pycache__、*.log）及 catalog.json
//   6. stageEngineRuntime：读 models/bin_x64/Release 中每个 exe/dll 的导入表，把引擎依赖但不随引擎、
//      也非 Windows 自带的 DLL（VC++ 运行库、vulkan-1.dll）复制到 .packaging/engine-runtime/，
//      打包时并入 <resources>/engine；找不到来源即中止（2026-12-05，见 docs/release-next-draft.md）
//   7. stagePythonRuntime（2026-12-06）：只在 --python-only 时运行（开发者自用）。2026-12-09 起安装包不打包 Python
//      （不带解释器，也不带 python/stream-* 包），主流程只删除旧的 .packaging/python。
//      该函数把 tools/build-python-runtime.mjs 建的干净 Python 3.12 环境按白名单、
//      conda 依赖闭包与导入表挑到 .packaging/python（另带 python/stream-* 各包到 stream-packages/），并做一次自检；
//      没有干净环境时降级用 C:\work\miniconda 并在 runtime-manifest.json 标 fallback。
//   8. 打印统计（文件数、体积、各类排除项数量、随包运行库）
// 排除规则：超大 OBJ；crop 目录下不在白名单的 OBJ（只带 4 个作物模型）；log_nvprosample.txt；
//       _*_source 目录；含超大模型的 RAMI 场景目录。
// 约定：路径比较使用绝对路径；体积上限 MAX_OBJ_BYTES = 15 MiB。
// ==========================================================================

import { existsSync } from 'node:fs'
import { spawnSync } from 'node:child_process'
import { copyFile, mkdir, readFile, readdir, rm, stat, writeFile } from 'node:fs/promises'
import { basename, delimiter, dirname, extname, join, relative, resolve, sep } from 'node:path'
import { fileURLToPath } from 'node:url'
import { peImports } from './pe-imports.mjs'

const MAX_OBJ_BYTES = 15 * 1024 * 1024
const projectRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const sourceRoot = join(projectRoot, 'assets')
const targetRoot = join(projectRoot, '.packaging', 'assets')
const testsRoot = join(projectRoot, 'tests')
const examplesTarget = join(projectRoot, '.packaging', 'tests')
const engineSource = join(projectRoot, 'models', 'bin_x64', 'Release')
const engineRuntimeTarget = join(projectRoot, '.packaging', 'engine-runtime')
// Windows 自带的 DLL（Windows 10/11 与 Server 2016+ 都有），引擎导入它们无需随包。
// 不在此表、也不在引擎目录里的导入都必须由 stageEngineRuntime 找到来源，否则中止打包。
// mf/mfplat/mfreadwrite 在 N 版与 Server 上需要“媒体功能包”，只被 OpenCV 视频模块引用，引擎不加载。
const SYSTEM_DLLS = new Set([
  'advapi32', 'avicap32', 'avifil32', 'bcrypt', 'cfgmgr32', 'comctl32', 'comdlg32', 'crypt32', 'd3d11', 'dbghelp',
  'dwmapi', 'dxgi', 'gdi32', 'imm32', 'iphlpapi', 'kernel32', 'mf', 'mfplat', 'mfreadwrite', 'mpr', 'msvfw32',
  'ncrypt', 'netapi32', 'normaliz', 'ntdll', 'ole32', 'oleaut32', 'opengl32', 'powrprof', 'psapi', 'rpcrt4',
  'secur32', 'setupapi', 'shcore', 'shell32', 'shlwapi', 'ucrtbase', 'user32', 'userenv', 'uxtheme', 'version',
  'winhttp', 'wininet', 'winmm', 'wintrust', 'wldap32', 'ws2_32'
].map((name) => `${name}.dll`))
// 不进安装包的引擎目录可执行文件（与 electron-builder.yml 的 filter 一致），不参与运行库核对。
const unpackagedExecutable = (name) =>
  /^(histream|histream-usd|stream|stream_old_audit)\.exe$/i.test(name) || /^histream_.*_tests\.exe$/i.test(name)
const cropModelRoot = join(sourceRoot, 'obj-library', 'crop')
// 作物模型白名单：crop 目录下只打包这 4 个 OBJ，其余作物模型不进安装包。
const packagedCropModels = new Set([
  join(cropModelRoot, 'maize-growth', 'maize_stage_04.obj'),
  join(cropModelRoot, 'wheat.obj'),
  join(cropModelRoot, 'rice.obj'),
  join(cropModelRoot, 'sunflower.obj')
])

const sourceDirectories = new Set()
const generatedOutputDirectories = new Set() // 保留：assets/ 内不再有示例，通常为空
let exampleCount = 0
const oversizedObjects = new Map()
const excludedSceneDirectories = new Set()
let copiedFiles = 0
let copiedBytes = 0

// 判断 path 是否位于 directory 内（含自身）；用相对路径是否以 .. 开头判定。
function isInside(path, directory) {
  const local = relative(directory, path)
  return local === '' || (!local.startsWith(`..${sep}`) && local !== '..')
}

// 步骤 1：递归扫描。命中的 output / _*_source 目录只记录、不再深入；超大 OBJ 记录其字节数。
async function scan(path) {
  for (const entry of await readdir(path, { withFileTypes: true })) {
    const fullPath = join(path, entry.name)
    if (entry.isDirectory()) {
      if (/^_.*_source$/i.test(entry.name)) {
        sourceDirectories.add(fullPath)
        continue
      }
      await scan(fullPath)
      continue
    }
    if (!entry.isFile() || extname(entry.name).toLowerCase() !== '.obj') continue
    const info = await stat(fullPath)
    if (info.size > MAX_OBJ_BYTES) oversizedObjects.set(fullPath, info.size)
  }
}

// 步骤 2：按 catalog.json 逐个读取 RAMI 场景清单，其中任一 OBJ 超限则整场景目录加入排除集合。
async function findIncompleteRamiScenes() {
  const catalogPath = join(sourceRoot, 'rami-library', 'catalog.json')
  const catalog = JSON.parse(await readFile(catalogPath, 'utf8'))
  for (const scene of catalog.scenes || []) {
    const manifestPath = resolve(dirname(catalogPath), scene.manifest)
    const manifest = JSON.parse(await readFile(manifestPath, 'utf8'))
    const hasOversizedObject = (manifest.objects || []).some((object) =>
      oversizedObjects.has(resolve(dirname(manifestPath), object.file)))
    if (hasOversizedObject) excludedSceneDirectories.add(dirname(manifestPath))
  }
}

// 排除判定：对文件或目录路径都适用（目录命中则其子树被跳过）。
function excluded(path) {
  if (oversizedObjects.has(path)) return true
  if (extname(path).toLowerCase() === '.obj' && isInside(path, cropModelRoot) && !packagedCropModels.has(path)) return true
  if (path.toLowerCase().endsWith(`${sep}log_nvprosample.txt`)) return true
  for (const directory of generatedOutputDirectories) if (isInside(path, directory)) return true
  for (const directory of sourceDirectories) if (isInside(path, directory)) return true
  for (const directory of excludedSceneDirectories) if (isInside(path, directory)) return true
  return false
}

// 递归复制资产目录并创建所需目标层级。
async function copyTree(source, target) {
  await mkdir(target, { recursive: true })
  for (const entry of await readdir(source, { withFileTypes: true })) {
    const sourcePath = join(source, entry.name)
    if (excluded(sourcePath)) continue
    const targetPath = join(target, entry.name)
    if (entry.isDirectory()) {
      await copyTree(sourcePath, targetPath)
    } else if (entry.isFile()) {
      await mkdir(dirname(targetPath), { recursive: true })
      await copyFile(sourcePath, targetPath)
      const info = await stat(sourcePath)
      copiedFiles += 1
      copiedBytes += info.size
    }
  }
}

// 作用：重写打包副本的 obj-library/catalog.json：删除被排除的模型，并同步清理 defaultSets 中失效的 id。
async function rewriteObjCatalog() {
  const sourceCatalog = join(sourceRoot, 'obj-library', 'catalog.json')
  const targetCatalog = join(targetRoot, 'obj-library', 'catalog.json')
  const catalog = JSON.parse(await readFile(sourceCatalog, 'utf8'))
  catalog.models = (catalog.models || []).filter((model) =>
    !excluded(resolve(dirname(sourceCatalog), model.file)))
  const includedIds = new Set(catalog.models.map((model) => model.id))
  for (const defaults of Object.values(catalog.defaultSets || {})) {
    if (Array.isArray(defaults.typical)) {
      defaults.typical = defaults.typical.filter((id) => includedIds.has(id))
    }
    if (defaults.simple && !includedIds.has(defaults.simple)) delete defaults.simple
  }
  await writeFile(targetCatalog, `${JSON.stringify(catalog, null, 2)}\n`, 'utf8')
}

// 作用：重写打包副本的 rami-library/catalog.json，去掉被排除的场景。
async function rewriteRamiCatalog() {
  const sourceCatalog = join(sourceRoot, 'rami-library', 'catalog.json')
  const targetCatalog = join(targetRoot, 'rami-library', 'catalog.json')
  const catalog = JSON.parse(await readFile(sourceCatalog, 'utf8'))
  catalog.scenes = (catalog.scenes || []).filter((scene) =>
    !excludedSceneDirectories.has(dirname(resolve(dirname(sourceCatalog), scene.manifest))))
  await writeFile(targetCatalog, `${JSON.stringify(catalog, null, 2)}\n`, 'utf8')
}

// 作用：按 tests/catalog.json 把内置示例复制到 .packaging/tests（相对布局不变）。示例目录里的 output/、
// __pycache__、*.log 不带；目录里没有的条目直接报错，避免安装包缺示例。
async function stageExamples() {
  const catalogPath = join(testsRoot, 'catalog.json')
  const catalog = JSON.parse((await readFile(catalogPath, 'utf8')).replace(/^\uFEFF/, ''))
  await rm(examplesTarget, { recursive: true, force: true })
  await mkdir(examplesTarget, { recursive: true })
  await copyFile(catalogPath, join(examplesTarget, 'catalog.json'))
  // 2026-12-15：.stream-runtime-*（服务端运行时暂存）也不带。
  const skip = (name) => name.toLowerCase() === 'output' || name === '__pycache__' || name.toLowerCase().endsWith('.log') ||
    name.startsWith('.stream-runtime-')
  // 按示例筛选规则准备安装包中的工程副本。
  const copyExample = async (source, target) => {
    await mkdir(target, { recursive: true })
    for (const entry of await readdir(source, { withFileTypes: true })) {
      if (skip(entry.name)) continue
      const sourcePath = join(source, entry.name)
      const targetPath = join(target, entry.name)
      if (entry.isDirectory()) await copyExample(sourcePath, targetPath)
      else if (entry.isFile()) {
        await copyFile(sourcePath, targetPath)
        const info = await stat(sourcePath)
        copiedFiles += 1
        copiedBytes += info.size
      }
    }
  }
  // 2026-12-15：变体工程（如 011-lidar-forest/airborne）用 ../positions、../meteorology 引用案例级共享输入；
  // 只复制工程目录会漏掉它们，安装后示例必败。这里把工程 JSON 里所有落在工程目录之外、tests/ 之内的相对引用一并复制
  // （文件按原相对布局复制；引用的是目录时整目录复制）。
  const copied = new Set()
  // 解析工程引用并补齐共享输入。
  const copySharedReferences = async (projectFile) => {
    const projectDir = dirname(projectFile)
    let project
    try { project = JSON.parse((await readFile(projectFile, 'utf8')).replace(/^\uFEFF/, '')) } catch { return }
    const references = []
    // 递归查找工程对象中的相对文件引用。
    const walk = (value) => {
      if (typeof value === 'string') { if (/^\.\.[\\/]/.test(value)) references.push(value) }
      else if (Array.isArray(value)) value.forEach(walk)
      else if (value && typeof value === 'object') Object.values(value).forEach(walk)
    }
    walk(project)
    for (const reference of references) {
      const source = resolve(projectDir, reference)
      if (!isInside(source, testsRoot) || isInside(source, projectDir) || copied.has(source) || !existsSync(source)) continue
      copied.add(source)
      const target = join(examplesTarget, relative(testsRoot, source))
      const info = await stat(source)
      if (info.isDirectory()) await copyExample(source, target)
      else if (info.isFile()) {
        await mkdir(dirname(target), { recursive: true })
        await copyFile(source, target)
        copiedFiles += 1
        copiedBytes += info.size
      }
    }
  }
  for (const example of catalog.examples || []) {
    if (!example.project) continue
    const projectFile = resolve(projectRoot, example.project)
    if (!isInside(projectFile, testsRoot)) throw new Error(`示例 ${example.id} 的 project 不在 tests/ 内：${example.project}`)
    await stat(projectFile).catch(() => { throw new Error(`示例 ${example.id} 的工程文件不存在：${example.project}`) })
    const sourceDirectory = dirname(projectFile)
    await copyExample(sourceDirectory, join(examplesTarget, relative(testsRoot, sourceDirectory)))
    await copySharedReferences(projectFile)
    exampleCount += 1
  }
}

// 作用：按版本号比较 "14.50.35710" 这类目录名（数值逐段比较）。
function compareVersions(left, right) {
  const a = left.split('.').map(Number)
  const b = right.split('.').map(Number)
  for (let index = 0; index < Math.max(a.length, b.length); index++) {
    const difference = (a[index] || 0) - (b[index] || 0)
    if (difference) return difference
  }
  return 0
}

// 作用：列出可再发行 VC++ 运行库所在目录（含 *.CRT 与 *.OpenMP 子目录）。
// STREAM_VC_REDIST_DIR 可指定 ...\VC\Redist\MSVC\<版本>\x64；否则在 Visual Studio 安装目录里取最高版本。
async function vcRedistDirectories() {
  const roots = []
  if (process.env.STREAM_VC_REDIST_DIR) roots.push(process.env.STREAM_VC_REDIST_DIR)
  else {
    for (const programFiles of [process.env.ProgramFiles, process.env['ProgramFiles(x86)']].filter(Boolean)) {
      const studioRoot = join(programFiles, 'Microsoft Visual Studio')
      if (!existsSync(studioRoot)) continue
      for (const version of await readdir(studioRoot)) {
        const versionRoot = join(studioRoot, version)
        for (const edition of await readdir(versionRoot).catch(() => [])) {
          const msvcRoot = join(versionRoot, edition, 'VC', 'Redist', 'MSVC')
          for (const toolset of await readdir(msvcRoot).catch(() => [])) {
            if (/^\d+(\.\d+)+$/.test(toolset) && existsSync(join(msvcRoot, toolset, 'x64'))) roots.push(join(msvcRoot, toolset, 'x64'))
          }
        }
      }
    }
    roots.sort((left, right) => compareVersions(basename(dirname(right)), basename(dirname(left))))
    roots.splice(1)
  }
  const directories = []
  for (const root of roots) {
    for (const entry of await readdir(root, { withFileTypes: true }).catch(() => [])) {
      if (entry.isDirectory() && /^Microsoft\.VC\d+\.(CRT|OpenMP)$/i.test(entry.name)) directories.push(join(root, entry.name))
    }
  }
  return directories
}

// 作用：Vulkan 加载器（vulkan-1.dll，Khronos，Apache-2.0）的候选来源，按优先级排列。
function vulkanLoaderCandidates() {
  return [
    process.env.STREAM_VULKAN_LOADER,
    process.env.VULKAN_SDK && join(process.env.VULKAN_SDK, 'Bin', 'vulkan-1.dll'),
    join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'vulkan-1.dll')
  ].filter((path) => path && existsSync(path))
}

// 作用：按引擎目录里每个 exe/dll 的导入表，找出既不随引擎、也不是 Windows 自带的 DLL
// （VC++ 运行库、vulkan-1.dll），复制到 .packaging/engine-runtime（打包时并入 <resources>/engine）。
// 找不到来源就中止打包：缺这些 DLL 的安装包在没有显卡驱动或没装 VC++ 运行库的机器上任何运行都起不来。
async function stageEngineRuntime() {
  if (!existsSync(engineSource)) throw new Error(`引擎目录不存在：${engineSource}（先运行 npm run build:engine）`)
  const required = new Map() // 小写名 → 引用它的文件
  // 扫描资源子树，收集需要随包复制的文件。
  const walk = async (directory) => {
    const entries = await readdir(directory, { withFileTypes: true })
    const present = new Set(entries.filter((entry) => entry.isFile()).map((entry) => entry.name.toLowerCase()))
    for (const entry of entries) {
      const path = join(directory, entry.name)
      if (entry.isDirectory()) {
        if (!/^(defined|\.analysis|shader)$/i.test(entry.name)) await walk(path)
        continue
      }
      if (!/\.(exe|dll)$/i.test(entry.name) || unpackagedExecutable(entry.name)) continue
      const { imports } = peImports(await readFile(path))
      for (const name of imports) {
        const key = name.toLowerCase()
        if (present.has(key) || /^(api|ext)-ms-/.test(key) || SYSTEM_DLLS.has(key)) continue
        if (directory !== engineSource && existsSync(join(engineSource, name))) continue
        if (!required.has(key)) required.set(key, [])
        required.get(key).push(relative(engineSource, path))
      }
    }
  }
  await walk(engineSource)

  const sourceDirectories = await vcRedistDirectories()
  const vulkanLoaders = vulkanLoaderCandidates()
  await rm(engineRuntimeTarget, { recursive: true, force: true })
  await mkdir(engineRuntimeTarget, { recursive: true })
  const staged = []
  const unresolved = []
  for (const [name, users] of required) {
    const candidates = name === 'vulkan-1.dll' ? vulkanLoaders : sourceDirectories.map((directory) => join(directory, name))
    const source = candidates.find((path) => existsSync(path))
    if (!source) { unresolved.push(`${name}（被 ${users.slice(0, 3).join('、')}${users.length > 3 ? ` 等 ${users.length} 个文件` : ''} 引用）`); continue }
    const fileName = basename(source)
    await copyFile(source, join(engineRuntimeTarget, fileName))
    staged.push({ name: fileName, source, bytes: (await stat(source)).size })
  }
  if (unresolved.length) {
    throw new Error(`引擎依赖的以下 DLL 既不在引擎目录、也不是 Windows 自带，且没有找到可随包的来源：\n  ${unresolved.join('\n  ')}\n` +
      '  VC++ 运行库可用 STREAM_VC_REDIST_DIR 指定 ...\\VC\\Redist\\MSVC\\<版本>\\x64；vulkan-1.dll 可用 STREAM_VULKAN_LOADER 指定文件；' +
      '确属系统自带的请加入 tools/stage-package-assets.mjs 的 SYSTEM_DLLS。')
  }
  staged.sort((left, right) => left.name.localeCompare(right.name))
  await writeFile(join(engineRuntimeTarget, 'runtime-redist.txt'),
    '随引擎分发的运行库（由 tools/stage-package-assets.mjs 按导入表整理）：\n' +
    'VC++ 运行库按 Visual Studio 可再发行代码条款随应用分发；vulkan-1.dll 为 Khronos Vulkan 加载器（Apache License 2.0）。\n\n' +
    staged.map((item) => `${item.name}\t${item.bytes}\t${item.source.split(/[\\/]/).slice(-3).join('/')}`).join('\n') + '\n', 'utf8')
  return staged
}

// ---------- Python 运行时（2026-12-06，LS4T 并入；docs/python-tasks.md 第 6 节） ----------
// 来源（按顺序）：STREAM_PYTHON_RUNTIME → tools/build-python-runtime.mjs 建的干净环境（STREAM_PYTHON_BUILD_ENV 或
//   %LOCALAPPDATA%\stream-studio-build\python312）→ 降级：开发机 C:\work\miniconda（摘要里 mode=fallback-dev-miniconda）。
// 挑文件：python.exe、DLLs、标准库（去掉 test/idlelib/tkinter 等）、tools/python-runtime.json 白名单里的 site-packages，
//   再从这些 .pyd/.dll 的导入表（含延迟导入）出发，在 Library\bin 等目录里补齐依赖 DLL 的闭包——不整目录复制 Library\bin。
// 另带 Library\share\gdal、proj，以及 python/stream-*/<包> 到 stream-packages/。最后在只含运行时目录和 System32 的
//   PATH 下做一次导入与 GDAL 读写自检（近似“没有 Python 的机器”）。
const pythonTarget = join(projectRoot, '.packaging', 'python')
const PYTHON_SYSTEM_DLLS = new Set([...SYSTEM_DLLS, 'msvcrt.dll', 'comdlg32.dll', 'winspool.drv', 'mswsock.dll', 'dnsapi.dll', 'cabinet.dll',
  'msi.dll', 'api-ms-win-crt-runtime-l1-1-0.dll', 'kernelbase.dll', 'sspicli.dll', 'wsock32.dll', 'cryptbase.dll', 'bcryptprimitives.dll',
  'ncryptsslp.dll', 'credui.dll', 'odbc32.dll', 'activeds.dll', 'mscms.dll', 'propsys.dll', 'oledlg.dll', 'netutils.dll', 'msimg32.dll',
  'usp10.dll', 'wtsapi32.dll', 'hid.dll', 'winusb.dll', 'pdh.dll', 'wevtapi.dll', 'esent.dll', 'dwrite.dll', 'd2d1.dll', 'opengl32.dll', 'glu32.dll'])

// 按优先级选择可供打包的 Python 运行时。
function pythonRuntimeSource() {
  const candidates = [
    process.env.STREAM_PYTHON_RUNTIME && { path: process.env.STREAM_PYTHON_RUNTIME, mode: 'clean-env' },
    { path: process.env.STREAM_PYTHON_BUILD_ENV || join(process.env.LOCALAPPDATA || projectRoot, 'stream-studio-build', 'python312'), mode: 'clean-env' },
    { path: 'C:\\work\\miniconda', mode: 'fallback-dev-miniconda' }
  ].filter(Boolean)
  for (const candidate of candidates) if (existsSync(join(candidate.path, 'python.exe'))) {
    const mode = /miniconda$/i.test(resolve(candidate.path)) ? 'fallback-dev-miniconda' : candidate.mode
    return { root: resolve(candidate.path), mode }
  }
  return null
}

// 根据运行时清单整理可分发的解释器与依赖。
async function stagePythonRuntime() {
  const spec = JSON.parse(await readFile(join(projectRoot, 'tools', 'python-runtime.json'), 'utf8'))
  const source = pythonRuntimeSource()
  await rm(pythonTarget, { recursive: true, force: true })
  await mkdir(pythonTarget, { recursive: true })
  if (!source) {
    await writeFile(join(pythonTarget, 'README.txt'), '没有找到 Python 运行时来源（先运行 node tools/build-python-runtime.mjs），本安装包不含 Python；有引擎实现的任务会改由引擎执行。\n', 'utf8')
    console.warn('警告：没有 Python 运行时来源，.packaging/python 为空（见 tools/build-python-runtime.mjs）')
    return { mode: 'missing', files: 0, bytes: 0, smoke: 'skipped' }
  }
  if (source.mode !== 'clean-env') console.warn(`警告：降级——从开发机环境 ${source.root} 挑选 Python 运行时文件（不是干净环境，版本与体积见 runtime-manifest.json）`)
  let files = 0, bytes = 0
  const staged = new Map() // 小写文件名 → 目标路径（用于导入闭包判重）
  // 确保父目录就绪后复制单个文件。
  const copyOne = async (from, to) => {
    await mkdir(dirname(to), { recursive: true })
    await copyFile(from, to)
    files += 1
    bytes += (await stat(from)).size
    if (/\.(dll|pyd|exe)$/i.test(from)) staged.set(basename(from).toLowerCase(), to)
  }
  // 递归复制运行时目录，允许排除不需要的条目。
  const copyDirectory = async (from, to, skip = () => false) => {
    for (const entry of await readdir(from, { withFileTypes: true }).catch(() => [])) {
      const path = join(from, entry.name)
      if (entry.name === '__pycache__' || skip(path, entry)) continue
      if (entry.isDirectory()) await copyDirectory(path, join(to, entry.name), skip)
      else if (entry.isFile()) await copyOne(path, join(to, entry.name))
    }
  }
  // 1. 解释器与根目录的运行库（vcruntime 等按需在闭包里补）
  for (const name of ['python.exe', 'pythonw.exe', `python${spec.python.replace('.', '')}.dll`, 'python3.dll', 'LICENSE_PYTHON.txt'])
    if (existsSync(join(source.root, name))) await copyOne(join(source.root, name), join(pythonTarget, name))
  for (const entry of await readdir(source.root)) if (/^python3\d+\.dll$/i.test(entry) && !staged.has(entry.toLowerCase())) await copyOne(join(source.root, entry), join(pythonTarget, entry))
  // 2. DLLs（扩展模块；不带 tkinter 与测试模块）
  await copyDirectory(join(source.root, 'DLLs'), join(pythonTarget, 'DLLs'), (path) => /(^_test|tkinter|^tcl|^tk|_ctypes_test|xxlimited)/i.test(basename(path)))
  // 3. 标准库
  const excluded = spec.excludeStdlib.map((item) => join(source.root, 'Lib', ...item.split('/')).toLowerCase())
  await copyDirectory(join(source.root, 'Lib'), join(pythonTarget, 'Lib'), (path) => excluded.includes(path.toLowerCase()))
  // 4. 白名单 site-packages
  const site = join(source.root, 'Lib', 'site-packages')
  const siteEntries = await readdir(site).catch(() => [])
  const wanted = new Set(spec.sitePackages.map((name) => name.toLowerCase()))
  const distInfo = spec.sitePackagesDistInfo.map((name) => new RegExp(`^${name.replace(/[-_.]/g, '[-_.]')}-.*\\.(dist|egg)-info$`, 'i'))
  const missingSite = []
  for (const name of spec.sitePackages) if (!siteEntries.some((entry) => entry.toLowerCase() === name.toLowerCase())) missingSite.push(name)
  for (const entry of siteEntries) {
    if (!wanted.has(entry.toLowerCase()) && !distInfo.some((pattern) => pattern.test(entry))) continue
    const path = join(site, entry)
    if ((await stat(path)).isDirectory()) await copyDirectory(path, join(pythonTarget, 'Lib', 'site-packages', entry), (p) => /[\\/]tests?$/i.test(p) && !/osgeo/i.test(p))
    else await copyOne(path, join(pythonTarget, 'Lib', 'site-packages', entry))
  }
  // 4b. conda 环境：按 conda-meta 的依赖闭包补齐纯 Python 依赖（如 joblib 需要的 cloudpickle），比手写白名单可靠
  const condaPackages = []
  const metaDirectory = join(source.root, 'conda-meta')
  if (existsSync(metaDirectory) && source.mode === 'clean-env') {
    const records = new Map()
    for (const entry of await readdir(metaDirectory)) if (entry.endsWith('.json')) {
      try { const record = JSON.parse(await readFile(join(metaDirectory, entry), 'utf8')); records.set(record.name, record) } catch {}
    }
    const pending = [...(spec.condaRoots || [])], seen = new Set()
    while (pending.length) {
      const name = pending.shift()
      if (seen.has(name) || (spec.condaExclude || []).includes(name) || !records.has(name)) continue
      seen.add(name)
      const record = records.get(name)
      condaPackages.push(`${name}=${record.version}`)
      for (const dependency of record.depends || []) pending.push(String(dependency).split(/\s+/)[0])
      for (const file of record.files || []) {
        const normalized = String(file).replace(/\\/g, '/')
        if (!/^Lib\/site-packages\//i.test(normalized) || /\/__pycache__\//.test(normalized)) continue
        const target = join(pythonTarget, ...normalized.split('/'))
        if (!existsSync(target) && existsSync(join(source.root, ...normalized.split('/')))) await copyOne(join(source.root, ...normalized.split('/')), target)
      }
    }
  }
  // 5. 导入表闭包（先放进 LoadLibrary 动态加载、导入表看不到的 DLL，如 openblas）
  const searchDirectories = ['', 'DLLs', join('Library', 'bin'), join('Library', 'mingw-w64', 'bin'), join('Library', 'usr', 'bin')]
  const dynamicPatterns = (spec.dynamicDlls?.patterns || []).map((glob) => new RegExp(`^${glob.replace(/[.]/g, '\\.').replace(/\*/g, '.*')}$`, 'i'))
  for (const entry of await readdir(join(source.root, 'Library', 'bin')).catch(() => []))
    if (dynamicPatterns.some((pattern) => pattern.test(entry)) && !staged.has(entry.toLowerCase()))
      await copyOne(join(source.root, 'Library', 'bin', entry), join(pythonTarget, 'Library', 'bin', entry))
  const unresolved = new Map()
  const queue = [...staged.values()]
  while (queue.length) {
    const file = queue.shift()
    let table
    try { table = peImports(await readFile(file)) } catch { continue }
    for (const name of [...table.imports, ...table.delayImports]) {
      const key = name.toLowerCase()
      if (staged.has(key) || /^(api|ext)-ms-/.test(key) || PYTHON_SYSTEM_DLLS.has(key)) continue
      const relativeDirectory = searchDirectories.find((directory) => existsSync(join(source.root, directory, name)))
      if (relativeDirectory === undefined) {
        if (existsSync(join(process.env.SystemRoot || 'C:\\Windows', 'System32', name))) continue // Windows 自带
        if (!unresolved.has(key)) unresolved.set(key, relative(pythonTarget, file))
        continue
      }
      const target = join(pythonTarget, relativeDirectory, name)
      await copyOne(join(source.root, relativeDirectory, name), target)
      queue.push(target)
    }
  }
  // 6. GDAL、PROJ 数据
  for (const name of spec.shareDirectories) await copyDirectory(join(source.root, 'Library', 'share', name), join(pythonTarget, 'Library', 'share', name))
  // 7. StreamStudio 的 Python 包
  for (const item of spec.streamPackages) {
    const [distribution, pkg] = item.split('/')
    await copyDirectory(join(projectRoot, 'python', distribution, pkg), join(pythonTarget, 'stream-packages', distribution, pkg),
      (path) => /[\\/](tests|examples)$/i.test(path))
  }
  // 8. 自检：PATH 只含运行时目录与 Windows 目录
  const systemRoot = process.env.SystemRoot || 'C:\\Windows'
  const packages = spec.streamPackages.map((item) => join(pythonTarget, 'stream-packages', item.split('/')[0]))
  const env = { SystemRoot: systemRoot, TEMP: process.env.TEMP, TMP: process.env.TMP, USERPROFILE: process.env.USERPROFILE, LOCALAPPDATA: process.env.LOCALAPPDATA,
    PATH: [pythonTarget, join(pythonTarget, 'Library', 'bin'), join(systemRoot, 'System32'), systemRoot].join(delimiter),
    GDAL_DATA: join(pythonTarget, 'Library', 'share', 'gdal'), PROJ_LIB: join(pythonTarget, 'Library', 'share', 'proj'), PROJ_DATA: join(pythonTarget, 'Library', 'share', 'proj'),
    PYTHONPATH: packages.join(delimiter), PYTHONNOUSERSITE: '1', PYTHONUTF8: '1', PYTHONDONTWRITEBYTECODE: '1' }
  const code = `import sys, json; ${spec.smokeImports.map((name) => `import ${name}`).join('; ')}; import streamcore.run as r; ` +
    `s = r.status(); leaked = [p for p in sys.path if p and not p.lower().startswith(sys.prefix.lower()) and 'stream-packages' not in p.lower() and not p.lower().endswith('.zip')]; ` +
    `print(json.dumps({'prefix': sys.prefix, 'version': sys.version.split()[0], 'gdal': s['gdalSelfTest'], 'leakedPaths': leaked, ` +
    `'ready': {k: v['ready'] for k, v in s['tasks'].items()}}))`
  const smoke = spawnSync(join(pythonTarget, 'python.exe'), ['-X', 'utf8', '-B', '-c', code], { env, encoding: 'utf8', timeout: 300_000, windowsHide: true, cwd: pythonTarget })
  let smokeResult = { ok: false, exitCode: smoke.status, stderr: String(smoke.stderr || '').slice(-1500) }
  try {
    const parsed = JSON.parse(String(smoke.stdout).trim().split(/\r?\n/).pop())
    smokeResult = { ok: smoke.status === 0 && parsed.gdal?.ok === true && !parsed.leakedPaths.length, ...parsed }
  } catch {}
  const versions = {}
  for (const entry of siteEntries) { const match = /^(numpy|scipy|scikit_learn|gdal|h5py|netcdf4|cftime)-([^-]+)\.dist-info$/i.exec(entry); if (match) versions[match[1].toLowerCase()] = match[2] }
  const manifest = { kind: 'stream-python-runtime', createdAt: new Date().toISOString(), mode: source.mode, source: source.root, files, bytes, versions, condaPackages,
    missingSitePackages: missingSite, unresolvedDlls: Object.fromEntries(unresolved), smoke: smokeResult,
    note: source.mode === 'clean-env' ? '由 tools/build-python-runtime.mjs 建的干净 conda 环境整理' : '降级：从开发机环境挑选，体积与版本不代表正式安装包' }
  await writeFile(join(pythonTarget, 'runtime-manifest.json'), JSON.stringify(manifest, null, 2) + '\n', 'utf8')
  if (!smokeResult.ok) console.warn(`警告：Python 运行时自检未通过：${JSON.stringify(smokeResult).slice(0, 1500)}`)
  if (unresolved.size) console.warn(`警告：${unresolved.size} 个依赖 DLL 没有找到来源：${[...unresolved.keys()].join('、')}`)
  return { mode: source.mode, files, bytes, smoke: smokeResult.ok ? 'passed' : 'FAILED' }
}

// 主流程：扫描 → 判定不完整场景 → 清空并复制 → 重写两个目录 JSON → 整理内置示例 → 整理引擎运行库 → 整理 Python 运行时。
// --python-only 只整理 Python 运行时（2026-12-06，见 stagePythonRuntime）。
if (process.argv.includes('--python-only')) {
  await stagePythonRuntime()
  process.exit(0)
}
await scan(sourceRoot)
await findIncompleteRamiScenes()
await rm(targetRoot, { recursive: true, force: true })
await copyTree(sourceRoot, targetRoot)
await rewriteObjCatalog()
await rewriteRamiCatalog()
await stageExamples()
const engineRuntime = await stageEngineRuntime()
// 2026-12-09：安装包不打包 Python（不带解释器，也不带 StreamStudio 的 Python 包），Python 由用户自行安装。
// 只清掉旧的 .packaging/python，避免残留进包；stagePythonRuntime 只在显式 --python-only 时运行（开发者自用）。
await rm(pythonTarget, { recursive: true, force: true })

const excludedModels = [...oversizedObjects.entries()]
  .map(([path, size]) => `${relative(sourceRoot, path)} (${(size / 1024 / 1024).toFixed(2)} MiB)`)
console.log(`Packaged assets: ${copiedFiles} files, ${(copiedBytes / 1024 / 1024).toFixed(2)} MiB`)
console.log(`Packaged crop OBJ models: ${packagedCropModels.size}`)
console.log(`Packaged examples (tests/): ${exampleCount}`)
console.log(`Excluded source directories: ${sourceDirectories.size}`)
console.log(`Excluded OBJ files over 15 MiB: ${excludedModels.length}`)
for (const model of excludedModels) console.log(`  - ${model}`)
console.log(`Excluded incomplete RAMI scenes: ${excludedSceneDirectories.size}`)
console.log(`Engine runtime DLLs (.packaging/engine-runtime): ${engineRuntime.length}`)
for (const item of engineRuntime) console.log(`  - ${item.name}  <- ${item.source}`)
console.log('Python: not packaged (users install Python themselves; set STREAM_PYTHON)')
