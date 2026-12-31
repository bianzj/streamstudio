#!/usr/bin/env node
// ==========================================================================
// 文件：tools/build-python-runtime.mjs（2026-12-06）
// 功能：为安装包建一个干净的 Python 3.12 conda 环境（内容见 tools/python-runtime.json），
//   不直接复制开发机的 C:\work\miniconda（那里 Library\bin 有 1.3 GB 的 Qt、MKL 等无关内容）。
//   建好后由 tools/stage-package-assets.mjs 按导入表挑出需要的文件整理到 .packaging/python。
// 用法：node tools/build-python-runtime.mjs [--prefix <环境目录>] [--channel <频道或镜像 URL>] [--conda <conda.exe>]
//   缺省环境目录：环境变量 STREAM_PYTHON_BUILD_ENV，否则 %LOCALAPPDATA%\stream-studio-build\python312。
//   缺省频道：conda-forge；本机已配置清华镜像时可用 --channel https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge/
// 降级：conda 不可用或下载失败时退出码 2 并说明；此时 stage-package-assets 可用 STREAM_PYTHON_RUNTIME=C:\work\miniconda
//   从开发机环境里按同样的白名单与导入表挑文件（体积较大、版本 3.11，摘要里标 fallback）。
// ==========================================================================
import { spawnSync } from 'node:child_process'
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { dirname } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const spec = JSON.parse(readFileSync(join(root, 'tools', 'python-runtime.json'), 'utf8'))
const args = process.argv.slice(2)
// 取首次出现的命令行选项的后一项；未给出时让环境变量或规格文件接管。
const option = (name) => { const index = args.indexOf(name); return index >= 0 ? args[index + 1] : undefined }
const prefix = resolve(option('--prefix') || process.env.STREAM_PYTHON_BUILD_ENV || join(process.env.LOCALAPPDATA || root, 'stream-studio-build', 'python312'))
const channel = option('--channel') || process.env.STREAM_CONDA_CHANNEL || spec.channel
const conda = [option('--conda'), process.env.STREAM_CONDA, 'C:\\work\\miniconda\\Scripts\\conda.exe', 'conda'].filter(Boolean)
  .find((candidate) => !/[\\/]/.test(candidate) || existsSync(candidate))

// 同步执行选定的 conda 并转发安装日志，由调用方根据执行结果决定是否继续。
function runConda(condaArgs) {
  console.log(`> ${conda} ${condaArgs.join(' ')}`)
  return spawnSync(conda, condaArgs, { stdio: 'inherit', windowsHide: true, shell: !/[\\/]/.test(conda) })
}

if (!conda) {
  console.error('找不到 conda（可用 --conda 或 STREAM_CONDA 指定）。降级：设置 STREAM_PYTHON_RUNTIME=C:\\work\\miniconda 后运行 npm run stage:package')
  process.exit(2)
}
const exists = existsSync(join(prefix, 'python.exe'))
const result = runConda([exists ? 'install' : 'create', '-y', '-p', prefix, '--override-channels', '-c', channel, ...spec.condaPackages])
if (result.status !== 0) {
  console.error(`conda ${exists ? 'install' : 'create'} 失败（退出码 ${result.status}）。可能离线或镜像不可用。` +
    '降级：设置 STREAM_PYTHON_RUNTIME=C:\\work\\miniconda 后运行 npm run stage:package（从开发机环境挑文件，摘要里标 fallback）')
  process.exit(2)
}
const listing = spawnSync(conda, ['list', '-p', prefix, '--json'], { encoding: 'utf8', windowsHide: true, shell: !/[\\/]/.test(conda), maxBuffer: 32 * 1024 * 1024 })
const packages = listing.status === 0 ? JSON.parse(listing.stdout).map((item) => ({ name: item.name, version: item.version, build: item.build_string, channel: item.channel })) : []
writeFileSync(join(prefix, 'streamstudio-runtime.json'), JSON.stringify({ kind: 'stream-python-build-env', createdAt: new Date().toISOString(),
  channel, request: spec.condaPackages, packages }, null, 2) + '\n', 'utf8')
console.log(`Python 运行时环境已就绪：${prefix}（${packages.length} 个 conda 包）。下一步：set STREAM_PYTHON_RUNTIME=${prefix} 后运行 npm run stage:package`)
