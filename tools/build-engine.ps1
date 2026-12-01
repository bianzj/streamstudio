# ==========================================================================
# 文件：build-engine.ps1
# 功能：用 models/engine 构建 stream-engine.exe 并写出构建清单。
# 主要步骤：
#   1. 确定仓库根、源/构建目录；VcpkgRoot 缺省取环境变量 VCPKG_ROOT，其次仓库同级的 vcpkg
#   2. 定位 cmake（PATH 优先，否则在 Visual Studio 安装目录中搜索）
#   3. 配置并构建原生引擎（build/engine）
#   4. 必要时定位 Visual Studio 自带的 git，再调用 write-build-manifest.mjs 写构建清单
# 参数：-Configuration Debug|Release（默认 Release）、-VcpkgRoot、-DisableStreamVulkan（显式关闭像元 Vulkan 加速，缺省开启）。
#       -EnableStreamVulkan 是旧参数，现在是空操作（加速默认开启），只为兼容旧脚本保留。
# 输出：产物与构建清单位于 models/bin_x64/<Configuration>。
# 注意：产品引擎只含核心，不带外部扩展；Release 要求 USD 支持（HISTREAM_REQUIRE_USD=ON）。
# 与其他文件：被 tools/build-all.ps1 调用；依赖 tools/write-build-manifest.mjs。
# ==========================================================================

param(
    [ValidateSet('Debug', 'Release')]
    [string]$Configuration = 'Release',
    [string]$VcpkgRoot = $env:VCPKG_ROOT,
    [switch]$DisableStreamVulkan,
    [switch]$EnableStreamVulkan   # deprecated no-op: the pixel Vulkan accelerator is on by default
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$SourceDirectory = Join-Path $ProjectRoot 'models\engine'
$BuildDirectory = Join-Path $ProjectRoot 'build\engine'
$FallbackVcpkgRoot = Join-Path (Split-Path $ProjectRoot -Parent) 'vcpkg'

if (-not $VcpkgRoot -and (Test-Path -LiteralPath $FallbackVcpkgRoot)) {
    $VcpkgRoot = $FallbackVcpkgRoot
}

# 步骤 2：优先使用 PATH 中的 cmake；找不到时在 Visual Studio 的 CMake 扩展目录中搜索。
$CmakeCommand = Get-Command cmake -ErrorAction SilentlyContinue
if (-not $CmakeCommand) {
    $VisualStudioRoot = Join-Path ${env:ProgramFiles} 'Microsoft Visual Studio'
    $CmakeExecutable = Get-ChildItem -LiteralPath $VisualStudioRoot -Filter cmake.exe -File -Recurse -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -like '*CommonExtensions*Microsoft*CMake*' } |
        Select-Object -First 1 -ExpandProperty FullName
    if (-not $CmakeExecutable) { throw 'cmake.exe was not found.' }
} else {
    $CmakeExecutable = $CmakeCommand.Source
}

# 步骤 3：编译并部署统一原生引擎。
$RuntimeDirectory = Join-Path $ProjectRoot 'models\bin_x64'
$BaseDirectory = Join-Path $ProjectRoot 'models'
if (-not (Test-Path -LiteralPath (Join-Path $BaseDirectory 'nvpro_core\cmake\setup.cmake'))) {
    throw "Missing local nvpro_core sources under $BaseDirectory"
}
$RequireUsd = if ($Configuration -eq 'Release') { 'ON' } else { 'OFF' }
$StreamVulkan = if ($DisableStreamVulkan) { 'OFF' } else { 'ON' }
$ConfigureArguments = @('-S', $SourceDirectory, '-B', $BuildDirectory,
    "-DBASE_DIRECTORY:PATH=$BaseDirectory", "-DOUTPUT_PATH:PATH=$RuntimeDirectory",
    '-DENGINE_BUILD_HISTREAM=ON',
    '-DENGINE_BUILD_STREAM=ON', '-DHISTREAM_ENABLE_FACET=ON', "-DHISTREAM_REQUIRE_USD:BOOL=$RequireUsd",
    "-DSTREAM_ENABLE_VULKAN:BOOL=$StreamVulkan")
# Clear any extension list cached by a separate experimental build.
$ConfigureArguments += '-DHISTREAM_EXTENSION_DIRS='
if ($VcpkgRoot) {
    $ToolchainFile = Join-Path $VcpkgRoot 'scripts\buildsystems\vcpkg.cmake'
    if (-not (Test-Path -LiteralPath $ToolchainFile)) { throw "vcpkg toolchain was not found: $ToolchainFile" }
    $ConfigureArguments += "-DCMAKE_TOOLCHAIN_FILE=$ToolchainFile"
}

# 配置后构建；任何一步失败都直接以其退出码退出。
& $CmakeExecutable @ConfigureArguments
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $CmakeExecutable --build $BuildDirectory --config $Configuration --parallel --target stream-engine
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 步骤 4：写构建清单需要 git（记录 commit 与工作区是否有未提交改动）；
# PATH 与 GIT_EXECUTABLE 都没有时，回退到 Visual Studio 自带的 git。
if (-not $env:GIT_EXECUTABLE -and -not (Get-Command git -ErrorAction SilentlyContinue)) {
    $VisualStudioGit = Get-ChildItem -LiteralPath (Join-Path ${env:ProgramFiles} 'Microsoft Visual Studio') -Filter git.exe -File -Recurse -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -like '*Team Explorer\Git\cmd\git.exe' } |
        Select-Object -First 1 -ExpandProperty FullName
    if ($VisualStudioGit) { $env:GIT_EXECUTABLE = $VisualStudioGit }
}

& node (Join-Path $PSScriptRoot 'write-build-manifest.mjs') (Join-Path $ProjectRoot "models\bin_x64\$Configuration")
exit $LASTEXITCODE
