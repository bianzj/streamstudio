# ==========================================================================
# 文件：tools/tirt-parity/build-check.ps1
# 功能：不经过 CMake，直接用 MSVC 编译并运行 TiRT 对照检查程序（只依赖几个物理源文件，不链接 GDAL）。
#       参考文件取 tests/stream/data/tirt_parity_t*.txt 的全部批次（T1、T2 ...）。
# 用法：powershell -ExecutionPolicy Bypass -File tools/tirt-parity/build-check.ps1 [-Output <目录>] [-Tolerance 1e-9] [-SkipBuild]
# 输出：<目录>/tirt_parity_check.exe；退出码 = 超出容差的检查项个数（0 = 通过）。
# 参数：-SkipBuild 复用输出目录中已有的检查程序，仍按文件名顺序校验各批次。
# 说明：正式构建里对应的目标是 stream_tirt_parity_check（cmake/stream/CMakeLists.txt）。
#       本脚本只写 -Output 目录，不动 models/bin_x64。
# ==========================================================================
param(
    [string]$Output = (Join-Path ([IO.Path]::GetTempPath()) 'stream-tirt-parity'),
    [string]$Tolerance = '1e-9',
    [switch]$SkipBuild
)
$ErrorActionPreference = 'Stop'
$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
$engine = Join-Path $root 'models\engine'
$references = Get-ChildItem -Path (Join-Path $engine 'tests\stream\data') -Filter 'tirt_parity_t*.txt' | Sort-Object Name | ForEach-Object { $_.FullName }
New-Item -ItemType Directory -Path $Output -Force | Out-Null
$exe = Join-Path $Output 'tirt_parity_check.exe'
if (-not $SkipBuild) {
    # 开发者终端中直接使用 cl.exe；否则在同一个 cmd 进程中先调用 vcvars64.bat 设置编译环境。
    $setup = ''
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        $vcvars = Get-ChildItem -Path (Join-Path ${env:ProgramFiles} 'Microsoft Visual Studio') -Filter vcvars64.bat -File -Recurse -ErrorAction SilentlyContinue |
            Select-Object -First 1 -ExpandProperty FullName
        if (-not $vcvars) { throw 'neither cl.exe on PATH nor vcvars64.bat found (Visual Studio C++ tools are required)' }
        $setup = "`"$vcvars`" >nul 2>&1 && "
    }
    $sources = @('tests\stream\tirt_parity_check.cpp', 'shared\imaging\physics\structured_canopy.cpp',
                 'shared\imaging\physics\canopy.cpp', 'shared\imaging\physics\radiosity.cpp',
                 'pixeleb\shortwave.cpp', 'pixeleb\structured_shortwave.cpp', 'shared\imaging\physics\urban.cpp',
                 'pixeleb\urban_energy.cpp', 'pixeleb\energy.cpp', 'pixeleb\heat_conduction.cpp',
                 'shared\imaging\physics\terrain_cones.cpp',
                 'pixeleb\cone_energy.cpp') |
        ForEach-Object { '"' + (Join-Path $engine $_) + '"' }
    $command = $setup + "cd /d `"$Output`" && cl /nologo /std:c++20 /O2 /EHsc /utf-8 /openmp /W3 /wd4244 /wd4267 /wd4305 " +
               "/DNOMINMAX /D_USE_MATH_DEFINES /I`"$engine`" /Fe:tirt_parity_check.exe " + ($sources -join ' ')
    cmd /c $command
    if ($LASTEXITCODE -ne 0) { throw "compilation failed (cl exit code $LASTEXITCODE)" }
}
# 参考文件作为独立参数逐项传入，最后一个参数为容差，退出码透传给调用方。
& $exe @references $Tolerance
exit $LASTEXITCODE
