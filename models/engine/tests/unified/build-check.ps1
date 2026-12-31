# ==========================================================================
# File: tests/unified/build-check.ps1
# 2026-12-08 formula unification (spec section 0): compile unified_exchange_check.cpp with MSVC directly
# (no CMake, no GDAL; header-only library) and run it on unified_exchange_vectors.txt.
# Usage: powershell -ExecutionPolicy Bypass -File models/engine/tests/unified/build-check.ps1 [-Output <dir>] [-Tolerance 1e-12] [-SkipBuild]
# Exit code = number of failed checks (0 = pass). Writes only to -Output (default: %TEMP%\stream-unified-check).
# ==========================================================================
param(
    [string]$Output = (Join-Path ([IO.Path]::GetTempPath()) 'stream-unified-check'),
    [string]$Tolerance = '1e-12',
    [switch]$SkipBuild
)
$ErrorActionPreference = 'Stop'
# Resolve inputs relative to this script, not the caller working directory.
$engine = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
$vectors = Join-Path $PSScriptRoot 'unified_exchange_vectors.txt'
New-Item -ItemType Directory -Path $Output -Force | Out-Null
$exe = Join-Path $Output 'unified_exchange_check.exe'
# SkipBuild reuses the executable in Output; otherwise set up MSVC only if cl is missing.
if (-not $SkipBuild) {
    $setup = ''
    if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        $vcvars = Get-ChildItem -Path (Join-Path ${env:ProgramFiles} 'Microsoft Visual Studio') -Filter vcvars64.bat -File -Recurse -ErrorAction SilentlyContinue |
            Select-Object -First 1 -ExpandProperty FullName
        if (-not $vcvars) { throw 'neither cl.exe on PATH nor vcvars64.bat found (Visual Studio C++ tools are required)' }
        $setup = "`"$vcvars`" >nul 2>&1 && "
    }
    $source = Join-Path $PSScriptRoot 'unified_exchange_check.cpp'
    # C++17: the header must also build in stream-engine (CMAKE_CXX_STANDARD 17).
    $command = $setup + "cd /d `"$Output`" && cl /nologo /std:c++17 /O2 /EHsc /utf-8 /W4 /permissive- " +
               "/DNOMINMAX /I`"$engine`" /Fe:unified_exchange_check.exe `"$source`""
    cmd /c $command
    if ($LASTEXITCODE -ne 0) { throw "compilation failed (cl exit code $LASTEXITCODE)" }
}
# Run the same vector and tolerance arguments for both build modes and forward the process exit code.
& $exe $vectors $Tolerance
exit $LASTEXITCODE
