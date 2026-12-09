<#
.SYNOPSIS
    Build native C helpers for kindi_hip on Windows (hip_replay.dll + kindi-hip.exe).
    Zero Docker, zero core kindi/ edits. Supports MSVC (cl.exe) or LLVM Clang (clang.exe,
    including C:\Rocm10\lib\llvm\bin\clang.exe or C:\Rocm10\bin\clang.exe).
#>
param(
    [string]$RocmPath = $env:KINDI_ROCM_PATH
)

$ErrorActionPreference = "Stop"
$NativeDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot  = Split-Path -Parent (Split-Path -Parent $NativeDir)

if (-not $RocmPath) {
    foreach ($cand in @($env:ROCM_PATH, $env:HIP_PATH, "C:\Rocm10", "C:\ROCm")) {
        if ($cand -and (Test-Path $cand)) { $RocmPath = $cand; break }
    }
}

$cl    = Get-Command cl.exe -ErrorAction SilentlyContinue
$clang = Get-Command clang.exe -ErrorAction SilentlyContinue
if (-not $clang -and $RocmPath) {
    foreach ($c in @("$RocmPath\lib\llvm\bin\clang.exe", "$RocmPath\bin\clang.exe", "$RocmPath\llvm\bin\clang.exe")) {
        if (Test-Path $c) { $clang = $c; break }
    }
}

$replaySrc   = Join-Path $NativeDir "hip_replay.c"
$replayOut   = Join-Path $NativeDir "hip_replay.dll"
$launcherSrc = Join-Path $NativeDir "kindi_hip_launcher.c"
$launcherOut = Join-Path $RepoRoot  "kindi-hip.exe"

if ($cl) {
    Write-Host "[kindi-hip] Building with MSVC cl.exe..."
    & cl.exe /nologo /O2 /LD /W3 $replaySrc "/Fe:$replayOut" "/Fo:$NativeDir\hip_replay.obj"
    & cl.exe /nologo /O2 /MT /W3 $launcherSrc "/Fe:$launcherOut" "/Fo:$NativeDir\launcher.obj"
    Remove-Item -ErrorAction SilentlyContinue "$NativeDir\*.obj", "$NativeDir\*.exp", "$NativeDir\*.lib"
} elseif ($clang) {
    Write-Host "[kindi-hip] Building with Clang ($clang)..."
    & $clang -O3 -shared -Wall $replaySrc -o $replayOut
    & $clang -O2 -Wall $launcherSrc -o $launcherOut
} else {
    throw "Neither cl.exe (Visual Studio Build Tools) nor clang.exe was found. Note: hip_replay.dll is optional; python -m kindi_hip still runs via pure-ctypes fallback."
}

Write-Host "[kindi-hip] Built:"
Write-Host "  $replayOut"
Write-Host "  $launcherOut"
Write-Host "[kindi-hip] Run: .\kindi-hip.exe probe"
