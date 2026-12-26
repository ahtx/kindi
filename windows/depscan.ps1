# Check that every program and library in the Windows runtime folder finds the DLLs it imports on a clean Windows PC
# (1.4). A DLL that this PC has only because a program installed it (the Visual C++ runtime, CUDA, LLVM's OpenMP) must
# be in the folder itself. package.ps1 runs this check; it needs dumpbin (MSVC, as build.ps1 does).
#
#   powershell -NoProfile -File windows\depscan.ps1 -Dir windows\build\Kindi
#
# Each import is one of:
#   in the folder     a file of the same name somewhere in the runtime folder
#   Windows           in System32 and not a redistributable (the names in $Redist)
#   driver            the NVIDIA driver's own DLLs (nvcuda.dll, nvml.dll)
#   on demand         CUDA libraries that Kindi downloads when a model needs them (cuBLAS) or that CuPy loads only
#                     for features Kindi does not use (cuFFT, cuRAND, cuSOLVER, cuSPARSE, cuDNN, cuTENSOR, NCCL)
#   MISSING           anything else: the check fails
# Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
param([Parameter(Mandatory = $true)][string]$Dir, [string]$Dumpbin = "")
$ErrorActionPreference = "Stop"
if (-not $Dumpbin) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    $Dumpbin = Get-ChildItem (Join-Path $vs "VC\Tools\MSVC") -Recurse -Filter dumpbin.exe |
        Where-Object { $_.FullName -match "Hostx64\\x64" } | Select-Object -First 1 -ExpandProperty FullName
}
if (-not $Dumpbin -or -not (Test-Path $Dumpbin)) { throw "dumpbin not found: install Visual Studio Build Tools (C++)" }
$Redist = '^(msvcp\d+.*|vcruntime\d+.*|concrt\d+|vcomp\d+|vccorlib\d+|mfc\d+.*|libomp.*|cudart.*|nvrtc.*|cublas.*|' +
          'nvjitlink.*|libiomp.*|tbb.*|python\d+)\.dll$'
$Driver = '^(nvcuda|nvml|nvapi64)\.dll$'
$OnDemand = '^(cublas64_\d+|cublaslt64_\d+|cufft64_\d+|cufftw64_\d+|curand64_\d+|cusolver64_\d+|cusolvermg64_\d+|' +
            'cusparse64_\d+|cudnn\S*|cutensor\S*|nccl\S*|nvtx\S*|nvtoolsext64_\d+)\.dll$'
$sys32 = Join-Path $env:SystemRoot "System32"
$files = Get-ChildItem -Recurse -File $Dir -Include *.dll, *.pyd, *.exe
$have = @{}
foreach ($f in $files) { $have[$f.Name.ToLower()] = $true }
$missing = @{}
# msvcp140*.dll: the newest linker that built an importer; the copy in the folder must be at least that new (an older
# C++ library lacks newer entry points: binaries from VS 17.10 crash in std::mutex with a msvcp140 before 14.40).
# vcruntime140 is not checked: the python.org embeddable Python itself ships modules linked a little newer than it.
$vcNeed = @{}
$counts = @{ folder = 0; windows = 0; driver = 0; ondemand = 0 }
foreach ($f in $files) {
    $deps = & $Dumpbin /nologo /dependents $f.FullName | Where-Object { $_ -match "^\s+\S+\.dll\s*$" } |
        ForEach-Object { $_.Trim().ToLower() }
    foreach ($d in $deps) {
        if ($d -match '^msvcp140(_\w+)?\.dll$') {
            $lv = (& $Dumpbin /nologo /headers $f.FullName | Select-String "([\d.]+) linker version").Matches
            if ($lv) {
                $v = [version]$lv[0].Groups[1].Value
                if (-not $vcNeed[$d] -or $v -gt $vcNeed[$d].V) { $vcNeed[$d] = @{ V = $v; By = $f.Name } }
            }
        }
        if ($have[$d]) { $counts.folder++ }
        elseif ($d -match $Driver) { $counts.driver++ }
        elseif ($d -match $OnDemand) { $counts.ondemand++ }
        elseif ($d -match '^(api|ext)-ms-win-' -or (($d -notmatch $Redist) -and (Test-Path (Join-Path $sys32 $d)))) { $counts.windows++ }
        else {
            if (-not $missing[$d]) { $missing[$d] = New-Object System.Collections.ArrayList }
            [void]$missing[$d].Add($f.FullName.Substring($Dir.Length).TrimStart("\"))
        }
    }
}
$old = @()
foreach ($d in $vcNeed.Keys) {
    $copy = $files | Where-Object { $_.Name -ieq $d } | Select-Object -First 1
    if (-not $copy) { continue }
    $fv = $copy.VersionInfo
    $have_v = [version]("{0}.{1}" -f $fv.FileMajorPart, $fv.FileMinorPart)
    $need = $vcNeed[$d]
    if ($have_v -lt [version]("{0}.{1}" -f $need.V.Major, $need.V.Minor)) {
        $old += "  TOO OLD {0} {1}: {2} was linked with {3}" -f $d, $fv.FileVersion, $need.By, $need.V
    }
}
"depscan: {0} files; imports: {1} in the folder, {2} Windows, {3} driver, {4} on demand" -f $files.Count,
    $counts.folder, $counts.windows, $counts.driver, $counts.ondemand
$old | ForEach-Object { $_ }
if ($missing.Count -or $old.Count) {
    foreach ($d in ($missing.Keys | Sort-Object)) {
        $who = $missing[$d]
        "  MISSING {0}: imported by {1} file(s), e.g. {2}" -f $d, $who.Count, (($who | Select-Object -First 3) -join ", ")
    }
    "depscan: FAIL ({0} DLL(s) not in the folder, {1} too old)" -f $missing.Count, $old.Count
    exit 1
}
"depscan: PASS"
