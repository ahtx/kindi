<#
Kindi for Windows: the per-user setup (no administrator prompt). It ships inside the runtime folder.

  powershell -ExecutionPolicy Bypass -File setup.ps1 [-Dir DIR] [-NoAutostart] [-NoPath]
  powershell -ExecutionPolicy Bypass -File setup.ps1 -Uninstall [-Purge] [-WaitPid N,M] [-Pause]

Install: copies this folder to %LOCALAPPDATA%\Programs\Kindi (or -Dir), adds the Start menu items (Kindi Monitor,
Kindi Shell), starts Kindi Monitor at sign-in (unless -NoAutostart), puts kindi.exe on the user PATH (unless -NoPath)
and adds an entry in Settings > Apps. Everything is per user: HKCU and the user's own folders.
After the install, `kindi check` runs once and shows the first-run checks (folders, disk, driver, runtime libraries).
Uninstall: stops Kindi Monitor and the Kindi programs that run from the install folder (by their path, never by name
alone), and removes all of that again. The models and settings (%USERPROFILE%\.kindi, %APPDATA%\Kindi) stay unless
-Purge; -Purge also deletes ~\.cache\kindi and %LOCALAPPDATA%\Kindi (the logs). -WaitPid: wait first for these
processes to end (`kindi uninstall` runs a copy of this script and exits). -Pause: wait a few seconds at the end.
Its log, and the install's: %LOCALAPPDATA%\Kindi\logs\setup.log.
Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
#>
[CmdletBinding()]
param([string]$Dir = "", [switch]$Uninstall, [switch]$Purge, [switch]$NoAutostart, [switch]$NoPath,
      [string]$WaitPid = "", [switch]$Pause)
$ErrorActionPreference = "Stop"
# Folders: the environment first, then the shell's known folder, then a path under the profile. GetFolderPath returns an
# empty string when the profile is redirected (a changed USERPROFILE) and for a few unusual accounts.
function FirstSet([string[]]$c) { foreach ($x in $c) { if ($x -and $x.Trim()) { return $x } } return "" }
$profileDir = FirstSet @($env:USERPROFILE, [Environment]::GetFolderPath("UserProfile"), $HOME)
$localApp = FirstSet @($env:LOCALAPPDATA, [Environment]::GetFolderPath("LocalApplicationData"), $(if ($profileDir) { Join-Path $profileDir "AppData\Local" }))
$roamApp = FirstSet @($env:APPDATA, [Environment]::GetFolderPath("ApplicationData"), $(if ($profileDir) { Join-Path $profileDir "AppData\Roaming" }))
if (-not $localApp) { throw "cannot find the user's LOCALAPPDATA folder (neither LOCALAPPDATA nor USERPROFILE is set)" }
# an uninstall without -Dir removes the folder the install recorded (a -Dir install is not at the default place)
$appKeyEarly = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Kindi"
if (-not $Dir -and $Uninstall -and (Test-Path $appKeyEarly)) { $Dir = [string](Get-ItemProperty $appKeyEarly).InstallLocation }
if (-not $Dir) { $Dir = Join-Path $localApp "Programs\Kindi" }
$src = Split-Path -Parent $MyInvocation.MyCommand.Path
$programs = FirstSet @([Environment]::GetFolderPath("Programs"), $(if ($roamApp) { Join-Path $roamApp "Microsoft\Windows\Start Menu\Programs" }))
if (-not $programs) { throw "cannot find the Start menu Programs folder (APPDATA is not set)" }
$menu = Join-Path $programs "Kindi"
$runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
$appKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Kindi"
function Say($m) { Write-Host "kindi setup: $m" }
# one log folder for every Kindi program (kindi/errlog.py); KINDI_LOG_DIR replaces it
$logDir = if ($env:KINDI_LOG_DIR) { $env:KINDI_LOG_DIR } else { Join-Path $localApp "Kindi\logs" }
$logging = $false
try { New-Item -ItemType Directory -Force $logDir | Out-Null; Start-Transcript -Append -Path (Join-Path $logDir "setup.log") | Out-Null; $logging = $true } catch { }
function EndLog { if ($script:logging) { try { Stop-Transcript | Out-Null } catch { }; $script:logging = $false } }
function Finish([int]$code) { EndLog; if ($Pause) { Start-Sleep -Seconds 8 }; exit $code }
trap { Say "stopped: $_"; Finish 1 }

function UserPath([string]$add, [string]$remove) {
    # the user PATH from the registry, unexpanded, so %VARIABLES% in it stay as they are
    $k = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey("Environment", $true)
    $cur = [string]$k.GetValue("Path", "", [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
    $parts = @($cur -split ";" | Where-Object { $_ -and $_.TrimEnd("\") -ne $remove.TrimEnd("\") })
    if ($add) { $parts += $add }
    $new = $parts -join ";"
    if ($new -ne $cur) { $k.SetValue("Path", $new, [Microsoft.Win32.RegistryValueKind]::ExpandString) }
    $k.Close()
}

function StopMonitor {
    # only the monitor that runs from the install folder (by its path, never by name alone)
    Get-Process kindi-monitor -ErrorAction SilentlyContinue | Where-Object { $_.Path -and $_.Path.StartsWith($Dir, "OrdinalIgnoreCase") } |
        ForEach-Object { Say "stopping Kindi Monitor (PID $($_.Id))"; $_.CloseMainWindow() | Out-Null; if (-not $_.WaitForExit(3000)) { $_.Kill() } }
}

function Shortcut($path, $target, $arguments, $desc) {
    $sh = New-Object -ComObject WScript.Shell
    $l = $sh.CreateShortcut($path)
    $l.TargetPath = $target
    $l.Arguments = $arguments
    $l.WorkingDirectory = $Dir
    $l.IconLocation = (Join-Path $Dir "kindi-monitor.exe") + ",0"
    $l.Description = $desc
    $l.Save()
}

function InDir([string]$p) { $p -and $p.StartsWith($Dir.TrimEnd("\") + "\", [StringComparison]::OrdinalIgnoreCase) }
function StopKindiPrograms {
    # the Kindi servers and commands that run from the install folder hold its files open; by path and PID only
    Get-CimInstance Win32_Process | Where-Object { (InDir $_.ExecutablePath) -and $_.ProcessId -ne $PID } | ForEach-Object {
        Say "stopping $($_.Name) (PID $($_.ProcessId))"
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }
}

if ($Uninstall) {
    foreach ($w in @($WaitPid -split "," | Where-Object { $_ -match "^\d+$" })) {
        $p = Get-Process -Id ([int]$w) -ErrorAction SilentlyContinue
        if ($p) { Say "waiting for PID $w to end"; [void]$p.WaitForExit(60000) }
    }
    StopMonitor
    StopKindiPrograms
    Remove-ItemProperty -Path $runKey -Name "KindiMonitor" -ErrorAction SilentlyContinue
    UserPath "" $Dir
    if (Test-Path $menu) { Remove-Item -Recurse -Force $menu }
    if (Test-Path $appKey) { Remove-Item -Recurse -Force $appKey }
    if (Test-Path $Dir) { Remove-Item -Recurse -Force $Dir; Say "removed $Dir" }
    if ($Purge) {
        Say "Kindi is uninstalled; deleting the models, settings, caches and logs (-Purge)"
        EndLog
        foreach ($p in @(($profileDir | Where-Object { $_ } | ForEach-Object { Join-Path $_ ".kindi" }), ($profileDir | Where-Object { $_ } | ForEach-Object { Join-Path $_ ".cache\kindi" }), ($roamApp | Where-Object { $_ } | ForEach-Object { Join-Path $_ "Kindi" }), (Join-Path $localApp "Kindi"))) {
            if (Test-Path $p) { Remove-Item -Recurse -Force $p; Say "removed $p" }
        }
    } else {
        Say "kept the models and settings (%USERPROFILE%\.kindi, %APPDATA%\Kindi) and the logs ($logDir); -Purge removes them"
        Say "Kindi is uninstalled"
    }
    # the copy that `kindi uninstall` ran from %TEMP% (it is in memory now)
    if ((Split-Path -Leaf $PSCommandPath) -like "kindi-uninstall-*.ps1") { Remove-Item -Force $PSCommandPath -ErrorAction SilentlyContinue }
    Finish 0
}

foreach ($f in "kindi.exe", "kindi-monitor.exe", "python\python.exe") {
    if (-not (Test-Path (Join-Path $src $f))) { throw "$f is missing next to setup.ps1: unpack the whole zip first" }
}
StopMonitor
if ((Resolve-Path $src).Path.TrimEnd("\") -ne $Dir.TrimEnd("\")) {
    if (Test-Path $Dir) { Remove-Item -Recurse -Force $Dir }
    New-Item -ItemType Directory -Force $Dir | Out-Null
    Say "copying to $Dir"
    Copy-Item -Recurse -Force (Join-Path $src "*") $Dir
}
New-Item -ItemType Directory -Force $menu | Out-Null
Shortcut (Join-Path $menu "Kindi Monitor.lnk") (Join-Path $Dir "kindi-monitor.exe") "--dashboard" "Kindi Monitor: the Kindi servers, cards and host"
Shortcut (Join-Path $menu "Kindi Shell.lnk") "$env:SystemRoot\System32\cmd.exe" "/k `"set PATH=$Dir;%PATH%&& kindi.exe --help`"" "A command prompt with kindi.exe"
Shortcut (Join-Path $menu "Uninstall Kindi.lnk") "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" `
    "-NoProfile -ExecutionPolicy Bypass -File `"$Dir\setup.ps1`" -Uninstall" "Remove Kindi (the models stay)"
if (-not $NoAutostart) { Set-ItemProperty -Path $runKey -Name "KindiMonitor" -Value "`"$Dir\kindi-monitor.exe`"" }
if (-not $NoPath) { UserPath $Dir $Dir }
$ver = (Get-Item (Join-Path $Dir "kindi.exe")).VersionInfo.ProductVersion
New-Item -Force $appKey | Out-Null
$size = [int]((Get-ChildItem -Recurse -File $Dir | Measure-Object -Sum Length).Sum / 1KB)
foreach ($kv in @{ DisplayName = "Kindi"; DisplayVersion = $ver; Publisher = "Amir Husain"; InstallLocation = $Dir;
                   DisplayIcon = "$Dir\kindi-monitor.exe"; NoModify = 1; NoRepair = 1; EstimatedSize = $size;
                   UninstallString = "powershell.exe -NoProfile -ExecutionPolicy Bypass -File `"$Dir\setup.ps1`" -Uninstall" }.GetEnumerator()) {
    $type = if ($kv.Value -is [int]) { "DWord" } else { "String" }
    New-ItemProperty -Path $appKey -Name $kv.Key -Value $kv.Value -PropertyType $type -Force | Out-Null
}
Start-Process (Join-Path $Dir "kindi-monitor.exe")
Say "installed Kindi $ver in $Dir"
Say "first-run checks (kindi check):"
& (Join-Path $Dir "kindi.exe") check
if ($LASTEXITCODE -ne 0) { Say "Kindi is installed, but a check above failed: fix it, then run kindi check again" }
Say "Kindi Monitor is in the tray; Start > Kindi > Kindi Shell has kindi.exe (kindi use bonsai-2b, kindi serve)"
Finish 0
