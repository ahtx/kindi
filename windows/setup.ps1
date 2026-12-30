<#
Kindi for Windows: the per-user setup (no administrator prompt). It ships inside the runtime folder.

  powershell -ExecutionPolicy Bypass -File setup.ps1 [-Dir DIR] [-NoAutostart] [-NoPath] [-CheckOnly]
  powershell -ExecutionPolicy Bypass -File setup.ps1 -Uninstall [-Purge] [-KeepFiles] [-WaitPid N,M] [-Pause]

Install: copies this folder to %LOCALAPPDATA%\Programs\Kindi (or -Dir), adds the Start menu items (Kindi Monitor,
Kindi Shell), starts Kindi Monitor at sign-in (unless -NoAutostart), puts kindi.exe on the user PATH (unless -NoPath)
and adds an entry in Settings > Apps. Everything is per user: HKCU and the user's own folders.
After the install, `kindi check` runs once and shows the first-run checks (folders, disk, driver, runtime libraries).
Uninstall: stops Kindi Monitor and the Kindi programs that run from the install folder (by their path, never by name
alone), and removes all of that again. The models and settings (%USERPROFILE%\.kindi, %APPDATA%\Kindi) stay unless
-Purge; -Purge also deletes ~\.cache\kindi and %LOCALAPPDATA%\Kindi (the logs). -WaitPid: wait first for these
processes to end (`kindi uninstall` runs a copy of this script and exits). -Pause: wait a few seconds at the end.
-KeepFiles: remove the keys, the PATH entry and the Start menu items but keep the install folder (setup prints it
when a failed install ran from the folder it was unpacked to, so the cleanup does not delete the user's files).
Safety: DIR is made absolute once. Setup never replaces or deletes a folder that holds this source folder or lies inside
it, a drive root, the profile or a well-known folder (Desktop, Documents, Downloads, AppData and their parents), or an
existing folder that is not empty and is not a Kindi install; it stops with one line and changes nothing.
-CheckOnly: run those checks, say what setup would do, and stop before it changes anything.
Its log, and the install's: %LOCALAPPDATA%\Kindi\logs\setup.log.
Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
#>
[CmdletBinding()]
param([string]$Dir = "", [switch]$Uninstall, [switch]$Purge, [switch]$NoAutostart, [switch]$NoPath,
      [string]$WaitPid = "", [switch]$Pause, [switch]$KeepFiles, [switch]$CheckOnly)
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
# one absolute form of every folder, with no trailing backslash: a relative -Dir ("Kindi", ".") and "C:\Kindi\" mean
# the same folder in the copy decision, the safety checks, the registry and the printed commands (a trailing \ before
# a closing quote escapes the quote on a command line)
function Full([string]$p) { if (-not $p) { return "" }; $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($p).TrimEnd("\") }
$Dir = Full $Dir
$src = Full (Split-Path -Parent $MyInvocation.MyCommand.Path)
function Under([string]$child, [string]$parent) { $child.StartsWith($parent + "\", [StringComparison]::OrdinalIgnoreCase) }
function SameDir([string]$a, [string]$b) { (Full $a) -eq (Full $b) }     # -eq ignores case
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
# after the copy starts, a failed step leaves the folder and some of the keys below written: say how to remove them
$postCopy = $false
# folders setup never replaces or deletes, nor any folder above them
function KnownFolders {
    $k = @($profileDir, [Environment]::GetFolderPath("UserProfile"), [Environment]::GetFolderPath("Desktop"),
           [Environment]::GetFolderPath("MyDocuments"), $localApp, $roamApp, (Join-Path $localApp "Programs"),
           $env:SystemRoot, $env:ProgramFiles, ${env:ProgramFiles(x86)})
    if ($profileDir) { $k += @("Downloads", "Desktop", "Documents", "Pictures", "Music", "Videos", "OneDrive" | ForEach-Object { Join-Path $profileDir $_ }) }
    try {   # the Downloads folder where the user moved it (User Shell Folders, read only)
        $d = (Get-ItemProperty "HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders" -ErrorAction Stop).'{374DE290-123F-4565-9164-39C4925E467B}'
        if ($d) { $k += [Environment]::ExpandEnvironmentVariables($d) }
    } catch { }
    @($k | Where-Object { $_ } | ForEach-Object { Full $_ })
}
function IsKindiInstall([string]$d) {
    # the marker setup writes before it copies (1.3.6 on), or the files of an earlier install
    (Test-Path (Join-Path $d ".kindi-install")) -or ((Test-Path (Join-Path $d "kindi.exe")) -and
        (Test-Path (Join-Path $d "setup.ps1")) -and (Test-Path (Join-Path $d "kindi-monitor.exe")))
}
function DeleteProblem([string]$d, [switch]$Install) {
    # why setup must not replace or delete folder d ("" = it may). -Install: also the source folder's relation to d (an
    # uninstall runs from the install folder itself, or from a copy in %TEMP%)
    if ($d -match '^[A-Za-z]:$' -or $d -match '^\\\\[^\\]+\\[^\\]+$') { return "$d is a drive or share root" }
    foreach ($k in KnownFolders) {
        if ($d -eq $k) { return "$d is a folder of your profile or of Windows" }
        if (Under $k $d) { return "$d holds $k" }
    }
    if ($Install -and ((Under $src $d) -or ($src -eq $d))) { return "$d holds the folder setup runs from ($src)" }
    if ($Install -and (Under $d $src)) { return "$d is inside the folder setup runs from ($src)" }
    if ((Test-Path $d) -and @(Get-ChildItem -Force $d -ErrorAction SilentlyContinue).Count -and -not (IsKindiInstall $d)) {
        return "$d is not empty and is not a Kindi install (no .kindi-install, nor kindi.exe with setup.ps1 and kindi-monitor.exe)"
    }
    return ""
}
function Refuse([string]$why) { Say "stopped, nothing changed: $why. Choose another folder with -Dir."; Finish 2 }
function CleanupHint {
    # an install that ran from the folder it was unpacked to: never delete that folder, only what setup wrote
    if ($inPlace) {
        Say "setup did not finish. To remove what it wrote (Start menu items, the Run and Settings > Apps entries, the PATH entry; $Dir stays):"
        Say "  powershell -NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $src 'setup.ps1')`" -Uninstall -Dir `"$Dir`" -KeepFiles"
    } else {
        Say "setup did not finish. To remove what it wrote (the folder $Dir, Start menu items, the Run and Settings > Apps entries, the PATH entry):"
        Say "  powershell -NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $src 'setup.ps1')`" -Uninstall -Dir `"$Dir`""
    }
}
trap { Say "stopped: $_"; if ($script:postCopy) { CleanupHint }; Finish 1 }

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
    if (-not $KeepFiles) { $why = DeleteProblem $Dir; if ($why) { Say "-Uninstall -KeepFiles removes only the keys, the PATH entry and the Start menu items"; Refuse $why } }
    if ($CheckOnly) { Say "check: -Uninstall would remove the keys, the PATH entry, the Start menu items$(if (-not $KeepFiles) { " and $Dir" })"; Finish 0 }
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
    if ($KeepFiles) { Say "kept $Dir (-KeepFiles)" }
    elseif (Test-Path $Dir) { Remove-Item -Recurse -Force $Dir; Say "removed $Dir" }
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
$inPlace = SameDir $src $Dir
if (-not $inPlace) { $why = DeleteProblem $Dir -Install; if ($why) { Refuse $why } }
if ($CheckOnly) { Say "check: $(if ($inPlace) { "install in place in $Dir (no copy)" } else { "copy $src to $Dir" })"; Finish 0 }
StopMonitor
$postCopy = $true
if (-not $inPlace) {
    if (Test-Path $Dir) { Remove-Item -Recurse -Force $Dir }
    New-Item -ItemType Directory -Force $Dir | Out-Null
    # first, so a copy that fails halfway still leaves a folder that -Uninstall recognises as Kindi's
    Set-Content -Path (Join-Path $Dir ".kindi-install") -Value "Kindi install folder (setup.ps1). Uninstall: setup.ps1 -Uninstall" -Encoding ascii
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
# the monitor is a convenience: Kindi is installed whether or not it starts (a folder that does not allow running
# programs, an antivirus block); say how to start it later
$monitorUp = $true
try { Start-Process (Join-Path $Dir "kindi-monitor.exe") -ErrorAction Stop }
catch { $monitorUp = $false; Say "Kindi Monitor did not start ($($_.Exception.Message)); start it later from Start > Kindi > Kindi Monitor" }
Say "installed Kindi $ver in $Dir"
Say "first-run checks (kindi check):"
& (Join-Path $Dir "kindi.exe") check
if ($LASTEXITCODE -ne 0) { Say "Kindi is installed, but a check above failed: fix it, then run kindi check again" }
if ($monitorUp) { Say "Kindi Monitor is in the tray; Start > Kindi > Kindi Shell has kindi.exe (kindi use bonsai-2b, kindi serve)" }
else { Say "Start > Kindi > Kindi Shell has kindi.exe (kindi use bonsai-2b, kindi serve)" }
Finish 0
