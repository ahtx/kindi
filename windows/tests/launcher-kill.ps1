# kindi.exe ends Python when it ends. Starts a Kindi server through kindi.exe, stops the launcher by its PID (as Task
# Manager or Stop-Process does), and requires the port to close and python.exe to exit within 5 seconds. A second case
# stops python.exe, the port's owner (Kindi Monitor's stop), and requires kindi.exe to exit with it. A third case
# presses Ctrl+C in kindi.exe's console (CTRL_C_EVENT, through ctrlc-helper.py in its own hidden console): python.exe
# must exit, the port must close and kindi.exe must exit, all within 5 seconds (kindi route; -Command does not apply).
#   powershell -File launcher-kill.ps1 -Kindi DIR [-Command route|serve] [-Port N] [-ServeArgs "..."] [-PidFile FILE]
# DIR holds kindi.exe and python\ (an unpacked Kindi folder). -Command route (the default) needs no card: kindi route
# listens with one placeholder backend. -Command serve loads the configured model (a card). Every process this test
# starts is recorded in -PidFile ("pid,start time UTC ticks,tag", stop-recorded.ps1 reads it) and only those are
# stopped at the end. The last line is "launcher-kill PASS ..." or "launcher-kill FAIL ...".
# Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only.
param([Parameter(Mandatory)][string]$Kindi, [ValidateSet("route", "serve")][string]$Command = "route",
      [int]$Port = 18093, [string]$ServeArgs = "", [int]$StartSeconds = 600, [double]$Limit = 5,
      [string]$PidFile = "")
$ErrorActionPreference = "Stop"
$exe = Join-Path $Kindi "kindi.exe"
if (-not (Test-Path $exe)) { "launcher-kill FAIL: $exe is missing"; exit 2 }
if (-not $PidFile) { $PidFile = Join-Path $env:TEMP "launcher-kill-$PID.pids" }
$here = Split-Path -Parent $MyInvocation.MyCommand.Path

function Save-Pid([int]$id, [string]$tag) {
    $p = Get-Process -Id $id -ErrorAction SilentlyContinue
    if ($p) { "{0},{1},{2}" -f $id, $p.StartTime.ToUniversalTime().Ticks, $tag | Add-Content -Path $PidFile -Encoding ascii }
}
function Listener([int]$port) {
    $c = @(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
    if ($c.Count) { [int]$c[0].OwningProcess } else { 0 }
}
function Start-Launcher([string]$tag) {
    if (Listener $Port) { throw "port $Port is already in use" }
    $a = if ($Command -eq "route") { "route --to placeholder=http://127.0.0.1:9 --port $Port" }
         else { "serve --port $Port $ServeArgs" }
    $p = Start-Process -FilePath $exe -ArgumentList $a -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $env:TEMP "launcher-kill-$tag.out") -RedirectStandardError (Join-Path $env:TEMP "launcher-kill-$tag.err")
    $null = $p.Handle
    Save-Pid $p.Id "kindi.exe $tag"
    $t = [Diagnostics.Stopwatch]::StartNew()
    while ($t.Elapsed.TotalSeconds -lt $StartSeconds) {
        $owner = Listener $Port
        if ($owner) { Save-Pid $owner "port owner $tag"; return @($p, $owner) }
        if ($p.HasExited) { throw "kindi.exe $Command exited (code $($p.ExitCode)) before it listened on $Port" }
        Start-Sleep -Milliseconds 250
    }
    throw "kindi.exe $Command did not listen on $Port within $StartSeconds s"
}
# seconds until the port is closed and every listed process has exited (-1: still there after the limit and 10 s more)
function Wait-Gone([int[]]$ids) {
    $t = [Diagnostics.Stopwatch]::StartNew()
    while ($t.Elapsed.TotalSeconds -lt $Limit + 10) {
        $alive = @($ids | Where-Object { Get-Process -Id $_ -ErrorAction SilentlyContinue })
        if (-not (Listener $Port) -and -not $alive.Count) { return [math]::Round($t.Elapsed.TotalSeconds, 2) }
        Start-Sleep -Milliseconds 100
    }
    -1
}

$fails = @()
try {
    "== kindi.exe: $exe ($((Get-Item $exe).Length) bytes, $((Get-FileHash $exe -Algorithm SHA256).Hash.Substring(0, 12)))"
    # case 1: stop the launcher by its PID
    $l, $owner = Start-Launcher "a"
    $oname = (Get-Process -Id $owner).ProcessName
    "case 1: kindi.exe PID $($l.Id) runs $oname PID $owner on :$Port; stopping kindi.exe by its PID"
    Stop-Process -Id $l.Id -Force
    $s = Wait-Gone @($l.Id, $owner)
    if ($s -ge 0 -and $s -le $Limit) { "case 1 PASS: port closed and $oname exited $s s after kindi.exe was stopped" }
    else { $r = if ($s -lt 0) { "still listening after $($Limit + 10) s" } else { "took $s s" }; "case 1 FAIL: $oname $r"; $fails += "launcher stopped: $r" }
    & (Join-Path $here "stop-recorded.ps1") -PidFile $PidFile | Out-Null
    $deadline = [Diagnostics.Stopwatch]::StartNew()
    while ((Listener $Port) -and $deadline.Elapsed.TotalSeconds -lt 15) { Start-Sleep -Milliseconds 200 }

    # case 2: stop the port's owner (Kindi Monitor stops the recorded python.exe)
    $l, $owner = Start-Launcher "b"
    "case 2: stopping the port owner PID $owner; kindi.exe PID $($l.Id) must exit with it"
    Stop-Process -Id $owner -Force
    $s = Wait-Gone @($l.Id, $owner)
    if ($s -ge 0 -and $s -le $Limit) { "case 2 PASS: port closed and kindi.exe exited $s s after python.exe was stopped" }
    else { $r = if ($s -lt 0) { "still running after $($Limit + 10) s" } else { "took $s s" }; "case 2 FAIL: $r"; $fails += "python stopped: $r" }
    $deadline = [Diagnostics.Stopwatch]::StartNew()
    while ((Listener $Port) -and $deadline.Elapsed.TotalSeconds -lt 15) { Start-Sleep -Milliseconds 200 }

    # case 3: Ctrl+C in kindi.exe's console (a console of its own, so the test's console gets nothing)
    $cs = Join-Path $env:TEMP "launcher-kill-ctrlc-$PID"
    if (Test-Path $cs) { Remove-Item -Recurse -Force $cs }
    New-Item -ItemType Directory -Force $cs | Out-Null
    $py = Join-Path $Kindi "python\python.exe"
    $hp = Start-Process -FilePath $py -ArgumentList ('"{0}" "{1}" {2} "{3}"' -f (Join-Path $here "ctrlc-helper.py"), $exe, $Port, $cs) `
        -WindowStyle Hidden -PassThru
    $null = $hp.Handle
    Save-Pid $hp.Id "ctrlc helper"
    $t = [Diagnostics.Stopwatch]::StartNew()
    while (-not (Test-Path "$cs\ready") -and -not (Test-Path "$cs\result") -and $t.Elapsed.TotalSeconds -lt $StartSeconds) { Start-Sleep -Milliseconds 200 }
    if (-not (Test-Path "$cs\ready")) { throw ("case 3: kindi.exe did not start in the helper's console: " + (Get-Content "$cs\result" -ErrorAction SilentlyContinue)) }
    $lid = [int]((Get-Content "$cs\ready" -Raw | ConvertFrom-Json).launcher)
    Save-Pid $lid "kindi.exe c"
    $owner = Listener $Port
    Save-Pid $owner "port owner c"
    "case 3: kindi.exe PID $lid runs PID $owner on :$Port in its own console; pressing Ctrl+C there"
    New-Item -ItemType File "$cs\go" | Out-Null
    $t = [Diagnostics.Stopwatch]::StartNew()
    while (-not (Test-Path "$cs\result") -and $t.Elapsed.TotalSeconds -lt 40) { Start-Sleep -Milliseconds 100 }
    $res = Get-Content "$cs\result" -Raw -ErrorAction SilentlyContinue | ConvertFrom-Json
    $py_s = Wait-Gone @($owner)
    if (-not $res -or $res.error) { "case 3 FAIL: $(if ($res) { $res.error } else { 'no result from the helper' })"; $fails += "Ctrl+C: no result" }
    elseif (-not $res.sent) { "case 3 FAIL: CTRL_C_EVENT was not sent"; $fails += "Ctrl+C: not sent" }
    elseif ($null -ne $res.port_closed_s -and $res.port_closed_s -le $Limit -and $null -ne $res.launcher_exit_s -and $res.launcher_exit_s -le $Limit -and $py_s -ge 0) {
        "case 3 PASS: Ctrl+C: port closed in $($res.port_closed_s) s, kindi.exe exited in $($res.launcher_exit_s) s (code $($res.launcher_code)), python.exe gone"
    } else {
        $ps_ = if ($null -ne $res.port_closed_s) { "closed after $($res.port_closed_s) s" } else { "still open after 20 s" }
        $ls_ = if ($null -ne $res.launcher_exit_s) { "exited after $($res.launcher_exit_s) s" } else { "still running after 20 s" }
        $r = "port $ps_, kindi.exe $ls_, python.exe " + $(if ($py_s -ge 0) { "gone" } else { "still running" })
        "case 3 FAIL: Ctrl+C: $r"; $fails += "Ctrl+C: $r"
    }
    Remove-Item -Recurse -Force $cs -ErrorAction SilentlyContinue
} catch {
    "error: $($_.Exception.Message)"
    $fails += $_.Exception.Message
} finally {
    & (Join-Path $here "stop-recorded.ps1") -PidFile $PidFile
}
if ($fails.Count) { "launcher-kill FAIL ($Command): $($fails -join '; ')"; exit 1 }
"launcher-kill PASS ($Command): the port closed within $Limit s whether kindi.exe or python.exe was stopped or Ctrl+C was pressed"
