# Stop the processes a run recorded (feature-matrix.ps1 -PidFile), and only those, with their child processes.
#   powershell -File stop-recorded.ps1 -PidFile FILE [-WhatIf]
# A line is "pid,start time (UTC ticks),tag". A recorded process is stopped only when a process with that id still has
# that start time (a reused id is left alone). Its children (the launcher's python.exe, a server's workers) are found
# through their parent id, created after the parent, and stopped first.
# Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only.
param([Parameter(Mandatory)][string]$PidFile, [switch]$WhatIf)
if (-not (Test-Path $PidFile)) { "no pid file: $PidFile"; exit 0 }
$all = @(Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId, CreationDate, Name)
function Children([int]$id, [datetime]$after) {
    foreach ($c in @($all | Where-Object { $_.ParentProcessId -eq $id -and $_.CreationDate -ge $after })) {
        Children $c.ProcessId $c.CreationDate
        $c
    }
}
$stopped = 0
foreach ($line in Get-Content $PidFile) {
    $f = $line.Split(","); if ($f.Count -lt 2) { continue }
    $id = [int]$f[0]; $ticks = [long]$f[1]; $tag = if ($f.Count -gt 2) { $f[2] } else { "" }
    $p = Get-Process -Id $id -ErrorAction SilentlyContinue
    if (-not $p) { continue }
    $st = try { $p.StartTime.ToUniversalTime().Ticks } catch { 0 }
    if ([math]::Abs($st - $ticks) -gt 10000000) { "pid $id ($tag): another process now has this id (start time differs): left alone"; continue }
    $kids = @(Children $id $p.StartTime.AddSeconds(-1))
    foreach ($k in $kids + @([pscustomobject]@{ ProcessId = $id; Name = $p.ProcessName })) {
        "stopping $($k.ProcessId) $($k.Name) (recorded: $id $tag)"
        if (-not $WhatIf) { Stop-Process -Id $k.ProcessId -Force -ErrorAction SilentlyContinue; $stopped++ }
    }
}
"stopped $stopped process(es) recorded in $PidFile"
