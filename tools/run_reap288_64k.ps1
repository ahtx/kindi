# REAP-288 real 64K slab run. Refuses to start while another prefill engine is live.
$ErrorActionPreference = "Continue"
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'prefill_(qwen4_slab|k2|exact)\.py' } |
    ForEach-Object { throw ("a prefill engine is still running: pid {0}" -f $_.ProcessId) }
$model = "C:\models\qwen3.8-flash-next-reap-288-Q4_K_M.gguf"
if (-not (Test-Path $model)) { throw "missing $model" }
$env:PYTHONPATH = "C:\Users\rr\Desktop\kindi-AMDx-fresh"
$env:PYTHONIOENCODING = "utf-8"
$env:KINDI_MOE_MODEL = $model
$env:KINDI_PREFILL_N = "65536"
$env:KINDI_SLAB = "2048"
$env:KINDI_CTX = "65536"
$env:KINDI_MOE_K32 = "1"
$env:KINDI_MOE_RT = "2"
$env:KINDI_PROBE = "63,511,2099,4095,65535"
$env:KINDI_SAVE_LOGITS = "C:\Users\rr\AppData\Local\Temp\opencode\reap288_64k.npz"
Set-Location "C:\Users\rr\Desktop\kindi-AMDx-fresh"
& "C:\Users\rr\AppData\Local\Programs\Python\Python312\python.exe" hip_moe/prefill_qwen4_slab.py *> "C:\Users\rr\AppData\Local\Temp\opencode\reap288_64k.log"
if ($LASTEXITCODE -ne 0) { Write-Output ("reap288 prefill exited with {0}" -f $LASTEXITCODE) }
