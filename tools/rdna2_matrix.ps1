# RDNA2 support matrix: one short smoke run per Kindi family on gfx1031.
#
# Each step loads the real file, reads a 3-token prompt and generates 2 tokens,
# then records the exit code and the engine's own timing lines. The point is
# support (does it load, does it decode, does it exit clean), not speed: the
# long-context numbers live in docs/BENCHMARKS_AMD.md.
#
#   powershell -ExecutionPolicy Bypass -File tools/rdna2_matrix.ps1
#
# Results: one log per model under $TMP/opencode/rdna2/, summary in matrix.txt.

$ErrorActionPreference = "Continue"
$dir = Join-Path $env:TEMP "opencode\rdna2"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$summary = Join-Path $dir "matrix.txt"
Remove-Item $summary -ErrorAction SilentlyContinue

$env:HSA_OVERRIDE_GFX_VERSION = "10.3.1"
$env:PYTHONIOENCODING = "utf-8"
$env:OMP_NUM_THREADS = "6"
$py = "C:\Users\rr\AppData\Local\Programs\Python\Python312\python.exe"
Set-Location "C:\Users\rr\Desktop\kindi-AMDx-fresh"

function Step($name, $script, $envs, $expect) {
    foreach ($k in $envs.Keys) { Set-Item -Path ("env:" + $k) -Value $envs[$k] }
    $log = Join-Path $dir ($name + ".log")
    $line = "=== $name ($expect) ===`n"
    Write-Host $line -NoNewline
    Add-Content $summary $line.TrimEnd()
    cmd /c "`"$py`" $script > `"$log`" 2>&1"
    $code = $LASTEXITCODE
    Add-Content $summary ("exit {0}" -f $code)
    Get-Content $log -ErrorAction SilentlyContinue |
        Select-String -Pattern 'top5|argmax|s/token|tok/s|resident|plan:|card cuda|Traceback|Error|error:|out of memory|not supported' |
        Select-Object -Last 4 |
        ForEach-Object { Add-Content $summary ("  " + $_.Line.Trim()) }
    Add-Content $summary ""
    # clear the knobs that are per-model only, so the next step starts clean
    foreach ($k in @("KINDI_MOE_MODEL", "KINDI_IDS", "KINDI_IDS_FILE", "KINDI_CTX", "KINDI_GEN",
                     "KINDI_MODE", "KINDI_FULL_MODEL", "KINDI_INKLING")) {
        Remove-Item -Path ("env:" + $k) -ErrorAction SilentlyContinue
    }
}

# ---- qwen35moe -------------------------------------------------------------
Step "qwen35moe-ornith35b" "hip_moe\test_ornith122.py" @{
    KINDI_MOE_MODEL = "E:\Unsloth-Ornith-1.5-35B-A3B-UD-Q4_K_XL.gguf"
    KINDI_IDS = "760,6511,314"; KINDI_CTX = "1024"; KINDI_GEN = "2"; KINDI_MODE = "plan"
} "35B A3B Q4, the file every other engine runs"

Step "qwen35moe-tiel-coder" "hip_moe\test_ornith122.py" @{
    KINDI_MOE_MODEL = "E:\Tiel-Coder-35B-A3B-MTP-APEX.gguf"
    KINDI_IDS = "760,6511,314"; KINDI_CTX = "1024"; KINDI_GEN = "2"; KINDI_MODE = "plan"
} "35B A3B Q5, the MTP file (drafter not wired)"

Step "qwen35moe-ornith122b" "hip_moe\test_ornith122.py" @{
    KINDI_MOE_MODEL = "E:\Ornith-1.5-122B-UD-IQ2_XXS.gguf"
    KINDI_IDS = "760,6511,314"; KINDI_CTX = "1024"; KINDI_GEN = "2"; KINDI_MODE = "plan"
} "122B IQ2, the largest qwen35moe on disk"

# ---- qwen4exp --------------------------------------------------------------
Step "qwen4exp-qwen4-35b" "hip_moe\test_qwen4.py" @{
    KINDI_MOE_MODEL = "E:\Qwen4-35B-A3B-Uncensored-AD-Q4_K_M.gguf"
    KINDI_CTX = "1024"; KINDI_GEN = "2"; KINDI_MODE = "plan"
} "35B A3B Q4, hyper-connections + PLE"

Step "qwen4exp-whittle-27b" "hip_moe\test_qwen4.py" @{
    KINDI_MOE_MODEL = "E:\Whittle-Next-27B-A3B-v4.4-Q5_K_M.gguf"
    KINDI_CTX = "1024"; KINDI_GEN = "2"; KINDI_MODE = "plan"
} "27B A3B Q5"

Step "qwen4exp-flashnext-reap320" "hip_moe\test_qwen4.py" @{
    KINDI_MOE_MODEL = "E:\Qwen3.8-Flash-Next-REAP-320-YMQ-M-TI.gguf"
    KINDI_CTX = "1024"; KINDI_GEN = "2"; KINDI_MODE = "plan"
} "62 GB, 320 experts top-10 (needs the streaming/layer-major path)"

# ---- inkling2_loop ---------------------------------------------------------
Step "inkling2-mini-iq3s" "hip_moe\test_ik_full_gpu.py" @{
    KINDI_FULL_MODEL = "E:\Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
    KINDI_CTX = "1024"
} "Inkling-2-Mini IQ3_S, recurrent loop"

# ---- k2-horizon ------------------------------------------------------------
Step "k2-horizon-36b" "hip_moe\test_k2horizon.py" @{
    KINDI_MOE_MODEL = "E:\K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf"
    KINDI_IDS = "760,6511,314"; KINDI_CTX = "1024"
} "36B A4B MoVA (V is a routed expert set)"

# ---- dense kq and ternary packs (through the CuPy shim) --------------------
# Both engines need a pack (a manifest for the dense one, ~500 MB for ternary):
#   python -m kindi convert E:\MiniCPM5-2B-Q4_K_M.gguf --out $TEMP\opencode\pack_minicpm5
#   python -m kindi convert E:\Ternary-Bonsai-2-2B-PTQ1_0.gguf --out $TEMP\opencode\pack_bonsai2b
# They run through `python -m kindi_hip`, which installs the pure-Python CuPy
# shim over HIP; the raw `kindi` CLI rejects them with "runs only on an NVIDIA
# GPU" because CuPy is not installed (and does not have to be).
$packs = Join-Path $env:TEMP "opencode"
foreach ($pair in @(
        @("dense-minicpm5-2b", "pack_minicpm5", "MiniCPM5-2B Q4_K_M, dense kq engine"),
        @("ternary-bonsai-2b", "pack_bonsai2b", "Ternary-Bonsai-2 2B PTQ1_0, ternary engine"))) {
    $pk = Join-Path $packs $pair[1]
    if (Test-Path (Join-Path $pk "kindi_pack.json")) {
        Step $pair[0] "-m kindi_hip --pack `"$pk`" --ctx 1024 bench" @{} $pair[2]
    } else {
        Write-Host ("=== {0} ({1}) ===`n  SKIP: no pack at {2} (see the convert lines above)" -f $pair[0], $pair[2], $pk)
        Add-Content $summary ("=== {0} {1} ===`nSKIP: no pack at {2}" -f $pair[0], $pair[2], $pk)
        Add-Content $summary ""
    }
}

Write-Host ""
Write-Host ("summary: " + $summary)
Get-Content $summary
