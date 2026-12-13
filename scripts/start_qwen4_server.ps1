<#
.SYNOPSIS
Launch custom RDNA 3 (gfx1100) Vulkan llama-server on localhost with auto-selected (or forceable) 128K–1M
VRAM profiles, --load-mode none, and automatic Q8_0 Engram PLE table (--ple) pickup.

.PROFILES (-Profile)
  auto        : (Default) Inspects live WDDM free VRAM and picks balanced -> max -> safe automatically.
  safe        : 128K ctx (131072), q4_0/q4_0 KV, --qsa-kv-host, MTP=0, ncmoe=0, np=1 (~19.4 GiB).
  balanced    : 128K ctx (131072), q4_0/q4_0 KV, --qsa-kv-host, Fused MTP-1 (+ GPU token_embd), ncmoe=0, np=1 (~20.0 GiB; 181-191 tok/s coding).
  max|256k    : 256K ctx (262144), q4_0/q4_0 KV, --qsa-kv-host, MTP=0, ncmoe=0, np=1 (~19.5 GiB; 100% GPU).
  256k-q8     : 256K ctx (262144), q8_0/q8_0 KV, --qsa-kv-host --idx-type q4_0, ncmoe=0 (~19.8 GiB).
  512k        : 512K ctx (524288), q4_0/q4_0 KV, --qsa-kv-host, ncmoe=0 (~19.9 GiB).
  1m          : 1M ctx  (1048576), q4_0/q4_0 KV, --qsa-kv-host, ncmoe=0 (~20.9 GiB; 100% GPU).
  1m-q8       : 1M ctx  (1048576), q8_0/q8_0 KV, --qsa-kv-host --idx-type q4_0, ncmoe=0 (~20.9 GiB).
  agents      : 256K unified KV, np=4, --qsa-kv-host, ncmoe=0, b=512 (~19.3 GiB; 322 t/s agg).
  agents-512k : 512K unified KV, np=4, --qsa-kv-host, ncmoe=0, b=512 (~19.9 GiB; 318 t/s agg).
  agents-1m   : 1M unified KV, np=4, --qsa-kv-host, ncmoe=0, b=512 (~21.0 GiB; 300 t/s agg).
#>
param(
    [ValidateSet("auto", "safe", "balanced", "max", "256k", "256k-q8", "512k", "1m", "1m-q8", "agents", "agents-512k", "agents-1m")]
    [string]$Profile = "auto",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8080,
    [int]$CtxSize = 0,
    [int]$Parallel = 0,
    [string]$CacheTypeK = "",
    [string]$CacheTypeV = "",
    [string]$IdxType = "",
    [switch]$QsaKvHost,
    [switch]$NoQsaKvHost,
    [switch]$GpuTokenEmbd,
    [int]$MtpDraftMax = -1,
    [int]$NcMoe = -1,
    [int]$MoeCacheMiB = -1,
    [int]$BatchSize = 0,
    [int]$UbatchSize = 512,
    [int]$Threads = 8,
    [int]$CacheRamMiB = 0,
    [string]$PleFile = "",
    [switch]$Loop,
    [switch]$LoopV3,
    [switch]$LoopDecodeOnly,
    [ValidateSet(2, 3)]
    [int]$LoopDepth = 3,
    [string]$LoopFile = "",
    [double]$LoopCd = 0.0,
    [ValidateSet("first", "prev")]
    [string]$LoopCdRef = "first",
    [switch]$Dmtp,
    [ValidateRange(1, 7)]
    [int]$DmtpDraftMax = 5,
    [switch]$DFlash2,
    [int]$DFlashDraftMax = 3,
    [switch]$Swift,
    [string]$ReasoningEffort = "",
    [switch]$NoQ8Ple,
    [switch]$NoThinking,
    [switch]$DryRun,
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"

$ProjRoot  = Split-Path -Parent $PSScriptRoot
$ServerExe = Join-Path $ProjRoot "llama.cpp\build\bin\llama-server.exe"
if ($Swift) {
    $ModelPath    = Join-Path $ProjRoot "models\Swift-Qwen4-35B-A3B-GGUF\IQ4_XS\Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf"
    $DefaultQ8Ple = Join-Path $ProjRoot "models\Swift-Qwen4-35B-A3B-GGUF\engram\Swift-Qwen4-35B-A3B-engram-Q8_0.gguf_file"
    $ModelLabel   = "Swift-Qwen4-35B-A3B (UkisAI IQ4_XS, RDNA 3 Vulkan)"
} else {
    $ModelPath    = Join-Path $ProjRoot "models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    $DefaultQ8Ple = Join-Path $ProjRoot "models\Qwen4-35B-A3B-GGUF\engram\Qwen4-35B-A3B-engram-Q8_0.gguf_file"
    $ModelLabel   = "Qwen4-35B-A3B (RDNA 3 Vulkan)"
}
$DefaultDmtp    = Join-Path $ProjRoot "models\Qwen4-35B-A3B-GGUF\dmtp\dmtp-Qwen4-35B-A3B-BF16.gguf"
$DefaultDFlash2 = Join-Path $ProjRoot "models\Qwen4-35B-A3B-GGUF\dflash2\dflash2-Qwen4-35B-A3B-Q8_0.gguf"
$DefaultLoopDir = Join-Path $ProjRoot "models\Qwen4-35B-A3B-GGUF\loop"

$ActivePle = ""
if ($PleFile) {
    $ActivePle = $PleFile
} elseif (-not $NoQ8Ple -and (Test-Path $DefaultQ8Ple) -and -not (Test-Path "$DefaultQ8Ple.aria2")) {
    $ActivePle = $DefaultQ8Ple
}

$ActiveLoop = ""
$LoopPasses = 1
$LoopVariant = ""
if ($LoopFile) {
    if (-not (Test-Path $LoopFile)) { throw "Specified -LoopFile not found: $LoopFile" }
    $ActiveLoop = $LoopFile
    $LoopPasses = $LoopDepth
    $LoopVariant = if ($LoopV3) { "v3.0" } else { "custom" }
} elseif ($LoopV3) {
    $candLoop = Join-Path $DefaultLoopDir ("qwen4-35b-a3b-loop4hc-v30-t{0}.gguf" -f $LoopDepth)
    if (-not (Test-Path $candLoop)) {
        throw "Loop4-HC v3.0 T=$LoopDepth sidecar not found at $candLoop. Convert it via: python scripts\convert_qwen4_loop_gguf.py"
    }
    $ActiveLoop = $candLoop
    $LoopPasses = $LoopDepth
    $LoopVariant = "v3.0"
} elseif ($Loop) {
    $candLoop = Join-Path $DefaultLoopDir ("qwen4-35b-a3b-loop-t{0}.gguf" -f $LoopDepth)
    if (-not (Test-Path $candLoop)) {
        throw "Looped-Qwen4 T=$LoopDepth sidecar not found at $candLoop. Convert it via: python scripts\convert_qwen4_loop_gguf.py"
    }
    $ActiveLoop = $candLoop
    $LoopPasses = $LoopDepth
    $LoopVariant = "v4"
}

$WddmBudgetMiB = 23600.0
$Profiles = @{
    "safe"        = @{ Ctx = 131072;  K = "q4_0"; V = "q4_0"; Idx = "";     KvHost = $true; Mtp = 0; NcMoe = 0; MoeCache = 0; Batch = 512;  Np = 1; MinFree = 0     }
    "balanced"    = @{ Ctx = 131072;  K = "q4_0"; V = "q4_0"; Idx = "";     KvHost = $true; Mtp = 1; NcMoe = 0; MoeCache = 0; Batch = 512;  Np = 1; MinFree = 20700 }
    "max"         = @{ Ctx = 262144;  K = "q4_0"; V = "q4_0"; Idx = "";     KvHost = $true; Mtp = 0; NcMoe = 0; MoeCache = 0; Batch = 512;  Np = 1; MinFree = 20400 }
    "256k"        = @{ Ctx = 262144;  K = "q4_0"; V = "q4_0"; Idx = "";     KvHost = $true; Mtp = 0; NcMoe = 0; MoeCache = 0; Batch = 512;  Np = 1; MinFree = 20400 }
    "256k-q8"     = @{ Ctx = 262144;  K = "q8_0"; V = "q8_0"; Idx = "q4_0"; KvHost = $true; Mtp = 0; NcMoe = 0; MoeCache = 0; Batch = 2048; Np = 1; MinFree = 20600 }
    "512k"        = @{ Ctx = 524288;  K = "q4_0"; V = "q4_0"; Idx = "";     KvHost = $true; Mtp = 0; NcMoe = 0; MoeCache = 0; Batch = 2048; Np = 1; MinFree = 20900 }
    "1m"          = @{ Ctx = 1048576; K = "q4_0"; V = "q4_0"; Idx = "";     KvHost = $true; Mtp = 0; NcMoe = 0; MoeCache = 0; Batch = 2048; Np = 1; MinFree = 21900 }
    "1m-q8"       = @{ Ctx = 1048576; K = "q8_0"; V = "q8_0"; Idx = "q4_0"; KvHost = $true; Mtp = 0; NcMoe = 0; MoeCache = 0; Batch = 2048; Np = 1; MinFree = 21900 }
    "agents"      = @{ Ctx = 262144;  K = "q4_0"; V = "q4_0"; Idx = "";     KvHost = $true; Mtp = 0; NcMoe = 0; MoeCache = 0; Batch = 512;  Np = 4; MinFree = 20400 }
    "agents-512k" = @{ Ctx = 524288;  K = "q4_0"; V = "q4_0"; Idx = "";     KvHost = $true; Mtp = 0; NcMoe = 0; MoeCache = 0; Batch = 512;  Np = 4; MinFree = 21000 }
    "agents-1m"   = @{ Ctx = 1048576; K = "q4_0"; V = "q4_0"; Idx = "";     KvHost = $true; Mtp = 0; NcMoe = 0; MoeCache = 0; Batch = 512;  Np = 4; MinFree = 22000 }
}

$freeForLlamaMiB = 21000
try {
    $adapSamples = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples
    $adapUsedMiB = if ($adapSamples) { [math]::Round((($adapSamples | Measure-Object CookedValue -Maximum).Maximum) / 1MB, 0) } else { 0 }
    $procSamples = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples
    $llamaPids = @(Get-Process -Name "llama-*" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
    $existingLlamaMiB = 0; $sumOtherMiB = 0
    foreach ($s in $procSamples) {
        $mib = $s.CookedValue / 1MB
        if ($mib -lt 40) { continue }
        if ($s.Path -match 'pid_(\d+)_') {
            if ($llamaPids -contains [int]$Matches[1]) { $existingLlamaMiB += $mib } else { $sumOtherMiB += $mib }
        }
    }
    $desktopUsedMiB = [math]::Max([math]::Max(0, [math]::Round($adapUsedMiB - $existingLlamaMiB, 0)), [math]::Round($sumOtherMiB, 0))
    $freeForLlamaMiB = [math]::Round($WddmBudgetMiB - $desktopUsedMiB, 0)
} catch {}

$SelectedProfile = $Profile
$AutoLoopNcMoe = -1
if ($Profile -eq "auto") {
    if ($ActiveLoop) {
        $extraMiB = if ($LoopPasses -ge 3) { 805 } else { 415 }
        if ($freeForLlamaMiB -ge (21600 + $extraMiB + 150)) { $SelectedProfile = "balanced" }
        elseif ($freeForLlamaMiB -ge (20350 + $extraMiB + 350)) { $SelectedProfile = "safe" }
        else { $SelectedProfile = "safe"; $AutoLoopNcMoe = 2 }
    } elseif ($freeForLlamaMiB -ge $Profiles["balanced"].MinFree) { $SelectedProfile = "balanced" }
    elseif ($freeForLlamaMiB -ge $Profiles["max"].MinFree) { $SelectedProfile = "max" }
    else { $SelectedProfile = "safe" }
}

$pCfg = $Profiles[$SelectedProfile]
$FinalCtx      = if ($CtxSize -gt 0)     { $CtxSize }     else { $pCfg.Ctx }
$FinalNp       = if ($Parallel -gt 0)    { $Parallel }    else { $pCfg.Np }
$FinalK        = if ($CacheTypeK)        { $CacheTypeK }  else { $pCfg.K }
$FinalV        = if ($CacheTypeV)        { $CacheTypeV }  else { $pCfg.V }
$FinalIdx      = if ($IdxType)           { $IdxType }     else { $pCfg.Idx }
$FinalKvHost   = if ($NoQsaKvHost)       { $false }       elseif ($QsaKvHost) { $true } else { [bool]$pCfg.KvHost }
$FinalMtp      = if ($MtpDraftMax -ge 0) { $MtpDraftMax } else { $pCfg.Mtp }
$FinalNcMoe    = if ($NcMoe -ge 0)       { $NcMoe }       elseif ($AutoLoopNcMoe -ge 0) { $AutoLoopNcMoe } else { $pCfg.NcMoe }
$FinalMoeCache = if ($MoeCacheMiB -ge 0) { $MoeCacheMiB } else { $pCfg.MoeCache }
$FinalBatch    = if ($BatchSize -gt 0)   { $BatchSize }   else { $pCfg.Batch }
if ($FinalNp -ge 2 -and $MtpDraftMax -lt 0 -and $FinalMtp -gt 0) {
    $FinalMtp = 0
}
$FinalCacheRam = if ($CacheRamMiB -gt 0) {
    $CacheRamMiB
} elseif ($FinalNcMoe -ge 12) {
    8192
} elseif ($ActivePle) {
    12288
} else {
    16384
}

if ($Dmtp -and $DFlash2) {
    throw "Cannot combine -Dmtp and -DFlash2. Pick one speculative drafter."
}
if ($Dmtp) {
    if (-not (Test-Path $DefaultDmtp)) { throw "D-MTP drafter not found at $DefaultDmtp. Convert it via: python scripts\convert_qwen4_dmtp_gguf.py" }
    $FinalMtp = 0
}
if ($DFlash2) {
    if (-not (Test-Path $DefaultDFlash2)) { throw "DFlash-2 drafter not found at $DefaultDFlash2" }
    $FinalMtp = 0
}

$env:DISABLE_VK_LAYER_VALVE_steam_overlay_1 = "1"
$env:DISABLE_VK_LAYER_VALVE_steam_fossilize_1 = "1"
$env:EOS_OVERLAY_DISABLE = "1"

$OtValue = if ($GpuTokenEmbd -or $Dmtp -or ($FinalMtp -eq 1)) { "per_layer_token_embd=CPU,^token_embd\.weight$=Vulkan0" } else { "per_layer_token_embd=CPU" }

$ArgsList = @(
    "-m", $ModelPath,
    "--alias", "qwen4-35b-a3b",
    "--host", $HostAddr,
    "--port", "$Port",
    "-ngl", "999",
    "-fit", "off",
    "-c", "$FinalCtx",
    "-b", "$FinalBatch",
    "-ub", "$UbatchSize",
    "-t", "$Threads",
    "-tb", "$Threads",
    "-fa", "on",
    "-ctk", $FinalK,
    "-ctv", $FinalV,
    "-lzm", "off",
    "--load-mode", "none",
    "-ot", $OtValue,
    "--kv-unified",
    "--cache-ram", "$FinalCacheRam",
    "--cache-idle-slots",
    "--jinja",
    "-np", "$FinalNp"
)

if ($ActivePle) { $ArgsList += @("--ple", $ActivePle) }
if ($FinalKvHost) { $ArgsList += @("--qsa-kv-host") }
if ($FinalIdx) { $ArgsList += @("--idx-type", $FinalIdx) }
if ($ActiveLoop) {
    $ArgsList += @("--qwen4-loop", $ActiveLoop)
    if ($LoopDecodeOnly) { $ArgsList += @("--qwen4-loop-decode-only") }
    if ($LoopCd -ne 0.0) {
        $ArgsList += @("--qwen4-loop-cd", "$LoopCd", "--qwen4-loop-cd-ref", $LoopCdRef)
    }
}
if ($FinalNcMoe -gt 0) {
    $ArgsList += @("-ncmoe", "$FinalNcMoe")
    if ($FinalMoeCache -gt 0) { $ArgsList += @("--moe-cache-mib", "$FinalMoeCache") }
}
if ($Dmtp) {
    $ArgsList += @("-md", $DefaultDmtp, "-ngld", "999", "--spec-type", "draft-dmtp", "--spec-draft-n-max", "$DmtpDraftMax", "--spec-draft-p-min", "0", "-ctkd", $FinalK, "-ctvd", $FinalV)
} elseif ($DFlash2) {
    $ArgsList += @("-md", $DefaultDFlash2, "-ngld", "999", "--spec-type", "draft-dflash2", "--spec-draft-n-max", "$DFlashDraftMax", "--spec-draft-p-min", "0")
} elseif ($FinalMtp -gt 0) {
    $dftK = if ($FinalMtp -gt 1) { "q4_0" } else { $FinalK }
    $dftV = if ($FinalMtp -gt 1) { "q4_0" } else { $FinalV }
    $ArgsList += @("--spec-type", "draft-mtp", "--spec-draft-n-max", "$FinalMtp", "--spec-draft-p-min", "0", "-ctkd", $dftK, "-ctvd", $dftV)
}
if ($NoThinking) {
    $ArgsList += @("--temp", "0.7", "--top-p", "0.80", "--top-k", "20", "--min-p", "0.0", "--presence-penalty", "1.5", "--repeat-penalty", "1.0")
} else {
    $ArgsList += @("--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0", "--presence-penalty", "0.0", "--repeat-penalty", "1.0")
    $FinalEffort = if ($ReasoningEffort) { $ReasoningEffort } elseif ($Swift) { "high" } else { "" }
    if ($FinalEffort) { $ArgsList += @("--reasoning-effort", $FinalEffort) }
}
if ($ExtraArgs) { $ArgsList += $ExtraArgs }

$PleLabel = if ($ActivePle) { "Q8_0 (DDR5)" } else { "IQ4_NL (DDR5)" }
$SpecLabel = if ($Dmtp) { "D-MTP(n=$DmtpDraftMax)" } elseif ($DFlash2) { "DFlash2-Q8(n=$DFlashDraftMax)" } elseif ($FinalMtp -gt 0) { "MTP-$FinalMtp" } else { "Off" }
$LoopLabel = if ($ActiveLoop) {
    $lExtra = @()
    if ($LoopVariant) { $lExtra += $LoopVariant }
    if ($LoopDecodeOnly) { $lExtra += "Prompt-Split" }
    if ($LoopCd -ne 0.0) { $lExtra += "CD=$LoopCd/$LoopCdRef" }
    if ($lExtra.Count -gt 0) { "ON(T=$LoopPasses,$($lExtra -join ','))" } else { "ON(T=$LoopPasses)" }
} else { "Off" }
Write-Host "Starting $ModelLabel at http://${HostAddr}:${Port}/v1" -ForegroundColor Cyan
$KvLocLabel = if ($FinalKvHost) { if ($FinalIdx) { "SysMem(idx=$FinalIdx)" } else { "SysMem" } } else { "VRAM" }
Write-Host "  Profile=$SelectedProfile | Ctx=$FinalCtx | np=$FinalNp | KV=$FinalK/$FinalV[$KvLocLabel] | Spec=$SpecLabel | Loop=$LoopLabel | ncmoe=$FinalNcMoe (cache=${FinalMoeCache}MiB) | b=$FinalBatch/$UbatchSize | PLE=$PleLabel | CacheRAM=${FinalCacheRam}MiB" -ForegroundColor DarkGray

if ($DryRun) {
    Write-Host "[DryRun] $ServerExe $($ArgsList -join ' ')" -ForegroundColor Yellow
    exit 0
}

& $ServerExe @ArgsList
