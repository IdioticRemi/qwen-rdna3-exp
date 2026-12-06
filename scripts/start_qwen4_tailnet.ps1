<#
.SYNOPSIS
Launch custom RDNA 3 (gfx1100) Vulkan llama-server bound strictly to this machine's Tailscale/Headscale IP,
with auto-selected (or forceable) 128K–1M VRAM profiles, live WDDM headroom pre-flight check, persistent
.api-key.txt, --load-mode none, and automatic Q8_0 Engram PLE table (--ple) pickup.

.PROFILES (-Profile)
  auto        : (Default) Inspects live WDDM free VRAM and picks max -> balanced -> safe automatically.
  safe        : 128K ctx (131072), q4_0/q4_0 KV, MTP=0, ncmoe=0, np=1 (~19.7 GiB; ~3.4 GiB desktop headroom).
  balanced    : 128K ctx (131072), q4_0/q4_0 KV, MTP-2, ncmoe=0, np=1 (~20.5 GiB; ~144-164 tok/s coding).
  max|256k    : 256K ctx (262144), q4_0/q4_0 KV, MTP=0, ncmoe=0, np=1 (~20.9 GiB; 100% GPU, ~2,780 pp / ~115-131 tg).
  256k-q8     : 256K ctx (262144), q8_0/q8_0 KV, ncmoe=8 + 1024 MiB MoE cache, np=1 (~20.1 GiB; zero KV quant loss).
  512k        : 512K ctx (524288), q4_0/q4_0 KV, ncmoe=8 + 1536 MiB MoE cache, np=1 (~20.9 GiB; ~1,649 pp / ~83-96 tg).
  1m          : 1M ctx  (1048576), q4_0/q4_0 KV, ncmoe=17 + 2048 MiB MoE cache, np=1 (~21.6 GiB; ~1,381 pp / ~68-77 tg).
  agents      : 256K unified KV, np=4, MTP=0, ncmoe=6 + 1024 MiB cache, b=512 (~20.6 GiB; 4 parallel agents, low jitter).
  agents-512k : 512K unified KV, np=4, MTP=0, ncmoe=11 + 1536 MiB cache, b=512 (~21.0 GiB; ~128K avg/agent, anti-overflow).

.EXAMPLE
.\scripts\start_qwen4_tailnet.cmd
.\scripts\start_qwen4_tailnet.cmd -Profile balanced
.\scripts\start_qwen4_tailnet.cmd -Profile 256k -Parallel 2
.\scripts\start_qwen4_tailnet.cmd -Profile agents
.\scripts\start_qwen4_tailnet.cmd -Profile agents-512k
.\scripts\start_qwen4_tailnet.cmd -Profile 256k-q8
.\scripts\start_qwen4_tailnet.cmd -Profile 512k
.\scripts\start_qwen4_tailnet.cmd -Profile 1m
.\scripts\start_qwen4_tailnet.cmd -Loop
.\scripts\start_qwen4_tailnet_loop.cmd -LoopDepth 2
.\scripts\start_qwen4_tailnet_loop.cmd -LoopCd 0.15
.\scripts\start_qwen4_tailnet.cmd -DryRun
#>
param(
    [ValidateSet("auto", "safe", "balanced", "max", "256k", "256k-q8", "512k", "1m", "agents", "agents-512k")]
    [string]$Profile = "auto",
    [int]$Port = 8080,
    [int]$CtxSize = 0,
    [int]$Parallel = 0,
    [string]$CacheTypeK = "",
    [string]$CacheTypeV = "",
    [int]$MtpDraftMax = -1,
    [int]$NcMoe = -1,
    [int]$MoeCacheMiB = -1,
    [int]$BatchSize = 0,
    [int]$UbatchSize = 512,
    [int]$Threads = 8,
    [int]$CacheRamMiB = 0,
    [string]$KeyFile = "",
    [string]$BindIp = "",
    [string]$PleFile = "",
    [switch]$Loop,
    [ValidateSet(2, 3)]
    [int]$LoopDepth = 3,
    [string]$LoopFile = "",
    [double]$LoopCd = 0.0,
    [ValidateSet("first", "prev")]
    [string]$LoopCdRef = "first",
    [switch]$DFlash2,
    [int]$DFlashDraftMax = 3,
    [switch]$NoQ8Ple,
    [switch]$NoThinking,
    [switch]$DryRun,
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"

$ProjRoot  = Split-Path -Parent $PSScriptRoot
$ServerExe = Join-Path $ProjRoot "llama.cpp\build\bin\llama-server.exe"
$ModelPath = Join-Path $ProjRoot "models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
$DefaultQ8Ple   = Join-Path $ProjRoot "models\Qwen4-35B-A3B-GGUF\engram\Qwen4-35B-A3B-engram-Q8_0.gguf_file"
$DefaultDFlash2 = Join-Path $ProjRoot "models\Qwen4-35B-A3B-GGUF\dflash2\dflash2-Qwen4-35B-A3B-Q8_0.gguf"
$DefaultLoopDir = Join-Path $ProjRoot "models\Qwen4-35B-A3B-GGUF\loop"

if (-not (Test-Path $ServerExe)) { throw "llama-server.exe not found at $ServerExe" }
if (-not (Test-Path $ModelPath)) { throw "Model not found at $ModelPath" }

# 1. Resolve Tailscale CLI, IPv4, and MagicDNS hostname
$TsCmd = Get-Command tailscale -ErrorAction SilentlyContinue
$TsExe = if ($TsCmd) { $TsCmd.Source } elseif (Test-Path "C:\Program Files\Tailscale\tailscale.exe") { "C:\Program Files\Tailscale\tailscale.exe" } else { $null }

$TailnetIp = $BindIp.Trim()
$MagicDns  = $null

if ($TsExe) {
    if (-not $TailnetIp) {
        $ipOut = (& $TsExe ip -4 2>$null | Select-Object -First 1)
        if ($ipOut) { $TailnetIp = $ipOut.Trim() }
    }
    try {
        $st = (& $TsExe status --json 2>$null) | ConvertFrom-Json
        if ($st.Self.DNSName) {
            $MagicDns = $st.Self.DNSName.TrimEnd('.')
        }
    } catch {}
}

if (-not $TailnetIp) {
    $cgnat = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object {
        $oct = $_.IPAddress.Split('.')
        $oct.Length -eq 4 -and [int]$oct[0] -eq 100 -and [int]$oct[1] -ge 64 -and [int]$oct[1] -le 127
    } | Select-Object -First 1
    if ($cgnat) { $TailnetIp = $cgnat.IPAddress }
}

if (-not $TailnetIp) {
    throw "Could not detect a Tailscale IPv4 address (is Tailscale running?). Pass -BindIp <100.x.y.z> to override."
}

# 2. Load or generate persistent API key in .api-key.txt
if (-not $KeyFile) {
    $KeyFile = Join-Path $ProjRoot ".api-key.txt"
}

$ApiKey = ""
if (Test-Path $KeyFile) {
    $ApiKey = (Get-Content -Path $KeyFile -Raw -ErrorAction SilentlyContinue)
    if ($ApiKey) { $ApiKey = $ApiKey.Trim() }
}

if (-not $ApiKey) {
    $bytes = New-Object byte[] 24
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    $rng.GetBytes($bytes)
    $rng.Dispose()
    $hex = -join ($bytes | ForEach-Object { $_.ToString("x2") })
    $ApiKey = "sk-qwen4-$hex"
    [System.IO.File]::WriteAllText($KeyFile, $ApiKey, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "Generated new persistent API key -> $KeyFile" -ForegroundColor Green
} else {
    Write-Host "Loaded persistent API key from $KeyFile" -ForegroundColor DarkGray
}

# 3. Auto-detect completed Q8_0 Engram PLE table (14x lower RMSE, 0 extra VRAM)
$ActivePle = ""
if ($PleFile) {
    if (-not (Test-Path $PleFile)) { throw "Specified -PleFile not found: $PleFile" }
    $ActivePle = $PleFile
} elseif (-not $NoQ8Ple -and (Test-Path $DefaultQ8Ple) -and -not (Test-Path "$DefaultQ8Ple.aria2")) {
    $ActivePle = $DefaultQ8Ple
}

# 3b. Resolve optional Looped-Qwen4 v4 sidecar (-Loop / -LoopFile)
$ActiveLoop = ""
$LoopPasses = 1
if ($LoopFile) {
    if (-not (Test-Path $LoopFile)) { throw "Specified -LoopFile not found: $LoopFile" }
    $ActiveLoop = $LoopFile
    $LoopPasses = $LoopDepth
} elseif ($Loop) {
    $candLoop = Join-Path $DefaultLoopDir ("qwen4-35b-a3b-loop-t{0}.gguf" -f $LoopDepth)
    if (-not (Test-Path $candLoop)) {
        throw "Looped-Qwen4 T=$LoopDepth sidecar not found at $candLoop. Convert it via: python scripts\convert_qwen4_loop_gguf.py"
    }
    $ActiveLoop = $candLoop
    $LoopPasses = $LoopDepth
}

# 4. Calibrated VRAM estimator (RX 7900 XTX, Patches 0001-0009 incl. TOP_K_CELLS + MoE cache + Looped-Qwen4)
function Get-KvBytesPerElem([string]$t) {
    switch ($t.ToLower()) {
        "q4_0" { return 0.5625 }
        "q4_1" { return 0.625  }
        "q5_0" { return 0.6875 }
        "q8_0" { return 1.0625 }
        "f16"  { return 2.0    }
        default { return 1.0625 }
    }
}

$WddmBudgetMiB = 23600.0
$ModelCoreMiB  = 18656.0  # Measured Vulkan0 model buffer size for UD-IQ4_XS (ncmoe=0)
$ExpertLayerMiB = 416.0   # 136 + 136 (IQ4_XS gate/up) + 144 (Q4_K down)

function Get-EstServerMiB([int]$ctx, [string]$ctk, [string]$ctv, [int]$mtp, [int]$ncmoe, [int]$moeCache, [int]$ub, [bool]$useDf2, [int]$loopT = 1, [int]$np = 1) {
    # 10 physical QSA layers (+4 virtual QSA layers per extra loop pass) x 2 KV heads x 256 head_dim
    # Indexer cache: 10 physical (+4/extra pass) QSA layers x 256 elems/tok at ctk type
    $kBpe = Get-KvBytesPerElem $ctk
    $vBpe = Get-KvBytesPerElem $ctv
    $extraPasses = [math]::Max(0, $loopT - 1)
    $extraSlots  = [math]::Max(0, $np - 1)
    $kvLayerMult = 1.0 + (0.4 * $extraPasses)
    $kvBaseMiB = ($ctx * (5120.0 * ($kBpe + $vBpe) + 2560.0 * $kBpe)) / 1MB
    $kvMiB = $kvBaseMiB * $kvLayerMult
    # Measured llama-server recurrent GDN checkpoint overhead: ~450 MiB per extra -np slot at T=1 (~800 MiB at T=3)
    $rsMiB = 75.0 + (24.0 * $extraPasses) + ($extraSlots * (450.0 + 175.0 * $extraPasses))
    $loopWeightsMiB = if ($extraPasses -gt 0) { 24.0 } else { 0.0 }
    # Post-TOP_K_CELLS compute buffer (~350 MiB at 128K, ~575 at 256K, ~600 at 512K, ~983 at 1M for ub=512)
    $computeMiB = 260.0 + ($ctx * ($ub / 512.0) * 0.72 / 1024.0)
    $weightsMiB = $ModelCoreMiB - ($ncmoe * $ExpertLayerMiB) + $moeCache + $loopWeightsMiB
    $specMiB = if ($useDf2) { 940.0 } elseif ($mtp -gt 0) { 880.0 + ($kvBaseMiB * 0.10) } else { 0.0 }
    return [math]::Round($weightsMiB + $kvMiB + $rsMiB + $computeMiB + $specMiB + 220.0, 0)
}

$Profiles = @{
    "safe"        = @{ Ctx = 131072;  K = "q4_0"; V = "q4_0"; Mtp = 0; NcMoe = 0;  MoeCache = 0;    Batch = 512;  Np = 1; MinFree = 0     }
    "balanced"    = @{ Ctx = 131072;  K = "q4_0"; V = "q4_0"; Mtp = 2; NcMoe = 0;  MoeCache = 0;    Batch = 512;  Np = 1; MinFree = 21600 }
    "max"         = @{ Ctx = 262144;  K = "q4_0"; V = "q4_0"; Mtp = 0; NcMoe = 0;  MoeCache = 0;    Batch = 512;  Np = 1; MinFree = 22300 }
    "256k"        = @{ Ctx = 262144;  K = "q4_0"; V = "q4_0"; Mtp = 0; NcMoe = 0;  MoeCache = 0;    Batch = 512;  Np = 1; MinFree = 22300 }
    "256k-q8"     = @{ Ctx = 262144;  K = "q8_0"; V = "q8_0"; Mtp = 0; NcMoe = 8;  MoeCache = 1024; Batch = 2048; Np = 1; MinFree = 21400 }
    "512k"        = @{ Ctx = 524288;  K = "q4_0"; V = "q4_0"; Mtp = 0; NcMoe = 8;  MoeCache = 1536; Batch = 2048; Np = 1; MinFree = 22000 }
    "1m"          = @{ Ctx = 1048576; K = "q4_0"; V = "q4_0"; Mtp = 0; NcMoe = 17; MoeCache = 2048; Batch = 2048; Np = 1; MinFree = 22600 }
    "agents"      = @{ Ctx = 262144;  K = "q4_0"; V = "q4_0"; Mtp = 0; NcMoe = 6;  MoeCache = 1024; Batch = 512;  Np = 4; MinFree = 21600 }
    "agents-512k" = @{ Ctx = 524288;  K = "q4_0"; V = "q4_0"; Mtp = 0; NcMoe = 11; MoeCache = 1536; Batch = 512;  Np = 4; MinFree = 22000 }
}

$vramChecked = $false
$desktopUsedMiB = 0
$freeForLlamaMiB = 21000
$existingLlamaMiB = 0
$otherHogs = @()

try {
    $adapSamples = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples
    $adapUsedMiB = if ($adapSamples) { [math]::Round((($adapSamples | Measure-Object CookedValue -Maximum).Maximum) / 1MB, 0) } else { 0 }

    $procSamples = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples
    $llamaPids = @(Get-Process -Name "llama-*" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
    foreach ($s in $procSamples) {
        $mib = $s.CookedValue / 1MB
        if ($mib -lt 40) { continue }
        if ($s.Path -match 'pid_(\d+)_') {
            $procId = [int]$Matches[1]
            if ($llamaPids -contains $procId) {
                $existingLlamaMiB += $mib
            } else {
                $pObj = Get-Process -Id $procId -ErrorAction SilentlyContinue
                $pName = if ($pObj) { $pObj.ProcessName } else { "pid_$procId" }
                $otherHogs += [pscustomobject]@{ Name = $pName; PID = $procId; MiB = [math]::Round($mib, 0) }
            }
        }
    }

    $sumOtherMiB = ($otherHogs | Measure-Object -Property MiB -Sum).Sum
    if (-not $sumOtherMiB) { $sumOtherMiB = 0 }
    $desktopUsedMiB = [math]::Max([math]::Max(0, [math]::Round($adapUsedMiB - $existingLlamaMiB, 0)), [math]::Round($sumOtherMiB, 0))
    $freeForLlamaMiB = [math]::Round($WddmBudgetMiB - $desktopUsedMiB, 0)
    $vramChecked = $true
} catch {
    Write-Host "  (VRAM counter query unavailable; falling back to 'safe' profile if auto: $_)" -ForegroundColor DarkGray
}

# Pick profile (auto or forced)
$SelectedProfile = $Profile
$AutoLoopNcMoe = -1
if ($Profile -eq "auto") {
    if ($ActiveLoop) {
        $estBalLoop  = Get-EstServerMiB 131072 "q4_0" "q4_0" 2 0 0 $UbatchSize ([bool]$DFlash2) $LoopPasses
        $estSafeLoop = Get-EstServerMiB 131072 "q4_0" "q4_0" 0 0 0 $UbatchSize ([bool]$DFlash2) $LoopPasses
        if (-not $vramChecked) {
            $SelectedProfile = "safe"
        } elseif ($freeForLlamaMiB -ge ($estBalLoop + 400)) {
            $SelectedProfile = "balanced"
        } elseif ($freeForLlamaMiB -ge ($estSafeLoop + 350)) {
            $SelectedProfile = "safe"
        } else {
            $SelectedProfile = "safe"
            $AutoLoopNcMoe = 2
        }
    } elseif (-not $vramChecked) {
        $SelectedProfile = "safe"
    } elseif ($freeForLlamaMiB -ge $Profiles["max"].MinFree) {
        $SelectedProfile = "max"
    } elseif ($freeForLlamaMiB -ge $Profiles["balanced"].MinFree) {
        $SelectedProfile = "balanced"
    } else {
        $SelectedProfile = "safe"
    }
}

$pCfg = $Profiles[$SelectedProfile]
$FinalCtx      = if ($CtxSize -gt 0)     { $CtxSize }     else { $pCfg.Ctx }
$FinalNp       = if ($Parallel -gt 0)    { $Parallel }    else { $pCfg.Np }
$FinalK        = if ($CacheTypeK)        { $CacheTypeK }  else { $pCfg.K }
$FinalV        = if ($CacheTypeV)        { $CacheTypeV }  else { $pCfg.V }
$FinalMtp      = if ($MtpDraftMax -ge 0) { $MtpDraftMax } else { $pCfg.Mtp }
$FinalNcMoe    = if ($NcMoe -ge 0)       { $NcMoe }       elseif ($AutoLoopNcMoe -ge 0) { $AutoLoopNcMoe } else { $pCfg.NcMoe }
$FinalMoeCache = if ($MoeCacheMiB -ge 0) { $MoeCacheMiB } else { $pCfg.MoeCache }
$FinalBatch    = if ($BatchSize -gt 0)   { $BatchSize }   else { $pCfg.Batch }
if ($FinalNp -ge 2 -and $MtpDraftMax -lt 0 -and $FinalMtp -gt 0) {
    # Measured: plain T=1 beats MTP-2 at >=2 concurrent streams (211 vs 193 tok/s) with zero draft jitter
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

if ($DFlash2) {
    if (-not (Test-Path $DefaultDFlash2)) { throw "DFlash-2 drafter not found at $DefaultDFlash2" }
    $FinalMtp = 0
}

$EstServerMiB = Get-EstServerMiB $FinalCtx $FinalK $FinalV $FinalMtp $FinalNcMoe $FinalMoeCache $UbatchSize ([bool]$DFlash2) $LoopPasses $FinalNp

if ($vramChecked) {
    $headroomMiB = [math]::Round($freeForLlamaMiB - $EstServerMiB, 0)
    $profTag = if ($Profile -eq "auto") { "$SelectedProfile (auto-selected)" } else { "$SelectedProfile (forced)" }

    Write-Host ""
    Write-Host "VRAM Pre-Flight Check (RX 7900 XTX ~23.1 GiB WDDM usable)" -ForegroundColor Cyan
    Write-Host "  Profile             : $profTag" -ForegroundColor White
    Write-Host ("  Desktop VRAM in use : {0,6:N0} MiB ({1:N2} GiB)" -f $desktopUsedMiB, ($desktopUsedMiB / 1024.0))
    Write-Host ("  Available for llama : {0,6:N0} MiB ({1:N2} GiB)" -f $freeForLlamaMiB, ($freeForLlamaMiB / 1024.0))
    $loopTag = if ($ActiveLoop) { "T=$LoopPasses" } else { "Off" }
    Write-Host ("  Estimated server    : {0,6:N0} MiB ({1:N2} GiB)  [Ctx={2}, np={3}, KV={4}/{5}, MTP={6}, Loop={7}, ncmoe={8}, cache={9}]" -f $EstServerMiB, ($EstServerMiB / 1024.0), $FinalCtx, $FinalNp, $FinalK, $FinalV, $FinalMtp, $loopTag, $FinalNcMoe, $FinalMoeCache)

    if ($headroomMiB -lt 0) {
        Write-Host ("  WARNING: Projected OVER WDDM budget by ~{0:N0} MiB! Expect WDDM shared-RAM spill (~25-40 tok/s)." -f [math]::Abs($headroomMiB)) -ForegroundColor Red
        Write-Host "  Top desktop GPU VRAM consumers right now:" -ForegroundColor Yellow
        $otherHogs | Sort-Object MiB -Descending | Select-Object -First 6 | ForEach-Object {
            Write-Host ("    - {0,-22} {1,5:N0} MiB (PID {2})" -f $_.Name, $_.MiB, $_.PID) -ForegroundColor Yellow
        }
        Write-Host "  Tip: Try -Profile safe (128K), -Profile 256k-q8 (~20.1 GiB), or close heavy GPU apps." -ForegroundColor Yellow
    } elseif ($headroomMiB -lt 400) {
        Write-Host ("  CAUTION: Tight VRAM margin (~{0:N0} MiB free). Opening video/browser tabs may trigger spill." -f $headroomMiB) -ForegroundColor Yellow
    } else {
        Write-Host ("  OK: ~{0:N0} MiB ({1:N2} GiB) safety margin below WDDM spill ceiling." -f $headroomMiB, ($headroomMiB / 1024.0)) -ForegroundColor Green
    }

    if ($existingLlamaMiB -gt 500 -and -not $DryRun) {
        Write-Host ("  WARNING: Another llama-* process is already using {0:N0} MiB VRAM! Stop it before starting a new instance." -f $existingLlamaMiB) -ForegroundColor Red
    }
}

# 5. Disable Steam / EOS Vulkan overlay layers to avoid WDDM submission overhead
$env:DISABLE_VK_LAYER_VALVE_steam_overlay_1 = "1"
$env:DISABLE_VK_LAYER_VALVE_steam_fossilize_1 = "1"
$env:EOS_OVERLAY_DISABLE = "1"

$ArgsList = @(
    "-m", $ModelPath,
    "--alias", "qwen4-35b-a3b",
    "--host", $TailnetIp,
    "--port", "$Port",
    "--api-key", $ApiKey,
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
    "-ot", "per_layer_token_embd=CPU",
    "--kv-unified",
    "--cache-ram", "$FinalCacheRam",
    "--cache-idle-slots",
    "--jinja",
    "-np", "$FinalNp"
)

if ($ActivePle) {
    $ArgsList += @("--ple", $ActivePle)
}

if ($ActiveLoop) {
    $ArgsList += @("--qwen4-loop", $ActiveLoop)
    if ($LoopCd -ne 0.0) {
        $ArgsList += @("--qwen4-loop-cd", "$LoopCd", "--qwen4-loop-cd-ref", $LoopCdRef)
    }
}

if ($FinalNcMoe -gt 0) {
    $ArgsList += @("-ncmoe", "$FinalNcMoe")
    if ($FinalMoeCache -gt 0) {
        $ArgsList += @("--moe-cache-mib", "$FinalMoeCache")
    }
}

if ($DFlash2) {
    $ArgsList += @(
        "-md", $DefaultDFlash2,
        "-ngld", "999",
        "--spec-type", "draft-dflash2",
        "--spec-draft-n-max", "$DFlashDraftMax",
        "--spec-draft-p-min", "0"
    )
} elseif ($FinalMtp -gt 0) {
    $ArgsList += @(
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "$FinalMtp",
        "-ctkd", $FinalK,
        "-ctvd", $FinalV
    )
}

if ($NoThinking) {
    $ArgsList += @("--temp", "0.7", "--top-p", "0.80", "--top-k", "20", "--min-p", "0.0", "--presence-penalty", "1.5", "--repeat-penalty", "1.0")
} else {
    $ArgsList += @("--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0", "--presence-penalty", "0.0", "--repeat-penalty", "1.0")
}

if ($ExtraArgs) {
    $ArgsList += $ExtraArgs
}

$PleLabel = if ($ActivePle) { "Q8_0 (0.0053 RMSE, DDR5)" } else { "IQ4_NL bundled (DDR5)" }
$SpecLabel = if ($DFlash2) { "DFlash2-Q8(n=$DFlashDraftMax)" } elseif ($FinalMtp -gt 0) { "MTP-$FinalMtp" } else { "Off" }
$LoopLabel = if ($ActiveLoop) {
    if ($LoopCd -ne 0.0) { "ON (T=$LoopPasses, LoopCD=$LoopCd/$LoopCdRef)" } else { "ON (T=$LoopPasses)" }
} else { "Off (T=1)" }

Write-Host ""
Write-Host "Qwen4-35B-A3B (UD-IQ4_XS, custom RDNA 3 Vulkan) — Tailnet Server" -ForegroundColor Cyan
Write-Host "  Bind Address : ${TailnetIp}:${Port} (tailnet-only)"
if ($MagicDns) {
    Write-Host "  OpenAI Base  : http://${MagicDns}:${Port}/v1" -ForegroundColor Green
    Write-Host "  Anthropic    : http://${MagicDns}:${Port}" -ForegroundColor Green
}
Write-Host "  Direct IP    : http://${TailnetIp}:${Port}/v1"
Write-Host "  Model Alias  : qwen4-35b-a3b"
Write-Host "  API Key File : $KeyFile"
Write-Host "  PLE Table    : $PleLabel"
Write-Host "  Recurrence   : $LoopLabel"
Write-Host "  Config       : Profile=$SelectedProfile | Ctx=$FinalCtx | np=$FinalNp | KV=$FinalK/$FinalV | Spec=$SpecLabel | ncmoe=$FinalNcMoe (cache=${FinalMoeCache}MiB) | b=$FinalBatch/$UbatchSize | CacheRAM=${FinalCacheRam}MiB" -ForegroundColor DarkGray
Write-Host ""

if ($DryRun) {
    $safeArgs = for ($i = 0; $i -lt $ArgsList.Count; $i++) {
        if ($i -gt 0 -and $ArgsList[$i - 1] -eq "--api-key") { "<redacted-from-.api-key.txt>" } else { $ArgsList[$i] }
    }
    Write-Host "[DryRun] $ServerExe $($safeArgs -join ' ')" -ForegroundColor Yellow
    exit 0
}

& $ServerExe @ArgsList
