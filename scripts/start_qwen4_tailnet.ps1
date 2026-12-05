<#
.SYNOPSIS
Launch custom RDNA 3 (gfx1100) Vulkan llama-server bound strictly to this machine's Tailscale/Headscale IP,
with auto-selected (or forceable) VRAM profiles, live WDDM headroom pre-flight check, persistent .api-key.txt,
and automatic Q8_0 Engram PLE table (--ple) pickup when downloaded.

.PROFILES (-Profile)
  auto     : (Default) Inspects live WDDM free VRAM and picks max -> balanced -> safe automatically.
  max      : 200K ctx (204800), q4_0/q4_0 KV, MTP-2, -b 512 (~21.6 GiB server; needs <= 1.2 GiB desktop VRAM).
  balanced : 128K ctx (131072), q4_0/q4_0 KV, MTP-2, -b 512 (~21.0 GiB server; needs <= 1.75 GiB desktop VRAM).
  safe     : 128K ctx (131072), q4_0/q4_0 KV, MTP=0, -b 512 (~20.0 GiB server; zero spill with Discord + T3 + Helium).

.EXAMPLE
.\scripts\start_qwen4_tailnet.cmd
.\scripts\start_qwen4_tailnet.cmd -Profile balanced
.\scripts\start_qwen4_tailnet.cmd -Profile max
.\scripts\start_qwen4_tailnet.cmd -Profile safe -CtxSize 163840
.\scripts\start_qwen4_tailnet.cmd -DryRun
#>
param(
    [ValidateSet("auto", "max", "balanced", "safe")]
    [string]$Profile = "auto",
    [int]$Port = 8080,
    [int]$CtxSize = 0,
    [string]$CacheTypeK = "",
    [string]$CacheTypeV = "",
    [int]$MtpDraftMax = -1,
    [int]$BatchSize = 0,
    [int]$UbatchSize = 512,
    [int]$CacheRamMiB = 0,
    [string]$KeyFile = "",
    [string]$BindIp = "",
    [string]$PleFile = "",
    [switch]$NoQ8Ple,
    [switch]$NoThinking,
    [switch]$DryRun,
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"

$ProjRoot  = Split-Path -Parent $PSScriptRoot
$ServerExe = Join-Path $ProjRoot "llama.cpp\build\bin\llama-server.exe"
$ModelPath = Join-Path $ProjRoot "models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
$DefaultQ8Ple = Join-Path $ProjRoot "models\Qwen4-35B-A3B-GGUF\engram\Qwen4-35B-A3B-engram-Q8_0.gguf_file"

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

# 4. Sample live WDDM VRAM to auto-select profile & run pre-flight check
function Get-KvBytesPerToken([string]$t) {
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
$ModelCoreMiB  = [math]::Round((Get-Item $ModelPath).Length / 1MB, 0) - 450
if ($ModelCoreMiB -lt 10000) { $ModelCoreMiB = 19110 }

function Get-EstServerMiB([int]$ctx, [string]$ctk, [string]$ctv, [int]$mtp, [int]$batch) {
    $kvElemPerTok = 5120.0
    $kBpt = Get-KvBytesPerToken $ctk
    $vBpt = Get-KvBytesPerToken $ctv
    $kvMiB = (($ctx * $kvElemPerTok * ($kBpt + $vBpt)) / 1MB) + ($ctx * 2.7 / 1024.0)
    $mtpMiB = if ($mtp -gt 0) { 1050.0 + ($kvMiB * 0.10) } else { 0.0 }
    $computeMiB = if ($batch -le 512) { 350.0 } else { 650.0 }
    return [math]::Round($ModelCoreMiB + $kvMiB + $mtpMiB + $computeMiB, 0)
}

$Profiles = @{
    "max"      = @{ Ctx = 204800; K = "q4_0"; V = "q4_0"; Mtp = 2; Batch = 512; MinFree = 22450 }
    "balanced" = @{ Ctx = 131072; K = "q4_0"; V = "q4_0"; Mtp = 2; Batch = 512; MinFree = 21900 }
    "safe"     = @{ Ctx = 131072; K = "q4_0"; V = "q4_0"; Mtp = 0; Batch = 512; MinFree = 0     }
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
if ($Profile -eq "auto") {
    if (-not $vramChecked) {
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
$FinalCtx   = if ($CtxSize -gt 0)     { $CtxSize }     else { $pCfg.Ctx }
$FinalK     = if ($CacheTypeK)        { $CacheTypeK }  else { $pCfg.K }
$FinalV     = if ($CacheTypeV)        { $CacheTypeV }  else { $pCfg.V }
$FinalMtp   = if ($MtpDraftMax -ge 0) { $MtpDraftMax } else { $pCfg.Mtp }
$FinalBatch = if ($BatchSize -gt 0)   { $BatchSize }   else { $pCfg.Batch }
$FinalCacheRam = if ($CacheRamMiB -gt 0) { $CacheRamMiB } elseif ($ActivePle) { 12288 } else { 16384 }

$EstServerMiB = Get-EstServerMiB $FinalCtx $FinalK $FinalV $FinalMtp $FinalBatch

if ($vramChecked) {
    $headroomMiB = [math]::Round($freeForLlamaMiB - $EstServerMiB, 0)
    $profTag = if ($Profile -eq "auto") { "$SelectedProfile (auto-selected)" } else { "$SelectedProfile (forced)" }

    Write-Host ""
    Write-Host "VRAM Pre-Flight Check (RX 7900 XTX ~23.1 GiB WDDM usable)" -ForegroundColor Cyan
    Write-Host "  Profile             : $profTag" -ForegroundColor White
    Write-Host ("  Desktop VRAM in use : {0,6:N0} MiB ({1:N2} GiB)" -f $desktopUsedMiB, ($desktopUsedMiB / 1024.0))
    Write-Host ("  Available for llama : {0,6:N0} MiB ({1:N2} GiB)" -f $freeForLlamaMiB, ($freeForLlamaMiB / 1024.0))
    Write-Host ("  Estimated server    : {0,6:N0} MiB ({1:N2} GiB)  [Ctx={2}, KV={3}/{4}, MTP={5}, b={6}]" -f $EstServerMiB, ($EstServerMiB / 1024.0), $FinalCtx, $FinalK, $FinalV, $FinalMtp, $FinalBatch)

    if ($headroomMiB -lt 0) {
        Write-Host ("  WARNING: Projected OVER WDDM budget by ~{0:N0} MiB! Expect WDDM shared-RAM spill (~25-40 tok/s)." -f [math]::Abs($headroomMiB)) -ForegroundColor Red
        Write-Host "  Top desktop GPU VRAM consumers right now:" -ForegroundColor Yellow
        $otherHogs | Sort-Object MiB -Descending | Select-Object -First 6 | ForEach-Object {
            Write-Host ("    - {0,-22} {1,5:N0} MiB (PID {2})" -f $_.Name, $_.MiB, $_.PID) -ForegroundColor Yellow
        }
        if ($FinalMtp -gt 0) {
            Write-Host "  Tip: Try -Profile safe (MTP=0, saves ~1.1 GiB) or close heavy GPU apps." -ForegroundColor Yellow
        } else {
            Write-Host "  Tip: Close heavy GPU apps (game/browser) or pass -CtxSize 65536 to stay spill-free." -ForegroundColor Yellow
        }
    } elseif ($headroomMiB -lt 400) {
        Write-Host ("  CAUTION: Tight VRAM margin (~{0:N0} MiB free). Opening video/browser tabs (e.g. Helium) may trigger spill." -f $headroomMiB) -ForegroundColor Yellow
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
    "-c", "$FinalCtx",
    "-b", "$FinalBatch",
    "-ub", "$UbatchSize",
    "-fa", "on",
    "-ctk", $FinalK,
    "-ctv", $FinalV,
    "-lzm", "off",
    "-ot", "per_layer_token_embd=CPU",
    "--kv-unified",
    "--cache-ram", "$FinalCacheRam",
    "--cache-idle-slots",
    "--jinja",
    "-np", "1"
)

if ($ActivePle) {
    $ArgsList += @("--ple", $ActivePle)
}

if ($FinalMtp -gt 0) {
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
Write-Host "  Config       : Profile=$SelectedProfile | Ctx=$FinalCtx | KV=$FinalK/$FinalV | MTP=$FinalMtp | b=$FinalBatch/$UbatchSize | CacheRAM=${FinalCacheRam} MiB" -ForegroundColor DarkGray
Write-Host ""

if ($DryRun) {
    $safeArgs = for ($i = 0; $i -lt $ArgsList.Count; $i++) {
        if ($i -gt 0 -and $ArgsList[$i - 1] -eq "--api-key") { "<redacted-from-.api-key.txt>" } else { $ArgsList[$i] }
    }
    Write-Host "[DryRun] $ServerExe $($safeArgs -join ' ')" -ForegroundColor Yellow
    exit 0
}

& $ServerExe @ArgsList
