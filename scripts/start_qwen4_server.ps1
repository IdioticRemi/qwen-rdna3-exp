<#
.SYNOPSIS
Launch custom RDNA 3 (gfx1100) Vulkan llama-server on localhost with auto-selected (or forceable) VRAM profiles
and automatic Q8_0 Engram PLE table (--ple) pickup when downloaded.

.PROFILES (-Profile)
  auto     : (Default) Inspects live WDDM free VRAM and picks max -> balanced -> safe automatically.
  max      : 200K ctx (204800), q4_0/q4_0 KV, MTP-2, -b 512 (~21.6 GiB server).
  balanced : 128K ctx (131072), q4_0/q4_0 KV, MTP-2, -b 512 (~21.0 GiB server).
  safe     : 128K ctx (131072), q4_0/q4_0 KV, MTP=0, -b 512 (~20.0 GiB server).
#>
param(
    [ValidateSet("auto", "max", "balanced", "safe")]
    [string]$Profile = "auto",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8080,
    [int]$CtxSize = 0,
    [string]$CacheTypeK = "",
    [string]$CacheTypeV = "",
    [int]$MtpDraftMax = -1,
    [int]$BatchSize = 0,
    [int]$UbatchSize = 512,
    [int]$CacheRamMiB = 0,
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

$ActivePle = ""
if ($PleFile) {
    $ActivePle = $PleFile
} elseif (-not $NoQ8Ple -and (Test-Path $DefaultQ8Ple) -and -not (Test-Path "$DefaultQ8Ple.aria2")) {
    $ActivePle = $DefaultQ8Ple
}

$WddmBudgetMiB = 23600.0
$Profiles = @{
    "max"      = @{ Ctx = 204800; K = "q4_0"; V = "q4_0"; Mtp = 2; Batch = 512; MinFree = 22450 }
    "balanced" = @{ Ctx = 131072; K = "q4_0"; V = "q4_0"; Mtp = 2; Batch = 512; MinFree = 21900 }
    "safe"     = @{ Ctx = 131072; K = "q4_0"; V = "q4_0"; Mtp = 0; Batch = 512; MinFree = 0     }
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
if ($Profile -eq "auto") {
    if ($freeForLlamaMiB -ge $Profiles["max"].MinFree) { $SelectedProfile = "max" }
    elseif ($freeForLlamaMiB -ge $Profiles["balanced"].MinFree) { $SelectedProfile = "balanced" }
    else { $SelectedProfile = "safe" }
}

$pCfg = $Profiles[$SelectedProfile]
$FinalCtx   = if ($CtxSize -gt 0)     { $CtxSize }     else { $pCfg.Ctx }
$FinalK     = if ($CacheTypeK)        { $CacheTypeK }  else { $pCfg.K }
$FinalV     = if ($CacheTypeV)        { $CacheTypeV }  else { $pCfg.V }
$FinalMtp   = if ($MtpDraftMax -ge 0) { $MtpDraftMax } else { $pCfg.Mtp }
$FinalBatch = if ($BatchSize -gt 0)   { $BatchSize }   else { $pCfg.Batch }
$FinalCacheRam = if ($CacheRamMiB -gt 0) { $CacheRamMiB } elseif ($ActivePle) { 12288 } else { 16384 }

$env:DISABLE_VK_LAYER_VALVE_steam_overlay_1 = "1"
$env:DISABLE_VK_LAYER_VALVE_steam_fossilize_1 = "1"
$env:EOS_OVERLAY_DISABLE = "1"

$ArgsList = @(
    "-m", $ModelPath,
    "--alias", "qwen4-35b-a3b",
    "--host", $HostAddr,
    "--port", "$Port",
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

if ($ActivePle) { $ArgsList += @("--ple", $ActivePle) }
if ($FinalMtp -gt 0) {
    $ArgsList += @("--spec-type", "draft-mtp", "--spec-draft-n-max", "$FinalMtp", "-ctkd", $FinalK, "-ctvd", $FinalV)
}
if ($NoThinking) {
    $ArgsList += @("--temp", "0.7", "--top-p", "0.80", "--top-k", "20", "--min-p", "0.0", "--presence-penalty", "1.5", "--repeat-penalty", "1.0")
} else {
    $ArgsList += @("--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.0", "--presence-penalty", "0.0", "--repeat-penalty", "1.0")
}
if ($ExtraArgs) { $ArgsList += $ExtraArgs }

$PleLabel = if ($ActivePle) { "Q8_0 (DDR5)" } else { "IQ4_NL (DDR5)" }
Write-Host "Starting Qwen4-35B-A3B (RDNA 3 Vulkan) at http://${HostAddr}:${Port}/v1" -ForegroundColor Cyan
Write-Host "  Profile=$SelectedProfile | Ctx=$FinalCtx | KV=$FinalK/$FinalV | MTP=$FinalMtp | b=$FinalBatch/$UbatchSize | PLE=$PleLabel | CacheRAM=${FinalCacheRam} MiB" -ForegroundColor DarkGray

if ($DryRun) {
    Write-Host "[DryRun] $ServerExe $($ArgsList -join ' ')" -ForegroundColor Yellow
    exit 0
}

& $ServerExe @ArgsList
