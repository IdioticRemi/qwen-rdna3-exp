<#
.SYNOPSIS
Launch custom RDNA 3 (gfx1100) Vulkan llama-server bound strictly to this machine's Tailscale/Headscale IP,
with a persistent auto-generated API key (.api-key.txt) and a live WDDM VRAM headroom pre-flight check.

.EXAMPLE
.\scripts\start_qwen4_tailnet.cmd
.\scripts\start_qwen4_tailnet.cmd -CtxSize 131072 -MtpDraftMax 0
.\scripts\start_qwen4_tailnet.cmd -CtxSize 131072 -MtpDraftMax 2
.\scripts\start_qwen4_tailnet.cmd -DryRun
#>
param(
    [int]$Port = 8080,
    [int]$CtxSize = 131072,
    [string]$CacheTypeK = "q4_0",
    [string]$CacheTypeV = "q4_0",
    [int]$MtpDraftMax = 0,
    [int]$BatchSize = 512,
    [int]$UbatchSize = 512,
    [int]$CacheRamMiB = 16384,
    [string]$KeyFile = "",
    [string]$BindIp = "",
    [switch]$NoThinking,
    [switch]$DryRun,
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"

$ProjRoot  = Split-Path -Parent $PSScriptRoot
$ServerExe = Join-Path $ProjRoot "llama.cpp\build\bin\llama-server.exe"
$ModelPath = Join-Path $ProjRoot "models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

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

# Fallback: inspect Windows interfaces for CGNAT 100.64.0.0/10 Tailscale address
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

# 3. Live WDDM VRAM Pre-Flight Check (detect spill risk before launch)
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

$WddmBudgetMiB = 23600.0   # RX 7900 XTX usable Windows WDDM dedicated budget (~23.19 GiB)
$ModelCoreMiB  = [math]::Round((Get-Item $ModelPath).Length / 1MB, 0) - 450 # core minus CPU tok_embd
if ($ModelCoreMiB -lt 10000) { $ModelCoreMiB = 19110 }

# 10 QSA layers x 2 KV heads x 256 head_dim = 5,120 elements/tok per K or V, plus q8_0 indexer cache (~2.7 MiB/1K)
$kvElemPerTok = 5120.0
$kBpt = Get-KvBytesPerToken $CacheTypeK
$vBpt = Get-KvBytesPerToken $CacheTypeV
$kvMiB = (($CtxSize * $kvElemPerTok * ($kBpt + $vBpt)) / 1MB) + ($CtxSize * 2.7 / 1024.0)
$mtpMiB = if ($MtpDraftMax -gt 0) { 1050.0 + ($kvMiB * 0.10) } else { 0.0 }
$computeMiB = if ($BatchSize -le 512) { 350.0 } else { 650.0 }
$EstServerMiB = [math]::Round($ModelCoreMiB + $kvMiB + $mtpMiB + $computeMiB, 0)

try {
    $adapSamples = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples
    $adapUsedMiB = if ($adapSamples) { [math]::Round((($adapSamples | Measure-Object CookedValue -Maximum).Maximum) / 1MB, 0) } else { 0 }

    # Subtract any already-running llama-server if doing -DryRun while one is live
    $procSamples = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples
    $llamaPids = @(Get-Process -Name "llama-*" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
    $existingLlamaMiB = 0.0
    $otherHogs = @()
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
    $headroomMiB = [math]::Round($freeForLlamaMiB - $EstServerMiB, 0)

    Write-Host ""
    Write-Host "VRAM Pre-Flight Check (RX 7900 XTX ~23.1 GiB WDDM usable)" -ForegroundColor Cyan
    Write-Host ("  Desktop VRAM in use : {0,6:N0} MiB ({1:N2} GiB)" -f $desktopUsedMiB, ($desktopUsedMiB / 1024.0))
    Write-Host ("  Available for llama : {0,6:N0} MiB ({1:N2} GiB)" -f $freeForLlamaMiB, ($freeForLlamaMiB / 1024.0))
    Write-Host ("  Estimated server    : {0,6:N0} MiB ({1:N2} GiB)  [Ctx={2}, KV={3}/{4}, MTP={5}, b={6}]" -f $EstServerMiB, ($EstServerMiB / 1024.0), $CtxSize, $CacheTypeK, $CacheTypeV, $MtpDraftMax, $BatchSize)

    if ($headroomMiB -lt 0) {
        Write-Host ("  WARNING: Projected OVER WDDM budget by ~{0:N0} MiB! Expect WDDM shared-RAM spill (~25-40 tok/s)." -f [math]::Abs($headroomMiB)) -ForegroundColor Red
        Write-Host "  Top desktop GPU VRAM consumers right now:" -ForegroundColor Yellow
        $otherHogs | Sort-Object MiB -Descending | Select-Object -First 6 | ForEach-Object {
            Write-Host ("    - {0,-22} {1,5:N0} MiB (PID {2})" -f $_.Name, $_.MiB, $_.PID) -ForegroundColor Yellow
        }
        if ($MtpDraftMax -gt 0) {
            Write-Host "  Tip: Re-run with -MtpDraftMax 0 (saves ~1.1 GiB) or close heavy GPU apps." -ForegroundColor Yellow
        } else {
            Write-Host "  Tip: Re-run with -CtxSize 131072 (or close browser/game apps) to stay spill-free." -ForegroundColor Yellow
        }
    } elseif ($headroomMiB -lt 450) {
        Write-Host ("  CAUTION: Tight VRAM margin (~{0:N0} MiB free). Opening video/browser tabs (e.g. Helium) may trigger WDDM spill." -f $headroomMiB) -ForegroundColor Yellow
    } else {
        Write-Host ("  OK: ~{0:N0} MiB ({1:N2} GiB) safety margin below WDDM spill ceiling." -f $headroomMiB, ($headroomMiB / 1024.0)) -ForegroundColor Green
    }

    if ($existingLlamaMiB -gt 500 -and -not $DryRun) {
        Write-Host ("  WARNING: Another llama-* process is already using {0:N0} MiB VRAM! Stop it before starting a new instance." -f $existingLlamaMiB) -ForegroundColor Red
    }
} catch {
    Write-Host "  (VRAM pre-flight check unavailable: $_)" -ForegroundColor DarkGray
}

# 4. Disable Steam / EOS Vulkan overlay layers to avoid WDDM submission overhead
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
    "-c", "$CtxSize",
    "-b", "$BatchSize",
    "-ub", "$UbatchSize",
    "-fa", "on",
    "-ctk", $CacheTypeK,
    "-ctv", $CacheTypeV,
    "-lzm", "off",
    "-ot", "per_layer_token_embd=CPU",
    "--kv-unified",
    "--cache-ram", "$CacheRamMiB",
    "--cache-idle-slots",
    "--jinja",
    "-np", "1"
)

if ($MtpDraftMax -gt 0) {
    $ArgsList += @(
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "$MtpDraftMax",
        "-ctkd", $CacheTypeK,
        "-ctvd", $CacheTypeV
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
Write-Host "  Config       : Ctx=$CtxSize | KV=$CacheTypeK/$CacheTypeV | MTP=$MtpDraftMax | b=$BatchSize/$UbatchSize | PLE=DDR5 (-lzm off) | CacheRAM=${CacheRamMiB} MiB" -ForegroundColor DarkGray
Write-Host ""

if ($DryRun) {
    $safeArgs = for ($i = 0; $i -lt $ArgsList.Count; $i++) {
        if ($i -gt 0 -and $ArgsList[$i - 1] -eq "--api-key") { "<redacted-from-.api-key.txt>" } else { $ArgsList[$i] }
    }
    Write-Host "[DryRun] $ServerExe $($safeArgs -join ' ')" -ForegroundColor Yellow
    exit 0
}

& $ServerExe @ArgsList
