<#
.SYNOPSIS
Launch custom RDNA 3 (gfx1100) Vulkan llama-server bound strictly to this machine's Tailscale/Headscale IP,
with a persistent auto-generated API key stored in .api-key.txt.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File .\scripts\start_qwen4_tailnet.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\start_qwen4_tailnet.ps1 -Port 8080 -CtxSize 131072 -CacheTypeK q8_0 -CacheTypeV q4_0
powershell -ExecutionPolicy Bypass -File .\scripts\start_qwen4_tailnet.ps1 -DryRun
#>
param(
    [int]$Port = 8080,
    [int]$CtxSize = 204800,
    [string]$CacheTypeK = "q4_0",
    [string]$CacheTypeV = "q4_0",
    [int]$MtpDraftMax = 2,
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
    # Write UTF-8 without BOM
    [System.IO.File]::WriteAllText($KeyFile, $ApiKey, (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "Generated new persistent API key -> $KeyFile" -ForegroundColor Green
} else {
    Write-Host "Loaded persistent API key from $KeyFile" -ForegroundColor DarkGray
}

# 3. Disable Steam / EOS Vulkan overlay layers to avoid WDDM submission overhead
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
    "-b", "2048",
    "-ub", "512",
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
Write-Host "  Config       : Ctx=$CtxSize | KV=$CacheTypeK/$CacheTypeV | MTP=$MtpDraftMax | PLE=DDR5 (-lzm off) | PromptCacheRAM=${CacheRamMiB} MiB" -ForegroundColor DarkGray
Write-Host "  Firewall tip : If CPA/remote clients time out, allow inbound TCP $Port on Tailscale interface." -ForegroundColor DarkGray
Write-Host ""

if ($DryRun) {
    $safeArgs = for ($i = 0; $i -lt $ArgsList.Count; $i++) {
        if ($i -gt 0 -and $ArgsList[$i - 1] -eq "--api-key") { "<redacted-from-.api-key.txt>" } else { $ArgsList[$i] }
    }
    Write-Host "[DryRun] $ServerExe $($safeArgs -join ' ')" -ForegroundColor Yellow
    exit 0
}

& $ServerExe @ArgsList
