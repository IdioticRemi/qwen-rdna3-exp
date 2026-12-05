<#
.SYNOPSIS
Launch custom RDNA 3 (gfx1100) Vulkan llama-server tuned for Qwen4-35B-A3B local agentic coding.

.PARAMETER CtxSize
Context window in tokens (default: 196608 = 192K; supports 204800 = 200K or 131072 = 128K with zero WDDM VRAM spill).

.PARAMETER MtpDraftMax
MTP speculative draft steps (default: 2 — fastest measured setting on RX 7900 XTX; set 0 to disable MTP).
#>
param(
    [int]$CtxSize = 204800,
    [string]$CacheTypeK = "q4_0",
    [string]$CacheTypeV = "q4_0",
    [int]$MtpDraftMax = 2,
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 8080,
    [int]$CacheRamMiB = 16384,
    [switch]$NoThinking,
    [string[]]$ExtraArgs
)

$ProjRoot  = Split-Path -Parent $PSScriptRoot
$ServerExe = Join-Path $ProjRoot "llama.cpp\build\bin\llama-server.exe"
$ModelPath = Join-Path $ProjRoot "models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

# Disable Steam / EOS Vulkan overlay layers to avoid WDDM submission overhead
$env:DISABLE_VK_LAYER_VALVE_steam_overlay_1 = "1"
$env:DISABLE_VK_LAYER_VALVE_steam_fossilize_1 = "1"
$env:EOS_OVERLAY_DISABLE = "1"

$ArgsList = @(
    "-m", $ModelPath,
    "--alias", "qwen4-35b-a3b",
    "--host", $HostAddr,
    "--port", "$Port",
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

Write-Host "Starting Qwen4-35B-A3B (UD-IQ4_XS, custom RDNA 3 Vulkan) at http://${HostAddr}:${Port}/v1" -ForegroundColor Cyan
Write-Host "  Ctx=$CtxSize | KV=$CacheTypeK/$CacheTypeV | MTP=$MtpDraftMax | PLE=DDR5 (-lzm off) | PromptCacheRAM=${CacheRamMiB} MiB" -ForegroundColor DarkGray
& $ServerExe @ArgsList
