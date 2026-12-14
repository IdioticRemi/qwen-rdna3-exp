<#
.SYNOPSIS
One-click Tailnet launcher for UkisAI Swift-Qwen4-35B-A3B (IQ4_XS + Swift Q8_0 Engram PLE):
512K shared unified KV (full Q8_0/Q8_0 K/V in DDR5 via --qsa-kv-host + full Q8_0 compact indexer via Patch 0028),
GPU token_embd.weight (-GpuTokenEmbd), 2 concurrent streams (-Parallel 2, -BatchSize 512),
lossless Built-in One-Sync MTP-3 (-MtpDraftMax 3, Patches 0026 + 0031 + 0032), effort=high (default; pass -ReasoningEffort xhigh to override),
100% GPU (ncmoe=0, ~20.31 GiB VRAM — spill-free even on a busy desktop!).
Measured on RX 7900 XTX (Patches 0031+0032):
  -50.5% thinking tokens & 1.83x faster wall-clock time-to-answer vs Base Qwen4 (matched effort=high, 3/3 exact),
  128K: 204.4 t/s fresh / 284.6 t/s edit / 236.3 t/s t=1.0 / 218.6 t/s @ 53K needle,
  512K Q8_0 work: 212.8 t/s 1s t=1.0 (+21.5%) / 270.0 t/s edit (+18.5%) / 232.4 t/s 2s mix / 202.2 t/s @ 53K (+17.6%).

.EXAMPLE
.\scripts\start_qwen4_swift_work.cmd
.\scripts\start_qwen4_swift_work.cmd -ReasoningEffort xhigh
.\scripts\start_qwen4_swift_work.cmd -IdxType q4_0
.\scripts\start_qwen4_swift_work.cmd -DryRun
#>
$ErrorActionPreference = "Stop"

& (Join-Path $PSScriptRoot "start_qwen4_tailnet.ps1") `
    -Swift `
    -Profile 512k `
    -Parallel 2 `
    -BatchSize 512 `
    -CacheTypeK q8_0 `
    -CacheTypeV q8_0 `
    -IdxType q8_0 `
    -GpuTokenEmbd `
    -MtpDraftMax 3 `
    @args
