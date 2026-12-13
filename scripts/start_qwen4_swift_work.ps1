<#
.SYNOPSIS
One-click Tailnet launcher for UkisAI Swift-Qwen4-35B-A3B (IQ4_XS + Swift Q8_0 Engram PLE):
512K shared unified KV (full Q8_0/Q8_0 K/V in DDR5 via --qsa-kv-host + full Q8_0 compact indexer via Patch 0028),
GPU token_embd.weight (-GpuTokenEmbd), 2 concurrent streams (-Parallel 2, -BatchSize 512),
lossless Built-in Fast MTP-3 (-MtpDraftMax 3, Patch 0026), effort=high (default; pass -ReasoningEffort xhigh to override),
100% GPU (ncmoe=0, ~20.31 GiB VRAM — spill-free even on a busy desktop!).
Measured on RX 7900 XTX:
  -50.5% thinking tokens & 1.83x faster wall-clock time-to-answer vs Base Qwen4 (matched effort=high, 3/3 exact),
  202.6 t/s fresh / 272.8 t/s edit / 199.9 t/s @ 53K needle (128K), 217.1 t/s agg 2-stream t=1.0 (512K Q8_0 work).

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
