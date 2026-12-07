<#
.SYNOPSIS
One-click Tailnet launcher for unattended remote work sessions:
512K shared unified KV (full Q8_0/Q8_0 K/V in DDR5 via --qsa-kv-host + full Q8_0 compact indexer via Patch 0028),
GPU token_embd.weight (-GpuTokenEmbd), 2 concurrent streams (-Parallel 2, -BatchSize 512),
Loop4-HC v3.0 T=3 (-LoopV3), lossless Built-in Fast MTP-3 (-MtpDraftMax 3, Patch 0026),
100% GPU (ncmoe=0, ~20.7 GiB VRAM — spill-free even on a non-rebooted desktop!), Q8_0 Engram PLE in DDR5.
Measured: 117.2 t/s (1-stream t=1.0, +52%), 158.7 t/s (1-stream edit, +111%),
          159.1 t/s agg (2-stream t=1.0, +45%), 164.6 t/s agg (2-stream mix, +63%), 116.6 t/s @ 53K (+75%).

.EXAMPLE
.\scripts\start_qwen4_work.cmd
.\scripts\start_qwen4_work.cmd -LoopDecodeOnly
.\scripts\start_qwen4_work.cmd -MtpDraftMax 0
.\scripts\start_qwen4_work.cmd -IdxType q4_0
.\scripts\start_qwen4_work.cmd -NcMoe 1
.\scripts\start_qwen4_work.cmd -DryRun
#>
$ErrorActionPreference = "Stop"

& (Join-Path $PSScriptRoot "start_qwen4_tailnet.ps1") `
    -Profile 512k `
    -Parallel 2 `
    -BatchSize 512 `
    -CacheTypeK q8_0 `
    -CacheTypeV q8_0 `
    -IdxType q8_0 `
    -GpuTokenEmbd `
    -LoopV3 `
    -MtpDraftMax 3 `
    @args
