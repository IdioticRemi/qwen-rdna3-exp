<#
.SYNOPSIS
One-click Tailnet launcher for unattended remote work sessions:
512K shared unified KV (full Q8_0/Q8_0 K/V in DDR5 via --qsa-kv-host + full Q8_0 indexer),
GPU token_embd.weight (-GpuTokenEmbd, 0 CPU splits), 2 concurrent streams (-Parallel 2, -BatchSize 512),
Loop4-HC v3.0 T=3 (-LoopV3), 100% GPU (ncmoe=0, ~22.0 GiB VRAM), Q8_0 Engram PLE in DDR5.

.EXAMPLE
.\scripts\start_qwen4_work.cmd
.\scripts\start_qwen4_work.cmd -LoopDecodeOnly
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
    @args
