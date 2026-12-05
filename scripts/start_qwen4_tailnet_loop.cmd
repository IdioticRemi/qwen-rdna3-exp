@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_qwen4_tailnet.ps1" -Loop %*
