@echo off
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_qwen4_swift_work.ps1" %*
