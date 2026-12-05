@echo off
setlocal
set "PROJ_ROOT=%~dp0.."
set "SERVER_EXE=%PROJ_ROOT%\llama.cpp\build\bin\llama-server.exe"
set "MODEL=%PROJ_ROOT%\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

:: Disable third-party Vulkan overlay layers (Steam / EOS) that add WDDM submission overhead
set "DISABLE_VK_LAYER_VALVE_steam_overlay_1=1"
set "DISABLE_VK_LAYER_VALVE_steam_fossilize_1=1"
set "EOS_OVERLAY_DISABLE=1"

:: Default: 204800 (200K) context with q4_0/q4_0 KV + MTP-2 (verified 22.09 GiB VRAM, zero WDDM spill, ~157.5 t/s).
:: For 128K-160K with higher KV precision, set CTX_SIZE=131072 and KV_K=q8_0.
if "%CTX_SIZE%"=="" set "CTX_SIZE=204800"
if "%KV_K%"=="" set "KV_K=q4_0"
if "%KV_V%"=="" set "KV_V=q4_0"
if "%PORT%"=="" set "PORT=8080"
if "%HOST%"=="" set "HOST=127.0.0.1"

echo Starting Qwen4-35B-A3B (UD-IQ4_XS, custom RDNA 3 Vulkan build) on http://%HOST%:%PORT%/v1 ...
echo Context: %CTX_SIZE% tokens ^| KV: %KV_K%/%KV_V% ^| MTP: draft-mtp (max=2) ^| PLE: DDR5 resident (-lzm off)

"%SERVER_EXE%" ^
  -m "%MODEL%" ^
  --alias "qwen4-35b-a3b" ^
  --host %HOST% ^
  --port %PORT% ^
  -ngl 999 ^
  -c %CTX_SIZE% ^
  -b 2048 ^
  -ub 512 ^
  -fa on ^
  -ctk %KV_K% ^
  -ctv %KV_V% ^
  -ctkd %KV_K% ^
  -ctvd %KV_V% ^
  -lzm off ^
  -ot per_layer_token_embd=CPU ^
  --spec-type draft-mtp ^
  --spec-draft-n-max 2 ^
  --kv-unified ^
  --cache-ram 16384 ^
  --cache-idle-slots ^
  --jinja ^
  --temp 1.0 ^
  --top-p 0.95 ^
  --top-k 20 ^
  --min-p 0.0 ^
  --presence-penalty 0.0 ^
  --repeat-penalty 1.0 ^
  -np 1 ^
  %*
