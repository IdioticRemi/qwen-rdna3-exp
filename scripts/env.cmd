@echo off
set "PROJ_ROOT=%~dp0.."
set "VULKAN_SDK=%PROJ_ROOT%\tools\VulkanSDK"
set "PATH=%PROJ_ROOT%\tools\cmake-4.5.1-windows-x86_64\bin;%PROJ_ROOT%\tools\ninja;%PROJ_ROOT%\tools\llvm-mingw-20261202-ucrt-x86_64\bin;%VULKAN_SDK%\Bin;%PATH%"
set "DISABLE_VK_LAYER_VALVE_steam_overlay_1=1"
set "DISABLE_VK_LAYER_VALVE_steam_fossilize_1=1"
set "EOS_OVERLAY_DISABLE=1"
