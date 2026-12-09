$Root = Split-Path -Parent $PSScriptRoot
$Tools = Join-Path $Root "tools"
$env:VULKAN_SDK = Join-Path $Tools "VulkanSDK"
$CmakeBin = Join-Path $Tools "cmake-4.5.1-windows-x86_64\bin"
$NinjaBin = Join-Path $Tools "ninja"
$MingwBin = Join-Path $Tools "llvm-mingw-20261202-ucrt-x86_64\bin"
$VulkanBin = Join-Path $env:VULKAN_SDK "Bin"
$env:RUSTUP_HOME = Join-Path $Tools "rust\rustup"
$env:CARGO_HOME = Join-Path $Tools "rust\cargo"
$CargoBin = Join-Path $env:CARGO_HOME "bin"

$env:PATH = "$CargoBin;$CmakeBin;$NinjaBin;$MingwBin;$VulkanBin;$env:PATH"
# Disable third-party overlay Vulkan layers that add submission overhead on Windows
$env:DISABLE_VK_LAYER_VALVE_steam_overlay_1 = "1"
$env:DISABLE_VK_LAYER_VALVE_steam_fossilize_1 = "1"
$env:EOS_OVERLAY_DISABLE = "1"
