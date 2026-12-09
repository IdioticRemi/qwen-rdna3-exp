# Source from Git Bash: `source scripts/env.sh` (repo root). Mirrors env.cmd / env.ps1.
_QX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export VULKAN_SDK="$_QX_ROOT/tools/VulkanSDK"
export RUSTUP_HOME="$_QX_ROOT/tools/rust/rustup"
export CARGO_HOME="$_QX_ROOT/tools/rust/cargo"
export PATH="$CARGO_HOME/bin:$_QX_ROOT/tools/cmake-4.5.1-windows-x86_64/bin:$_QX_ROOT/tools/ninja:$_QX_ROOT/tools/llvm-mingw-20261202-ucrt-x86_64/bin:$VULKAN_SDK/Bin:$PATH"
export DISABLE_VK_LAYER_VALVE_steam_overlay_1=1
export DISABLE_VK_LAYER_VALVE_steam_fossilize_1=1
export EOS_OVERLAY_DISABLE=1
unset _QX_ROOT
