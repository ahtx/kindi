#!/bin/sh
# Rebuild the SPIR-V of the Vulkan shaders (glslang; Khronos main-tot 16.7 was used): sh kindi/vk/build_spv.sh [glslang]
G=${1:-glslang}
D=$(dirname "$0")/shaders
for f in embed had rms quant mmf32 swiglu vperm conv gdn attn_prep attn_split attn_merge argmax adv hq; do
    $G -V --target-env vulkan1.1 -I"$D" "$D/$f.comp" -o "$D/$f.spv" || exit 1
done
$G -V --target-env vulkan1.1 "$D/ptq_gemv.comp" -o "$D/ptq_gemv.spv" || exit 1
$G -V --target-env vulkan1.3 -DDOT "$D/ptq_gemv.comp" -o "$D/ptq_gemv_dot.spv" || exit 1
