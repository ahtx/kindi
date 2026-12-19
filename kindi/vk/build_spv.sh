#!/bin/sh
# Rebuild the SPIR-V of the Vulkan shaders (glslang; Khronos main-tot 16.7 was used): sh kindi/vk/build_spv.sh [glslang]
G=${1:-glslang}
D=$(dirname "$0")/shaders
for f in embed had rms quant mmf32 swiglu vperm conv gdn attn_prep attn_split attn_merge argmax adv hq conv_b attn_pf attn_pf2 gdn_qk gdn_scan gdn_norm hq2; do
    $G -V --target-env vulkan1.1 -I"$D" "$D/$f.comp" -o "$D/$f.spv" || exit 1
done
$G -V --target-env vulkan1.1 -DPARTIAL "$D/argmax.comp" -o "$D/argmax_partial.spv" || exit 1
$G -V --target-env vulkan1.1 -DFINAL "$D/argmax.comp" -o "$D/argmax_final.spv" || exit 1
# the batched-prompt variants (token rows; n = prm[3])
for f in embed had rms mmf32 swiglu vperm gdn attn_prep hq hq2; do
    $G -V --target-env vulkan1.1 -DBATCH -I"$D" "$D/$f.comp" -o "$D/${f}_b.spv" || exit 1
done
$G -V --target-env vulkan1.1 "$D/ptq_gemv.comp" -o "$D/ptq_gemv.spv" || exit 1
$G -V --target-env vulkan1.3 -DDOT "$D/ptq_gemv.comp" -o "$D/ptq_gemv_dot.spv" || exit 1
$G -V --target-env vulkan1.1 -DNOSUB "$D/gdn_scan.comp" -o "$D/gdn_scan_ns.spv" || exit 1
$G -V --target-env vulkan1.1 -I"$D" "$D/gdn1.comp" -o "$D/gdn1.spv" || exit 1
$G -V --target-env vulkan1.1 -DNOSUB -I"$D" "$D/gdn1.comp" -o "$D/gdn1_ns.spv" || exit 1
$G -V --target-env vulkan1.1 "$D/ptq_gemm.comp" -o "$D/ptq_gemm.spv" || exit 1
$G -V --target-env vulkan1.3 -DDOT "$D/ptq_gemm.comp" -o "$D/ptq_gemm_dot.spv" || exit 1
$G -V --target-env vulkan1.1 -DFLT "$D/ptq_gemm.comp" -o "$D/ptq_gemm_flt.spv" || exit 1
$G -V --target-env vulkan1.3 "$D/ptq_gemm_cm.comp" -o "$D/ptq_gemm_cm.spv" || exit 1
