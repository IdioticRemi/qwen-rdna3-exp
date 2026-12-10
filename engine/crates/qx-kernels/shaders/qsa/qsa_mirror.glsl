// Ported verbatim from llama.cpp (MIT) rdna3-qwen4-opt: ggml/src/ggml-vulkan/vulkan-shaders/qsa_mirror.glsl
#ifndef QSA_MIRROR_GLSL
#define QSA_MIRROR_GLSL

const uint QSA_MIRROR_SLOTS = 4096u;
const uint QSA_MIRROR_SLOT_MASK = QSA_MIRROR_SLOTS - 1u;
const uint QSA_MIRROR_BIT = 0x80000000u;
const uint QSA_MIRROR_INVALID = 0xffffffffu;

struct qsa_mirror_tag {
    uint cell;
    uint generation_lo;
    uint generation_hi;
};

#endif
