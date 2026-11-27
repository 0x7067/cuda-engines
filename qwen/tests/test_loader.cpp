#include "safetensors.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
}

int main(int argc, char** argv) {
    std::string model_dir = argc > 1
        ? argv[1]
        : "/srv/llama-nvme/production-models/text/Qwen3.8-27B-pi-merged-W4A16-AutoRound";

    qwen::SafetensorsLoader loader;
    if (!loader.open_model_dir(model_dir, true)) {
        std::fprintf(stderr, "Failed to open model_dir: %s\n", model_dir.c_str());
        return 1;
    }
    std::printf("Indexed %zu non-visual tensors\n", loader.num_tensors());
    if (loader.num_tensors() != 1689) {
        std::fprintf(stderr, "Expected 1689 tensors, got %zu\n", loader.num_tensors());
        return 1;
    }

    int failures = 0;
    auto check_shape = [&](const std::string& name, qwen::DType dt, std::vector<int64_t> exp_sh) {
        const auto* m = loader.find(name);
        if (!m) {
            std::printf("FAIL missing %s\n", name.c_str());
            ++failures;
            return;
        }
        if (m->dtype != dt || m->shape != exp_sh) {
            std::printf("FAIL mismatch %s\n", name.c_str());
            ++failures;
        }
    };

    check_shape("model.language_model.embed_tokens.weight_packed", qwen::DType::I32, {248320, 1280});
    check_shape("model.language_model.embed_tokens.weight_scale", qwen::DType::BF16, {248320, 40});
    check_shape("lm_head.weight_packed", qwen::DType::I32, {248320, 1280});
    check_shape("lm_head.weight_scale", qwen::DType::F16, {248320, 40});
    check_shape("model.language_model.norm.weight", qwen::DType::BF16, {5120});
    check_shape("mtp.fc.weight_packed", qwen::DType::I32, {5120, 2560});
    check_shape("mtp.draft_lm_head.weight_packed", qwen::DType::I32, {40960, 1280});

    for (int l = 0; l < 64; ++l) {
        std::string p = "model.language_model.layers." + std::to_string(l);
        check_shape(p + ".input_layernorm.weight", qwen::DType::BF16, {5120});
        check_shape(p + ".post_attention_layernorm.weight", qwen::DType::BF16, {5120});
        check_shape(p + ".mlp.gate_proj.weight_packed", qwen::DType::I32, {17408, 640});
        check_shape(p + ".mlp.up_proj.weight_packed", qwen::DType::I32, {17408, 640});
        check_shape(p + ".mlp.down_proj.weight_packed", qwen::DType::I32, {5120, 2176});
        if (l % 4 == 3) {
            check_shape(p + ".self_attn.q_proj.weight_packed", qwen::DType::I32, {12288, 640});
            check_shape(p + ".self_attn.k_proj.weight_packed", qwen::DType::I32, {1024, 640});
            check_shape(p + ".self_attn.v_proj.weight_packed", qwen::DType::I32, {1024, 640});
            check_shape(p + ".self_attn.o_proj.weight_packed", qwen::DType::I32, {5120, 768});
            check_shape(p + ".self_attn.q_norm.weight", qwen::DType::BF16, {256});
            check_shape(p + ".self_attn.k_norm.weight", qwen::DType::BF16, {256});
        } else {
            check_shape(p + ".linear_attn.in_proj_qkv.weight_packed", qwen::DType::I32, {10240, 640});
            check_shape(p + ".linear_attn.in_proj_z.weight_packed", qwen::DType::I32, {6144, 640});
            check_shape(p + ".linear_attn.out_proj.weight_packed", qwen::DType::I32, {5120, 768});
            check_shape(p + ".linear_attn.in_proj_a.weight", qwen::DType::BF16, {48, 5120});
            check_shape(p + ".linear_attn.in_proj_b.weight", qwen::DType::BF16, {48, 5120});
            check_shape(p + ".linear_attn.conv1d.weight", qwen::DType::BF16, {10240, 1, 4});
            check_shape(p + ".linear_attn.A_log", qwen::DType::BF16, {48});
            check_shape(p + ".linear_attn.dt_bias", qwen::DType::BF16, {48});
            check_shape(p + ".linear_attn.norm.weight", qwen::DType::BF16, {128});
        }
    }

    // Spot-check W4 dequantization (negative scale preserved!) and W8 offset-128
    auto wp_bytes = loader.read_tensor_vec("model.language_model.layers.0.linear_attn.in_proj_qkv.weight_packed");
    auto ws_bytes = loader.read_tensor_vec("model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale");
    uint32_t w0;
    uint16_t s0;
    std::memcpy(&w0, wp_bytes.data(), 4);
    std::memcpy(&s0, ws_bytes.data(), 2);
    float s0_f = f16_to_f32(s0);
    int nib0 = static_cast<int>(w0 & 0xFu) - 8;
    std::printf("Spot W4 layer0.in_proj_qkv[0,0]: packed=0x%08x nib0=%d scale0=%.6f val=%.6f\n",
                w0, nib0, s0_f, nib0 * s0_f);
    if (!(s0_f < 0.0f)) {
        std::printf("Expected negative scale0 matching earlier check (-0.00404), got %.6f\n", s0_f);
        ++failures;
    }

    // Spot-check embed_tokens BF16 scale
    auto es_bytes = loader.read_tensor_vec("model.language_model.embed_tokens.weight_scale");
    uint16_t es0;
    std::memcpy(&es0, es_bytes.data(), 2);
    std::printf("Spot W8 embed_tokens scale[0,0] (BF16): %.6f\n", bf16_to_f32(es0));

    // Spot-check mtp_draft_vocab_ids.pt ZIP loading
    std::vector<int64_t> draft_ids;
    if (!qwen::SafetensorsLoader::load_pt_int64_zip(model_dir + "/mtp_draft_vocab_ids.pt", draft_ids) ||
        draft_ids.size() != 40960 || draft_ids[0] != 0 || draft_ids[40959] > 248319) {
        std::printf("FAIL mtp_draft_vocab_ids.pt load (size=%zu)\n", draft_ids.size());
        ++failures;
    } else {
        std::printf("PASS mtp_draft_vocab_ids.pt (%zu IDs: [%lld, %lld, ..., %lld])\n",
                    draft_ids.size(), (long long)draft_ids[0], (long long)draft_ids[1],
                    (long long)draft_ids.back());
    }

    if (failures == 0) {
        std::printf("ALL LOADER CHECKS PASSED\n");
    }
    return failures == 0 ? 0 : 1;
}
