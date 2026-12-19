// CPU audit of Glimmer's text weights. Takes a Q4_K GGUF and a packed-int4 directory.
// From glimmer/ after build.sh, compile with g++ -O3 -march=native -std=c++20 -fopenmp
// -fno-math-errno -ffp-contract=off -I. -Ibuild/llama/{ggml/include,vendor}
// strata/audit_weights.cpp build/sm86/ggml/src/libggml-base.a -o build/audit_weights
#include "uniform.h"
#include <gguf.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <vector>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using nlohmann::json;
using std::string;
using bytes = const uint8_t *;
using half = _Float16;
static_assert(std::endian::native == std::endian::little && sizeof(half) == 2);

struct Mapping {
    bytes data;
    size_t size;
    Mapping(const Mapping &) = delete;
    explicit Mapping(const string &path) {
        struct stat st;
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open " + path);
        if (fstat(fd, &st) || st.st_size < 8) {
            close(fd);
            throw std::runtime_error("Cannot stat " + path);
        }
        size = st.st_size;
        data = static_cast<bytes>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
        close(fd);
        if (data == MAP_FAILED) throw std::runtime_error("Cannot map " + path);
    }
    ~Mapping() { munmap(const_cast<uint8_t *>(data), size); }
};

template<class T> T read_value(bytes p) {
    T value;
    std::memcpy(&value, p, sizeof value);
    return value;
}

// FP32 to BF16, round to nearest even. Inputs here are finite.
static uint32_t bf16(float v) {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

// Reconstruct the two fields of the effective Q4_K minimum from the
// fractional offset. Break equal absolute errors in favor of the smallest m.
static int best_min(float target) {
    int winner = 0;
    float best = std::numeric_limits<float>::infinity();
    for (int m = 1; m < 64; ++m) {
        float value = float(half(target / m)) * m;
        float error = std::abs(value - target);
        if (error < best) {
            best = error;
            winner = m;
        }
    }
    return winner;
}

static json audit(const string &file, const string &dir) {
    Mapping gg(file);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> ctx(
        gguf_init_from_file(file.c_str(), {true, nullptr}), gguf_free);
    if (!ctx || gguf_get_n_tensors(ctx.get()) != 731) throw std::runtime_error("Unexpected GGUF");

    // Shard 4 only contains vision weights, absent from the text GGUF.
    std::vector<std::unique_ptr<Mapping>> shards;
    std::map<string, std::pair<json, bytes>> tensors;
    for (int i = 1; i <= 3; ++i) {
        auto &shard = *shards.emplace_back(std::make_unique<Mapping>(
            dir + "/model-0000" + std::to_string(i) + "-of-00004.safetensors"));
        const auto len = read_value<uint64_t>(shard.data);
        if (len > shard.size - 8) throw std::runtime_error("Invalid safetensors header");
        const auto header = json::parse(shard.data + 8, shard.data + 8 + len);
        for (auto &[key, v] : header.items()) {
            if (key == "__metadata__") continue;
            if (v.at("data_offsets").at(1).get<size_t>() > shard.size - 8 - len ||
                !tensors.emplace(key, std::make_pair(v, shard.data + 8 + len)).second)
                throw std::runtime_error("Invalid tensor " + key);
        }
    }
    auto tensor = [&](const string &name, const string &dtype, int n, int k = 0) {
        auto &[t, base] = tensors.at(name);
        const auto start = t.at("data_offsets").at(0).get<size_t>();
        const auto end = t.at("data_offsets").at(1).get<size_t>();
        if (t.at("dtype") != dtype || t.at("shape") != (k ? json{n,k} : json{n}) ||
            start > end || end - start != size_t(n) * std::max(1,k) * (dtype == "U8" ? 1 : 2))
            throw std::runtime_error("Unexpected tensor layout " + name);
        return base + start;
    };
    auto gguf = [&](const string &name, ggml_type type, int k, int n) {
        auto c = ctx.get();
        auto id = gguf_find_tensor(c, (name + ".weight").c_str());
        if (id < 0) throw std::runtime_error("Missing tensor " + name);
        const auto ne = gguf_get_tensor_ne(c, id);
        const auto offset = gguf_get_data_offset(c) + gguf_get_tensor_offset(c, id);
        if (gguf_get_tensor_type(c, id) != type || ne[0] != k || ne[1] != n ||
            ne[2] != 1 || ne[3] != 1 || offset > gg.size ||
            gguf_get_tensor_size(c, id) > gg.size - offset)
            throw std::runtime_error("Unexpected GGUF layout " + name);
        return gg.data + offset;
    };

    int64_t gains = 0, gain_errors = 0, blocks = 0, codes = 0, scales = 0, biases = 0;
    int64_t recovered = 0, fp_errors = 0, bf_errors = 0, restored_errors = 0, invalid = 0;
    int64_t min_errors = 0, even_minima = 0;
    uint64_t bias_sum = 0;
    double energy = 0, error = 0;
    auto norm = [&](const string &name, const string &src, float constant) {
        int width = src.empty() ? 128 : 6656;
        bytes g = gguf(name, GGML_TYPE_F32, width, 1);
        bytes p = src.empty() ? nullptr : tensor(src + ".weight", "BF16", width);
        for (int j = 0; j < width; ++j) {
            float want = constant;
            if (p) {
                float raw = std::bit_cast<float>(uint32_t(read_value<uint16_t>(p + 2*j)) << 16);
                want = std::bit_cast<float>(bf16(raw + constant) << 16);
            }
            gain_errors += read_value<float>(g + 4*j) != want;
        }
        gains += width;
    };
    auto unpack = ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float;
    auto matrix = [&](const string &name, const string &src, int n, int k, bool rope = false) {
        bytes g = gguf(name, GGML_TYPE_Q4_K, k, n);
        bytes q = tensor(src + ".weight_packed", "U8", n, k/2);
        bytes s = tensor(src + ".weight_scale", "F16", n, k/256);
        bytes o = tensor(src + ".weight_offset", "F16", n, k/256);
        const int groups = k/256;
        if (!glimmer_uniform_q4_k(g, size_t(n)*groups*144))
            throw std::runtime_error("Not a uniform Glimmer Q4_K matrix " + name);
        blocks += int64_t(n)*groups;
        #pragma omp parallel for reduction(+:codes,scales,biases,recovered,fp_errors,bf_errors,restored_errors,invalid,min_errors,even_minima,bias_sum,error,energy)
        for (int row = 0; row < n; ++row) {
            // Q and K use rotate_half ordering in the packed tensors, adjacent pairs in GGUF.
            int source = rope ? row/128*128 + (row%128)/2 + (row%2)*64 : row;
            for (int j = 0; j < groups; ++j) {
                int index = source*groups+j;
                bytes a = g + size_t(row*groups+j)*144, packed = q + size_t(index)*128;
                float scale = read_value<half>(s + 2*index), offset = read_value<half>(o + 2*index);
                float d = read_value<half>(a), bias = float(read_value<half>(a+2)) * (a[8]&63);
                if (!(d > 0 && std::isfinite(d) && std::isfinite(scale) &&
                      std::isfinite(offset) && std::isfinite(bias))) { ++invalid; continue; }
                bias_sum += std::bit_cast<uint32_t>(bias);
                const float inverse = half(-bias/d);
                const float target = -scale * offset;
                int m = best_min(target);
                even_minima += (a[8] & 1) == 0;
                min_errors += m != (a[8]&63) || half(target / m) != read_value<half>(a+2);
                scales += scale != d;
                biases += -scale*offset != bias;
                recovered += offset != inverse;
                float decoded[256];
                unpack(a, decoded, 256);
                #pragma omp simd reduction(+:codes,fp_errors,bf_errors,restored_errors,error,energy)
                for (int i = 0; i < 256; ++i) {
                    int pq = (packed[i/2] >> (i%2*4)) & 15;
                    int gq = (a[16+i/64*32+i%32] >> (i/32%2*4)) & 15;
                    float native = (pq+offset)*scale;
                    float diff = native - decoded[i];
                    codes += pq != gq;
                    fp_errors += native != decoded[i];
                    bf_errors += bf16(native) != bf16(decoded[i]);
                    restored_errors += bf16(native) != bf16((gq+inverse)*d);
                    error += double(diff)*diff;
                    energy += double(native)*native;
                }
            }
        }
    };
    matrix("token_embd", "model.language_model.embed_tokens", 202048, 6656);
    matrix("output", "lm_head", 202048, 6656);
    norm("output_norm", "model.language_model.norm", 0);
    for (int i = 0; i < 52; ++i) {
        string gg = "blk." + std::to_string(i) + ".";
        string hf = "model.language_model.layers." + std::to_string(i) + ".";
        matrix(gg+"attn_q", hf+"self_attn.q_proj", 4096, 6656, true);
        matrix(gg+"attn_k", hf+"self_attn.k_proj", 256, 6656, true);
        matrix(gg+"attn_v", hf+"self_attn.v_proj", 256, 6656);
        matrix(gg+"attn_gate", hf+"self_attn.gate_proj", 4096, 6656);
        matrix(gg+"attn_output", hf+"self_attn.o_proj", 6656, 4096);
        matrix(gg+"ffn_up", hf+"mlp.up_proj", 19968, 6656);
        matrix(gg+"ffn_gate", hf+"mlp.gate_proj", 19968, 6656);
        matrix(gg+"ffn_down", hf+"mlp.down_proj", 6656, 19968);
        norm(gg+"attn_q_norm", "", 3.87f);
        norm(gg+"attn_k_norm", "", 1);
        norm(gg+"attn_norm", hf+"input_layernorm", 1);
        norm(gg+"ffn_norm", hf+"pre_feedforward_layernorm", 1);
        norm(gg+"post_attention_norm", hf+"post_attention_layernorm", 1);
        norm(gg+"post_ffw_norm", hf+"post_feedforward_layernorm", 1);
    }
    return {{"weights", blocks*256}, {"blocks", blocks}, {"invalid_blocks", invalid}, {"gains", gains},
            {"gain_errors", gain_errors}, {"code_errors", codes}, {"scale_errors", scales},
            {"heuristic_errors", min_errors}, {"even_minima", even_minima},
            {"bias_sum_u32", bias_sum}, {"bias_errors", biases}, {"fp32_errors", fp_errors}, {"bf16_errors", bf_errors},
            {"relative_l2_fp32", std::sqrt(error/energy)}, {"recovered_offset_errors", recovered},
            {"recovered_bf16_errors", restored_errors},
            {"recoverable", !(gain_errors || codes || scales || invalid || min_errors || recovered || restored_errors)}};
}

int main(int argc, char **argv) try {
    if (argc != 3) throw std::runtime_error("Usage: audit_weights MODEL.gguf packed-int4/");
    auto result = audit(argv[1], argv[2]);
    std::cout << result.dump(2) << '\n';
    return result.at("recoverable").get<bool>() ? 0 : 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
}
