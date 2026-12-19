#pragma once

#include "ggml-backend.h"

struct common_sampler;
struct llama_context;

bool glimmer_allows_ids(const common_sampler * sampler);
bool glimmer_allowed(const common_sampler * sampler, const llama_context * ctx, int id);
bool glimmer_cuda_select(ggml_backend_t backend, const ggml_tensor * logits, int rows, int * ids);

// The target and draft can share scratch. Resolve every exceptional row
// immediately after target synchronization, before running the draft.
struct glimmer_selection {
    static constexpr int capacity = 24;
    inline static thread_local glimmer_selection * current = nullptr;
    glimmer_selection * previous = current;
    const llama_context * target = nullptr;
    int count = 0;
    int ids[capacity];
    const ggml_tensor * pending = nullptr;
    float * host = nullptr;
    bool ready = false;

    glimmer_selection() { current = this; }
    ~glimmer_selection() { current = previous; }

    void resolve(bool allowed) {
        if (!allowed) {
            ggml_backend_tensor_get(pending, host, 0, ggml_nbytes(pending));
        }
        ready = allowed;
        host = nullptr;
        pending = nullptr;
    }
};
