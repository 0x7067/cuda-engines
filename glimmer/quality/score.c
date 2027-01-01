// Build as a shared object against the headers of the exact libllama release.
// The Python caller loads libllama globally before loading this probe.
#include "llama.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int score(const char *path, int gpu_layers, const char *inputs, const char *teacher, int write_teacher,
          const char *adapter_path) {
    ggml_backend_load_all();
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = gpu_layers;
    if (gpu_layers < 52) mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    struct llama_model *model = llama_model_load_from_file(path, mp);
    if (!model) return 1;
    struct llama_adapter_lora *adapter = NULL;
    if (adapter_path) {
        adapter = llama_adapter_lora_init(model, adapter_path);
        if (!adapter) return 13;
    }
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    const int n = llama_vocab_n_tokens(vocab);
    if (n != 202048) return 2;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 768;
    cp.n_threads = cp.n_threads_batch = 10;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    float scale = 1.0f;
    if (adapter && llama_set_adapters_lora(ctx, &adapter, 1, &scale)) return 14;
    FILE *in = fopen(inputs, "r");
    FILE *ref = fopen(teacher, write_teacher ? "wb" : "rb");
    float *p = malloc(n * sizeof(float));
    if (!in || !ref || !p) return 4;
    struct llama_batch_ext *batch = llama_batch_ext_init(ctx);
    if (!batch) return 5;
    int count, start;
    char task[64];
    while (fscanf(in, "%63s%d%d", task, &count, &start) == 3) {
        if (count > 768 || start < 0 || start >= count) return 5;
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch_ext_clear(batch);
        for (int i = 0; i < count; i++) {
            llama_token id;
            if (fscanf(in, "%d", &id) != 1 || id < 0 || id >= n) return 6;
            if (llama_batch_ext_add_token(batch, 0, id) != i ||
                !llama_batch_ext_set_pos(batch, i, &i) ||
                !llama_batch_ext_set_output_logits(batch, i, i >= start)) return 6;
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 7;
        for (int i = start; i < count; i++) {
            const float *q = llama_get_logits_ith(ctx, i);
            if (!q) return 8;
            if (write_teacher) {
                if (fwrite(q, sizeof(float), n, ref) != (size_t)n) return 9;
                continue;
            }
            if (fread(p, sizeof(float), n, ref) != (size_t)n) return 10;
            int a = 0, b = 0;
            for (int j = 0; j < n; j++) {
                if (p[j] > p[a]) a = j;
                if (q[j] > q[b]) b = j;
            }
            double z = 0, w = 0, delta = 0;
            for (int j = 0; j < n; j++) {
                double x = (double)p[j] - p[a], y = (double)q[j] - q[b];
                double e = exp(x);
                z += e;
                w += exp(y);
                delta += e * (x - y);
            }
            double kl = delta/z + log(w/z);
            if (!isfinite(kl) || kl < -1e-9) return 11;
            printf("%s,%d,%d,%d,%.12g\n", task, i-start, a, b, kl);
        }
        fprintf(stderr, "Scored %s (%d)\n", task, count-start);
        fflush(stdout);
    }
    if (!feof(in) || (!write_teacher && fgetc(ref) != EOF) || fclose(ref)) return 12;
    fclose(in);
    free(p);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    if (adapter) llama_adapter_lora_free(adapter);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
