CUDA_ROOT := /data/models/inkling-2/vllm-ampere/6e9d1cce3ead-f8b29fab4/usr/local/cuda-13.2
NVCC      := $(CUDA_ROOT)/bin/nvcc
CXX       := g++

BUILD_DIR := build

CXXFLAGS  := -O3 -fno-math-errno -std=c++20 -Wall -Wextra -Wno-unused-function -pthread
NVCCFLAGS := -O3 -std=c++20 -arch=sm_86 -cudart static \
             -Xcompiler "-O3 -fno-math-errno -Wall -Wextra -Wno-unused-function -pthread"
LDFLAGS   := -ldl -lpthread -lrt

.PHONY: all tests cpu-tests clean

all: $(BUILD_DIR)/inkling-cuda

cpu-tests: $(BUILD_DIR)/test_tokenizer $(BUILD_DIR)/test_parsers $(BUILD_DIR)/test_loader $(BUILD_DIR)/test_dspark_verify

tests: cpu-tests $(BUILD_DIR)/test_arena_upload $(BUILD_DIR)/test_ibin $(BUILD_DIR)/test_http_errors $(BUILD_DIR)/test_kernels $(BUILD_DIR)/test_norm_reuse $(BUILD_DIR)/test_sampling $(BUILD_DIR)/test_route $(BUILD_DIR)/test_attn_res $(BUILD_DIR)/test_markov $(BUILD_DIR)/test_experts $(BUILD_DIR)/test_linear $(BUILD_DIR)/test_attention_replay $(BUILD_DIR)/test_vision_preprocess $(BUILD_DIR)/test_vision_attention

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/tokenizer.o: src/tokenizer.cpp src/tokenizer.hpp src/json.hpp ../common/json.hpp ../common/bpe.hpp ../common/tokenizer_json.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/safetensors.o: src/safetensors.cpp src/safetensors.hpp src/json.hpp ../common/json.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/http_server.o: src/http_server.cpp ../common/completion.hpp ../common/stream_writer.hpp ../common/http_clients.hpp src/http_server.hpp src/json.hpp ../common/json.hpp src/parsers.hpp ../common/qwen_parsers.hpp src/model.hpp src/tokenizer.hpp src/vision.hpp ../common/utf8.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(CUDA_ROOT)/targets/x86_64-linux/include -c $< -o $@

KERNEL_DEPS := src/kernels.cu src/kernels.cuh src/bf16_gemm.cuh ../common/bf16_tile.cuh src/weights.hpp src/gumbel.cuh src/nvfp4.cuh ../common/wht4.cuh ../common/paired_sum.cuh

$(BUILD_DIR)/test_attn_res: tests/test_attn_res.cu $(KERNEL_DEPS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/kernels.o: $(KERNEL_DEPS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/vision.o: src/vision.cu src/vision.hpp src/kernels.cuh src/safetensors.hpp ../common/vision_preprocess.hpp ../common/vision_linear.cuh ../common/bf16_tile.cuh src/vision_attention.cuh third_party/stb_image.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/weights.o: src/weights.cu ../common/arena_upload.hpp src/weights.hpp src/kernels.cuh src/safetensors.hpp src/json.hpp ../common/json.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/model.o: src/model.cu src/model.hpp src/weights.hpp src/kernels.cuh src/dspark_verify.hpp src/tokenizer.hpp src/vision.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/main.o: src/main.cpp src/parsers.hpp ../common/qwen_parsers.hpp ../common/utf8.hpp src/model.hpp src/http_server.hpp src/tokenizer.hpp src/json.hpp ../common/json.hpp src/vision.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(CUDA_ROOT)/targets/x86_64-linux/include -c $< -o $@

$(BUILD_DIR)/inkling-cuda: $(BUILD_DIR)/main.o $(BUILD_DIR)/model.o $(BUILD_DIR)/weights.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/tokenizer.o $(BUILD_DIR)/http_server.o | $(BUILD_DIR)
	$(NVCC) -arch=sm_86 -cudart static $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_tokenizer: tests/test_tokenizer.cpp $(BUILD_DIR)/tokenizer.o | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $^ -o $@

$(BUILD_DIR)/test_parsers: tests/test_parsers.cpp $(BUILD_DIR)/tokenizer.o src/parsers.hpp ../common/qwen_parsers.hpp src/json.hpp ../common/json.hpp ../common/utf8.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $(filter %.cpp %.o,$^) -o $@

$(BUILD_DIR)/test_loader: tests/test_loader.cpp $(BUILD_DIR)/safetensors.o | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $^ -o $@

$(BUILD_DIR)/test_dspark_verify: tests/test_dspark_verify.cpp src/dspark_verify.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BUILD_DIR)/test_reduction_reuse: ../common/test_reduction_reuse.cu $(KERNEL_DEPS) | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -lineinfo $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_norm_reuse: tests/test_norm_reuse.cu src/vision.cu src/vision.hpp src/kernels.cuh src/safetensors.hpp third_party/stb_image.h $(BUILD_DIR)/kernels.o $(BUILD_DIR)/safetensors.o ../common/vision_preprocess.hpp ../common/vision_linear.cuh ../common/bf16_tile.cuh src/vision_attention.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -lineinfo -Isrc $< $(filter %.o,$^) -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_route $(BUILD_DIR)/test_markov $(BUILD_DIR)/test_experts $(BUILD_DIR)/test_linear $(BUILD_DIR)/test_attention_replay: $(BUILD_DIR)/%: tests/%.cu $(BUILD_DIR)/kernels.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_arena_upload: ../common/test_arena_upload.cu ../common/arena_upload.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_ibin: tests/test_ibin.cu src/weights.cu ../common/arena_upload.hpp src/weights.hpp src/kernels.cuh src/safetensors.hpp $(BUILD_DIR)/kernels.o $(BUILD_DIR)/safetensors.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $< $(filter %.o,$^) -o $@ $(LDFLAGS)

# Exercise the real handlers with a stub model. The object tracks the
# server's transitive headers and is intentionally excluded from linkage.
$(BUILD_DIR)/test_http_errors: tests/test_http_errors.cpp ../common/http_clients.hpp $(BUILD_DIR)/http_server.o $(BUILD_DIR)/tokenizer.o ../common/utf8.hpp
	$(CXX) $(CXXFLAGS) -I$(CUDA_ROOT)/targets/x86_64-linux/include $< $(BUILD_DIR)/tokenizer.o -o $@

$(BUILD_DIR)/test_kernels: src/nvfp4.cuh

$(BUILD_DIR)/test_sampling $(BUILD_DIR)/test_kernels: $(BUILD_DIR)/%: tests/%.cu $(BUILD_DIR)/kernels.o $(BUILD_DIR)/weights.o $(BUILD_DIR)/safetensors.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $< $(filter %.o,$^) -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)

# Full-model parity, opt-in only. Requires the serving model to be unloaded.
$(BUILD_DIR)/test_greedy: ../common/test_continuations.hpp
$(BUILD_DIR)/bench_sampling: ../common/bench_tokens.hpp
$(BUILD_DIR)/test_greedy $(BUILD_DIR)/bench_sampling: $(BUILD_DIR)/%: tests/%.cpp $(BUILD_DIR)/model.o $(BUILD_DIR)/weights.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/tokenizer.o
	$(NVCC) $(NVCCFLAGS) -Isrc $(filter %.cpp %.o,$^) -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_vision_preprocess: ../common/test_vision_preprocess.cpp src/vision.hpp $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/kernels.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc -DENGINE=inkling $(filter %.cpp %.o,$^) -o "$@" $(LDFLAGS)

$(BUILD_DIR)/test_vision_attention: tests/test_vision_attention.cu src/vision_attention.cuh src/vision.hpp ../common/bf16_tile.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $< -o "$@" $(LDFLAGS)

$(BUILD_DIR)/test_vision: tests/test_vision.cu ../common/test_vision_reference.hpp $(BUILD_DIR)/vision.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/safetensors.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $(filter %.cu %.o,$^) -o $@ $(LDFLAGS)
