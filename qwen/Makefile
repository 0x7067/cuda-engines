CUDA_ROOT := /data/models/inkling-2/vllm-ampere/6e9d1cce3ead-f8b29fab4/usr/local/cuda-13.2
NVCC      := $(CUDA_ROOT)/bin/nvcc
CXX       := g++

BUILD_DIR := build

CXXFLAGS  := -O3 -fno-math-errno -std=c++20 -Wall -Wextra -Wno-unused-function -pthread
NVCCFLAGS := -O3 -std=c++20 -arch=sm_86 -cudart static \
             -Xcompiler "-O3 -fno-math-errno -Wall -Wextra -Wno-unused-function -pthread"
LDFLAGS   := -ldl -lpthread -lrt

.PHONY: all tests clean

all: $(BUILD_DIR)/qwen-cuda

tests: $(BUILD_DIR)/test_golden $(BUILD_DIR)/test_tokenizer $(BUILD_DIR)/test_loader $(BUILD_DIR)/test_gemm $(BUILD_DIR)/test_parsers $(BUILD_DIR)/test_kernels $(BUILD_DIR)/test_vision $(BUILD_DIR)/test_dflash2 $(BUILD_DIR)/test_dflash_attention $(BUILD_DIR)/test_decode_exact $(BUILD_DIR)/test_marlin_w4 $(BUILD_DIR)/test_marlin_w8 $(BUILD_DIR)/test_batch_retirement $(BUILD_DIR)/test_gqa_replay $(BUILD_DIR)/test_sampling_replay $(BUILD_DIR)/test_filter $(BUILD_DIR)/test_vision_preprocess

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/tokenizer.o: src/tokenizer.cpp src/tokenizer.hpp src/json.hpp ../common/json.hpp ../common/bpe.hpp ../common/tokenizer_json.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/safetensors.o: src/safetensors.cpp src/safetensors.hpp src/json.hpp ../common/json.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/http_server.o: src/http_server.cpp ../common/completion.hpp ../common/stream_writer.hpp ../common/http_clients.hpp src/http_server.hpp src/json.hpp ../common/json.hpp src/parsers.hpp ../common/qwen_parsers.hpp src/model.hpp src/dflash2.hpp src/vision.hpp src/tokenizer.hpp ../common/utf8.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(CUDA_ROOT)/targets/x86_64-linux/include -c $< -o $@

$(BUILD_DIR)/kernels.o: src/kernels.cu src/kernels.cuh ../common/wht4.cuh ../common/paired_sum.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/weights.o: src/weights.cu ../common/arena_upload.hpp src/weights.hpp src/safetensors.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/dflash2.o: src/dflash2.cu src/dflash2.hpp src/weights.hpp src/kernels.cuh src/json.hpp ../common/json.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) --ptxas-options=-v -c $< -o $@

$(BUILD_DIR)/model.o: src/model.cu src/model.hpp src/dflash2.hpp src/vision.hpp src/weights.hpp src/kernels.cuh src/tokenizer.hpp ../common/causal_conv.cuh ../common/utf8.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/main.o: src/main.cpp src/golden.hpp src/model.hpp src/dflash2.hpp src/vision.hpp src/http_server.hpp src/tokenizer.hpp src/json.hpp ../common/json.hpp ../common/bench_tokens.hpp ../common/utf8.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(CUDA_ROOT)/targets/x86_64-linux/include -c $< -o $@

$(BUILD_DIR)/marlin_layout.o: src/marlin_layout.cpp src/weights.hpp src/safetensors.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

WEIGHT_OBJECTS := $(BUILD_DIR)/weights.o $(BUILD_DIR)/marlin_layout.o

$(BUILD_DIR)/vision.o: src/vision.cu ../common/qwen_vision_attention.cuh ../common/vision_linear.cuh ../common/bf16_tile.cuh src/vision.hpp src/safetensors.hpp third_party/stb_image.h ../common/vision_preprocess.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/test_vision_preprocess: ../common/test_vision_preprocess.cpp src/vision.hpp $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc -DENGINE=qwen $(filter %.cpp %.o,$^) -o "$@" $(LDFLAGS)

$(BUILD_DIR)/test_vision: tests/test_vision.cu ../common/test_vision_reference.hpp $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $(filter %.cu %.o,$^) -o $@ $(LDFLAGS)

$(BUILD_DIR)/qwen-cuda: $(BUILD_DIR)/dflash2.o $(BUILD_DIR)/vision.o $(BUILD_DIR)/main.o $(BUILD_DIR)/model.o $(WEIGHT_OBJECTS) $(BUILD_DIR)/kernels.o $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/tokenizer.o $(BUILD_DIR)/http_server.o | $(BUILD_DIR)
	$(NVCC) -arch=sm_86 -cudart static $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_golden: tests/test_golden.cpp src/golden.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BUILD_DIR)/test_marlin_layout: tests/test_marlin_layout.cpp $(BUILD_DIR)/marlin_layout.o | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $^ -o $@

$(BUILD_DIR)/test_tokenizer: tests/test_tokenizer.cpp $(BUILD_DIR)/tokenizer.o | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $^ -o $@

$(BUILD_DIR)/test_loader: tests/test_loader.cpp $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/tokenizer.o | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $^ -o $@

$(BUILD_DIR)/test_gemm: tests/test_gemm.cu $(BUILD_DIR)/kernels.o $(WEIGHT_OBJECTS) $(BUILD_DIR)/safetensors.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_kernels: tests/test_kernels.cu $(BUILD_DIR)/kernels.o $(WEIGHT_OBJECTS) $(BUILD_DIR)/safetensors.o ../common/causal_conv.cuh ../common/test_causal_conv.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $(filter %.cu %.o,$^) -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_reduction_reuse: ../common/test_reduction_reuse.cu src/kernels.cu src/kernels.cuh ../common/wht4.cuh ../common/paired_sum.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -lineinfo -DTEST_QWEN $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_decode_exact $(BUILD_DIR)/test_marlin_w4 $(BUILD_DIR)/test_marlin_w8: $(BUILD_DIR)/%: tests/%.cu src/kernels.cu src/kernels.cuh ../common/wht4.cuh ../common/paired_sum.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_gqa_replay $(BUILD_DIR)/test_sampling_replay $(BUILD_DIR)/test_filter: $(BUILD_DIR)/%: tests/%.cu $(BUILD_DIR)/kernels.o src/kernels.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $< $(BUILD_DIR)/kernels.o -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_parsers: tests/test_parsers.cpp $(BUILD_DIR)/tokenizer.o src/parsers.hpp ../common/qwen_parsers.hpp src/json.hpp ../common/json.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $(filter %.cpp %.o,$^) -o $@

$(BUILD_DIR)/test_dflash2 $(BUILD_DIR)/test_dflash_attention: $(BUILD_DIR)/%: tests/%.cu src/dflash2.cu src/dflash2.hpp $(BUILD_DIR)/kernels.o $(WEIGHT_OBJECTS) $(BUILD_DIR)/safetensors.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $< $(BUILD_DIR)/kernels.o $(WEIGHT_OBJECTS) $(BUILD_DIR)/safetensors.o -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_reference $(BUILD_DIR)/test_batch_retirement $(BUILD_DIR)/bench_draft: ../common/test_verifier.hpp
$(BUILD_DIR)/test_batch_retirement: tests/cache_lifetime.hpp tests/penalty_history.hpp
$(BUILD_DIR)/test_dflash_integration: ../common/bench_tokens.hpp
$(BUILD_DIR)/test_dflash_integration $(BUILD_DIR)/test_reference $(BUILD_DIR)/test_batch_retirement $(BUILD_DIR)/bench_draft: $(BUILD_DIR)/%: tests/%.cpp $(BUILD_DIR)/model.o $(BUILD_DIR)/dflash2.o $(WEIGHT_OBJECTS) $(BUILD_DIR)/kernels.o $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/tokenizer.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $(filter %.cpp %.o,$^) -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)
