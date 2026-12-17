CUDA_ROOT := /data/development/llama-serving/inkling-2-mini/vllm-ampere-runtime/6e9d1cce3ead-f8b29fab4/usr/local/cuda-13.2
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

tests: cpu-tests $(BUILD_DIR)/test_kernels $(BUILD_DIR)/test_norm_reuse $(BUILD_DIR)/test_sampling $(BUILD_DIR)/test_route $(BUILD_DIR)/test_attn_res

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/tokenizer.o: src/tokenizer.cpp src/tokenizer.hpp src/json.hpp ../common/json.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/safetensors.o: src/safetensors.cpp src/safetensors.hpp src/json.hpp ../common/json.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/http_server.o: src/http_server.cpp src/http_server.hpp src/json.hpp ../common/json.hpp src/parsers.hpp src/model.hpp src/tokenizer.hpp src/vision.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(CUDA_ROOT)/targets/x86_64-linux/include -c $< -o $@

$(BUILD_DIR)/kernels.o: src/kernels.cu src/kernels.cuh src/gumbel.cuh ../common/wht4.cuh ../common/paired_sum.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/vision.o: src/vision.cu src/vision.hpp src/kernels.cuh src/safetensors.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/weights.o: src/weights.cu src/weights.hpp src/safetensors.hpp src/json.hpp ../common/json.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/model.o: src/model.cu src/model.hpp src/weights.hpp src/kernels.cuh src/dspark_verify.hpp src/tokenizer.hpp src/vision.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD_DIR)/main.o: src/main.cpp src/model.hpp src/http_server.hpp src/tokenizer.hpp src/json.hpp ../common/json.hpp src/vision.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(CUDA_ROOT)/targets/x86_64-linux/include -c $< -o $@

$(BUILD_DIR)/inkling-cuda: $(BUILD_DIR)/main.o $(BUILD_DIR)/model.o $(BUILD_DIR)/weights.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/tokenizer.o $(BUILD_DIR)/http_server.o | $(BUILD_DIR)
	$(NVCC) -arch=sm_86 -cudart static $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_tokenizer: tests/test_tokenizer.cpp $(BUILD_DIR)/tokenizer.o | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $^ -o $@

$(BUILD_DIR)/test_parsers: tests/test_parsers.cpp $(BUILD_DIR)/tokenizer.o src/parsers.hpp src/json.hpp ../common/json.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $(filter %.cpp %.o,$^) -o $@

$(BUILD_DIR)/test_loader: tests/test_loader.cpp $(BUILD_DIR)/safetensors.o | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $^ -o $@

$(BUILD_DIR)/test_dspark_verify: tests/test_dspark_verify.cpp src/dspark_verify.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $< -o $@

$(BUILD_DIR)/test_reduction_reuse: ../common/test_reduction_reuse.cu src/kernels.cu src/kernels.cuh src/gumbel.cuh src/weights.hpp ../common/wht4.cuh ../common/paired_sum.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -lineinfo $< -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_norm_reuse: tests/test_norm_reuse.cu src/vision.cu src/vision.hpp src/kernels.cuh src/safetensors.hpp third_party/stb_image.h $(BUILD_DIR)/kernels.o $(BUILD_DIR)/safetensors.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -lineinfo -Isrc $< $(filter %.o,$^) -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_route $(BUILD_DIR)/test_attn_res: $(BUILD_DIR)/%: tests/%.cu $(BUILD_DIR)/kernels.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_sampling $(BUILD_DIR)/test_kernels: $(BUILD_DIR)/%: tests/%.cu $(BUILD_DIR)/kernels.o $(BUILD_DIR)/weights.o $(BUILD_DIR)/safetensors.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $^ -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)

# Full-model parity, opt-in only. Requires the serving model to be unloaded.
$(BUILD_DIR)/test_greedy: tests/test_greedy.cpp ../common/test_continuations.hpp $(BUILD_DIR)/model.o $(BUILD_DIR)/weights.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/tokenizer.o
	$(NVCC) $(NVCCFLAGS) -Isrc $(filter %.cpp %.o,$^) -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_vision: tests/test_vision.cu ../common/test_vision_reference.hpp $(BUILD_DIR)/vision.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/safetensors.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $(filter %.cu %.o,$^) -o $@ $(LDFLAGS)
