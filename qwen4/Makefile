CUDA_ROOT := /data/models/inkling-2/vllm-ampere/6e9d1cce3ead-f8b29fab4/usr/local/cuda-13.2
NVCC      := $(CUDA_ROOT)/bin/nvcc
CXX       := g++

BUILD_DIR := build

CXXFLAGS  := -O3 -fno-math-errno -std=c++20 -Wall -Wextra -Wno-unused-function -pthread
NVCCFLAGS := -O3 -std=c++20 -arch=sm_86 -cudart static \
             -Xcompiler "-O3 -fno-math-errno -Wall -Wextra -Wno-unused-function -pthread"
LDFLAGS   := -ldl -lpthread -lrt

.PHONY: all tests clean

all: $(BUILD_DIR)/qwen4-cuda

tests: $(BUILD_DIR)/test_vision_attention $(BUILD_DIR)/test_serving $(BUILD_DIR)/test_stream_writer $(BUILD_DIR)/test_kernels $(BUILD_DIR)/test_decode_reductions $(BUILD_DIR)/test_router $(BUILD_DIR)/test_moe_decode $(BUILD_DIR)/test_moe_prefill $(BUILD_DIR)/test_parsers $(BUILD_DIR)/test_vision $(BUILD_DIR)/test_vision_linear $(BUILD_DIR)/test_sample_host $(BUILD_DIR)/test_qsa_selection $(BUILD_DIR)/test_gdn_m1 $(BUILD_DIR)/qwen4-cuda $(BUILD_DIR)/test_vision_preprocess

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/safetensors.o: src/safetensors.cpp src/safetensors.hpp src/json.hpp ../common/json.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c "$<" -o "$@"

$(BUILD_DIR)/tokenizer.o: src/tokenizer.cpp src/tokenizer.hpp src/json.hpp ../common/json.hpp ../common/bpe.hpp ../common/tokenizer_json.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c "$<" -o "$@"

$(BUILD_DIR)/kernels.o: src/kernels.cu src/kernels.cuh src/mma.cuh src/config.hpp ../common/wht4.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c "$<" -o "$@"

$(BUILD_DIR)/vision.o: src/vision.cu ../common/qwen_vision_attention.cuh ../common/vision_linear.cuh ../common/bf16_tile.cuh src/vision.hpp src/safetensors.hpp ../common/vision_preprocess.hpp ../qwen/third_party/stb_image.h | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c "$<" -o "$@"

$(BUILD_DIR)/weights.o: src/weights.cu src/weights.hpp src/config.hpp src/safetensors.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c "$<" -o "$@"

$(BUILD_DIR)/model.o: src/model.cu src/model.hpp src/generation.hpp src/dflash2.hpp src/config.hpp src/weights.hpp src/kernels.cuh ../common/causal_conv.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c "$<" -o "$@"

# Only this test object intercepts sparse GQA to capture both selectors on
# identical scores and KV inputs. It never enters the serving executable.
$(BUILD_DIR)/model_sparse_probe.o: src/model.cu src/model.hpp src/dflash2.hpp src/config.hpp src/weights.hpp src/kernels.cuh ../common/causal_conv.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Dlaunch_qsa_sparse_gqa_wht4=observed_sparse_gqa_wht4 -c "$<" -o "$@"

$(BUILD_DIR)/test_sparse_replay: tests/test_sparse_replay.cpp ../common/test_verifier.hpp $(BUILD_DIR)/model_sparse_probe.o $(BUILD_DIR)/dflash2.o $(BUILD_DIR)/weights.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/tokenizer.o
	$(NVCC) $(NVCCFLAGS) -Isrc $(filter %.cpp %.o,$^) -o "$@" $(LDFLAGS)

REPLAY_PROBES := bench_batch_decode bench_qsa_decode bench_suffix test_sparse_verifier test_fast_verify test_paged_replay test_mtp_state test_worker_dflash
$(addprefix $(BUILD_DIR)/,$(REPLAY_PROBES)): $(BUILD_DIR)/%: tests/%.cpp ../common/test_verifier.hpp src/generation.hpp src/tokenizer.hpp $(BUILD_DIR)/model.o $(BUILD_DIR)/dflash2.o $(BUILD_DIR)/weights.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/tokenizer.o
	$(NVCC) $(NVCCFLAGS) -Isrc $(filter %.cpp %.o,$^) -o "$@" $(LDFLAGS)

$(BUILD_DIR)/test_qsa_selection $(BUILD_DIR)/test_gdn_m1: $(BUILD_DIR)/%: tests/%.cu $(BUILD_DIR)/kernels.o src/config.hpp src/kernels.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $< $(BUILD_DIR)/kernels.o -o "$@" $(LDFLAGS)

$(BUILD_DIR)/dflash2.o: src/dflash2.cu src/dflash2.hpp src/dflash2_linear.cuh src/mma.cuh src/config.hpp src/weights.hpp src/kernels.cuh src/json.hpp ../common/json.hpp | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -c "$<" -o "$@"

$(BUILD_DIR)/http_server.o: src/http_server.cpp ../common/completion.hpp ../common/stream_writer.hpp ../common/http_clients.hpp src/generation.hpp src/response.hpp src/http_server.hpp src/model.hpp src/dflash2.hpp src/tokenizer.hpp src/vision.hpp src/parsers.hpp ../common/qwen_parsers.hpp src/json.hpp ../common/json.hpp ../common/utf8.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(CUDA_ROOT)/targets/x86_64-linux/include -c "$<" -o "$@"

$(BUILD_DIR)/main.o: src/main.cpp src/generation.hpp src/http_server.hpp src/model.hpp src/dflash2.hpp src/weights.hpp src/config.hpp src/tokenizer.hpp src/vision.hpp ../common/bench_tokens.hpp ../common/utf8.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(CUDA_ROOT)/targets/x86_64-linux/include -c "$<" -o "$@"

$(BUILD_DIR)/qwen4-cuda: $(BUILD_DIR)/main.o $(BUILD_DIR)/http_server.o $(BUILD_DIR)/model.o $(BUILD_DIR)/dflash2.o $(BUILD_DIR)/weights.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/tokenizer.o | $(BUILD_DIR)
	$(NVCC) -arch=sm_86 -cudart static $^ -o "$@" $(LDFLAGS)

$(BUILD_DIR)/test_kernels: tests/test_kernels.cu $(BUILD_DIR)/kernels.o src/dflash2.cu src/dflash2.hpp src/dflash2_linear.cuh src/mma.cuh src/weights.hpp src/json.hpp ../common/json.hpp ../common/causal_conv.cuh ../common/test_causal_conv.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $< $(BUILD_DIR)/kernels.o -o "$@" $(LDFLAGS)

$(BUILD_DIR)/test_decode_reductions $(BUILD_DIR)/test_router $(BUILD_DIR)/test_moe_decode $(BUILD_DIR)/test_moe_prefill: $(BUILD_DIR)/%: tests/%.cu src/kernels.cu src/kernels.cuh src/config.hpp ../common/wht4.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $< -o "$@" $(LDFLAGS)

$(BUILD_DIR)/test_parsers: tests/test_parsers.cpp src/generation.hpp src/response.hpp $(BUILD_DIR)/tokenizer.o src/parsers.hpp ../common/qwen_parsers.hpp src/json.hpp ../common/json.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $(filter %.cpp %.o,$^) -o "$@" $(LDFLAGS)

$(BUILD_DIR)/test_vision_preprocess: ../common/test_vision_preprocess.cpp src/vision.hpp $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc -DENGINE=qwen4 $(filter %.cpp %.o,$^) -o "$@" $(LDFLAGS)

$(BUILD_DIR)/test_vision: tests/test_vision.cu ../common/test_vision_reference.hpp $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -Isrc $(filter %.cu %.o,$^) -o "$@" $(LDFLAGS)

$(BUILD_DIR)/test_vision_attention: tests/test_vision_attention.cu src/vision.hpp ../common/qwen_vision_attention.cuh ../common/bf16_tile.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o "$@" $(LDFLAGS)

$(BUILD_DIR)/test_vision_linear: tests/test_vision_linear.cu ../common/vision_linear.cuh ../common/bf16_tile.cuh | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) $< -o "$@" $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)

$(BUILD_DIR)/test_stream_writer: tests/test_stream_writer.cpp ../common/stream_writer.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -Isrc $< -o "$@"

$(BUILD_DIR)/test_serving.o: tests/test_serving.cpp $(BUILD_DIR)/http_server.o ../common/utf8.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I$(CUDA_ROOT)/targets/x86_64-linux/include -c "$<" -o "$@"

$(BUILD_DIR)/test_serving: $(BUILD_DIR)/test_serving.o $(BUILD_DIR)/model.o $(BUILD_DIR)/dflash2.o $(BUILD_DIR)/weights.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/tokenizer.o | $(BUILD_DIR)
	$(NVCC) -arch=sm_86 -cudart static $^ -o "$@" $(LDFLAGS)

# Opt-in research target, separate from the serving binary and correctness suite.
.PHONY: bench-qsa-select
bench-qsa-select: $(BUILD_DIR)/bench_qsa_select
	./$<

$(BUILD_DIR)/bench_qsa_select: tests/bench_qsa_select.cu $(BUILD_DIR)/kernels.o | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) --ptxas-options=-v -Isrc $^ -o "$@" $(LDFLAGS)

$(BUILD_DIR)/score_swift: experiments/swift-gptq/score.cpp $(BUILD_DIR)/model.o $(BUILD_DIR)/dflash2.o $(BUILD_DIR)/weights.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/tokenizer.o
	$(NVCC) $(NVCCFLAGS) -Isrc $^ -o "$@" $(LDFLAGS)

$(BUILD_DIR)/routed.so: experiments/swift-gptq/routed.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -march=native -fopenmp -shared -fPIC "$<" -o "$@"

# Re-score existing logit dumps without fetching shards or reserving the GPU.
.PHONY: swift-quality swift-baseline
SWIFT_EVAL_DIR ?= /data/development/model-cache/swift-eval
PYTHON ?= python3
swift-quality:
	$(PYTHON) experiments/swift-gptq/compare.py "$(SWIFT_EVAL_DIR)" --routed

swift-baseline:
	$(PYTHON) experiments/swift-gptq/baseline.py "$(SWIFT_EVAL_DIR)"

$(BUILD_DIR)/sweep_swift: experiments/swift-gptq/sweep.cpp experiments/swift-gptq/swift_dense.hpp ../common/test_continuations.hpp src/generation.hpp $(BUILD_DIR)/model.o $(BUILD_DIR)/dflash2.o $(BUILD_DIR)/weights.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/tokenizer.o
	$(NVCC) $(NVCCFLAGS) -Isrc $(filter %.cpp %.o,$^) -o "$@" $(LDFLAGS)

$(BUILD_DIR)/test_verifier: ../common/test_verifier.hpp
$(BUILD_DIR)/test_sample_host $(BUILD_DIR)/test_verifier: $(BUILD_DIR)/%: tests/%.cpp $(BUILD_DIR)/model.o $(BUILD_DIR)/dflash2.o $(BUILD_DIR)/weights.o $(BUILD_DIR)/kernels.o $(BUILD_DIR)/vision.o $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/tokenizer.o
	$(NVCC) $(NVCCFLAGS) -Isrc $(filter %.cpp %.o,$^) -o "$@" $(LDFLAGS)

.PHONY: swift-sweep-report
swift-sweep-report:
	$(PYTHON) experiments/swift-gptq/report.py "$(SWIFT_EVAL_DIR)"
