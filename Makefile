.PHONY: all qwen qwen4 inkling tests check check-static clean

all: qwen qwen4 inkling

qwen:
	$(MAKE) -C qwen -j$$(nproc)

qwen4:
	$(MAKE) -C qwen4 -j$$(nproc)

inkling:
	$(MAKE) -C inkling -j$$(nproc)

tests:
	$(MAKE) -C qwen -j$$(nproc) tests
	$(MAKE) -C qwen4 -j$$(nproc) tests
	$(MAKE) -C inkling -j$$(nproc) tests

# Guard against duplicating or directly indexing __constant__ WHT4 LUTs in kernels.
check-static:
	@if grep -rnE 'WHT4_LUT\[|WHT4_CODEBOOK\[' qwen/src qwen4/src inkling/src; then \
		echo "ERROR: Direct __constant__ WHT4 LUT indexing found! Use wht4_load_lut_reg + wht4_dequant_nibble from common/wht4.cuh."; \
		exit 1; \
	fi
	@echo "Static checks PASS (single WHT4 source of truth, zero direct constant-LUT indexing)"

check: check-static tests
	./qwen/build/test_golden
	./qwen/build/test_parsers
	./qwen/build/test_kernels
	./qwen/build/test_decode_exact
	./qwen/build/test_dflash2
	./qwen4/build/test_stream_writer
	./qwen4/build/test_serving
	./qwen4/build/test_parsers
	./qwen4/build/test_vision
	./qwen4/build/test_vision_linear
	./qwen4/build/test_kernels
	./qwen4/build/test_decode_reductions
	./qwen4/build/qwen4-cuda --self-test
	./inkling/build/test_kernels

clean:
	$(MAKE) -C qwen clean
	$(MAKE) -C qwen4 clean
	$(MAKE) -C inkling clean

SANITIZER ?= compute-sanitizer
.PHONY: check-racecheck
check-racecheck:
	@set -eu; log=$$(mktemp); trap 'rm -f "$$log"' EXIT; \
	for engine in qwen inkling; do \
		$(MAKE) -C "$$engine" build/test_reduction_reuse; \
		"$(SANITIZER)" --tool racecheck --error-exitcode 1 --print-limit 20 \
			"$$engine/build/test_reduction_reuse" >"$$log" 2>&1 || { cat "$$log"; exit 1; }; \
		cat "$$log"; grep -Eq 'RACECHECK SUMMARY: 0 hazards.*0 errors, 0 warnings' "$$log"; \
	done

LEAN ?= lean
.PHONY: check-proofs
check-proofs:
	cd proofs && $(LEAN) -DwarningAsError=true Qwen4DraftKey.lean
