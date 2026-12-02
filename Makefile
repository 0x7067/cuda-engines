.PHONY: all qwen inkling tests check check-static clean

all: qwen inkling

qwen:
	$(MAKE) -C qwen -j$$(nproc)

inkling:
	$(MAKE) -C inkling -j$$(nproc)

tests:
	$(MAKE) -C qwen -j$$(nproc) tests
	$(MAKE) -C inkling -j$$(nproc) tests

# Guard against duplicating or directly indexing __constant__ WHT4 LUTs in kernels.
check-static:
	@if grep -rnE 'WHT4_LUT\[|WHT4_CODEBOOK\[' qwen/src inkling/src; then \
		echo "ERROR: Direct __constant__ WHT4 LUT indexing found! Use wht4_load_lut_reg + wht4_dequant_nibble from common/wht4.cuh."; \
		exit 1; \
	fi
	@echo "Static checks PASS (single WHT4 source of truth, zero direct constant-LUT indexing)"

check: check-static tests
	./qwen/build/test_parsers
	./qwen/build/test_kernels
	./inkling/build/test_kernels

clean:
	$(MAKE) -C qwen clean
	$(MAKE) -C inkling clean
