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
	$(MAKE) qwen/build/test_tokenizers

qwen/build/tokenizer.o qwen4/build/tokenizer.o inkling/build/tokenizer.o: %/build/tokenizer.o: %/src/tokenizer.cpp %/src/tokenizer.hpp %/src/json.hpp common/bpe.hpp common/json.hpp common/tokenizer_json.hpp
	$(MAKE) -C $* build/tokenizer.o

qwen/build/test_tokenizers: common/test_tokenizers.cpp common/utf8.hpp common/completion.hpp qwen/build/tokenizer.o qwen4/build/tokenizer.o inkling/build/tokenizer.o
	$(CXX) -O3 -fno-math-errno -std=c++20 -Wall -Wextra $(filter %.cpp %.o,$^) -o $@

# Guard against duplicating or directly indexing __constant__ WHT4 LUTs in kernels.
check-static:
	@if grep -rnE 'WHT4_LUT\[|WHT4_CODEBOOK\[' qwen/src qwen4/src inkling/src; then \
		echo "ERROR: Direct __constant__ WHT4 LUT indexing found! Use wht4_load_lut_reg + wht4_dequant_nibble from common/wht4.cuh."; \
		exit 1; \
	fi
	@echo "Static checks PASS (single WHT4 source of truth, zero direct constant-LUT indexing)"

check: check-static tests
	./qwen/build/test_tokenizers
	./qwen/build/test_vision_preprocess
	bash qwen4/tests/test_swift_profiles.sh
	python3 -B qwen4/experiments/swift-gptq/test_heretic.py
	python3 -B scripts/test_with_gpu.py
	python3 -B scripts/test_compare_inkling.py
	python3 -B scripts/test_reliability_campaign.py
	python3 -B proofs/baselines/test_tune_attn_res.py
	./qwen/build/test_golden
	./qwen/build/test_parsers
	./qwen/build/test_kernels
	./qwen/build/test_decode_exact
	./qwen/build/test_gqa_replay
	./qwen/build/test_sampling_replay
	./qwen/build/test_filter
	./qwen/build/test_marlin_w4
	./qwen/build/test_marlin_w8
	./qwen/build/test_batch_retirement
	./qwen/build/test_dflash2
	./qwen/build/test_dflash_attention
	./qwen4/build/test_stream_writer
	./qwen4/build/test_serving
	./qwen4/build/test_parsers
	./qwen4/build/test_vision_preprocess
	./qwen4/build/test_vision
	./qwen4/build/test_vision_linear
	./qwen4/build/test_vision_attention
	./qwen4/build/test_kernels
	./qwen4/build/test_decode_reductions
	./qwen4/build/test_router
	./qwen4/build/test_moe_decode
	./qwen4/build/test_moe_prefill
	./qwen4/build/test_gdn_m1
	./qwen4/build/test_qsa_selection
	./qwen4/build/test_sample_host
	./qwen4/build/qwen4-cuda --self-test
	./inkling/build/test_arena_upload
	./inkling/build/test_ibin
	./inkling/build/test_http_errors
	./inkling/build/test_kernels
	./inkling/build/test_norm_reuse
	./inkling/build/test_vision_preprocess
	./inkling/build/test_vision_attention
	./inkling/build/test_sampling
	./inkling/build/test_linear
	./inkling/build/test_attention_replay
	./inkling/build/test_route
	./inkling/build/test_attn_res
	./inkling/build/test_markov
	./inkling/build/test_experts
	./inkling/build/test_dspark_verify

clean:
	$(MAKE) -C qwen clean
	$(MAKE) -C qwen4 clean
	$(MAKE) -C inkling clean

SANITIZER ?= compute-sanitizer
.PHONY: check-racecheck
check-racecheck:
	@set -eu; log=$$(mktemp); trap 'rm -f "$$log"' EXIT; \
	$(MAKE) -C qwen build/test_reduction_reuse build/test_decode_exact build/test_marlin_w4 build/test_marlin_w8 build/test_dflash2 build/test_filter; \
	$(MAKE) -C qwen4 build/test_vision_attention build/test_qsa_selection build/test_gdn_m1 build/test_router build/test_kernels build/test_decode_reductions build/test_moe_decode build/test_moe_prefill; \
	$(MAKE) -C inkling build/test_reduction_reuse build/test_norm_reuse build/test_vision_attention build/test_sampling build/test_attn_res build/test_route build/test_experts build/test_linear; \
	for test in qwen/build/test_reduction_reuse inkling/build/test_reduction_reuse \
		inkling/build/test_norm_reuse inkling/build/test_vision_attention inkling/build/test_sampling inkling/build/test_attn_res inkling/build/test_route qwen/build/test_decode_exact \
		qwen/build/test_marlin_w4 qwen/build/test_marlin_w8 qwen/build/test_dflash2 qwen/build/test_filter qwen4/build/test_vision_attention qwen4/build/test_qsa_selection qwen4/build/test_gdn_m1 qwen4/build/test_router qwen4/build/test_kernels qwen4/build/test_decode_reductions \
		qwen4/build/test_moe_decode qwen4/build/test_moe_prefill inkling/build/test_experts inkling/build/test_linear; do \
		set -- "$$test"; \
		case "$$test" in inkling/build/test_sampling|inkling/build/test_linear|inkling/build/test_vision_attention|qwen4/build/test_vision_attention) set -- "$$test" --racecheck;; inkling/build/test_experts) set -- "$$test" --tiny;; qwen4/build/test_decode_reductions) set -- "$$test" --racecheck-ple;; qwen/build/test_decode_exact|qwen/build/test_filter|qwen4/build/test_moe_decode|qwen4/build/test_moe_prefill|qwen/build/test_marlin_w[48]|qwen4/build/test_qsa_selection|qwen4/build/test_gdn_m1|qwen4/build/test_kernels|inkling/build/test_attn_res) set -- "$$test" --racecheck;; esac; \
		"$(SANITIZER)" --tool racecheck --error-exitcode 1 --print-limit 20 \
			"$$@" >"$$log" 2>&1 || { cat "$$log"; exit 1; }; \
		cat "$$log"; grep -Eq 'RACECHECK SUMMARY: 0 hazards.*0 errors, 0 warnings' "$$log"; \
	done

LEAN ?= lean
PYTHON ?= python3
LEAN_DEPS := Algebra.lean Gated.lean Packing.lean Reference.lean Binary32.lean Rollback.lean Selection.lean Speculative.lean Trace.lean \
             Memory.lean Position.lean Reduction.lean Sparse.lean Rates.lean Work.lean WordCap.lean StrictPair.lean
LEAN_MODULES := $(filter-out Check.lean $(LEAN_DEPS),$(notdir $(wildcard proofs/*.lean)))
# Every executable timing checker contributes literal examples to this
# private file. Keep it only on request, after the Lean kernel has checked it.
begin_timings = export CUDA_TIMING_LEAN="$$build/Measurements.lean"; \
	printf '%s\n' 'import Timing' $(if $(filter check-proofs check-generation-pair,$@),'import Generation') 'set_option maxRecDepth 8192' >"$$CUDA_TIMING_LEAN"
verify_timings = count=$$(grep -c '^example : Timing\.' "$$CUDA_TIMING_LEAN"); \
	$(if $(filter check-proofs,$@),test "$$(grep -c '^example : Generation\.Verified ' "$$CUDA_TIMING_LEAN")" = 54; \
	test "$$(grep -c '^example : Timing\.MedianRates ' "$$CUDA_TIMING_LEAN")" = 64; \
	test "$$(grep -c '^example : Generation\.Seeded ' "$$CUDA_TIMING_LEAN")" = 25;) \
	$(LEAN) -DwarningAsError=true "$$CUDA_TIMING_LEAN"; \
	echo "Lean kernel checked $$count timing claims$(if $(filter check-proofs,$@), and 54 generation comparisons plus 25 seeded replays)"; \
	if test -n "$(PROOF_OUT)"; then (cd ..; set -C; cat "$$CUDA_TIMING_LEAN" > "$(PROOF_OUT)"); fi

.PHONY: check-proofs
check-proofs:
	$(PYTHON) -B proofs/baselines/check_pins.py speedups proofs/baselines/speedups
	@set -eu; cd proofs; \
	build=$$(mktemp -d); trap 'rm -rf "$$build"' EXIT; \
	export LC_ALL=C LEAN_PATH="$$build"; \
	for file in $(LEAN_DEPS) $(LEAN_MODULES); do \
		$(LEAN) -DwarningAsError=true -o "$$build/$${file%.lean}.olean" "$$file"; \
	done; \
	$(LEAN) -DwarningAsError=true Check.lean; \
	$(LEAN) -DwarningAsError=true baselines/CheckNegative.lean; \
	$(begin_timings); \
	$(LEAN) -DwarningAsError=true --run baselines/CheckReport.lean baselines; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckSuffix.lean baselines; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckSpeedups.lean baselines; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckKernelSpeedups.lean baselines; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckChange.lean speedups baselines; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckChange.lean history baselines; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckHistoryResults.lean baselines; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckChange.lean repeats baselines; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckChange.lean dispatch baselines; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckChange.lean draft baselines; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckChange.lean panels baselines; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckChange.lean prefill baselines; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckChange.lean paired baselines; \
	for pair in bf16:1004 wht4:1010; do \
		$(LEAN) -DwarningAsError=true --run baselines/CheckChange.lean \
			baselines/candidate/forward "$${pair%:*}" decode "$${pair#*:}" 1000 qwen4 baselines/candidate/reverse; \
	done; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckChange.lean \
		baselines/candidate/terminal/forward bf16 decode 105 100 qwen baselines/candidate/terminal/reverse; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckRates.lean baselines/timings; \
	$(LEAN) -DwarningAsError=true --run baselines/CheckDurations.lean baselines/timings; \
	for bound in pi:205 terminal:244 cyber:243 recheck/pi:200 recheck/terminal:230 recheck/cyber:230; do \
		set --; case "$$bound" in recheck/*) set -- "baselines/timings/$${bound%:*}.tokens" baselines/greedy.tsv;; esac; \
		$(LEAN) -DwarningAsError=true --run baselines/CheckTime.lean \
			"baselines/timings/$${bound%:*}.txt" "$${bound#*:}" 100 "$$@"; \
	done; \
	$(verify_timings)

# Check a saved set of numerical statements without rebuilding the
# engines or re-reading captures. Optional digest covers labels and order.
.PHONY: check-certificate
check-certificate:
	@set -eu; \
	test -n "$(CERTIFICATE)" || { echo "Set CERTIFICATE to a saved PROOF_OUT file"; exit 2; }; \
	build=$$(realpath -e "$$(mktemp -d)"); trap 'rm -rf "$$build"' EXIT; \
	set --; if test -n "$(CERTIFICATE_SHA256)"; then set -- --sha256 "$(CERTIFICATE_SHA256)"; fi; \
	$(PYTHON) -B proofs/baselines/certificate.py "$(CERTIFICATE)" "$$build/Claims.lean" "$$@"; \
	cd proofs; export LEAN_PATH="$$build"; \
	for mod in Reference Trace Speculative Work Rates Timing Generation; do \
		$(LEAN) -DwarningAsError=true -o "$$build/$$mod.olean" "$$mod.lean"; \
	done; \
	$(LEAN) -DwarningAsError=true "$$build/Claims.lean"; \
	echo "Lean kernel verified the numerical statements"

.PHONY: check-bindings
check-bindings:
	LEAN="$(LEAN)" PYTHON="$(PYTHON)" bash proofs/baselines/check_rows.sh --self-test
	$(MAKE) -C inkling build/test_dspark_verify
	./inkling/build/test_dspark_verify
	$(MAKE) -C qwen build/test_marlin_layout
	@set -eu; cd proofs; \
	build=$$(mktemp -d); trap 'rm -rf "$$build"' EXIT; \
	export LEAN_PATH="$$build"; \
	$(LEAN) -DwarningAsError=true -o "$$build/Packing.olean" Packing.lean; \
	$(LEAN) -DwarningAsError=true -o "$$build/Marlin.olean" Marlin.lean; \
	$(LEAN) -DwarningAsError=true --run baselines/Vectors.lean > "$$build/layout"; \
	../qwen/build/test_marlin_layout < "$$build/layout"

.PHONY: check-witness check-row
check-witness check-row:
	@set -eu; \
	test -n "$(SWIFT_CONTROL_DIR)" || { echo "Set SWIFT_CONTROL_DIR to a Swift replay directory"; exit 2; }; \
	root=$$(realpath -e -- "$(SWIFT_CONTROL_DIR)"); \
	$(PYTHON) -B proofs/baselines/check_pins.py $(if $(filter check-row,$@),swift-row52,swift-witness) "$$root"; \
	cd proofs; build=$$(mktemp -d); trap 'rm -rf "$$build"' EXIT; \
	export LEAN_PATH="$$build"; \
	for mod in Reference Binary32 WordCap Captured; do \
		$(LEAN) -DwarningAsError=true -o "$$build/$$mod.olean" "$$mod.lean"; \
	done; \
	$(LEAN) -DwarningAsError=true -o "$$build/RowLiteral.olean" baselines/RowLiteral.lean; \
	$(LEAN) -DwarningAsError=true --run baselines/Verify.lean $(if $(filter check-row,$@),row52) "$$root"; \
	if test "$@" = check-witness; then \
		for name in bf16 reconstructed-dense dense8-k8v5; do \
			dd if="$$root/$$name.f32" of="$$build/$$name.row52" bs=993280 skip=52 count=1 status=none; \
		done; \
		root=$$build; \
		$(PYTHON) -B baselines/check_pins.py swift-row52 "$$root"; \
	fi; \
	ROW52_DIR="$$root" $(LEAN) -DwarningAsError=true baselines/CheckWitness.lean

.PHONY: check-dispatch-rows check-repeat-rows
check-dispatch-rows:
	@test -n "$(DISPATCH_DIR)" || { echo "Set DISPATCH_DIR to the Terminal dispatch scores"; exit 2; }
	$(PYTHON) -B proofs/baselines/check_pins.py target/sample "$(DISPATCH_DIR)"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(DISPATCH_DIR)" proofs/baselines/target/sample.tsv --dispatch

check-repeat-rows:
	@test -n "$(REPEAT_DIR)" || { echo "Set REPEAT_DIR to the repeat prefill scores"; exit 2; }
	$(PYTHON) -B proofs/baselines/check_pins.py repeats "$(REPEAT_DIR)"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(REPEAT_DIR)" proofs/baselines/repeats.tsv

.PHONY: check-speedup-rows
check-speedup-rows:
	@test -n "$(SPEEDUP_DIR)" || { echo "Set SPEEDUP_DIR to the matched score captures"; exit 2; }
	LEAN="$(LEAN)" PYTHON="$(PYTHON)" bash proofs/baselines/check_rows.sh --speedups "$(SPEEDUP_DIR)"

.PHONY: check-controls check-baselines check-disagreements check-first check-continuation-first check-sparse check-qsa-decode check-fast
check-fast:
	@test -n "$(FAST_DIR)" || { echo "Set FAST_DIR to the Swift fast verifier score pairs"; exit 2; }
	$(PYTHON) -B proofs/baselines/fast_verify.py --rows "$(FAST_DIR)"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(FAST_DIR)" proofs/baselines/fast-verify.tsv --strict

check-qsa-decode:
	@test -n "$(QSA_DECODE_DIR)" || { echo "Set QSA_DECODE_DIR to the long-prompt replays"; exit 2; }
	$(PYTHON) -B proofs/baselines/check_pins.py qsa-decode "$(QSA_DECODE_DIR)"
	$(PYTHON) -B proofs/baselines/timing.py --suite qsa-decode --data proofs/baselines/timings/qsa-decode.txt
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(QSA_DECODE_DIR)" proofs/baselines/timings/qsa-decode.txt --long

check-sparse:
	@test -n "$(SPARSE_DIR)" || { echo "Set SPARSE_DIR to the sparse replays"; exit 2; }
	$(PYTHON) -B proofs/baselines/check_pins.py sparse "$(SPARSE_DIR)"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh --sparse "$(SPARSE_DIR)"

check-continuation-first:
	@test -n "$(CONTINUATION_FIRST_DIR)" || { echo "Set CONTINUATION_FIRST_DIR to the Qwen4 and Inkling score pairs"; exit 2; }
	$(PYTHON) -B proofs/baselines/check_pins.py continuation-first "$(CONTINUATION_FIRST_DIR)"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(CONTINUATION_FIRST_DIR)" proofs/baselines/continuation-first.tsv

check-first:
	@test -n "$(FIRST_DIR)" || { echo "Set FIRST_DIR to the first disagreement scores"; exit 2; }
	$(PYTHON) -B proofs/baselines/check_pins.py first "$(FIRST_DIR)"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(FIRST_DIR)" proofs/baselines/first.tsv

.PHONY: check-generation-rows
check-generation-rows: check-first check-continuation-first check-fast
	LEAN="$(LEAN)" bash proofs/baselines/check_pairs.sh --first "$(FIRST_DIR)" "$(CONTINUATION_FIRST_DIR)" "$(FAST_DIR)"

check-disagreements:
	@test -n "$(ROW_DIR)" || { echo "Set ROW_DIR to the extracted row pairs"; exit 2; }
	$(PYTHON) -B proofs/baselines/disagreements.py "$(ROW_DIR)"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(ROW_DIR)" proofs/baselines/disagreements.tsv --strict
	LEAN="$(LEAN)" bash proofs/baselines/check_pairs.sh "$(ROW_DIR)"

check-controls:
	@test -n "$(CONTROL_DIR)" || { echo "Set CONTROL_DIR to the replay root"; exit 2; }
	$(PYTHON) -B proofs/baselines/results.py "$(CONTROL_DIR)"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(CONTROL_DIR)" proofs/baselines/winners.tsv

.PHONY: check-revisions check-panels check-paired check-candidate check-history check-swift-history
check-history:
	$(PYTHON) -B proofs/baselines/history.py

check-revisions:
	@test -n "$(REVISION_DIR)" || { echo "Set REVISION_DIR to the historical replay root"; exit 2; }
	$(PYTHON) -B proofs/baselines/revisions.py "$(REVISION_DIR)"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(REVISION_DIR)" proofs/baselines/revisions.tsv

check-swift-history:
	@test -n "$(SWIFT_HISTORY_DIR)" || { echo "Set SWIFT_HISTORY_DIR to the Swift prefill runs"; exit 2; }
	$(PYTHON) -B proofs/baselines/swift_history.py "$(SWIFT_HISTORY_DIR)"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(SWIFT_HISTORY_DIR)" proofs/baselines/swift-history.tsv

.PHONY: check-prefill check-prefill-rows check-greedy check-continuations check-vision
check-vision:
	@test -n "$(VISION_DIR)" || { echo "Set VISION_DIR to the parent of cpu/, cuda/ and pair/"; exit 2; }
	$(PYTHON) -B proofs/baselines/vision_report.py "$(VISION_DIR)/cpu" "$(VISION_DIR)/cuda" "$(VISION_DIR)/pair"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh --vision "$(VISION_DIR)"

check-prefill check-prefill-rows:
	@test -n "$(PREFILL_DIR)" || { echo "Set PREFILL_DIR to the Swift prefill comparison"; exit 2; }
	$(PYTHON) -B proofs/baselines/prefill.py "$(PREFILL_DIR)" $(if $(filter check-prefill-rows,$@),--small)
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(PREFILL_DIR)" proofs/baselines/prefill.tsv

check-greedy:
	@test -n "$(GENERATION_DIR)" || { echo "Set GENERATION_DIR to the greedy replay directory"; exit 2; }
	$(PYTHON) -B proofs/baselines/greedy.py "$(GENERATION_DIR)"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(GENERATION_DIR)" proofs/baselines/greedy.tsv

check-continuations:
	@test -n "$(CONTINUATION_DIR)" || { echo "Set CONTINUATION_DIR to the Qwen4 and Inkling replay directory"; exit 2; }
	$(PYTHON) -B proofs/baselines/compare_continuations.py "$(CONTINUATION_DIR)"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(CONTINUATION_DIR)" proofs/baselines/continuations.tsv

check-panels:
	@test -n "$(PANEL_DIR)" || { echo "Set PANEL_DIR to the Qwen3.8 and Inkling replays"; exit 2; }
	$(PYTHON) -B proofs/baselines/panels.py "$(PANEL_DIR)"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(PANEL_DIR)" proofs/baselines/panels.tsv

check-paired:
	@test -n "$(PAIRED_DIR)" || { echo "Set PAIRED_DIR to the parent of paired/ and paired-reverse/"; exit 2; }
	$(PYTHON) -B proofs/baselines/paired.py "$(PAIRED_DIR)"
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$(PAIRED_DIR)" proofs/baselines/paired.tsv --paired

ENGINE ?= qwen4
PARITY ?= $(if $(filter check-generation-pair,$@),top1,bytes)
SOURCE_PARITY ?= report
MODE ?= $(if $(filter inkling,$(ENGINE)),wht4-swa-bf16,bf16)
STAGE ?= decode
NUM ?= 1
DEN ?= 1
# Gate one generation policy on all observed pairs. The caller records
# the four process logs and owns the identity of both builds and weights.
.PHONY: check-generation-pair
check-generation-pair:
	@set -eu; \
	test "$(PARITY)/$(SOURCE_PARITY)/$(STAGE)" = top1/report/decode || \
		{ echo "Generation logs support PARITY=top1 SOURCE_PARITY=report STAGE=decode only"; exit 2; }; \
	for arg in "$(CHANGE_DIR)" "$(EXPERIMENT)" "$(POLICY)"; do \
		test -n "$$arg" || { echo "Set CHANGE_DIR, EXPERIMENT and POLICY"; exit 2; }; \
	done; \
	root=$$(realpath -e -- "$(CHANGE_DIR)"); \
	build=$$(realpath -e "$$(mktemp -d)"); trap 'rm -rf "$$build"' EXIT; \
	cd proofs; export LEAN_PATH="$$build"; \
	for file in Reference Trace Speculative Work Rates Timing Generation; do \
		$(LEAN) -DwarningAsError=true -o "$$build/$$file.olean" "$$file.lean"; \
	done; \
	$(begin_timings); \
	$(LEAN) -DwarningAsError=true --run baselines/CheckSpeedups.lean baselines "$$root" \
		"$(EXPERIMENT)" "$(POLICY)" "$(NUM)" "$(DEN)"; \
	$(verify_timings)

.PHONY: check-pair check-score-pair
check-pair check-score-pair:
	@set -eu; \
	case "$(SOURCE_PARITY)" in report|top1) ;; *) echo "Use SOURCE_PARITY=report or top1"; exit 2;; esac; \
	for arg in "$(CHANGE_DIR)" "$(REVERSE_DIR)" "$(PACK)" "$(BEFORE_BUILD)" "$(AFTER_BUILD)"; do \
		test -n "$$arg" || { echo "Set CHANGE_DIR, REVERSE_DIR, PACK, BEFORE_BUILD and AFTER_BUILD"; exit 2; }; \
	done; \
	forward=$$(realpath -e -- "$(CHANGE_DIR)"); reverse=$$(realpath -e -- "$(REVERSE_DIR)"); \
	set --; if test -n "$(TOKENIZER)"; then set -- --tokenizer "$(TOKENIZER)"; fi; \
	if test "$@" = check-score-pair; then \
		test "$(PARITY)/$(SOURCE_PARITY)/$(NUM)/$(DEN)" = bytes/report/1/1 && test -z "$(PROOF_OUT)" || \
			{ echo "Use check-pair for timing, top-1, source or certificate options"; exit 2; }; \
		set -- "$$@" --check-scores "$(MODE)"; \
	fi; \
	export LEAN="$(LEAN)"; \
	$(PYTHON) -B proofs/baselines/record_change.py "$$forward" "$(ENGINE)" "$(PACK)" \
		"$(BEFORE_BUILD)" "$(AFTER_BUILD)" "$$@" --verify-pair "$$reverse"; \
	if test "$@" = check-score-pair; then exit 0; fi; \
	build=$$(realpath -e "$$(mktemp -d)"); trap 'rm -rf "$$build"' EXIT; \
	$(MAKE) --no-print-directory check-candidate CHANGE_DIR="$$forward" PROOF_OUT= PAIR_INDEX="$$build/forward.tsv" SOURCE_PARITY=report; \
	$(MAKE) --no-print-directory check-candidate CHANGE_DIR="$$reverse" PROOF_OUT= PAIR_INDEX="$$build/reverse.tsv" SOURCE_PARITY=report; \
	cd proofs; export CUDA_PAIR_INDICES="$$build" CUDA_SOURCE_PARITY="$(SOURCE_PARITY)"; \
	export LEAN_PATH="$$build"; \
	for file in Reference Trace Speculative Work Rates Timing; do \
		$(LEAN) -DwarningAsError=true -o "$$build/$$file.olean" "$$file.lean"; \
	done; \
	$(begin_timings); \
	$(LEAN) -DwarningAsError=true --run baselines/CheckChange.lean "$$forward" "$(MODE)" "$(STAGE)" \
		"$(NUM)" "$(DEN)" "$(ENGINE)" "$$reverse"; \
	$(verify_timings)

check-candidate:
	@set -eu; \
	test "$(SOURCE_PARITY)" = report || { echo "SOURCE_PARITY=top1 needs check-pair with a verified pack"; exit 2; }; \
	test -n "$(CHANGE_DIR)" || { echo "Set CHANGE_DIR to the parent of before/ and after/"; exit 2; }; \
	root=$$(realpath -e -- "$(CHANGE_DIR)"); \
	build=$$(mktemp -d); trap 'rm -rf "$$build"' EXIT; \
	case "$(ENGINE)" in \
	  qwen4) set -- proofs/baselines/revisions.py ;; \
	  inkling|qwen) set -- proofs/baselines/panels.py --engine "$(ENGINE)" ;; \
	  *) echo "Unsupported engine"; exit 2 ;; \
	esac; \
	index="$(PAIR_INDEX)"; if test -z "$$index"; then index="$$build/indices.tsv"; fi; \
	$(PYTHON) -B "$$@" "$$root" --gate "$(PARITY)" --mode "$(MODE)" \
	  --stage "$(STAGE)" --minimum "$(NUM)/$(DEN)" --index "$$index"; \
	LEAN="$(LEAN)" bash proofs/baselines/check_rows.sh "$$root" "$$index" \
	  --candidate "$(ENGINE)" "$(MODE)" "$(STAGE)" "$(PARITY)"; \
	cd proofs; export LEAN_PATH="$$build"; \
	for file in Reference Trace Speculative Work Rates Timing; do \
		$(LEAN) -DwarningAsError=true -o "$$build/$$file.olean" "$$file.lean"; \
	done; \
	$(begin_timings); \
	$(LEAN) -DwarningAsError=true --run baselines/CheckChange.lean "$$root" "$(MODE)" "$(STAGE)" "$(NUM)" "$(DEN)" "$(ENGINE)"; \
	$(verify_timings)

check-baselines:
	$(PYTHON) -B -m unittest discover -s proofs/baselines -p 'test_*.py'
	$(PYTHON) -B proofs/baselines/timing.py
	$(PYTHON) -B proofs/baselines/timing.py --check-report
	$(PYTHON) -B proofs/baselines/sparse.py
	$(PYTHON) -B proofs/baselines/continuations.py
	$(PYTHON) -B proofs/baselines/unbound_suffix.py
	$(PYTHON) -B proofs/baselines/speedups.py --check
	$(PYTHON) -B proofs/baselines/kernel_speedups.py --check
	$(PYTHON) -B proofs/baselines/fast_verify.py
	$(PYTHON) -B proofs/baselines/workers.py
	$(PYTHON) -B proofs/baselines/history_results.py
	$(PYTHON) -B proofs/baselines/repeats.py
	$(PYTHON) -B proofs/baselines/target_control.py
	$(PYTHON) -B proofs/baselines/draft.py

# Small local checks independent of access to real checkpoints or a GPU.
.PHONY: check-evidence
check-evidence: check-static check-proofs check-baselines check-bindings

# Includes the numerical fixtures shipped separately from Git.
EVIDENCE ?= evidence
.PHONY: check-portable
check-portable:
	@test -d "$(EVIDENCE)/swift" || { echo "Set EVIDENCE to the extracted evidence directory"; exit 2; }
	$(MAKE) --no-print-directory check-evidence check-row check-generation-rows check-disagreements check-prefill-rows check-vision \
		check-sparse SPARSE_DIR="$(EVIDENCE)/sparse" \
		check-qsa-decode QSA_DECODE_DIR="$(EVIDENCE)/qsa-decode" \
		FAST_DIR="$(EVIDENCE)/fast" \
		check-repeat-rows REPEAT_DIR="$(EVIDENCE)/repeats" \
		check-dispatch-rows DISPATCH_DIR="$(EVIDENCE)/dispatch" \
		CONTINUATION_FIRST_DIR="$(EVIDENCE)/moe" \
		FIRST_DIR="$(EVIDENCE)/first" \
		SWIFT_CONTROL_DIR="$(EVIDENCE)/swift" ROW_DIR="$(EVIDENCE)/strict" \
		PREFILL_DIR="$(EVIDENCE)/prefill" VISION_DIR="$(EVIDENCE)/vision"

# Opt-in external backend. The core build remains offline.
.PHONY: glimmer glimmer-gguf glimmer-turbo check-glimmer check-glimmer-http check-glimmer-turbo
glimmer:
	bash glimmer/strata/build.sh

glimmer-turbo:
	GLIMMER_TURBO=1 bash glimmer/build.sh

# CPU-only tests against the current patched sources. Recompile on every run
# so updates to any transitive llama.cpp header are always included.
check-glimmer-turbo:
	$(PYTHON) -B glimmer/turbo/test_bench_amuse.py
	$(PYTHON) -B glimmer/turbo/test_lora_compose.py
	@set -eu; src=glimmer/build/llama-turbo; \
		if ! git -C "$$src" apply --reverse --check --include=common/sampling.cpp \
			--include=src/llama-kv-state.h "$(CURDIR)/glimmer/turbo/glimmer-serving.patch" || \
		   ! git -C "$$src" apply --reverse --check "$(CURDIR)/glimmer/turbo/glimmer-kv-skip.patch"; then \
			echo "Missing or stale Glimmer Turbo sources. Run make glimmer-turbo first." >&2; exit 2; \
		fi; \
		testbin=$$(mktemp); trap 'rm -f "$$testbin"' EXIT; \
		$(CXX) -std=c++20 -O2 -fno-math-errno -ffunction-sections -fdata-sections -Wl,--gc-sections \
			-I"$$src/common" -I"$$src/src" -I"$$src/include" -I"$$src/vendor" -I"$$src/ggml/include" \
			glimmer/turbo/test_serving.cpp -o "$$testbin"; \
		"$$testbin"

glimmer-gguf:
	bash glimmer/build.sh

check-glimmer-http:
	python3 -B glimmer/strata/test_serve.py

check-glimmer:
	python3 -B glimmer/test_engine.py
	python3 -B glimmer/test_edit.py
	python3 -B glimmer/test_four.py
	python3 -B glimmer/test_context_four.py
	python3 -B glimmer/strata/test_inputs.py
	python3 -B glimmer/strata/test_fidelity.py
	python3 -B glimmer/strata/test_messages.py
	python3 -B glimmer/strata/test_workers.py
	@set -e; testbin=$$(mktemp); trap 'rm -f "$$testbin"' EXIT; \
	    for test in test_uniform test_greedy test_mask strata/test_suffix; do \
	        $(CXX) -std=c++20 -O2 -Wall -Wextra -Werror "glimmer/$$test.cpp" -o "$$testbin"; "$$testbin"; \
	    done

.PHONY: check-glimmer-four
GLIMMER_RESULTS := glimmer/results/four
check-glimmer-four:
	$(LEAN) -DwarningAsError=true proofs/GlimmerFour.lean
	$(LEAN) -DwarningAsError=true proofs/GlimmerSelect.lean
	$(LEAN) -DwarningAsError=true proofs/glimmer/StrataBounds.lean
	$(LEAN) -DwarningAsError=true --run proofs/glimmer/CheckStrata.lean glimmer/results
	$(LEAN) -DwarningAsError=true --run proofs/glimmer/CheckGlimmer.lean glimmer/results/window-stock.jsonl glimmer/results/window-open.jsonl
	$(LEAN) -DwarningAsError=true --run proofs/glimmer/CheckGlimmerContext.lean \
	    $(GLIMMER_RESULTS)/context-stock.json $(GLIMMER_RESULTS)/context-open.json
	$(LEAN) -DwarningAsError=true --run proofs/glimmer/CheckGlimmerFour.lean $(GLIMMER_RESULTS)/*/*.jsonl
	$(LEAN) -DwarningAsError=true --run proofs/glimmer/CheckGlimmerFour.lean \
	    -- --require four3 60 --faster-than pool $(GLIMMER_RESULTS)/tensor/*-sort.jsonl $(GLIMMER_RESULTS)/tensor/*-chat.jsonl
	$(LEAN) -DwarningAsError=true --run proofs/glimmer/CheckGlimmerFour.lean \
	    -- --require four3 50 --faster-than aligned $(GLIMMER_RESULTS)/legacy/*-sort.jsonl

# Separate, opt-in pinned GGUF backend, like glimmer-turbo.
.PHONY: nemochonk check-nemochonk check-nemochonk-proofs
nemochonk:
	bash nemochonk/build.sh

# Fast iteration on the batching proof. check-proofs also audits all axioms
# and replays the full repository's historical measurements.
check-nemochonk-proofs:
	@set -eu; cd proofs; \
	build=$$(mktemp -d); trap 'rm -rf "$$build"' EXIT; \
	export LEAN_PATH="$$build"; \
	$(LEAN) -DwarningAsError=true -o "$$build/Rates.olean" Rates.lean; \
	$(LEAN) -DwarningAsError=true NemoPacked.lean

check-nemochonk: CUDA_ROOT ?= $(shell awk '/^CUDA_ROOT *:=/{print $$3;exit}' qwen/Makefile)
check-nemochonk:
	bash nemochonk/test_fetch.sh
	@set -eu; temp=$$(mktemp -d); trap 'rm -rf "$$temp"' EXIT; \
	$(CXX) -std=c++20 -O2 -pthread nemochonk/test_slots.cpp -o "$$temp/slots"; "$$temp/slots"; \
	for test in gather hc r4 edit; do \
	    "$(CUDA_ROOT)/bin/nvcc" -arch=sm_86 -std=c++20 -O3 -use_fast_math -cudart static \
	        -Xcompiler=-fno-math-errno -Xptxas=-v nemochonk/test_$$test.cu -lcublas -o "$$temp/$$test"; \
	    "$$temp/$$test"; \
	done; \
	if [ -f nemochonk/build/strata-src/engine/src/nemochonk/ncx/ncx_iq_codec.cuh ]; then \
	    engine=nemochonk/build/strata-src/engine; src=$$engine/src/nemochonk; \
	    set -- "$(CUDA_ROOT)/bin/nvcc" -arch=sm_86 -std=c++17 -O3 --expt-relaxed-constexpr -cudart static \
	        -Xcompiler=-fno-math-errno --split-compile=8 -I"$$src/ncx" -I"$$src" -I"$$engine/include"; \
	    "$$@" -Xptxas=-v nemochonk/test_iq_sm86.cu -o "$$temp/iq_sm86"; \
	    "$$temp/iq_sm86"; \
	    "$$@" -Xptxas=-v nemochonk/test_trunk_tc.cu -o "$$temp/trunk_tc"; \
	    "$$temp/trunk_tc"; \
	    core_obj=nemochonk/build/strata-86/CMakeFiles/nemochonk_core.dir/nc_kernels.cu.o; \
	    if [ ! -f "$$core_obj" ] || [ "$$src/nc_kernels.cu" -nt "$$core_obj" ] || [ "$$src/nc_trunk_fused.inc" -nt "$$core_obj" ] || [ "$$src/nc_kernels.cuh" -nt "$$core_obj" ]; then \
	        "$$@" --use_fast_math -c "$$src/nc_kernels.cu" -o "$$temp/core.o"; \
	        core_obj="$$temp/core.o"; \
	    fi; \
	    quant_obj=nemochonk/build/strata-86/CMakeFiles/nemochonk_core.dir/nc_kquant_kernels.cu.o; \
	    if [ ! -f "$$quant_obj" ] || [ "$$src/nc_kquant_kernels.cu" -nt "$$quant_obj" ] || [ "$$src/nc_kernels.cuh" -nt "$$quant_obj" ]; then \
	        "$$@" --use_fast_math -c "$$src/nc_kquant_kernels.cu" -o "$$temp/quant.o"; \
	        quant_obj="$$temp/quant.o"; \
	    fi; \
	    for test in dsa argmax rms_up draft_fuse stage packed_fast; do \
	        "$$@" nemochonk/test_$$test.cu "$$core_obj" "$$quant_obj" -lcublas -o "$$temp/$$test"; \
	        "$$temp/$$test"; \
	    done; \
	    ncx_kobj=nemochonk/build/strata-86/CMakeFiles/ncx.dir/ncx/ncx_kernels.cu.o; \
	    for dep in ncx_kernels.cu ncx_kernels.hpp ncx_gdp_prefill.cuh nemo-trunk-tc.cuh ncx_mtp_kernels.cuh; do \
	        if [ ! -f "$$ncx_kobj" ] || [ "$$src/ncx/$$dep" -nt "$$ncx_kobj" ]; then \
	            "$$@" -c "$$src/ncx/ncx_kernels.cu" -o "$$temp/ncx_kernels.o"; \
	            ncx_kobj="$$temp/ncx_kernels.o"; \
	            break; \
	        fi; \
	    done; \
	    for test in packed_gdp batch_mtp; do \
	        "$$@" nemochonk/test_$$test.cu "$$ncx_kobj" "$$core_obj" "$$quant_obj" -lcublas -o "$$temp/$$test"; \
	        "$$temp/$$test"; \
	    done; \
	fi

.PHONY: nemochonk-strata
nemochonk-strata:
	bash nemochonk/build-strata.sh
