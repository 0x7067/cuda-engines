# Swift expert routing on a single RTX 3090

## Decision

Keep the trained eight routed experts and one gated shared expert in the
Swift profile. The 16-expert runs changed the answers. They did not show
a consistent improvement in response time or correctness on these tasks.
The deployment keeps one shared DFlash 2 drafter at two proposals.

The [original report](https://www.reddit.com/r/Qwen_AI/comments/1yi1ic3/ran_qwen435ba3b_at_k16_active_experts_instead_of/)
used the base Qwen4-35B-A3B in NVFP4 on a 96 GB RTX PRO 6000 Blackwell,
SGLang and FP8 KV. The author reported 144 to 157 correct out of 210
at high effort and about 12% less total time. The
[author's step timings](https://gist.github.com/namastex888/89d6b67857b793d7cd961258d286dedc)
show 5.4% extra time at batch one and 0.8% at batch 32. The underlying
[paper](https://arxiv.org/abs/2612.13386) studied reducing the expert
count. The community experiment applied its method in the other direction.

## Local experiment

On 2026-12-12, an offline build of `6f8c44a` used Swift, CUDA 13.2,
SM86, 300 W, W4A16 routed experts, W8 dense projections and host PLE,
K8V5, radix QSA, one 262,144-token worker and 512-token prompt chunks.
Each run used the same DFlash 2 weights, 98,304-ID proposal shortlist,
two adaptive proposals and full target verification. It used temperature
1, top-k 20, top-p 0.95, no penalties and seed 42 reset for each task.
The output limits were 3,072 at high and 6,144 at xhigh.

For each token let p be the router softmax in decreasing order. Stock
uses the first eight probabilities divided by their sum. Plain 16 uses
the first sixteen divided by their sum. Corrected 16 divides each of the
first sixteen by the sum of just the first eight. This implements
Equation 4 by changing the normalizer in the router. The shared expert
keeps its original gate. The study expanded the routing buffers and
specialized the grouped and fused expert kernels for sixteen. It used
fresh model state and CUDA graphs per policy. All three policies passed
a CPU check of prefill and decode weights, including tied logits. The
stock control reproduced 127 full-vocabulary logit rows byte for byte.
Greedy and sampled counting and code checks matched their respective
target IDs and terminal RNG state for each policy.

The panel contains 24 examples in each of five groups. They are GSM8K
test questions, MMLU-Pro computer science test questions, Python
expression tracing, Portuguese word problems and JSON scheduling with
date arithmetic. The first eight in each group came from seed 143, with
sixteen more from seed 607. All 120 prompts are distinct. The additional
80 were selected after the first 40 high-effort results. No seed or model
selection used their answers. Both efforts ran the same 120 questions.
The high-effort numbers combine two runs of 40 and 80 prompts. These
local tasks differ from the original 210 and the smaller synthetic groups
reuse task templates.

Strict scoring requires a complete answer in the requested format,
comparing JSON by value and type. For a second score, introduced after
seeing Markdown on the initial high-effort run, the scorer removes one
outer bold, inline code or code fence wrapper. It does not extract an
answer from prose. A capped answer scores zero. Only stock high hit its
cap, once. Times sum prefill and generation for one request at a time,
including thinking and EOS. They exclude model loading, warm-up, token
encoding, HTTP and grading. Decode rates exclude prefill and first token.

| Effort | Routing | Strict /120 | Allow wrapper /120 | Output tokens | Total s | Median s | Decode tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| high | Stock 8 | 78 | 110 | 24,422 | 123.06 | 0.733 | 224.2 |
| high | Plain 16 | 85 | 90 | 20,118 | 129.63 | 0.715 | 186.1 |
| high | Corrected 16 | 84 | 101 | 20,787 | 130.37 | 0.726 | 190.7 |
| xhigh | Stock 8 | 71 | 102 | 26,687 | 133.78 | 0.856 | 223.4 |
| xhigh | Plain 16 | 86 | 95 | 22,930 | 143.55 | 0.971 | 187.9 |
| xhigh | Corrected 16 | 73 | 103 | 20,335 | 129.29 | 0.876 | 188.6 |

At high, corrected 16 saved 14.9% of tokens and took 5.9% longer. At
xhigh, it saved 23.8% of tokens and 3.4% of aggregate time, though just
42 of 120 individual responses were faster. Paired bootstrap intervals
for the time ratio were 0.80–1.41 at high and 0.83–1.10 at xhigh
(10,000 resamples of prompts). Repeated templates, fixed policy order
and a single sampling seed limit generalization. These intervals only
capture variability across the sampled cases.

One xhigh computer science question (`cs-10385-b`) saved 7.46 s, more
than the entire panel's 4.49 s net saving. Stock generated 1,684 tokens
and missed it. Corrected 16 answered correctly in 182 tokens. Omitting
each question in turn gave total time ratios from 0.941 to 1.024 for
corrected 16 relative to stock. Dropping only this largest win made
corrected 16 take 2.4% longer. All scores above retain every case.

Corrected 16 added 13 strict successes and lost 7 at high. It added
17 and lost 15 at xhigh. Two-sided exact paired tests give p = 0.263
and 0.860. Plain 16 gave the highest strict scores, particularly on
Portuguese formatting. At xhigh it got 22/24 strict Portuguese answers
versus 11/24 for stock. After removing wrappers it got only 4/24 Python
expressions right versus 14/24 for stock. The xhigh scheduling JSON
scores were 24/24 stock, 24/24 plain and 23/24 corrected. The small panel measures
prompt compliance and short-answer accuracy. General reasoning quality remains
an open question.

## Python programming

A separate xhigh panel used 24 original, self-contained Python function
tasks for lists, strings, intervals and grids. Each description bounded
the input size and requested one code block, builtins only. The judge
ran the functions in a disposable Linux microVM without networking.
Each task had 64 deterministic inputs with expected results generated
separately by exhaustive search or direct calculation. The judge stopped
a task at the first mismatch and required exact result types. All 72
generations reached EOS and all misses produced wrong values.

| Routing | All tests passed /24 | Tokens | Total s | Median s |
|---|---:|---:|---:|---:|
| Stock 8 | 22 | 25,064 | 122.27 | 3.446 |
| Plain 16 | 23 | 25,754 | 153.09 | 4.998 |
| Corrected 16 | 18 | 22,814 | 135.60 | 3.804 |

Plain 16 recovered both stock misses and lost one other task. Corrected
16 also recovered both misses but lost six other tasks. The wall times
include prefill and generation and exclude judging. These are small,
bounded Python problems with a single sample per prompt. This is a local
check of function writing.
The original Polyglot suite and its score are not directly comparable.
