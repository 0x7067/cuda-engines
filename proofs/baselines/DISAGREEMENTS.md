# Strict changes of winner

The first disagreement with a unique winner on both sides is shown for
each listed pair. Search order is the 127 trace rows then the 128 panel
rows, with zero-based indices. Inkling and the Qwen3.8 historical
builds have only the panel. Each winner
is followed by its score and the highest score of *any other* token.
Displayed scores are rounded for readability. The checker reads all
binary32 values, rejects infinities, NaNs and top ties, and checks the
runner-up as well. The examples disprove universal top-1 parity on the
recorded inputs. For counts including ties and matches, see the
[source controls](COMPARISONS.md), [Qwen4 builds](REVISIONS.md),
[Qwen3.8 and Inkling builds](PANEL-HISTORY.md) and [Swift prefill](SWIFT-HISTORY.md).

| Pair | Reference | Candidate | Row | Reference top two | Candidate top two |
|---|---|---|---|---|---|
| 001.rows | swift/bf16 | swift/kv-bf16 | trace 4 | 3296 (5.96875 vs 5.84375) | 198 (5.53125 vs 4.25) |
| 002.rows | swift/bf16 | swift/reconstructed | trace 4 | 3296 (5.96875 vs 5.84375) | 198 (5.1875 vs 4.21875) |
| 003.rows | swift/reconstructed | swift/kv-bf16 | trace 9 | 10 (8.0625 vs 7.8125) | 198 (8.625 vs 7.8125) |
| 004.rows | swift/kv-bf16 | swift/kv-int8 | trace 9 | 198 (8.625 vs 7.8125) | 10 (7.71875 vs 7.6875) |
| 005.rows | swift/bf16 | swift/kv-int8 | trace 4 | 3296 (5.96875 vs 5.84375) | 198 (5.5625 vs 4.28125) |
| 006.rows | swift/kv-bf16 | swift/kv-wht4 | trace 13 | 248068 (11.625 vs 11.3125) | 34 (11.375 vs 10.75) |
| 007.rows | swift/bf16 | swift/kv-wht4 | trace 4 | 3296 (5.96875 vs 5.84375) | 198 (5.46875 vs 4.34375) |
| 008.rows | swift/kv-bf16 | swift/kv-k8v4 | trace 9 | 198 (8.625 vs 7.8125) | 12 (7.59375 vs 7.34375) |
| 009.rows | swift/bf16 | swift/kv-k8v4 | trace 4 | 3296 (5.96875 vs 5.84375) | 198 (5.53125 vs 4.53125) |
| 010.rows | swift/kv-bf16 | swift/kv-k8v5 | trace 9 | 198 (8.625 vs 7.8125) | 10 (7.15625 vs 6.96875) |
| 011.rows | swift/bf16 | swift/kv-k8v5 | trace 4 | 3296 (5.96875 vs 5.84375) | 198 (5.65625 vs 4.4375) |
| 012.rows | swift/bf16 | swift/reconstructed-dense | trace 4 | 3296 (5.96875 vs 5.84375) | 198 (6.15625 vs 4.90625) |
| 013.rows | swift/reconstructed-dense | swift/dense8-bf16 | trace 7 | 198 (8 vs 6.8125) | 3296 (7.53125 vs 7.28125) |
| 014.rows | swift/bf16 | swift/dense8-bf16 | trace 4 | 3296 (5.96875 vs 5.84375) | 198 (5.5625 vs 4.96875) |
| 015.rows | swift/dense8-bf16 | swift/dense8-int8 | trace 13 | 34 (11.125 vs 11) | 82 (11.0625 vs 11) |
| 016.rows | swift/bf16 | swift/dense8-int8 | trace 4 | 3296 (5.96875 vs 5.84375) | 198 (5.4375 vs 4.875) |
| 017.rows | swift/dense8-bf16 | swift/dense8-wht4 | trace 13 | 34 (11.125 vs 11) | 82 (11.5 vs 11.25) |
| 018.rows | swift/bf16 | swift/dense8-wht4 | trace 7 | 198 (7.59375 vs 6.15625) | 3296 (7.6875 vs 7.40625) |
| 019.rows | swift/dense8-bf16 | swift/dense8-k8v4 | trace 13 | 34 (11.125 vs 11) | 82 (11.25 vs 11.1875) |
| 020.rows | swift/bf16 | swift/dense8-k8v4 | trace 4 | 3296 (5.96875 vs 5.84375) | 198 (5.28125 vs 5.1875) |
| 021.rows | swift/dense8-bf16 | swift/dense8-k8v5 | trace 4 | 198 (5.5625 vs 4.96875) | 3296 (5.40625 vs 5.15625) |
| 022.rows | swift/bf16 | swift/dense8-k8v5 | trace 9 | 198 (10.3125 vs 7.15625) | 16 (7.09375 vs 6.84375) |
| 023.rows | swift/kv-k8v5 | swift/dense8-k8v5 | trace 4 | 198 (5.65625 vs 4.4375) | 3296 (5.40625 vs 5.15625) |
| 024.rows | unbound/bf16 | unbound/kv-bf16 | trace 13 | 198 (11.875 vs 11.6875) | 248068 (13.5 vs 10.0625) |
| 025.rows | unbound/bf16 | unbound/reconstructed | trace 13 | 198 (11.875 vs 11.6875) | 248068 (13.375 vs 10.1875) |
| 026.rows | unbound/reconstructed | unbound/kv-bf16 | trace 24 | 314 (17 vs 16.875) | 318 (17.625 vs 16.75) |
| 027.rows | unbound/kv-bf16 | unbound/kv-int8 | trace 36 | 5010 (11.0625 vs 10.8125) | 220 (11.125 vs 11.0625) |
| 028.rows | unbound/bf16 | unbound/kv-int8 | trace 13 | 198 (11.875 vs 11.6875) | 248068 (13.4375 vs 10.375) |
| 029.rows | unbound/kv-bf16 | unbound/kv-wht4 | trace 28 | 12103 (13.5625 vs 13.25) | 13139 (13.3125 vs 12.5625) |
| 030.rows | unbound/bf16 | unbound/kv-wht4 | trace 13 | 198 (11.875 vs 11.6875) | 248068 (13.625 vs 10.25) |
| 031.rows | unbound/kv-bf16 | unbound/kv-k8v4 | trace 43 | 271 (13.5 vs 13.3125) | 248044 (13.125 vs 12.6875) |
| 032.rows | unbound/bf16 | unbound/kv-k8v4 | trace 13 | 198 (11.875 vs 11.6875) | 248068 (13.4375 vs 10.25) |
| 033.rows | unbound/kv-bf16 | unbound/kv-k8v5 | trace 43 | 271 (13.5 vs 13.3125) | 248044 (13.8125 vs 13.3125) |
| 034.rows | unbound/bf16 | unbound/kv-k8v5 | trace 13 | 198 (11.875 vs 11.6875) | 248068 (13.5 vs 10.0625) |
| 035.rows | qwen4/bf16 | qwen4/kv-bf16 | trace 14 | 20 (11.375 vs 10.375) | 760 (10.875 vs 10.0625) |
| 036.rows | qwen4/bf16 | qwen4/reconstructed | trace 14 | 20 (11.375 vs 10.375) | 760 (10.625 vs 9.8125) |
| 037.rows | qwen4/reconstructed | qwen4/kv-bf16 | trace 15 | 82 (11.875 vs 11.8125) | 248068 (12.0625 vs 11.5625) |
| 038.rows | qwen4/kv-bf16 | qwen4/kv-int8 | trace 9 | 198 (7.65625 vs 7.40625) | 452 (7.59375 vs 7.4375) |
| 039.rows | qwen4/bf16 | qwen4/kv-int8 | trace 9 | 198 (9.8125 vs 6.84375) | 452 (7.59375 vs 7.4375) |
| 040.rows | qwen4/kv-bf16 | qwen4/kv-wht4 | trace 9 | 198 (7.65625 vs 7.40625) | 12 (7.375 vs 6.90625) |
| 041.rows | qwen4/bf16 | qwen4/kv-wht4 | trace 9 | 198 (9.8125 vs 6.84375) | 12 (7.375 vs 6.90625) |
| 042.rows | qwen4/kv-bf16 | qwen4/kv-k8v4 | trace 19 | 615 (10.125 vs 9.875) | 2423 (10.4375 vs 10.375) |
| 043.rows | qwen4/bf16 | qwen4/kv-k8v4 | trace 14 | 20 (11.375 vs 10.375) | 760 (11.125 vs 10.25) |
| 044.rows | qwen4/kv-bf16 | qwen4/kv-k8v5 | trace 9 | 198 (7.65625 vs 7.40625) | 10 (6.96875 vs 6.9375) |
| 045.rows | qwen4/bf16 | qwen4/kv-k8v5 | trace 9 | 198 (9.8125 vs 6.84375) | 10 (6.96875 vs 6.9375) |
| 046.rows | pi/bf16 | pi/native | trace 5 | 1496 (18.5 vs 15.9375) | 220 (19.375 vs 19.125) |
| 047.rows | pi/bf16 | pi/autoround | trace 5 | 1496 (18.5 vs 15.9375) | 220 (19.25 vs 19) |
| 048.rows | pi/bf16 | pi/kv-int8 | trace 8 | 1496 (20.125 vs 18.375) | 248046 (17.25 vs 16.5) |
| 049.rows | pi/native | pi/kv-wht4 | trace 26 | 5255 (16.375 vs 16.25) | 248046 (16.625 vs 16.25) |
| 050.rows | pi/bf16 | pi/kv-wht4 | trace 5 | 1496 (18.5 vs 15.9375) | 220 (18.875 vs 18.625) |
| 051.rows | terminal/bf16 | terminal/native | trace 19 | 248046 (18.375 vs 17.375) | 4072 (17.5 vs 17.25) |
| 052.rows | terminal/bf16 | terminal/autoround | trace 15 | 271 (30.625 vs 29) | 248046 (28.25 vs 28.125) |
| 053.rows | terminal/bf16 | terminal/kv-int8 | trace 19 | 248046 (18.375 vs 17.375) | 4072 (17.5 vs 17.25) |
| 054.rows | terminal/native | terminal/kv-wht4 | trace 11 | 25749 (22.25 vs 21.25) | 248046 (21.125 vs 20.625) |
| 055.rows | terminal/bf16 | terminal/kv-wht4 | trace 11 | 25749 (24.625 vs 20) | 248046 (21.125 vs 20.625) |
| 056.rows | cyber/bf16 | cyber/native | trace 4 | 25 (16.25 vs 12.625) | 4879 (17.25 vs 15.125) |
| 057.rows | cyber/bf16 | cyber/reconstructed | trace 4 | 25 (16.25 vs 12.625) | 4879 (17.25 vs 15.0625) |
| 058.rows | cyber/bf16 | cyber/kv-int8 | trace 4 | 25 (16.25 vs 12.625) | 4879 (17.125 vs 15.0625) |
| 059.rows | cyber/bf16 | cyber/kv-wht4 | trace 4 | 25 (16.25 vs 12.625) | 4879 (17.75 vs 14.6875) |
| 060.rows | inkling/source | inkling/native | panel 34 | 3156 (9.92463 vs 9.30781) | 131434 (8.10199 vs 7.71491) |
| 061.rows | inkling/head8 | inkling/native | panel 34 | 3156 (9.92463 vs 9.25129) | 131434 (8.10199 vs 7.71491) |
| 062.rows | 743931d/bf16 | 260bb9b/bf16 | trace 9 | 198 (7.34375 vs 7.09375) | 452 (7.0625 vs 6.90625) |
| 063.rows | 260bb9b/bf16 | 14da20b/bf16 | trace 9 | 452 (7.0625 vs 6.90625) | 198 (8.0625 vs 8) |
| 064.rows | ba634eb/bf16 | 00a5cb8/bf16 | trace 9 | 198 (8.0625 vs 8) | 452 (7.90625 vs 7.4375) |
| 065.rows | 00a5cb8/bf16 | 2093b92/bf16 | trace 9 | 452 (7.90625 vs 7.4375) | 198 (7.25 vs 7.125) |
| 066.rows | 2093b92/bf16 | 24e8f58/bf16 | trace 18 | 348 (11.9375 vs 11.75) | 2423 (12.0625 vs 11.9375) |
| 067.rows | 5350d83/bf16 | 279a4f6/bf16 | panel 57 | 13390 (19.375 vs 19.125) | 3715 (19.5 vs 19.125) |
| 068.rows | ad3ce4f/bf16 | ce87479/bf16 | panel 34 | 3147 (22 vs 21.75) | 763 (21 vs 20.75) |
| 069.rows | 743931d/bf16 | 3b511d3/bf16 | trace 33 | 506 (14.5625 vs 14.1875) | 513 (14.25 vs 14.125) |
| 070.rows | 743931d/wht4 | 260bb9b/wht4 | trace 19 | 615 (10.875 vs 10.125) | 2423 (10.3125 vs 10) |
| 071.rows | 260bb9b/wht4 | 14da20b/wht4 | trace 25 | 5255 (11.6875 vs 11.5625) | 11592 (11.625 vs 11.5625) |
| 072.rows | ba634eb/wht4 | 00a5cb8/wht4 | trace 35 | 2542 (13.25 vs 13) | 264 (13.125 vs 13.0625) |
| 073.rows | 00a5cb8/wht4 | 2093b92/wht4 | trace 25 | 11592 (11.75 vs 11.5) | 12103 (11.5 vs 11.375) |
| 074.rows | 2093b92/wht4 | 24e8f58/wht4 | trace 9 | 198 (7.5625 vs 6.84375) | 12 (7.375 vs 6.90625) |
| 075.rows | 5350d83/wht4 | 279a4f6/wht4 | panel 10 | 220 (22.75 vs 22) | 492 (22.75 vs 22.625) |
| 076.rows | ad3ce4f/wht4 | ce87479/wht4 | panel 10 | 492 (22.75 vs 22.625) | 220 (22.5 vs 22.375) |
| 077.rows | 743931d/wht4 | 3b511d3/wht4 | trace 9 | 198 (8.25 vs 6.75) | 12 (7.375 vs 6.90625) |
| 078.rows | inkling/ddca28b | inkling/3381af5 | panel 112 | 149884 (27.198 vs 27.1682) | 149951 (27.1845 vs 27.1183) |
| 079.rows | inkling/3381af5 | inkling/41549fb | panel 10 | 150583 (24.4695 vs 24.4444) | 220 (24.7662 vs 24.5072) |
| 080.rows | inkling/8a499a1 | inkling/5fbf69c | panel 10 | 220 (24.7662 vs 24.5072) | 150583 (24.707 vs 24.3709) |
| 081.rows | inkling/86796fa | inkling/1a90a20 | panel 17 | 220 (26.753 vs 26.3666) | 150125 (26.6298 vs 26.5228) |
| 082.rows | ad3ce4f/kv-k8v5 | ce87479/kv-k8v5 | panel 33 | 8656 (20.25 vs 19.5) | 14764 (19.75 vs 19.5) |
| 083.rows | ad3ce4f/kv-k8v5 | recurrent/kv-k8v5 | panel 35 | 3692 (19.5 vs 19.25) | 14764 (21 vs 20.375) |
| 084.rows | ad3ce4f/kv-k8v5 | routes/kv-k8v5 | panel 57 | 3715 (19.375 vs 18.875) | 1334 (19 vs 18.5) |
| 085.rows | recurrent/kv-k8v5 | ce87479/kv-k8v5 | panel 33 | 8656 (20.625 vs 19.125) | 14764 (19.75 vs 19.5) |
| 086.rows | routes/kv-k8v5 | ce87479/kv-k8v5 | panel 33 | 8656 (20.375 vs 19.5) | 14764 (19.75 vs 19.5) |
| 087.rows | ad3ce4f/kv-bf16 | ce87479/kv-bf16 | panel 35 | 3692 (18.75 vs 17.875) | 14764 (20.875 vs 20.625) |
| 088.rows | ad3ce4f/kv-bf16 | recurrent/kv-bf16 | panel 1 | 10562 (20.375 vs 19.875) | 14733 (20.375 vs 20.125) |
| 089.rows | ad3ce4f/kv-bf16 | routes/kv-bf16 | panel 75 | 178389 (17.625 vs 17.5) | 401 (16.875 vs 16.75) |
| 090.rows | recurrent/kv-bf16 | ce87479/kv-bf16 | panel 35 | 3692 (19.75 vs 18.5) | 14764 (20.875 vs 20.625) |
| 091.rows | routes/kv-bf16 | ce87479/kv-bf16 | panel 35 | 3692 (21 vs 20.375) | 14764 (20.875 vs 20.625) |
