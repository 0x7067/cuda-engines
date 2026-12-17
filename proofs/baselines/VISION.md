# Vision controls

The same synthetic gradient and BF16 weights are used by both upstream
Transformers runs and both resident SM86 encoders. Before is `ce87479`.
After includes the `a55a69c` tiling changes. The 0.995 threshold applies
to the minimum row cosine. The byte comparison is independent. Reproducing
this report confirms the measurements, including failures. It does not
waive the threshold.

| Encoder | Reference | Candidate | Byte equal | Min cosine | Mean cosine | RMSE | ≥ 0.995 |
|---|---|---|---|---:|---:|---:|---|
| qwen | before | after | yes | 1.0000000 | 1.0000000 | 0.0000000 | pass |
| qwen | CPU | before | no | 0.9968386 | 0.9998562 | 0.0372922 | pass |
| qwen | CPU | after | no | 0.9968386 | 0.9998562 | 0.0372922 | pass |
| qwen | CUDA | before | no | 0.9975945 | 0.9996541 | 0.0342541 | pass |
| qwen | CUDA | after | no | 0.9975945 | 0.9996541 | 0.0342541 | pass |
| qwen | CPU | CUDA | no | 0.9961710 | 0.9996084 | 0.0412143 | pass |
| qwen4 | before | after | yes | 1.0000000 | 1.0000000 | 0.0000000 | pass |
| qwen4 | CPU | before | no | 0.7172215 | 0.9831192 | 0.0121197 | FAIL |
| qwen4 | CPU | after | no | 0.7172215 | 0.9831192 | 0.0121197 | FAIL |
| qwen4 | CUDA | before | no | 0.7647763 | 0.9825740 | 0.0119255 | FAIL |
| qwen4 | CUDA | after | no | 0.7647763 | 0.9825740 | 0.0119255 | FAIL |
| qwen4 | CPU | CUDA | no | 0.6721016 | 0.9744308 | 0.0147640 | FAIL |
| inkling | before | after | no | 0.9899369 | 0.9994611 | 0.0045184 | FAIL |
| inkling | CPU | before | no | 0.9836464 | 0.9980158 | 0.0085505 | FAIL |
| inkling | CPU | after | no | 0.9852460 | 0.9980410 | 0.0083664 | FAIL |
| inkling | CUDA | before | no | 0.9806152 | 0.9979891 | 0.0088690 | FAIL |
| inkling | CUDA | after | no | 0.9828905 | 0.9980392 | 0.0086725 | FAIL |
| inkling | CPU | CUDA | no | 0.9927712 | 0.9992264 | 0.0053680 | FAIL |
