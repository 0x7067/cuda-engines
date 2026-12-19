#pragma once

#include <algorithm>
#include <cmath>

// The maximum only changes a few times over a vocabulary-sized scan.
// Skip whole 32-score blocks below it. Revisit equal maxima without
// guessing how the upstream top-k sort would order the ties.
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
__attribute__((target("avx2")))
static inline int glimmer_unique_max(const float * logits, int n) {
    if (!logits || n < 32 || n % 32 != 0) {
        return -1;
    }
    float maximum = -INFINITY;
    int id = -1;
    const __m256i abs_bits = _mm256_set1_epi32(0x7fffffff);
    __m256i largest = _mm256_setzero_si256();
    for (int i = 0; i < n; i += 32) {
        const __m256 a = _mm256_loadu_ps(logits + i);
        const __m256 b = _mm256_loadu_ps(logits + i+8);
        const __m256 c = _mm256_loadu_ps(logits + i+16);
        const __m256 d = _mm256_loadu_ps(logits + i+24);
        const __m256i e = _mm256_max_epi32(_mm256_and_si256(_mm256_castps_si256(a), abs_bits),
                                           _mm256_and_si256(_mm256_castps_si256(b), abs_bits));
        const __m256i f = _mm256_max_epi32(_mm256_and_si256(_mm256_castps_si256(c), abs_bits),
                                           _mm256_and_si256(_mm256_castps_si256(d), abs_bits));
        largest = _mm256_max_epi32(largest, _mm256_max_epi32(e, f));
        const __m256 v = _mm256_max_ps(_mm256_max_ps(a,b), _mm256_max_ps(c,d));
        if (_mm256_movemask_ps(_mm256_cmp_ps(v, _mm256_set1_ps(maximum), _CMP_GE_OQ))) {
            for (int j = i; j < i+32; ++j) {
                if (logits[j] > maximum) {
                    maximum = logits[j];
                    id = j;
                } else if (logits[j] == maximum) {
                    id = -1;
                }
            }
        }
    }
    // Magnitude bits larger than FLT_MAX mean a non-finite input.
    const __m256i invalid = _mm256_cmpgt_epi32(largest, _mm256_set1_epi32(0x7f7fffff));
    return _mm256_movemask_ps(_mm256_castsi256_ps(invalid)) ? -1 : id;
}
#endif
