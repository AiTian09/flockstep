/* SPDX-License-Identifier: MIT */
#ifndef EM_TANH8_H
#define EM_TANH8_H

#include <immintrin.h>
#include <stdint.h>
#include <float.h>

static inline __m256 tanh8_positive(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    x = _mm256_min_ps(x, _mm256_set1_ps(9.01091385f));
    /* Clamp once tanh(x) rounds to 1. The reduced exponential satisfies
       exp(-2x) = s * (1 + p), s = 2^-k, |r| <= ln(2)/2. */
    const __m256 k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(2.88539008178f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fmsub_ps(k, _mm256_set1_ps(0.69314718056f), _mm256_add_ps(x, x));
    /* Correct the FP32 rounding of ln(2). */
    r = _mm256_fmadd_ps(k, _mm256_set1_ps(-1.9046543e-9f), r);
    __m256i bits = _mm256_sub_epi32(_mm256_set1_epi32(127), _mm256_cvttps_epi32(k));
    const __m256 s = _mm256_castsi256_ps(_mm256_slli_epi32(bits, 23));
    /* Degree 7 Taylor for expm1(r). */
    __m256 p = _mm256_set1_ps(1.0f / 5040);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 720));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(_mm256_mul_ps(p, r), r, r);
    const __m256 num = _mm256_fnmadd_ps(s, p, _mm256_sub_ps(one, s));
    const __m256 den = _mm256_fmadd_ps(s, p, _mm256_add_ps(one, s));
    return _mm256_min_ps(one, _mm256_div_ps(num, den));
}

/* FP32 layers of width 16, 32 or 128. Reject invalid sums before clipping. */
static inline int em_activate8(float *dst, const float *src, const float *add, uint32_t n) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (uint32_t i = 0; i < n; i += 8) {
        __m256 x = _mm256_loadu_ps(src + i);
        if (add) x = _mm256_add_ps(x, _mm256_loadu_ps(add + i));
        __m256 a = _mm256_andnot_ps(sign, x);
        if (_mm256_movemask_ps(_mm256_cmp_ps(a, _mm256_set1_ps(FLT_MAX), _CMP_NLE_UQ)))
            return 0;
        _mm256_storeu_ps(dst + i, _mm256_or_ps(_mm256_and_ps(x, sign), tanh8_positive(a)));
    }
    return 1;
}
#endif
