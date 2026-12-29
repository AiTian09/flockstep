/* SPDX-License-Identifier: MIT */
#include "internal.h"

#include <math.h>

#ifdef EM_AVX2
#include <float.h>
#include <immintrin.h>
#include <string.h>

static inline void add4(__m256i acc[4], const int8_t *w, uint32_t stride, __m256i x,
                        const __m256i *mask) {
    /* Each signed pair fits in int16: 2 * 127 * 127 = 32258. */
    __m256i ax = _mm256_abs_epi8(x);
    for (unsigned j = 0; j < 4; ++j) {
        const int8_t *p = w + j * stride;
        __m256i weight = mask ? _mm256_maskload_epi32((const int *)p, *mask)
                              : _mm256_loadu_si256((const __m256i *)p);
        __m256i pairs = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(weight, x));
        acc[j] = _mm256_add_epi32(acc[j], _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
    }
}

static inline int finite4(__m128 x) {
    __m128 mag = _mm_andnot_ps(_mm_set1_ps(-0.0f), x);
    return _mm_movemask_ps(_mm_cmple_ps(mag, _mm_set1_ps(FLT_MAX))) == 15;
}
#endif

int em_int8_dense(const int8_t *weights, const float *scales, const float *bias,
                  uint32_t inputs, uint32_t outputs, const float *x, float *out) {
    int8_t q[EM_MAX_FEATURES];
    float peak = 0.0f;
    uint32_t i = 0;
#ifdef EM_AVX2
    /* Magnitude bits are ordered on binary32, with NaNs and infinity above FLT_MAX. */
    __m256i high = _mm256_setzero_si256();
    for (; i + 8 <= inputs; i += 8) {
        __m256i bits = _mm256_castps_si256(_mm256_loadu_ps(x + i));
        high = _mm256_max_epi32(high, _mm256_and_si256(bits, _mm256_set1_epi32(INT32_MAX)));
    }
    __m128i h = _mm_max_epi32(_mm256_castsi256_si128(high), _mm256_extracti128_si256(high, 1));
    h = _mm_max_epi32(h, _mm_srli_si128(h, 8));
    h = _mm_max_epi32(h, _mm_srli_si128(h, 4));
    peak = _mm_cvtss_f32(_mm_castsi128_ps(h));
    if (!isfinite(peak)) return 0;
#endif
    for (; i < inputs; ++i) {
        if (!isfinite(x[i])) return 0;
        if (fabsf(x[i]) > peak) peak = fabsf(x[i]);
    }
    float scale = peak / 127.0f;
    if (scale == 0.0f) scale = 1.0f;
    i = 0;
#ifdef EM_AVX2
    for (; i + 8 <= inputs; i += 8) {
        __m256 v = _mm256_div_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(scale));
        __m256i a = _mm256_cvtps_epi32(v);
        __m128i b = _mm_packs_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
        __m128i c = _mm_max_epi8(_mm_packs_epi16(b, b), _mm_set1_epi8(-127));
        _mm_storel_epi64((__m128i *)(q + i), c);
    }
#endif
    for (; i < inputs; ++i) {
        float a = nearbyintf(x[i] / scale);
        q[i] = (int8_t)(a < -127.0f ? -127.0f : a > 127.0f ? 127.0f : a);
    }

    uint32_t o = 0;
#ifdef EM_AVX2
    /* Right-align the final partial vector against the last 32 weights. */
    uint32_t end = inputs & ~31u, rem = inputs - end;
    int8_t tail[32] = {0};
    if (end && rem) memcpy(tail + 32 - rem, q + end, rem);
    /* For small projections, a masked load reads only complete four-byte groups. */
    int short_row = !end && !(inputs & 3u);
    __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32((int)inputs),
                                      _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28));
    if (short_row) memset(q + inputs, 0, 32 - inputs);
    for (; (end || short_row) && o + 4 <= outputs; o += 4) {
        const int8_t *w = weights + o * inputs;
        __m256i acc[4] = {0};
        for (uint32_t k = 0; k < end; k += 32)
            add4(acc, w + k, inputs, _mm256_loadu_si256((const __m256i *)(q + k)), NULL);
        if (short_row)
            add4(acc, w, inputs, _mm256_loadu_si256((const __m256i *)q), &mask);
        else if (rem)
            add4(acc, w + inputs - 32, inputs, _mm256_loadu_si256((const __m256i *)tail), NULL);
        __m256i lo = _mm256_hadd_epi32(acc[0], acc[1]);
        __m256i hi = _mm256_hadd_epi32(acc[2], acc[3]);
        __m256i sums = _mm256_hadd_epi32(lo, hi);
        __m128i dot = _mm_add_epi32(_mm256_castsi256_si128(sums),
                                    _mm256_extracti128_si256(sums, 1));
        __m128 y = _mm_mul_ps(_mm_cvtepi32_ps(dot), _mm_set1_ps(scale));
        if (!finite4(y)) return 0;
        y = _mm_mul_ps(y, _mm_loadu_ps(scales + o));
        if (!finite4(y)) return 0;
        y = _mm_add_ps(y, _mm_loadu_ps(bias + o));
        if (!finite4(y)) return 0;
        _mm_storeu_ps(out + o, y);
    }
#endif
    for (; o < outputs; ++o) {
        const int8_t *w = weights + o * inputs;
        int32_t sum = 0;
        for (uint32_t k = 0; k < inputs; ++k) sum += (int32_t)q[k] * w[k];
        float y = (float)sum * scale;
        if (!isfinite(y)) return 0;
        y *= scales[o];
        if (!isfinite(y)) return 0;
        y += bias[o];
        if (!isfinite(y)) return 0;
        out[o] = y;
    }
    return 1;
}
