/* SPDX-License-Identifier: MIT */
#include "internal.h"

#include <float.h>
#include <math.h>
#include <string.h>

#ifdef EM_AVX2
#include <immintrin.h>

/* Two independent accumulation chains per lane hide FMA latency. */
static inline void block_product(const float *weights, const float *input,
                                 const float *bias, uint32_t n, int vectors, float *out) {
    __m256 even[4], odd[4];
    for (int j = 0; j < vectors; ++j)
        even[j] = odd[j] = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 1 < n; i += 2) {
        __m256 x = _mm256_set1_ps(input[i]), y = _mm256_set1_ps(input[i + 1]);
        for (int j = 0; j < vectors; ++j) {
            even[j] = _mm256_fmadd_ps(x, _mm256_loadu_ps(weights + 8*j), even[j]);
            odd[j] = _mm256_fmadd_ps(y, _mm256_loadu_ps(weights + 8*(j+vectors)), odd[j]);
        }
        weights += 16 * vectors;
    }
    for (int j = 0; j < vectors; ++j) {
        if (i < n)
            even[j] = _mm256_fmadd_ps(_mm256_set1_ps(input[i]),
                                       _mm256_loadu_ps(weights + 8*j), even[j]);
        __m256 dot8 = _mm256_add_ps(even[j], odd[j]);
        _mm256_storeu_ps(out + 8*j, _mm256_add_ps(dot8, _mm256_loadu_ps(bias + 8*j)));
    }
}
#endif

static float dot(const float *w, const float *x, uint32_t n) {
    float a = 0, b = 0, c = 0, d = 0;
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        a += w[i] * x[i];
        b += w[i + 1] * x[i + 1];
        c += w[i + 2] * x[i + 2];
        d += w[i + 3] * x[i + 3];
    }
    float sum = (a + c) + (b + d);
    for (; i < n; ++i) sum += w[i] * x[i];
    return sum;
}

static int dense(const em_layer *l, const float *input, float *out, int activate) {
#ifdef EM_AVX2
    if (l->outputs >= 16) {
        if (l->outputs == 16)
            block_product(l->weights, input, l->bias, l->inputs, 2, out);
        else
            for (uint32_t i = 0; i < l->outputs; i += 32)
                block_product(l->weights + i * l->inputs, input, l->bias + i,
                              l->inputs, 4, out + i);
        for (uint32_t i = 0; i < l->outputs; ++i) {
            if (!isfinite(out[i])) return 0;
            if (activate) out[i] = tanhf(out[i]);
        }
        return 1;
    }
#endif
    for (uint32_t i = 0; i < l->outputs; ++i) {
        const float *w = l->weights + i * l->inputs;
        float y = dot(w, input, l->inputs) + l->bias[i];
        if (!isfinite(y)) return 0;
        out[i] = activate ? tanhf(y) : y;
    }
    return 1;
}

/* Canonical order makes pooling independent of the host's row order. */
static em_status order_set(const em_set *s, uint32_t width, uint32_t max_count,
                           uint32_t *order) {
    if (!s->count) return EM_OK;
    if (s->count > max_count) return EM_CAPACITY;
    if (!s->values || !s->ids || s->width != width ||
        s->stride < width || s->stride > EM_MAX_FEATURES)
        return EM_INVALID;
    for (uint32_t i = 0; i < s->count; ++i) {
        uint32_t key = s->ids[i], j = i;
        if (!key) return EM_INVALID;
        while (j && s->ids[order[j - 1]] > key) {
            order[j] = order[j - 1];
            --j;
        }
        if (j && s->ids[order[j - 1]] == key) return EM_DUPLICATE;
        order[j] = i;
    }
    return EM_OK;
}

static int clock_cell(const em_layer *layers, const float *x, float dt, float *next) {
    float trunk[128], left[128], right[128], a[128], b[128];
    if (!dense(layers + EM_TRUNK, x, trunk, 1) ||
        !dense(layers + EM_LEFT, trunk, left, 1) ||
        !dense(layers + EM_RIGHT, trunk, right, 1) ||
        !dense(layers + EM_TIME_A, trunk, a, 0) ||
        !dense(layers + EM_TIME_B, trunk, b, 0))
        return 0;
    for (int i = 0; i < EM_HIDDEN; ++i) {
        float v = a[i] * dt + b[i];
        if (!isfinite(v)) return 0;
        float e = expf(-fabsf(v));
        float gate = v >= 0 ? 1.0f / (1.0f + e) : e / (1.0f + e);
        next[i] = (1.0f - gate) * left[i] + gate * right[i];
    }
    return 1;
}

em_status em_infer(const em_model *model, const em_observation *row,
                   const float *previous, float dt, float *hidden, em_result *result) {
    const em_config *c = &model->config;
    const em_layer *layers = model->layer;
    const em_set *p = &row->peers, *o = &row->options;
    uint32_t peers[EM_MAX_PEERS], options[EM_MAX_OPTIONS];
    if (!row->self || row->self_size != c->self_size) return EM_INVALID;
    em_status rc = order_set(p, c->peer_size, c->max_peers, peers);
    if (rc != EM_OK) return rc;
    rc = order_set(o, c->option_size, c->max_options - 1, options);
    if (rc != EM_OK) return rc;

    float x[210] = {0};
    if (!dense(layers + EM_SELF, row->self, x, 1)) return EM_NUMERIC;
    for (uint32_t i = 0; i < p->count; ++i) {
        float v[16];
        if (!dense(layers + EM_PEER, p->values + peers[i] * p->stride, v, 1))
            return EM_NUMERIC;
        for (int k = 0; k < 16; ++k) x[32 + k] += v[k];
    }
    if (p->count) {
        for (int k = 0; k < 16; ++k) x[32 + k] /= (float)p->count;
        x[48] = (float)p->count / (float)c->max_peers;
    }

    /* Slot zero is always available. Masked rows never enter the mean. */
    const float wait[EM_MAX_FEATURES] = {1.0f};
    float embeddings[EM_MAX_OPTIONS][32];
    uint32_t n = 0;
    for (uint32_t i = 0; i <= o->count; ++i) {
        uint32_t slot = i ? options[i - 1] + 1 : 0;
        result->scores[slot] = -FLT_MAX;
        if (slot && row->legal) {
            if (row->legal[slot - 1] > 1) return EM_INVALID;
            if (!row->legal[slot - 1]) continue;
        }
        const float *v = slot ? o->values + (slot - 1) * o->stride : wait;
        if (slot && v[0] != 0.0f) return EM_INVALID;
        if (!dense(layers + EM_OPTION, v, embeddings[slot], 1)) return EM_NUMERIC;
        for (int k = 0; k < 32; ++k) x[49 + k] += embeddings[slot][k];
        ++n;
    }
    for (int k = 0; k < 32; ++k) x[49 + k] /= (float)n;
    x[81] = (float)n / (float)c->max_options;
    if (previous) memcpy(x + 82, previous, EM_HIDDEN * sizeof(float));
    if (!clock_cell(layers, x, dt, hidden)) return EM_NUMERIC;

    float pair[160], features[32], best = -FLT_MAX;
    memcpy(pair, hidden, EM_HIDDEN * sizeof(float));
    result->id = 0;
    for (uint32_t slot = 0; slot <= o->count; ++slot) {
        if (slot && row->legal && !row->legal[slot - 1]) continue;
        uint32_t key = slot ? o->ids[slot - 1] : 0;
        memcpy(pair + EM_HIDDEN, embeddings[slot], sizeof embeddings[slot]);
        float score;
        if (!dense(layers + EM_SCORE, pair, features, 1) ||
            !dense(layers + EM_OUT, features, &score, 0))
            return EM_NUMERIC;
        result->scores[slot] = score;
        if (score > best || (score == best && key < result->id)) {
            result->id = key;
            best = score;
        }
    }
    return EM_OK;
}
