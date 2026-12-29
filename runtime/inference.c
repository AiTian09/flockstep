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
    if (l->scales) {
        if (!em_int8_dense(l->quantized, l->scales, l->bias,
                           l->inputs, l->outputs, input, out))
            return 0;
        if (activate)
            for (uint32_t i = 0; i < l->outputs; ++i) out[i] = tanhf(out[i]);
        return 1;
    }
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

typedef struct {
    float input[210], trunk[128], left[128], right[128], a[128], b[128];
} clock_scratch;

static int clock_cell(const em_layer *layers, clock_scratch *s, float dt, float *next) {
    if (!dense(layers + EM_TRUNK, s->input, s->trunk, 1) ||
        !dense(layers + EM_LEFT, s->trunk, s->left, 1) ||
        !dense(layers + EM_RIGHT, s->trunk, s->right, 1) ||
        !dense(layers + EM_TIME_A, s->trunk, s->a, 0) ||
        !dense(layers + EM_TIME_B, s->trunk, s->b, 0))
        return 0;
    for (int i = 0; i < EM_HIDDEN; ++i) {
        float v = s->a[i] * dt + s->b[i];
        if (!isfinite(v)) return 0;
        float e = expf(-fabsf(v));
        float gate = v >= 0 ? 1.0f / (1.0f + e) : e / (1.0f + e);
        next[i] = (1.0f - gate) * s->left[i] + gate * s->right[i];
    }
    return 1;
}

/* Reuse the option embeddings for u. Only the unactivated scores stay fixed. */
static int refine_candidates(const em_model *model, const uint32_t *slots, uint32_t n,
                             float *pair, float u[][32], float base[][32]) {
    for (uint32_t i = 0; i < n; ++i) {
        float *state = u[slots[i]];
        memcpy(pair + EM_HIDDEN, state, sizeof base[i]);
        if (!dense(model->layer + EM_SCORE, pair, base[i], 0)) return 0;
        for (int k = 0; k < 32; ++k) state[k] = tanhf(base[i][k]);
    }
    for (uint32_t step = 0; step < model->refinement_steps; ++step) {
        /* Freeze the whole mean before updating any candidate in place. */
        float input[64] = {0};
        for (uint32_t i = 0; i < n; ++i)
            for (int k = 0; k < 32; ++k) input[32 + k] += u[slots[i]][k];
        for (int k = 32; k < 64; ++k) input[k] /= (float)n;
        for (uint32_t i = 0; i < n; ++i) {
            float *state = u[slots[i]];
            memcpy(input, state, sizeof base[i]);
            if (!dense(model->layer + EM_REFINE, input, state, 0)) return 0;
            for (int k = 0; k < 32; ++k) {
                float v = base[i][k] + state[k];
                if (!isfinite(v)) return 0;
                state[k] = tanhf(v);
            }
        }
    }
    return 1;
}

em_status em_infer(const em_model *model, const em_observation *row,
                   const float *previous, float dt, float *hidden, em_result *result) {
    const em_config *c = &model->config;
    const em_layer *layers = model->layer;
    const em_set *p = &row->peers, *o = &row->options;
    uint32_t peers[EM_MAX_PEERS], slots[EM_MAX_OPTIONS];
    if (!row->self || row->self_size != c->self_size) return EM_INVALID;
    em_status rc = order_set(p, c->peer_size, c->max_peers, peers);
    if (rc != EM_OK) return rc;
    rc = order_set(o, c->option_size, c->max_options - 1, slots + 1);
    if (rc != EM_OK) return rc;

    /* Candidate refinement starts after the clock has finished. */
    union {
        clock_scratch clock;
        float base[EM_MAX_OPTIONS][32];
    } scratch;
    float *x = scratch.clock.input;
    memset(x, 0, sizeof scratch.clock.input);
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
    static const float wait[EM_MAX_FEATURES] = {1.0f};
    float embeddings[EM_MAX_OPTIONS][32];
    uint32_t n = 0;
    for (uint32_t i = 0; i <= o->count; ++i) {
        uint32_t slot = i ? slots[i] + 1 : 0;
        result->scores[slot] = -FLT_MAX;
        if (slot && row->legal) {
            if (row->legal[slot - 1] > 1) return EM_INVALID;
            if (!row->legal[slot - 1]) continue;
        }
        const float *v = slot ? o->values + (slot - 1) * o->stride : wait;
        if (slot && v[0] != 0.0f) return EM_INVALID;
        if (!dense(layers + EM_OPTION, v, embeddings[slot], 1)) return EM_NUMERIC;
        for (int k = 0; k < 32; ++k) x[49 + k] += embeddings[slot][k];
        slots[n++] = slot;  /* Compact legal slots in canonical ID order. */
    }
    for (int k = 0; k < 32; ++k) x[49 + k] /= (float)n;
    x[81] = (float)n / (float)c->max_options;
    if (previous) memcpy(x + 82, previous, EM_HIDDEN * sizeof(float));
    if (!clock_cell(layers, &scratch.clock, dt, hidden)) return EM_NUMERIC;

    float pair[160], best = -FLT_MAX;
    memcpy(pair, hidden, EM_HIDDEN * sizeof(float));
    if (model->refinement_steps &&
        !refine_candidates(model, slots, n, pair, embeddings, scratch.base))
        return EM_NUMERIC;
    result->id = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t slot = slots[i];
        uint32_t key = slot ? o->ids[slot - 1] : 0;
        if (!model->refinement_steps) {
            memcpy(pair + EM_HIDDEN, embeddings[slot], sizeof embeddings[slot]);
            if (!dense(layers + EM_SCORE, pair, embeddings[slot], 1)) return EM_NUMERIC;
        }
        float score;
        if (!dense(layers + EM_OUT, embeddings[slot], &score, 0)) return EM_NUMERIC;
        result->scores[slot] = score;
        if (score > best || (score == best && key < result->id)) {
            result->id = key;
            best = score;
        }
    }
    return EM_OK;
}
