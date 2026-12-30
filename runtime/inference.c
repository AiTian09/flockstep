/* SPDX-License-Identifier: MIT */
#include "internal.h"

#include <float.h>
#include <math.h>
#include <string.h>

#ifdef EM_AVX2
#include <immintrin.h>
#ifdef EM_FAST_TANH
#include "tanh8.h"
#endif

/* Two independent accumulation chains per lane hide FMA latency. */
typedef struct {
    __m256 even[4], odd[4];
} block_sum;

static inline void block_add(block_sum *s, const float *weights, const float *input,
                             uint32_t n, int vectors) {
    uint32_t i = 0;
    for (; i + 1 < n; i += 2) {
        __m256 x = _mm256_set1_ps(input[i]), y = _mm256_set1_ps(input[i + 1]);
        for (int j = 0; j < vectors; ++j) {
            s->even[j] = _mm256_fmadd_ps(x, _mm256_loadu_ps(weights + 8*j), s->even[j]);
            s->odd[j] = _mm256_fmadd_ps(y, _mm256_loadu_ps(weights + 8*(j+vectors)), s->odd[j]);
        }
        weights += 16 * vectors;
    }
    if (i < n)
        for (int j = 0; j < vectors; ++j)
            s->even[j] = _mm256_fmadd_ps(_mm256_set1_ps(input[i]),
                                          _mm256_loadu_ps(weights + 8*j), s->even[j]);
}

static inline void block_finish(const block_sum *s, const float *bias, int vectors, float *out) {
    for (int j = 0; j < vectors; ++j) {
        __m256 dot8 = _mm256_add_ps(s->even[j], s->odd[j]);
        _mm256_storeu_ps(out + 8*j, _mm256_add_ps(dot8, _mm256_loadu_ps(bias + 8*j)));
    }
}

static inline void block_product(const float *weights, const float *input,
                                 const float *bias, uint32_t n, int vectors, float *out) {
    block_sum s = {0};
    block_add(&s, weights, input, n, vectors);
    block_finish(&s, bias, vectors, out);
}
#endif

typedef struct { float a, b, c, d; } dot_sum;

/* Accumulate complete groups. Any scalar tail follows the reduction. */
static inline dot_sum dot_add(dot_sum s, const float *w, const float *x, uint32_t n) {
    for (uint32_t i = 0; i + 4 <= n; i += 4) {
        s.a += w[i] * x[i];
        s.b += w[i + 1] * x[i + 1];
        s.c += w[i + 2] * x[i + 2];
        s.d += w[i + 3] * x[i + 3];
    }
    return s;
}

static inline float dot_finish(dot_sum s) {
    return (s.a + s.c) + (s.b + s.d);
}

static float dot(const float *w, const float *x, uint32_t n) {
    float sum = dot_finish(dot_add((dot_sum){0}, w, x, n));
    for (uint32_t i = n & ~3u; i < n; ++i) sum += w[i] * x[i];
    return sum;
}

static int activate_layer(const em_layer *l, float *out, const float *base, const float *add) {
#ifdef EM_FAST_TANH
    if (!l->scales) return em_activate8(out, base, add, l->outputs);
#endif
    for (uint32_t i = 0; i < l->outputs; ++i) {
        float v = add ? base[i] + add[i] : base[i];
        if (!isfinite(v)) return 0;
        out[i] = tanhf(v);
    }
    return 1;
}

#ifndef EM_AVX2
/* Reuse each input across adjacent outputs. Preserve dot_add's four
   independent sums and apply the scalar tail after their reduction. */
static inline void hidden_product(const em_layer *l, const float *x, float *out) {
    const uint32_t n = l->inputs;
    for (uint32_t row = 0; row < EM_HIDDEN; row += EM_HIDDEN_GROUP) {
        const float *w = l->weights + row * n;
        float sums[4][EM_HIDDEN_GROUP] = {0};
        uint32_t i = 0;
        for (; i + 4 <= n; i += 4) {
            for (uint32_t k = 0; k < 4; ++k)
                for (uint32_t j = 0; j < EM_HIDDEN_GROUP; ++j)
                    sums[k][j] += w[(i + k) * EM_HIDDEN_GROUP + j] * x[i + k];
        }
        for (uint32_t j = 0; j < EM_HIDDEN_GROUP; ++j) {
            float y = (sums[0][j] + sums[2][j]) + (sums[1][j] + sums[3][j]);
            for (uint32_t k = i; k < n; ++k) y += w[k * EM_HIDDEN_GROUP + j] * x[k];
            out[row + j] = y + l->bias[row + j];
        }
    }
}
#endif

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
#else
    if (l->outputs == EM_HIDDEN) {
        hidden_product(l, input, out);
#endif
        if (activate) return activate_layer(l, out, out, NULL);
        for (uint32_t i = 0; i < l->outputs; ++i) {
            if (!isfinite(out[i])) return 0;
        }
        return 1;
    }
    for (uint32_t i = 0; i < l->outputs; ++i) {
        const float *w = l->weights + i * l->inputs;
        float y = dot(w, input, l->inputs) + l->bias[i];
        if (!isfinite(y)) return 0;
        out[i] = activate ? tanhf(y) : y;
    }
    return 1;
}

/* Close options can be separated by less than one dynamic INT8 input bin.
   Dequantize weights in registers for the ranking projection only. */
static int rank_projection(const em_layer *l, const float *input, float *out) {
    for (uint32_t i = 0; i < l->outputs; ++i) {
        const int8_t *w = l->quantized + i * l->inputs;
        float sum = 0.0f;
        for (uint32_t j = 0; j < l->inputs; ++j)
            sum += input[j] * ((float)w[j] * l->scales[i]);
        float v = sum + l->bias[i];
        if (!isfinite(v)) return 0;
        out[i] = tanhf(v);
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

/* Only compare legal alternatives. Slot zero (wait) keeps its own encoding.
   One unordered pair supplies opposite signed differences to the two ranks. */
static void relative_ranks(const uint32_t *slots, uint32_t n, uint32_t capacity,
                           float u[][32], float ranks[][32]) {
    if (n <= 1) return;
    for (uint32_t i = 1; i < n; ++i)
        for (int k = 0; k < 32; ++k) ranks[i][k] = 1.0f; /* self comparison */
    for (uint32_t i = 1; i < n; ++i) {
        for (uint32_t j = i + 1; j < n; ++j) {
            for (int k = 0; k < 32; ++k) {
                float gap = (u[slots[i]][k] - u[slots[j]][k]) * 256.0f;
                float d = gap > 1.0f ? 1.0f : gap < -1.0f ? -1.0f : gap;
                ranks[i][k] += 1.0f + d;
                ranks[j][k] += 1.0f - d;
            }
        }
    }
    for (uint32_t i = 1; i < n; ++i)
        for (int k = 0; k < 32; ++k) u[slots[i]][k] = ranks[i][k] / (float)(capacity - 1);
}

/* Keep the hidden projection's partial sums separate until the option tail
   has been accumulated, preserving the original FP32 reduction order. */
static int score_candidates(const em_model *model, const uint32_t *slots, uint32_t n,
                            const float *hidden, float u[][32], float base[][32]) {
    const em_layer *l = model->layer + EM_SCORE;
    if (l->scales || n == 1) {
        /* Dynamic quantization needs the entire pair to determine its scale. */
        float pair[EM_HIDDEN + 32];
        int activate = !model->refinement_steps;
        memcpy(pair, hidden, EM_HIDDEN * sizeof(float));
        for (uint32_t i = 0; i < n; ++i) {
            memcpy(pair + EM_HIDDEN, u[slots[i]], sizeof base[i]);
            if (!dense(l, pair, activate ? u[slots[i]] : base[i], activate)) return 0;
        }
        if (activate) return 1;
    } else {
        _Static_assert(EM_HIDDEN % 4 == 0, "Score prefix must end on a full dot group");
#ifdef EM_AVX2
        block_sum prefix = {0};
        block_add(&prefix, l->weights, hidden, EM_HIDDEN, 4);
        for (uint32_t i = 0; i < n; ++i) {
            block_sum s = prefix;
            block_add(&s, l->weights + EM_HIDDEN * 32, u[slots[i]], 32, 4);
            block_finish(&s, l->bias, 4, base[i]);
        }
#else
        for (uint32_t k = 0; k < 32; ++k) {
            const float *w = l->weights + k * l->inputs;
            dot_sum prefix = dot_add((dot_sum){0}, w, hidden, EM_HIDDEN);
            for (uint32_t i = 0; i < n; ++i) {
                dot_sum s = dot_add(prefix, w + EM_HIDDEN, u[slots[i]], 32);
                base[i][k] = dot_finish(s) + l->bias[k];
            }
        }
#endif
    }
    /* Reuse option embeddings for u. Only the unactivated scores stay fixed. */
    for (uint32_t i = 0; i < n; ++i)
        if (!activate_layer(l, u[slots[i]], base[i], NULL)) return 0;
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
            if (!activate_layer(l, state, base[i], state)) return 0;
        }
    }
    return 1;
}

/* Preserve the absolute value of each real candidate before ranking
   overwrites the embeddings. No second clock update is performed. */
static int candidate_values(const em_layer *layers, const float *hidden, float u[][32],
                            const uint32_t *slots, uint32_t n, float *values) {
    const em_layer *l = layers + EM_VALUE_HIDDEN;
    float pair[EM_HIDDEN + 32], v[4];
    dot_sum prefix[4];
    if (l->scales) {
        memcpy(pair, hidden, EM_HIDDEN * sizeof(float));
    } else {
        for (uint32_t k = 0; k < 4; ++k)
            prefix[k] = dot_add((dot_sum){0}, l->weights + k * l->inputs, hidden, EM_HIDDEN);
    }
    for (uint32_t i = 1; i < n; ++i) {
        if (l->scales) {
            memcpy(pair + EM_HIDDEN, u[slots[i]], 32 * sizeof(float));
            if (!dense(l, pair, v, 1)) return 0;
        } else {
            for (uint32_t k = 0; k < 4; ++k) {
                const float *w = l->weights + k * l->inputs + EM_HIDDEN;
                float x = dot_finish(dot_add(prefix[k], w, u[slots[i]], 32)) + l->bias[k];
                if (!isfinite(x)) return 0;
                v[k] = tanhf(x);
            }
        }
        if (!dense(layers + EM_VALUE_OUT, v, values + i, 0)) return 0;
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
        const em_layer *option = layers + EM_OPTION;
        if (model->architecture >= EM_RANK && option->scales) {
            if (!rank_projection(option, v, embeddings[slot])) return EM_NUMERIC;
        } else if (!dense(option, v, embeddings[slot], 1)) return EM_NUMERIC;
        for (int k = 0; k < 32; ++k) x[49 + k] += embeddings[slot][k];
        slots[n++] = slot;  /* Compact legal slots in canonical ID order. */
    }
    for (int k = 0; k < 32; ++k) x[49 + k] /= (float)n;
    x[81] = (float)n / (float)c->max_options;
    if (previous) memcpy(x + 82, previous, EM_HIDDEN * sizeof(float));
    if (!clock_cell(layers, &scratch.clock, dt, hidden)) return EM_NUMERIC;

    int with_value = model->architecture == EM_RANK_VALUE;
    /* Selector 4 has already pooled wait. Its embedding is now free, and
       neither the rank comparison nor the real-action scorer touches it. */
    _Static_assert(EM_MAX_OPTIONS <= 32, "Value scratch must fit in the wait embedding");
    float *values = embeddings[0];
    if (with_value) {
        if (n == 1) {
            result->scores[0] = 0.0f;
            result->id = 0;
            return EM_OK;
        }
        if (!candidate_values(layers, hidden, embeddings, slots, n, values))
            return EM_NUMERIC;
    }
    if (model->architecture >= EM_RANK)
        relative_ranks(slots, n, c->max_options, embeddings, scratch.base);
    uint32_t start = with_value ? 1 : 0;
    if (!score_candidates(model, slots + start, n - start, hidden, embeddings, scratch.base))
        return EM_NUMERIC;
    float best = -FLT_MAX;
    result->id = 0;
    for (uint32_t i = start; i < n; ++i) {
        uint32_t slot = slots[i];
        uint32_t key = slot ? o->ids[slot - 1] : 0;
        float score;
        if (!dense(layers + EM_OUT, embeddings[slot], &score, 0)) return EM_NUMERIC;
        result->scores[slot] = score;
        if (i == start || score > best || (score == best && key < result->id)) {
            result->id = key;
            best = score;
        }
    }
    if (with_value) {
        double total = 0, weighted = 0;
        for (uint32_t i = 1; i < n; ++i) {
            float *score = result->scores + slots[i];
            *score -= best;
            if (!isfinite(*score)) return EM_NUMERIC;
            double weight = expf(*score);
            total += weight;
            weighted += weight * values[i];
        }
        double wait_score = -4.0 * weighted / total;
        if (fabs(wait_score) > FLT_MAX) return EM_NUMERIC;
        result->scores[0] = (float)wait_score;
        if (!isfinite(result->scores[0])) return EM_NUMERIC;
        if (result->scores[0] >= 0.0f) result->id = 0;
    }
    return EM_OK;
}
