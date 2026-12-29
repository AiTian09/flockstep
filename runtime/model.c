/* SPDX-License-Identifier: MIT */
#include "internal.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(float) == 4 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "FlockStep requires binary32 floats");

const char *em_status_string(em_status status) {
    static const char *const labels[] = {
        "ok", "invalid input", "invalid model", "schema mismatch",
        "capacity exceeded", "invalid agent", "invalid time", "duplicate ID",
        "nonfinite value", "insufficient memory"
    };
    return (unsigned)status < sizeof labels / sizeof *labels
           ? labels[status] : "unknown status";
}

static uint32_t read32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* Detect accidental damage to the header or weights. Skip the CRC field. */
static uint32_t file_crc(const unsigned char *p, size_t size) {
    uint32_t crc = UINT32_MAX;
    for (size_t i = 0; i < size; ++i) {
        if (i >= 60 && i < 64) continue;
        crc ^= p[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1u) ? UINT32_C(0xedb88320) : 0u);
    }
    return ~crc;
}

/* Fixed ordering makes tensor offsets derivable instead of trusting offsets
   supplied by the file. All dimensions are bounded before reaching here. */
static size_t layout(em_model *m, int layer_count, int quantized) {
    const em_config *c = &m->config;
    const uint32_t inputs[EM_LAYERS] = {
        c->self_size, c->peer_size, c->option_size, 210, 128, 128, 128, 128, 160, 32, 64
    };
    const uint32_t outputs[EM_LAYERS] = {32, 16, 32, 128, 128, 128, 128, 128, 32, 1, 32};
    size_t count = 0;
    m->parameter_bytes = 0;
    for (int i = 0; i < layer_count; ++i) {
        size_t n = inputs[i] * outputs[i];
        m->layer[i].inputs = inputs[i];
        m->layer[i].outputs = outputs[i];
        count += n + outputs[i];
        m->parameter_bytes += quantized ? n + 8 * outputs[i] : 4 * (n + outputs[i]);
    }
    return count;
}

static em_status load_parameters(em_model *m, const unsigned char *p,
                                 int layer_count, int quantized) {
    float *dst = m->params;
    for (int i = 0; i < layer_count; ++i) {
        em_layer *l = m->layer + i;
        size_t n = l->inputs * l->outputs;
        if (quantized) {
            /* All supported matrices have a multiple of four entries. */
            if (n % 4 != 0) return EM_FORMAT;
            memcpy(dst, p, n);
            l->quantized = (const int8_t *)dst;
            dst += n / 4;
            p += n;
            l->scales = dst;
            n = l->outputs;
        } else {
            l->weights = dst;
            l->scales = NULL;
        }
        l->bias = dst + n;
        for (size_t j = 0; j < n + l->outputs; ++j) {
            uint32_t bits = read32(p);
            float f;
            memcpy(&f, &bits, sizeof f);
            if (!isfinite(f)) return EM_NUMERIC;
            *dst++ = f;
            p += 4;
        }
        if (!quantized) continue;
        for (uint32_t row = 0; row < l->outputs; ++row) {
            float s = l->scales[row];
            if (s <= 0) return EM_NUMERIC;
            for (uint32_t k = 0; k < l->inputs; ++k) {
                int q = l->quantized[row * l->inputs + k];
                if (q == INT8_MIN || !isfinite(s * (float)q)) return EM_NUMERIC;
            }
        }
    }
    return EM_OK;
}

em_status em_model_load(const void *data, size_t size, uint64_t expected_schema,
                        em_model **out) {
    if (!out) return EM_INVALID;
    *out = NULL;
    if (!data || !expected_schema) return EM_INVALID;
    const unsigned char *p = data;
    if (size < 64 || size > EM_MAX_FILE) return EM_FORMAT;
    int quantized = memcmp(p, "EMQ8", 4) == 0;
    if ((!quantized && memcmp(p, "EMRL", 4)) || read32(p + 4) != 1 || read32(p + 56) != 0)
        return EM_FORMAT;
    uint32_t architecture = read32(p + 8), steps = read32(p + 52);
    if (!(((architecture == 1 || architecture == 3) && steps == 0) ||
          (architecture == 2 && steps >= 1 && steps <= 4)))
        return EM_FORMAT;
    int layer_count = steps ? EM_LAYERS : EM_REFINE;

    em_config c = {
        read32(p + 12) | ((uint64_t)read32(p + 16) << 32),
        read32(p + 20), read32(p + 24), read32(p + 28),
        read32(p + 32), read32(p + 36), read32(p + 40), read32(p + 44)
    };
    if (!c.self_size || c.self_size > EM_MAX_FEATURES ||
        !c.peer_size || c.peer_size > EM_MAX_FEATURES ||
        c.option_size < 2 || c.option_size > EM_MAX_FEATURES ||
        c.max_peers > EM_MAX_PEERS || !c.max_options || c.max_options > EM_MAX_OPTIONS ||
        !c.period_us || c.reset_us < c.period_us)
        return EM_FORMAT;
    em_model spec = {0};
    spec.config = c;
    spec.refinement_steps = steps;
    spec.relative_rank = architecture == 3;
    size_t count = layout(&spec, layer_count, quantized);
    if (count != read32(p + 48) || size != 64 + spec.parameter_bytes ||
        file_crc(p, size) != read32(p + 60))
        return EM_FORMAT;
    if (c.schema != expected_schema) return EM_SCHEMA;

    em_model *m = malloc(sizeof *m);
    if (!m) return EM_MEMORY;
    *m = spec;
    m->params = malloc(m->parameter_bytes);
    if (!m->params) {
        free(m);
        return EM_MEMORY;
    }
    em_status rc = load_parameters(m, p + 64, layer_count, quantized);
    if (rc != EM_OK) {
        em_model_free(m);
        return rc;
    }
#ifdef EM_AVX2
    /* Transpose small output blocks once so each lane accumulates a distinct
       neuron. The portable file and the model's memory budget stay unchanged. */
    float block[32 * EM_MAX_FEATURES];
    for (int i = 0; i < layer_count; ++i) {
        const em_layer *l = &m->layer[i];
        if (quantized || l->outputs < 16) continue;
        uint32_t width = l->outputs == 16 ? 16 : 32;
        for (uint32_t j = 0; j < l->outputs; j += width) {
            const float *src = l->weights + j * l->inputs;
            for (uint32_t k = 0; k < l->inputs; ++k)
                for (uint32_t r = 0; r < width; ++r)
                    block[k * width + r] = src[r * l->inputs + k];
            memcpy(m->params + (src - m->params), block, width * l->inputs * sizeof(float));
        }
    }
#endif
    *out = m;
    return EM_OK;
}

const em_config *em_model_config(const em_model *m) {
    return m ? &m->config : NULL;
}

size_t em_model_bytes(const em_model *m) {
    return m ? sizeof *m + m->parameter_bytes : 0;
}

void em_model_free(em_model *m) {
    if (m) {
        free(m->params);
        free(m);
    }
}
