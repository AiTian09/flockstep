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
static uint32_t file_crc(const unsigned char *p, size_t size, size_t offset) {
    uint32_t crc = UINT32_MAX;
    for (size_t i = 0; i < size; ++i) {
        if (i >= offset && i < offset + 4) continue;
        crc ^= p[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1u) ? UINT32_C(0xedb88320) : 0u);
    }
    return ~crc;
}

static size_t layer_bytes(const em_layer *l, int quantized) {
    size_t n = l->inputs * l->outputs;
    return quantized ? n + 8 * l->outputs : 4 * (n + l->outputs);
}

/* Fixed ordering makes tensor offsets derivable instead of trusting offsets
   supplied by the file. All dimensions are bounded before reaching here. */
static size_t layout(em_model *m, int layer_count, int quantized) {
    const em_config *c = &m->config;
    int value = m->architecture == EM_RANK_VALUE;
    const uint32_t inputs[EM_LAYERS] = {
        c->self_size, c->peer_size, c->option_size, 210, 128, 128, 128, 128, 160, 32,
        value ? 160 : 64, 4
    };
    const uint32_t outputs[EM_LAYERS] = {
        32, 16, 32, 128, 128, 128, 128, 128, 32, 1, value ? 4 : 32, 1
    };
    size_t count = 0;
    m->parameter_bytes = 0;
    for (int i = 0; i < layer_count; ++i) {
        size_t n = inputs[i] * outputs[i];
        m->layer[i].inputs = inputs[i];
        m->layer[i].outputs = outputs[i];
        count += n + outputs[i];
        m->parameter_bytes += layer_bytes(m->layer + i, quantized);
    }
    return count;
}

/* Pack directly into the final FP32 layout. No transpose buffer at load. */
static size_t weight_index(const em_layer *l, size_t j) {
#ifdef EM_AVX2
    if (l->outputs < 16) return j;
    const size_t width = l->outputs == 16 ? 16 : 32;
#else
    if (l->outputs != EM_HIDDEN) return j;
    const size_t width = EM_HIDDEN_GROUP;
#endif
    size_t row = j / l->inputs, col = j % l->inputs;
    return ((row / width) * l->inputs + col) * width + row % width;
}

static em_status load_parameters(em_model *m, const unsigned char *p,
                                 int layer_count, int quantized) {
    float *dst = m->params;
    for (int i = 0; i < layer_count; ++i) {
        if (m->is_head && i != EM_OPTION && i != EM_OUT) continue;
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
            size_t index = !quantized && j < n ? weight_index(l, j) : j;
            dst[index] = f;
            p += 4;
        }
        dst += n + l->outputs;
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

static em_status create_model(const em_model *spec, const unsigned char *p,
                              int layer_count, int quantized, em_model **out) {
    em_model *m = malloc(sizeof *m);
    if (!m) return EM_MEMORY;
    *m = *spec;
    m->params = malloc(m->parameter_bytes);
    if (!m->params) {
        free(m);
        return EM_MEMORY;
    }
    em_status rc = load_parameters(m, p, layer_count, quantized);
    if (rc != EM_OK) {
        em_model_free(m);
        return rc;
    }
    *out = m;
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
    if (architecture < EM_BASE || architecture > EM_RANK_VALUE) return EM_FORMAT;
    if (architecture == EM_REFINED ? (steps < 1 || steps > 4) : steps != 0) return EM_FORMAT;
    int layer_count = architecture == EM_RANK_VALUE ? EM_LAYERS : EM_REFINE + (steps != 0);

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
    spec.architecture = architecture;
    spec.checksum = read32(p + 60);
    size_t count = layout(&spec, layer_count, quantized);
    if (count != read32(p + 48) || size != 64 + spec.parameter_bytes ||
        file_crc(p, size, 60) != spec.checksum)
        return EM_FORMAT;
    if (c.schema != expected_schema) return EM_SCHEMA;
    return create_model(&spec, p + 64, layer_count, quantized, out);
}

em_status em_model_load_head(const em_model *base, const void *data, size_t size,
                             em_model **out) {
    if (!out) return EM_INVALID;
    *out = NULL;
    if (!base || base->is_head || !data) return EM_INVALID;
    const unsigned char *p = data;
    int quantized = base->layer[EM_OPTION].scales != NULL;
    em_model spec = *base;
    spec.is_head = 1;
    spec.parameter_bytes = layer_bytes(base->layer + EM_OPTION, quantized)
                         + layer_bytes(base->layer + EM_OUT, quantized);
    if (size != 24 + spec.parameter_bytes || memcmp(p, "EMH1", 4) ||
        memcmp(p + 4, quantized ? "EMQ8" : "EMRL", 4) ||
        file_crc(p, size, 20) != read32(p + 20))
        return EM_FORMAT;
    uint64_t schema = read32(p + 8) | (uint64_t)read32(p + 12) << 32;
    if (schema != base->config.schema || read32(p + 16) != base->checksum)
        return EM_SCHEMA;
    return create_model(&spec, p + 24, EM_OUT + 1, quantized, out);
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
