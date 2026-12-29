/* SPDX-License-Identifier: MIT */
#include "internal.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(float) == 4 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128,
               "edge-marl requires binary32 floats");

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
static size_t layout(const em_config *c, int layer_count, em_layer *layers,
                     const float *params) {
    const uint32_t inputs[EM_LAYERS] = {
        c->self_size, c->peer_size, c->option_size, 210, 128, 128, 128, 128, 160, 32, 64
    };
    const uint32_t outputs[EM_LAYERS] = {32, 16, 32, 128, 128, 128, 128, 128, 32, 1, 32};
    size_t offset = 0;
    for (int i = 0; i < layer_count; ++i) {
        size_t n = inputs[i] * outputs[i];
        if (layers) {
            layers[i].inputs = inputs[i];
            layers[i].outputs = outputs[i];
            layers[i].weights = params + offset;
            layers[i].bias = params + offset + n;
        }
        offset += n + outputs[i];
    }
    return offset;
}

em_status em_model_load(const void *data, size_t size, uint64_t expected_schema,
                        em_model **out) {
    if (!out) return EM_INVALID;
    *out = NULL;
    if (!data || !expected_schema) return EM_INVALID;
    const unsigned char *p = data;
    if (size < 64 || size > EM_MAX_FILE || memcmp(p, "EMRL", 4) ||
        read32(p + 4) != 1 || read32(p + 56) != 0)
        return EM_FORMAT;
    uint32_t architecture = read32(p + 8), steps = read32(p + 52);
    if (!((architecture == 1 && steps == 0) ||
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
    size_t count = layout(&c, layer_count, NULL, NULL);
    if (count != read32(p + 48) || size != 64 + 4 * count ||
        file_crc(p, size) != read32(p + 60))
        return EM_FORMAT;
    if (c.schema != expected_schema) return EM_SCHEMA;

    em_model *m = malloc(sizeof *m);
    if (!m) return EM_MEMORY;
    m->params = malloc(count * sizeof(float));
    if (!m->params) {
        free(m);
        return EM_MEMORY;
    }
    m->config = c;
    m->refinement_steps = steps;
    m->count = count;
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits = read32(p + 64 + 4 * i);
        float f;
        memcpy(&f, &bits, sizeof f);
        if (!isfinite(f)) {
            em_model_free(m);
            return EM_NUMERIC;
        }
        m->params[i] = f;
    }
    layout(&c, layer_count, m->layer, m->params);
#ifdef EM_AVX2
    /* Transpose small output blocks once so each lane accumulates a distinct
       neuron. The portable file and the model's memory budget stay unchanged. */
    float block[32 * EM_MAX_FEATURES];
    for (int i = 0; i < layer_count; ++i) {
        const em_layer *l = &m->layer[i];
        if (l->outputs < 16) continue;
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
    return m ? sizeof *m + m->count * sizeof(float) : 0;
}

void em_model_free(em_model *m) {
    if (m) {
        free(m->params);
        free(m);
    }
}
