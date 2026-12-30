/* SPDX-License-Identifier: MIT */
#ifndef EM_INTERNAL_H
#define EM_INTERNAL_H

#include "edge_marl.h"

enum {
    EM_SELF, EM_PEER, EM_OPTION, EM_TRUNK, EM_LEFT, EM_RIGHT,
    EM_TIME_A, EM_TIME_B, EM_SCORE, EM_OUT, EM_REFINE,
    EM_VALUE_HIDDEN = EM_REFINE, EM_VALUE_OUT, EM_LAYERS
};

enum { EM_BASE = 1, EM_REFINED = 2, EM_RANK = 3, EM_RANK_VALUE = 4 };

/* Portable FP32 hidden projections store weights as [group][input][lane]. */
enum { EM_HIDDEN_GROUP = 8 };
_Static_assert(EM_HIDDEN % EM_HIDDEN_GROUP == 0, "Incomplete hidden projection group");

typedef struct {
    union {
        const float *weights;
        const int8_t *quantized;
    };
    const float *bias, *scales;
    uint32_t inputs, outputs;
} em_layer;

struct em_model {
    em_config config;
    uint32_t refinement_steps;
    uint32_t architecture;
    uint32_t checksum, is_head;
    em_layer layer[EM_LAYERS];
    float *params;
    size_t parameter_bytes;
};

int em_int8_dense(const int8_t *weights, const float *scales, const float *bias,
                  uint32_t inputs, uint32_t outputs, const float *x, float *out);

em_status em_infer(const em_model *model, const em_observation *row,
                   const float *previous, float dt, float *hidden, em_result *result);

#endif
