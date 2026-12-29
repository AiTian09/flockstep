/* SPDX-License-Identifier: MIT */
#ifndef EM_INTERNAL_H
#define EM_INTERNAL_H

#include "edge_marl.h"

enum {
    EM_SELF, EM_PEER, EM_OPTION, EM_TRUNK, EM_LEFT, EM_RIGHT,
    EM_TIME_A, EM_TIME_B, EM_SCORE, EM_OUT, EM_REFINE, EM_LAYERS
};

typedef struct {
    const float *weights, *bias;
    uint32_t inputs, outputs;
} em_layer;

struct em_model {
    em_config config;
    uint32_t refinement_steps;
    em_layer layer[EM_LAYERS];
    float *params;
    size_t count;
};

em_status em_infer(const em_model *model, const em_observation *row,
                   const float *previous, float dt, float *hidden, em_result *result);

#endif
