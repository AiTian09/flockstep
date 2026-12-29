/* SPDX-License-Identifier: MIT */
#include "../runtime/tanh8.h"
#include <math.h>
#include <stdio.h>

int main(void) {
    float x[8], y[8];
    double worst = 0;
    const int samples = 1 << 21;
    for (int i = 0; i < samples; i += 8) {
        for (int j = 0; j < 8; ++j) x[j] = 20.0f * (i + j) / samples - 10.0f;
        if (!em_activate8(y, x, NULL, 8)) return 1;
        for (int j = 0; j < 8; ++j) {
            double error = fabs(y[j] - tanh((double)x[j]));
            if (!isfinite(y[j]) || error > 1.5e-7 || fabsf(y[j]) > 1.0f) return 1;
            if (error > worst) worst = error;
        }
    }
    printf("tanh samples=%d max_abs_error=%.9g\n", samples, worst);
    float edges[] = {0.0f, -0.0f, FLT_MAX, -FLT_MAX, FLT_MIN, -FLT_MIN, 0.5f, -0.5f};
    if (!em_activate8(edges, edges, NULL, 8) || signbit(edges[0]) || !signbit(edges[1]) ||
        edges[2] != 1 || edges[3] != -1 || edges[4] != FLT_MIN || edges[5] != -FLT_MIN)
        return 1;
    if (!em_activate8(edges, edges, edges, 8) || fabs(edges[2] - tanh(2.0)) > 1.5e-7)
        return 1;
    edges[7] = FLT_MAX;
    if (em_activate8(y, edges, edges, 8)) return 1;
    edges[7] = -INFINITY;
    if (em_activate8(y, edges, NULL, 8)) return 1;
    edges[7] = NAN;
    if (em_activate8(y, edges, NULL, 8)) return 1;
    return 0;
}
